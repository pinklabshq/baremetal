# Synthetic Aperture Radar (SAR) Backprojection, Omega-K Migration, PGA Autofocus, and InSAR Engine (`sar`)

`include/baremetal/sar.h` provides a self-contained Synthetic Aperture Radar
imaging, wavenumber-domain migration, autofocus, and interferometric phase
unwrapping engine across Apple Silicon CPU, Metal GPU, and unified-memory
heterogeneous execution (`BM_SAR_CPU`, `BM_SAR_GPU`, `BM_SAR_AUTO`,
`BM_SAR_HETERO`). `libbaremetal.dylib` links no Apple compute frameworks
(`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML`).

## Architecture

- **CPU (`src/cpu_sar.c`)**: Normal-mode 10-core NEON execution (`0` SVE
  instructions outside streaming mode) dispatched through `bm_sme_pool_run`.
  Uses 4-wide NEON Stockham radix-4/2 FFTs with register-derived $w^2, w^3$
  twiddles, cached reference chirp FFT plans via `baremetal/fft.h`, exact
  quadrant-reduced 4-wide NEON `sincos`, private L1 planar backprojection
  accumulators (`ar_buf[1024]`, `ai_buf[1024]`) to avoid shared-memory
  writeback contention, and a bounded 64 MiB global scratch pool.
- **Metal GPU (`src/gpu_sar.m`)**: Runtime-compiled Metal shaders built with
  `MTLMathModeSafe` and cached per `id<MTLDevice>` with ARC-safe cleanup.
  Every operation executes inside a single `MTLCommandBuffer`:
  - Range compression fuses load, forward Stockham FFT (1-barrier ping-pong
    in threadgroup SRAM up to $N_{\text{fft}} = 2048$, 4-pulse simdgroup path
    for $N_{\text{fft}} \le 256$, global radix-4 fallback for $8192/16384$),
    matched-filter multiply, and inverse FFT into one pass.
  - Time-domain backprojection uses $16 \times 32$ 2-pixel-per-thread tiling
    with 64-pulse sensor-position caching in threadgroup memory and 48-bit
    `TwoSum` slant-range arithmetic.
  - Omega-K migration fuses Reference Function Multiply (RFM), rationalized
    Stolt interpolation, and range IFFT in threadgroup SRAM.
  - Phase-Gradient Autofocus keeps the transposed working image resident on
    GPU across all iterations using 4-accumulator `sar_pga_peak_prof_4` /
    `sar_pga_cross_4` kernels for $N_a \le 2048$ and parallel 256-thread
    detrending and `sincos` compensation in `sar_pga_integrate`.
  - InSAR executes multilook coherence, 4-color 50%-overlapping Goldstein
    filtering, and 2D Makhoul DCT-II Poisson / WLS-PCG with ping-ponged GPU
    state flags inside one command buffer.
- **Scratch pool & composability**: Composable `bm_gpu_sar_*_encode` entry
  points accept arbitrary 4-byte-aligned buffer offsets, arbitrary
  `MTLStorageModePrivate` inputs/outputs, and optional `BM_SAR_SUMMARY_FLOATS`
  summary buffers. Scratch slots are gated by per-slot `MTLSharedEvent`
  signaling without `addCompletedHandler`.
- **Whole-machine `BM_SAR_HETERO`**: Partitions range compression pulses,
  backprojection image rows, and InSAR multilook coherence rows across the
  20-core Metal GPU and 10 P-cores on 128-byte cache-line-disjoint boundaries
  with warm-clock EMA calibration (skipping cold calls `0..1`), automatic
  `frac <= 0.0` CPU fallback, and periodic 64-call recalibration.

## Operations and Physics Guarantees

1. **Matched-Filter Range Compression & Stretch Dechirp
   (`bm_{cpu,gpu}_sar_range_compress_f32`, `_encode`)**
   - Compresses $N_a \times N_r$ baseband complex echoes against an LFM chirp
     reference with rectangular, Hann, Hamming, or Taylor ($\bar{n}=4$,
     $-35\text{ dB}$) weighting, or runs stretch dechirp via
     `BM_SAR_FLAG_DECHIRP`.
   - Verified against pure-`double` reference (`rel_l2 < 1e-5`), exact `0`-bin
     point-target range localization, rectangular PSLR $\approx -13.26\text{ dB}$,
     Hamming/Taylor PSLR $\le -35\text{ dB}$, and Parseval energy conservation.

2. **Arbitrary-Trajectory 3D Time-Domain Backprojection (TDBP)
   (`bm_{cpu,gpu}_sar_backproject_f32`, `_encode`)**
   - Forms an $N_y \times N_x$ complex SLC image from curved 3D trajectories
     $\mathbf{p}_k = (x_k, y_k, z_k)$ and elevation DEM $z(x, y)$ using 48-bit
     `TwoSum` range $R_k = \|\mathbf{p}_k - \mathbf{g}\|_2$, linear / Catmull-Rom
     cubic / 8-tap Hann-sinc interpolation, and split-mantissa carrier phase
     compensation $e^{+j\frac{4\pi f_c}{c}(R_k - R_{\text{ref}})}$.
   - Verified against pure-`double` reference at X-band ($9.65\text{ GHz}$,
     $R \approx 12\text{ km}$, non-flat DEM: `rel_l2 < 1e-5`), 3D point-target
     IPR localization (`< 0.05` pixel), exact coherent gain $N_a$ under
     partition-of-unity cubic interpolation, and linear multi-scatterer
     superposition.

3. **Wavenumber-Domain Omega-K ($\omega$-$k$) Migration with Stolt Interpolation
   (`bm_{cpu,gpu}_sar_omega_k_f32`, `_encode`)**
   - Executes 2D FFT, norm-preserving Reference Function Multiply
     $\exp(j R_{\text{ref}}(\sqrt{k_r^2 - k_x^2} - k_r))$ rationalized as
     $-k_x^2 / (k_z + k_r)$ to avoid `float32` cancellation, Stolt mapping
     $k_y = \sqrt{k_r^2 - k_x^2}$, and 2D inverse FFT.
   - Verified against pure-`double` reference (`rel_l2 < 1e-4`), broadside and
     squinted point-target focusing across near/mid/far swath matching TDBP
     peak positions and 3 dB resolutions (`< 1%`), and exact energy
     conservation of the `BM_SAR_FLAG_OMEGA_K_RFM_ONLY` stage.

4. **Iterative Phase-Gradient Autofocus (PGA)
   (`bm_{cpu,gpu}_sar_pga_autofocus_f32`, `_encode`)**
   - Runs strongest-scatterer selection per range line, circular shift to
     zero-Doppler center, adaptive (or geometric) azimuth windowing,
     Wahl-Eichel maximum-likelihood phase-gradient estimation
     $\hat{\dot{\phi}}_e(k) = \arg(\sum_r g_r(k+1) g_r^*(k))$, cumulative
     integration with linear-ramp detrending, and aperture-domain phase
     compensation across `n_iters`.
   - Verified against pure-`double` reference (`rel_l2 < 1e-4`) and synthetic
     quadratic + cubic + sinusoidal phase-error recovery (`< 0.05 rad` RMS
     residual, `> 3x` IPR peak restoration, and `> 1.5` nat image entropy drop).

5. **Interferometric SAR (InSAR) Coherence, Goldstein Filter & DCT-WLS Unwrapping
   (`bm_{cpu,gpu}_sar_insar_unwrap_f32`, `_encode`)**
   - Computes multilooked interferogram $I = \langle \text{slc}_1 \text{slc}_2^* \rangle$,
     coherence $\gamma \in [0, 1]$, optional 50%-overlapping Goldstein
     spectral filtering ($\alpha \in [0, 1]$, patches $P \in \{16, 32, 64\}$),
     and 2D Makhoul DCT-II Neumann Poisson / Ghiglia-Romero weighted
     least-squares PCG phase unwrapping.
   - Verified against pure-`double` reference (`rel_l2 < 1e-4`), coherence
     bounds ($0 \le \gamma \le 1$, $\gamma = 1$ for constant-phase copies,
     $\gamma \to 0$ for uncorrelated speckle), and exact recovery modulo
     constant offset of smooth wrapped topographic surfaces spanning $> 6\pi$
     radians (`RMSE < 1e-4 rad`).

## Validation and Numerical Contract

- **Error priority**: `BM_ERR_NONFINITE` strictly outranks `BM_ERR_RANGE` across
  CPU, GPU, HETERO slices, and parameter/auxiliary buffers.
- **Scale safety**: GPU summary reductions use max-scaled two-pass accumulation
  to avoid `float32` overflow/underflow across `[1e-35, 1e20]` (respecting G16
  normal-range `float32` flush-to-zero behavior).
- **Finiteness parity**: Pure-GPU executions detect non-finite outputs
  identically whether `info` is `NULL` or non-`NULL`.

## Benchmarks on Apple M4 Pro (`Mac16,7`)

Measured with `./build/bm vs <cases> --cold --reps 5 --sweeps 3` (`info = NULL`
inside timed loops, `12/12` `--corrupt base|ours` probes verified exit `1`, CPU
streaming reference `229 GB/s`, GPU reference `247 GB/s`).

| Case | Size | Winning Apple Baseline | Hot Base | Hot Ours | Hot Ratio (Sweep Range) | Cold Ratio | Ours GB/s (Hot) | Check |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `sar.hetero.range_compress.f32` | `1024x1024` | `MPSG.exL1.ev,MPSG.L1.ev` | `484.5 us` | `354.5 us` | **1.37x** (`1.165-1.663`) | **1.52x** | `47.34` | pass |
| `sar.hetero.range_compress.f32` | `2048x1024` | `MPSG.exL0.ev,MPSG.L0.ev` | `675.1 us` | `576.7 us` | **1.17x** (`0.994-1.206`) | **1.22x** | `58.24` | pass |
| `sar.hetero.range_compress.f32` | `2048x2048` | `MPSG.exL0.ev,MPSG.exL1.ev,MPSG.L0.ev` | `727.7 us` | `699.8 us` | **1.04x** (`0.952-1.087`) | `0.87x` | `91.00` | pass |
| `sar.hetero.range_compress.f32` | `4096x2048` | `MPSG.exL0.ev,MPSG.L0.ev` | `1.32 ms` | `1.17 ms` | **1.12x** (`0.949-1.123`) | `0.87x` | `114.50` | pass |
| `sar.hetero.backproject.f32` | `256x256x256` | `vForce.10c` | `5.03 ms` | `1.37 ms` | **3.68x** (`2.215-5.973`) | **3.29x** | `1.35` | pass |
| `sar.hetero.backproject.f32` | `512x512x256` | `vForce.10c` | `22.11 ms` | `2.84 ms` | **7.79x** (`7.194-13.567`) | **5.10x** | `1.43` | pass |
| `sar.hetero.backproject.f32` | `512x512x512` | `GCD.10c,vForce.10c` | `43.29 ms` | `5.55 ms` | **7.80x** (`7.339-15.443`) | **7.32x** | `0.95` | pass |
| `sar.hetero.backproject.f32` | `1024x1024x256` | `vForce.10c` | `80.74 ms` | `10.80 ms` | **7.47x** (`6.732-7.480`) | **7.52x** | `1.26` | pass |
| `gpu.sar.backproject.f32` | `256x256x256` | `vForce.10c` | `4.94 ms` | `927.0 us` | **5.33x** (`3.239-5.356`) | **3.64x** | `1.98` | pass |
| `gpu.sar.backproject.f32` | `512x512x256` | `vForce.10c` | `20.47 ms` | `3.03 ms` | **6.75x** (`6.621-6.900`) | **6.60x** | `1.38` | pass |
| `gpu.sar.backproject.f32` | `512x512x512` | `vForce.10c` | `41.08 ms` | `5.97 ms` | **6.88x** (`6.775-6.938`) | **6.78x** | `0.88` | pass |
| `gpu.sar.backproject.f32` | `1024x1024x256` | `vForce.10c` | `81.51 ms` | `11.60 ms` | **7.03x** (`6.983-7.231`) | **7.04x** | `1.18` | pass |
| `gpu.sar.omega_k.f32` | `512x512` | `MPSG.L0.ev,MPSG.L1.ev` | `860.0 us` | `366.2 us` | **2.35x** (`2.263-3.616`) | **2.17x** | `11.44` | pass |
| `gpu.sar.omega_k.f32` | `1024x1024` | `MPSG.L1.ev,MPSG.L0.ev` | `1.72 ms` | `528.6 us` | **3.25x** (`3.215-3.259`) | **3.13x** | `31.74` | pass |
| `gpu.sar.omega_k.f32` | `2048x1024` | `MPSG.exL0.ev,MPSG.L1.ev` | `3.45 ms` | `1.21 ms` | **2.84x** (`2.846-2.917`) | **2.80x** | `27.71` | pass |
| `gpu.sar.omega_k.f32` | `2048x2048` | `MPSG.exL0.ev,MPSG.L1.ev` | `6.85 ms` | `2.73 ms` | **2.50x** (`2.501-2.505`) | **2.50x** | `24.53` | pass |
| `gpu.sar.pga_autofocus.f32` | `512x512x6` | `MPSG.exL0.ev` | `1.83 ms` | `1.02 ms` | **1.80x** (`1.793-1.812`) | **1.84x** | `4.13` | pass |
| `gpu.sar.pga_autofocus.f32` | `1024x1024x6` | `MPSG.exL0.ev,MPSG.L0.ev,MPSG.L1.ev` | `5.82 ms` | `2.49 ms` | **2.34x** (`2.310-2.345`) | **2.33x** | `6.73` | pass |
| `gpu.sar.pga_autofocus.f32` | `2048x1024x6` | `MPSG.L1.ev,MPSG.exL1.ev,MPSG.L0.ev` | `12.08 ms` | `6.22 ms` | **1.94x** (`1.936-1.958`) | **1.94x** | `5.38` | pass |
| `gpu.sar.pga_autofocus.f32` | `2048x2048x6` | `MPSG.exL0.ev,MPSG.L1.ev` | `25.66 ms` | `10.67 ms` | **2.40x** (`2.399-2.404`) | **2.40x** | `6.28` | pass |
| `sar.hetero.insar_unwrap.f32` | `512x512` | `MPSG.L1.ev,MPSG.L0.ev` | `4.44 ms` | `1.73 ms` | **2.56x** (`2.558-2.591`) | **2.58x** | `3.63` | pass |
| `sar.hetero.insar_unwrap.f32` | `1024x1024` | `MPSG.L1.ev,MPSG.L0.ev,MPSG.exL0.ev` | `15.82 ms` | `5.93 ms` | **2.67x** (`2.668-2.721`) | **2.70x** | `4.25` | pass |
| `sar.hetero.insar_unwrap.f32` | `2048x1024` | `MPSG.exL1.ev,MPSG.L1.ev` | `34.81 ms` | `12.46 ms` | **2.79x** (`2.772-2.812`) | **2.79x** | `4.03` | pass |
| `sar.hetero.insar_unwrap.f32` | `2048x2048` | `MPSG.exL0.ev,MPSG.L1.ev` | `79.37 ms` | `25.85 ms` | **3.07x** (`2.966-3.122`) | **3.11x** | `3.83` | pass |

## 20-Shape Deterministic Survey (`seed=144`, `--reps 3`)

All 20 non-default shapes (including odd azimuth/range counts, non-power-of-two
range swaths, rectangular 2D spectra, and varied PGA iteration counts) pass
verification (`20/20`) and beat the fastest Apple baseline on all 20 points.

| # | Case | Size | Base | Base | Ours | Ratio | Ours GB/s |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `sar.hetero.range_compress.f32` | `2349x700` | `MPSG.L0.ev` | `813.5 us` | `384.9 us` | **2.11x** | `68.36` |
| 2 | `sar.hetero.range_compress.f32` | `2373x700` | `vDSP.10c` | `1.25 ms` | `600.1 us` | **2.09x** | `44.29` |
| 3 | `sar.hetero.range_compress.f32` | `1207x3000` | `MPSG.L1.ev` | `1.65 ms` | `575.9 us` | **2.87x** | `100.60` |
| 4 | `sar.hetero.range_compress.f32` | `2137x700` | `vDSP.10c` | `1.12 ms` | `569.9 us` | **1.97x** | `42.00` |
| 5 | `sar.hetero.backproject.f32` | `611x701x320` | `vForce.10c` | `41.05 ms` | `5.58 ms` | **7.35x** | `1.16` |
| 6 | `sar.hetero.backproject.f32` | `433x669x384` | `vForce.10c` | `34.64 ms` | `5.29 ms` | **6.55x** | `0.96` |
| 7 | `sar.hetero.backproject.f32` | `329x419x224` | `vForce.10c` | `9.69 ms` | `1.96 ms` | **4.95x** | `1.31` |
| 8 | `sar.hetero.backproject.f32` | `231x671x128` | `vForce.10c` | `6.05 ms` | `1.48 ms` | **4.08x** | `1.61` |
| 9 | `gpu.sar.backproject.f32` | `439x709x256` | `vForce.10c` | `24.28 ms` | `3.70 ms` | **6.56x** | `1.29` |
| 10 | `gpu.sar.backproject.f32` | `435x457x128` | `vForce.10c` | `8.03 ms` | `1.26 ms` | **6.38x** | `2.31` |
| 11 | `gpu.sar.backproject.f32` | `601x279x384` | `vForce.10c` | `25.59 ms` | `3.14 ms` | **8.16x** | `1.15` |
| 12 | `gpu.sar.omega_k.f32` | `1024x512` | `MPSG.exL0.ev` | `1.40 ms` | `544.2 us` | **2.57x** | `15.41` |
| 13 | `gpu.sar.omega_k.f32` | `512x1024` | `MPSG.exL0.ev` | `1.04 ms` | `386.5 us` | **2.68x** | `21.71` |
| 14 | `gpu.sar.omega_k.f32` | `2048x512` | `MPSG.exL0.ev` | `1.72 ms` | `582.7 us` | **2.95x** | `28.79` |
| 15 | `gpu.sar.pga_autofocus.f32` | `2048x477x8` | `MPSG.exL0.ev` | `7.43 ms` | `5.31 ms` | **1.40x** | `2.94` |
| 16 | `gpu.sar.pga_autofocus.f32` | `2048x695x5` | `MPSG.L0.ev` | `6.72 ms` | `4.13 ms` | **1.63x** | `5.51` |
| 17 | `gpu.sar.pga_autofocus.f32` | `2048x921x5` | `MPSG.L0.ev` | `9.13 ms` | `5.00 ms` | **1.82x** | `6.03` |
| 18 | `sar.hetero.insar_unwrap.f32` | `1024x512` | `MPSG.L1.ev` | `8.01 ms` | `3.01 ms` | **2.66x** | `4.18` |
| 19 | `sar.hetero.insar_unwrap.f32` | `256x1024` | `MPSG.L0.ev` | `4.47 ms` | `1.90 ms` | **2.35x** | `3.31` |
| 20 | `sar.hetero.insar_unwrap.f32` | `1024x2048` | `MPSG.exL1.ev` | `34.42 ms` | `12.57 ms` | **2.74x** | `4.00` |

## 30-Second Sustained Thermal Holds (`6 x 5s` Windows, `info = NULL`)

| Workload | Shape | W1 (GB/s) | W2 | W3 | W4 | W5 | W6 (GB/s) | Drift (W6 vs W1) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sar.hetero.range_compress.f32` | `4096x2048` | `129.89` | `85.14` | `129.33` | `128.24` | `127.04` | `126.96` | `-2.26%` |
| `sar.hetero.backproject.f32` | `1024x1024x256` | `1.27` | `1.26` | `1.26` | `1.26` | `1.26` | `1.25` | `-1.55%` |
| `gpu.sar.omega_k.f32` | `2048x2048` | `24.17` | `24.24` | `24.16` | `24.13` | `24.16` | `24.19` | `+0.08%` |
| `sar.hetero.insar_unwrap.f32` (3x3 ml, P=32, 8 WLS) | `2048x2048` | `5.12` | `5.13` | `5.13` | `5.12` | `5.14` | `5.09` | `-0.49%` |
