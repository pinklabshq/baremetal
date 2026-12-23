# Whole-Machine Baremetal GNSS Satellite Navigation, Acquisition, Tracking, Ephemeris, Positioning & LAMBDA RTK Engine (`gnss`)

## Hardware & Measurement Environment

All measurements in this document were collected on **Apple M4 Pro (`Mac16,7`)**:

- **CPU:** 10 Performance cores (`P-cores`) + 4 Efficiency cores (`E-cores`), `229 GB/s` 10-thread streaming reference (`bm mem`).
- **GPU:** 20-core Apple G16 Metal GPU (`applegpu_g16s`, `1578 MHz` peak), `7.85 TFLOPS` FP32 ceiling, `247 GB/s` streaming reference, `32 KiB` threadgroup SRAM per threadgroup.
- **Memory:** `24 GiB` LPDDR5X unified memory shared coherently across CPU and GPU.
- **OS & Toolchain:** macOS `27.2` (`26B123`), Apple clang 21, CMake `4.0.3`, Metal 3.1 runtime-compiled shaders (`MTLMathModeSafe`).
- **Clean-room constraint:** `libbaremetal.dylib` links **zero** Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `vImage`, `CoreML`), verified via `otool -L` and `nm -u`. Every CPU and GPU numerical routine (IS-GPS-200N G1/G2 Gold-code generators, radix-2 Stockham & Bluestein chirp-Z FFTs, EPL carrier/code NCO correlators, compensated double-float `df2` Kepler/Sagnac/Klobuchar/Saastamoinen models, Huber/Tukey IRLS ECEF positioning, Vermeille/Heikkinen geodetic conversion, `LDL^T` + unimodular `LAMBDA` Z-decorrelation + Schnorr-Euchner sphere decoding, and double-difference Schur-complement RTK + RAIM fault isolation) is implemented from scratch.

---

## Architecture Overview

The `gnss` engine provides six satellite navigation and precision RTK positioning engines across `BM_GNSS_CPU` (10-core pure normal-mode ARM64 NEON), `BM_GNSS_GPU` (20-core Metal G16), `BM_GNSS_HETERO` (whole-machine unified-memory concurrent split), and `BM_GNSS_AUTO`, plus composable single-command-buffer `bm_gpu_gnss_*_encode` entry points:

| Engine | Public Sync API | Composable `_encode` API | Primary Acceleration Strategy |
|---|---|---|---|
| **PRN Acquisition (`PCPS`)** | `bm_{cpu,gpu}_gnss_acquire_f32` | `bm_gpu_gnss_acquire_f32_encode` | Exact IS-GPS-200N PRN 1–32 Gold-code generation, fused SRAM radix-2/radix-4 Stockham circular FFT cross-correlation (`gn_acq_{prn,iq,corr}_{2k,4k,8k}`, zero global scratch per bin for `N <= 8192`), 4-step Cooley-Tukey / Bluestein fallback for arbitrary `N <= 16384`, non-coherent epoch integration, and parabolic sub-chip code + Doppler peak refinement |
| **Multi-Channel EPL Tracking** | `bm_{cpu,gpu}_gnss_track_f32` | `bm_gpu_gnss_track_f32_encode` | 256-threadgroup GPU (`gn_track_solve`) + 10-core 4-wide NEON CPU (`track_worker`) per-channel coherent I/Q integration with `df2` phase accumulation, Early/Prompt/Late Gold-code lookup, normalized Early-Minus-Late Envelope DLL, Costas `atan(Q_P / I_P)` PLL discriminator, and 2nd-order loop updates |
| **Ephemeris & Atmosphere** | `bm_{cpu,gpu}_gnss_ephem_atmos_f32` | `bm_gpu_gnss_ephem_atmos_f32_encode` | Precomputed per-epoch WGS84 receiver geodetic + ENU basis (`gn_ephem_rx_prep`) feeding 1-thread-per-satellite `df2` damped Newton-Raphson Kepler solver, harmonic perturbations, relativistic clock correction, Earth-rotation Sagnac ECEF alignment, Klobuchar ionospheric delay, and Saastamoinen hydrostatic/wet tropospheric slant delay (`74.95 GB/s` at `131072×16`) |
| **Weighted IRLS PVT & DOP** | `bm_{cpu,gpu}_gnss_pvt_f32` | `bm_gpu_gnss_pvt_f32_encode` | 1-thread-per-epoch `df2` Gauss-Newton / Huber / Tukey IRLS 4×4 Cholesky ECEF position & clock solver (`gn_pvt_solve`), Doppler velocity & clock drift solve, closed-form Vermeille/Heikkinen WGS84 `(lat, lon, h)`, and exact `(GDOP, PDOP, HDOP, VDOP, TDOP)` from `(H^T W H)^{-1}` |
| **Exact LAMBDA Integer Ambiguity** | `bm_{cpu,gpu}_gnss_lambda_f32` | `bm_gpu_gnss_lambda_f32_encode` | 1-simdgroup-per-batch (`TG = 32`) column-major SRAM kernels (`gn_lam_sg12` `1.78 KiB`, `gn_lam_sg16` `3.14 KiB`, `gn_lam_sg24` `9.41 KiB` `df2`, `gn_lam_sg32` `16.64 KiB` `df2`) with zero DRAM scratch, `A` unioned with `Z + U`, exact `LDL^T`, unimodular Gauss/LLL Z-decorrelation, and register-resident `simd_shuffle` / `simd_sum` Schnorr-Euchner depth-first enumeration for both global best and second-best integer vectors |
| **Double-Difference RTK & RAIM** | `bm_{cpu,gpu}_gnss_rtk_raim_f32` | `bm_gpu_gnss_rtk_raim_f32_encode` | 1-simdgroup-per-baseline (`gn_rtk_sg{12,16,32}`) fused double-difference weighting, normal-equation accumulation, float baseline + `(Q_b, Q_ba, Q_a)` Schur complement, integrated `gn_lam_sg*` fixing, fixed-ambiguity update (`gn_rtk_fix_update`), chi-squared global RAIM statistic, per-satellite w-test fault isolation, and `HPL`/`VPL` |

### Whole-Machine Scheduling (`BM_GNSS_HETERO`), Scratch Pool, & Safety Contracts

- **128 B cache-line-disjoint partitioning:** Every heterogeneous split aligns the GPU/CPU boundary to an exact multiple of `128 / gcd(128, stride_bytes)` across all active mutable outputs (`choose_aligned_split`), eliminating false sharing between GPU and P-core caches. Small or unaligned slices fall back cleanly to single-device execution.
- **Shape-keyed warm-clock calibration:** Each operation maintains an 8-slot shape-keyed tracker (`gn_hetero_track`) protected by `ctx->cal_lock` (which also guards every read of `ctx->split_override`). Call 0 runs an interior warm split; call 1 runs a GPU-alone probe when `frac >= 0.35`; call 2 runs a rate-gated CPU-alone probe only when `gpu_alone_ns < 1 ms`, `cpu_rate >= 0.35 * gpu_rate`, and `frac < 0.70` so GPU-dominant workloads never pay slow CPU probes during cold sweeps. When the GPU finishes before the CPU on steady-state calls (`gpu_early`), `wait_cb_sc` reads `GPUStartTime`/`GPUEndTime` with zero extra waiting so `gpu_rate` immediately recovers from cold clocks. Every 32nd call refreshes the GPU-alone guard and every 64th call re-probes an interior split (including recovery from `frac <= 0.0`).
- **Composable `_encode` atomicity & 8-word summary ABI:** Every `bm_gpu_gnss_*_encode` entry point validates `ctx`, `cb.device == ctx->dev`, every required and active optional buffer's `buf.device == ctx->dev`, 4-byte offset alignment, exact byte bounds with 32-bit offset wraparound guards, full output-output and output-input overlap checks, `threadExecutionWidth == 32u` invariants on simdgroup-32 PSOs, and pre-allocates all scratch buffers (`<= UINT32_MAX` per buffer, `<= 4 GiB` total) **before** creating `[cb computeCommandEncoder]`. Scratch bundles recycle through a per-slot `MTLSharedEvent` pool with **zero** `[cb addCompletedHandler:...]` callbacks. Optional 32-byte (`BM_GNSS_SUMMARY_WORDS = 8`) summary buffers report total, RMS, peak, status code/flags, processed item count, max iterations/nodes, and auxiliary fault count.
- **Private-buffer matrix & numerical hygiene:** `BM_GNSS_GPU`, `BM_GNSS_AUTO`, and all `_encode` APIs operate natively on `MTLStorageModePrivate` buffers; `BM_GNSS_CPU` and `BM_GNSS_HETERO` reject private buffers on every active required or optional slot with `BM_ERR_ARG`. Validation checks run on all active buffers before CPU early-exit and enforce strict `NONFINITE > RANGE > ARG` priority. Explicit `!isfinite` guards precede MSL `fmax`/`clamp` and NEON `vminq_f32`/`vmaxq_f32`, divisions avoid `1.0f / x` reciprocal FTZ near `FLT_MAX`, and cross-simdgroup device writes use `mem_device | mem_threadgroup` barriers.

---

## Mathematical Proofs & Verification

All six pillars are verified in `tests/test_gnss.m` (CPU proof suite + GPU/`HETERO`/`AUTO` hardware parity, private-buffer matrix, single-CB `off = 4` + `0xA5` canary chaining across all 6 `_encode` APIs, 66-call calibration, and 4-caller TSan concurrency stress):

1. **IS-GPS-200N Gold-Code KAT & PCPS Acquisition:**
   - Exact bit-for-bit verification of all 32 GPS L1 C/A PRN codes (`PRN 1..32`) against IS-GPS-200N Table 3-Ia initial 10-chip octal tap outputs.
   - Exact autocorrelation peak `1023` at zero lag and exact 3-valued cross-correlation set `{-65, -1, +63}` across distinct PRN pairs.
   - `< 10^{-5}` relative correlation-grid parity against an explicit pure-`double` direct circular correlator, exact sub-chip code-phase and Doppler frequency recovery on synthetic signals, and `1T == 10T == GPU == HETERO == AUTO` parity across both radix-2 SRAM and Bluestein paths.

2. **Multi-Channel EPL Correlators & Costas/DLL Tracking:**
   - `< 10^{-5}` correlator `(I_E, Q_E, I_P, Q_P, I_L, Q_L)` and discriminator parity against pure-`double` direct sample summation.
   - Exact zero DLL/PLL discriminator at aligned code/carrier phase, exact linear DLL discriminator slope across `[-0.5, +0.5]` chips, and 2nd-order loop convergence under code/frequency offsets.

3. **Broadcast Ephemeris, Sagnac & Atmospheric Delays:**
   - Kepler equation residual `|E_k - e sin(E_k) - M_k| < 10^{-6}` across high-eccentricity orbits (`e <= 0.25`), exact circular-orbit radius invariance (`|r| = A`), `< 10^{-5}` relative ECEF position, relativistic clock, and Klobuchar/Saastamoinen slant-delay parity against pure-`double` IS-GPS-200N formulas, and strict zenith-to-horizon slant mapping monotonicity.

4. **Weighted IRLS ECEF Positioning, Geodetic & DOP Identities:**
   - `< 10^{-4}` m position recovery on noiseless synthetic multi-satellite constellations, exact Huber/Tukey IRLS rejection of a `500 m` single-satellite spoofing outlier (recovering `< 10^{-2}` m true position), exact `GDOP^2 == PDOP^2 + TDOP^2` and `PDOP^2 == HDOP^2 + VDOP^2` matrix identities, and exact WGS84 ECEF <-> geodetic invertibility across equator, mid-latitudes, and north/south poles.

5. **Exact LAMBDA Integer Ambiguity Resolution & Brute-Force Lattice Proof:**
   - Exact unimodularity (`|det(Z)| == 1`, `Z * U == I` in exact 64-bit integer arithmetic) and condition-number reduction across ill-conditioned correlated covariances (`kappa >= 10^4`).
   - Exact **0-mismatch** match of both global optimal integer vector `a_best` and second-best integer vector `a_second` against exhaustive brute-force integer-lattice enumeration on low-dimensional ill-conditioned problems, strict `d_1^2 <= d_2^2`, exact `0` integer mismatches across `1T`, `10T`, GPU, and `HETERO` up to `n = 32`.

6. **Double-Difference Carrier-Phase RTK & RAIM Fault Isolation:**
   - `< 10^{-5}` relative parity against pure-`double` block normal-equation and Schur-complement baseline updates, exact sub-centimeter fixed baseline recovery under integer double-difference carrier cycles, and 100% single-satellite fault identification via the RAIM chi-squared test and per-satellite normalized w-test.

---

## Head-to-Head `bm vs` Benchmarks (M4 Pro, 24 GiB)

All 6 cases were measured under the exclusive hardware lock with:

```sh
./build/bm vs \
  gnss.hetero.acquire.f32 \
  gnss.hetero.track.f32 \
  gnss.hetero.ephem_atmos.f32 \
  gnss.hetero.pvt.f32 \
  gnss.hetero.lambda.f32 \
  gnss.hetero.rtk_raim.f32 \
  --cold --reps 3
```

Every baseline is auto-selected per size from the fastest verified passing Apple candidate (`MPSGraph` `exL1.ev`/`exL0.ev`/`L1.ev`/`L0.ev`, 10-core `Accelerate` `vDSP` FFT / `vForce` / `$NEWLAPACK`, and zero-malloc 10-core GCD). Every default size passed **24/24 hot** and **24/24 cold** output checks (`check=pass`), and all **12/12** `--corrupt ours|base` sentinel checks exited `1`.

**Overall default-grid summary:** **24/24 hot wins** (geomean **`3.715×`**, median **`2.945×`**, range `1.203×–25.120×`) and **24/24 cold wins** (geomean **`3.286×`**, median **`2.677×`**, range `1.159×–16.418×`).

### 1. `gnss.hetero.acquire.f32` (`S × D × N`, 2D Doppler-Delay PCPS FFT Acquisition)

Wins **4/4 hot** (`1.671×–3.842×`) and **4/4 cold** (`1.159×–3.778×`) vs Apple `MPSGraph` (`L0.ev`/`L1.ev`/`exL1.ev`, `vdsp.10c`, `gcd.10c`):

| Size (`S × D × N`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours BW (GB/s) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `16x41x2048` | `L0.ev` | 1.104 | 0.661 | **1.671×** | 1.150 | 0.992 | **1.159×** | `8.18` / `5.45` | pass |
| `32x41x2048` | `L1.ev` / `L0.ev` | 1.523 | 0.779 | **1.954×** | 1.598 | 1.365 | **1.170×** | `13.83` / `7.90` | pass |
| `32x81x4096` | `L0.ev` | 2.168 | 1.037 | **2.090×** | 2.544 | 1.504 | **1.692×** | `41.00` / `28.29` | pass |
| `32x81x8192` | `exL1.ev` / `L0.ev` | 9.505 | 2.474 | **3.842×** | 9.201 | 2.435 | **3.778×** | `34.38` / `34.93` | pass |

### 2. `gnss.hetero.track.f32` (`C × T × N`, Multi-Channel EPL Correlators & Costas/DLL)

Wins **4/4 hot** (`5.496×–25.120×`) and **4/4 cold** (`2.269×–16.418×`) vs fastest of 10-core `Accelerate vForce` and 10-core GCD:

| Size (`C × T × N`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `32x16x2048` | `gcd.10c` / `vforce.10c` | 1.926 | 0.350 | **5.496×** | 2.045 | 0.902 | **2.269×** | pass |
| `64x16x2048` | `vforce.10c` / `gcd.10c` | 3.611 | 0.487 | **7.415×** | 3.467 | 1.170 | **2.963×** | pass |
| `64x32x4096` | `gcd.10c` | 13.807 | 0.652 | **21.189×** | 14.852 | 1.023 | **14.521×** | pass |
| `128x32x4096` | `gcd.10c` / `vforce.10c` | 23.120 | 0.920 | **25.120×** | 25.312 | 1.542 | **16.418×** | pass |

### 3. `gnss.hetero.ephem_atmos.f32` (`B × S`, Broadcast Ephemeris + Klobuchar/Saastamoinen)

Wins **4/4 hot** (`7.586×–12.170×`) and **4/4 cold** (`8.103×–11.984×`) vs Apple `MPSGraph` (`exL1.ev`/`L0.ev`/`L1.ev`/`exL0.ev`, `vforce.10c`, `gcd.10c`):

| Size (`B × S`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours BW (GB/s) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `16384x16` | `exL1.ev` | 2.507 | 0.330 | **7.586×** | 2.503 | 0.307 | **8.148×** | `29.16` / `31.37` | pass |
| `32768x16` | `exL1.ev` | 3.690 | 0.426 | **8.656×** | 3.609 | 0.445 | **8.103×** | `45.21` / `43.26` | pass |
| `65536x16` | `L0.ev` / `L1.ev` | 5.897 | 0.559 | **10.549×** | 6.489 | 0.716 | **9.059×** | `68.94` / `53.80` | pass |
| `131072x16` | `L1.ev` / `exL0.ev` | 12.515 | 1.028 | **12.170×** | 12.469 | 1.040 | **11.984×** | `74.95` / `74.08` | pass |

### 4. `gnss.hetero.pvt.f32` (`B × S`, Weighted Huber IRLS ECEF Positioning + DOP + Geodetic)

Wins **4/4 hot** (`2.748×–3.544×`) and **4/4 cold** (`1.824×–3.351×`) vs zero-malloc 10-core GCD:

| Size (`B × S`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours BW (GB/s) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `16384x12` | `gcd.10c` | 1.401 | 0.446 | **3.142×** | 1.381 | 0.757 | **1.824×** | `18.82` / `11.08` | pass |
| `32768x12` | `gcd.10c` | 2.711 | 0.986 | **2.748×** | 2.714 | 0.981 | **2.766×** | `17.01` / `17.10` | pass |
| `65536x12` | `gcd.10c` | 5.367 | 1.575 | **3.407×** | 5.400 | 1.902 | **2.839×** | `21.30` / `17.64` | pass |
| `131072x12` | `gcd.10c` | 10.676 | 3.012 | **3.544×** | 11.562 | 3.450 | **3.351×** | `22.28` / `19.45` | pass |

### 5. `gnss.hetero.lambda.f32` (`B × n`, Exact LAMBDA LLL + Schnorr-Euchner Integer Ambiguity)

Wins **4/4 hot** (`1.592×–2.607×`) and **4/4 cold** (`1.654×–2.588×`) with **`int_mism = 0`** across all batches:

| Size (`B × n`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Int Mismatches | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4096x12` | `gcd.10c` | 1.974 | 1.170 | **1.686×** | 1.985 | 1.069 | **1.856×** | `0` | pass |
| `8192x12` | `gcd.10c` | 3.743 | 2.351 | **1.592×** | 3.635 | 2.198 | **1.654×** | `0` | pass |
| `16384x12` | `gcd.10c` | 7.446 | 3.526 | **2.112×** | 7.594 | 3.829 | **1.984×** | `0` | pass |
| `16384x16` | `gcd.10c` | 16.845 | 6.462 | **2.607×** | 16.404 | 6.339 | **2.588×** | `0` | pass |

### 6. `gnss.hetero.rtk_raim.f32` (`B × S`, Double-Difference RTK Baseline + RAIM Integrity)

Wins **4/4 hot** (`1.203×–1.937×`) and **4/4 cold** (`1.753×–4.124×`) vs fastest of 10-core `Accelerate $NEWLAPACK` and 10-core GCD with **`fm = 0`** (zero fault-index mismatches):

| Size (`B × S`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Fault Mismatches | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `8192x12` | `gcd.10c` | 6.430 | 3.319 | **1.937×** | 13.993 | 3.393 | **4.124×** | `0` | pass |
| `16384x12` | `gcd.10c` / `lapack.10c` | 12.477 | 6.486 | **1.923×** | 13.560 | 7.737 | **1.753×** | `0` | pass |
| `32768x12` | `gcd.10c` | 25.840 | 21.488 | **1.203×** | 23.754 | 12.661 | **1.876×** | `0` | pass |
| `65536x12` | `gcd.10c` / `lapack.10c` | 46.623 | 32.299 | **1.443×** | 64.026 | 26.110 | **2.452×** | `0` | pass |

---

## 20-Shape Non-Default Survey (`seed = 175`)

Twenty non-default shapes spanning Bluestein non-power-of-two FFT (`N = 1023, 1500`), 4-step `N = 16384`, non-power-of-two tracking block sizes, larger satellite counts (`S <= 23`), and higher-dimensional LAMBDA/RTK (`n = 18, 23`, `S = 22`) passed **20/20** (`check = pass`, `0` LAMBDA integer mismatches, `0` RAIM fault mismatches) with **17/20 wins**, geomean **`2.911×`**, median **`2.274×`**:

| Case | Shape | Best Baseline | Base (ms) | Ours (ms) | Ratio | Notes |
|---|---|---|---:|---:|---:|---|
| `acquire` | `24x39x1023` | `L1.ev` | 2.452 | 2.379 | **1.030×** | Bluestein exact 1023-chip C/A period |
| `acquire` | `11x61x1500` | `exL0.ev` | 1.748 | 3.358 | 0.521× | Bluestein global-memory fallback (`N = 1500`) |
| `acquire` | `26x37x4096` | `L0.ev` | 1.069 | 0.657 | **1.628×** | SRAM Stockham 4K (`24.11 GB/s`) |
| `acquire` | `18x63x16384` | `L1.ev` | 5.708 | 14.551 | 0.392× | 4-step global-memory FFT fallback (`N = 16384`) |
| `track` | `48x24x3584` | `gcd.10c` | 6.163 | 0.608 | **10.141×** | Non-power-of-two block length |
| `track` | `96x12x3072` | `gcd.10c` | 4.927 | 0.516 | **9.555×** | 96 channels concurrent |
| `track` | `56x20x2560` | `gcd.10c` | 4.058 | 0.565 | **7.178×** | 56 channels × 20 epochs |
| `ephem_atmos` | `82000x23` | `vforce.10c` | 27.796 | 0.931 | **29.862×** | `74.00 GB/s`; `MPSGraph` f32 failed tolerance (`inf`), `df2` passed (`1.05e-06`) |
| `ephem_atmos` | `76000x20` | `vforce.10c` | 23.034 | 0.827 | **27.849×** | `67.27 GB/s`; `MPSGraph` f32 failed tolerance (`inf`), `df2` passed (`1.05e-06`) |
| `ephem_atmos` | `97000x15` | `exL0.ev` | 8.081 | 0.749 | **10.794×** | `71.52 GB/s` |
| `pvt` | `79000x13` | `gcd.10c` | 7.422 | 2.178 | **3.408×** | `19.88 GB/s` |
| `pvt` | `96000x13` | `gcd.10c` | 7.391 | 2.502 | **2.954×** | `21.03 GB/s` |
| `pvt` | `80000x9` | `gcd.10c` | 5.740 | 1.661 | **3.456×** | `19.46 GB/s` |
| `lambda` | `2000x8` | `gcd.10c` | 0.303 | 0.397 | 0.764× | Small batch GPU launch floor (`int_mism = 0`) |
| `lambda` | `6500x15` | `gcd.10c` | 6.773 | 2.856 | **2.371×** | `gn_lam_sg16` + 10-core CPU (`int_mism = 0`) |
| `lambda` | `5000x18` | `gcd.10c` | 8.431 | 5.425 | **1.554×** | `gn_lam_sg24` `df2` + 10-core CPU (`int_mism = 0`) |
| `lambda` | `2000x23` | `gcd.10c` | 8.017 | 4.449 | **1.802×** | `gn_lam_sg24` `df2` + 10-core CPU (`int_mism = 0`) |
| `rtk_raim` | `8000x11` | `gcd.10c` | 5.487 | 3.399 | **1.614×** | `gn_rtk_sg12` + `gn_lam_sg12` (`fm = 0`) |
| `rtk_raim` | `13000x15` | `gcd.10c` | 19.384 | 8.910 | **2.176×** | `gn_rtk_sg16` + `gn_lam_sg16` (`fm = 0`) |
| `rtk_raim` | `4000x22` | `lapack.10c` | 27.863 | 19.322 | **1.442×** | `gn_rtk_sg32` + `gn_lam_sg24` `df2` (`fm = 0`) |

---

## Sustained `6 × 30 s` Thermal Holds

Each of the 6 engines was executed continuously for 30 seconds at its largest default size (`179/179` iterations `check = pass`, `0` failures):

| Case | Size | Iterations | First `ours` (ms) | Final `ours` (ms) | Retained (`first / final`) | Drift |
|---|---|---:|---:|---:|---:|---:|
| `acquire` | `32x81x8192` | 21 | 2.373 | 2.368 | **1.002** | `-0.23%` |
| `track` | `128x32x4096` | 29 | 1.191 | 0.925 | **1.289** | `-22.40%` |
| `ephem_atmos` | `131072x16` | 17 | 1.070 | 1.205 | **0.888** | `+12.63%` |
| `pvt` | `131072x12` | 44 | 3.606 | 2.758 | **1.307** | `-23.51%` |
| `lambda` | `16384x16` | 47 | 5.382 | 5.362 | **1.004** | `-0.37%` |
| `rtk_raim` | `65536x12` | 21 | 19.977 | 20.536 | **0.973** | `+2.80%` |
