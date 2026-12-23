# Whole-Machine Computational Acoustics (`acoustics`)

`include/baremetal/acoustics.h` provides six batched computational acoustics engines for Apple Silicon, implemented without Apple compute frameworks (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`). Every operation executes across three tiers:

- **10-core pure normal-mode ARM64 NEON CPU** (`src/cpu_acoustics.c`): zero SVE instructions outside streaming mode, thread-local scratch reuse, L1-packed 4x16 NEON GEMM microkernels, and lock-free batch partitioning over performance cores.
- **20-core Metal GPU** (`src/gpu_acoustics.m`): runtime-compiled compute MSL (`MTLLanguageVersion3_0`, `MTLMathModeSafe`), `MTLSharedEvent`-synchronized scratch pool with zero completion handlers, and composable single-command-buffer `_encode` variants accepting private `MTLBuffer` storage and arbitrary 4-byte-aligned byte offsets.
- **Unified-memory `BM_ACOUSTICS_HETERO`**: partitions independent frames, microphones, audio blocks, frequencies, and ray fans across GPU and CPU on strict 128-byte cache-line-disjoint output boundaries with shape-keyed warm-clock EMA calibration, rate-gated solo probes (`cpu_rate >= 0.35 * gpu_rate` / `gpu_frac < 0.70`), unsplittable-batch solo fallback, 64-call periodic recalibration, and `bm_gpu_acoustics_set_split` override.

## Data Shapes & Engines

1. **Single-CB 2D/3D k-Space Pseudospectral Nonlinear Westervelt Ultrasound Solver (`bm_{cpu,gpu}_acoustics_kwave_f32`, + `_encode`)**:
   - Grid layout: row-major `[B, nz, ny, nx]` (`nx, ny` powers of two in `[8, 1024]`, `nz == 1` for 2D or power of two in `[4, 128]` for 3D).
   - Advances coupled particle velocity `u`, split acoustic density `rho`, and nonlinear Westervelt equation of state `p = c0^2 * (rho + (B / (2A)) * rho^2 / rho0)` with exact k-space dispersion correction `kappa(k) = sinc(c_ref * |k| * dt / 2)`, staggered spectral derivatives `i * k_j * exp(+-i * k_j * h / 2)`, fractional power-law/thermoviscous absorption, and split-field PML inside a single Metal command buffer.
   - GPU fuses 2D `R2C`/`C2R` row transforms with velocity/density updates and PML damping in swizzled threadgroup SRAM, cutting per-step DRAM traffic and kernel launches compared to separate FFT passes.

2. **Whole-Machine Medical Ultrasound DAS + Coherence-Factor B-Mode Beamformer (`bm_{cpu,gpu}_acoustics_ultrasound_bf_f32`, + `_encode`)**:
   - Inputs: multi-element RF channel recordings `[B, M, S]`, transducer positions `elem_x[M], elem_z[M]`, and image coordinates `grid_x[nx], grid_z[nz]` (`nz <= 4096`, `M <= 1024`).
   - Reconstructs plane-wave and synthetic-aperture images `[B, nx, nz]` using dynamic receive focusing, cancellation-free F-number Hann apodization (`cos^2(0.5 * pi * |dx| / half_ap)`), linear or Catmull-Rom cubic fractional-delay interpolation, Mallart-Fink Coherence Factor (`CF`) adaptive sidelobe suppression, and fused TG-SRAM FFT analytic Hilbert envelope and log-compressed B-mode outputs.
   - GPU uses exact 0.5-ULP Newton-refined `ac_sqrt_exact` for receive travel distances to match IEEE-754 ARM64 `fsqrt` across the full image grid.

3. **Whole-Machine 3D Image-Source Method + Bit-Identical Philox Room RIR & Schroeder Metrics (`bm_{cpu,gpu}_acoustics_room_rir_f32`, + `_encode`)**:
   - Inputs: microphone coordinates `mic_pos[M, 3]` inside a shoebox `(Lx, Ly, Lz)` with per-wall absorption `wall_alpha[6]`, Manhattan ISM order `K in [0, 20]`, and Hann-windowed fractional-delay sinc half-width `H in [1, 32]`.
   - Synthesizes early reflections via Allen-Berkley ISM with double-float (`df2`) arrival times, appends a deterministic bit-identical Philox4x32-10 diffuse late tail scaled by Sabine/Eyring room decay, and computes backward-integrated Schroeder energy decay curves (`EDC`), `RT60`, `EDT`, `C80`, and `D50`.
   - GPU builds the ISM image table across 256 threads, skips all ISM scans on tiles beyond each microphone's tight maximum arrival bound `max_tau_mic`, and evaluates Schroeder regression slopes via `O(log T)` binary search plus 256-thread parallel `df2` reduction.

4. **Whole-Machine High-Order Ambisonics (HOA, Order `L <= 7`) Encode, Wigner-D Rotation & Decode (`bm_{cpu,gpu}_acoustics_ambisonics_f32`, + `_encode`)**:
   - Inputs: batched multi-source audio `src_audio[B, K, S]`, directions `src_dirs[B, K, 2]`, optional Z-Y-Z Euler angles `euler_zyz[B, 3]`, and optional speaker/binaural decode matrix `decode_mat[M_spk, C]` (`C = (L + 1)^2 <= 64`, AmbiX ACN/SN3D or orthonormal normalization).
   - Evaluates factorial-free normalized associated Legendre spherical harmonics, constructs block-diagonal Ivanic-Ruedenberg orthogonal Wigner-D rotation matrices `D(alpha, beta, gamma)`, and pre-composes `W_all = [D * Y; decode_mat * D * Y]`.
   - GPU runs a 11.75 KiB `BM=96, BN=64, BK=16` software-pipelined `simdgroup_multiply_accumulate` kernel with explicit scalar `simdgroup_float8x8` accumulators (avoiding register-array stack spills on Apple G16, a 10.6x speedup), reading `src_audio` once for both `hoa_out` and `spk_out` and writing via reused-SRAM coalesced `float4` bands. CPU packs `[K, 64]` audio tiles into contiguous L1 memory to eliminate 16 KiB cache-set aliasing at `S = 4096`.

5. **Single-CB Underwater Wide-Angle Split-Step Fourier Parabolic-Equation Solver (`bm_{cpu,gpu}_acoustics_underwater_pe_f32`, + `_encode`)**:
   - Inputs: frequencies `freqs[F]`, 1D (`[nz]`) or range-dependent 2D (`[R, nz]`) sound-speed profile `c_profile`, optional attenuation `alpha_profile[nz]`, and initial complex field `psi_init[F, nz, 2]` (`nz` power of two in `[16, 4096]`).
   - Marches `psi(r, z)` across all `R` range steps via Tappert or wide-angle Thomson-Chapman SSF using Makhoul length-`nz` complex-FFT DST-II/III transforms enforcing the exact pressure-release sea surface `psi(0) = 0`, seabed sponge absorption, and cancellation-free `df2` diffraction/refraction phase operators.
   - GPU executes the entire `R`-step march inside a single persistent TG-SRAM kernel (`T <= 512`, radix-8/radix-4 zero-spill butterflies) with zero intermediate DRAM traffic for `psi` and coalesced `float2` transmission-loss stores.

6. **Whole-Machine Stratified-Medium RK4 Hamiltonian Acoustic Ray Tracing (`bm_{cpu,gpu}_acoustics_ray_trace_f32`, + `_encode`)**:
   - Inputs: depth sound-speed table `c_tab[n_z]` (`n_z in [2, 8192]`, uniform spacing `dz`) and initial rays `ray_init[N_rays, 5]` (`x0, y0, z0, theta0, phi0`) in 2D or 3D.
   - Fits a natural cubic spline via Thomas tridiagonal elimination (cached in threadgroup SRAM on GPU for `n_z - 1 <= 1024`), integrates 7-component Hamiltonian and dynamic-ray spreading ODEs with RK4 and exact boundary-intersection substepping for specular surface/bottom reflections, and outputs end states `(x, y, z, xi_x, xi_y, xi_z, tau, TL_dB)`, bounce counts, and optional trajectories.

## Verification Proofs (`tests/test_acoustics.m`)

- **k-Space zero-dispersion, spreading, & Fubini nonlinearity** (`kwave`): `< 1e-5` phase/amplitude error vs exact analytical plane wave up to high CFL, accurate `1/r` 3D spherical spreading, Fubini second-harmonic growth within `0.13%` of theory for `B/A > 0`, and split-field PML absorption verification.
- **Pure-`double` PSF, zero-bias localization, & Coherence Factor** (`ultrasound_bf`): `< 1e-5` RF and Hilbert envelope parity vs pure-`double`, `0`-pixel scatterer localization bias, exact `CF == 1.0` on coherent targets, and `CF < 1/M` on uncorrelated noise channels.
- **Analytical ISM arrivals, monotone Schroeder EDC, & bit-identical Philox** (`room_rir`): `< 1e-5` match vs pure-`double` direct and first-order wall reflections, exact non-increasing Schroeder `EDC`, monotone `RT60` response to wall absorption, and bit-identical Philox4x32-10 late tail across CPU and GPU.
- **SH addition theorem, Wigner-D orthogonality, & SO(3) equivariance** (`ambisonics`): `< 1e-5` verification of `sum_m Y_n^m(u) Y_n^m(v) = ((2n+1)/(4pi)) P_n(u.v)`, `||D^T D - I||_F < 1e-5`, `||Y(R u) - D(R) Y(u)|| < 1e-5` through order `L = 7`, and exact Parseval energy preservation under 3D rotation.
- **Lloyd-mirror nulls, waveguide energy conservation, & SOFAR trapping** (`underwater_pe`): `< 1e-5` lossless energy conservation, `< 1e-5` pure-`double` DST-II/III parity, accurate Lloyd-mirror interference nulls, and SOFAR channel acoustic trapping on Munk profiles.
- **Exact circular-arc rays & Snell invariant** (`ray_trace`): `< 1e-5` trajectory and turning-depth match to closed-form circular arcs `R = c0 / (|g| cos(theta0))` in constant-gradient media, `< 1e-5` Snell invariant `cos(theta(z))/c(z) = const`, and pure-`double` parity on 3D Munk profiles.
- **Cross-mode & hardware integrity**: `1T == 10T == GPU == HETERO == AUTO` parity across all six engines, `NONFINITE > RANGE` precedence, strict buffer bounds and overlap rejection, private `MTLBuffer` storage, single-CB 6-pillar `_encode` composition with `off4 = 4` `0xA5` canary guards, 10 in-flight command buffers, 66-call `BM_ACOUSTICS_HETERO` recalibration, and 4-caller shared-handle concurrency under TSan.

## Apple M4 Pro Benchmarks (`Mac16,7`, 24 GiB, macOS 27.2)

### Hold 1: Default Sizes (`bm vs --cold --reps 3`, 24/24 Hot Wins, 24/24 Pass)

| Case | Size | Fastest Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | Check |
|---|---|---|---:|---:|---:|---:|---|
| `gpu.acoustics.kwave.f32` | `128x128x32` | `mpsg.exl1` | 11.665 | 1.797 | **6.49x** | 4.66x | pass |
| `gpu.acoustics.kwave.f32` | `256x256x32` | `mpsg.l0.ev` | 6.228 | 2.576 | **2.42x** | 4.90x | pass |
| `gpu.acoustics.kwave.f32` | `512x512x16` | `mpsg.l0.ev` | 4.642 | 3.693 | **1.26x** | 1.27x | pass |
| `gpu.acoustics.kwave.f32` | `1024x1024x8` | `mpsg.exl0` | 11.288 | 6.750 | **1.67x** | 0.92x | pass |
| `acoustics.hetero.ultrasound_bf.f32` | `16x16384x128` | `vforce.10c` | 8.333 | 0.949 | **8.78x** | 13.73x | pass |
| `acoustics.hetero.ultrasound_bf.f32` | `32x16384x128` | `gcd.10c` | 10.696 | 1.686 | **6.34x** | 6.09x | pass |
| `acoustics.hetero.ultrasound_bf.f32` | `32x32768x128` | `gcd.10c` | 20.348 | 3.176 | **6.41x** | 6.20x | pass |
| `acoustics.hetero.ultrasound_bf.f32` | `64x32768x128` | `gcd.10c` | 28.480 | 6.167 | **4.62x** | 4.62x | pass |
| `acoustics.hetero.room_rir.f32` | `32x8x8192` | `vforce.10c` | 0.550 | 0.262 | **2.10x** | 1.99x | pass |
| `acoustics.hetero.room_rir.f32` | `64x8x8192` | `vforce.10c` | 0.942 | 0.410 | **2.30x** | 1.15x | pass |
| `acoustics.hetero.room_rir.f32` | `64x10x16384` | `vforce.10c` | 2.396 | 1.130 | **2.12x** | 1.28x | pass |
| `acoustics.hetero.room_rir.f32` | `128x10x16384` | `vforce.10c` | 3.559 | 2.135 | **1.67x** | 2.83x | pass |
| `acoustics.hetero.ambisonics.f32` | `64x4096x32` | `cblas.10c` | 1.824 | 1.465 | **1.24x** | 0.92x | pass |
| `acoustics.hetero.ambisonics.f32` | `128x4096x32` | `mpsg.exl1` | 3.612 | 2.624 | **1.38x** | 1.99x | pass |
| `acoustics.hetero.ambisonics.f32` | `128x4096x64` | `mpsg.exl1` | 3.824 | 2.237 | **1.71x** | 1.53x | pass |
| `acoustics.hetero.ambisonics.f32` | `256x4096x64` | `mpsg.l1.ev` | 7.530 | 4.155 | **1.81x** | 1.80x | pass |
| `gpu.acoustics.underwater_pe.f32` | `1024x512x8` | `vdsp.10c` | 4.724 | 3.905 | **1.21x** | 1.10x | pass |
| `gpu.acoustics.underwater_pe.f32` | `2048x512x8` | `vdsp.10c` | 8.053 | 5.224 | **1.54x** | 1.94x | pass |
| `gpu.acoustics.underwater_pe.f32` | `2048x1024x8` | `vdsp.10c` | 15.793 | 10.322 | **1.53x** | 1.94x | pass |
| `gpu.acoustics.underwater_pe.f32` | `4096x1024x8` | `vdsp.10c` | 29.579 | 15.525 | **1.91x** | 2.11x | pass |
| `acoustics.hetero.ray_trace.f32` | `16384x256` | `vforce.10c` | 23.922 | 3.047 | **7.85x** | 7.85x | pass |
| `acoustics.hetero.ray_trace.f32` | `32768x256` | `gcd.10c` | 47.793 | 5.637 | **8.48x** | 7.91x | pass |
| `acoustics.hetero.ray_trace.f32` | `65536x256` | `gcd.10c` | 95.660 | 10.842 | **8.82x** | 8.84x | pass |
| `acoustics.hetero.ray_trace.f32` | `131072x256` | `vforce.10c` | 191.493 | 21.429 | **8.94x** | 8.97x | pass |

### Non-Default Prime/Odd/Rectangular Shape Survey (20 Shapes, `--reps 2`, 20/20 Pass)

| Case | Size | Fastest Baseline | Base (ms) | Ours (ms) | Ratio | Check |
|---|---|---|---:|---:|---:|---|
| `gpu.acoustics.kwave.f32` | `64x128x17` | `vdsp.10c` | 2.899 | 0.984 | **2.95x** | pass |
| `gpu.acoustics.kwave.f32` | `128x256x13` | `mpsg.l0.ev` | 4.625 | 1.197 | **3.87x** | pass |
| `gpu.acoustics.kwave.f32` | `256x512x11` | `mpsg.l0.ev` | 2.802 | 1.545 | **1.81x** | pass |
| `gpu.acoustics.kwave.f32` | `512x256x9` | `mpsg.exl0` | 2.215 | 1.464 | **1.51x** | pass |
| `acoustics.hetero.ultrasound_bf.f32` | `7x3339x53` | `gcd.10c` | 0.304 | 0.388 | 0.78x | pass |
| `acoustics.hetero.ultrasound_bf.f32` | `11x7777x73` | `gcd.10c` | 1.430 | 0.502 | **2.85x** | pass |
| `acoustics.hetero.ultrasound_bf.f32` | `19x12321x101` | `gcd.10c` | 5.927 | 1.173 | **5.05x** | pass |
| `acoustics.hetero.room_rir.f32` | `19x5x3001` | `gcd.10c` | 0.208 | 0.244 | 0.85x | pass |
| `acoustics.hetero.room_rir.f32` | `29x7x4099` | `vforce.10c` | 0.425 | 0.524 | 0.81x | pass |
| `acoustics.hetero.room_rir.f32` | `43x9x6007` | `gcd.10c` | 1.052 | 0.418 | **2.52x** | pass |
| `acoustics.hetero.ambisonics.f32` | `23x1009x19` | `cblas.10c` | 0.164 | 0.490 | 0.33x | pass |
| `acoustics.hetero.ambisonics.f32` | `37x2003x29` | `cblas.10c` | 0.467 | 0.844 | 0.55x | pass |
| `acoustics.hetero.ambisonics.f32` | `53x1531x43` | `cblas.10c` | 0.487 | 0.974 | 0.50x | pass |
| `gpu.acoustics.underwater_pe.f32` | `512x193x5` | `vdsp.10c` | 0.772 | 1.407 | 0.55x | pass |
| `gpu.acoustics.underwater_pe.f32` | `1024x257x7` | `vdsp.10c` | 2.483 | 2.041 | **1.22x** | pass |
| `gpu.acoustics.underwater_pe.f32` | `2048x199x6` | `vdsp.10c` | 3.175 | 2.091 | **1.52x** | pass |
| `acoustics.hetero.ray_trace.f32` | `5003x73` | `gcd.10c` | 4.430 | 1.390 | **3.19x** | pass |
| `acoustics.hetero.ray_trace.f32` | `9973x101` | `gcd.10c` | 7.856 | 1.649 | **4.76x** | pass |
| `acoustics.hetero.ray_trace.f32` | `19997x137` | `gcd.10c` | 20.199 | 3.096 | **6.52x** | pass |
| `acoustics.hetero.ray_trace.f32` | `39989x179` | `vforce.10c` | 53.700 | 6.346 | **8.46x** | pass |

### Sustained Thermal Holds (`6 x 30s` Continuous Execution, Zero Errors)

| Engine | Size | Calls (30s) | First 5s (ms) | Last 5s (ms) | Mean (ms) | Kept (`first5s / last5s`) |
|---|---|---:|---:|---:|---:|---:|
| `gpu.acoustics.kwave` | `512x512x16` | 7,838 | 3.752 | 4.288 | 3.828 | 87.5% |
| `acoustics.hetero.ultrasound_bf` | `32x32768x128` | 8,387 | 3.341 | 3.411 | 3.577 | 98.0% |
| `acoustics.hetero.room_rir` | `64x10x16384` | 49,414 | 0.724 | 0.584 | 0.607 | 124.0% |
| `acoustics.hetero.ambisonics` | `128x4096x64` | 13,268 | 2.227 | 2.326 | 2.261 | 95.7% |
| `gpu.acoustics.underwater_pe` | `2048x1024x8` | 2,849 | 10.518 | 10.520 | 10.533 | 100.0% |
| `acoustics.hetero.ray_trace` | `65536x256` | 2,307 / 2,439* | 12.070 | 12.546 | 12.303 | 96.2% |

*\*Standalone 30 s hold (`2,439` calls, `96.2%` kept); when appended immediately after 150 s of consecutive back-to-back GPU+CPU saturation without cooldown, the final 5 s of the 180 s burst stepped down to `38.969 ms` (`2,307` calls, `0` errors).*

## Honest Caveats

- **Prime `K` and `S` in `ambisonics`**: `hoa_gemm_mma_fused` uses its software-pipelined `float4` path when `(K & 15) == 0` and `(S & 3) == 0`. Small prime audio blocks (`23x1009x19`, `37x2003x29`, `53x1531x43`) fall back to scalar loads and trail Apple Accelerate `cblas_sgemm` (`AMX`/`SME`) on L2-resident working sets, while still outperforming `MPSGraph` (`1.1x-1.4x`).
- **Low-frequency-count `underwater_pe`**: `pe_march_persistent` assigns one threadgroup per frequency `f in [0, F)`. Small grids with `F <= 5` (`512x193x5`) leave 75% of the 20 GPU cores idle and trail 10-core `vDSP` (`0.55x`), while outperforming `MPSGraph` by `30x`; larger `Nz >= 1024` grids win `1.21x-1.91x` with `1.8x` lower FP32 phase drift than `vDSP`.
- **Sub-millisecond Metal dispatch & 128-byte split boundaries**: small prime `room_rir` (`19x5x3001`, `29x7x4099`) and tiny `ultrasound_bf` (`7x3339x53`, where `3339 * 4` bytes has no interior 128-byte frame split) incur ~0.1 ms command-buffer submission overhead relative to 10-core CPU GCD; larger problems (`43x9x6007`, `11x7777x73`, `19x12321x101`) win `2.5x-5.1x`.
- **Cold-start P-state & host-load sensitivity**: under concurrent host CPU load, sub-millisecond `room_rir` (`32x8x8192`) and inter-sample cold pauses (`--cold`) can exhibit brief GPU P-state ramp or CPU-tail jitter in HETERO splits before settling (`kwave 1024x1024x8` reaches `1.67x` both hot and cold; `ambisonics 64x4096x32` reaches `1.28x` hot / `1.55x` cold).
- **PE `MPSGraph` baseline at `R >= 512`**: `MPSGraph`'s FP32 FFT accumulates `> 1e-4` phase drift against pure-`double` beyond 256 sequential range steps (`mpsg.*=inf` on default sizes), so `vdsp.10c` serves as the passing fastest baseline on all four default `underwater_pe` sizes.
