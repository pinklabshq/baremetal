# Whole-Machine Baremetal Numerical Relativity & Gravitational-Wave Astrophysics (`gr`)

`include/baremetal/gr.h` provides six batched numerical relativity and gravitational-wave astrophysics engines for Apple Silicon, implemented with zero Apple compute frameworks (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`). Every operation executes across three tiers:

- **10-core pure normal-mode ARM64 NEON CPU** (`src/cpu_gr.c`): zero SVE instructions outside streaming mode, thread-local scratch reuse, double-precision ODE/C2P arithmetic where cancellation matters, and lock-free batch partitioning over performance cores via `bm_sme_pool_run`.
- **20-core Metal GPU** (`src/gpu_gr.m`): runtime-compiled pure compute MSL (`MTLLanguageVersion3_0`, `MTLMathModeSafe`), per-slot `MTLSharedEvent`-synchronized scratch pool with zero completion handlers, exact 48-bit double-float (`df2`) arithmetic for stiff algebraic solves, and composable single-command-buffer `_encode` variants accepting private `MTLBuffer` storage and arbitrary 4-byte-aligned byte offsets.
- **Unified-memory `BM_GR_HETERO`**: partitions independent ray fans, binary waveform template banks, and neutron-star EOS sweeps across GPU and CPU on strict 128-byte cache-line-disjoint output boundaries with shape-keyed warm-clock EMA calibration, rate-gated solo probes (`cpu_rate >= 0.35 * gpu_rate` / `gpu_frac < 0.70`), unsplittable-batch solo fallback, 64-call periodic recalibration, and `bm_gpu_gr_set_split` override.

## Data Shapes & Engines

1. **Whole-Machine Kerr Black-Hole Null Geodesic Ray-Tracing & Novikov-Thorne Disk Imaging (`bm_{cpu,gpu}_gr_kerr_ray_f32`, + `_encode`)**:
   - Inputs: celestial impact parameters `rays_in[n_rays, 2]` `(alpha, beta)`; outputs: `ray_out[n_rays, 8]` `{r_end, mu_end, phi_end, redshift_g, intensity, ham_err, carter_q, lz}` and optional `status_out[n_rays]` (`ESCAPED`, `CAPTURED`, `DISK`, `MAXSTEPS`).
   - Integrates the first-order Mino-time Hamiltonian equations in inverse radius `u = 1 / r` (`du/dlambda = v_u`, `dmu/dlambda = v_mu`, `dphi/dlambda`) using 4th-order Runge-Kutta with adaptive step `h = step_size / (sqrt(K + 4 M^2) * (1 + M u))`, keeping all potential terms `O(1)` from `r = 1500 M` down to the outer event horizon `r_+ = M + sqrt(M^2 - a^2)`.
   - Equatorial thin-disk crossings (`r_ISCO(M, a, retrograde) <= r <= r_disk_out`) and escape-sphere intersections are located via cubic Hermite root-finding, evaluating exact Bardeen-Press-Teukolsky Keplerian gravitational + Doppler redshift `g` and Novikov-Thorne observed bolometric intensity `I_obs = g^4 F(r)`.

2. **Single-CB 3D 3+1 BSSNOK Vacuum Einstein Evolution & Constraints (`bm_{cpu,gpu}_gr_bssn_f32`, + `_encode`)**:
   - State layout: SoA `[24, nz, ny, nx]` (`nx` fastest, each dimension in `[8, 256]`): `phi`, `g_tilde` (6), `K`, `A_tilde` (6), `Gamma_tilde` (3), lapse `alpha`, shift `beta` (3), and shift driver `B` (3); optional `constraints_out[4, nz, ny, nx]` `{H, M_x, M_y, M_z}`.
   - Advances the conformal-traceless Baumgarte-Shapiro-Shibata-Nakamura vacuum field equations under 1+log Bona-Masso slicing (`dt alpha = -2 alpha K + beta^i d_i alpha`) and hyperbolic Gamma-driver shift (`dt beta^i = 0.75 B^i + beta^j d_j beta^i`, `dt B^i = dt Gamma_tilde^i - eta B^i + beta^j d_j B^i`) with 4th-order centered finite differences, 4th-order Kreiss-Oliger artificial dissipation, RK4 time stepping, algebraic `det(g_tilde) = 1` and `tr(A_tilde) = 0` enforcement after every stage, and periodic or radiative Sommerfeld boundary conditions inside a single Metal command buffer.

3. **Whole-Machine 3.5PN TaylorT4 Binary Inspiral & GW Strain Template Bank (`bm_{cpu,gpu}_gr_pn_waveform_f32`, + `_encode`)**:
   - Inputs: `binaries_in[n_templates, 8]` `{m1, m2, chi1, chi2, dist_l, incl, x0, phi0}`; outputs: `h_plus_out[n_templates, n_samples]`, `h_cross_out[n_templates, n_samples]`, and optional `x_out`, `phase_out`.
   - Integrates the 3.5PN TaylorT4 dimensionless velocity `x(t) = (G M omega / c^3)^(2/3)` and orbital phase `Phi(t)` with aligned-spin 1.5PN/2PN couplings and 3PN logarithmic tail terms via sub-stepped RK4 up to `x_isco`, synthesizing time-domain `(h_+, h_x)` polarizations with 0PN, 0.5PN, and 1PN harmonic amplitude corrections.
   - GPU assigns one thread per binary across coalesced time-major writes (`[B, T]`) and computes double-float (`df2`) phase accumulation for zero phase drift over thousands of orbital cycles.

4. **Single-CB Batched LIGO/Virgo Matched-Filter Complex SNR & Allen `chi^2` Veto (`bm_{cpu,gpu}_gr_matched_filter_f32`, + `_encode`)**:
   - Inputs: positive-frequency strain `strain_fd[n_fft/2 + 1, 2]`, template bank `templates_fd[K, n_fft/2 + 1, 2]`, one-sided noise PSD `psd[n_fft/2 + 1]`; outputs: `triggers_out[K, 4]` `{sigma_k, peak_snr, peak_phase, chisq_r}`, `peak_idx_out[K]`, and optional full complex SNR time series `snr_ts_out[K, n_fft, 2]`.
   - Exploits one-sided positive-frequency zero-padding (`Q[m] = 0` for `m >= N/2`) via three GPU FFT tiers inside a single command buffer:
     - `N <= 4096`: 2-way even/odd half-size persistent TG-SRAM kernel (`16.2 KiB` SRAM, zero DRAM scratch).
     - `N == 8192`: 4-way quarter-size (`2048`-pt) persistent TG-SRAM kernel (`16.2 KiB` SRAM, zero DRAM scratch).
     - `N in {16384, 32768, 65536}`: 4-step Bailey column/row decomposition over pooled private scratch.
   - Both persistent tiers read `templates_fd`, `strain_fd`, and `psd` from DRAM exactly once per template, fuse bit-reversal into the TG-SRAM write, execute register-resident radix-8 (`len = 2, 4, 8`) followed by fused radix-4 butterflies, and compute the exact `p`-bin Allen `chi^2_r` discriminator in full parallel using `simd_prefix_exclusive_sum`, `simd_min`/`simd_max`, `simd_sum`, and cached twiddle lookups (zero `sin`/`cos` calls).

5. **Whole-Machine TOV Relativistic Neutron-Star Structure & Tidal Love `k_2 / Lambda` EOS Sweep (`bm_{cpu,gpu}_gr_tov_f32`, + `_encode`)**:
   - Inputs: `stars_in[n_stars]` central rest-mass density `rho_c` (or central pressure `P_c` for constant-density incompressible EOS); outputs: `tov_out[n_stars, 8]` `{M, R, C, k2, Lambda, nu_R, nu_0, y_R}`.
   - Integrates the coupled TOV hydrostatic equilibrium ODEs (`dP/dr`, `dm/dr`, `dnu/dr`) and Hinderer's quadrupole tidal perturbation ODE in cancellation-free shifted variable `u = y - 2` across 1..8 piecewise-polytropic EOS segments, using a 6-step geometric central ramp (`r0 = 0.02 dr -> dr` so `h / r <= 1` near `r -> 0`), 48-bit `df2` compensated RK4 accumulation on GPU, 16-step surface bisection onto `P(R) = 0`, and exact low-compactness Taylor (`C <= 0.08`) + 48-bit `df2` (`C > 0.08`) evaluation of Hinderer's `k_2(C, y_R)` and `Lambda = (2/3) k_2 C^-5`.

6. **Single-CB 1D/2D Valencia GRHD Finite-Volume & Bracketed `df2` C2P (`bm_{cpu,gpu}_gr_hydro_f32`, + `_encode`)**:
   - State layout: conserved `cons_{in,out}[4, ny, nx]` `{D, S_x, S_y, tau}`, optional static curved background metric `metric_in[2, ny, nx]` `{alpha, psi^4}`, recovered primitives `prim_out[5, ny, nx]` `{rho, v^x, v^y, p, W}` (`BM_GR_HYDRO_EVOLVE` or `BM_GR_HYDRO_C2P_ONLY`).
   - Evolves the Valencia relativistic Euler equations with 2nd-order MUSCL-minmod reconstruction, exact relativistic characteristic speeds `lambda_+-`, HLLE Riemann fluxes, and SSP-RK2 time integration inside a `20x20` (`6.4 KiB`) TG-SRAM primitive tile on GPU.
   - Recovers primitives via safeguarded 1D bracketed Newton-Raphson in `double` (CPU) and 48-bit `df2` (GPU), guaranteeing strict causality `|v| < 1`, `W >= 1`, and `< 1e-6` conservative invertibility up to Lorentz factor `W = 50`.

## Verification Proofs (`tests/test_gr.m`)

- **Kerr photon sphere, ISCO, deflection, & invariants** (`kerr_ray`): exact `r_ISCO(M, a)` for `a = 0, 0.9, 1.0` prograde and retrograde (`< 1e-12`), Schwarzschild photon-sphere critical impact parameter `b_c = 3 sqrt(3) M` separating captured vs escaped rays to `< 1e-4`, Einstein 1PN+2PN weak-field deflection (`4M/b + 15 pi M^2 / (4 b^2)`) and exact double-precision Schwarzschild integral parity (`< 5e-6` rad), and Hamiltonian `H = 0` & Carter `Q` preservation (`< 1e-5`).
- **Minkowski vacuum, TT gravitational waves, & 4th-order Gauge Wave** (`bssn`): exact flat-space stationarity (`H = 0, M_i = 0`), linearized transverse-traceless GW propagation (`c = 1`, `det(g_tilde) = 1`, `tr(A_tilde) = 0` to `< 1e-6`), and Apples-with-Apples periodic Gauge Wave `O(dx^4)` convergence (measured order `3.66 -> 3.86` on `H_rms` and `3.65 -> 3.84` on `M_rms`).
- **Peters-Mathews chirp, chirp-mass degeneracy, & 3.5PN parity** (`pn_waveform`): `< 2e-5` match against exact 0PN analytic chirp frequency `f(t) = f_0 (1 - t/t_c)^(-3/8)`, exact chirp-mass scaling across unequal masses, monotone `dx/dt > 0`, and `< 1e-5` pure-`double` 3.5PN parity.
- **Parseval normalization, optimal SNR, & Allen `chi^2_r`** (`matched_filter`): exact `sigma_k` Parseval parity (`< 1e-6`), exact injected signal recovery (`peak_idx == t_0`, `peak_snr == sigma_k`, `peak_phase == phi_0`, `chi^2_r < 1e-5`), glitch discrimination (`chi^2_r > 5`), and GPU/CPU parity across all three FFT tiers (`1024`, `8192`, `16384`).
- **Schwarzschild interior, Buchdahl bound, & polytropic `n = 1` Love `k_2`** (`tov`): `< 2e-5` parity with exact constant-density Schwarzschild interior `M, R, C < 4/9`, `< 2e-4` radius parity with Newtonian polytropic `n = 1` `R = sqrt(pi K / 2)`, `< 2e-3` tidal Love parity with `k_2 = (15 - pi^2) / (2 pi^2) ~= 0.259909`, and exact `Lambda = (2/3) k_2 C^-5`.
- **Ultra-relativistic `W = 50` C2P, Sod shock, & baryon conservation** (`hydro`): `< 1e-6` conservative invertibility up to `W = 50` (bit-identical CPU `double` and GPU `df2`), 1D relativistic Sod blast-wave shock speed `< c` and `W > 1.2`, and 2D periodic baryon rest-mass conservation (`< 1e-5`).
- **Cross-mode & hardware integrity**: `1T == 10T == GPU == HETERO == AUTO` parity, `NONFINITE > RANGE` precedence, strict buffer bounds and overlap rejection, 4-mode private `MTLBuffer` matrix, single-thread NaN zero-deadlock inside multi-simdgroup kernels, all 6 `_encode` APIs composed in ONE `MTLCommandBuffer` at `off4 = 4` with 20 `0xA5` canary buffers + 10 concurrent in-flight CBs, 66-call `BM_GR_HETERO` recalibration, and 4-thread CPU & GPU TSan stress.

## Apple M4 Pro Benchmarks (`Mac16,7`, 24 GiB, macOS 27.2)

### Hold 1: Default Sizes (`bm vs --cold --reps 3`, 24/24 Hot Wins, 24/24 Cold Wins, 24/24 Pass)

| Case | Size | Fastest Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | Check |
|---|---|---|---:|---:|---:|---:|---|
| `gr.hetero.kerr_ray.f32` | `65536x256` | `gcd.10c` | 6.859 | 1.166 | **5.88x** | **2.22x** | pass |
| `gr.hetero.kerr_ray.f32` | `131072x256` | `gcd.10c` | 11.512 | 1.562 | **7.37x** | **9.50x** | pass |
| `gr.hetero.kerr_ray.f32` | `262144x256` | `gcd.10c` | 15.048 | 2.941 | **5.12x** | **7.75x** | pass |
| `gr.hetero.kerr_ray.f32` | `524288x256` | `gcd.10c` | 44.497 | 5.671 | **7.85x** | **5.29x** | pass |
| `gpu.gr.bssn.f32` | `32x32x32x8` | `vdsp.10c` | 114.939 | 13.116 | **8.76x** | **8.93x** | pass |
| `gpu.gr.bssn.f32` | `48x48x48x8` | `vdsp.10c` | 261.797 | 39.155 | **6.69x** | **6.68x** | pass |
| `gpu.gr.bssn.f32` | `64x64x32x8` | `vdsp.10c` | 503.813 | 46.198 | **10.91x** | **13.33x** | pass |
| `gpu.gr.bssn.f32` | `64x64x64x8` | `vdsp.10c` | 823.085 | 88.566 | **9.29x** | **10.35x** | pass |
| `gr.hetero.pn_waveform.f32` | `2048x1024` | `gcd.10c` | 10.668 | 2.241 | **4.76x** | **5.30x** | pass |
| `gr.hetero.pn_waveform.f32` | `4096x1024` | `gcd.10c` | 21.420 | 0.895 | **23.93x** | **7.75x** | pass |
| `gr.hetero.pn_waveform.f32` | `4096x2048` | `gcd.10c` | 43.211 | 1.163 | **37.15x** | **25.12x** | pass |
| `gr.hetero.pn_waveform.f32` | `8192x2048` | `gcd.10c` | 89.229 | 1.491 | **59.86x** | **57.88x** | pass |
| `gpu.gr.matched_filter.f32` | `512x4096` | `vdsp.10c` | 1.373 | 0.463 | **2.96x** | **3.70x** | pass |
| `gpu.gr.matched_filter.f32` | `1024x4096` | `vdsp.10c` | 2.592 | 0.830 | **3.12x** | **2.86x** | pass |
| `gpu.gr.matched_filter.f32` | `2048x4096` | `vdsp.10c` | 5.191 | 1.072 | **4.84x** | **3.16x** | pass |
| `gpu.gr.matched_filter.f32` | `1024x8192` | `vdsp.10c` | 4.496 | 0.880 | **5.11x** | **3.11x** | pass |
| `gr.hetero.tov.f32` | `16384x256` | `vforce.10c` | 22.562 | 1.277 | **17.67x** | **17.88x** | pass |
| `gr.hetero.tov.f32` | `32768x256` | `vforce.10c` | 44.629 | 2.016 | **22.14x** | **22.57x** | pass |
| `gr.hetero.tov.f32` | `32768x512` | `gcd.10c` | 83.286 | 3.527 | **23.61x** | **23.63x** | pass |
| `gr.hetero.tov.f32` | `65536x512` | `gcd.10c` | 166.347 | 6.168 | **26.97x** | **27.12x** | pass |
| `gpu.gr.hydro.f32` | `128x128x32` | `vforce.10c` | 14.152 | 3.243 | **4.36x** | **4.19x** | pass |
| `gpu.gr.hydro.f32` | `256x256x32` | `vforce.10c` | 46.216 | 9.327 | **4.95x** | **5.21x** | pass |
| `gpu.gr.hydro.f32` | `512x256x32` | `vforce.10c` | 93.022 | 17.592 | **5.29x** | **5.33x** | pass |
| `gpu.gr.hydro.f32` | `512x512x16` | `vforce.10c` | 92.695 | 17.295 | **5.36x** | **5.44x** | pass |

*Against Apple `MPSGraph` directly (recorded in `trials` of the same Hold 1 run): `kerr_ray` reaches `186x - 304x`, `bssn` reaches `13.0x - 24.4x`, `matched_filter` reaches `4.77x - 12.31x`, and `hydro` reaches `7.41x - 37.7x`.*

### Non-Default Prime/Odd/Rectangular Shape Survey (20 Shapes, `--reps 2`, 20/20 Pass, 18/20 Wins)

| Case | Size | Fastest Baseline | Base (ms) | Ours (ms) | Ratio | Check |
|---|---|---|---:|---:|---:|---|
| `gr.hetero.kerr_ray.f32` | `19997x127` | `gcd.10c` | 1.188 | 0.736 | **1.61x** | pass |
| `gr.hetero.kerr_ray.f32` | `49999x193` | `gcd.10c` | 2.905 | 1.181 | **2.46x** | pass |
| `gr.hetero.kerr_ray.f32` | `99991x311` | `gcd.10c` | 5.754 | 1.588 | **3.62x** | pass |
| `gr.hetero.kerr_ray.f32` | `173207x149` | `gcd.10c` | 9.921 | 1.975 | **5.02x** | pass |
| `gpu.gr.bssn.f32` | `19x23x17x5` | `vdsp.10c` | 7.864 | 2.644 | **2.97x** | pass |
| `gpu.gr.bssn.f32` | `29x19x23x7` | `vdsp.10c` | 20.125 | 5.902 | **3.41x** | pass |
| `gpu.gr.bssn.f32` | `37x29x19x6` | `vdsp.10c` | 22.313 | 7.766 | **2.87x** | pass |
| `gr.hetero.pn_waveform.f32` | `757x509` | `gcd.10c` | 1.991 | 1.078 | **1.85x** | pass |
| `gr.hetero.pn_waveform.f32` | `1511x769` | `vforce.10c` | 6.054 | 1.546 | **3.92x** | pass |
| `gr.hetero.pn_waveform.f32` | `3001x1277` | `gcd.10c` | 19.868 | 0.749 | **26.52x** | pass |
| `gpu.gr.matched_filter.f32` | `313x512` | `gcd.10c` | 0.124 | 0.317 | 0.39x | pass |
| `gpu.gr.matched_filter.f32` | `769x2048` | `vdsp.10c` | 1.185 | 0.473 | **2.51x** | pass |
| `gpu.gr.matched_filter.f32` | `1531x4096` | `vdsp.10c` | 3.841 | 0.812 | **4.73x** | pass |
| `gpu.gr.matched_filter.f32` | `193x16384` | `vdsp.10c` | 1.733 | 5.981 | 0.29x | pass |
| `gr.hetero.tov.f32` | `9973x191` | `vforce.10c` | 10.769 | 2.715 | **3.97x** | pass |
| `gr.hetero.tov.f32` | `24989x313` | `vforce.10c` | 40.946 | 1.779 | **23.02x** | pass |
| `gr.hetero.tov.f32` | `41117x389` | `vforce.10c` | 81.844 | 3.326 | **24.61x** | pass |
| `gpu.gr.hydro.f32` | `97x131x19` | `vforce.10c` | 9.677 | 1.954 | **4.95x** | pass |
| `gpu.gr.hydro.f32` | `191x149x23` | `gcd.10c` | 14.269 | 3.649 | **3.91x** | pass |
| `gpu.gr.hydro.f32` | `317x193x17` | `gcd.10c` | 22.914 | 5.018 | **4.57x** | pass |

### Sustained Thermal Holds (`6 x 30s` Continuous Execution, 99,400 Iterations, Zero Errors)

| Engine | Size | Calls (30s) | Median (ms) | p95 (ms) | First 10s (ms) | Last 10s (ms) | Drift | Errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gr.hetero.kerr_ray.f32` | `262144x256` | 26,812 | 1.103 | 1.184 | 1.119 | 1.121 | +0.18% | 0 |
| `gpu.gr.bssn.f32` | `64x64x32x8` | 652 | 46.041 | 46.155 | 46.037 | 46.025 | -0.02% | 0 |
| `gr.hetero.pn_waveform.f32` | `4096x2048` | 25,742 | 1.156 | 1.190 | 1.165 | 1.166 | +0.11% | 0 |
| `gpu.gr.matched_filter.f32` | `1024x8192` | 35,997 | 0.831 | 0.854 | 0.831 | 0.836 | +0.54% | 0 |
| `gr.hetero.tov.f32` | `32768x512` | 8,470 | 3.514 | 3.650 | 3.572 | 3.537 | -0.97% | 0 |
| `gpu.gr.hydro.f32` | `512x256x32` | 1,727 | 17.376 | 17.420 | 17.374 | 17.378 | +0.02% | 0 |

## Honest Caveats

- **Small and Bailey-tier matched-filter shapes**: on very small banks (`313x512`, `0.12 ms` on 10 CPU cores) Metal command-buffer dispatch overhead exceeds the CPU L2-resident FFT time (`0.39x`); use `BM_GR_AUTO` or `BM_GR_CPU` for tiny banks. On the Bailey large-FFT tier (`N >= 16384`, e.g., `193x16384`), the final Allen `chi^2_r` bin reduction currently runs on thread 0 of each threadgroup (`0.29x` vs `vDSP` + 10-core GCD at `K = 193`), whereas the primary LIGO persistent TG-SRAM tiers (`N <= 8192`) parallelize `chi^2_r` across all 256 threads with `simd_sum` and cached twiddles (`2.51x - 5.11x` faster than `vDSP` + 10-core GCD).
- **Chaotic Kerr photon-sphere rim**: near the unstable Kerr shadow boundary (`b ~= b_c`), Lyapunov divergence amplifies single-ULP arithmetic differences between backends into captured-vs-escaped flips on `< 0.05%` of random rays; all rays away from the shadow rim match pure-`double` to `< 1e-6`.
- **Float32 second-derivative floor in 3D BSSNOK**: on very fine grids with tiny physical spacing `dx`, `1 / (12 dx^2)` amplifies float32 state quantization in `H` and `M_i`; choosing physical domain lengths proportional to `dx` preserves full 4th-order `O(dx^4)` convergence down to the `~1e-5` single-precision floor.
- **Float32 input quantization at ultra-relativistic `W = 50` GRHD**: both CPU (`double`) and GPU (`df2`) C2P solvers agree bit-for-bit on `(D, S, tau)` to `< 1e-6`, while float32 quantization of the input conservative buffer `(S_x, tau)` sets an irreducible `O(W^2 * eps_f32) ~= 1.6e-4` bound on recovered `W`.
