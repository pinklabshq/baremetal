# Whole-Machine Baremetal Computational Micromagnetics & Spintronics (`mag`)

`include/baremetal/mag.h` provides six computational micromagnetics and spintronics engines for Apple Silicon, implemented with zero Apple compute frameworks (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`). Every operation executes across three tiers:

- **10-core pure normal-mode ARM64 NEON CPU** (`src/cpu_mag.c`): zero SVE instructions outside streaming mode, thread-local scratch reuse, double-precision Newell-Williams-Dunlop prism tensor generation and quadrature, 4-aligned NEON thermal trajectory workers for bit-exact `1T == 10T` parity, and lock-free batch partitioning across performance cores via `bm_sme_pool_run`.
- **20-core Metal GPU** (`src/gpu_mag.m`): runtime-compiled pure compute MSL (`MTLLanguageVersion3_0`, `MTLMathModeSafe`), per-slot `MTLSharedEvent`-synchronized scratch pool with zero completion handlers, 3-component fused TG-SRAM radix-4/2 FFTs with bank-conflict swizzling, and composable single-command-buffer `_encode` variants accepting private `MTLBuffer` storage and arbitrary 4-byte-aligned byte offsets.
- **Unified-memory `BM_MAG_HETERO`**: partitions independent Stoner-Wohlfarth hysteresis grain batches, climbing-image GNEB transition systems, and stochastic thermal Brown-LLG ensembles across the 20-core Metal GPU and 10-core NEON CPU on strict 128-byte cache-line-disjoint output boundaries, with shape-keyed warm-clock EMA calibration warmed past GPU P-state ramp, call-3 GPU-alone probes (`frac >= 0.50`), rate-gated CPU solo probes (`cpu_rate >= 0.35 * gpu_rate` / `gpu_frac < 0.70`), unsplittable-batch solo fallback, 64-call periodic recalibration, mutex-locked `split_override` reads, and `bm_gpu_mag_set_split`.

## Data Shapes & Engines

1. **Single-CB 2D/3D Landau-Lifshitz-Gilbert (`LLG`) + Slonczewski Spin-Transfer Torque (`STT`) (`bm_{cpu,gpu}_mag_llg_f32`, + `_encode`)**:
   - State layout: `[3, nz, ny, nx]` SoA magnetization vector field `m(x, y, z, t)` on the sphere `|m| = 1` (`nx, ny in [1, 512]`, `nz in [1, 256]`), optional spatially varying `h_ext_in[3, nz, ny, nx]` and spin polarizer `p_spin_in[3, nz, ny, nx]`, outputs `m_out` plus optional `heff_out` and `energy_out`.
   - Advances the Landau-Lifshitz-Gilbert-Slonczewski ODE `dm/dt = -gamma / (1 + alpha^2) [m x H_eff + alpha m x (m x H_eff)] + tau_STT` with 6-neighbor Heisenberg exchange `(2 A_ex / (mu0 M_s)) laplacian(m)` (zero-flux Neumann or periodic boundaries), uniaxial anisotropy `(2 K_u / (mu0 M_s)) (m . u) u`, external Zeeman field, and Slonczewski damping-like/field-like torque via 4-stage RK4 or 2-stage Heun with exact `|m| = 1` renormalization inside a single Metal command buffer (`18x18` XY TG-SRAM halo tiles streaming along Z in 3D).

2. **Single-CB 2D/3D FFT Magnetostatic Demagnetizing Field (`bm_{cpu,gpu}_mag_demag_f32`, + `_encode`)**:
   - State layout: `[3, nz, ny, nx]` magnetization `m_in` (`nx, ny in [1, 512]`, `nz in [1, 64]`), demagnetizing field `hd_out[3, nz, ny, nx]`, and optional per-cell magnetostatic energy density `energy_out[nz, ny, nx]`.
   - Evaluates `H_d(r) = -M_s sum_{r'} N(r - r') m(r')` and `E_d = -(mu0 M_s / 2) integral(m . H_d dV)` using the exact analytical Newell-Williams-Dunlop rectangular-prism demagnetization tensor (`f(x, y, z)` and `g(x, y, z)` closed forms near the origin, switching seamlessly to 8-point double-precision dipole-quadrupole Gauss quadrature in the far field for cancellation-free accuracy) cached per `(nx, ny, nz, dx, dy, dz)` in Fourier space and convolved via zero-padded pruned R2C/C2C/C2R radix-4/2 FFTs inside a single Metal command buffer.
   - In 2D (`nz == 1`), `k_demag_col_2d` fuses forward Y-FFT, coalesced `float4` 4-component Newell tensor multiply `(N_xx, N_yy, N_zz, N_xy)`, and inverse Y-IFFT in TG-SRAM using odd-padded column stride `ny | 1` to eliminate power-of-two L1/L2 cache-set aliasing.

3. **Single-CB 2D Chiral DMI Skyrmion Dynamics, `SOT`/Zhang-Li Motion & Berg-Luscher Winding (`bm_{cpu,gpu}_mag_skyrmion_f32`, + `_encode`)**:
   - State layout: `[3, ny, nx]` thin-film magnetization (`nx, ny in [4, 1024]`), outputs `m_out[3, ny, nx]`, optional per-plaquette topological charge density `q_density_out[ny, nx]`, energy density `energy_out[ny, nx]`, and `metrics_out[4]` (`Q`, guiding center `X_c, Y_c`, and total energy `E_tot`).
   - Supports both interfacial Neel DMI (`BM_MAG_DMI_INTERFACIAL`) and bulk Bloch DMI (`BM_MAG_DMI_BULK`), Heisenberg exchange, perpendicular magnetic anisotropy, external Zeeman field, damping-like/field-like spin-orbit torque (`SOT`), and adiabatic/non-adiabatic Zhang-Li spin-transfer torque under Neumann or periodic boundaries, with exact discrete Berg-Luscher spherical-triangle solid angle `Q = (1 / (4 pi)) sum 2 atan2(m_1 . (m_2 x m_3), 1 + m_1 . m_2 + m_2 . m_3 + m_3 . m_1)`.

4. **Whole-Machine Batched Stoner-Wohlfarth Hysteresis Loops (`bm_{cpu,gpu}_mag_hysteresis_f32`, + `_encode`)**:
   - Inputs: per-grain parameters `grains_in[n_grains, 4]` `{psi, K_u, M_s, K_c}`; outputs: projected descending/ascending loops `loop_out[n_grains, 2 * n_field_steps]`, summary `metrics_out[n_grains, 4]` `{H_c, M_r/M_s, energy_loss, H_sw}`, and optional equilibrium angles `theta_out`.
   - Tracks equilibrium orientation along the descending (`+H_max -> -H_max`) and ascending (`-H_max -> +H_max`) branches via safeguarded Newton-Raphson + Armijo backtracking on `S^1` with exact 22-step bisection of irreversible switching fields `H_sw`, dispatched at 32/64 threads per threadgroup on GPU to saturate all 20 cores across moderate and large batches.

5. **Whole-Machine Batched Geodesic Nudged Elastic Band (`CI-GNEB`) Barrier Solver (`bm_{cpu,gpu}_mag_gneb_f32`, + `_encode`)**:
   - Inputs: transition systems `systems_in[n_systems, 10]` `{ux, uy, uz, K_u, M_s, V, Hx, Hy, Hz, J_ex}` and initial geodesic paths `path_in[n_systems, n_images, n_spins, 3]` (`3 <= n_images <= 64`, `1 <= n_spins <= 8`); outputs: relaxed path `path_out`, image energies `energies_out[n_systems, n_images]`, barriers `barriers_out[n_systems, 4]` `{dE_fwd, dE_rev, ci_gnorm, k_ci}`, and optional normalized path tangents `tangents_out`.
   - Evolves interior images on the Riemannian product manifold `(S^2)^N` using exact great-circle arc lengths `2 atan2(|m_b - m_a|, |m_b + m_a|)`, scale-invariant normalized Henkelman-Jonsson tangent weights, climbing-image force inversion on the highest-energy interior image, and projected FIRE velocity-Verlet with exact parallel transport along great circles (`k_gneb_sg32` packs 4 systems per 128-thread group in registers for `n_images <= 32`; `k_gneb_tg64` handles `33 <= n_images <= 64`).

6. **Whole-Machine Batched Stochastic Thermal Brown-LLG (`sLLG`) (`bm_{cpu,gpu}_mag_thermal_f32`, + `_encode`)**:
   - Inputs: initial spins `m_in[n_spins, 3]`, optional per-spin overrides `spins_in[n_spins, 8]` `{K_u, M_s, V, alpha, Hx, Hy, Hz, T}`; outputs: final orientations `m_out[n_spins, 3]` and optional time-averaged magnetizations and terminal energies `avg_out[n_spins, 4]`.
   - Integrates the Stratonovich stochastic Landau-Lifshitz-Gilbert equation with Gaussian thermal field variance `2 alpha k_B T / (gamma mu0 M_s V dt)` via 2-stage Stratonovich Heun midpoint integration on `S^2`, driven by counter-based Philox-4x32-10 Box-Muller noise indexed deterministically by `(seed, spin_id, step)` for identical noise draws across CPU, GPU, and HETERO.

## Verification Proofs (`tests/test_mag.m`)

- **LLG analytical Larmor precession, Gilbert switching, Slonczewski threshold, & `|m| = 1`** (`llg`): exact undamped Larmor frequency `omega_L = gamma H_0` with constant `m_z` (`< 1e-5`), exact Gilbert damping law `tan(theta(t) / 2) = tan(theta_0 / 2) exp(-alpha gamma H_0 t / (1 + alpha^2))` (`< 1e-5`), exact norm preservation (`< 1e-6`), zero-torque uniform equilibrium, Slonczewski anti-damping destabilization vs damping stabilization, and `< 1e-5` pure-`double` parity.
- **Demag Newell prism identity, thin-film limit, reciprocity, & direct `O(N^2)` parity** (`demag`): exact cube self-demagnetization `N_xx(0) = N_yy(0) = N_zz(0) = 1/3` and `Tr(N(0)) = 1` (`< 1e-5`), thin-film limit `H_{d,z} -> -M_s m_z`, reciprocity `sum m_a . H_d(m_b) == sum m_b . H_d(m_a)` (`< 1e-5`), non-negative magnetostatic energy `E_d >= 0`, and `< 1e-5` direct `O(N^2)` summation parity on 2D and 3D grids.
- **Skyrmion Berg-Luscher charge, energy descent, chiral helix, & Hall deflection** (`skyrmion`): exact `Q = 0` for uniform ferromagnets and `Q = +/-1.0000` for isolated Neel and Bloch skyrmions (`< 1e-4`), monotonic total micromagnetic energy descent `dE/dt <= 0` for both Neumann/periodic boundaries and interfacial/bulk DMI, chiral spiral ground-state wavevector `k = |D| / (2 A_ex)`, and exact Skyrmion Hall transverse velocity sign inversion under `Q -> -Q`.
- **Stoner-Wohlfarth astroid, square/hard-axis limits, & branch inversion** (`hysteresis`): exact switching astroid `H_sw(psi) = H_K (cos^(2/3) psi + sin^(2/3) psi)^(-3/2)` across `psi in [0, pi/2]` (`< 1e-4`), easy-axis square loop (`H_c = H_K, M_r / M_s = 1`, area `4 mu0 M_s H_K`), hard-axis linear reversible loop (`m_par = H / H_K`, zero hysteresis loss), and exact branch inversion `M_down(-H) == -M_up(H)`.
- **GNEB analytical macrospin barrier, symmetry, & manifold orthogonality** (`gneb`): exact opposing-field barrier `dE = K_u V (1 - H / H_K)^2` (`< 1e-4`), zero-field forward/reverse barrier equality `dE_fwd == dE_rev == K_u V`, climbing-image transverse gradient convergence, and exact `|m_k| = 1`, `tau_k . m_k = 0` tangent orthogonality.
- **Thermal sLLG Langevin equilibrium, equipartition, & deterministic trajectory parity** (`thermal`): exact `|m_i| = 1` at `T > 0` (`< 1e-6`), exact `T = 0` deterministic LLG parity (`< 1e-4`), analytical Langevin magnetization `<m_z> = coth(xi) - 1/xi` across `xi in {0.5, 2.0, 5.0}` within `3 sigma`, zero-field equipartition `<m_x^2> = <m_y^2> = <m_z^2> = 1/3`, bit-exact `1T == 10T`, and `CPU == GPU == HETERO` seed reproducibility (`< 1e-4`).
- **Cross-mode & hardware integrity**: `1T == 10T == GPU == HETERO == AUTO` parity, `NONFINITE > RANGE` precedence, strict buffer bounds and overlap rejection, 4-mode private `MTLBuffer` matrix, all 6 `_encode` APIs composed in one `MTLCommandBuffer` at `off = 4` with `0xA5` canary guards + 8 concurrent in-flight CBs, 66-call `BM_MAG_HETERO` recalibration with `info == NULL`, and 8-thread CPU & GPU TSan stress.

## Apple M4 Pro Benchmarks (`Mac16,7`, 24 GiB, macOS 27.2)

### Hold 1: Default Sizes (`bm vs --cold --reps 3`, 48/48 Pass, 23/24 Hot Wins, 22/24 Cold Wins)

| Case | Size | Fastest Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | Check |
|---|---|---|---:|---:|---:|---:|---|
| `gpu.mag.llg.f32` | `32x32x16x16` | `gcd.10c` | 3.034 | 1.788 | **1.70x** | **1.57x** | pass |
| `gpu.mag.llg.f32` | `64x64x16x16` | `vdsp.10c` | 6.351 | 1.843 | **3.45x** | **3.18x** | pass |
| `gpu.mag.llg.f32` | `64x64x32x16` | `mpsg.exl1` | 7.449 | 3.860 | **1.93x** | **1.94x** | pass |
| `gpu.mag.llg.f32` | `128x128x16x16` | `vdsp.10c` | 12.679 | 3.100 | **4.09x** | **4.84x** | pass |
| `gpu.mag.demag.f32` | `64x64x1` | `vdsp.10c` | 0.102 | 0.087 | **1.16x** | 0.93x | pass |
| `gpu.mag.demag.f32` | `128x128x1` | `vdsp.10c` | 0.162 | 0.187 | 0.86x | 0.84x | pass |
| `gpu.mag.demag.f32` | `256x256x1` | `vdsp.10c` | 0.417 | 0.407 | **1.03x** | **1.19x** | pass |
| `gpu.mag.demag.f32` | `64x64x16` | `mpsg.l1.ev` | 0.872 | 0.388 | **2.25x** | **2.48x** | pass |
| `gpu.mag.skyrmion.f32` | `128x128x32` | `gcd.10c` | 7.099 | 1.097 | **6.47x** | **6.19x** | pass |
| `gpu.mag.skyrmion.f32` | `256x256x32` | `vdsp.10c` | 12.642 | 1.955 | **6.47x** | **7.16x** | pass |
| `gpu.mag.skyrmion.f32` | `256x256x64` | `vdsp.10c` | 24.890 | 3.242 | **7.68x** | **7.96x** | pass |
| `gpu.mag.skyrmion.f32` | `512x512x32` | `vdsp.10c` | 35.984 | 5.561 | **6.47x** | **6.77x** | pass |
| `mag.hetero.hysteresis.f32` | `2048x128` | `vforce.10c` | 1.557 | 0.770 | **2.02x** | **1.77x** | pass |
| `mag.hetero.hysteresis.f32` | `4096x128` | `vforce.10c` | 3.088 | 0.853 | **3.62x** | **3.02x** | pass |
| `mag.hetero.hysteresis.f32` | `4096x256` | `vforce.10c` | 4.316 | 1.613 | **2.68x** | **3.20x** | pass |
| `mag.hetero.hysteresis.f32` | `8192x256` | `vforce.10c` | 8.634 | 1.431 | **6.04x** | **5.92x** | pass |
| `mag.hetero.gneb.f32` | `512x16x64` | `vforce.10c` | 1.909 | 1.141 | **1.67x** | **1.94x** | pass |
| `mag.hetero.gneb.f32` | `1024x16x64` | `vforce.10c` | 3.741 | 1.488 | **2.51x** | **1.77x** | pass |
| `mag.hetero.gneb.f32` | `1024x32x64` | `vforce.10c` | 8.133 | 1.492 | **5.45x** | **5.39x** | pass |
| `mag.hetero.gneb.f32` | `2048x16x64` | `vforce.10c` | 7.959 | 2.818 | **2.82x** | **2.62x** | pass |
| `mag.hetero.thermal.f32` | `4096x512` | `vforce.10c` | 2.254 | 1.296 | **1.74x** | **2.13x** | pass |
| `mag.hetero.thermal.f32` | `8192x512` | `vforce.10c` | 4.527 | 0.614 | **7.38x** | **2.58x** | pass |
| `mag.hetero.thermal.f32` | `8192x1024` | `vforce.10c` | 8.882 | 1.607 | **5.53x** | **5.45x** | pass |
| `mag.hetero.thermal.f32` | `16384x1024` | `vforce.10c` | 17.763 | 1.798 | **9.88x** | **9.98x** | pass |

*Against Apple `MPSGraph` directly (recorded in `trials` of the same Hold 1 run): `llg` reaches `1.93x - 4.84x`, `demag` beats `MPSGraph` FFT on all 4 sizes by `1.18x - 2.68x` (`64x64x1` `2.68x`, `128x128x1` `1.18x`, `256x256x1` `1.37x - 2.09x`, `64x64x16` `2.25x - 2.48x`), and `skyrmion` reaches `13.1x - 21.3x`.*

### Non-Default Prime/Odd/Rectangular Shape Survey (20 Shapes, `seed=188`, `--reps 2`, 20/20 Pass, 19/20 Wins)

| Case | Size | Fastest Baseline | Base (ms) | Ours (ms) | Ratio | Check |
|---|---|---|---:|---:|---:|---|
| `gpu.mag.llg.f32` | `37x29x11x7` | `gcd.10c` | 1.055 | 0.730 | **1.45x** | pass |
| `gpu.mag.llg.f32` | `53x41x13x9` | `vdsp.10c` | 1.719 | 0.952 | **1.81x** | pass |
| `gpu.mag.llg.f32` | `71x59x9x11` | `gcd.10c` | 4.049 | 0.896 | **4.52x** | pass |
| `gpu.mag.demag.f32` | `47x37x1` | `vdsp.10c` | 0.078 | 0.170 | 0.46x | pass |
| `gpu.mag.demag.f32` | `97x73x1` | `vdsp.10c` | 0.328 | 0.177 | **1.86x** | pass |
| `gpu.mag.demag.f32` | `131x109x1` | `vdsp.10c` | 0.292 | 0.238 | **1.23x** | pass |
| `gpu.mag.demag.f32` | `37x29x11` | `mpsg.l1.ev` | 0.978 | 0.289 | **3.39x** | pass |
| `gpu.mag.skyrmion.f32` | `97x83x17` | `vdsp.10c` | 2.790 | 0.555 | **5.03x** | pass |
| `gpu.mag.skyrmion.f32` | `157x131x19` | `gcd.10c` | 5.878 | 0.885 | **6.64x** | pass |
| `gpu.mag.skyrmion.f32` | `211x179x13` | `gcd.10c` | 5.734 | 0.824 | **6.96x** | pass |
| `mag.hetero.hysteresis.f32` | `1531x97` | `vforce.10c` | 1.428 | 0.511 | **2.80x** | pass |
| `mag.hetero.hysteresis.f32` | `3079x131` | `vforce.10c` | 3.524 | 0.945 | **3.73x** | pass |
| `mag.hetero.hysteresis.f32` | `5003x193` | `vforce.10c` | 6.998 | 1.368 | **5.12x** | pass |
| `mag.hetero.gneb.f32` | `389x13x41` | `vforce.10c` | 1.298 | 0.662 | **1.96x** | pass |
| `mag.hetero.gneb.f32` | `769x19x47` | `vforce.10c` | 4.338 | 1.166 | **3.72x** | pass |
| `mag.hetero.gneb.f32` | `613x37x31` | `vforce.10c` | 4.648 | 1.047 | **4.44x** | pass |
| `mag.hetero.gneb.f32` | `1277x23x53` | `vforce.10c` | 6.513 | 1.503 | **4.33x** | pass |
| `mag.hetero.thermal.f32` | `3079x331` | `vforce.10c` | 1.834 | 0.412 | **4.45x** | pass |
| `mag.hetero.thermal.f32` | `6143x521` | `vforce.10c` | 5.518 | 0.665 | **8.30x** | pass |
| `mag.hetero.thermal.f32` | `9973x641` | `vforce.10c` | 7.112 | 1.029 | **6.91x** | pass |

### Sustained Thermal Holds (`6 x 30s` Continuous Execution, 143,654 Iterations, Zero Errors)

| Engine | Size | Calls (30s) | First 5s (ms) | Last 5s (ms) | Drift | Rate (calls/s) | Errors |
|---|---|---:|---:|---:|---:|---:|---:|
| `gpu.mag.llg.f32` | `128x128x16x16` | 9,685 | 3.082 | 3.141 | +1.91% | 322.8 | 0 |
| `gpu.mag.demag.f32` | `256x256x1` | 74,880 | 0.406 | 0.418 | +2.96% | 2,496.0 | 0 |
| `gpu.mag.skyrmion.f32` | `512x512x32` | 5,130 | 5.847 | 5.852 | +0.09% | 171.0 | 0 |
| `mag.hetero.hysteresis.f32` | `8192x256` | 26,171 | 1.126 | 1.134 | +0.69% | 872.4 | 0 |
| `mag.hetero.gneb.f32` | `2048x16x64` | 11,015 | 2.707 | 2.589 | -4.36% | 367.2 | 0 |
| `mag.hetero.thermal.f32` | `16384x1024` | 16,773 | 1.747 | 1.765 | +1.02% | 559.1 | 0 |

## Honest Caveats

- **Small L1/L2-resident 2D thin-film demagnetization (`gpu.mag.demag.f32`)**: on very small 2D thin films (`47x37x1` at `20 KiB` and `128x128x1` at `192 KiB`), the macOS Metal command-buffer submission and wakeup floor (`~85-160 us`) rivals the entire L1/L2-resident 10-core `vDSP` CPU FFT runtime (`78 us` and `162 us`), even while beating Apple `MPSGraph` FFT by `1.18x - 2.68x` (`170 us` vs `368 us` on `47x37x1`, `187 us` vs `222 us` on `128x128x1`). Use `BM_MAG_AUTO` or `BM_MAG_CPU` for tiny single-call grids, or compose into a multi-step `_encode` command buffer to amortize submission latency.
- **Explicit exchange & DMI time-step stability**: `llg`, `skyrmion`, and `thermal` advance explicitly via RK4 or Stratonovich Heun; callers should satisfy the spin-wave stability criterion `dt <= c_int * mu0 M_s min(dx^2, dy^2, dz^2) / (4 gamma A_ex)` (with `c_int ~ 0.5` for Heun and `~1.0` for RK4) so high-wavenumber magnons remain non-stiff.
- **Single-precision climbing-image tie-breaking on dense odd GNEB paths**: for dense paths (`n_images > 32`) with flat saddle plateaus and short iteration counts (`n_iters ~ 31`), `float32` and `float64` can pick adjacent climbing-image indices `k_ci` differing by `+/-1`, which perturbs individual image coordinates by `~1.5e-3` while the saddle barrier energy `barriers_out` agrees to `< 1e-7`.
- **Bounded GNEB spin-chain and image dimensions**: `bm_{cpu,gpu}_mag_gneb_f32` keeps entire spin chains in registers (`n_spins <= 8`) and path images in simdgroup/threadgroup SRAM (`n_images <= 64`) for zero-DRAM-traffic relaxation across iterations.
