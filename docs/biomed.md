# Whole-Machine Baremetal Computational Biomechanics & Physiological Medicine (`biomed`)

`include/baremetal/biomed.h` provides six batched computational biomechanics, cardiac electrophysiology, arterial hemodynamics, pharmacokinetics, musculoskeletal dynamics, and thermal ablation engines for Apple Silicon, implemented with zero Apple compute frameworks (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`). Every operation runs across three tiers:

- **10-core pure normal-mode ARM64 NEON CPU** (`src/cpu_biomed.c`): zero SVE instructions outside streaming mode, thread-local scratch reuse, double-precision ODE/PDE/QP arithmetic where stiffness or cancellation matters, and lock-free batch partitioning across performance cores via `bm_sme_pool_run`.
- **20-core Metal GPU** (`src/gpu_biomed.m`): runtime-compiled pure compute MSL (`MTLLanguageVersion3_0`, `MTLMathModeSafe`), per-slot `MTLSharedEvent`-synchronized scratch pool with zero completion handlers, 48-bit double-float (`df2`) compensated reductions and cancellation-free line search, and composable single-command-buffer `_encode` variants accepting private `MTLBuffer` storage and arbitrary 4-byte-aligned byte offsets.
- **Unified-memory `BM_BIOMED_HETERO`**: partitions independent arterial vessel batches, HGO material points, virtual-patient PBPK cohorts, and musculoskeletal gait frames across Metal GPU and 10-core NEON CPU on strict 128-byte cache-line-disjoint output boundaries, with shape-keyed warm-clock EMA calibration, call-3 GPU-alone probes (`tr->frac >= 0.50`), rate-gated CPU solo probes (`cpu_rate >= 0.35 * gpu_rate` / `gpu_frac < 0.70`), unsplittable-batch solo fallback, 64-call periodic recalibration, mutex-locked `split_override` reads, and `bm_gpu_biomed_set_split`.

## Data Shapes & Engines

1. **Single-CB 2D/3D Anisotropic Cardiac Electrophysiology Monodomain PDE (`bm_{cpu,gpu}_biomed_cardiac_f32`, + `_encode`)**:
   - State layout: `[nz, ny, nx]` (`nx` fastest, `nx, ny in [4, 512]`, `nz in [1, 128]`), optional spatially varying fiber field `fibers_in[3, nz, ny, nx]` normalized internally, optional stimulus current `stim_in[nz, ny, nx]`, outputs `v_out`, `w_out`, and optional `act_time_out`, `apd90_out`.
   - Advances the anisotropic myocardial monodomain equation `dV/dt = div(D grad V) + I_ion(V, w) + I_stim` where `D = D_par (f outer f) + D_perp (I - f outer f)` using conservative face-centered flux divergence (exact zero-flux Neumann boundaries) and 2-stage Rush-Larsen / RK2 integration for both Aliev-Panfilov (`BM_BIOMED_IONIC_ALIEV_PANFILOV`) and Mitchell-Schaeffer (`BM_BIOMED_IONIC_MITCHELL_SCHAEFFER`) ionic models inside a single Metal command buffer (`18x18` TG-SRAM halo tiles in 2D and 2.5D Z-streaming 3-slice rolling `18x18` tiles in 3D).

2. **Single-CB 1D Nonlinear Arterial Pulse-Wave Hemodynamics & 3-Element Windkessel (`bm_{cpu,gpu}_biomed_hemodyn_f32`, + `_encode`)**:
   - State layout: vessel parameters `vessels_in[n_vessels, 8]` `{A0, beta, R1, R2, Cw, P_out, Q_mean, Q_amp}`, initial and output cross-sectional area `area[n_vessels, n_cells]`, volumetric flow `flow[n_vessels, n_cells]`, transmural pressure `pressure_out[n_vessels, n_cells]`, plus optional `pw_in/out`, `qin_wave_in`, and volume/pressure `metrics_out[n_vessels, 4]`.
   - Evolves the 1D blood-vessel conservation laws with cancellation-free elastic tube law `P(A) = P_ext + beta (A - A0) / (sqrt(A) + sqrt(A0))`, exact Moens-Korteweg wave speed `c(A) = sqrt((beta / (2 rho)) sqrt(A))`, Poiseuille viscous friction, 2nd-order MUSCL-minmod Rusanov finite-volume fluxes, characteristic inflow boundary, and 3-element RCR Windkessel outflow ODE.
   - GPU executes persistent TG-SRAM tiers (`k_hemo_tg128` for `n_cells <= 128`, `k_hemo_tg256` for `n_cells <= 256` with single-evaluation interface flux reuse and parallel inflow/outflow boundary solves, and `k_hemo_tg1024` for `n_cells <= 1024`) in a single dispatch with zero DRAM traffic between time steps, plus a single-CB global-memory fallback for `n_cells > 1024`.

3. **Whole-Machine Batched 3D Compressible Holzapfel-Gasser-Ogden (`HGO`) Soft-Tissue Hyperelasticity (`bm_{cpu,gpu}_biomed_hgo_f32`, + `_encode`)**:
   - Inputs: deformation gradients `f_in[n_points, 9]` (row-major `3x3`), optional per-point collagen fiber pairs `fibers_in[n_points, 6]`; outputs: strain energy `psi_out[n_points]`, symmetric Cauchy stress `cauchy_out[n_points, 6]` in Voigt order `(xx, yy, zz, xy, xz, yz)`, optional `pk1_out[n_points, 9]`, `pk2_out[n_points, 6]`, and symmetric `6x6` Voigt consistent tangent `tangent_out[n_points, 36]`.
   - Computes `F^-1 = adj(F) / J` and `C^-1 = F^-1 F^-T` directly (preserving condition number `kappa(F)` rather than `kappa(F)^2`), tension-only dispersed fiber invariants `E_i = kappa I_1 + (1 - 3 kappa) I_i - 1` (`i in {4, 6}`), exact `expm1` collagen strain energy, Piola-Kirchhoff and Cauchy stresses, and exact analytic material elasticity tensor `2 d(PK2)/dC`.

4. **Whole-Machine Batched 8-Compartment Virtual-Patient `PBPK/PD` (`bm_{cpu,gpu}_biomed_pbpk_f32`, + `_encode`)**:
   - Inputs: virtual-patient physiology `patients_in[n_patients, 24]` (7 organ volumes, 4 blood flows, 5 tissue partition coefficients, absorption `ka`, linear + saturable Michaelis-Menten hepatic clearance `cl_lin, vmax, km`, renal clearance `cl_ren`, effect-site rate `ke0`, and Hill PD `ec50, hill_gamma`), multi-dose regimens `doses_in[n_patients, 4]` `{iv_bolus, oral_dose, iv_rate, e_max}`, optional `init_state_in[n_patients, 9]`; outputs: terminal concentrations and cleared mass `state_out[n_patients, 10]`, PK/PD summary `pk_metrics_out[n_patients, 8]`, and optional arterial/effect trajectories.
   - Integrates the stiff circulation graph via an exact `O(1)` 20-FLOP closed-form sparse solver for `(I - gamma h J) k = r` inside 2-stage Rosenbrock-2, automatically switching to a 2-half-step M-matrix implicit backward Euler fallback whenever a large step undershoots zero to preserve strict `C_i >= 0` and exact drug mass conservation at arbitrary `dt`.

5. **Whole-Machine Batched Musculoskeletal Hill Muscle-Tendon Dynamics & Static Redundancy QP (`bm_{cpu,gpu}_biomed_muscle_f32`, + `_encode`)**:
   - Inputs: muscle parameters `muscles_in[n_muscles, 8]` (`M <= 64`), optional effort weights `weights_in[n_muscles]`, gait kinematics `kin_in[n_frames, M, 2]` `{l_m, v_m}`, moment arms `moment_arms_in[n_frames, D, M]` (`D <= 16`), and joint torques `torques_in[n_frames, D]`; outputs: optimal activations `act_out[n_frames, M]` in `[0, 1]`, muscle forces `forces_out[n_frames, M]`, and optional Hill curves and torque residuals.
   - Evaluates Gaussian active force-length `f_L`, hyperbolic concentric/eccentric Hill force-velocity `f_V`, exponential passive force `f_PE`, and constant-volume pennation `cos(alpha)`, then solves the box-constrained quadratic minimum-effort recruitment problem via dual semismooth Newton with exact Clarke generalized Hessian, Cholesky SPD solves, and cancellation-free `dPhi(alpha)` Armijo backtracking.
   - GPU assigns one 32-thread simdgroup per gait frame with all per-muscle arrays (`AT`, `WT`, `FAV`, `FP`, `Z`, `ACT`) kept in thread registers (`k_muscle_d8` packing 4 frames/TG in `1.5 KiB` TG-SRAM for `D <= 8`, and `k_muscle` packing 2 frames/TG for `D <= 16`).

6. **Single-CB 3D Heterogeneous Pennes Bio-Heat Transfer, Vascular Stasis & Arrhenius/`CEM43` Ablation (`bm_{cpu,gpu}_biomed_bioheat_f32`, + `_encode`)**:
   - State layout: `temp_in/out[nz, ny, nx]`, `damage_out[nz, ny, nx]`, optional heterogeneous conductivity `k_in`, perfusion `omega_in`, external SAR heating `q_ext_in`, initial damage `damage_in`, and `cem43_out[nz, ny, nx]` (Neumann or Dirichlet boundaries).
   - GPU streams `18x18` XY tiles along `Z` in 3 rolling TG-SRAM slices (`7.8 KiB`), computing overflow-safe harmonic face conductivities `k_a (k_b / (0.5 k_a + 0.5 k_b))`, exact exponential perfusion decay `phi_1(-gamma dt)` with vascular stasis `exp(-beta Omega)`, log-domain underflow-free Arrhenius damage `dt exp(log(A) - E_a / (R T))`, and Sapareto-Dewey `CEM43` thermal dose inside a single command buffer.

## Verification Proofs (`tests/test_biomed.m`)

- **Cardiac equilibrium, conduction anisotropy, activation, & `APD90`** (`cardiac`): exact resting stability (`V = 0, w = 0` preserved to `0`), planar wavefront conduction ratio `c_par / c_perp == sqrt(D_par / D_perp)` to `< 2%`, monotone activation and positive finite `APD90`, Mitchell-Schaeffer excitation, and `< 1e-5` pure-`double` parity.
- **Hemodynamics steady state, Moens-Korteweg speed, Windkessel pressure, & volume balance** (`hemodyn`): exact quiescent steady state (`A = A0, Q = 0` preserved to `0`), small-amplitude pulse-wave speed matching `c_0 = sqrt((beta / (2 rho)) sqrt(A_0))` to `< 1%`, steady Windkessel mean pressure `P_out + Q_mean (R_1 + R_2)` to `< 1e-4`, global blood volume balance to `< 1e-5`, and `< 1e-5` pure-`double` parity.
- **HGO reference state, objectivity, tension-only switch, & central finite differences** (`hgo`): exact stress-free `F = I` (`Psi = 0, sigma = 0`), frame indifference `sigma(Q F) == Q sigma(F) Q^T` for arbitrary `Q in SO(3)` to `< 1e-5`, compressive fiber tension-only switch reducing to exact Neo-Hookean limit, and central finite-difference verification `dPsi/dF == PK1` and `2 d(PK2)/dC == tangent` to `< 1e-4`.
- **PBPK analytical Bateman solutions, mass conservation, positivity, & steady state** (`pbpk`): exact IV bolus and oral Bateman trajectories (`< 1e-4`), strict `C_i >= 0` and mass conservation `(A_body + A_cleared) == A_dosed` to `< 1e-5` across stiff multi-dose IV+oral cohorts with saturable Michaelis-Menten clearance, exact infusion steady-state `C_ss = Rate / CL`, and `< 1e-5` pure-`double` parity.
- **Muscle Hill asymptotes, analytic minimum-norm, & box-constrained KKT optimality** (`muscle`): exact `f_L(1) = 1, f_V(0) = 1, f_V(-1) = 0, f_V(+inf) -> f_ecc`, exact inactive-bound analytic minimum-norm `a* = W^-1 A^T (A W^-1 A^T)^-1 tau`, box feasibility `a in [0, 1]`, and torque residual `< 1e-4 (1 + ||tau||)` across random gait frames with exact `counts[3]` convergence parity across CPU, GPU, and HETERO.
- **Bio-heat equilibrium, 3D perfusion-damped Green's function, Arrhenius, & `CEM43`** (`bioheat`): exact homogeneous equilibrium `T_inf = T_a + (Q_met + Q_ext) / (omega_b rho_b c_b)`, exact 3D perfusion-damped heat kernel `(4 pi alpha t)^(-3/2) exp(-r^2 / (4 alpha t) - gamma t)` to `< 2e-3`, exact constant-temperature Arrhenius integral `A t exp(-E_a / (R T))` (`< 1e-5`), exact `CEM43` at `43 C`, and vascular stasis shutdown.
- **Cross-mode & hardware integrity**: `1T == 10T == GPU == HETERO == AUTO` parity, `NONFINITE > RANGE` precedence, strict buffer bounds and overlap rejection, 4-mode private `MTLBuffer` matrix, all 6 `_encode` APIs composed in one `MTLCommandBuffer` at `off4 = 4` with `0xA5` canary guards + 10 concurrent in-flight CBs, 66-call `BM_BIOMED_HETERO` recalibration, and 8-thread CPU & GPU TSan stress.

## Apple M4 Pro Benchmarks (`Mac16,7`, 24 GiB, macOS 27.2)

### Hold 1: Default Sizes (`bm vs --cold --reps 3`, 24/24 Hot Wins, 24/24 Cold Wins, 48/48 Pass)

| Case | Size | Fastest Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | Check |
|---|---|---|---:|---:|---:|---:|---|
| `gpu.biomed.cardiac.f32` | `128x128x1x64` | `vforce.10c` | 3.512 | 0.600 | **5.85x** | **2.60x** | pass |
| `gpu.biomed.cardiac.f32` | `256x256x1x64` | `gcd.10c` | 6.869 | 0.778 | **8.83x** | **5.97x** | pass |
| `gpu.biomed.cardiac.f32` | `64x64x32x32` | `vforce.10c` | 5.062 | 1.741 | **2.91x** | **3.12x** | pass |
| `gpu.biomed.cardiac.f32` | `128x128x16x32` | `mpsg.exl0` | 7.805 | 1.898 | **4.11x** | **4.25x** | pass |
| `gpu.biomed.hemodyn.f32` | `256x128x64` | `gcd.10c` | 4.090 | 1.099 | **3.72x** | **3.67x** | pass |
| `gpu.biomed.hemodyn.f32` | `512x128x64` | `gcd.10c` | 8.264 | 1.363 | **6.06x** | **6.22x** | pass |
| `gpu.biomed.hemodyn.f32` | `512x256x64` | `vforce.10c` | 23.128 | 2.370 | **9.76x** | **7.48x** | pass |
| `gpu.biomed.hemodyn.f32` | `1024x256x64` | `gcd.10c` | 26.257 | 4.528 | **5.80x** | **6.61x** | pass |
| `biomed.hetero.hgo.f32` | `65536` | `vforce.10c` | 0.540 | 0.309 | **1.75x** | **1.62x** | pass |
| `biomed.hetero.hgo.f32` | `131072` | `vforce.10c` | 0.913 | 0.439 | **2.08x** | **2.55x** | pass |
| `biomed.hetero.hgo.f32` | `262144` | `vforce.10c` | 1.791 | 0.682 | **2.63x** | **2.59x** | pass |
| `biomed.hetero.hgo.f32` | `524288` | `vforce.10c` | 3.955 | 0.765 | **5.17x** | **3.03x** | pass |
| `biomed.hetero.pbpk.f32` | `4096x256` | `vforce.10c` | 5.489 | 1.028 | **5.34x** | **3.05x** | pass |
| `biomed.hetero.pbpk.f32` | `8192x256` | `vforce.10c` | 11.636 | 1.644 | **7.08x** | **6.00x** | pass |
| `biomed.hetero.pbpk.f32` | `16384x256` | `vforce.10c` | 20.028 | 3.112 | **6.44x** | **5.16x** | pass |
| `biomed.hetero.pbpk.f32` | `32768x256` | `vforce.10c` | 37.589 | 5.385 | **6.98x** | **6.48x** | pass |
| `biomed.hetero.muscle.f32` | `4096x32x6` | `gcd.10c` | 2.233 | 1.522 | **1.47x** | **1.99x** | pass |
| `biomed.hetero.muscle.f32` | `8192x32x6` | `gcd.10c` | 8.359 | 2.479 | **3.37x** | **4.13x** | pass |
| `biomed.hetero.muscle.f32` | `16384x32x6` | `gcd.10c` | 8.060 | 2.351 | **3.43x** | **4.38x** | pass |
| `biomed.hetero.muscle.f32` | `16384x48x8` | `gcd.10c` | 14.026 | 4.460 | **3.15x** | **3.44x** | pass |
| `gpu.biomed.bioheat.f32` | `64x64x64x32` | `mpsg.exl0` | 13.443 | 4.728 | **2.84x** | **2.90x** | pass |
| `gpu.biomed.bioheat.f32` | `96x96x64x32` | `mpsg.l0.ev` | 29.437 | 5.316 | **5.54x** | **5.68x** | pass |
| `gpu.biomed.bioheat.f32` | `128x128x64x16` | `vforce.10c` | 26.612 | 3.931 | **6.77x** | **6.69x** | pass |
| `gpu.biomed.bioheat.f32` | `128x128x64x32` | `vforce.10c` | 53.840 | 7.823 | **6.88x** | **8.69x** | pass |

*Against Apple `MPSGraph` directly (recorded in `trials` of the same Hold 1 run): `cardiac` reaches `3.32x - 16.09x`, `hemodyn` reaches `36.6x - 115.7x`, `hgo` reaches `6.20x - 17.79x`, and `bioheat` reaches `2.87x - 7.59x`. Peak sustained memory bandwidth reaches `142.5 GB/s` (`62.2%` of `229 GB/s`) on `biomed.hetero.hgo.f32` and `154.4 GB/s` (`67.4%` of `229 GB/s`) on `gpu.biomed.bioheat.f32`.*

### Non-Default Prime/Odd/Rectangular Shape Survey (20 Shapes, `seed=185`, `--reps 2`, 20/20 Pass, 20/20 Wins)

| Case | Size | Fastest Baseline | Base (ms) | Ours (ms) | Ratio | Check |
|---|---|---|---:|---:|---:|---|
| `gpu.biomed.cardiac.f32` | `131x197x1x47` | `vforce.10c` | 3.157 | 0.539 | **5.86x** | pass |
| `gpu.biomed.cardiac.f32` | `223x179x1x53` | `gcd.10c` | 5.228 | 0.715 | **7.31x** | pass |
| `gpu.biomed.cardiac.f32` | `53x71x23x29` | `gcd.10c` | 3.574 | 1.271 | **2.81x** | pass |
| `gpu.biomed.hemodyn.f32` | `199x97x53` | `gcd.10c` | 1.919 | 0.811 | **2.37x** | pass |
| `gpu.biomed.hemodyn.f32` | `389x131x47` | `gcd.10c` | 4.412 | 1.156 | **3.82x** | pass |
| `gpu.biomed.hemodyn.f32` | `617x227x59` | `gcd.10c` | 19.559 | 2.679 | **7.30x** | pass |
| `biomed.hetero.hgo.f32` | `77773` | `vforce.10c` | 0.622 | 0.326 | **1.91x** | pass |
| `biomed.hetero.hgo.f32` | `149993` | `vforce.10c` | 1.087 | 0.456 | **2.38x** | pass |
| `biomed.hetero.hgo.f32` | `299983` | `vforce.10c` | 2.129 | 0.792 | **2.69x** | pass |
| `biomed.hetero.hgo.f32` | `411119` | `vforce.10c` | 2.916 | 0.601 | **4.85x** | pass |
| `biomed.hetero.pbpk.f32` | `5113x199` | `vforce.10c` | 6.536 | 1.553 | **4.21x** | pass |
| `biomed.hetero.pbpk.f32` | `10007x211` | `vforce.10c` | 11.813 | 2.065 | **5.72x** | pass |
| `biomed.hetero.pbpk.f32` | `19997x173` | `vforce.10c` | 17.801 | 2.252 | **7.91x** | pass |
| `biomed.hetero.muscle.f32` | `5003x29x5` | `gcd.10c` | 2.173 | 1.316 | **1.65x** | pass |
| `biomed.hetero.muscle.f32` | `9001x37x7` | `gcd.10c` | 5.895 | 2.023 | **2.91x** | pass |
| `biomed.hetero.muscle.f32` | `12007x43x6` | `gcd.10c` | 8.803 | 2.130 | **4.13x** | pass |
| `biomed.hetero.muscle.f32` | `13001x53x9` | `gcd.10c` | 13.781 | 5.416 | **2.55x** | pass |
| `gpu.biomed.bioheat.f32` | `59x67x53x23` | `vforce.10c` | 9.242 | 2.985 | **3.10x** | pass |
| `gpu.biomed.bioheat.f32` | `83x79x47x19` | `mpsg.l0.ev` | 11.082 | 2.291 | **4.84x** | pass |
| `gpu.biomed.bioheat.f32` | `113x97x53x17` | `mpsg.exl1` | 17.636 | 2.778 | **6.35x** | pass |

### Sustained Thermal Holds (`6 x 30s` Continuous Execution, 111,350 Iterations, Zero Errors)

| Engine | Size | Calls (30s) | Mean (ms) | Min (ms) | First 5s (ms) | Last 5s (ms) | Drift | Errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gpu.biomed.cardiac.f32` | `256x256x1x64` | 38,920 | 0.771 | 0.715 | 0.775 | 0.777 | +0.32% | 0 |
| `gpu.biomed.hemodyn.f32` | `512x256x64` | 12,908 | 2.324 | 2.279 | 2.325 | 2.324 | -0.01% | 0 |
| `biomed.hetero.hgo.f32` | `524288` | 43,678 | 0.687 | 0.583 | 0.673 | 0.698 | +3.78% | 0 |
| `biomed.hetero.pbpk.f32` | `32768x256` | 5,293 | 5.669 | 4.959 | 5.711 | 5.467 | -4.28% | 0 |
| `biomed.hetero.muscle.f32` | `16384x48x8` | 6,950 | 4.317 | 3.097 | 4.247 | 4.519 | +6.42% | 0 |
| `gpu.biomed.bioheat.f32` | `128x128x64x32` | 3,601 | 8.331 | 8.133 | 8.300 | 8.204 | -1.16% | 0 |

## Honest Caveats

- **Tiny dispatch overhead**: on very small quick-test grids (`64x64x1x16` cardiac, `64x64x16` hemodynamics, or `1024x16x4` muscle), Metal command-buffer submission latency (`~150-300 us`) exceeds the sub-millisecond 10-core CPU L2-resident run time; use `BM_BIOMED_AUTO` or `BM_BIOMED_CPU` for small batches.
- **Explicit CFL limits on cardiac monodomain and 1D arterial hemodynamics**: both PDE integrators advance explicitly in space; callers must choose `dt` satisfying the anisotropic parabolic CFL (`max(D_par, D_perp) dt / dx^2 < 0.25` in 2D, `< 1/6` in 3D) and hyperbolic wave-speed CFL (`(|u| + c) dt / dx <= 0.5`).
- **Large vessels (`n_cells > 1024`)**: vessels exceeding `1024` cells fall back from the persistent TG-SRAM kernels to a single-CB global-memory multi-pass path, trading DRAM bandwidth for unbounded cell counts.
- **Musculoskeletal `D > 8` DOF tier**: `k_muscle_d8` packs 4 gait frames per threadgroup in `1.5 KiB` TG-SRAM for typical clinical joints (`D <= 8`), while higher-DOF full-body models (`9 <= D <= 16`) drop to 2 frames per threadgroup (`k_muscle`, e.g., `2.55x` on `13001x53x9`).
