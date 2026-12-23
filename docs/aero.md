# Whole-Machine Computational Aerodynamics & Aeroelasticity (`aero`)

`include/baremetal/aero.h` provides six batched computational aerodynamics and aeroelasticity engines for Apple Silicon, implemented without Apple compute frameworks (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`). Every operation runs across three execution tiers:

- **10-core pure normal-mode ARM64 NEON CPU** (`src/cpu_aero.c`): zero SVE instructions outside streaming mode, thread-local scratch reuse, SoA NEON4 Biot-Savart assembly, 4x8 NEON blocked LU, recursive SME2 TRSM with stack-packed L1D leaves, and lock-free batch partitioning across performance cores.
- **20-core Metal GPU** (`src/gpu_aero.m`): runtime-compiled compute MSL (`MTLLanguageVersion3_0`, `MTLMathModeSafe`), `MTLSharedEvent`-synchronized scratch pool with zero completion handlers, persistent L2-resident `simdgroup_float8x8` blocked LU kernels, and composable single-command-buffer `_encode` variants accepting private `MTLBuffer` storage and arbitrary 4-byte-aligned byte offsets.
- **Unified-memory `BM_AERO_HETERO`**: partitions independent flight conditions, airfoils, boundary-layer marches, wings, rotor sweeps, and flutter speed sweeps across GPU and CPU on strict 128-byte cache-line-disjoint output boundaries with shape-keyed warm-clock EMA calibration, rate-gated solo probes (`cpu_rate >= 0.35 * gpu_rate` / `gpu_frac < 0.70`), unsplittable-batch solo fallback, 64-call periodic recalibration, and `bm_gpu_aero_set_split` override.

## Data Shapes & Engines

1. **3D Horseshoe Vortex-Lattice Method (`bm_{cpu,gpu}_aero_vlm_f32`, + `_encode`)**:
   - Inputs: bound-vortex endpoints `v1_xyz[N, 3], v2_xyz[N, 3]`, control points `cp_xyz[N, 3]`, panel normals `nrm_xyz[N, 3]`, areas `area[N]`, and flight conditions `cond[C, 6]` (`alpha, beta, p_hat, q_hat, r_hat, V_inf`, `N <= 4096`).
   - Assembles the full Biot-Savart horseshoe-vortex aerodynamic influence matrix `A[N, N]` and Trefftz-plane far-field downwash matrix `T[N, N]`, solves `A * Gamma = b` across all `C` conditions via partial-pivoted LU, and computes circulation `gamma_out[C, N]`, panel pressure jump `dcp_out[C, N]`, and aerodynamic coefficients `(C_L, C_Di, C_Y, C_l, C_m, C_n, e_osw, residual)` in `coeffs_out[C, 8]`.
   - `BM_AERO_HETERO` overlaps GPU and SoA NEON4 assembly across disjoint row ranges, factors `LU` using SME2 `bm_cpu_sgetrf` (`N <= 1024`, with asynchronous GPU `T`-only assembly) or whole-machine GPU+SME2 lookahead `bm_gpu_lapack_sgetrf` (`N > 1024`), solves multi-RHS via recursive SME2 TRSM with 8 KiB stack-packed L1D leaves, and evaluates `T * Gamma` and `A * Gamma` with `bm_sme_sgemm`.

2. **2D Linear-Strength Airfoil Vortex-Panel Method & Compressible Sweep (`bm_{cpu,gpu}_aero_panel2d_f32`, + `_encode`)**:
   - Inputs: closed airfoil coordinates `nodes_xy[B, N + 1, 2]` (or single `[N + 1, 2]` with `BM_AERO_P2D_SHARED_GEOM`), angles of attack `alpha_rad[B]`, and optional Mach numbers `mach[B] < 0.7` (`N in [4, 512]`).
   - Solves Lewis-style linear-vortex boundary equations enforcing the exact Kutta trailing-edge condition `gamma_0 + gamma_N = 0` (`(N + 2) x (N + 2)` system with streamfunction constant `psi_0`), applies Prandtl-Glauert or Karman-Tsien compressibility corrections, and outputs nodal strengths `gamma_out[B, N + 1]`, surface velocity `vt_out[B, N]`, pressure distribution `cp_out[B, N]`, and summary coefficients `(C_l_circ, C_l_cp, C_m_c4, x_stag, y_stag, kutta_res, lin_res, chord)`.
   - GPU dispatches a persistent L2-resident fused kernel (`aero_p2d_fused`, `<= 80` active slots) that caches airfoil geometry in threadgroup SRAM and factors the `(N + 2) x (N + 2)` matrix with blocked `NB = 16` `simdgroup_float8x8` LU in place; CPU uses 4x8 NEON register-blocked LU.

3. **Integral Viscous Boundary-Layer Solver (`bm_{cpu,gpu}_aero_bl_f32`, + `_encode`)**:
   - Inputs: strictly increasing arc-length stations `s_arc[B, S]`, edge velocities `ue[B, S]`, and Reynolds numbers `re_num[B]` (`S >= 4`).
   - Marches Thwaites laminar quadrature with 48-bit Knuth TwoSum compensated accumulation (`integ_hi + integ_lo`) to prevent float32 drift near the Michel transition threshold `Re_theta >= 1.174 * (1 + 22400 / Re_s) * Re_s^0.46` (or forced `x_tr_forced`), transitions to RK4 coupled Head turbulent entrainment ODEs `(theta, H_1)` with Ludwieg-Tillmann skin friction `C_f`, detects laminar and turbulent separation, and computes Squire-Young wake profile drag `C_d,p`.
   - GPU stages 32-case tiles in 32x33 bank-free threadgroup SRAM for coalesced reads and writes across all `S` stations.

4. **Nonlinear Prandtl Lifting-Line Wing Solver (`bm_{cpu,gpu}_aero_lifting_line_f32`, + `_encode`)**:
   - Inputs: spanwise chord `chord[B, M]`, geometric twist `twist[B, M]`, wing configuration `wing_cfg[B, 8]` (`b, V_inf, alpha_root, cl_alpha, alpha_L0, cl_max, cd0, cd2`), and optional tabulated viscous polars (`M in [4, 256]`).
   - Solves the nonlinear Prandtl integro-differential lifting-line equations over cosine-clustered stations via damped Newton-Raphson with analytic Jacobian and smooth post-stall roll-off, outputting spanwise circulation `gamma_out[B, M]`, effective angle `alpha_eff_out`, sectional `(c_l, c_di)`, and wing `(C_L, C_Di, C_D_visc, C_D_tot, e_osw, max_res, conv_flag, iters)`.
   - GPU runs an SRAM-resident solver (`M <= 64`) with parallel forward/back substitution and a persistent L2-resident blocked `NB = 16` `simdgroup_float8x8` LU solver (`64 < M <= 256`).

5. **Rotor, Propeller & Wind-Turbine Blade-Element Momentum Theory (`bm_{cpu,gpu}_aero_bemt_f32`, + `_encode`)**:
   - Inputs: radial blade stations `blade[Nr, 8]` (`r, dr, chord, twist, cl0, cl_alpha, cd0, cd2`), optional per-station stall limits `polar_stall[Nr, 4]`, and batched operating points `op[B, 4]` (`V_inf, omega, pitch, rho`, `Nr in [2, 256]`).
   - Solves Ning's globally convergent 1-variable inflow-angle residual `R(phi) = 0` via bracketed Brent root-finding with Prandtl tip and hub loss factors `F(phi)` and Buhl/Glauert high-induction turbulent-wake correction across wind-turbine, propeller, and hover modes, integrating `(T, Q, P, C_T, C_Q, C_P, eta_or_FM, max_res)`.
   - GPU dynamically sizes threadgroups (`32 / 64 / 128` threads) to match `Nr` with zero idle lanes and uses simdgroup reductions for radial load integration.

6. **Unsteady Theodorsen Aerodynamics & `p-k` Aeroelastic Flutter Sweep (`bm_{cpu,gpu}_aero_flutter_pk_f32`, + `_encode`)**:
   - Inputs: batched modal matrices `M, C (optional), K, Q0 (optional), Q1, Q2, Qc, Qc1` (`[B, Nm, Nm]`, `Nm in [1, 32]`) and flight states `flight[B, 4]` (`U, rho, b_semi, M_inf`).
   - Evaluates Theodorsen's circulation function `C(k) = F(k) + i G(k) = H_1^(2)(k) / (H_1^(2)(k) + i H_0^(2)(k))` via baremetal Bessel `J_0, J_1, Y_0, Y_1` Chebyshev/asymptotic expansions (`bm_aero_theodorsen_f32`), solves the Hassig `p-k` nonlinear complex aeroelastic eigenvalue problem via initial 2Nm state-space Hessenberg + Francis double-shift QR followed by coupled reduced-frequency matching `k = Im(p)` and complex inverse/Newton refinement, outputting modal frequencies `omega_out[B, Nm]`, structural dampings `damp_out[B, Nm]`, matched `k_out`, `ck_out`, and interpolated flutter boundaries `(U_f, omega_f, mode_idx, found)` across each `n_speeds` sweep.
   - GPU keeps the entire `2Nm x 2Nm` Hessenberg matrix in threadgroup SRAM (`sH[32 * 33]`) for `Nm <= 16` with 32-thread parallel Francis QR bulge chasing and zero device scratch allocation.

## Verification Proofs (`tests/test_aero.m`)

- **3D VLM**: high-aspect-ratio thin-airfoil lift slope approaching `2*pi`, Prandtl elliptic-wing minimum induced drag (`C_Di = C_L^2 / (pi * AR)`, Oswald efficiency `e ~ 1.0`), exact left-right symmetry (`C_l = C_n = 0` at `beta = p = r = 0`), linear residual `< 1e-5`, and `< 1e-5` parity vs pure-`double`.
- **2D Vortex-Panel**: symmetric NACA thin-airfoil lift `C_l ~ 2*pi*sin(alpha)`, `C_m,c/4 ~ 0`, odd symmetry `C_l(-alpha) = -C_l(alpha)`, exact Kutta condition `|gamma_0 + gamma_N| < 1e-5`, `SHARED_GEOM` equivalence, Karman-Tsien and Prandtl-Glauert compressibility scaling, and `< 1e-5` pure-`double` parity.
- **Integral BL**: Blasius flat-plate laminar analytical laws (`theta(x)/x = 0.664/sqrt(Re_x)`, `C_f(x) = 0.664/sqrt(Re_x)`, `C_D = 1.328/sqrt(Re_L)` within `< 1%`), turbulent Schlichting skin-friction scaling, forced transition, monotonic separation shift under adverse pressure gradient, and `< 1e-5` pure-`double` parity.
- **Lifting-Line**: exact Glauert elliptic planform closed-form solution (`C_L = a0*alpha / (1 + a0/(pi*AR))`, `e = 1.0000`), nonlinear stall roll-off, tabulated polar interpolation, nonlinear residual `< 1e-5`, and `< 1e-5` pure-`double` parity.
- **BEMT**: Betz actuator-disk power limit (`C_P <= 16/27`), ideal zero-drag hover Figure of Merit (`FM -> 1`), propulsive forward flight, exact `|R(phi)| < 1e-6` convergence on 100% of stations, and `< 1e-5` pure-`double` parity.
- **Theodorsen & `p-k` Flutter**: exact Theodorsen limits (`C(0) = 1`, `C(inf) = 0.5`) and tabulated Hankel values to `< 1e-5`, exact vacuum structural frequency recovery as `rho -> 0`, 2-DOF typical-section pitch-plunge flutter boundary match, and `< 1e-5` pure-`double` parity.
- **Cross-mode & hardware integrity**: `1T == 10T == GPU == HETERO == AUTO` parity across all six engines, `NONFINITE > RANGE > ARG` precedence, strict buffer bounds and overlap rejection, 4-mode `MTLStorageModePrivate` matrix, single-CB 6-pillar `_encode` composition at `off = 4` with `0xA5` guard canaries and 10 in-flight CBs, extreme `0.01 / 0.50 / 0.99` HETERO splits with 66-call `info == NULL` recalibration, and 4-caller shared-handle concurrency under TSan.

## Apple M4 Pro Benchmarks (`Mac16,7`, 24 GiB, macOS 27.2)

### Hold 1: Default Sizes (`bm vs --cold --reps 3`, 24/24 Pass, 20/24 Hot Wins)

| Case | Size | Fastest Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | Check |
|---|---|---|---:|---:|---:|---:|---|
| `aero.hetero.vlm.f32` | `512x64` | `acc.10c` | 0.601 | 0.761 | 0.79x | 0.78x | pass |
| `aero.hetero.vlm.f32` | `1024x64` | `acc.10c` | 2.481 | 2.944 | 0.84x | 0.66x | pass |
| `aero.hetero.vlm.f32` | `1024x128` | `acc.10c` | 2.925 | 3.552 | 0.82x | 0.87x | pass |
| `aero.hetero.vlm.f32` | `2048x64` | `acc.10c` | 8.668 | 9.105 | 0.95x | 0.88x | pass |
| `aero.hetero.panel2d.f32` | `256x128` | `acc.10c` | 3.278 | 2.919 | **1.12x** | 1.40x | pass |
| `aero.hetero.panel2d.f32` | `512x128` | `acc.10c` | 9.573 | 5.591 | **1.71x** | 1.63x | pass |
| `aero.hetero.panel2d.f32` | `256x256` | `acc.10c` | 13.746 | 12.242 | **1.12x** | 1.09x | pass |
| `aero.hetero.panel2d.f32` | `512x256` | `acc.10c` | 27.764 | 19.983 | **1.39x** | 1.26x | pass |
| `aero.hetero.bl.f32` | `4096x256` | `gcd.10c` | 12.339 | 1.177 | **10.49x** | 10.08x | pass |
| `aero.hetero.bl.f32` | `8192x256` | `vforce.10c` | 26.755 | 2.095 | **12.77x** | 12.04x | pass |
| `aero.hetero.bl.f32` | `8192x512` | `gcd.10c` | 49.203 | 4.108 | **11.98x** | 12.23x | pass |
| `aero.hetero.bl.f32` | `16384x512` | `vforce.10c` | 100.295 | 7.423 | **13.51x** | 13.66x | pass |
| `aero.hetero.lifting_line.f32` | `2048x64` | `acc.10c` | 7.424 | 4.800 | **1.55x** | 1.76x | pass |
| `aero.hetero.lifting_line.f32` | `4096x64` | `gcd.10c` | 13.070 | 7.582 | **1.72x** | 1.71x | pass |
| `aero.hetero.lifting_line.f32` | `2048x128` | `acc.10c` | 26.234 | 16.603 | **1.58x** | 1.53x | pass |
| `aero.hetero.lifting_line.f32` | `4096x128` | `acc.10c` | 50.770 | 32.764 | **1.55x** | 1.64x | pass |
| `aero.hetero.bemt.f32` | `16384x64` | `gcd.10c` | 41.694 | 1.490 | **27.99x** | 10.77x | pass |
| `aero.hetero.bemt.f32` | `32768x64` | `gcd.10c` | 82.417 | 2.843 | **28.99x** | 28.17x | pass |
| `aero.hetero.bemt.f32` | `32768x128` | `gcd.10c` | 159.111 | 5.550 | **28.67x** | 28.75x | pass |
| `aero.hetero.bemt.f32` | `65536x128` | `gcd.10c` | 315.807 | 10.982 | **28.76x** | 29.18x | pass |
| `aero.hetero.flutter_pk.f32` | `4096x8` | `gcd.10c` | 11.579 | 8.265 | **1.40x** | 1.33x | pass |
| `aero.hetero.flutter_pk.f32` | `8192x8` | `gcd.10c` | 23.647 | 18.278 | **1.29x** | 1.03x | pass |
| `aero.hetero.flutter_pk.f32` | `4096x16` | `gcd.10c` | 61.946 | 42.426 | **1.46x** | 1.50x | pass |
| `aero.hetero.flutter_pk.f32` | `8192x16` | `gcd.10c` | 130.887 | 94.268 | **1.39x** | 1.78x | pass |

**VLM baseline note:** For single-matrix `N <= 2048` 3D VLM solves, a single dense `N x N` LU factorization dominates total runtime. Apple's closed-source Accelerate `$NEWLAPACK sgetrf_` reaches `0.30 / 1.20 / 5.26 ms` at `N = 512 / 1024 / 2048`, putting our Apple-compute-free SME2/GPU lookahead solver at `0.79x–0.95x` vs `acc.10c` (`9.11 ms` vs `8.67 ms` at `2048x64`), while outperforming Apple's GPU stack (`MPSGraph + MPSMatrixLU`) by **4.5x–9.2x** (`46.6 ms` at `2048x64`, `16.3 ms` at `1024x64`, `7.0 ms` at `512x64`) and 10-core GCD by **8.7x–32.2x** (`293.4 ms` at `2048x64`).

### Non-Default Prime/Odd Shape Survey (20 Shapes, `seed=180`, `--reps 2`, 20/20 Pass)

| Case | Size | Fastest Baseline | Base (ms) | Ours (ms) | Ratio | Check |
|---|---|---|---:|---:|---:|---|
| `aero.hetero.vlm.f32` | `384x45` | `acc.10c` | 0.359 | 0.747 | 0.48x | pass |
| `aero.hetero.vlm.f32` | `760x87` | `acc.10c` | 1.330 | 2.050 | 0.65x | pass |
| `aero.hetero.vlm.f32` | `1536x52` | `acc.10c` | 4.216 | 6.128 | 0.69x | pass |
| `aero.hetero.panel2d.f32` | `183x96` | `acc.10c` | 1.850 | 1.533 | **1.21x** | pass |
| `aero.hetero.panel2d.f32` | `333x174` | `acc.10c` | 9.455 | 5.517 | **1.71x** | pass |
| `aero.hetero.panel2d.f32` | `157x224` | `acc.10c` | 6.956 | 4.814 | **1.45x** | pass |
| `aero.hetero.bl.f32` | `3117x193` | `gcd.10c` | 7.578 | 2.488 | **3.05x** | pass |
| `aero.hetero.bl.f32` | `5003x271` | `gcd.10c` | 18.607 | 1.365 | **13.63x** | pass |
| `aero.hetero.bl.f32` | `7777x389` | `gcd.10c` | 40.485 | 3.198 | **12.66x** | pass |
| `aero.hetero.bl.f32` | `11113x433` | `gcd.10c` | 59.926 | 4.308 | **13.91x** | pass |
| `aero.hetero.lifting_line.f32` | `1531x47` | `gcd.10c` | 3.157 | 3.081 | **1.02x** | pass |
| `aero.hetero.lifting_line.f32` | `2777x83` | `acc.10c` | 18.851 | 10.076 | **1.87x** | pass |
| `aero.hetero.lifting_line.f32` | `3331x101` | `acc.10c` | 33.417 | 18.264 | **1.83x** | pass |
| `aero.hetero.lifting_line.f32` | `1999x113` | `acc.10c` | 22.908 | 13.803 | **1.66x** | pass |
| `aero.hetero.bemt.f32` | `11117x53` | `gcd.10c` | 29.015 | 4.197 | **6.91x** | pass |
| `aero.hetero.bemt.f32` | `23459x79` | `gcd.10c` | 71.019 | 3.128 | **22.70x** | pass |
| `aero.hetero.bemt.f32` | `41231x107` | `gcd.10c` | 173.612 | 6.944 | **25.00x** | pass |
| `aero.hetero.flutter_pk.f32` | `3104x6` | `gcd.10c` | 5.519 | 2.941 | **1.88x** | pass |
| `aero.hetero.flutter_pk.f32` | `5136x10` | `gcd.10c` | 22.339 | 16.434 | **1.36x** | pass |
| `aero.hetero.flutter_pk.f32` | `6144x13` | `gcd.10c` | 52.391 | 37.275 | **1.41x** | pass |

### Sustained Thermal Stability (`6 x 30 s` Continuous `BM_AERO_HETERO` Holds)

| Engine | Shape | Iterations | First 5 s | Last 5 s | Retention | Thermal State | Errors |
|---|---|---:|---:|---:|---:|---|---:|
| `vlm` | `1024x64` | 11,603 | 392.08/s | 403.48/s | 102.9% | nominal -> nominal | 0 |
| `panel2d` | `512x128` | 6,020 | 206.24/s | 190.56/s | 92.4% | nominal -> nominal | 0 |
| `bl` | `8192x512` | 8,578 | 285.93/s | 286.09/s | 100.1% | nominal -> nominal | 0 |
| `lifting_line` | `4096x64` | 3,390 | 117.02/s | 113.39/s | 96.9% | nominal -> nominal | 0 |
| `bemt` | `32768x128` | 5,050 | 166.33/s | 168.51/s | 101.3% | nominal -> nominal | 0 |
| `flutter_pk` | `4096x8` | 2,392 | 78.56/s | 74.24/s | 94.5% | nominal -> nominal | 0 |
