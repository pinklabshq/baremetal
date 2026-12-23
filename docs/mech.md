# Computational Structural Mechanics Engine (`mech`)

`baremetal` provides a self-contained, Apple-compute-free C11, ARM64 NEON, Objective-C, and Metal GPU computational structural mechanics engine (`include/baremetal/mech.h`, `src/cpu_mech.c`, `src/gpu_mech.m`) targeting Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory). `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` — zero `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML` calls appear anywhere in the library.

## Six Computational Pillars

1. **Batched 3D Timoshenko Beam-Column Space Frames (`bm_{cpu,gpu}_mech_frame3d_f32`, `_encode`)**
   - Exact 12-DOF shear-deformable Timoshenko element stiffness $K_e = T^T K_{\text{loc}} T$ with shear parameters $\Phi_y = 12 E I_z / (\kappa_y G A L^2)$ and $\Phi_z = 12 E I_y / (\kappa_z G A L^2)$, arbitrary roll angle $\psi$, Dirichlet boundary enforcement, diagonal equilibration $S K S$, banded lower-triangular Cholesky $L L^T = S K S$, and nodal recovery of local member end forces $[N, V_y, V_z, T_x, M_y, M_z]$, combined axial/bending/torsion/shear von Mises stress, and support reactions.
   - **CPU (`src/cpu_mech.c`)**: 10-core parallel `double`-precision assembly and contiguous ARM64 NEON `vfmsq_f64` banded Cholesky factorization.
   - **GPU (`src/gpu_mech.m`)**: 1-simdgroup (32-thread) threadgroup-SRAM solver (`k_frame3d_sg32`) for $N \le 32, M \le 64$ caching element geometry, node incidence lists, and banded $K$ inside TG SRAM with row-parallel Cholesky and zero threadgroup barriers; wide-bandwidth / large-frame fallback (`k_frame3d_solve`) with compensated `df2` iterative refinement.

2. **Single-CB Mindlin-Reissner Shear-Deformable Plate Bending (`bm_{cpu,gpu}_mech_plate_f32`, `_encode`)**
   - 2D Mindlin-Reissner plate bending $(w, \theta_x, \theta_y)$ using exact $2 \times 2$ Gauss bending integration combined with shear-locking-free MITC4 transverse shear interpolation (zero hourglass modes, accurate from thin Kirchhoff $h/a = 0.01$ through thick Mindlin $h/a = 0.20$) under clamped, simply-supported, or free edges.
   - **GPU**: Entire matrix-free 9-point $3 \times 3$ stencil PCG (with optional geometric multigrid V-cycle preconditioning) encoded into a **single `MTLCommandBuffer`**: $16 \times 16$ halo-tiled $18 \times 18 \times 3$ SRAM `k_plate_ap`, compensated `df2` dot products, zero-CPU-sync convergence gating, and single-pass recovery of bending moments $(M_{xx}, M_{yy}, M_{xy})$ and transverse shears $(Q_x, Q_y)$.

3. **Batched Nonlinear Seismic Dynamics: HHT-$\alpha$ / Newmark-$\beta$ + Bouc-Wen Hysteresis (`bm_{cpu,gpu}_mech_seismic_f32`, `_encode`)**
   - Unconditionally stable Hilber-Hughes-Taylor HHT-$\alpha$ ($\alpha \in [-1/3, 0]$, $\gamma = (1 - 2\alpha)/2$, $\beta = (1 - \alpha)^2/4$) time integration of multi-story shear buildings under arbitrary ground accelerograms $\ddot{u}_g(t)$ with Rayleigh damping ($\alpha_0 M + \alpha_1 K_0$) and smooth rate-independent Bouc-Wen hysteresis:
     $$\dot{z} = A \dot{d} - \beta_{\text{bw}} |\dot{d}| |z|^{n-1} z - \gamma_{\text{bw}} \dot{d} |z|^n, \quad f_r = \alpha_r k_0 d + (1 - \alpha_r) k_0 z.$$
   - Per-step Newton-Raphson iterations with exact consistent tangent Jacobian and tridiagonal Thomas elimination; outputs peak roof displacement, peak inter-story drift, peak base shear, ductility demand, final state, and 5-term energy balance $(E_{\text{in}}, E_k, E_e, E_d, E_h)$.
   - **GPU**: Tiled ground-motion transpose (`k_seis_transpose_ag`) feeding coalesced register-resident tridiagonal Newton solver (`k_seis_fast` for $N_s \le 12$, device-scratch `k_seis_gen` up to $N_s = 64$).

4. **Batched Structural Linear & Geometric Buckling Eigenanalysis (`bm_{cpu,gpu}_mech_buckling_f32`, `_encode`)**
   - Solves generalized symmetric-definite eigenproblems $K_e \boldsymbol{\phi} = \lambda K_g \boldsymbol{\phi}$ (geometric buckling, sorted by smallest positive critical load factor $\lambda_{\text{cr}}$) and $K \boldsymbol{\phi} = \omega^2 M \boldsymbol{\phi}$ (free-vibration modal analysis) via Cholesky reduction, Householder tridiagonalization (`tred2`), implicit Wilkinson-shift QR (`tql2`), and canonicalized eigenvector back-solve with optional Rayleigh residuals.
   - **GPU**: Zero-spill 1-simdgroup-per-case solver (`k_buck_sg32`, $N \le 32$) with bank-conflict-free dynamic SRAM ($3 N (N+1)$ floats: $7.6\text{ KiB}$ at $N = 24$, $12.7\text{ KiB}$ at $N = 32$), hardware FMA `tred2`/`tql2`, and 32-thread parallel in-place back-solve $L^T \boldsymbol{\Phi} = Q$; 64-thread general solver (`k_buck_tg64`) for $33 \le N \le 64$.

5. **Single-CB 2D/3D SIMP Minimum-Compliance Topology Optimization (`bm_{cpu,gpu}_mech_topopt_f32`, `_encode`)**
   - Full Solid Isotropic Material with Penalization ($E(\rho_e) = E_{\min} + \rho_e^p (E_0 - E_{\min})$) loop on 2D Q4 and 3D H8 structured grids inside a **single `MTLCommandBuffer`**: warm-started matrix-free Jacobi-PCG ($16 \times 16$ halo-tiled `k_top_ap2d`, 3D `k_top_ap3d`), exact compliance sensitivity $\partial c / \partial \rho_e = -p \rho_e^{p-1} (E_0 - E_{\min}) \mathbf{u}_e^T \mathbf{k}_0 \mathbf{u}_e$, mesh-independent cone sensitivity filter, and 16-way parallel multi-section Optimality Criteria (`OC`) bisection (`k_top_oc_eval16`/`k_top_oc_step16`) preserving volume fraction $\frac{1}{N_e}\sum_e \rho_e = V_f$ and box bounds $[\rho_{\min}, 1]$.

6. **Batched Seismic Response Spectra & Der Kiureghian CQC / SRSS (`bm_{cpu,gpu}_mech_resp_spec_f32`, `_encode`)**
   - Exact piecewise-linear Duhamel Nigam-Jennings recurrence across batched ground-motion ensembles and period-damping grids, using a 12-term Taylor series for $\omega \Delta t \le 0.2$ and compensated `df2` coefficients otherwise, followed by exact Der Kiureghian CQC modal cross-correlation:
     $$\rho_{ij} = \frac{8 \sqrt{\zeta_i \zeta_j} (\zeta_i + r \zeta_j) r^{3/2}}{(1 - r^2)^2 + 4 \zeta_i \zeta_j r (1 + r^2) + 4 (\zeta_i^2 + \zeta_j^2) r^2}, \quad r = \frac{\min(T_i, T_j)}{\max(T_i, T_j)}.$$
   - **CPU**: 4-period ARM64 NEON (`float32x4_t`) recurrence loop across 10 cores.
   - **GPU**: 128-period threadgroups cooperatively caching 256-sample accelerogram tiles in 1 KiB TG SRAM (`k_resp_solve`) with 4x unrolled FMA recurrences.

## Unified-Memory `BM_MECH_HETERO`, Composable `_encode`, and Hardening

- **Whole-Machine `BM_MECH_HETERO`**: Partitions independent batch elements (`frame3d`, `seismic`, `buckling`, `resp_spec`) across 20 Metal GPU cores and 10 CPU P-cores on strict 128-byte cache-line-disjoint output boundaries (`hetero_align_cut`), with shape-keyed warm-clock EMA throughput calibration, periodic 64-call recalibration even when `info == NULL`, mutex-protected `bm_gpu_mech_set_split`, and automatic GPU-only fallback for `MTLStorageModePrivate` under `BM_MECH_AUTO`.
- **Single-CB Composable `_encode` APIs**: All 6 pillars expose `bm_gpu_mech_*_f32_encode(...)` accepting a caller-owned `MTLCommandBuffer` and an optional 16-byte device summary buffer, using a per-slot `MTLSharedEvent`-gated scratch pool (`encodeSignalEvent:` without `addCompletedHandler`), enabling arbitrary multi-pillar GPU pipelines at non-zero byte offsets with zero host stalls.
- **Numerical & Contract Hardening**:
  - Runtime-compiled MSL with `MTLMathModeSafe`.
  - Strict validation precedence `BM_ERR_ARG` (device/bounds/overlap/private-mode checks before any CPU dispatch) $\to$ `BM_ERR_NONFINITE` $\to$ `BM_ERR_RANGE` across CPU, GPU, and `MTLStorageModePrivate` inputs.
  - Explicit `!isfinite` guards before every SIMD/MSL min/max/clamp, direct division `/ x` (no G16 FTZ `1.0f / x`), derived positive-product overflow/underflow checks (`isfinite(prod) && prod > 0 && isfinite(1 / prod)`), and uniform `simd_broadcast` / `tg_skip` control flow before early status returns.

## Analytical Proofs & Verification (`tests/test_mech.m`)

- **Pillar 1 (`frame3d`)**: Exact cantilever deflection $w_{\text{tip}} = \frac{PL^3}{3EI} + \frac{PL}{\kappa G A}$ and rotation $\theta_{\text{tip}} = \frac{PL^2}{2EI}$ (exact shear term to $< 10^{-5}$), Euler-Bernoulli limit ($\kappa G A \to \infty$), statically indeterminate propped-cantilever reaction $R_B = \frac{3}{8} q L$, and global equilibrium $\sum \mathbf{F} = \mathbf{0}, \sum \mathbf{M} = \mathbf{0}$.
- **Pillar 2 (`plate`)**: Exact Navier double-Fourier series for thin ($h/a = 0.01$) and thick ($h/a = 0.20$) simply-supported plates with zero shear locking, exact zero-load rest state, and exact biaxial symmetry.
- **Pillar 3 (`seismic`)**: Exact undamped Newmark energy conservation, linear harmonic Duhamel steady-state amplification $|H(\omega)|$, Bouc-Wen ultimate yield limit $z_{\max} = (A / (\beta + \gamma))^{1/n}$, and global energy balance $E_{\text{in}} = E_k + E_e + E_d + E_h$.
- **Pillar 4 (`buckling`)**: All four classical Euler column critical loads $P_{\text{cr}} = \pi^2 E I / (K L)^2$ ($K \in \{1.0, 2.0, 0.5, 0.6992\}$ to $< 10^{-4}$), $K_g$-orthonormality, Rayleigh quotient identity, and free-vibration modal eigenanalysis.
- **Pillar 5 (`topopt`)**: Central finite-difference compliance sensitivity verification, exact volume fraction conservation ($\sum \rho_e / N_e = V_f$ to $< 10^{-5}$), box-bound invariance, and monotonic compliance reduction in both 2D Q4 and 3D H8.
- **Pillar 6 (`resp_spec`)**: Rigid-structure PGA limit ($T \to 0 \implies S_a \to \text{PGA}$), long-period PGD limit ($T \to \infty \implies S_d \to \text{PGD}$), CQC symmetry/positive-semidefiniteness, SRSS limit ($r \to 0$), and coherent-sum limit ($r = 1, \zeta_i = \zeta_j \implies \rho_{ij} = 1$).
- **Hardware & Concurrency (`mech_hw`)**: 1T/10T/CPU/GPU/HETERO/AUTO parity across all kernel tiers, `check_range` before CPU dispatch, 4-mode `MTLStorageModePrivate` matrix + `NONFINITE > RANGE` with `info == NULL`, single-CB chaining of all 6 `_encode` APIs at `off = 4` between `0xA5` guard canaries + 10 concurrent in-flight CBs, HETERO `0.01/0.50/0.99` splits + 66-call `info == NULL` recalibration, and 4-caller shared-handle GPU/HETERO/`_encode`/`set_split` TSan stress.

## Apple M4 Pro Benchmarks (`Mac16,7`, macOS 27.2)

### Default Shapes: Hot & Cold Head-to-Head (`bm vs --cold --reps 3`)

All 24 default shapes (48 hot + cold pairs) pass verification and beat the fastest passing Apple baseline (`MPSGraph` `ex1`/`ex0`/`l1`/`l0` + `.ev`, `Accelerate` `$NEWLAPACK` / `vDSP` / `vForce`, and 10-core `GCD`):

| Case | Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Speedup | Cold Base (ms) | Cold Ours (ms) | Cold Speedup | Ours `rel_l2` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mech.hetero.frame3d.f32` | `256x16` | `gcd10` | 1.165 | 0.848 | **1.37x** | 1.091 | 0.790 | **1.38x** | `2.65e-5` |
| `mech.hetero.frame3d.f32` | `512x16` | `gcd10` | 2.144 | 1.153 | **1.86x** | 2.143 | 1.012 | **2.12x** | `2.69e-5` |
| `mech.hetero.frame3d.f32` | `512x24` | `gcd10` | 3.559 | 2.194 | **1.62x** | 3.680 | 2.078 | **1.77x** | `5.93e-5` |
| `mech.hetero.frame3d.f32` | `1024x24` | `gcd10` | 6.899 | 3.989 | **1.73x** | 7.004 | 3.972 | **1.76x** | `5.99e-5` |
| `gpu.mech.plate.f32` | `128x128x64` | `ex1.ev` | 6.295 | 1.816 | **3.47x** | 6.768 | 2.485 | **2.72x** | `2.27e-6` |
| `gpu.mech.plate.f32` | `256x256x64` | `ex0.ev` / `ex1.ev` | 5.855 | 2.428 | **2.41x** | 6.008 | 2.450 | **2.45x** | `2.92e-6` |
| `gpu.mech.plate.f32` | `512x512x64` | `ex1.ev` / `l0.ev` | 12.663 | 7.371 | **1.72x** | 12.585 | 7.376 | **1.71x** | `2.61e-6` |
| `gpu.mech.plate.f32` | `512x512x128` | `ex1.ev` / `l0` | 24.799 | 14.498 | **1.71x** | 25.348 | 14.514 | **1.75x** | `1.47e-6` |
| `mech.hetero.seismic.f32` | `2048x512` | `gcd10` | 112.329 | 17.138 | **6.55x** | 1222.716 | 17.537 | **69.72x** | `3.86e-5` |
| `mech.hetero.seismic.f32` | `4096x512` | `gcd10` | 272.759 | 21.714 | **12.56x** | 238.309 | 20.968 | **11.37x** | `3.86e-5` |
| `mech.hetero.seismic.f32` | `4096x1024` | `gcd10` | 437.823 | 37.841 | **11.57x** | 470.709 | 37.584 | **12.52x** | `7.05e-5` |
| `mech.hetero.seismic.f32` | `8192x1024` | `gcd10` | 933.195 | 53.988 | **17.29x** | 699.907 | 53.772 | **13.02x** | `7.04e-5` |
| `mech.hetero.buckling.f32` | `512x24` | `lapack` | 2.174 | 1.285 | **1.69x** | 2.166 | 0.955 | **2.27x** | `1.80e-7` |
| `mech.hetero.buckling.f32` | `1024x24` | `lapack` | 4.315 | 2.056 | **2.10x** | 3.958 | 2.371 | **1.67x** | `1.79e-7` |
| `mech.hetero.buckling.f32` | `1024x32` | `lapack` | 8.982 | 4.422 | **2.03x** | 10.976 | 4.684 | **2.34x** | `1.70e-7` |
| `mech.hetero.buckling.f32` | `2048x32` | `lapack` | 18.100 | 7.885 | **2.30x** | 17.461 | 8.232 | **2.12x** | `1.72e-7` |
| `gpu.mech.topopt.f32` | `128x64x16` | `gcd10` / `ex1` | 38.923 | 6.964 | **5.59x** | 86.103 | 59.346 | **1.45x** | `1.21e-5` |
| `gpu.mech.topopt.f32` | `256x128x16` | `ex0` / `l0.ev` | 141.147 | 113.054 | **1.25x** | 97.943 | 17.471 | **5.61x** | `3.66e-5` |
| `gpu.mech.topopt.f32` | `384x192x16` | `vdsp` / `gcd10` | 124.599 | 18.188 | **6.85x** | 114.944 | 18.288 | **6.29x** | `9.75e-3` |
| `gpu.mech.topopt.f32` | `512x256x16` | `ex0.ev` / `l1.ev` | 133.959 | 29.271 | **4.58x** | 133.836 | 29.288 | **4.57x** | `7.68e-3` |
| `mech.hetero.resp_spec.f32` | `512x128` | `vforce` | 22.696 | 1.067 | **21.27x** | 22.693 | 1.092 | **20.78x** | `3.92e-6` |
| `mech.hetero.resp_spec.f32` | `1024x128` | `l0.ev` | 30.900 | 1.330 | **23.23x** | 30.950 | 1.343 | **23.05x** | `3.32e-6` |
| `mech.hetero.resp_spec.f32` | `1024x256` | `ex0.ev` | 51.811 | 2.481 | **20.88x** | 50.596 | 2.497 | **20.26x** | `3.32e-6` |
| `mech.hetero.resp_spec.f32` | `2048x256` | `ex1.ev` / `ex0.ev` | 93.553 | 4.791 | **19.53x** | 93.827 | 4.801 | **19.54x** | `2.64e-6` |

### Non-Default Prime / Odd / Rectangular Survey (`--reps 2`, 20/20 Pass)

| Case | Prime / Odd Shapes | Speedup Range vs Fastest Apple Base |
| --- | --- | ---: |
| `mech.hetero.frame3d.f32` | `193x13`, `389x19`, `733x29` | **1.66x – 2.18x** |
| `gpu.mech.plate.f32` | `97x83x37`, `193x149x41`, `311x257x53` | **1.84x – 3.13x** |
| `mech.hetero.seismic.f32` | `1543x389`, `3079x521`, `5113x769` | **3.53x – 10.51x** |
| `mech.hetero.buckling.f32` | `389x19`, `769x29`, `1277x37`, `641x47` | **1.02x – 1.69x** |
| `gpu.mech.topopt.f32` | `97x53x11`, `193x97x13`, `277x149x11` | **2.72x – 4.57x** |
| `mech.hetero.resp_spec.f32` | `389x97`, `769x151`, `1277x199`, `641x277` | **17.91x – 25.20x** |

### Sustained 30-Second Thermal Holds (6 Pillars, Zero Failures)

| Pillar | Shape | Wall (s) | Calls | Early 0–5s Median (ms) | Late 25–30s Median (ms) | Retention (`early / late`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mech.hetero.frame3d.f32` | `1024x24` | 30.00 | 7,424 | 4.039 | 3.996 | **1.011x** |
| `gpu.mech.plate.f32` | `512x512x128` | 30.01 | 2,035 | 14.522 | 14.508 | **1.001x** |
| `mech.hetero.seismic.f32` | `8192x1024` | 30.03 | 538 | 54.850 | 53.926 | **1.017x** |
| `mech.hetero.buckling.f32` | `2048x32` | 30.00 | 4,012 | 6.822 | 6.943 | **0.983x** |
| `gpu.mech.topopt.f32` | `512x256x16` | 30.02 | 1,022 | 29.377 | 29.394 | **0.999x** |
| `mech.hetero.resp_spec.f32` | `2048x256` | 30.00 | 6,084 | 4.793 | 4.793 | **1.000x** |
