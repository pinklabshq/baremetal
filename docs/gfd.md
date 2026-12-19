# Baremetal Atmospheric & Ocean Geophysical Fluid Dynamics Engine (`gfd`)

A 100% Apple-compute-free (zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `Sparse`, or `CoreML` symbols inside `libbaremetal.dylib`) whole-machine atmospheric and ocean geophysical fluid dynamics engine for Apple Silicon across 10-core normal-mode ARM64 NEON CPU (`src/cpu_gfd.c`), runtime-compiled Metal GPU (`src/gpu_gfd.m`), and unified-memory concurrent GPU + CPU execution (`BM_GFD_HETERO`).

## Hardware & Measurement Baseline

All measurements below were collected on:
- **Machine:** Apple M4 Pro (`Mac16,7`), 10 P-cores + 4 E-cores, 20-core G16 Metal GPU (`applegpu_g16s`), 24 GiB LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references)
- **Software:** macOS 27.2 (`26B123`), Apple clang 21, CMake 4.0.3, Command Line Tools only (runtime MSL compilation with `MTLMathModeSafe`)
- **Build:** Release (`-O3`, `-Wall -Wextra -Werror`, zero warnings), `info = NULL` inside every timed loop, zero `addCompletedHandler` callbacks, per-slot `MTLSharedEvent` scratch recycling

## Architecture Overview

| Pillar | Public API | CPU Engine (`src/cpu_gfd.c`) | GPU Engine (`src/gpu_gfd.m`) | Whole-Machine `BM_GFD_HETERO` |
|---|---|---|---|---|
| **1a. Forward SHT** | `bm_{cpu,gpu}_gfd_sht_fwd_f32` (+ `_encode`) | 10-core GCD + NEON radix-2/4 real-to-complex longitude FFT + 53-bit `double` equatorial-parity Legendre (`[m, col, n_half]`, 4x2 NEON latitude blocking) | Single-CB packed North/South radix-2/4 longitude FFT + 64-degree `simdgroup_float8x8` MMA Legendre (`b >= 4`) or 48-bit double-float Legendre (`b < 4`) | Splits independent batch fields across GPU + CPU on 128 B cache-line-disjoint boundaries; falls through to GPU-only when minimum aligned CPU slice exceeds GPU latency |
| **1b. Inverse SHT** | `bm_{cpu,gpu}_gfd_sht_inv_f32` (+ `_encode`) | 10-core GCD + 53-bit `double` equatorial-parity Legendre + NEON complex-to-real longitude FFT | Single-CB 128-latitude `simdgroup_float8x8` MMA Legendre + packed North/South inverse longitude FFT | Splits independent batch fields across GPU + CPU with EMA warm-clock calibration and 64-call periodic recalibration |
| **2. Rotating-Sphere SWE** | `bm_{cpu,gpu}_gfd_swe_step_f32` (+ `_encode`) | 10-core NEON vector SHT $(\zeta,\delta) \to (u,v)$, nonlinear fluxes & kinetic energy, forward curl/div SHT, explicit RK4 or semi-implicit Helmholtz spectral step | Single-CB multi-step RK4 or semi-implicit Helmholtz with precomputed 48-bit recurrence coefficients (`a_next, b_next, c_prev`) and 48-bit double-float Legendre | Pure single-CB GPU path (tight global spectral coupling per RK4 stage) |
| **3. 3D Semi-Lagrangian Advection** | `bm_{cpu,gpu}_gfd_semilag_f32` (+ `_encode`) | 10-core GCD + NEON 2-iteration midpoint departure finder + Catmull-Rom tricubic interpolation + optional Bermejo-Staniforth quasi-monotone clipping | Single-CB multi-step 3D kernel supporting periodic/clamped per-axis BCs, high CFL, and quasi-monotone clamping | Splits $z$-slabs across GPU + CPU on 128 B aligned boundaries per step |
| **4. 3D Hydrostatic Baroclinic Stepper** | `bm_{cpu,gpu}_gfd_baroclinic_step_f32` (+ `_encode`) | 10-core GCD + NEON Arakawa C-grid hydrostatic integration, forward-backward free surface, flux-form tracer advection, and vertical Thomas tridiagonal solve | Single-CB multi-step C-grid momentum/tracer/free-surface kernels + batched vertical Thomas tridiagonal implicit viscosity/diffusion | Splits $y$-slabs across GPU + CPU on 128 B aligned boundaries (single-CB GPU recommended for multi-step latency) |
| **5. Parallel LETKF Data Assimilation** | `bm_{cpu,gpu}_gfd_letkf_f32` (+ `_encode`) | 10-core GCD + 4-row-blocked NEON $\mathbf{Y}_b^T \mathbf{R}_{\text{loc}}^{-1} \mathbf{Y}_b$, pure baremetal NEON Householder `tred2` + implicit QL `tql2`, symmetric square root $\mathbf{W}_a$ | Single-CB `simdgroup_float8x8` MMA precision formation + parallel Householder `tred2` + stride-1 bank-conflict-free `tql2` ($K=32,64$) and threadgroup-SRAM cyclic Jacobi ($K \le 31$) | Splits local analysis columns across GPU + CPU with near-linear concurrency (`1.71x–3.20x` over GPU alone) |

### Key Implementation Details

- **Zero-Underflow Spherical Harmonics up to $L = 1023$:** Gauss-Legendre nodes $\mu_j = \cos\theta_j$ (North-to-South) and weights $w_j$ are computed to 53-bit IEEE-754 `double` accuracy via Newton-Raphson on $P_{N_\theta}(\mu)$, and cached per $N_\theta$. Both CPU and GPU exploit exact equatorial parity $\bar{P}_\ell^m(-\mu) = (-1)^{\ell-m}\bar{P}_\ell^m(\mu)$, packing northern and southern latitude rows into symmetric/antisymmetric combinations to halve Legendre arithmetic. Sectorial seeds $\bar{P}_m^m(\mu)$ are evaluated in base-2 log space with integer exponent scaling ($\pm 2^{64}$ shifts), eliminating float32 underflow across the full $L \le 1023$ triangle.
- **48-Bit Double-Float Recurrence for Spectral SWE:** On the GPU, SWE vector transforms and small-batch forward SHT precompute `(a_next, b_next, c_prev)` in host `double` split into 48-bit float2 pairs and advance the 3-term normalized recurrence in Knuth double-float arithmetic, maintaining divergence accuracy (`rel_l2 = 6.50e-5` to `6.62e-4`) across multi-step RK4 integration up to $N_\theta = 512$.
- **Hardware MMA & Parallel Eigensolver in LETKF:** For $K=32$ (4 simdgroups, 8 KiB SRAM) and $K=64$ (8 simdgroups, 32 KiB SRAM), the GPU forms $\mathbf{A} = \frac{K-1}{\rho_{\text{inf}}}\mathbf{I} + \mathbf{Y}_b^T \mathbf{R}_{\text{loc}}^{-1} \mathbf{Y}_b$ and $\mathbf{W}_a = \mathbf{U}((K-1)\mathbf{\Lambda}^{-1})^{1/2}\mathbf{U}^T$ using `simdgroup_float8x8` matrix multiply-accumulate, reduces $\mathbf{A}$ to tridiagonal form via parallel Householder `tred2`, and diagonalizes with stride-1 bank-conflict-free implicit QL (`tql2`). The 10-core CPU runs matching NEON `tred2 + tql2` with zero Apple LAPACK dependencies.
- **Strict Memory & Error Semantics:** Every `_encode` entry accepts `MTLStorageModePrivate` and `MTLStorageModeShared` buffers at any 4-byte-aligned offset (`off = 4u` verified with `0xA5` guard canaries). Synchronous `BM_GFD_CPU` and `BM_GFD_HETERO` strictly reject `MTLStorageModePrivate` on every active buffer slot with `BM_ERR_ARG`, while `BM_GFD_GPU` and `BM_GFD_AUTO` execute private buffers on-device at all shapes (including minimal 1-item shapes). Scaled overflow/underflow-proof GPU summary reductions write `summary[3]` (`0.0f = BM_OK`, `1.0f = BM_ERR_NONFINITE`, `2.0f = BM_ERR_RANGE`) with deterministic `BM_ERR_NONFINITE > BM_ERR_RANGE` precedence and normal-range float32 (`>= 1e-35f`) parity.

## Analytical & Mathematical Verification Proofs

Verified by `tests/test_gfd.m` (`test_gfd` CPU and `gfd_hw` GPU/HETERO) and `bm vs`:

1. **Gauss-Legendre Quadrature & Gaspari-Cohn Localization:** Nodes and weights integrate polynomials up to degree $2N_\theta - 1$ to `< 1e-13` (`double`), satisfy $\sum_j w_j = 2$, and preserve exact symmetry $\mu_{N-1-j} = -\mu_j$. Gaspari-Cohn $C_0(r)$ satisfies $C_0(0) = 1$, $C_0(2) = 0$, $C_0(r) \equiv 0$ for $r \ge 2$, and monotone continuity across $r = 1$.
2. **SHT Orthogonality, Parseval's Theorem & Spherical Laplacian Eigenvalues:**
   - **Forward-inverse invertibility** ($\mathcal{S} \circ \mathcal{S}^{-1} = I$) on band-limited spherical harmonics up to $L = 1023$: `rel_l2 < 1e-5` (CPU) and `< 3e-5` (GPU/HETERO), with zero underflow at $L = 1023, m = 1023$.
   - **Parseval's theorem on $S^2$:** $\sum_{j,k} w_j \frac{2\pi}{N_\phi} f(\theta_j, \phi_k)^2 = \sum_{\ell=0}^L (|a_{\ell 0}|^2 + 2\sum_{m=1}^\ell |a_{\ell m}|^2)$ verified to `< 1e-5`.
   - **Laplacian eigenvalues:** $\nabla^2 Y_\ell^m = -\frac{\ell(\ell+1)}{R^2} Y_\ell^m$ verified spectrally and in physical space across modes.
3. **Rotating-Sphere Shallow-Water Physics:**
   - **Williamson Test Case 2 (Global Steady-State Nonlinear Zonal Geostrophic Flow):** Preserves $(u, v, \Phi)$ stationary across multi-step RK4 integration to `< 1e-5` relative error.
   - **Rossby-Haurwitz Wavenumber-4 Wave:** Reproduces westward phase propagation at the analytical Haurwitz phase speed $\omega_{\text{RH}}$ and preserves discrete global mass $\int_{S^2}\Phi\,d\Omega$ and total energy (for $\nu = 0$).
   - **Pure-`double` Parity:** All GPU RK4 and semi-implicit Helmholtz runs match pure-`double` reference fields (`z rel_l2 = 2.0e-7..1.5e-6`, `d rel_l2 = 6.5e-5..6.6e-4`, `p rel_l2 = 5.7e-8..1.2e-7`).
4. **3D Semi-Lagrangian Advection (Williamson Case 1 & Positivity):**
   - **Solid-Body Cosine-Bell Rotation at $\text{CFL} = 3.5$:** Unconditionally stable across high Courant numbers with exact peak trajectory tracking and amplitude preservation.
   - **Bermejo-Staniforth Quasi-Monotone Clipping:** Strictly bounds advected tracer within local departure-cell extrema (`min >= 0`, zero negative undershoot or positive overshoot).
   - **Pure-`double` Parity:** `rel_l2 = 1.4e-7..1.9e-7` across all production shapes.
5. **3D Hydrostatic Baroclinic Primitive Equations:**
   - **Exact Geostrophic Balance:** $f\hat{\mathbf{k}} \times \mathbf{u} = -g\nabla\eta$ remains stationary to `< 1e-5` across multi-step C-grid runs.
   - **Discrete Column Tracer Conservation:** Periodic flux-form advection and zero-flux vertical implicit diffusion conserve $\sum T$ to float32 machine precision.
   - **Pure-`double` Parity:** `u rel_l2 = 1.78e-7..2.82e-7`, `eta rel_l2 = 6.86e-7..1.87e-6`.
6. **LETKF Exact Kalman Posterior Equivalence:**
   - When $\rho_{\text{loc}} \equiv 1$ and $\rho_{\text{inf}} = 1$, matches the direct dense Kalman update $\bar{\mathbf{x}}_a = \bar{\mathbf{x}}_b + \mathbf{P}_b \mathbf{H}^T (\mathbf{H}\mathbf{P}_b\mathbf{H}^T + \mathbf{R})^{-1}(\mathbf{y}_o - \mathbf{H}\bar{\mathbf{x}}_b)$ and posterior covariance $\mathbf{P}_a = (\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}_b$ to `< 1e-4`.
   - Satisfies zero-mean perturbation invariance ($\mathbf{W}_a \mathbf{1} = \mathbf{0}$) and strict posterior variance reduction ($\operatorname{tr}(\mathbf{P}_a) \le \operatorname{tr}(\mathbf{P}_b)$).
   - **Pure-`double` Parity:** `xa rel_l2 = 1.08e-6..1.50e-6`, `xa_mean rel_l2 = 1.23e-6..2.13e-6`.

## Whole-Machine Engine Shootout (`CPU` vs `GPU` vs `HETERO` vs `AUTO`)

Measured with `info = NULL`, warm-clock medians across 5–7 timed calls (parity `rel_l2` compares GPU/HETERO against 10-core NEON CPU):

| Workload | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | AUTO (ms) | GPU/CPU | HETERO/GPU | HETERO/CPU | Parity `rel_l2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SHT Forward | `512x32` | 19.954 | 6.590 | **5.864** | 6.595 | 3.03x | **1.12x** | 3.40x | `6.45e-06` |
| SHT Forward | `1024x8` | 33.752 | 11.928 | 11.929 | **11.913** | 2.83x | 1.00x | 2.83x | `1.53e-05` |
| SHT Inverse | `512x32` | 17.355 | 3.110 | **3.014** | 3.087 | 5.58x | **1.03x** | 5.76x | `1.07e-04` |
| SHT Inverse | `1024x8` | 33.961 | 4.936 | 4.881 | **4.855** | 6.88x | 1.01x | 6.96x | `2.46e-04` |
| SWE RK4 | `256x8` | 29.378 | 12.010 | 12.042 | **11.970** | 2.45x | 1.00x | 2.44x | `8.59e-09` |
| SWE RK4 | `256x16` | 58.217 | 23.548 | 23.676 | **23.521** | 2.47x | 0.99x | 2.46x | `1.08e-08` |
| Semi-Lag QM | `64x256x256x4` | 120.395 | 4.913 | 5.669 | **4.912** | **24.51x** | 0.87x | 21.24x | `1.03e-07` |
| Semi-Lag QM | `128x256x256x4` | 245.620 | 9.733 | 10.730 | **9.710** | **25.24x** | 0.91x | 22.89x | `1.03e-07` |
| Baroclinic | `32x256x256x8` | 94.754 | 4.593 | 6.256 | **4.373** | **20.63x** | 0.73x | 15.15x | `0.00e+00` |
| Baroclinic | `64x256x256x8` | 235.378 | 10.184 | 13.599 | **10.156** | **23.11x** | 0.75x | 17.31x | `0.00e+00` |
| LETKF | `16384x32x64` (`ns=8`) | 45.379 | 34.124 | **19.920** | 34.141 | 1.33x | **1.71x** | 2.28x | `8.45e-07` |
| LETKF | `32768x32x64` (`ns=8`) | 90.668 | 67.909 | **39.181** | 67.887 | 1.34x | **1.73x** | 2.31x | `8.40e-07` |
| LETKF | `16384x64x64` (`ns=8`) | 171.926 | 396.369 | **124.001** | 396.343 | 0.43x | **3.20x** | **1.39x** | `7.93e-07` |

Whole-machine `BM_GFD_HETERO` reaches 97%–99% of ideal additive CPU+GPU throughput on LETKF (`1.71x–3.20x` faster than GPU alone and `1.39x–2.31x` faster than 10-core NEON CPU alone) and `1.12x` over GPU alone on `512x32` forward SHT. On GPU-dominated 3D stencil workloads (`Semi-Lag`, `Baroclinic`), `BM_GFD_AUTO` routes directly to pure single-CB GPU (`20.6x–25.2x` faster than 10-core CPU).

## Head-to-Head `bm vs` Benchmarks (Hot & Cold)

All six cases ran via `bm vs <case> --cold` against the fastest passing Apple baseline (`MPSGraph` L1/L0/exL1/exL0 + `.ev`, 10-core `Accelerate` `vDSP_fft_zipt` + `cblas_sgemm` + `$NEWLAPACK ssyevd_/ssyev_`, and zero-malloc 10-core GCD). Every output element is verified against a pure-`double` CPU reference (`24/24` check `pass`, `12/12` `--corrupt ours|base` exit `1`).

### 1. `gfd.hetero.sht_fwd.f32` (Whole-Machine Forward Spherical-Harmonic Transform)

| Size (`N_lat x B`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `256x16` | `mps.l0.ev` / `mps.l1.ev` | 0.903 | 0.558 | **1.619x** | 1.129 | 1.019 | **1.108x** | `3.773e-06` | pass |
| `512x16` | `mps.l0.ev` | 4.709 | 3.239 | **1.454x** | 4.713 | 3.248 | **1.451x** | `6.999e-06` | pass |
| `512x32` | `mps.l0.ev` / `mps.exL1.ev` | 8.887 | 5.899 | **1.507x** | 8.964 | 5.370 | **1.669x** | `6.856e-06` | pass |
| `1024x8` | `mps.exL0.ev` / `mps.exL1.ev` | 16.552 | 11.909 | **1.390x** | 16.543 | 11.912 | **1.389x** | `1.432e-05` | pass |

### 2. `gfd.hetero.sht_inv.f32` (Whole-Machine Inverse Spherical-Harmonic Transform)

| Size (`N_lat x B`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `256x16` | `accel.10T` | 0.722 | 0.509 | **1.420x** | 0.720 | 0.909 | 0.793x | `6.946e-06` | pass |
| `512x16` | `mps.l1.ev` / `mps.l0.ev` | 4.774 | 1.596 | **2.991x** | 4.783 | 1.606 | **2.978x** | `1.556e-05` | pass |
| `512x32` | `mps.l0.ev` / `mps.exL0.ev` | 8.719 | 3.471 | **2.512x** | 8.732 | 3.051 | **2.862x** | `1.512e-05` | pass |
| `1024x8` | `accel.10T` | 15.879 | 4.916 | **3.230x** | 15.856 | 4.916 | **3.225x** | `2.252e-05` | pass |

*Note on `256x16` cold:* In `--cold` mode, a 64 MiB cache flush separates every turn, adding ~0.38 ms Metal wake latency on this 0.5 ms shape while CPU-only `accel.10T` stays awake; once hot, `gfd.hetero.sht_inv.f32 256x16` leads `1.420x`, and all production grids (`512x16` through `1024x8`) lead `2.51x–3.23x` both hot and cold.

### 3. `gpu.gfd.swe_step.f32` (Single-CB Rotating-Sphere Spectral Shallow-Water RK4)

| Size (`N_lat x steps`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `rel_l2` (`z / d / p`) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `128x8` | `accel.10T` | 8.938 | 4.748 | **1.882x** | 9.472 | 4.746 | **1.996x** | `2.02e-07 / 6.50e-05 / 5.73e-08` | pass |
| `256x8` | `accel.10T` | 22.152 | 12.000 | **1.846x** | 21.925 | 12.040 | **1.821x** | `4.85e-07 / 2.29e-04 / 8.15e-08` | pass |
| `256x16` | `mps.exL1.ev` / `mps.exL0.ev` | 104.295 | 23.529 | **4.433x** | 104.206 | 23.529 | **4.429x** | `1.45e-06 / 2.58e-04 / 1.17e-07` | pass |
| `512x4` | `mps.exL0.ev` | 109.380 | 34.632 | **3.158x** | 109.097 | 34.634 | **3.150x** | `7.12e-07 / 6.62e-04 / 8.97e-08` | pass |

*Note:* On `128x8` and `256x8`, our 48-bit GPU recurrence is ~4x more accurate in divergence than Apple's float32 `accel.10T` (`6.50e-5` vs `2.46e-4` and `2.29e-4` vs `9.62e-4`); on `256x16` and `512x4`, `accel.10T` exceeds the `1e-3` divergence accuracy bar (`inf` in trials) while our single-CB GPU and MPSGraph both pass.

### 4. `gfd.hetero.semilag.f32` (Whole-Machine 3D Semi-Lagrangian Quasi-Monotone Tricubic Advection)

| Size (`Nz x Ny x Nx x steps`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `64x128x128x4` | `gcd.10T` | 41.377 | 1.998 | **20.706x** | 41.460 | 2.247 | **18.448x** | `1.848e-07` | pass |
| `64x256x256x4` | `gcd.10T` | 165.286 | 7.837 | **21.090x** | 165.466 | 5.108 | **32.391x** | `1.886e-07` | pass |
| `128x256x256x2` | `gcd.10T` | 227.514 | 5.300 | **42.925x** | 200.213 | 5.680 | **35.248x** | `1.413e-07` | pass |
| `128x256x256x4` | `gcd.10T` | 313.615 | 13.705 | **22.884x** | 311.987 | 10.133 | **30.790x** | `1.875e-07` | pass |

### 5. `gpu.gfd.baroclinic_step.f32` (Single-CB 3D Hydrostatic Baroclinic C-Grid + Vertical Thomas)

| Size (`Nz x Ny x Nx x steps`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `rel_l2` (`u / eta`) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `32x128x128x8` | `mps.exL1.ev` / `mps.l0.ev` | 9.591 | 0.793 | **12.089x** | 9.630 | 0.807 | **11.927x** | `1.78e-07 / 6.86e-07` | pass |
| `32x256x256x8` | `mps.exL1.ev` / `mps.exL0.ev` | 39.845 | 4.374 | **9.109x** | 39.873 | 4.402 | **9.057x** | `1.78e-07 / 6.94e-07` | pass |
| `64x256x256x4` | `mps.exL1.ev` / `mps.l0.ev` | 44.546 | 5.239 | **8.503x** | 44.562 | 5.243 | **8.499x** | `1.89e-07 / 1.32e-06` | pass |
| `64x256x256x8` | `mps.l0.ev` / `mps.exL1.ev` | 88.829 | 10.159 | **8.744x** | 88.928 | 10.173 | **8.742x** | `2.82e-07 / 1.87e-06` | pass |

### 6. `gfd.hetero.letkf.f32` (Whole-Machine Parallel LETKF Data Assimilation)

| Size (`N_grid x K x N_obs`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `rel_l2` (`xa / mean`) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `8192x32x64` | `accel.ssyevd.10T` | 36.290 | 10.096 | **3.595x** | 36.357 | 10.188 | **3.568x** | `1.08e-06 / 1.23e-06` | pass |
| `16384x32x64` | `accel.ssyevd.10T` | 72.704 | 20.142 | **3.610x** | 72.257 | 20.505 | **3.524x** | `1.08e-06 / 1.23e-06` | pass |
| `32768x32x64` | `accel.ssyev.10T` | 146.985 | 43.000 | **3.418x** | 141.373 | 42.217 | **3.349x** | `1.08e-06 / 1.24e-06` | pass |
| `16384x64x64` | `accel.ssyevd.10T` | 276.702 | 130.621 | **2.118x** | 276.410 | 129.844 | **2.129x** | `1.50e-06 / 2.13e-06` | pass |

## 20-Shape `seed=148` Random Survey

Generated with deterministic SplitMix64 (`seed = 148`) across non-power-of-two grid sizes, both SWE time integrators (RK4 and semi-implicit Helmholtz), periodic/clamped/quasi-monotone semi-Lagrangian configs, linear/nonlinear baroclinic configs, and $K \in \{16, 32, 48, 64\}$ LETKF ensembles. Every shape compares 100% of output elements between our 10-core NEON CPU engine and GPU/HETERO (`20/20 PASS`, **`2.45x` geometric mean speedup over our own 10-core NEON CPU**):

| # | Pillar | Shape | Mode | CPU (ms) | Accel (ms) | Speedup | `rel_l2` | Check |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | SHT Fwd | `L=351, 353x1024, B=17` | HETERO | 2.391 | 1.450 | 1.65x | `4.25e-06` | PASS |
| 2 | SHT Inv | `L=497, 498x1024, B=16` | HETERO | 5.885 | 5.945 | 0.99x | `0.00e+00` | PASS |
| 3 | SHT Fwd | `L=430, 431x1024, B=7` | HETERO | 2.135 | 1.887 | 1.13x | `1.62e-07` | PASS |
| 4 | SHT Inv | `L=220, 221x512, B=20` | HETERO | 0.830 | 0.317 | 2.62x | `2.85e-05` | PASS |
| 5 | SWE RK4 | `L=147, 221x512, 2s` | GPU | 5.596 | 2.762 | 2.03x | `9.78e-09` | PASS |
| 6 | SWE SI | `L=71, 107x256, 5s` | GPU | 1.117 | 1.303 | 0.86x | `7.90e-09` | PASS |
| 7 | SWE RK4 | `L=51, 78x128, 6s` | GPU | 1.156 | 2.305 | 0.50x | `8.62e-09` | PASS |
| 8 | SWE SI | `L=113, 171x256, 4s` | GPU | 2.561 | 1.620 | 1.58x | `8.61e-09` | PASS |
| 9 | Semi-Lag | `81x238x128x4` | HETERO | 58.444 | 5.164 | 11.32x | `1.01e-07` | PASS |
| 10 | Semi-Lag | `60x155x173x4` | HETERO | 36.624 | 17.054 | 2.15x | `7.79e-08` | PASS |
| 11 | Semi-Lag QM | `63x186x154x4` | HETERO | 45.263 | 5.130 | 8.82x | `1.01e-07` | PASS |
| 12 | Semi-Lag QM | `78x169x129x2` | HETERO | 21.282 | 3.788 | 5.62x | `7.56e-08` | PASS |
| 13 | Baroclinic | `59x214x128x4` | GPU | 16.185 | 1.925 | 8.41x | `0.00e+00` | PASS |
| 14 | Baroclinic | `39x153x155x3` | GPU | 3.322 | 0.622 | 5.34x | `0.00e+00` | PASS |
| 15 | Baroclinic | `56x107x201x4` | GPU | 5.652 | 1.294 | 4.37x | `0.00e+00` | PASS |
| 16 | Baroclinic | `27x222x138x8` | GPU | 4.685 | 1.046 | 4.48x | `0.00e+00` | PASS |
| 17 | LETKF | `3343x16x30` (`ns=5`) | HETERO | 2.152 | 1.189 | 1.81x | `5.32e-07` | PASS |
| 18 | LETKF | `5172x32x61` (`ns=12`) | HETERO | 14.265 | 6.449 | 2.21x | `8.24e-07` | PASS |
| 19 | LETKF | `10423x48x53` (`ns=8`) | HETERO | 56.709 | 42.229 | 1.34x | `6.46e-07` | PASS |
| 20 | LETKF | `6982x64x45` (`ns=11`) | HETERO | 63.721 | 41.467 | 1.54x | `6.55e-07` | PASS |

## 30-Second Sustained Thermal Holds

Continuous back-to-back execution over six 5-second windows (`w0..w5`, `info = NULL`, zero errors across 19,078 total calls):

| Workload | Shape | Calls | `w0..w5` (calls/s) | Kept (`w5/w0`) | `p50` (ms) | `p95` (ms) | Errors |
|---|---|---:|---|---:|---:|---:|---:|
| HETERO SHT Inv | `512x32` | 9,422 | `323.6, 316.2, 313.4, 308.8, 311.6, 310.8` | **96.0%** | 3.101 | 3.548 | 0 |
| GPU SWE RK4 | `256x8` | 2,505 | `83.4, 83.4, 83.6, 83.4, 83.6, 83.6` | **100.2%** | 11.976 | 12.006 | 0 |
| HETERO Semi-Lag QM | `64x256x256x4` | 5,818 | `194.6, 194.6, 195.0, 194.4, 192.8, 192.2` | **98.8%** | 5.127 | 5.335 | 0 |
| HETERO LETKF | `16384x32x64` | 1,333 | `46.0, 46.0, 44.6, 44.0, 43.2, 42.8` | **93.0%** | 22.530 | 23.845 | 0 |

## Quick Usage

### Pure C11 CPU API

```c
#include <baremetal/gfd.h>

bm_gfd_sht_desc sht = {
    .batch = 16, .l_max = 255, .n_lat = 256, .n_lon = 512, .flags = 0
};
bm_status st = bm_cpu_gfd_sht_fwd_f32(&sht, grid_in, alm_out, NULL, NULL);
```

### Composable Single-Command-Buffer GPU Chaining (`SHT Forward -> SHT Inverse`)

```objc
#import <Metal/Metal.h>
#include <baremetal/gfd.h>

bm_gpu_gfd *ctx = NULL;
bm_gpu_gfd_create((__bridge void *)dev, (__bridge void *)queue,
                  BM_GFD_GPU, &ctx, msg, sizeof(msg));

id<MTLCommandBuffer> cb = [queue commandBuffer];
bm_gpu_gfd_sht_fwd_f32_encode(ctx, (__bridge void *)cb, &sht,
                              (__bridge void *)grid_in, 0,
                              (__bridge void *)alm_mid, 0,
                              (__bridge void *)sum_fwd, 0, NULL);
bm_gpu_gfd_sht_inv_f32_encode(ctx, (__bridge void *)cb, &sht,
                              (__bridge void *)alm_mid, 0,
                              (__bridge void *)grid_out, 0,
                              (__bridge void *)sum_inv, 0, NULL);
[cb commit];
[cb waitUntilCompleted];
bm_gpu_gfd_free(ctx);
```

## Known Limits

- **Spectral truncation & longitude grid:** $L \in [4, 1023]$, $N_\theta \in [L + 1, 1024]$, and $N_\phi$ must be a power of two in $[16, 4096]$ with $N_\phi \ge 2L + 1$.
- **3D grid bounds:** $N_z, N_y, N_x \in [4, 1024]$ for `semilag`, $N_z \in [2, 256]$ and $N_y, N_x \in [4, 1024]$ for `baroclinic_step`, capped at $N_z N_y N_x \le 2^{26}$ cells.
- **LETKF ensemble bounds:** $N_{\text{grid}} \le 2^{20}$, $N_{\text{state}} \in [1, 64]$, $K \in [4, 64]$, $N_{\text{obs}} \in [1, 256]$, $\rho_{\text{inf}} \ge 1$.
- **G16 float32 subnormals:** Apple G16 Metal flushes float32 subnormals to zero; parity is specified across normal-range float32 inputs ($\ge 10^{-35}$).
- **Private buffer contract:** `MTLStorageModePrivate` buffers are supported across all `_encode` APIs and synchronous `BM_GFD_GPU`/`BM_GFD_AUTO` calls, and are rejected with `BM_ERR_ARG` on every active slot under `BM_GFD_CPU` and `BM_GFD_HETERO`.
