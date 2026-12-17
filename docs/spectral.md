# Baremetal Pseudospectral PDE & Chebyshev/Fourier Fluid/Wave Solver Engine (`spectral`)

`baremetal` provides a self-contained C11, ARMv8 NEON, and Metal G16 engine for Chebyshev-Gauss-Lobatto spectral differentiation (DCT-I), exact $O(N^2 \log N)$ spectral Helmholtz/Poisson solves on periodic and mixed Chebyshev-Fourier domains, single-command-buffer 2D incompressible Navier-Stokes turbulence (IFRK4 + 2/3 Orszag dealiasing), 2D Strang split-step Fourier Nonlinear Schrödinger / Gross-Pitaevskii evolution, and batched 1D Kuramoto-Sivashinsky ETDRK4 with Kassam-Trefethen contour weights on Apple Silicon. `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem`, with zero dependence on Accelerate, MPS, MPSGraph, BNNS, vDSP, vForce, vImage, Vision, or CoreML.

All measurements below were recorded on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU `applegpu_g16s`, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`; streaming references `229 GB/s` CPU / `247 GB/s` GPU).

## Public API Overview

Header: `include/baremetal/spectral.h` (included by `include/baremetal/baremetal.h`).

Five operations across four pseudospectral pillars are exposed through three execution layers:
- **CPU (`bm_cpu_spectral_*`):** 10-core ARMv8 NEON Stockham FFT/DCT-I kernels (`4x` SIMD-batched rows/columns), 53-bit `double` spectral recurrences and summary statistics, and a bounded (`<= 32 MiB`) thread-safe scratch pool with destructor cleanup.
- **Synchronous Metal / Whole-Machine (`bm_gpu_spectral_*`):** supports `BM_SPECTRAL_AUTO`, `BM_SPECTRAL_CPU`, `BM_SPECTRAL_GPU`, and `BM_SPECTRAL_HETERO` (shape-key-aware adaptive CPU+GPU splitting on strict `128 B` cache-line-disjoint boundaries, `MTLSharedEvent` spin-wait synchronization, CPU fallback when `frac <= 0.0`, and periodic 64-call recalibration). `MTLStorageModePrivate` buffers are rejected with `BM_ERR_ARG` under `BM_SPECTRAL_CPU` and `BM_SPECTRAL_HETERO`, and routed cleanly on-device under `BM_SPECTRAL_GPU` and `BM_SPECTRAL_AUTO` (including minimal single-item shapes). Pass `info = NULL` on hot paths to skip GPU summary reductions and timestamp readback.
- **Composable Single-Command-Buffer Encode (`bm_gpu_spectral_*_encode`):** encodes any of the five operations into a caller-owned `id<MTLCommandBuffer>` using a per-slot `MTLSharedEvent`-gated scratch pool (zero completion handlers, zero host stalls, TSan-clean), arbitrary 4-byte-aligned buffer offsets, and optional 4-float `summary_out` buffers (`summary_out[3] == 0.0f` OK, `1.0f` non-finite, `2.0f` range failure).

| Pillar | Operations | Supported Modes & Features |
| --- | --- | --- |
| 1. Chebyshev-Gauss-Lobatto Transform & Differentiation | `cheb_diff_f32`, `cheb_nodes_f32`, `cheb_nodes_f64` | Exact $O(N \log N)$ DCT-I forward/inverse transform (`order = 0`), 1st and 2nd spectral derivatives (`order = 1, 2`) along `AXIS_X`, `AXIS_Y`, or 2D `AXIS_LAPLACIAN` on Gauss-Lobatto nodes $x_j = \cos(\pi j / M)$ for $M \in [4, 4096]$ |
| 2. Exact Spectral Helmholtz & Poisson Solver | `poisson2d_f32` | Direct $O(N^2 \log N)$ solver for $(\alpha - \Delta)u = f$ on 2D periodic Fourier domains (`BM_SPECTRAL_DOMAIN_PERIODIC_2D`, zero-mean compatibility for $\alpha = 0$) and 2D mixed Chebyshev-Dirichlet $\times$ Periodic-Fourier domains (`BM_SPECTRAL_DOMAIN_CHEB_FOURIER_2D`) with optional 2/3-rule dealiasing |
| 3. 2D Incompressible Navier-Stokes | `ns2d_f32` | Single-CB vorticity-streamfunction ($\partial_t \omega + (u \cdot \nabla)\omega = \nu \Delta \omega$, $\Delta \psi = -\omega$) solver using integrating-factor RK4 (`IFRK4`), exact 2/3 Orszag dealiasing, optional physical velocity recovery $(u_x, u_y)$, and spectral kinetic energy / enstrophy diagnostics |
| 4. Wave & Chaotic PDE Integrators | `nls2d_f32`, `ks1d_f32` | Single-CB 2D Strang split-step Fourier Nonlinear Schrödinger / Gross-Pitaevskii ($i \partial_t \psi = -\frac{1}{2}\Delta \psi + V(x,y)\psi + g|\psi|^2\psi$) with optional external potential; persistent single-dispatch batched 1D Kuramoto-Sivashinsky ($\partial_t u + u u_x + u_{xx} + u_{xxxx} = 0$) ETDRK4 with 32-point upper-half-circle (64-point symmetric) Kassam-Trefethen contour-integral $\phi$-weights |

All Metal shaders compile at runtime with `MTLMathModeSafe` (strict IEEE 754 compliance, zero fast-math reordering), use 3-stage mixed-radix (`8x8x16` for `M = 1024`, `8x16x16` for `M = 2048`, `16x16x16` for `M = 4096`) swizzled in-SRAM Stockham FFTs, and use 48-bit Knuth `TwoSum` arithmetic for Chebyshev derivative scans and GPU summary reductions.

## Architecture & Numerical Guarantees

### 1. Chebyshev-Gauss-Lobatto DCT-I & Backward Three-Term Recurrence
- **Baremetal DCT-I via Stockham FFT:** Reduces an $(M + 1)$-point even-symmetric cosine transform to an $M$-point complex Stockham FFT with precomputed double-precision twiddles, zero Apple `vDSP` calls, and bank-free `swz16` threadgroup SRAM indexing.
- **Exact Spectral Differentiation:** Applies the backward three-term recurrence $c'_k = c'_{k+2} + 2(k+1)c_{k+1}$ ($c'_0 \leftarrow c'_0 / 2$) in 53-bit `double` on CPU and via an $O(\log T)$ parallel 48-bit Knuth `TwoSum` Hillis-Steele reverse-suffix scan (`cheb_deriv_inplace_sm`) in SRAM on GPU.
- **Verification Guarantees:** Recovers exact derivatives of polynomials up to degree $M - 1$, exhibits exponential spectral convergence on analytic functions ($e^{\sin(\pi x)}$ and Runge's $1 / (1 + 25 x^2)$), and matches independent pure-`double` references to `rel_l2 ~ 1.5e-6`.

### 2. Spectral Helmholtz & Poisson Solver (Periodic & Chebyshev-Fourier)
- **Periodic 2D Fourier:** Performs batched R2C row FFTs, fused column C2C forward FFT + exact Green's multiplier $1 / (\alpha + k_x^2 + k_y^2)$ + inverse column C2C FFT (with bank-free `16x16` tiled transposes for $N_y \ge 1024$ and `K = 4` adjacent-column coalescing for $N_y \le 512$), and C2R row FFTs. Enforces exact zero-mean compatibility ($\hat{u}_{0,0} = 0$) when $\alpha = 0$.
- **Mixed 2D Chebyshev-Fourier Dirichlet (`BM_SPECTRAL_DOMAIN_CHEB_FOURIER_2D`):** Transforms along the periodic $y$-axis via R2C FFT, applies forward DCT-I along $x$, transposes $(N_y/2+1, N_x) \to (N_x, N_y/2+1)$ via bank-free `32x32` dual-plane tiles, and solves the decoupled even/odd quasi-tridiagonal Chebyshev-Tau systems (`sp_cf_tau_solve_contig`) with 1 thread per $(b, \text{parity}, q)$ sharing a single reciprocal `inv_den` and 48-bit `TwoSum` Dirichlet boundary accumulator across both real and imaginary components simultaneously, followed by transpose, inverse DCT-I, and C2R synthesis—all inside one Metal compute encoder.
- **Verification Guarantees:** Matches exact periodic and Dirichlet eigenfunctions plus dense $O(M^3)$ Gaussian-elimination Tau references to `rel_l2 ~ 1.3e-7`–`1.8e-7`.

### 3. Single-CB 2D Incompressible Navier-Stokes (IFRK4 + 2/3 Orszag Rule)
- **Zero-Physical-DRAM Advection:** Each of the 4 IFRK4 stages per time step executes inside a single Metal command buffer in 3 compute dispatches: (1) fused 4-channel spectral preparation ($\hat{u}_x, \hat{u}_y, \widehat{\partial_x \omega}, \widehat{\partial_y \omega}$) with 2/3 Orszag mask + batched inverse column FFT; (2) `sp_ns2d_row_advect_fused`, which runs all 4 row C2R FFTs, computes $-(u_x \partial_x \omega + u_y \partial_y \omega)$ in threadgroup SRAM without ever writing physical fields to DRAM, and executes the forward row R2C FFT; and (3) fused forward column FFT + IFRK4 stage update using cached double-precision separable integrating factors $e^{-\frac{1}{2}\nu k_x^2 \Delta t} \cdot e^{-\frac{1}{2}\nu k_y^2 \Delta t}$ (zero GPU `exp()` calls).
- **Verification Guarantees:** Matches exact analytical Taylor-Green Vortex decay $\omega(x,y,t) = \omega_0 e^{-2\nu k^2 t}$, preserves exact spectral incompressibility $\nabla \cdot u = 0$, dissipates kinetic energy and enstrophy monotonically for $\nu > 0$, and matches pure-`double` references to `rel_l2 = 2.2e-7`–`8.2e-7`.

### 4. 2D Split-Step Fourier NLS & Persistent 1D Kuramoto-Sivashinsky ETDRK4
- **2D Strang Split-Step NLS / Gross-Pitaevskii:** Merges consecutive half-steps into full nonlinear phase updates $\psi \leftarrow \psi e^{-i \Delta t (V + g|\psi|^2)}$ fused with row IFFT/FFT (`sp_nls2d_row_pass`), alternating with fused column FFT + exact separable double-precision kinetic phase $e^{-\frac{i}{2}\Delta t k_x^2} \cdot e^{-\frac{i}{2}\Delta t k_y^2}$ (zero GPU `sincos()` calls) + inverse column FFT. Conserves total probability mass $\int |\psi|^2 dx\,dy$ to `< 1e-6`, recovers exact plane-wave and bright-soliton dispersion, and matches pure-`double` references to `rel_l2 = 4.1e-7`–`1.3e-6`.
- **Batched 1D Kuramoto-Sivashinsky ETDRK4:** Precomputes the exact Kassam-Trefethen 32-point upper-half-circle (64-point symmetric) complex contour-integral $\phi$-function weights $(E, E_2, Q, f_1, f_2, f_3)$ in `double` (eliminating $0/0$ cancellation near $L_k = k^2 - k^4 = 0$). On GPU, `sp_ks1d_persistent` keeps each batch trajectory entirely resident in threadgroup SRAM and registers across all `n_steps` inside **one** persistent dispatch with zero intermediate DRAM traffic. Recovers the exact linear dispersion spectrum $\sigma(k) = k^2 - k^4$, conserves spatial mass $\int u\,dx$ to `< 1e-5`, and matches pure-`double` references to `rel_l2 = 9.6e-7`–`2.0e-6`.

### 5. Whole-Machine Unified-Memory `BM_SPECTRAL_HETERO`
- Splits batched `cheb_diff1d`, `poisson2d`, `ns2d`, `nls2d`, and `ks1d` workloads across the 20-core Metal GPU and 10-core NEON CPU on strict `128 B` cache-line-disjoint item boundaries (`cacheline_step_u64`), synchronizing GPU completion via `MTLSharedEvent` spin-wait while CPU executes concurrently.
- Shape-keyed exponential moving average calibration tracks GPU throughput, CPU throughput, and launch latency; when predicted GPU fraction falls to `<= 0.0`, execution falls back to CPU while incrementing the call counter and emitting a `MIN_FRAC` probe every 64 calls to adapt to changing load.

## Head-to-Head Shootouts (`bm vs --cold --reps 3`)

All 6 cases verify 100% of output elements against independent pure-`double` references (`24/24` default shapes `check=pass`; `12/12` `--corrupt ours|base` probes exit with `rc=1`). Every baseline family (`Accelerate vDSP` + 10-core GCD and single-CB `MPSGraph` across `L1`/`L0`/`exL1`/`exL0` plus `.ev` spin-wait on GPU winners) was compiled, verified against pure-`double`, and trialed; the fastest verified baseline won each shape.

### Case 1: `spectral.hetero.cheb_diff1d.f32` (Whole-Machine Batched 1D Chebyshev DCT-I Differentiation)
Baselines competed: `vDSP10` (10-core Accelerate `vDSP_fft_zrip` + GCD), `MPSGraph` (`L1`/`L0`/`exL1`/`exL0` + `.ev`).

| Shape (`B x M`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s (Hot / Cold) | Ours `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2048x1024` | `vDSP10` | 1.054 | 0.432 | **2.44x** | 1.055 | 0.317 | **3.32x** | 38.8 / 52.9 | `1.548e-06` |
| `4096x1024` | `vDSP10` | 2.201 | 0.533 | **4.13x** | 2.154 | 0.539 | **3.99x** | **63.0 / 62.3** | `1.559e-06` |
| `4096x2048` | `vDSP10` | 3.920 | 1.444 | **2.71x** | 3.986 | 1.151 | **3.46x** | 46.5 / 58.4 | `1.586e-06` |
| `8192x2048` | `vDSP10` | 7.881 | 2.758 | **2.86x** | 7.965 | 2.613 | **3.05x** | 48.7 / 51.4 | `1.582e-06` |

### Case 2: `spectral.hetero.poisson2d.f32` (Whole-Machine Batched 2D Periodic Helmholtz/Poisson)
Baselines competed: `vDSP10`, `MPSGraph` (`L1`/`L0`/`exL1`/`exL0` + `.ev`).

| Shape (`B x N`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s (Hot / Cold) | Ours `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `32x256` | `mpsg.exL1.ev` / `exL0.ev` | 0.909 | 0.493 | **1.84x** | 0.506 | 0.303 | **1.67x** | 34.0 / 55.5 | `1.309e-07` |
| `16x512` | `mpsg.exL1.ev` / `L0.ev` | 0.992 | 1.114 | 0.89x | 0.968 | 0.619 | **1.56x** | 30.1 / 54.2 | `1.372e-07` |
| `64x512` | `mpsg.exL1.ev` | 4.161 | 2.301 | **1.81x** | 4.200 | 2.239 | **1.88x** | **58.3 / 60.0** | `1.293e-07` |
| `16x1024` | `mpsg.L0.ev` / `exL1.ev` | 4.881 | 2.615 | **1.87x** | 4.765 | 2.573 | **1.85x** | 51.3 / 52.2 | `1.336e-07` |

Whole-machine `BM_SPECTRAL_HETERO` reaches `60.0 GB/s` cold on `64x512` and outperforms Apple's fastest `MPSGraph` by `1.56x`–`1.88x` across all four cold shapes (and `3.9x`–`5.6x` over `vDSP10`).

### Case 3: `gpu.spectral.ns2d.f32` (Single-CB 2D Incompressible Navier-Stokes IFRK4 + 2/3 Rule)
Baselines competed: `vDSP10`, `MPSGraph` (`exL1`/`exL0` + `.ev`).

| Shape (`N x steps`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours `rel_l2` | Base `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256x20` | `mpsg.exL1` / `exL0` | 11.766 | 3.337 | **3.53x** | 11.288 | 3.319 | **3.40x** | `8.168e-07` | `7.004e-07` |
| `512x20` | `mpsg.exL0.ev` | 16.433 | 11.585 | **1.42x** | 16.404 | 11.557 | **1.42x** | `8.167e-07` | `8.316e-07` |
| `1024x10` | `mpsg.exL1.ev` | 38.992 | 19.406 | **2.01x** | 39.106 | 19.370 | **2.02x** | `6.373e-07` | `1.150e-06` |
| `2048x4` | `mpsg.exL1.ev` / `exL1` | 79.148 | 37.113 | **2.13x** | 80.625 | 36.853 | **2.19x** | `2.209e-07` | `1.222e-06` |

Zero-physical-DRAM advection + separable cached integrating factors beat `MPSGraph` across every shape (`1.42x`–`3.53x`) and `vDSP10` by `7.5x`–`16.6x` while achieving up to `5.5x` lower `rel_l2` error than `MPSGraph` at `2048x4`.

### Case 4: `gpu.spectral.nls2d.f32` (Single-CB 2D Strang Split-Step Fourier NLS / Gross-Pitaevskii)
Baselines competed: `vDSP10` (Accelerate `vDSP` + `vForce` + 10-core GCD), `MPSGraph` (`exL1`/`exL0` + `.ev`).

| Shape (`N x steps`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours `rel_l2` | Base `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256x20` | `mpsg.exL1.ev` / `exL0.ev` | 2.332 | 1.068 | **2.18x** | 0.966 | 1.015 | 0.95x | `1.314e-06` | `7.472e-06` |
| `512x20` | `mpsg.exL0.ev` | 1.450 | 1.393 | **1.04x** | 1.432 | 2.278 | 0.63x | `1.299e-06` | `4.580e-06` |
| `1024x10` | `mpsg.exL0.ev` | 3.744 | 2.463 | **1.52x** | 3.664 | 2.441 | **1.50x** | `8.393e-07` | `4.059e-06` |
| `2048x4` | `mpsg.exL1.ev` / `exL0.ev` | 7.437 | 4.992 | **1.49x** | 7.409 | 4.946 | **1.50x** | `4.061e-07` | `2.762e-06` |

Fused row nonlinear-step + FFT and separable double-precision kinetic phase tables beat `MPSGraph` on all four hot shapes (`1.04x`–`2.18x`) and by `1.50x` hot and cold on `1024x10` and `2048x4`, while delivering `3.5x`–`6.8x` lower `rel_l2` error than `MPSGraph`.

### Case 5: `spectral.hetero.ks1d.f32` (Whole-Machine Batched 1D Kuramoto-Sivashinsky ETDRK4)
Baselines competed: `vDSP10`, `MPSGraph` (`exL1`/`exL0` + `.ev`).

| Shape (`B x N x steps`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `512x512x50` | `mpsg.exL0.ev` | 7.069 | 3.792 | **1.86x** | 7.237 | 3.848 | **1.88x** | `1.976e-06` |
| `1024x1024x50` | `mpsg.exL1.ev` / `exL0.ev` | 30.455 | 17.084 | **1.78x** | 30.282 | 19.102 | **1.59x** | `1.951e-06` |
| `2048x1024x50` | `mpsg.exL0.ev` / `exL1.ev` | 70.205 | 29.462 | **2.38x** | 70.556 | 28.497 | **2.48x** | `1.951e-06` |
| `2048x2048x25` | `mpsg.exL0.ev` / `exL1.ev` | 77.821 | 38.125 | **2.04x** | 78.159 | 31.307 | **2.50x** | `9.570e-07` |

Persistent single-dispatch GPU ETDRK4 paired with 10-core NEON CPU outperforms `MPSGraph` by `1.78x`–`2.50x` and `vDSP10` by `2.5x`–`3.6x` across all four shapes.

### Case 6: `gpu.spectral.cheb_poisson2d.f32` (Single-CB 2D Chebyshev-Fourier Dirichlet Helmholtz/Poisson)
Baselines competed: `vDSP10` (10-core Accelerate `vDSP_fft_zrip` + GCD Tau solver), `vDSP1T`.

| Shape (`N`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s (Hot) | Ours `rel_l2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256` | `vDSP10` | 0.178 | 0.642 | 0.28x | 0.171 | 0.652 | 0.26x | 0.82 | `9.943e-08` |
| `512` | `vDSP10` | 0.716 | 0.496 | **1.44x** | 0.819 | 0.776 | **1.06x** | 4.23 | `1.821e-07` |
| `1024` | `vDSP10` | 1.715 | 0.961 | **1.78x** | 1.400 | 0.975 | **1.44x** | 8.74 | `1.765e-07` |
| `2048` | `vDSP10` | 7.336 | 2.475 | **2.96x** | 7.360 | 3.452 | **2.13x** | **13.56** | `1.770e-07` |

At `N = 256` (`256 KiB`), the entire problem fits inside L2 cache on 10 CPU P-cores with zero command-buffer submission overhead (callers using `BM_SPECTRAL_AUTO` automatically route tiny grids to CPU). From `N = 512` through `N = 2048`, the 7-dispatch coalesced Chebyshev-Tau pipeline (`sp_cf_tau_solve_contig`) outperforms 10-core `vDSP10` by `1.44x`–`2.96x` hot (`1.06x`–`2.13x` cold) and single-threaded `vDSP1T` by `19.7x` at `N = 2048`.

## 20-Shape `seed=135` Random Survey

Twenty deterministic odd-batch, odd-step, and rectangular shapes generated from `random.Random(135)` across all 6 cases (`20/20` `check=pass`, `20/20 >= 1.00x`, up to `4.63x` faster than Apple's fastest verified baseline):

| # | Case | Shape | Fastest Base | Base (ms) | Ours (ms) | Ratio | Ours `rel_l2` | Check |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `spectral.hetero.cheb_diff1d.f32` | `1465x512` | `vDSP10` | 0.567 | 0.321 | **1.77x** | `1.546e-06` | pass |
| 2 | `spectral.hetero.cheb_diff1d.f32` | `3381x1024` | `mpsg.L1.ev` | 2.347 | 0.507 | **4.63x** | `1.551e-06` | pass |
| 3 | `spectral.hetero.cheb_diff1d.f32` | `2817x2048` | `mpsg.exL1.ev` | 4.066 | 1.150 | **3.54x** | `1.589e-06` | pass |
| 4 | `spectral.hetero.cheb_diff1d.f32` | `6887x2048` | `mpsg.L0.ev` | 10.022 | 2.510 | **3.99x** | `1.580e-06` | pass |
| 5 | `spectral.hetero.poisson2d.f32` | `27x256x512` | `mpsg.exL0` | 1.483 | 0.774 | **1.91x** | `1.370e-07` | pass |
| 6 | `spectral.hetero.poisson2d.f32` | `29x512x256` | `mpsg.exL0.ev` | 1.022 | 0.682 | **1.50x** | `1.232e-07` | pass |
| 7 | `spectral.hetero.poisson2d.f32` | `33x512` | `mpsg.exL1` | 2.549 | 1.383 | **1.84x** | `1.313e-07` | pass |
| 8 | `spectral.hetero.poisson2d.f32` | `11x1024` | `mpsg.exL1` | 3.721 | 3.721 | **1.00x** | `1.306e-07` | pass |
| 9 | `gpu.spectral.ns2d.f32` | `256x512x17` | `mpsg.exL0.ev` | 10.826 | 4.583 | **2.36x** | `7.272e-07` | pass |
| 10 | `gpu.spectral.ns2d.f32` | `512x1024x11` | `mpsg.exL1.ev` | 20.708 | 11.294 | **1.83x** | `6.743e-07` | pass |
| 11 | `gpu.spectral.ns2d.f32` | `1024x512x5` | `mpsg.exL1` | 8.970 | 5.656 | **1.59x** | `3.057e-07` | pass |
| 12 | `gpu.spectral.nls2d.f32` | `256x512x21` | `mpsg.exL0.ev` | 3.242 | 1.261 | **2.57x** | `1.301e-06` | pass |
| 13 | `gpu.spectral.nls2d.f32` | `512x1024x9` | `mpsg.exL0.ev` | 1.633 | 1.409 | **1.16x** | `7.390e-07` | pass |
| 14 | `gpu.spectral.nls2d.f32` | `1024x512x13` | `mpsg.exL0.ev` | 2.506 | 1.707 | **1.47x** | `9.094e-07` | pass |
| 15 | `spectral.hetero.ks1d.f32` | `659x512x35` | `mpsg.exL1.ev` | 5.918 | 5.135 | **1.15x** | `1.372e-06` | pass |
| 16 | `spectral.hetero.ks1d.f32` | `981x1024x33` | `mpsg.exL1.ev` | 20.873 | 11.603 | **1.80x** | `1.268e-06` | pass |
| 17 | `spectral.hetero.ks1d.f32` | `1771x2048x23` | `mpsg.exL1` | 67.740 | 36.799 | **1.84x** | `8.667e-07` | pass |
| 18 | `gpu.spectral.cheb_poisson2d.f32` | `512x1024` | `vDSP10` | 1.227 | 0.664 | **1.85x** | `1.761e-07` | pass |
| 19 | `gpu.spectral.cheb_poisson2d.f32` | `1024x512` | `vDSP10` | 1.396 | 0.518 | **2.70x** | `1.824e-07` | pass |
| 20 | `gpu.spectral.cheb_poisson2d.f32` | `1024x2048` | `vDSP10` | 4.889 | 1.643 | **2.98x** | `1.767e-07` | pass |

## 30-Second Sustained Thermal Holds

Continuous back-to-back execution for 30.00 seconds across four flagship workloads spanning all four pillars (`29,937` total dispatches, `0` errors):

| Workload | Duration | Calls | Errors | Avg Throughput | Avg GB/s | p50 (ms) | p95 (ms) | 5s Windows (`w0..w5`) | Kept (`w5/w0`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `hetero.cheb_diff1d 8192x2048` | 30.00 s | 12,928 | 0 | **7.23 Gpts/s** | 57.86 | 2.27 | 2.72 | `6.95, 7.41, 7.35, 7.19, 7.21, 7.28` | `1.048` (`+4.8%`) |
| `hetero.poisson2d 64x512` | 30.00 s | 13,814 | 0 | **7.73 Gpts/s** | 61.80 | 2.31 | 2.63 | `7.70, 7.92, 7.64, 7.91, 7.61, 7.57` | `0.983` (`-1.7%`) |
| `gpu.ns2d 1024x10` | 30.01 s | 1,520 | 0 | **0.53 Gstep-pts/s** | 0.42 | 19.74 | 19.85 | `0.53, 0.53, 0.53, 0.53, 0.53, 0.53` | `0.995` (`-0.5%`) |
| `hetero.ks1d 1024x1024x50` | 30.01 s | 1,675 | 0 | **2.93 Gstep-pts/s** | 0.47 | 18.33 | 19.81 | `3.33, 3.04, 2.77, 2.85, 2.76, 2.82` | `0.848` (`-15.2%`) |
