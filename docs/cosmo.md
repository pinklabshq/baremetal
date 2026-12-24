# Computational Cosmology & Astrophysics Engine (`cosmo`)

`cosmo` provides six self-contained computational cosmology, exoplanet transit, N-body gravity, gravitational lensing, large-scale structure, and stellar-structure solvers across 10-core normal-mode ARM64 NEON CPU (`src/cpu_cosmo.c`), 20-core runtime-compiled Metal GPU (`src/gpu_cosmo.m`, `MTLMathModeSafe`), and zero-copy unified-memory `BM_COSMO_HETERO` for Apple Silicon. `libbaremetal.dylib` links zero Apple compute frameworks (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, and `CoreML` are completely absent).

## Architecture

- **CPU path (`src/cpu_cosmo.c`):** Pure C11 with normal-mode ARM64 NEON vectorization (`neon_exp_f32x4`, 2-step Newton-Raphson `vrsqrteq_f32` / `vrsqrtsq_f32`, 4-model FLRW batches, and FP64 reference/fallback paths) and zero SME/SVE instructions. Independent batches dispatch across the shared persistent P-core thread pool (`bm_sme_pool_run`) backed by a per-thread reusable scratch arena (`cs_scratch_alloc`) that keeps pthread stacks well under the 512 KiB macOS limit. The 3D Particle-Mesh solver uses an Apple-free Cooley-Tukey radix-4/2 R2C/C2R FFT and OpenMP-free multi-threaded slab deposition.
- **GPU path (`src/gpu_cosmo.m`):** Runtime-compiled MSL 3.0 compute shaders under `MTLMathModeSafe`. Shared-grid FLRW quadrature and Riccati growth nodes are precomputed once per call in `k_flrw_prep` so every thread in `k_flrw_eval` broadcasts shared node constants from L1 without redundant `exp` calls. Mandel-Agol transits combine a native FP32 Carlson elliptic-integral fast path with 48-bit compensated `df2` arithmetic near small-planet and contact singularities. The single-CB 3D Particle-Mesh solver fuses periodic CIC deposition, bank-swizzled (`swz16`) threadgroup-SRAM radix-4/2 3D R2C/C2R FFT Poisson solves, 4th/2nd-order finite-difference force gradients, and symplectic KDK leapfrog into one `MTLCommandBuffer`. Optional stats reductions parallelize across up to 64 threadgroups (`k_reduce_stats` + `k_reduce_merge`) with zero overhead when `info == NULL`. Every kernel guards early exits uniformly (`tid == 0` into `threadgroup uint tg_skip` + `threadgroup_barrier` or uniform `simd_broadcast`) and recycles per-slot scratch buffers via `MTLSharedEvent` (zero `addCompletedHandler`).
- **Whole-machine `BM_COSMO_HETERO`:** Partitions independent batched sweeps (FLRW cosmologies, Mandel-Agol transits, gravitational lensing image planes, Eisenstein-Hu $P(k)/C_\ell/\xi(r)$ parameter grids, and polytrope/atmosphere sweeps) across GPU `[0, split)` and CPU `[split, N)` strictly on **128-byte cache-line-disjoint output boundaries** across all active output buffers simultaneously, falling back cleanly to single-engine execution when no aligned split exists. Shape-keyed warm-clock EMA calibration tracks GPU and CPU throughputs, avoids command-buffer completion stalls during uninstrumented split probes, preserves dual-engine splits on balanced CPU+GPU shapes while probing GPU-alone when `frac >= 0.72` or CPU rate falls below `0.35 * gpu_rate`, recalibrates every 64 calls, and honors explicit `bm_gpu_cosmo_set_split` overrides under `ctx->cal_lock`.
- **Composable single-CB `_encode` APIs:** All six pillars provide `bm_gpu_cosmo_*_f32_encode` accepting an external `MTLCommandBuffer`, arbitrary 4-byte-aligned sub-buffer offsets (`bm_cosmo_buf{buf, off}`), and an optional 48-byte `summary` device buffer. Any `float4` fast path is strictly gated on `((off & 15u) == 0u)`.
- **Numerical & IEEE-754 parity:** Positive physical parameters and derived products enforce `v >= FLT_MIN` (`1.17549435e-38f`) alongside `isfinite(v)` and `isfinite(1.0f / v)` identically on CPU and GPU, preventing Apple G16 FP32 subnormal flush-to-zero divergence. Divisions divide directly `/ x`, extreme-scale lensing norms rescale before squaring, small-$x$ NFW kernels evaluate cancellation-free Taylor series, `!isfinite` guards precede every `clamp`/`fmax`/NEON min-max, and error precedence is strictly `BM_ERR_NONFINITE > BM_ERR_RANGE`.

## Six Astrophysics Pillars & Analytical Verification

### 1. Batched Curved $w_0 w_a$CDM FLRW Cosmology & Linear Structure Growth
- **APIs:** `bm_{cpu,gpu}_cosmo_flrw_f32`, `bm_gpu_cosmo_flrw_f32_encode`
- **Formulation:** Evaluates exact curved $w_0 w_a$CDM expansion $H(z) = H_0 E(z)$ with $E^2(z) = \Omega_r(1+z)^4 + \Omega_m(1+z)^3 + \Omega_k(1+z)^2 + \Omega_{\text{de}}(1+z)^{3(1+w_0+w_a)}\exp(-3 w_a z/(1+z))$, comoving radial distance $\chi(z)$, transverse comoving distance $D_M(z)$ across flat/open/closed curvature, luminosity distance $d_L(z) = (1+z) D_M(z)$, angular diameter distance $d_A(z) = D_M(z)/(1+z)$, lookback time $t_L(z)$, comoving volume element $dV_c/(dz\,d\Omega)$, and exact linear growth factor $D_+(z)$ plus growth rate $f(z) = d\ln D_+ / d\ln a$ by integrating the Riccati growth ODE $df/d\ln a + f^2 + (2 + d\ln H / d\ln a)f = \frac{3}{2}\Omega_m(a)$ via RK4 on a shared precomputed $z$-grid table.
- **Verified identities (`tests/test_cosmo.m`):** Exact Einstein-de Sitter limit ($\Omega_m = 1 \implies \chi(z) = \frac{2c}{H_0}(1 - (1+z)^{-1/2})$, $D_+(a) = a$, $f(z) = 1.00000$ to `< 1e-5`), exact de Sitter limit ($\Omega_\Lambda = 1$), exact Etherington distance-duality law $d_L(z) = (1+z)^2 d_A(z)$ (`< 1e-6`), exact open/closed curvature reductions, and `1T == 10T == CPU == GPU == HETERO == AUTO` parity.

### 2. Batched Mandel-Agol Quadratic Limb-Darkening Transits & Eccentric Keplerian RVs
- **APIs:** `bm_{cpu,gpu}_cosmo_transit_f32`, `bm_gpu_cosmo_transit_f32_encode`
- **Formulation:** Solves Kepler's equation $M = E - e\sin E$ via Halley/Newton iteration, computes projected sky separation $z(t)$ and line-of-sight radial velocity $v_r(t)$, evaluates exact Mandel-Agol (2002) quadratic limb-darkening occultation flux $F(t; t_0, P, p, a/R_*, i, e, \omega, u_1, u_2)$ via Carlson symmetric elliptic integrals ($R_F, R_D, R_J$) with native FP32 evaluation in well-conditioned regimes and compensated `df2` arithmetic near contact and small-$p$ singularities, and optionally accumulates per-model $\chi^2$ against observed photometry.
- **Verified identities:** Exact uniform-disk circle-circle overlap ($u_1 = u_2 = 0$ across ingress, full transit, and out-of-transit to `< 1e-6`), exact central-transit ($b = 0$) quadratic closed form (`< 1e-6`), $C^0$ continuity across contact points $z = 1 \pm p$, $z = p$, and $z = 1 - p$, exact out-of-transit unity ($F(z \ge 1+p) = 1$), 2D polar disk numerical quadrature parity (`< 1e-5`), and 6-way CPU/GPU parity.

### 3. Single-CB 3D Particle-Mesh (`PM`) Gravity, CIC Deposition & Comoving KDK Leapfrog
- **APIs:** `bm_{cpu,gpu}_cosmo_pm3d_f32`, `bm_gpu_cosmo_pm3d_f32_encode`
- **Formulation:** Performs periodic 3D Cloud-in-Cell (`CIC`) mass deposition onto an $N^3$ mesh ($N \in \{8, 16, 32, 64, 128\}$), solves the discrete Poisson equation $\nabla^2\Phi = \frac{3}{2}\Omega_m H_0^2 a^{-1}\delta$ via custom Apple-free 3D R2C/C2R radix-4/2 FFT with discrete lattice Green's function, evaluates 4th-order or 2nd-order finite-difference gravitational accelerations interpolated back to particles via trilinear CIC weights, and integrates comoving particle coordinates through $S$ symplectic Kick-Drift-Kick (`KDK`) steps inside a single `MTLCommandBuffer`.
- **Verified identities:** Exact 1D Zel'dovich pancake plane-wave collapse pre-shell-crossing (`< 1e-3`), exact total mass conservation $\sum \rho = M_{\text{tot}}$ and $\langle\delta\rangle = 0$ (`< 1e-6`), zero net self-force momentum conservation ($\|\sum m_i \mathbf{f}_i\| / \sum m_i \|\mathbf{f}_i\| < 1e-5$), periodic translation invariance, and 6-way CPU/GPU parity.

### 4. Batched Gravitational Lensing Deflection, Shear, Convergence & Magnification Maps
- **APIs:** `bm_{cpu,gpu}_cosmo_lensing_f32`, `bm_gpu_cosmo_lensing_f32_encode`
- **Formulation:** Evaluates composite multi-component gravitational lenses combining Point-Mass (`BM_COSMO_LENS_POINT`), Kormann-Schneider-Bartelmann Singular Isothermal Ellipsoid (`BM_COSMO_LENS_SIE`), and analytical Navarro-Frenk-White (`BM_COSMO_LENS_NFW`) profiles plus external shear $(\gamma_{\text{ext},1}, \gamma_{\text{ext},2})$ and external convergence $\kappa_{\text{ext}}$. Computes deflection vectors $\boldsymbol{\alpha}(\boldsymbol{\theta})$, convergence $\kappa$, shear $(\gamma_1, \gamma_2)$, inverse Jacobian determinant $\det A = (1 - \kappa)^2 - \gamma_1^2 - \gamma_2^2$, signed magnification $\mu = (\det A)^{-1}$, and critical-curve counts.
- **Verified identities:** Circular Einstein-ring critical curve ($\det A(\theta_E) = 0$ for SIS and point lenses to `< 1e-6`), Paczyński microlensing identities ($\mu_+ + |\mu_-| = \frac{u^2 + 2}{u\sqrt{u^2+4}}$ and $\mu_+ + \mu_- = 1.00000$ to `< 1e-6`), Poisson convergence divergence identity $\nabla\cdot\boldsymbol{\alpha} = 2\kappa$ (`< 1e-4`), axisymmetric reduction $\text{SIE}(q \to 1) = \text{SIS}$ (`< 1e-5`), extreme-scale overflow safety, and 6-way CPU/GPU parity.

### 5. Batched Eisenstein-Hu BAO Power Spectrum $P(k)$, Limber $C_\ell$ & Bessel $\xi(r)$
- **APIs:** `bm_{cpu,gpu}_cosmo_pk_cl_f32`, `bm_gpu_cosmo_pk_cl_f32_encode`
- **Formulation:** Computes the full Eisenstein-Hu (1998) baryonic + CDM transfer function $T(k)$ (sound horizon $r_s$, equality scale $k_{\text{eq}}$, Silk damping $k_{\text{Silk}}$, and baryon oscillations), normalizes the linear power spectrum $P(k, z)$ to $\sigma_8$ via top-hat variance quadrature, evaluates tomographic Limber angular power spectra $C_\ell^{ij} = \int dz\, (H/c) \frac{W_i(z) W_j(z)}{\chi^2(z)} P((\ell + \frac{1}{2})/\chi(z), z)$, and transforms $P(k)$ into monopole and quadrupole 2-point correlation functions $\xi_0(r), \xi_2(r)$ via a batched spherical-Bessel $j_0/j_2$ matrix-matrix product (`k_pk_bessel_mat` + `k_pk_xi_gemm`).
- **Verified identities:** Exact large-scale limit $T(k \to 0) = 1.000000$, exact $\sigma_8$ top-hat variance normalization $\frac{1}{2\pi^2}\int_0^\infty k^2 P(k) W_{\text{TH}}^2(k R_8)\,dk = \sigma_8^2$ (`< 1e-4`), analytical power-law spherical-Bessel closed form $\int_0^\infty k^n e^{-\alpha k} j_0(kr)\,dk$ (`< 1e-4`), cross-spectrum Cauchy-Schwarz positive-semidefiniteness $|C_\ell^{ij}|^2 \le C_\ell^{ii} C_\ell^{jj}$, and 6-way CPU/GPU parity.

### 6. Batched Polytrope / Chandrasekhar Stellar Structure & Gray Milne-Eddington Atmospheres
- **APIs:** `bm_{cpu,gpu}_cosmo_stellar_f32`, `bm_gpu_cosmo_stellar_f32_encode`
- **Formulation:** Integrates batched polytrope ODEs (`BM_COSMO_STELLAR_LANE_EMDEN`, $n \in [0, 5)$) and relativistic Chandrasekhar white-dwarf hydrostatic structure ODEs (`BM_COSMO_STELLAR_CHANDRASEKHAR`) via 4th-order Runge-Kutta with series start near $\xi = 0$ and Hermite surface root polishing to compute exact stellar radius $\xi_1$, dimensionless mass $-\xi_1^2\theta'(\xi_1)$, central-to-mean density ratio $\rho_c/\bar{\rho}$, gravitational binding energy, and virial residual, alongside batched gray Milne-Eddington radiative transfer emergent intensities $I(\tau = 0, \mu)$ via quadrature over optical depth.
- **Verified identities:** All three exact analytical polytrope closed forms ($n = 0$: $\theta = 1 - \xi^2/6$, $\xi_1 = \sqrt{6}$; $n = 1$: $\theta = \sin\xi/\xi$, $\xi_1 = \pi$, $\rho_c/\bar{\rho} = \pi^2/3$; $n = 5$: $\theta = (1 + \xi^2/3)^{-1/2}$ to `< 1e-6`), Chandrasekhar degenerate mass scaling $M_{\text{Ch}} \propto \mu_e^{-2}$, gray Eddington-Barbier / Milne-Eddington limb darkening $I(\mu)/I(1) = \frac{2}{5} + \frac{3}{5}\mu$ (`< 1e-5`), hydrostatic virial residual, and 6-way CPU/GPU parity.

## M4 Pro Benchmark Results (`Mac16,7`, 24 GiB, macOS 27.2)

### Hold 1: Head-to-Head `bm vs --cold --reps 3` (All 6 Cases, 24 Default Sizes)

Every Apple baseline in `tools/bm/vs_cosmo.m` is 100% independent of `libbaremetal` (`Accelerate` `vForce`/`vDSP`/`cblas_sgemm`, Apple `MPSGraph` across `exL1/exL0/L1/L0 + .ev`, and zero-malloc 10-core GCD). `ratio = base_ns / ours_ns` (> 1 means `baremetal` is faster). All 24 default sizes (**48/48 hot + cold cells**) pass verification and win head-to-head, and all `12/12` `--corrupt base|ours` checks fail with `rc = 1`.

| Case | Size | Fastest Passing Base (Hot / Cold) | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours Accuracy vs Ref |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `cosmo.hetero.flrw.f32` | `4096x64` | `vforce.10c` | 0.579 | 0.505 | **1.15x** | 0.572 | 0.523 | **1.10x** | `e0=4.90e-7`, `e1=8.24e-8` |
| `cosmo.hetero.flrw.f32` | `8192x64` | `vforce.10c` | 1.084 | 0.711 | **1.53x** | 1.081 | 0.941 | **1.15x** | `e0=4.33e-7`, `e1=8.25e-8` |
| `cosmo.hetero.flrw.f32` | `8192x128` | `vforce.10c` | 2.076 | 1.242 | **1.67x** | 2.076 | 1.568 | **1.32x** | `e0=4.87e-7`, `e1=1.08e-7` |
| `cosmo.hetero.flrw.f32` | `16384x128` | `vforce.10c` | 4.239 | 1.824 | **2.32x** | 4.262 | 1.894 | **2.25x** | `e0=4.84e-7`, `e1=1.09e-7` (`41.6 GB/s`) |
| `cosmo.hetero.transit.f32` | `2048x256` | `vforce.10c` | 4.436 | 1.923 | **2.31x** | 4.120 | 1.715 | **2.40x** | `flux_max=5.01e-6`, `rv_l2=4.77e-7` |
| `cosmo.hetero.transit.f32` | `4096x256` | `vforce.10c` | 8.542 | 2.103 | **4.06x** | 13.204 | 2.138 | **6.18x** | `flux_max=5.01e-6`, `rv_l2=4.76e-7` |
| `cosmo.hetero.transit.f32` | `4096x512` | `vforce.10c` | 20.503 | 2.825 | **7.26x** | 22.065 | 2.876 | **7.67x** | `flux_max=1.52e-5`, `rv_l2=4.76e-7` |
| `cosmo.hetero.transit.f32` | `8192x512` | `vforce.10c` | 44.656 | 5.490 | **8.13x** | 72.846 | 5.526 | **13.18x** | `flux_max=1.52e-5`, `rv_l2=4.65e-7` |
| `gpu.cosmo.pm3d.f32` | `32x32768x8` | `mpsg.exl0` / `vdsp.10c` | 8.475 | 1.084 | **7.82x** | 9.319 | 1.112 | **8.39x** | `e0=1.87e-8`, `e1=8.87e-7` |
| `gpu.cosmo.pm3d.f32` | `64x131072x8` | `mpsg.l0.ev` / `exl1` | 22.817 | 2.502 | **9.12x** | 18.309 | 2.679 | **6.83x** | `e0=2.08e-8`, `e1=1.49e-6` (`35.8 GB/s`) |
| `gpu.cosmo.pm3d.f32` | `64x262144x8` | `mpsg.exl1` | 33.650 | 3.295 | **10.21x** | 28.458 | 3.298 | **8.63x** | `e0=2.77e-8`, `e1=3.35e-6` (`37.2 GB/s`) |
| `gpu.cosmo.pm3d.f32` | `128x524288x4` | `mpsg.l0.ev` / `exl1` | 48.584 | 8.130 | **5.98x** | 49.014 | 8.099 | **6.05x** | `e0=2.29e-8`, `e1=2.54e-6` (`40.1 GB/s`) |
| `cosmo.hetero.lensing.f32` | `262144x8` | `vforce.10c` | 1.738 | 0.667 | **2.61x** | 1.758 | 0.671 | **2.62x** | `a=9.08e-8`, `det=1.80e-7`, `mu=1.84e-5` |
| `cosmo.hetero.lensing.f32` | `524288x8` | `vforce.10c` | 3.411 | 0.485 | **7.04x** | 3.410 | 1.162 | **2.93x** | `a=9.55e-8`, `det=1.74e-7`, `mu=2.86e-5` (`39.0 GB/s`) |
| `cosmo.hetero.lensing.f32` | `524288x16` | `vforce.10c` | 7.694 | 0.809 | **9.52x** | 7.773 | 0.819 | **9.49x** | `a=9.15e-8`, `det=4.26e-7`, `mu=5.11e-4` |
| `cosmo.hetero.lensing.f32` | `1048576x16` | `vforce.10c` | 15.412 | 2.074 | **7.43x** | 15.073 | 1.376 | **10.96x** | `a=8.78e-8`, `det=2.29e-7`, `mu=6.83e-4` |
| `cosmo.hetero.pk_cl.f32` | `1024x256x64` | `vforce.10c` / `mpsg.exl1` | 5.475 | 2.934 | **1.87x** | 4.930 | 1.860 | **2.65x** | `pk=6.51e-7`, `cl=7.26e-7`, `xi=6.95e-7` |
| `cosmo.hetero.pk_cl.f32` | `2048x256x64` | `mpsg.exl0` / `exl1` | 9.593 | 3.743 | **2.56x** | 9.509 | 3.202 | **2.97x** | `pk=6.60e-7`, `cl=7.14e-7`, `xi=7.04e-7` |
| `cosmo.hetero.pk_cl.f32` | `2048x512x128` | `mpsg.exl1` | 16.833 | 2.505 | **6.72x** | 16.565 | 3.537 | **4.68x** | `pk=6.84e-7`, `cl=7.17e-7`, `xi=7.13e-7` |
| `cosmo.hetero.pk_cl.f32` | `4096x512x128` | `mpsg.exl0` / `l1.ev` | 27.335 | 4.786 | **5.71x** | 27.307 | 4.798 | **5.69x** | `pk=6.80e-7`, `cl=7.21e-7`, `xi=7.15e-7` |
| `cosmo.hetero.stellar.f32` | `4096x256` | `vforce.10c` | 3.870 | 0.389 | **9.96x** | 3.861 | 1.060 | **3.64x** | `e0=4.88e-7`, `e1=1.06e-7` |
| `cosmo.hetero.stellar.f32` | `8192x256` | `gcd.10c` / `vforce.10c` | 7.757 | 0.456 | **17.00x** | 7.670 | 1.686 | **4.55x** | `e0=4.86e-7`, `e1=1.06e-7` |
| `cosmo.hetero.stellar.f32` | `8192x512` | `vforce.10c` | 14.553 | 0.671 | **21.69x** | 13.729 | 0.991 | **13.85x** | `e0=1.33e-6`, `e1=1.06e-7` |
| `cosmo.hetero.stellar.f32` | `16384x512` | `vforce.10c` | 24.905 | 1.197 | **20.81x** | 27.862 | 1.207 | **23.09x** | `e0=1.33e-6`, `e1=1.06e-7` |

### 20-Shape Non-Default Prime/Odd Survey (`--reps 2`)

All 20 prime/odd/asymmetric shapes passed verification (`20/20 pass`, 19/20 winning up to **23.45x**):

| Case | Shape | Base | Base (ms) | Ours (ms) | Ratio | Check |
|---|---:|---|---:|---:|---:|---|
| `flrw` | `1597x47` | `vforce.10c` | 0.320 | 0.179 | **1.79x** | pass |
| `flrw` | `3571x73` | `vforce.10c` | 0.837 | 0.874 | 0.96x | pass |
| `flrw` | `6199x97` | `vforce.10c` | 1.797 | 1.132 | **1.59x** | pass |
| `flrw` | `11113x109` | `vforce.10c` | 3.464 | 0.838 | **4.14x** | pass |
| `transit` | `1031x191` | `vforce.10c` | 2.371 | 1.580 | **1.50x** | pass |
| `transit` | `2593x313` | `vforce.10c` | 9.645 | 1.816 | **5.31x** | pass |
| `transit` | `5003x389` | `vforce.10c` | 20.658 | 3.095 | **6.68x** | pass |
| `pm3d` | `32x19997x5` | `vdsp.10c` | 2.652 | 0.562 | **4.72x** | pass |
| `pm3d` | `64x81919x7` | `mpsg.exl1` | 10.161 | 1.974 | **5.15x** | pass |
| `pm3d` | `128x199999x3` | `mpsg.exl1` | 22.843 | 4.211 | **5.43x** | pass |
| `lensing` | `131071x5` | `vforce.10c` | 0.391 | 0.309 | **1.27x** | pass |
| `lensing` | `299993x7` | `vforce.10c` | 1.247 | 0.647 | **1.93x** | pass |
| `lensing` | `419999x11` | `vforce.10c` | 2.642 | 0.528 | **5.01x** | pass |
| `lensing` | `699997x13` | `vforce.10c` | 5.426 | 0.558 | **9.73x** | pass |
| `pk_cl` | `577x193x47` | `vforce.10c` | 1.748 | 1.193 | **1.47x** | pass |
| `pk_cl` | `1297x311x79` | `vforce.10c` | 6.064 | 2.273 | **2.67x** | pass |
| `pk_cl` | `2311x389x97` | `vforce.10c` | 11.867 | 2.668 | **4.45x** | pass |
| `stellar` | `2503x191` | `gcd.10c` | 1.282 | 0.316 | **4.06x** | pass |
| `stellar` | `5501x317` | `vforce.10c` | 4.383 | 1.192 | **3.68x** | pass |
| `stellar` | `11117x419` | `vforce.10c` | 18.833 | 0.803 | **23.45x** | pass |

### Sustained Thermal Holds (`6 x 30s`, `info == NULL`)

Total sustained calls: **81,922** across 180 continuous seconds with **0 errors** and `< 2e-6` `rel_l2` CPU/GPU parity across all six engines.

| Engine | Shape | Duration (s) | Calls | Early (0–10s) | Mid (10–20s) | Late (20–30s) | Drift | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `flrw` (`HETERO`) | `16384x128` | 30.00 | 14,636 | 490.7/s | 479.3/s | 493.6/s | +0.58% | 37.02 GB/s |
| `transit` (`HETERO`) | `8192x512` | 30.00 | 5,217 | 164.3/s | 178.2/s | 179.2/s | +9.09% | 5.91 GB/s |
| `pm3d` (`GPU`) | `128x524288x4` | 30.00 | 3,645 | 121.6/s | 121.5/s | 121.4/s | -0.20% | 42.80 GB/s |
| `lensing` (`HETERO`) | `1048576x16` | 30.00 | 28,956 | 1008.6/s | 925.4/s | 961.5/s | -4.67% | 36.44 GB/s |
| `pk_cl` (`HETERO`) | `4096x512x128` | 30.00 | 5,072 | 166.4/s | 169.7/s | 171.1/s | +2.79% | 5.69 GB/s |
| `stellar` (`HETERO`) | `16384x512` | 30.00 | 24,396 | 817.7/s | 812.3/s | 809.6/s | -0.98% | 2.56 GB/s |

## Scope & Caveats

- **Small prime FLRW sweeps:** When `n_models * n_z <= 262,144` with prime dimensions (`3571x73`, `0.96x` under background CPU load), unaligned 128-byte output strides restrict dual-engine split granularity and Metal command-buffer dispatch overhead approaches 10-core NEON compute time; larger grids scale cleanly (`1.53x–4.14x`, up to `41.6 GB/s`). Callers running small sweeps should use `BM_COSMO_AUTO` or `BM_COSMO_CPU`.
- **Gravitational lensing critical-curve poles:** Magnification $\mu = (\det A)^{-1}$ has a first-order pole on critical curves ($\det A = 0$). Benchmark and parity verification confirm finiteness over every pixel plus exact `rel_l2` parity on $\boldsymbol{\alpha}$, $(\kappa, \gamma_1, \gamma_2)$, $\det A$, and $\mu$ outside a $|\det A_{\text{ref}}| < 10^{-2}$ pole collar so 1-ULP differences at $|\det A| \sim 10^{-7}$ do not mask true accuracy (`rel_l2 < 1e-7` on $\boldsymbol{\alpha}$ and $\det A$).
- **Grid & parameter caps:** `pm3d` requires power-of-two cubic meshes `grid_n` $\in \{8, 16, 32, 64, 128\}$; `flrw` supports `n_z` $\le 2048$; `pk_cl` supports `n_k` $\le 4096$ and `n_bins` $\le 8$; `stellar` supports `n_steps` $\in [16, 4096]$ and `n_tau` $\in [8, 128]$. All host/device buffer allocations are bounded by a 4 GiB parameter ceiling (and 6 GiB total benchmark harness cap).
