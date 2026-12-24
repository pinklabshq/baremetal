# Baremetal Computational Integrated Photonics & Fiber Optics Engine (`photonics`)

A 100% Apple-compute-free (`Foundation` + `Metal` + `libSystem` only; zero `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML` inside `libbaremetal.dylib`) whole-machine computational photonics engine for Apple Silicon (`Mac16,7`, M4 Pro: 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory).

Public C11 header: [`include/baremetal/photonics.h`](../include/baremetal/photonics.h) (re-exported by [`include/baremetal/baremetal.h`](../include/baremetal/baremetal.h)).
Implementations: 10-core pure normal-mode ARM64 NEON CPU in [`src/cpu_photonics.c`](../src/cpu_photonics.c) and 38-kernel runtime-compiled `MTLMathModeSafe` Metal GPU + whole-machine unified-memory `BM_PHOTONICS_HETERO` scheduler in [`src/gpu_photonics.m`](../src/gpu_photonics.m).

---

## 1. Six Photonics Pillars & Mathematical Formulations

### Pillar 1 — Batched Multilayer Optical Transfer-Matrix Method (`TMM`)
- **APIs:** `bm_cpu_photonics_tmm_f32`, `bm_gpu_photonics_tmm_f32`, `bm_gpu_photonics_tmm_f32_encode`.
- **Physics:** Evaluates oblique TE ($s$) and TM ($p$) incidence through stratified absorbing/dispersive dielectric and metallic stacks ($0 \le L \le 512$ layers) over semi-infinite substrate $(n_s, k_s)$ across batched `(wavelength, angle, polarization, n_0)` sweeps.
- **Formulation:** Uses unconditionally overflow-free **Redheffer scattering-matrix (`s`-matrix) composition** rather than exponentially growing $2 \times 2$ transfer matrices:
  - Normal wavevector $n_{z,j} = \sqrt{(n_j + i k_j)^2 - (n_0 \sin\theta)^2}$ on the physical branch $\operatorname{Re}(n_{z,j}) \ge 0,\; \operatorname{Im}(n_{z,j}) \ge 0$.
  - Optical admittance $Y_j = n_{z,j}$ (TE) or $Y_j = n_{z,j} / (n_j + i k_j)^2$ (TM).
  - Propagation factor $p_j = e^{i k_0 n_{z,j} d_j}$ with $|p_j| = e^{-k_0 \operatorname{Im}(n_{z,j}) d_j} \le 1$ (zero overflow even in opaque metals or evanescent total internal reflection).
  - Redheffer star product accumulates $(s_{11}, s_{12}, s_{21}, s_{22})$ and exact analytical forward-mode derivatives $\partial s / \partial k_0$ for reflection and transmission group delay $\tau_{r,t} = \operatorname{Im}(s' / s)$.
  - Power reflectance $R = |s_{11}|^2$, transmittance $T = \frac{\operatorname{Re}(Y_{\text{sub}})}{Y_0} |s_{21}|^2$ (for propagating substrate modes), absorption $A = 1 - R - T$, and reflection phase $\arg(s_{11})$.
- **GPU / HETERO Execution:** Dynamic threadgroup SRAM caches shared $(n_l, k_l, d_l)$ tables (`12 * L` bytes, `384 B` at `L=32`, `768 B` at `L=64`), with double-float (`df2`) 48-bit phase reduction modulo $2\pi$ engaged automatically for thick optical cavities ($|k_0 n_{z} d| > 256\;\text{rad}$). HETERO splits sweeps on 128B cache-line-disjoint output cuts across GPU and 10 P-cores.

### Pillar 2 — Single-CB 2D Semi-Vectorial FDFD Waveguide Eigenmode Solver (`MODE`)
- **APIs:** `bm_cpu_photonics_mode_f32`, `bm_gpu_photonics_mode_f32`, `bm_gpu_photonics_mode_f32_encode`.
- **Physics:** Solves the 2D waveguide Helmholtz eigenproblem
  $$(\nabla_\perp^2 + k_0^2 n^2(x, y) - \sigma_{\text{PML}}^2(x, y)) E = \beta^2 E$$
  for the top $K \le 16$ guided effective indices $n_{\text{eff},m} = \beta_m / k_0$, orthonormal transverse profiles $E_m(x, y)$, core confinement factors $\Gamma_m$, effective mode areas $A_{\text{eff},m} = (\sum |E|^2)^2 \Delta x \Delta y / \sum |E|^4$, and relative eigenpair residuals. Supports scalar TE, semi-vectorial TM-$x$, and semi-vectorial TM-$y$ index-interface discontinuity matching (`n_c n_nb / avg(eps)` symmetric discretization) with Dirichlet, Neumann, or absorbing PML boundaries.
- **Formulation & Single-CB GPU Architecture:**
  - Shift-invert Block-Davidson / Subspace Rayleigh-Ritz on width $P = \min(16, \max(K + 4, K))$ with upper shift $\sigma = k_0^2 n_{\max}^2 + \max(0.05 k_0^2 (n_{\max}^2 - n_{\min}^2),\; 0.01 k_0^2 n_{\max}^2,\; 10^{-4}(\Delta x^{-2} + \Delta y^{-2}))$ making $M = \sigma I - H$ strictly SPD.
  - Zero CPU synchronization inside the outer Davidson loop: `k_mode_pcg_fused` runs all inner Jacobi-preconditioned CG iterations in one persistent dispatch (1 threadgroup per subspace vector, 2-level `simd_sum` reductions, zero `Z` buffer traffic), followed by 2-pass Block Cholesky-QR (`k_mode_gram` 4x4 register-tiled FMA + `k_mode_gram_factor` `df2` Cholesky + in-place `k_mode_lincomb`), $16 \times 16$ halo-tiled stencil `k_mode_block_ap`, simdgroup-parallel Householder-QL `k_mode_rr_eig`, and in-place `k_mode_rotate`.

### Pillar 3 — Single-CB 2D Wide-Angle Padé(1,1) Beam Propagation Method (`BPM`)
- **APIs:** `bm_cpu_photonics_bpm_f32`, `bm_gpu_photonics_bpm_f32`, `bm_gpu_photonics_bpm_f32_encode`.
- **Physics:** Propagates batched 1D transverse complex optical envelopes $\psi(x, z)$ along $z$ through $z$-invariant or $z$-varying refractive index profiles $n(x, z)$ using exact Padé(1,1) wide-angle (or paraxial) Crank-Nicolson stepping:
  $$\left(I + \xi^* P\right) \psi^{s+1} = \left(I + \xi P\right) \psi^s, \qquad P = \partial_x^2 + k_0^2 (n^2 - n_{\text{ref}}^2) + i\sigma_{\text{PML}}(x)$$
  with $\xi = \frac{1}{4 \beta_0^2} + i \frac{\Delta z}{4 \beta_0}$ (Padé(1,1)) or $\xi = i \frac{\Delta z}{4 \beta_0}$ (paraxial), supporting Dirichlet, Hadley transparent (`TBC`), and cubic-profile PML boundaries.
- **Single-CB GPU Tiers:**
  - `32 <= nx <= 512` (`k_bpm_sg32`): 1 simdgroup (32 threads) per beam, hybrid local Thomas elimination + 5-step `simd_shuffle` Parallel Cyclic Reduction (`PCR`) with **zero threadgroup barriers**. When `Z_INVARIANT` and non-TBC, pre-factors the tridiagonal LHS and all 5 PCR multipliers once before the $z$-loop, eliminating every complex division and index load inside the propagation steps.
  - `513 <= nx <= 1024` (`k_bpm_tg64`): 64-thread TG-SRAM Thomas + 6-step PCR with register-staged cross-simdgroup shifts.
  - `nx < 32` or `nx > 1024` (`k_bpm_gen`): exact complex Thomas solver in device scratch.

### Pillar 4 — Batched Split-Step Fourier GNLSE Fiber Optics (`NLSE`)
- **APIs:** `bm_cpu_photonics_nlse_f32`, `bm_gpu_photonics_nlse_f32`, `bm_gpu_photonics_nlse_f32_encode`.
- **Physics:** Integrates the Generalized Nonlinear Schrödinger Equation across batched optical fiber channels / pulses:
  $$\frac{\partial A}{\partial z} = -\frac{\alpha}{2} A - \frac{i \beta_2}{2} \frac{\partial^2 A}{\partial t^2} + \frac{\beta_3}{6} \frac{\partial^3 A}{\partial t^3} + i \gamma \left(1 + i \tau_{\text{shock}} \frac{\partial}{\partial t}\right) \left[ A(z,t) \int R(t') |A(z, t-t')|^2 \, dt' \right]$$
  with Blow-Wood delayed Raman response $h_R(t) = \frac{\tau_1^2 + \tau_2^2}{\tau_1 \tau_2^2} e^{-t/\tau_2} \sin(t/\tau_1)$ normalized to $\sum h_R = 1$.
- **Formulation & Execution:** Symmetric Strang split-step Fourier integration (merged interior full-step linear dispersion + exact exponential Kerr/Raman phase step when $\tau_{\text{shock}} = 0$, or full 4th-order Runge-Kutta spectral nonlinear operator when $\tau_{\text{shock}} > 0$). Custom Apple-free precomputed-twiddle Radix-4 (+1 Radix-2 for odd $\log_2 N$) FFT runs entirely inside TG-SRAM for `N <= 1024` (`k_nlse_tg`, `14 KB` SRAM at `N=512` for 2x occupancy) with global scratch fallback `k_nlse_gen` for `N = 2048, 4096`.

### Pillar 5 — Batched 2D Photonic-Crystal Plane-Wave Expansion (`PWE`)
- **APIs:** `bm_cpu_photonics_pwe_f32`, `bm_gpu_photonics_pwe_f32`, `bm_gpu_photonics_pwe_f32_encode`.
- **Physics:** Computes TE ($H_z$) and TM ($E_z$) photonic Bloch band structures $\omega_n(\mathbf{k}) a / (2\pi c)$ across batched reciprocal-space $\mathbf{k}$-points from the Hermitian master matrix:
  $$\Theta^{\text{TE}}_{mn}(\mathbf{k}) = [(\mathbf{k}+\mathbf{G}_m)\cdot(\mathbf{k}+\mathbf{G}_n)]\,\eta_{mn}, \qquad \Theta^{\text{TM}}_{mn}(\mathbf{k}) = |\mathbf{k}+\mathbf{G}_m|\,|\mathbf{k}+\mathbf{G}_n|\,\eta_{mn}$$
  where $\eta_{mn} = \varepsilon^{-1}(\mathbf{G}_m - \mathbf{G}_n)$ is the Hermitian inverse-dielectric Fourier-Toeplitz matrix.
- **GPU / HETERO Tiers:**
  - `N <= 32` (`k_pwe_sg32`): 1 simdgroup (32 threads) per $\mathbf{k}$-point, packed upper-triangle TG-SRAM Householder Hermitian tridiagonalization + native-float Wilkinson-shift implicit QR (`pwe_tql2_f32`, zero barriers when eigenvectors are omitted).
  - `33 <= N <= 60` (`k_pwe_tg64`): 64-thread packed upper-triangle TG-SRAM (`9.8 KB` at `N=49`) with 2-level `simd_sum`/`simd_max` reductions.
  - `61 <= N <= 81` (`k_pwe_gen`): 64-thread device-scratch Hermitian eigensolver.

### Pillar 6 — Batched Silicon Photonic Integrated Circuit (`PIC`) S-Matrix, Clements MZI Mesh & TCMT Ring Engine (`CIRCUIT`)
- **APIs:** `bm_cpu_photonics_circuit_f32`, `bm_gpu_photonics_circuit_f32`, `bm_gpu_photonics_circuit_f32_encode`.
- **Physics:** Supports four circuit modes across batched wavelength / parameter sweeps:
  1. `BM_PHOTONICS_CIRCUIT_MZI`: Programmable $N \times N$ Clements alternating-diagonal Mach-Zehnder interferometer unitary/lossy meshes ($2 \le N \le 64$) with wavelength-dispersive arm phases and output phase screen.
  2. `BM_PHOTONICS_CIRCUIT_RING`: Parallel or cascaded add-drop / all-pass microring resonator banks computing exact Lorentzian through and drop transfer functions.
  3. `BM_PHOTONICS_CIRCUIT_MZI_RING`: Integrated Clements MZI mesh cascaded with per-port output phase screen and microring resonator bank.
  4. `BM_PHOTONICS_CIRCUIT_KERR_TCMT`: Temporal coupled-mode theory RK4 integration of nonlinear Kerr bistable microcavities $\dot{a} = [i(\delta + \chi_{\text{Kerr}} |a|^2) - \gamma_{\text{tot}}] a + \sqrt{\kappa_{\text{ex}}} s_{\text{in}}(t)$.
- **GPU / CPU Execution Tiers:**
  - `N <= 16` (`k_circ_mzi_sg16`): 8 sweeps per 128-thread threadgroup (2 sweeps per simdgroup, 16 threads per sweep), zero threadgroup SRAM and zero barriers using 16 register-resident `float2` state columns + `simd_shuffle` MZI broadcasts and hardware `sincos`.
  - `17 <= N <= 32` (`k_circ_mzi_sg32`): 1 simdgroup per sweep with conflict-free `32 x 32` TG-SRAM (`8 KB`) + `sincos`; `33 <= N <= 64` (`k_circ_mzi_tg64`) uses 64-thread TG-SRAM.
  - CPU MZI / MZI-ring path uses stack-resident SoA buffers, pre-deinterleaved shared mesh/ring constants, and 4-wide ARM64 NEON `sincos` + FMA rotations across 10 P-cores.

---

## 2. Whole-Machine Unified-Memory `BM_PHOTONICS_HETERO` & Safety Hardening

- **128B Cache-Line-Disjoint Split:** Independent sweeps/batches for `TMM`, `NLSE`, `PWE`, and `CIRCUIT` are partitioned across the 20-core Metal GPU and 10 NEON P-cores strictly on `lcm(128 / gcd(128, elem_bytes))` output boundaries (falling back cleanly to single-device execution when no aligned cut exists).
- **Shape-Keyed Adaptive Calibration:** Per-shape warm-clock EMA tracker with mutex-locked `bm_gpu_photonics_set_split` override, 64-call periodic recalibration (preserved even on `frac <= 0.0` CPU fallback), call-3 GPU-alone probe when `frac >= 0.50`, and rate-gated CPU solo probes (`cpu_rate >= 0.35 * gpu_rate` or `gpu_frac < 0.70`).
- **Metal & Numerical Safety Invariants:**
  - `MTLMathModeSafe` on all 38 Metal compute pipelines; zero `addCompletedHandler` (reuses per-slot `MTLSharedEvent` scratch pool safely across 10+ concurrent in-flight `MTLCommandBuffer`s).
  - Strict `check_range` (validating `buf.device == ctx->dev`, `cb.device == ctx->dev`, 32-bit byte-range wrap, overlap rejection, and active optional buffers) runs **before** `if (eff == BM_PHOTONICS_CPU)`.
  - Strict error priority **`BM_ERR_ARG > BM_ERR_NONFINITE > BM_ERR_RANGE`** on both CPU and GPU (including `MTLStorageModePrivate` buffers and `info == NULL`).
  - Uniform `simd_broadcast(has_err, 0)` (single-simdgroup kernels) and `tid == 0u -> threadgroup uint tg_skip[1] + threadgroup_barrier` (multi-simdgroup kernels) before every early return on status; register-staged cross-simdgroup shifts; `mem_device | mem_threadgroup` barriers on device-memory collaboration; direct `/ x` without G16 FTZ `1.0f / x`; explicit `!isfinite` guards before `fmax`/`clamp` and NEON `vminq`/`vmaxq`; `off4 = 4u` unaligned offset safety across all 6 `_encode` APIs chained in a single `MTLCommandBuffer`.
  - Pure normal-mode ARM64 NEON CPU (`#pragma STDC FP_CONTRACT OFF`, zero SVE/SME instructions outside streaming mode).

---

## 3. Analytical & Numerical Verification Summary (`tests/test_photonics.m`)

- **`test_photonics` (CPU, 468/468 checks passed):**
  - Strict `ARG -> NONFINITE -> RANGE` precedence across all 6 APIs and 4-thread CPU TSan stress.
  - **TMM:** Exact normal/oblique Fresnel, Brewster TM zero-reflection null ($R_{\text{TM}}(\theta_B) < 10^{-6}$), quarter-wave DBR stopband peak ($< 10^{-5}$), lossless $R + T = 1$ ($< 10^{-6}$), TIR $R = 1$ beyond $\theta_c$, Fabry-Pérot Airy $T(\lambda_m) = 1$, lossy $A > 0$, finite-difference group delay parity.
  - **MODE:** Symmetric dielectric slab $\text{TE}_0 / \text{TE}_1 / \text{TM}_0$ transcendental dispersion roots ($< 10^{-4}$), guided bounds $n_{\text{clad}} < n_{\text{eff}} < n_{\text{core}}$, modal orthonormality ($< 10^{-5}$), and eigenpair residual ($< 10^{-5}$).
  - **BPM:** Free-space Gaussian diffraction waist $w(z)$ and 1D Gouy phase $-\frac{1}{2}\arctan(z / z_R)$ ($< 10^{-3}$), lossless Poynting power conservation ($< 10^{-5}$), directional coupler full sinusoidal power transfer $P_2(L_c) > 0.99$, stationary guided eigenmode propagation, and $> 95\%$ PML absorption.
  - **NLSE:** Fundamental $N = 1$ bright soliton invariance over $5 L_D$ ($< 10^{-4}$), $N = 2$ breather full-period revival at $z_0 = \frac{\pi}{2} L_D$ ($< 10^{-3}$), pure-Kerr SPM phase shift ($< 10^{-5}$), pure-GVD Gaussian pulse broadening ($< 10^{-5}$), pure-Raman energy conservation ($< 10^{-5}$), and Raman + self-steepening exact photon-number conservation ($< 10^{-4}$).
  - **PWE:** Empty-lattice free-photon folded dispersion ($< 10^{-5}$), 1D quarter-wave stack analytical bandgap $\frac{4}{\pi}\arcsin\frac{n_2 - n_1}{n_2 + n_1}$ ($< 10^{-3}$), Bloch periodicity & time-reversal symmetry, dielectric scaling law $\omega \propto 1/\sqrt{s}$, and complex Hermitian eigenvector unitarity $Q^\dagger Q = I$.
  - **CIRCUIT:** Microring Lorentzian transfer function & critical coupling null ($< 10^{-6}$), analytical FSR and finesse $\mathcal{F}$, $N = 16, 32$ Clements MZI mesh unitarity $S^\dagger S = I$ ($< 10^{-5}$), and Kerr bistability steady-state equilibrium & hysteresis loop ($< 10^{-5}$).
- **`test_photonics hw` (GPU + HETERO, 599/599 checks passed):**
  - `1T == 10T == CPU == GPU == HETERO == AUTO` parity across all 6 pillars and all kernel tiers.
  - `check_range` before `BM_PHOTONICS_CPU`, 4-mode `MTLStorageModePrivate` matrix, `NONFINITE > RANGE` with `info == NULL`, single-CB 6-`_encode` chain at `off4 = 4u` with `0xA5` guard canaries, pre-encoder atomicity, 10 concurrent in-flight CBs, HETERO `0.01/0.50/0.99` splits + `B = 1` fallback + 66-call `info == NULL` recalibration, and 4-caller shared-handle TSan stress.

---

## 4. Measured Apple M4 Pro (`Mac16,7`) Performance

All benchmarks compare our Apple-compute-free engine against the **fastest passing** Apple baseline (`MPSGraph` `ex1/ex0/l1/l0` + `.ev`, `Accelerate` `vForce`/`vDSP`/`$NEWLAPACK cheevd_` + 10-core GCD, and zero-malloc 10-core GCD) on identical inputs, verified against a double-precision/CPU reference (`12/12` `--corrupt` probes verified `rc = 1`).

### Hold 1 — Default Sizes (`bm vs --cold --reps 3`, 48/48 `check=pass`)

| Case | Size | Winning Apple Baseline | Hot Base | Hot Ours | **Hot Speedup** | **Cold Speedup** | Max Error (Ours) |
|---|---|---|---:|---:|---:|---:|---:|
| `photonics.hetero.tmm.f32` | `16384x32` | `vforce` | `615.1 us` | `424.6 us` | **1.45x** | **1.44x** | `1.42e-05` |
| `photonics.hetero.tmm.f32` | `32768x32` | `vforce` | `1.199 ms` | `345.1 us` | **3.47x** | **4.09x** | `2.95e-05` |
| `photonics.hetero.tmm.f32` | `32768x64` | `vforce` | `2.286 ms` | `642.4 us` | **3.56x** | **3.18x** | `8.38e-05` |
| `photonics.hetero.tmm.f32` | `65536x64` | `vforce` | `4.845 ms` | `838.9 us` | **5.78x** | **3.69x** | `7.76e-05` |
| `gpu.photonics.mode.f32` | `64x64x4` | `vdsp` | `22.47 ms` | `16.67 ms` | **1.35x** | **1.36x** | `4.05e-06` |
| `gpu.photonics.mode.f32` | `96x96x4` | `vdsp` | `39.64 ms` | `24.15 ms` | **1.64x** | **1.62x** | `5.48e-06` |
| `gpu.photonics.mode.f32` | `128x128x4` | `vdsp` | `68.00 ms` | `39.61 ms` | **1.72x** | **1.67x** | `9.06e-06` |
| `gpu.photonics.mode.f32` | `128x128x8` | `vdsp` | `123.63 ms` | `65.96 ms` | **1.87x** | **1.83x** | `5.01e-06` |
| `gpu.photonics.bpm.f32` | `64x256x64` | `vdsp` | `838.5 us` | `250.4 us` | **3.35x** | **2.85x** | `2.10e-06` |
| `gpu.photonics.bpm.f32` | `128x256x64` | `vdsp`/`gcd10` | `1.694 ms` | `471.5 us` | **3.59x** | **3.45x** | `2.11e-06` |
| `gpu.photonics.bpm.f32` | `128x512x64` | `gcd10`/`vdsp` | `3.338 ms` | `801.6 us` | **4.16x** | **2.82x** | `2.00e-06` |
| `gpu.photonics.bpm.f32` | `256x512x64` | `vdsp` | `6.246 ms` | `1.156 ms` | **5.40x** | **5.04x** | `2.01e-06` |
| `photonics.hetero.nlse.f32` | `256x256x64` | `l1.ev`/`vdsp` | `4.652 ms` | `941.1 us` | **4.94x** | **4.29x** | `8.36e-06` |
| `photonics.hetero.nlse.f32` | `512x256x64` | `ex1.ev`/`l1.ev` | `5.238 ms` | `1.433 ms` | **3.66x** | **3.68x** | `8.35e-06` |
| `photonics.hetero.nlse.f32` | `512x512x64` | `ex0.ev`/`l1.ev` | `6.613 ms` | `3.191 ms` | **2.07x** | **2.07x** | `9.28e-06` |
| `photonics.hetero.nlse.f32` | `1024x512x32` | `ex1.ev`/`l0.ev` | `6.136 ms` | `3.064 ms` | **2.00x** | **2.01x** | `4.10e-06` |
| `photonics.hetero.pwe.f32` | `1024x25` | `lapack` | `1.260 ms` | `807.1 us` | **1.56x** | **2.28x** | `3.93e-06` |
| `photonics.hetero.pwe.f32` | `2048x25` | `lapack` | `2.494 ms` | `1.369 ms` | **1.82x** | **1.34x** | `5.39e-06` |
| `photonics.hetero.pwe.f32` | `1024x49` | `lapack` | `8.176 ms` | `4.535 ms` | **1.80x** | **1.80x** | `1.24e-05` |
| `photonics.hetero.pwe.f32` | `2048x49` | `lapack` | `16.39 ms` | `8.690 ms` | **1.89x** | **1.88x** | `1.13e-05` |
| `photonics.hetero.circuit.f32` | `4096x16` | `vforce` | `464.3 us` | `459.6 us` | **1.01x** | **1.06x** | `3.07e-07` |
| `photonics.hetero.circuit.f32` | `8192x16` | `vforce` | `870.8 us` | `784.4 us` | **1.11x** | **1.09x** | `3.03e-07` |
| `photonics.hetero.circuit.f32` | `4096x32` | `vforce` | `2.458 ms` | `1.843 ms` | **1.33x** | **1.17x** | `4.38e-07` |
| `photonics.hetero.circuit.f32` | `8192x32` | `vforce` | `4.507 ms` | `3.228 ms` | **1.40x** | **1.14x** | `4.24e-07` |

### 20-Shape Non-Default Prime / Odd / Rectangular Survey (`--reps 2`, 20/20 `check=pass`)

- **TMM:** `5003x17` (`0.46x` launch-crossover), `12347x41` (`1.39x`), `25013x53` (`3.09x`), `40009x29` (`2.89x`).
- **MODE:** `48x40x3` (`0.73x` small-grid crossover), `72x60x5` (`1.27x`), `80x96x6` (`1.37x`).
- **BPM:** `37x193x31` (`0.57x` launch-crossover), `73x331x47` (`4.01x`), `101x601x29` (`2.52x`, exercises `k_bpm_tg64`).
- **NLSE:** `127x256x37` (`2.37x`), `311x512x29` (`2.20x`), `193x128x61` (`3.45x`).
- **PWE:** `331x19` (`1.03x`, `sg32`), `701x37` (`2.65x`, `tg64`), `521x55` (`2.35x`, `tg64`), `257x65` (`2.53x`, `gen`).
- **CIRCUIT:** `1511x11` (`0.44x` launch-crossover), `3001x23` (`2.03x`, odd ports), `2003x29` (`2.13x`, odd ports).

### Sustained Thermal Holds (`6 x 30s` at Largest Default Sizes)

| Case | Size | Duration | Total Calls | Early (0–5s) | Late (25–30s) | Retention | Failures |
|---|---|---:|---:|---:|---:|---:|---:|
| `photonics.hetero.tmm.f32` | `65536x64` | `30.00s` | `33,418` | `1100.13 calls/s` | `1139.36 calls/s` | **103.6%** | `0` |
| `gpu.photonics.mode.f32` | `128x128x8` | `30.05s` | `460` | `15.31 calls/s` | `15.30 calls/s` | **100.0%** | `0` |
| `gpu.photonics.bpm.f32` | `256x512x64` | `30.00s` | `25,497` | `849.65 calls/s` | `850.19 calls/s` | **100.1%** | `0` |
| `photonics.hetero.nlse.f32` | `1024x512x32` | `30.00s` | `9,506` | `317.14 calls/s` | `316.75 calls/s` | **99.9%** | `0` |
| `photonics.hetero.pwe.f32` | `2048x49` | `30.00s` | `3,095` | `96.34 calls/s` | `101.34 calls/s` | **105.2%** | `0` |
| `photonics.hetero.circuit.f32` | `8192x32` | `30.00s` | `9,376` | `312.74 calls/s` | `312.46 calls/s` | **99.9%** | `0` |
