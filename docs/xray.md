# Computational Crystallography, X-Ray/Neutron Diffraction & Coherent Phase-Retrieval Engine (`xray`)

Whole-machine baremetal computational crystallography, diffraction, total scattering, Rietveld refinement, 3D coherent diffraction imaging (CDI), dynamical electron diffraction, and small-angle scattering engine for Apple Silicon. Every compute path runs strictly on our own 10-core pure normal-mode ARM64 NEON C11 implementation (`src/cpu_xray.c`), 20-core runtime-compiled Metal compute kernels (`src/gpu_xray.m`, `MTLMathModeSafe`), and zero-copy unified-memory concurrent GPU+CPU execution (`BM_XRAY_HETERO`) — with zero Apple compute framework dependencies (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`) inside `libbaremetal.dylib`.

```
bm vs xray.hetero.sfac.f32
bm vs xray.hetero.debye.f32
bm vs xray.hetero.rietveld.f32
bm vs gpu.xray.cdi3d.f32
bm vs xray.hetero.bloch.f32
bm vs xray.hetero.saxs.f32
```

Files: `include/baremetal/xray.h`, `src/cpu_xray.c`, `src/gpu_xray.m`, `tests/test_xray.m`, `tools/bm/vs_xray.m`, and `docs/xray.md`.

---

## 1. Architecture

### Six Diffraction & Scattering Pillars

1. **Batched Bragg Structure Factors & Anomalous Scattering (`bm_{cpu,gpu}_xray_sfac_f32`, + `_encode`):**
   - Evaluates complex crystallographic structure factors
     $F(\mathbf{h}) = \sum_{j=1}^{N_{\text{atom}}} o_j \left(f_j(s) + f'_j + i f''_j\right) \exp\!\left(-B_j s^2 - \mathbf{h}^\top \boldsymbol{\beta}_j \mathbf{h}\right) \exp\!\left(2\pi i\,\mathbf{h}\cdot \mathbf{r}_j\right)$
     with 4-Gaussian Cromer-Mann atomic form factors $f_j(s) = c_j + \sum_{m=1}^4 a_{jm}\exp(-b_{jm} s^2)$, anomalous dispersion $f'_j + i f''_j$, isotropic and optional anisotropic Debye-Waller attenuation, and general triclinic reciprocal metric tensor $s^2 = \frac{1}{4}\mathbf{h}^\top \mathbf{G}^* \mathbf{h}$.
   - Outputs `{Re(F), Im(F), |F|^2, atan2(Im(F), Re(F))}` and optional crystallographic $R$-factor $\sum ||F_{\text{obs}}| - k|F_{\text{calc}}|| / \sum |F_{\text{obs}}|$.
   - GPU kernel `k_sfac_eval` caches species Cromer-Mann tables in threadgroup memory, keeps up to 4 per-reflection species form factors in scalar registers (`ft0..ft3`, eliminating local-memory array spills on Apple G16), tiles atoms in 128-atom threadgroup slabs, and accumulates complex sums in compensated `float2` (`df2`).

2. **Batched Debye Total Scattering $I(Q)$ & Reduced PDF $G(r)$ (`bm_{cpu,gpu}_xray_debye_f32`, + `_encode`):**
   - Evaluates isotropic total scattering
     $I(Q) = \sum_i f_i(Q)^2 + 2 \sum_{i < j} f_i(Q) f_j(Q) \frac{\sin(Q r_{ij})}{Q r_{ij}} \exp\!\left(-\tfrac{1}{2}(\sigma_i^2 + \sigma_j^2) Q^2\right)$,
     normalized structure function $S(Q) = 1 + (I(Q) - \sum_i f_i^2) / (N \bar{f}^2)$, and reduced pair-distribution function
     $G(r) = \frac{2}{\pi} \int_0^{Q_{\max}} Q [S(Q) - 1] W_{\text{Lorch}}(Q) \sin(Q r)\,dQ$ via trapezoidal integration with optional Lorch damping $W_{\text{Lorch}}(Q) = \sin(\pi Q / Q_{\max}) / (\pi Q / Q_{\max})$.
   - GPU kernel `k_debye_pairs` uses mirror-paired row blocks for exact upper-triangle load balance, cooperatively computes `4 × 32 = 128` pair distances once into threadgroup memory (`sh_r[128]`), and broadcasts them across 128 $Q$-bins per threadgroup using a 5-FMA degree-9 odd minimax sine polynomial on $[-\pi/2, \pi/2]$ with compensated `df2` partial accumulation and hoisted full-tile fast paths.

3. **Batched Powder XRD Profile Synthesis & Weighted Levenberg-Marquardt Rietveld Refinement (`bm_{cpu,gpu}_xray_rietveld_f32`, + `_encode`):**
   - Synthesizes full powder diffraction profiles
     $y_{\text{calc}}(2\theta_i) = \sum_{c=0}^{n_{\text{bg}}-1} b_c T_c(u_i) + S \sum_k m_k L_p(2\theta_k) |F_k|^2 \Phi_{\text{pV}}(2\theta_i - (2\theta_k + z_0); H_k, \eta)$
     with exact Bragg positions $2\theta_k = 2\arcsin(\lambda\sqrt{q_k^2}/(2a))$, Lorentz-polarization $L_p = (1 + \cos^2 2\theta)/(\sin^2\theta\cos\theta)$, Caglioti FWHM $H_k = \sqrt{U\tan^2\theta_k + V\tan\theta_k + W}$, normalized pseudo-Voigt mixing $\Phi_{\text{pV}} = (1 - \eta)G + \eta L$, and analytical-Jacobian Levenberg-Marquardt refinement of up to 13 parameters (`S, z0, U, V, W, eta, a_lat, bg0..bg5`).
   - GPU kernel `k_riet_solve` assigns 128 threads per scan, tiles Jacobian blocks `sh_J[128 × 13]` in threadgroup SRAM, and accumulates all 91 symmetric entries of $J^\top W J$ in parallel (1 thread per upper-triangle entry, zero register spills) before solving the damped normal equations in `sh_M[13 × 14]`.

4. **Single-Command-Buffer 3D Coherent Diffraction Imaging (`bm_{cpu,gpu}_xray_cdi3d_f32`, + `_encode`):**
   - Reconstructs complex 3D object density $\rho(\mathbf{r})$ from diffraction amplitudes $M(\mathbf{q})$ and binary support $S(\mathbf{r})$ inside a single `MTLCommandBuffer` using Error-Reduction (`ER`), Fienup Hybrid Input-Output (`HIO`), or Luke Relaxed Averaged Alternating Reflections (`RAAR`), tracking per-iteration Fourier error $E_F$ and support energy error $E_S$.
   - Custom Apple-free 3D C2C FFT uses **Register Bailey Radix-8×{4, 8, 16} Stockham butterflies** for $N \in \{32, 64, 128\}$ (with general Radix-2 fallback for $N \in \{4, 8, 16, 256\}$):
     - For $N_x N_y \le 4096$ (`32×32`, `64×64`), each CDI iteration runs in **2 DRAM passes**: `k_cdi_z_proj_ifftz` fuses Forward FFT-$Z$, modulus projection, $E_F$, and Inverse FFT-$Z$ in 3 threadgroup barriers (zero transpose between Fwd Step 3 and Inv Step 1 for $N_z \in \{32, 64\}$!), and `k_cdi_xy_upd` fuses Inverse FFT-$Y$, Inverse FFT-$X$, ER/HIO/RAAR update, $E_S$, Next Forward FFT-$X$, and Next Forward FFT-$Y$ in SRAM.
     - For larger slices (`128×128×64`), `k_cdi_fft_y` and `k_cdi_ifftx_upd` use 1-barrier Radix-8×16 with intra-simdgroup `simd_shuffle_xor` exchange (`X_TILE = 16`, 128B coalesced, 16 KiB SRAM).

5. **Batched $N$-Beam Dynamical Electron Diffraction (`bm_{cpu,gpu}_xray_bloch_f32`, + `_encode`):**
   - Solves batched Hermitian eigenproblems $A(\mathbf{k}) \mathbf{C} = 2 K \gamma \mathbf{C}$ across incident tilts ($N \in [2, 64]$) and propagates diffracted amplitudes $\psi_g(t) = \sum_j C_{gj} C_{g_0 j}^* \exp(2\pi i \gamma_j t)$ and intensities $|\psi_g(t)|^2$ across crystal thicknesses $t$.
   - Three specialized GPU tiers: `k_bloch_sg32` ($N \le 32$, 1 simdgroup per tilt, 2 tilts per 64-thread TG, 100% SRAM), `k_bloch_tg49` ($33 \le N \le 49$, 64 threads per tilt, 100% SRAM), and `k_bloch_tg64` ($50 \le N \le 64$, 64 threads per tilt, `A` in private device scratch and `Z` in SRAM). Each reduces $A$ to real symmetric tridiagonal form via complex Householder reflectors, diagonalizes via implicit shifted QL, and applies back-transforms in $O(N^2)$ per thickness without ever forming the full $N \times N$ complex eigenvector matrix.

6. **Batched Small-Angle X-Ray / Neutron Scattering (`bm_{cpu,gpu}_xray_saxs_f32`, + `_encode`):**
   - Evaluates batched analytical intensities $I(q) = \phi\,\Delta\rho^2\,V\,P(q)\,S_{\text{PY}}(q; \eta, R_{\text{HS}}) + I_{\text{bg}}$ across spheres, core-shell spheres, orientational-averaged cylinders (16-point Gauss-Legendre quadrature), and triaxial ellipsoids (8×8 nested Gauss-Legendre), with optional Schultz-Zimm or Log-Normal polydispersity quadrature (`pd_pts` up to 32), exact Wertheim-Thiele Percus-Yevick hard-sphere structure factor $S_{\text{PY}}(q)$ (with 6-term Taylor series for $A = 2 q R_{\text{HS}} < 1.2$ to prevent $A^6$ cancellation), Guinier $R_g$, mean particle volume, $S_{\text{PY}}(0)$, and optional experimental reduced $\chi^2$.

### Whole-Machine Execution (`BM_XRAY_HETERO`) & Numerical Guardrails

- **Cache-line-disjoint unified-memory splitting:** Splits `sfac` (by reflections), `debye` (by $Q$-bins), `rietveld` (by scans), `bloch` (by tilts), and `saxs` (by models) across the 20-core G16 GPU and 10 P-core NEON CPU on strict 128-byte cache-line-aligned output boundaries (`((buf.off & 127u) == 0u)` and `(addr & 127u) == 0u` across every writable output buffer). Unaligned offsets or small counts fall back cleanly to a single side.
- **DVFS-aware calibration & quantization snap:** Per-shape-key EMA calibration warms both sides on call 0, ramps G16 clocks on call 1 ($\ge 0.65$ GPU share), probes warm GPU-alone on call 2, and uses exact quantization comparison (`(total - split) * frac >= total * (1 - frac)`) so 128B alignment never forces a split slower than 100% GPU or 100% CPU. Call 64 triggers periodic recalibration; `bm_gpu_xray_set_split` overrides the fraction under `ctx->cal_lock`.
- **Hybrid spin/sleep completion:** `wait_cb_spin` spins `yield` on `MTLSharedEvent` for up to `500 us` (eliminating wakeup overhead on sub-ms dispatches) and falls back to `[cb waitUntilCompleted]` on multi-ms kernels (cutting host CPU time by 10–100× on long GPU jobs).
- **Apple G16 FP32 parity & status contract:** Both CPU and GPU use `v >= FLT_MIN` (`1.17549435e-38f`) for positive-parameter checks (closing G16 FP32 subnormal flush-to-zero disparity), rescaled `hypot` norms before squaring, explicit `!isfinite` guards before `min`/`max`/`clamp` and on every primary and optional output buffer, and strict `BM_ERR_ARG > BM_ERR_NONFINITE > BM_ERR_RANGE` status priority across shared buffers, private buffers, and `info == NULL`.
- **Single-CB composability (`_encode`):** All six `_encode` functions validate arguments, device ownership, bounds, 32-bit offset wrap, pairwise overlaps, and pre-allocate private scratch via an `MTLSharedEvent`-gated scratch pool BEFORE opening `[cb computeCommandEncoder]`, never touching shared buffer contents on CPU so upstream GPU kernels can produce inputs in the same command buffer.

---

## 2. Analytical & Physical Verification (`tests/test_xray.m`)

`test_xray` (`116` CPU checks) and `test_xray hw` (`258` GPU/HETERO/AUTO checks, CTest `xray_hw`, label `hw`) verify:

- **Validation & priority:** Every descriptor bound, NULL/alignment/device/overlap rejection, subnormal `FLT_MIN` parity, `NONFINITE > RANGE` on descriptors, shared buffers, and 4-mode `MTLStorageModePrivate` buffers with `info == NULL` and `info != NULL`.
- **Pillar 1 (`sfac`):** Exact Friedel's law ($|F(-\mathbf{h})| = |F(\mathbf{h})|$ and $\phi(-\mathbf{h}) = -\phi(\mathbf{h})$ when $f'' = 0$ to $< 10^{-6}$), Bijvoet anomalous breaking when $f'' \ne 0$ in non-centrosymmetric crystals, BCC ($h+k+l$ odd), FCC (mixed parity), and diamond-cubic Si $(222)$ systematic absences ($< 10^{-6}$), centrosymmetric real phase ($\operatorname{Im} F = 0$), anisotropic Debye-Waller & triclinic metric pure-`double` parity ($< 10^{-5}$).
- **Pillar 2 (`debye`):** Exact diatomic dimer $I(Q) = 2 f^2 [1 + \sin(Qd)/(Qd)]$ ($< 10^{-6}$), zero-angle sum rule $I(0) = (\sum_i f_i(0))^2$, rigid-body SO(3) rotation + translation invariance ($< 10^{-6}$), regular tetrahedron & octahedron closed forms, $G(r)$ sine-transform peak localization at $r = d$, and pure-`double` parity ($< 10^{-5}$).
- **Pillar 3 (`rietveld`):** Normalized pseudo-Voigt area integral ($1.00000$ to $< 10^{-4}$), Bragg peak position $2\theta_k = 2\arcsin(\lambda / 2d_k)$ ($< 10^{-6}$), analytical vs pure-`double` central-FD Jacobian parity ($< 10^{-6}$), zero-noise Rietveld parameter recovery ($|p_{\text{fit}} - p_{\text{true}}| / |p_{\text{true}}| < 10^{-4}$, $R_{\text{wp}} < 10^{-4}$), and pure-`double` parity ($< 10^{-5}$).
- **Pillar 4 (`cdi3d`):** Parseval energy conservation ($< 10^{-5}$), ER monotonic non-increasing Fourier error ($E_F^{(k+1)} \le E_F^{(k)} + 10^{-6}$), ground-truth fixed-point invariance ($E_F = E_S = 0$ to $< 10^{-6}$), 3D phantom recovery ($E_F < 10^{-3}$), all FFT radix tiers (`4..128`), and pure-`double` parity ($< 10^{-5}$).
- **Pillar 5 (`bloch`):** Exact 2-beam Darwin-Howie-Whelan Pendellösung $|\psi_g(t)|^2 = \frac{1}{1+w^2}\sin^2(\frac{\pi t}{\xi_g}\sqrt{1+w^2})$ ($< 10^{-5}$), elastic unitary beam-current conservation $\sum_g |\psi_g(t)|^2 = 1$ ($< 10^{-5}$), zero-thickness identity, centrosymmetric rocking-curve symmetry, all 3 GPU tiers ($N = 19, 41, 57$), and pure-`double` parity ($< 10^{-5}$).
- **Pillar 6 (`saxs`):** Exact Rayleigh monodisperse sphere zeros at $\tan(qR) = qR$ ($< 10^{-6}$), Guinier low-$q$ law ($R_g^2 = \frac{3}{5}R^2$ sphere, $\frac{R^2}{2} + \frac{L^2}{12}$ cylinder to $< 10^{-4}$), Porod $q^4 P(q)$ envelope, Percus-Yevick compressibility sum rule $S_{\text{PY}}(0) = (1-\eta)^4 / (1+2\eta)^2$ ($< 10^{-6}$), dilute limit $S_{\text{PY}}(0) = 1$, all 4 shapes + Schultz/Log-Normal polydispersity pure-`double` parity ($< 10^{-5}$).
- **Hardware stress:** Single-CB chaining of all 6 `_encode` APIs at `off = 4` between `0xA5` canaries, pre-encoder atomicity, 10 concurrent command buffers, extreme HETERO splits (`0.01/0.50/0.99`), `off = 4` & `B = 1` fallback, 66-call `info == NULL` recalibration, and 4-thread shared-context GPU/HETERO/`_encode`/`set_split` TSan stress.

---

## 3. Benchmarks on Apple M4 Pro (`Mac16,7`)

Measured on Apple M4 Pro (`10 P + 4 E` cores, 20-core G16 GPU, 24 GiB LPDDR5X, macOS 27.2, Release build) via `bm vs <case> --cold --reps 3`. Every case races our engine against the fastest passing candidate across Apple `MPSGraph` (`ex1`/`ex0`/`l1`/`l0` with and without `MTLSharedEvent`), Accelerate (`vForce`/`vDSP`/`cblas`/`$NEWLAPACK` + 10-core GCD), and standalone zero-malloc 10-core GCD.

### Hold 1: Default Sizes (`24/24` Hot Wins, `23/24` Cold Wins, `100%` `check=pass`)

| Case | Size | Fastest Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Cold Ratio | Ours `relL2` |
|---|---|---|---:|---:|---:|---:|---:|
| `xray.hetero.sfac.f32` | `4096×256` | `ex0.ev` | `0.771` | **`0.311`** | **`2.48×`** | **`2.73×`** | `1.29e-06` |
| `xray.hetero.sfac.f32` | `8192×256` | `l0.ev` | `1.343` | **`0.359`** | **`3.74×`** | **`3.73×`** | `1.37e-06` |
| `xray.hetero.sfac.f32` | `8192×512` | `l0.ev` | `1.653` | **`0.973`** | **`1.70×`** | **`1.68×`** | `1.57e-06` |
| `xray.hetero.sfac.f32` | `16384×512` | `l1.ev` | `1.878` | **`1.127`** | **`1.67×`** | **`2.88×`** | `1.38e-06` |
| `xray.hetero.debye.f32` | `1024×128` | `ex0.ev` | `8.202` | **`5.364`** | **`1.53×`** | **`1.34×`** | `2.35e-07` |
| `xray.hetero.debye.f32` | `2048×128` | `ex0` | `28.370` | **`11.822`** | **`2.40×`** | **`3.02×`** | `3.75e-07` |
| `xray.hetero.debye.f32` | `2048×256` | `ex1` | `55.533` | **`20.522`** | **`2.71×`** | **`2.71×`** | `1.81e-07` |
| `xray.hetero.debye.f32` | `4096×256` | `l0.ev` | `250.065` | **`58.163`** | **`4.30×`** | **`4.31×`** | `1.64e-07` |
| `xray.hetero.rietveld.f32` | `64×1024×32` | `gcd10` | `13.720` | **`2.826`** | **`4.86×`** | **`4.67×`** | `1.63e-05` |
| `xray.hetero.rietveld.f32` | `128×1024×32` | `gcd10` | `25.132` | **`5.140`** | **`4.89×`** | **`4.80×`** | `1.62e-05` |
| `xray.hetero.rietveld.f32` | `128×2048×64` | `gcd10` | `96.091` | **`21.264`** | **`4.52×`** | **`5.21×`** | `1.78e-05` |
| `xray.hetero.rietveld.f32` | `256×2048×64` | `gcd10` | `200.116` | **`29.857`** | **`6.70×`** | **`8.50×`** | `1.82e-05` |
| `gpu.xray.cdi3d.f32` | `32×32×32×32` | `ex0.ev` | `1.032` | **`0.789`** | **`1.31×`** | `0.82×` | `1.95e-05` |
| `gpu.xray.cdi3d.f32` | `64×64×64×16` | `l1.ev` | `1.412` | **`1.015`** | **`1.39×`** | **`1.28×`** | `2.02e-06` |
| `gpu.xray.cdi3d.f32` | `64×64×64×32` | `l0.ev` | `2.451` | **`1.822`** | **`1.35×`** | **`1.39×`** | `2.55e-05` |
| `gpu.xray.cdi3d.f32` | `128×128×64×8` | `ex1.ev` | `3.812` | **`2.614`** | **`1.46×`** | **`1.70×`** | `4.74e-07` |
| `xray.hetero.bloch.f32` | `1024×25` | `gcd10` | `2.777` | **`1.535`** | **`1.81×`** | **`1.64×`** | `6.04e-06` |
| `xray.hetero.bloch.f32` | `2048×25` | `gcd10` | `5.003` | **`3.513`** | **`1.42×`** | **`3.71×`** | `5.96e-06` |
| `xray.hetero.bloch.f32` | `1024×49` | `gcd10` | `14.496` | **`7.407`** | **`1.96×`** | **`1.67×`** | `7.97e-06` |
| `xray.hetero.bloch.f32` | `2048×49` | `gcd10` | `28.734` | **`14.908`** | **`1.93×`** | **`2.06×`** | `8.01e-06` |
| `xray.hetero.saxs.f32` | `2048×128` | `ex0` | `0.976` | **`0.407`** | **`2.40×`** | **`2.48×`** | `6.41e-07` |
| `xray.hetero.saxs.f32` | `4096×128` | `ex1.ev` | `1.832` | **`0.487`** | **`3.76×`** | **`3.39×`** | `6.26e-07` |
| `xray.hetero.saxs.f32` | `4096×256` | `ex0.ev` | `2.363` | **`0.619`** | **`3.82×`** | **`3.84×`** | `6.07e-07` |
| `xray.hetero.saxs.f32` | `8192×256` | `l1.ev` | `5.016` | **`1.132`** | **`4.43×`** | **`4.80×`** | `5.55e-07` |

Against Apple `Accelerate` (`vForce` / `vDSP` / `$NEWLAPACK`), speedups are even larger: up to `23.9×` on `debye`, `21.7×` on `cdi3d`, `8.5×` on `rietveld` (and `22.7×` vs `MPSGraph`), `5.8×` on `saxs`, and `2.7×` on `bloch` (`cheevd_`).

### 20-Shape `seed=196` Non-Default Survey (`20/20` Wins, `20/20` `check=pass`)

Deterministic SplitMix64 (`seed=196`) survey of 20 odd, unaligned, and non-default rectangular shapes across all 6 cases (including Bloch Tier 3 `N = 61`):

| # | Case | Shape | Base | Base (ms) | Ours (ms) | Ratio | `relL2` |
|---:|---|---|---|---:|---:|---:|---:|
| 01 | `xray.hetero.sfac.f32` | `12363×538` | `ex0.ev` | `1.179` | **`0.533`** | **`2.21×`** | `1.47e-06` |
| 02 | `xray.hetero.sfac.f32` | `12335×443` | `l0.ev` | `2.174` | **`0.784`** | **`2.77×`** | `1.52e-06` |
| 03 | `xray.hetero.sfac.f32` | `4008×496` | `l0.ev` | `1.349` | **`0.658`** | **`2.05×`** | `1.29e-06` |
| 04 | `xray.hetero.sfac.f32` | `12947×624` | `ex0.ev` | `1.965` | **`0.579`** | **`3.39×`** | `1.51e-06` |
| 05 | `xray.hetero.debye.f32` | `2041×112` | `l1.ev` | `27.099` | **`10.563`** | **`2.57×`** | `4.03e-07` |
| 06 | `xray.hetero.debye.f32` | `1800×106` | `l1` | `15.259` | **`8.921`** | **`1.71×`** | `3.35e-07` |
| 07 | `xray.hetero.debye.f32` | `1899×189` | `ex1` | `40.104` | **`11.692`** | **`3.43×`** | `2.38e-07` |
| 08 | `xray.hetero.rietveld.f32` | `48×918×55` | `gcd10` | `30.364` | **`3.619`** | **`8.39×`** | `1.70e-05` |
| 09 | `xray.hetero.rietveld.f32` | `173×742×58` | `gcd10` | `82.530` | **`19.815`** | **`4.17×`** | `1.91e-05` |
| 10 | `xray.hetero.rietveld.f32` | `98×884×28` | `gcd10` | `36.624` | **`4.427`** | **`8.27×`** | `1.60e-05` |
| 11 | `gpu.xray.cdi3d.f32` | `64×64×32×12` | `l1.ev` | `1.533` | **`1.129`** | **`1.36×`** | `9.78e-07` |
| 12 | `gpu.xray.cdi3d.f32` | `64×32×32×16` | `ex0.ev` | `2.007` | **`1.616`** | **`1.24×`** | `4.15e-06` |
| 13 | `gpu.xray.cdi3d.f32` | `32×64×64×25` | `ex1.ev` | `2.866` | **`2.613`** | **`1.10×`** | `1.31e-05` |
| 14 | `xray.hetero.bloch.f32` | `1008×25` | `gcd10` | `8.524` | **`7.147`** | **`1.19×`** | `5.96e-06` |
| 15 | `xray.hetero.bloch.f32` | `661×40` | `gcd10` | `8.828` | **`6.959`** | **`1.27×`** | `8.84e-06` |
| 16 | `xray.hetero.bloch.f32` | `814×61` | `gcd10` | `48.677` | **`13.593`** | **`3.58×`** | `1.60e-05` |
| 17 | `xray.hetero.saxs.f32` | `5658×196` | `l1.ev` | `3.967` | **`1.141`** | **`3.48×`** | `6.03e-07` |
| 18 | `xray.hetero.saxs.f32` | `6122×80` | `ex0.ev` | `2.604` | **`2.496`** | **`1.04×`** | `6.30e-07` |
| 19 | `xray.hetero.saxs.f32` | `5199×249` | `l1.ev` | `3.844` | **`0.780`** | **`4.93×`** | `5.84e-07` |
| 20 | `xray.hetero.saxs.f32` | `5211×98` | `l0.ev` | `1.910` | **`1.217`** | **`1.57×`** | `5.96e-07` |

### `6 × 30s` Sustained Thermal Holds (`info == NULL`, Back-to-Back)

| Workload | Calls (30s) | Avg Latency (ms) | First 5s (/s) | Last 5s (/s) | Kept | `relL2` |
|---|---:|---:|---:|---:|---:|---:|
| `sfac 16384×512` (`HETERO`) | `69,072` | `0.434` | `2494.95` | `1975.07` | `0.792` | `1.16e-06` |
| `debye 2048×256` (`HETERO`) | `1,622` | `18.506` | `53.11` | `53.09` | `1.000` | `9.10e-08` |
| `rietveld 128×2048×64` (`HETERO`) | `2,621` | `11.449` | `87.01` | `87.30` | `1.003` | `5.14e-05` |
| `cdi3d 64×64×64×32` (`GPU`) | `14,844` | `2.021` | `497.36` | `481.51` | `0.968` | `2.10e-04` |
| `bloch 2048×49` (`HETERO`) | `1,264` | `23.737` | `38.88` | `40.00` | `1.029` | `6.84e-06` |
| `saxs 8192×256` (`HETERO`) | `18,502` | `1.621` | `806.11` | `669.10` | `0.830` | `4.30e-07` |

---

## 4. Quick Usage

### Pure C11 CPU API

```c
#include <baremetal/xray.h>

bm_xray_sfac_params p = bm_xray_sfac_params_default(n_refl, n_atoms, n_types, 5.431f);
bm_xray_info info;
bm_status st = bm_cpu_xray_sfac_f32(hkl, atoms, types, cm, NULL, NULL, f_out, &p, &info);
```

### Whole-Machine HETERO & Single-Command-Buffer GPU Chaining

```objc
bm_gpu_xray *ctx = NULL;
bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)queue,
                   BM_XRAY_HETERO, &ctx, msg, sizeof msg);

// Whole-machine concurrent GPU + 10-core NEON execution
bm_gpu_xray_debye_f32(ctx, atoms_b, types_b, cm_b, q_b, r_b,
                      iq_b, sq_b, gr_b, &debye_p, NULL);

// Zero-wait single-CB Metal encoding (private or shared buffers, off4-safe)
id<MTLCommandBuffer> cb = [queue commandBuffer];
bm_gpu_xray_cdi3d_f32_encode(ctx, (__bridge void *)cb,
                             amp_b, sup_b, rho_in_b, rho_out_b,
                             err_b, summary_b, &cdi_p);
[cb commit];
[cb waitUntilCompleted];
bm_gpu_xray_free(ctx);
```
