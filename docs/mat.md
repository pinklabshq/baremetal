# Computational Materials Science and Microstructure Physics Engine (`mat`)

`mat` is an Apple-compute-free C11, Objective-C, and Metal 3.1 computational materials science and microstructure physics engine targeting Apple Silicon unified memory. It executes across 10-core pure normal-mode ARM64 NEON CPU (`src/cpu_mat.c`), 20-core Metal GPU (`src/gpu_mat.m`, runtime-compiled compute MSL under `MTLMathModeSafe`), and whole-machine `BM_MAT_HETERO` concurrent execution.

`libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` — zero `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML` symbols — and emits zero SVE instructions outside isolated streaming blocks (`sme_streaming_only`).

---

## Materials Physics Pillars and Verification Proofs

### 1. Semi-Implicit Spectral Cahn-Hilliard Spinodal Decomposition
- **APIs:** `bm_cpu_mat_cahn_hilliard_f32`, `bm_gpu_mat_cahn_hilliard_f32`, `bm_gpu_mat_cahn_hilliard_f32_encode`
- **Physics:** Evolves 2D (`nz == 1`) or 3D (`nz >= 8`, power-of-two dimensions) periodic binary-alloy concentration fields $c(\mathbf{x}, t)$ laid out as `[batch, nz, ny, nx]` under the fourth-order Cahn-Hilliard PDE:
  $$\partial_t c = M \nabla^2\bigl(f'(c) - \kappa \nabla^2 c\bigr)$$
  with double-well bulk free energy $f(c) = \tfrac{W}{4} c^2(1 - c)^2$ (`BM_MAT_CH_ASYM_01`) or $f(c) = \tfrac{W}{4}(c^2 - 1)^2$ (`BM_MAT_CH_SYM_11`). Each timestep uses unconditionally energy-stable semi-implicit Eyre/Fourier spectral splitting:
  $$\hat{c}^{n+1}(\mathbf{k}) = \frac{\bigl(1 + \Delta t M s_{\mathrm{stab}} k^2\bigr)\hat{c}^n(\mathbf{k}) - \Delta t M k^2 \widehat{f'(c^n)}(\mathbf{k})}{1 + \Delta t M \bigl(\kappa k^4 + s_{\mathrm{stab}} k^2\bigr)}$$
  where the $\mathbf{k} = \mathbf{0}$ multiplier is identically $1$, preserving exact discrete mean concentration $\bar{c}^n = \bar{c}^0$ over arbitrary horizons.
- **Execution:** GPU fuses bulk chemical potential evaluation $f'(c)$ into the forward R2C row FFT (`k_ch_row_r2c`, Radix-8/16 Stockham with bank-conflict-free `swz16` SRAM indexing) and fuses column forward FFT + Eyre spectral update + column inverse FFT (`k_ch_col_eyre_2d`, or transposed coalesced `k_ch_col_eyre_contig` for $n_y \ge 1024$) across all $S$ steps inside a single `MTLCommandBuffer`. `BM_MAT_HETERO` splits batched fields (`batch >= 2`) concurrently between GPU and 10-core NEON CPU.
- **Verification:** Exact discrete mass conservation $|\bar{c}^S - \bar{c}^0| < 10^{-6}$, strict Lyapunov discrete Ginzburg-Landau free-energy monotonicity $F(c^{n+1}) \le F(c^n)$ across both potentials, analytical linear-stability dispersion growth factor $\omega(k) = M k^2(-f''(c_0) - \kappa k^2)$, 2D transposed ($1024 \times 1024$) and 3D ($16^3$) parity, and `1T == 10T == GPU == HETERO == AUTO` parity (`< 5e-5`).

### 2. Multi-Order-Parameter Allen-Cahn Grain Growth
- **APIs:** `bm_cpu_mat_allen_cahn_f32`, `bm_gpu_mat_allen_cahn_f32`, `bm_gpu_mat_allen_cahn_f32_encode`
- **Physics:** Evolves $P \le 64$ non-conserved crystal orientation order parameters $\eta_p(\mathbf{x}, t)$ laid out as `[n_orders, nz, ny, nx]` on a 2D or 3D periodic grid under coupled Allen-Cahn dynamics:
  $$\partial_t \eta_p = -L\left(-\kappa \nabla^2 \eta_p - \alpha \eta_p + \beta \eta_p^3 + 2\gamma \eta_p \sum_{q \ne p}\eta_q^2\right)$$
  over $S$ explicit periodic finite-difference steps inside a single `MTLCommandBuffer`.
- **Execution:** On 2D grids, GPU executes temporal-blocked threadgroup SRAM stencils: `k_ac_2d_tb4_p8` ($P \le 8$, advancing 4 timesteps per DRAM pass from a $24 \times 24$ halo tile to a $16 \times 16$ output core, cutting DRAM traffic by $2.46\times$ and achieving $193\text{ GB/s}$ effective streaming throughput) and `k_ac_2d_tb2_p16` ($P \le 16$, 2 timesteps per DRAM pass from $16 \times 16 \to 12 \times 12$), falling back to general 2D/3D `k_ac_step_gen` for $P > 16$ or $n_z > 1$. CPU fuses the $\sum_q \eta_q^2$ pass and order-parameter update in L1-resident NEON row strips.
- **Verification:** Analytical 2D shrinking-circle curvature law $R^2(t) = R_0^2 - 2 L \kappa t$ (constant area decay rate $-2\pi L \kappa$), stationary flat-interface equilibrium profile $\eta(x) = \tanh\!\bigl(x / \sqrt{2\kappa/\alpha}\bigr)$, and `1T == 10T == GPU == AUTO` parity (`< 2e-5`) across all three GPU kernel paths and 3D grids.

### 3. Single-CB FFT-Based Lippmann-Schwinger Elastic Homogenization
- **APIs:** `bm_cpu_mat_fft_homog_f32`, `bm_gpu_mat_fft_homog_f32`, `bm_gpu_mat_fft_homog_f32_encode`
- **Physics:** Solves periodic mechanical equilibrium $\nabla \cdot \boldsymbol{\sigma}(\mathbf{x}) = \mathbf{0}$ on a 2D plane-strain (3 symmetric components: $xx, yy, xy$) or 3D (6 components: $xx, yy, zz, yz, xz, xy$) heterogeneous isotropic composite with voxel Lamé moduli $(\lambda(\mathbf{x}), \mu(\mathbf{x}))$ and prescribed macroscopic strain $\bar{\boldsymbol{\varepsilon}}$ via the Lippmann-Schwinger Green's operator $\boldsymbol{\Gamma}^0$:
  $$\boldsymbol{\varepsilon} + \boldsymbol{\Gamma}^0 * \bigl(\boldsymbol{\sigma}(\boldsymbol{\varepsilon}) - \mathbb{C}^0 : \boldsymbol{\varepsilon}\bigr) = \bar{\boldsymbol{\varepsilon}}$$
  supporting both Moulinec-Suquet fixed-point iteration (`BM_MAT_HOMOG_BASIC`) and Zeman-Vondřejc preconditioned Conjugate-Gradient FFT (`BM_MAT_HOMOG_CG`, 1 forward + 1 inverse FFT per iteration with zero Nyquist-mode asymmetry via $k_a = 0$ at Nyquist). Setting $\lambda_0 = \mu_0 = 0$ automatically computes optimal midpoint reference moduli $\tfrac{1}{2}(\min + \max)$ on-device, even for `MTLStorageModePrivate` inputs.
- **Execution:** GPU fuses constitutive Hooke stress evaluation into the forward R2C row FFT (`k_hom_row_r2c`), fuses all three 2D column FFTs and $-\boldsymbol{\Gamma}^0$ spectral projection into a single 24 KiB SRAM dispatch (`k_hom_col_gamma_2d` for $n_y \le 1024$), and computes all CG Frobenius inner products, scalars $(\alpha, \beta, \rho)$, and homogenized macroscopic stress $\bar{\boldsymbol{\sigma}}$ on-device inside one `MTLCommandBuffer`.
- **Verification:** Exact recovery (`< 1e-5`) of analytical Reuss (series) and Voigt (parallel) laminate closed-form effective moduli, strict Voigt-Reuss bounds on arbitrary 2-phase composites, Fourier equilibrium residual $\|\mathbf{k}\cdot\hat{\boldsymbol{\sigma}}\|_2 / \|\hat{\boldsymbol{\sigma}}\|_2 < 10^{-4}$ with monotone CG convergence, 2D transposed ($1024 \times 1024$) and 3D ($16^3$) parity, and cross-mode parity (`< 2e-4`).

### 4. Batched Rate-Dependent Crystal Plasticity (`FCC` / `BCC`, Taylor-Voce & $\mathrm{SO}(3)$)
- **APIs:** `bm_cpu_mat_crystal_plast_f32`, `bm_gpu_mat_crystal_plast_f32`, `bm_gpu_mat_crystal_plast_f32_encode`
- **Physics:** Integrates $B$ independent `FCC` ($\{111\}\langle 110\rangle$) or `BCC` ($\{110\}\langle 111\rangle$) crystal grains over $S$ sub-steps from orientation matrices $R_b \in \mathrm{SO}(3)$, 12 positive slip-system critical resolved shear stresses $g_b^\alpha$, optional initial Cauchy stress $\boldsymbol{\sigma}_b^0$, and constant or per-substep (`BM_MAT_CP_VEL_GRAD_PER_STEP`) velocity gradient $L_b$:
  - Corotational elastic trial stress in crystal axes ($\mathbf{D}_c = \operatorname{sym}(R^T L R)$, $\mathbf{W}_c = \operatorname{skew}(R^T L R)$).
  - Power-law viscoplastic slip $\dot{\gamma}^\alpha = \dot{\gamma}_0 |\tau^\alpha / g^\alpha|^{1/m} \operatorname{sgn}(\tau^\alpha)$ clamped by `max_slip_inc`.
  - Taylor-Voce latent hardening $\dot{g}^\alpha = \sum_\beta q_{\alpha\beta} h_0 |1 - g^\beta / g_{\mathrm{sat}}|^a \operatorname{sgn}(1 - g^\beta / g_{\mathrm{sat}}) |\dot{\gamma}^\beta|$.
  - Exact Rodrigues $\mathrm{SO}(3)$ lattice rotation update $R^{n+1} = R^n \exp(\Delta t \mathbf{W}_c - \mathbf{W}^p)$.
- **Execution:** CPU integrates 4 grains simultaneously in pure normal-mode ARM64 NEON registers with `< 1 ULP` minimax `neon_logf4`/`neon_expf4` and `neon_sinf4`. GPU assigns 1 thread per grain in register-resident `k_cp_step` with inline `k_cp_val` validation; `BM_MAT_HETERO` splits grains on 128-byte-disjoint boundaries (multiples of 32 grains) with concurrent GPU/CPU validation and execution.
- **Verification:** Analytical uniaxial single-slip Schmid factor law (`< 1e-5`), exact plastic incompressibility $|\operatorname{tr}(D^p)| < 10^{-5}$, exact $\mathrm{SO}(3)$ orthogonality $\|R^T R - I\|_F < 10^{-5}$ and $\det(R) = +1$, pure-`double` parity (`< 1e-5`) across both `FCC` and `BCC`, and `1T == 10T == GPU == HETERO == AUTO` parity.

### 5. Embedded-Atom Method (`EAM`) Many-Body Metallic Potentials
- **APIs:** `bm_cpu_mat_eam_f32`, `bm_gpu_mat_eam_f32`, `bm_gpu_mat_eam_f32_encode`
- **Physics:** Evaluates exact 2-pass periodic 3D many-body EAM energy, analytic forces, and virial stress tensor on $N$ atoms from uniform-grid tabulated knot arrays $\phi(r)$, $f(r)$, and $F(\rho)$ interpolated as exact $C^1$ cubic Hermite splines:
  $$E = \sum_i F(\rho_i) + \frac{1}{2}\sum_{i \ne j}\phi(r_{ij}), \qquad \rho_i = \sum_{j \ne i} f(r_{ij}), \qquad \mathbf{F}_i = -\nabla_i E$$
  $$W_{\alpha\beta} = \frac{1}{2}\sum_{i \ne j} r_{ij,\alpha} F_{ij,\beta}$$
  under minimum-image periodic boundaries ($2 r_c \le \min(L_x, L_y, L_z)$).
- **Execution:** Both CPU and GPU construct exact $O(N)$ periodic spatial cell lists ($n_x, n_y, n_z \le 64$) and traverse contiguous 3-cell X strips per $(y, z)$ neighbor plane, storing $F'(\rho_s)$ directly in the `.w` channel of sorted `float4` positions `spos[s]`. Single-CB GPU (`eam_encode_full_gpu`) compiles splines, counts/scans/scatters atoms into cells, computes Pass 1 density, computes Pass 2 forces/energies + simdgroup-32 virial reduction (`threadExecutionWidth == 32` guarded), and reduces the final virial tensor without host syncs.
- **Verification:** `< 1e-5` parity vs pure-`double` $O(N^2)$ direct summation on energy, forces, and virial tensor; exact Newton's third law $\|\sum_i \mathbf{F}_i\|_\infty < 10^{-4}$; central finite-difference force verification `< 1e-4`; exact virial dilation theorem $\operatorname{tr}(W) = -\mathrm{d}E / \mathrm{d}\varepsilon$ (`< 2e-4`); and cross-mode parity (`< 2e-5`).

### 6. Isotropic Debye Scattering Powder X-Ray Diffraction (`XRD`)
- **APIs:** `bm_cpu_mat_debye_xrd_f32`, `bm_gpu_mat_debye_xrd_f32`, `bm_gpu_mat_debye_xrd_f32_encode`
- **Physics:** Computes isotropic powder diffraction intensity across $Q$ scattering wavevectors $q \ge 0$ and $S \le 16$ atomic species with form factors $f_s(q)$:
  $$I(q) = \sum_{i=1}^N f_{s_i}(q)^2 + 2 \sum_{1 \le i < j \le N} f_{s_i}(q) f_{s_j}(q) \operatorname{sinc}(q r_{ij})$$
  via either exact direct pairwise $\operatorname{sinc}$ summation (`BM_MAT_XRD_DIRECT`) or exact 64-bit integer CIC linear-interpolated pair-distance histograms ($w_{\mathrm{scale}} = 64$) followed by Fourier $\operatorname{sinc}$ transformation (`BM_MAT_XRD_HIST`).
- **Execution:** For `BM_MAT_XRD_HIST`, GPU pairs symmetric top/bottom 32-row strips across threadgroups for balanced triangular work, accumulates 64-bit-overflow-safe integer weights in threadgroup SRAM (`k_xrd_hist_sram` when $n_{\mathrm{pairs}}(n_{\mathrm{bins}}+1) \le 7680$, with global fallback `k_xrd_hist_global` for larger histograms), and performs compensated double-float $\operatorname{sinc}$ summation in `k_xrd_hist_ft`. CPU vectorizes multi-species pairwise distances with 4-wide NEON `vld3q_f32` + `vsqrtq_f32`, and `BM_MAT_HETERO` partitions the upper triangle by exact equal-pair row split into disjoint GPU and CPU histograms.
- **Verification:** Exact `< 1e-5` parity vs pure-`double` multi-species pairwise reference, exact forward-scattering limit $I(0) = (\sum_i f_{s_i}(0))^2$, sharp recovery of analytical `FCC` Cu `(111)`, `(200)`, `(220)`, and `(311)` Bragg peaks at $q_{hkl} = (2\pi / a)\sqrt{h^2 + k^2 + l^2}$, SRAM and global (`n_bins = 8192`) histogram parity, and cross-mode parity (`< 3e-5`).

---

## API Contracts, Safety, and `BM_MAT_HETERO`

- **Modes:** `BM_MAT_AUTO`, `BM_MAT_CPU`, `BM_MAT_GPU`, `BM_MAT_HETERO`.
- **`MTLStorageModePrivate` matrix:** `BM_MAT_CPU` and `BM_MAT_HETERO` reject private buffers with `BM_ERR_ARG`; `BM_MAT_GPU`, `BM_MAT_AUTO`, and all composable `*_encode` entry points accept both shared and private buffers and evaluate validation and optional summaries on-device.
- **Buffer bounds and aliasing:** All required and active optional Metal buffers are verified for non-nil, device ownership (`buf.device == ctx->dev`, `cb.device == ctx->dev`), 4-byte offset alignment, non-overlapping input/output byte ranges, and 32-bit offset wraparound before dispatching to CPU or GPU.
- **Status priority:** Structural/descriptor contract violations return `BM_ERR_ARG`; numeric validation strictly enforces `BM_ERR_NONFINITE > BM_ERR_RANGE` across descriptors, shared buffers, and private buffers, regardless of whether `info` is `NULL`.
- **Composable `_encode` atomicity:** Every `*_encode` entry point validates inputs, borrows a scratch slot synchronized by `MTLSharedEvent` (zero `addCompletedHandler`), ensures every scratch buffer within `UINT32_MAX` per-buffer and `4 GiB` total caps, and opens `[cb computeCommandEncoder]` only after all checks pass. Optional 16-byte `summary_buf` writes `{rms, peak, primary_metric, status_code}` (`0.0f` = `BM_OK`, `1.0f` = `BM_ERR_NONFINITE`, `2.0f` = `BM_ERR_RANGE`).
- **Adaptive `BM_MAT_HETERO`:** Splits independent output slices on 128-byte cache-line-disjoint boundaries (falling back cleanly when no aligned split exists). Shape-keyed warm calibration probes split execution on calls `1..2`, GPU-alone on call `3`, and split comparison on call `4` so overhead-sensitive workloads automatically select the fastest execution path while maintaining periodic 64-call recalibration and explicit `bm_gpu_mat_set_split(ctx, frac)` override (`0.0f` restores adaptive mode).

---

## Apple M4 Pro Benchmarks

Measured on Apple M4 Pro (`Mac16,7`, 10 P + 4 E cores, 20-core G16 GPU, 24 GiB unified memory, macOS 27.2) via:

```sh
./build/bm vs \
  gpu.mat.cahn_hilliard.f32 \
  gpu.mat.allen_cahn.f32 \
  gpu.mat.fft_homog.f32 \
  mat.hetero.crystal_plast.f32 \
  mat.hetero.eam.f32 \
  mat.hetero.debye_xrd.f32 \
  --cold --reps 3
```

Every baseline selects the fastest verified candidate among independent zero-malloc 10-core GCD, Apple Accelerate (`vDSP` 2D FFT, `vForce`, `cblas_sgemm`), and Apple `MPSGraph` (`ex1`/`ex0`/`l1`/`l0`, with and without `MTLSharedEvent` spin). All 24 shapes (48 hot + cold measurements) passed accuracy verification (`check=pass`), and all 12 `--corrupt ours/base` checks exited with status `1`.

| Benchmark | Shape | Fastest Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Cold Speedup |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `gpu.mat.cahn_hilliard.f32` | `256x256x32` | `MPSGraph (ex1.ev)` | 5.333 | 0.956 | **5.58×** | **4.19×** |
| `gpu.mat.cahn_hilliard.f32` | `512x512x32` | `MPSGraph (l0.ev)` | 4.861 | 1.784 | **2.73×** | **2.71×** |
| `gpu.mat.cahn_hilliard.f32` | `1024x1024x16` | `MPSGraph (l1.ev)` | 4.872 | 2.861 | **1.70×** | **1.76×** |
| `gpu.mat.cahn_hilliard.f32` | `2048x2048x8` | `MPSGraph (ex0.ev)` | 10.921 | 7.527 | **1.45×** | **1.47×** |
| `gpu.mat.allen_cahn.f32` | `256x256x8x32` | `MPSGraph (l0.ev)` | 7.623 | 0.802 | **9.50×** | **3.98×** |
| `gpu.mat.allen_cahn.f32` | `512x512x8x32` | `MPSGraph (ex0.ev)` | 9.001 | 2.802 | **3.21×** | **3.32×** |
| `gpu.mat.allen_cahn.f32` | `1024x1024x8x16` | `MPSGraph (ex1)` | 22.801 | 5.554 | **4.11×** | **3.99×** |
| `gpu.mat.allen_cahn.f32` | `1024x1024x16x8` | `MPSGraph (l0)` | 22.852 | 5.850 | **3.91×** | **3.98×** |
| `gpu.mat.fft_homog.f32` | `256x256x16` | `MPSGraph (l0.ev)` | 4.691 | 1.914 | **2.45×** | **2.33×** |
| `gpu.mat.fft_homog.f32` | `512x512x16` | `MPSGraph (l1.ev)` | 9.020 | 5.008 | **1.80×** | **1.86×** |
| `gpu.mat.fft_homog.f32` | `1024x1024x12` | `MPSGraph (l0.ev)` | 31.873 | 19.014 | **1.68×** | **1.69×** |
| `gpu.mat.fft_homog.f32` | `2048x2048x8` | `MPSGraph (ex1)` | 104.590 | 52.932 | **1.98×** | **1.98×** |
| `mat.hetero.crystal_plast.f32` | `16384x32` | `vforce` | 4.730 | 0.540 | **8.77×** | **5.40×** |
| `mat.hetero.crystal_plast.f32` | `32768x32` | `vforce` | 14.390 | 1.803 | **7.98×** | **16.90×** |
| `mat.hetero.crystal_plast.f32` | `65536x32` | `vforce` | 24.089 | 0.881 | **27.34×** | **14.13×** |
| `mat.hetero.crystal_plast.f32` | `131072x32` | `gcd10` / `vforce` | 81.032 | 2.656 | **30.51×** | **22.00×** |
| `mat.hetero.eam.f32` | `16384` | `gcd10` | 5.096 | 0.513 | **9.94×** | **6.09×** |
| `mat.hetero.eam.f32` | `32768` | `gcd10` | 9.046 | 0.959 | **9.44×** | **10.27×** |
| `mat.hetero.eam.f32` | `65536` | `gcd10` | 20.625 | 1.032 | **19.99×** | **15.17×** |
| `mat.hetero.eam.f32` | `131072` | `gcd10` | 34.220 | 1.779 | **19.24×** | **18.73×** |
| `mat.hetero.debye_xrd.f32` | `4096x512` | `blas+vf` | 2.229 | 0.396 | **5.62×** | **5.06×** |
| `mat.hetero.debye_xrd.f32` | `8192x512` | `blas+vf` | 8.426 | 2.684 | **3.14×** | **7.25×** |
| `mat.hetero.debye_xrd.f32` | `16384x512` | `gcd10` / `blas+vf` | 31.570 | 2.498 | **12.64×** | **8.89×** |
| `mat.hetero.debye_xrd.f32` | `32768x512` | `gcd10` / `blas+vf` | 94.024 | 8.981 | **10.47×** | **9.54×** |

### Performance Notes
- **Temporal-blocked Allen-Cahn:** `k_ac_2d_tb4_p8` reaches **193.6 GB/s** (`84.5%` of the `229 GB/s` streaming reference) on `1024x1024x8x16` by retiring 4 explicit timesteps per DRAM read/write pass through threadgroup SRAM.
- **Single-CB fused spectral solvers:** Fusing $f'(c)$ and constitutive Hooke evaluations directly into the R2C row FFT and fusing column forward FFT + spectral operator + column inverse FFT eliminates intermediate global memory passes across all $S$ steps, beating Apple `MPSGraph` 2D FFT at every tested resolution from $256^2$ to $2048^2$ (`1.45×`–`5.58×` on Cahn-Hilliard, `1.68×`–`2.45×` on CG-FFT homogenization).
- **Non-default shape generality:** A 20-shape non-default survey (prime/odd grids, rectangular FFTs, non-multiple-of-32 grain/atom/wavevector counts) passed `20/20` with speedups spanning `1.50×` to `18.78×`.
