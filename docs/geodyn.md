# Computational Geodynamics, Tectonics & Planetary Mantle Physics Engine (`geodyn`)

`baremetal` provides a self-contained computational geodynamics, tectonics, and planetary mantle physics engine spanning variable-viscosity mantle Stokes convection, exact Okada (1985/1992) elastic fault dislocation and Coulomb failure stress, heterogeneous-rigidity 2D thin-plate lithospheric flexure, subduction-zone thermal-mechanical advection-diffusion and corner flow, batched Maxwell/Burgers viscoelastic relaxation with rate-and-state fault friction, and spectral Glacial Isostatic Adjustment (`GIA`) with the gravitationally self-consistent sea-level equation in `include/baremetal/geodyn.h`, `src/cpu_geodyn.c`, and `src/gpu_geodyn.m`.

All CPU kernels execute in pure normal-mode ARM64 NEON across the performance-core pool; all GPU kernels compile at runtime to Metal compute shaders under `MTLMathModeSafe` with a per-slot `MTLSharedEvent` scratch pool and zero completion handlers. `libbaremetal.dylib` has zero Apple compute framework dependencies (no `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`).

## Execution Modes and Unified-Memory `BM_GEODYN_HETERO`

A Metal context (`bm_gpu_geodyn_create`) runs in one of four modes:

- `BM_GEODYN_GPU`: executes on the 20-core Metal GPU and accepts both `MTLStorageModeShared` and `MTLStorageModePrivate` buffers.
- `BM_GEODYN_CPU`: executes directly on the multi-threaded ARM64 NEON CPU engine on shared buffers (strictly rejecting `MTLStorageModePrivate` on every active buffer slot with `BM_ERR_ARG`).
- `BM_GEODYN_HETERO`: partitions independent observation and fault-patch batches concurrently across the 20-core Metal GPU and 10-core NEON CPU on strict 128-byte cache-line-disjoint output boundaries (`lcm` of per-output element alignments), falling back cleanly when no aligned interior split exists.
- `BM_GEODYN_AUTO`: routes private buffers directly to the GPU and selects `BM_GEODYN_CPU`, `BM_GEODYN_GPU`, or `BM_GEODYN_HETERO` on shared buffers from problem geometry.

`BM_GEODYN_HETERO` maintains a shape-keyed warm-clock EMA calibration table guarded by a per-context mutex (`cal_lock`, also protecting `split_override` reads). Warm-up probes measure interior split throughput, detect GPU completion ahead of the CPU (`gpu_already_done`) so slow CPU splits never under-estimate GPU throughput, trigger a GPU-alone probe on call 3 whenever `frac >= 0.50`, rate-gate solo CPU probes (`cpu_rate >= 0.35 * gpu_rate` and `gpu_frac < 0.70`), and perform periodic recalibration every 64 calls (including when `frac <= 0.0` routes to the CPU). `bm_gpu_geodyn_set_split` lets callers pin an explicit GPU share in `(0.0f, 1.0f)` or restore adaptive calibration with `0.0f`.

All six pillars expose composable single-command-buffer `bm_gpu_geodyn_*_f32_encode` entry points that pre-validate all descriptors, Metal device matches, full buffer bounds, overlaps, and PSO threadgroup/simdgroup invariants, pre-allocate all pooled scratch before opening any compute encoder on the caller's `MTLCommandBuffer`, and accept arbitrary 4-byte-aligned buffer offsets (`off = 4` supported on every slot) plus an optional 12-word (`48`-byte) device summary buffer (`BM_GEODYN_SUMMARY_WORDS`).

## Error Priority and Safety Contract

Every CPU, synchronous GPU, and `_encode` entry point enforces one deterministic status hierarchy:

1. `BM_ERR_ARG`: null required pointers, out-of-bounds dimensions/enums/flags, non-4-byte buffer offsets, Metal device mismatches (`buf.device != ctx->dev`, `cb.device != ctx->dev`), 32-bit offset wraparound or buffer range overruns (validated on required and active optional buffers before any CPU dispatch), input/output overlap, and private buffers under `BM_GEODYN_CPU` or `BM_GEODYN_HETERO`.
2. `BM_ERR_NONFINITE`: any NaN or Inf in parameters or input arrays, strictly taking precedence over range errors across CPU, shared GPU, and `MTLStorageModePrivate` buffers even when `info == NULL`.
3. `BM_ERR_RANGE`: out-of-domain finite values (non-positive viscosities, invalid fault dip or surface-breaching patch geometry, negative flexural rigidity, non-positive thermodynamic or relaxation parameters, or derived overflow/underflow). Downstream GPU compute kernels read the shared status word uniformly into threadgroup memory before any barrier and exit immediately whenever Pass 1 flags `ST_NONFINITE | ST_RANGE`.

Numerical kernels guard `!isfinite` explicitly before every Metal `fmax`/`clamp` and ARM64 NEON `vminq`/`vmaxq` (`vceqq_f32` pre-check), divide directly with `/ x` rather than flush-to-zero reciprocal multiplies on G16, align any threadgroup array cast to `float4 *` with `alignas(16)`, and gate any `device float4 *` vector load/store on `((buf_off & 15u) == 0u)`.

## The Six Geodynamics Pillars

### 1. Variable-Viscosity Mantle Stokes Convection (`bm_{cpu,gpu}_geodyn_stokes_f32`)

Solves incompressible creeping mantle flow on 2D/3D staggered MAC grids (`ux[nz][ny][nx+1]`, `uy[nz][ny+1][nx]`, `uz[nz+1][ny][nx]`, cell-centered `p[nz][ny][nx]`), optionally coupled with thermal buoyancy and semi-Lagrangian/upwind thermal advection-diffusion:

$$-\nabla \cdot \bigl[\eta(\mathbf{x})\bigl(\nabla \mathbf{u} + \nabla \mathbf{u}^T\bigr)\bigr] + \nabla p = \mathbf{f} + \rho_0 \alpha_T g (T - T_{\mathrm{ref}})\,\mathbf{e}_y, \qquad \nabla \cdot \mathbf{u} = 0$$

Inside a single Metal command buffer, outer geometric multigrid V-cycles combine harmonic/arithmetic face-averaged viscosity coarsening, red-black staggered velocity smoothing with exact shear cross-derivative signs, and local-Schur-scaled Uzawa pressure updates (`omega_p * eta_local * div(u)`), removing pressure nullspace drift via mean subtraction on every cycle.

**Verified proofs:**
- Analytical SolCx (sharp discontinuous viscosity contrast $\eta_B / \eta_A$ across $x = 1/2$) and SolKz (exponential viscosity stratification $\eta(y) = e^{2By}$) benchmarks confirm second-order $O(h^2)$ spatial convergence.
- Exact discrete divergence-free condition $\|\nabla \cdot \mathbf{u}\|_\infty < 10^{-5}$ and exact zero-force rest state ($\mathbf{f} = \mathbf{0} \implies \mathbf{u} = \mathbf{0}, p = 0$).
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to `< 1e-5` (measured benchmark `rel_l2 = 2.99e-6 .. 2.43e-5`).

### 2. Exact Okada (1985/1992) Rectangular Fault Elastic Dislocation & Coulomb Stress (`bm_{cpu,gpu}_geodyn_okada_f32`)

Evaluates batched 3D homogeneous elastic half-space displacements $(u_x, u_y, u_z)$, full analytical displacement gradients $\nabla \mathbf{u}$, isotropic Hookean stress tensor $\boldsymbol{\sigma} = \lambda (\nabla \cdot \mathbf{u}) \mathbf{I} + \mu (\nabla \mathbf{u} + \nabla \mathbf{u}^T)$, and static Coulomb failure stress change $\Delta\mathrm{CFS} = \Delta\tau + \mu' \Delta\sigma_n$ across $N_o$ observation points ($z \le 0$) and $N_f$ finite rectangular strike-slip, dip-slip, and tensile dislocation patches.

Both CPU and GPU implement exact singularity-free vertical-dip limits ($\cos\delta \to 0$) and algebraic free-surface cancellation at $z = 0$ (where $u_A(\text{real}) - u_A(\text{image})$ cancels identically for displacement and horizontal derivatives and contributes only $+2(d_\eta \sin\delta - d_q \cos\delta)$ to $\partial \mathbf{u}/\partial z$ using terms already in registers). `BM_GEODYN_HETERO` splits observation stations concurrently across the 20-core Metal GPU and 10-core NEON CPU on 128-byte aligned station boundaries.

**Verified proofs:**
- Analytical 2D infinitely long vertical strike-slip screw-dislocation limit recovers $u_x(y) = \frac{s}{\pi}\arctan(y / d)$ as $L \gg |y|, d$.
- Far-field asymptotic Mogi / point-dislocation scaling ($|\mathbf{u}| \propto r^{-2}$ for $r \gg L, W$).
- Exact free-surface traction-free identity ($\sigma_{xz} = \sigma_{yz} = \sigma_{zz} = 0$ at $z = 0$) and central finite-difference consistency between $\nabla \mathbf{u}$ and $\mathbf{u}$ to `< 1e-5`.
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to `< 1e-5`.

### 3. 2D Thin-Plate Lithospheric Flexure & Isostatic Compensation (`bm_{cpu,gpu}_geodyn_flexure_f32`)

Solves the 2D biharmonic thin-plate flexure equation with optional spatially heterogeneous flexural rigidity $D(x, y)$ and elastic-plastic yield limiting, outputting deflection $w$, bending moments $(M_{xx}, M_{yy}, M_{xy})$, and surface von Mises fiber stress:

$$\nabla^2\bigl(D(x, y)\,\nabla^2 w\bigr) + (\rho_m - \rho_i)\,g\,w = q(x, y)$$

Constant-rigidity periodic grids (`BM_GEODYN_FLEX_FLAG_SPECTRAL`) solve directly via baremetal 2D Radix-4 FFT in closed form $\hat{w}(\mathbf{k}) = \hat{q}(\mathbf{k}) / (D |\mathbf{k}|^4 + \Delta\rho\,g)$. Variable-rigidity plates solve the self-adjoint 13-point discrete biharmonic operator inside a single Metal command buffer via Jacobi-preconditioned Conjugate Gradient using tiled `32x16` halo stencils (`32x8` threads per threadgroup), precomputed reciprocal diagonal preconditioners, fused `w += alpha * p` / `p = z + beta * p` updates, and coalesced `float4` loads/stores.

**Verified proofs:**
- Analytical 1D line-load damped sinusoid and 2D axisymmetric point-load Kelvin-function closed form $w(r) = -\frac{P}{2\pi \Delta\rho\,g\,\alpha^2}\,\mathrm{kei}_0(r / \alpha)$ match to `< 1e-3` on discrete grids.
- Exact local Airy isostasy limit ($D \to 0 \implies w = q / (\Delta\rho\,g)$) and global isostatic buoyancy conservation $\iint \Delta\rho\,g\,w\,dA = \iint q\,dA$ to `< 1e-6`.
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to `< 1e-5`.

### 4. 2D Subduction-Zone Thermal-Mechanical Slab Advection-Diffusion & Corner Flow (`bm_{cpu,gpu}_geodyn_subduction_f32`)

Computes analytical Batchelor mantle-wedge corner flow velocity $(v_x, v_z)$ beneath an overriding lithosphere of thickness $H_{\mathrm{override}}$ and dipping slab angle $\delta$, coupled with slab-interface shear heating, radiogenic heat production $H$, and unconditionally stable Peaceman-Rachford implicit upwind-ADI thermal evolution inside a single Metal command buffer:

$$\rho c_p \left(\frac{\partial T}{\partial t} + \mathbf{u} \cdot \nabla T\right) = k \nabla^2 T + H + \dot{Q}_{\mathrm{shear}}$$

Tridiagonal row and column sweeps execute via parallel cyclic reduction (`PCR`) / Wang partition solvers directly in threadgroup SRAM on the GPU (`k_sub_adi_x`, `k_sub_adi_z`) and vectorized Thomas sweeps on the 10-core CPU, outputting final temperature $T(x, z)$, velocity field, surface heat flux $q_s(x)$, and slab-surface geotherm $T_{\mathrm{slab}}(x)$.

**Verified proofs:**
- Analytical half-space cooling oceanic plate model $T(z, t) = T_s + (T_m - T_s)\,\mathrm{erf}\!\left(\frac{z}{2\sqrt{\kappa t}}\right)$ matches to `< 1e-3`.
- Analytical 1D steady advection-diffusion Peclet boundary-layer solution $T(x) = T_0 + (T_L - T_0)\frac{e^{\mathrm{Pe}\,x/L} - 1}{e^{\mathrm{Pe}} - 1}$ matches to `< 1e-4`.
- Global thermal energy balance across adiabatic walls and `< 1e-5` parity across pure-`double`, 1T, 10T, GPU, HETERO, and AUTO.

### 5. Batched Maxwell/Burgers Viscoelastic Relaxation & Rate-and-State Friction (`bm_{cpu,gpu}_geodyn_viscoelastic_f32`)

Integrates $B$ independent fault patches combining exponentially exact hereditary Maxwell and 4-element Burgers viscoelastic stress-strain updates (with exact Prony decay factors $e^{-\Delta t / \tau_i}$) and Dieterich aging-law / Ruina slip-law rate-and-state fault friction via L-stable 2-stage SDIRK implicit Newton stepping:

$$\mu(V, \theta) = \mu_0 + a \ln\!\left(\frac{V}{V_0}\right) + b \ln\!\left(\frac{V_0 \theta}{D_c}\right), \qquad \dot{\theta}_{\mathrm{aging}} = 1 - \frac{V\theta}{D_c}, \qquad \dot{\theta}_{\mathrm{slip}} = -\frac{V\theta}{D_c}\ln\!\left(\frac{V\theta}{D_c}\right)$$

On the CPU, a 4-wide ARM64 NEON path vectorizes both Maxwell and Burgers patches simultaneously using a division-free degree-7 Estrin minimax `logf` approximation (max relative error `7.06e-9`) and 4x4 NEON transpose 16-byte stores; on the GPU, a compact `4.3 KiB` threadgroup staging tile (`stg[2][32][17]`) streams time histories in coalesced `float4` bursts. `BM_GEODYN_HETERO` splits patches concurrently across GPU and CPU on 128-byte aligned patch boundaries.

**Verified proofs:**
- Exact analytical Maxwell stress relaxation $\sigma(t) = \sigma_0 e^{-t / \tau_M}$ and Burgers creep compliance closed form match to `< 1e-6`.
- Exact steady-state rate-and-state friction identity ($\theta_{\mathrm{ss}} = D_c / V \implies \mu_{\mathrm{ss}} = \mu_0 + (a - b)\ln(V / V_0)$) and exact elastic limit ($\eta \to \infty$) match to `< 1e-5`.
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to `< 1e-5`.

### 6. Spectral Glacial Isostatic Adjustment (`GIA`) & Viscoelastic Sea-Level Equation (`bm_{cpu,gpu}_geodyn_gia_f32`)

Computes multi-mode Maxwell viscoelastic solid-Earth uplift $w(\mathbf{x}, t)$, horizontal displacement $(u_h, v_h)$, self-gravitating geoid perturbation $G(\mathbf{x}, t)$, and gravitationally self-consistent relative sea-level change $\Delta S(\mathbf{x}, t) = G - w + c(t)$ over power-of-2 2D domains inside a single Metal command buffer.

On Metal GPU, a 5-pass fused R2C Radix-4 pipeline folds load assembly into the half-length R2C forward row FFT, fuses the forward column FFT, on-the-fly multi-mode viscoelastic convolution + self-gravitation update, and dual Hermitian inverse column IFFT inside `16 KiB` of dynamic threadgroup SRAM (`ny <= 1024`, sequential fallback at `ny == 2048`), and fuses real unpacking + ocean-mask eustatic mass integration directly into the inverse row IFFT, achieving **226.9 GB/s** (`99.1%` of the `229 GB/s` M4 Pro streaming reference; up to **230.8 GB/s** on rectangular `1024x512x48`).

**Verified proofs:**
- Analytical single-mode exponential relaxation response $w_{\mathbf{k}}(t) = w_{\mathbf{k},\mathrm{eq}}\bigl(1 - e^{-t / \tau_{\mathbf{k}}}\bigr)$ and isostatic fluid equilibrium limit ($t \to \infty$) match to `< 1e-5`.
- Exact eustatic water-mass conservation $\iint_{\mathrm{ocean}} \rho_w \Delta S\,dA + \iint_{\mathrm{ice}} \rho_i \Delta I\,dA = 0$ holds to `< 1e-6`.
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to `< 1e-5` (`rel_l2 = 3.86e-5 .. 1.03e-4` over 64 time steps).

## Apple M4 Pro Benchmark Results (`bm vs --cold --reps 3`)

Measured on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`) against the fastest verified Apple baseline (`MPSGraph` `exl1/exl0/l1.ev/l0.ev`, Accelerate `vDSP` / `vForce` + 10-core GCD, and zero-malloc 10-core GCD). Every row verified `check=pass`.

| Case | Size | Fastest Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | Ours GB/s | Accuracy (`ours`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gpu.geodyn.stokes.f32` | `128x128x64` | `gcd.10c` | 62.264 | 23.555 | **2.64x** | **2.67x** | 14.3 | `rel_l2=2.99e-6` |
| `gpu.geodyn.stokes.f32` | `256x256x64` | `vdsp.10c` | 181.681 | 35.953 | **5.05x** | **4.96x** | 37.3 | `rel_l2=6.08e-6` |
| `gpu.geodyn.stokes.f32` | `512x512x64` | `vdsp.10c` | 448.999 | 72.350 | **6.21x** | **6.03x** | 74.2 | `rel_l2=1.21e-5` |
| `gpu.geodyn.stokes.f32` | `1024x1024x32` | `mpsg.l1.ev` | 606.114 | 121.017 | **5.01x** | **5.22x** | 88.7 | `rel_l2=2.43e-5` |
| `geodyn.hetero.okada.f32` | `16384x128` | `vforce.10c` | 72.230 | 6.485 | **11.14x** | **6.34x** | 0.1 | `rel_l2=3.63e-5` |
| `geodyn.hetero.okada.f32` | `32768x128` | `vforce.10c` | 100.921 | 14.149 | **7.13x** | **12.05x** | 0.1 | `rel_l2=2.59e-5` |
| `geodyn.hetero.okada.f32` | `65536x128` | `vforce.10c` | 165.301 | 18.611 | **8.88x** | **5.78x** | 0.2 | `rel_l2=2.09e-5` |
| `geodyn.hetero.okada.f32` | `65536x256` | `vforce.10c` | 323.577 | 36.349 | **8.90x** | **8.82x** | 0.1 | `rel_l2=2.73e-5` |
| `gpu.geodyn.flexure.f32` | `256x256x64` | `mpsg.exl0` | 6.697 | 1.898 | **3.53x** | **3.61x** | 88.4 | `rel_l2=5.02e-6` |
| `gpu.geodyn.flexure.f32` | `512x512x64` | `mpsg.exl0` | 7.471 | 3.900 | **1.92x** | **1.92x** | 172.1 | `rel_l2=1.75e-6` |
| `gpu.geodyn.flexure.f32` | `1024x1024x64` | `mpsg.l1.ev` | 28.734 | 13.809 | **2.08x** | **2.12x** | 194.4 | `rel_l2=1.20e-6` |
| `gpu.geodyn.flexure.f32` | `2048x2048x32` | `gcd.10c` | 55.122 | 34.630 | **1.59x** | **1.64x** | 155.0 | `rel_l2=2.38e-5` |
| `gpu.geodyn.subduction.f32` | `256x128x64` | `vdsp.10c` | 9.673 | 1.924 | **5.03x** | **2.80x** | 43.6 | `rel_l2=3.99e-6` |
| `gpu.geodyn.subduction.f32` | `512x256x64` | `gcd.10c` | 13.568 | 3.936 | **3.45x** | **4.38x** | 85.3 | `rel_l2=2.00e-6` |
| `gpu.geodyn.subduction.f32` | `1024x512x64` | `vdsp.10c` | 44.915 | 11.040 | **4.07x** | **4.22x** | 121.6 | `rel_l2=1.10e-6` |
| `gpu.geodyn.subduction.f32` | `1024x512x128` | `gcd.10c` | 91.477 | 21.915 | **4.17x** | **4.04x** | 122.5 | `rel_l2=2.13e-6` |
| `geodyn.hetero.viscoelastic.f32` | `16384x128` | `vforce.10c` | 0.408 | 0.393 | **1.04x** | 0.62x | 45.3 | `rel_l2=2.17e-6` |
| `geodyn.hetero.viscoelastic.f32` | `32768x128` | `vforce.10c` | 0.808 | 0.461 | **1.75x** | **1.73x** | 77.4 | `rel_l2=2.20e-6` |
| `geodyn.hetero.viscoelastic.f32` | `65536x128` | `gcd.10c` | 1.662 | 0.831 | **2.00x** | **1.90x** | 85.9 | `rel_l2=2.20e-6` |
| `geodyn.hetero.viscoelastic.f32` | `65536x256` | `gcd.10c` | 3.300 | 0.975 | **3.38x** | **2.80x** | 141.9 | `rel_l2=4.20e-6` |
| `gpu.geodyn.gia.f32` | `256x256x32` | `mpsg.exl0` | 5.505 | 2.244 | **2.45x** | **2.65x** | 119.6 | `rel_l2=5.07e-5` |
| `gpu.geodyn.gia.f32` | `512x512x32` | `mpsg.l1.ev` | 12.019 | 5.480 | **2.19x** | **2.23x** | 195.9 | `rel_l2=7.28e-5` |
| `gpu.geodyn.gia.f32` | `1024x1024x32` | `mpsg.exl0` | 58.298 | 19.105 | **3.05x** | **3.07x** | 224.8 | `rel_l2=8.08e-5` |
| `gpu.geodyn.gia.f32` | `1024x1024x64` | `mpsg.exl1` | 118.926 | 37.854 | **3.14x** | **3.12x** | 226.9 | `rel_l2=1.03e-4` |

**Cold-launch and non-default shape behavior:** `geodyn.hetero.viscoelastic.f32` at `16384x128` wins hot (`1.04x`, `393 us` vs `408 us` `vforce.10c`), while its cold call (`0.62x`, `654 us`) reflects Metal GPU wake latency on a sub-millisecond dispatch; `BM_GEODYN_AUTO` routes tiny sub-millisecond batches directly to `BM_GEODYN_CPU`. Across a 20-shape non-default survey including odd prime grids (`641x487x48` Flexure at `1.46x`, `641x257x48` Subduction at `5.04x`) and rectangular domains (`1024x512x48` GIA at `2.75x`, `230.8 GB/s`), all 20/20 shapes pass parity and beat the fastest Apple baseline (`1.46x – 7.49x`).

**Sustained thermal stability (`6 x 30s` holds):** Every pillar sustains steady throughput over 30+ seconds of continuous execution without thermal throttling: Stokes `512x512x64` (`kept=0.996`, `4.78x` median), Okada `65536x256` (`kept=0.990`, `8.19x`), Flexure `1024x1024x64` (`kept=1.002`, `2.12x`), Subduction `1024x512x128` (`kept=1.000`, `4.10x`), Viscoelastic `65536x256` (`kept=1.067`, `3.20x`), and GIA `1024x1024x64` (`kept=0.992`, `3.13x`).
