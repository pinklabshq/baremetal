# Computational Hydrology, Open-Channel Hydraulics, Vadose Infiltration, Aquifer Seepage & Sediment Transport Engine (`hydro`)

`baremetal` provides a self-contained computational hydrology and open-channel hydraulics engine spanning 2D well-balanced shallow-water flood hydraulics, batched 1D Saint-Venant river routing, batched 1D vertical Richards vadose-zone infiltration, 2D unconfined Dupuit-Boussinesq and confined aquifer groundwater seepage, batched watershed rainfall-runoff with snowmelt and Muskingum-Cunge channel routing, and 2D depth-averaged solute advection-dispersion with Meyer-Peter-Müller / Exner bedload sediment morphodynamics in `include/baremetal/hydro.h`, `src/cpu_hydro.c`, and `src/gpu_hydro.m`.

All CPU kernels execute in pure normal-mode ARM64 NEON across the performance-core pool; all GPU kernels compile at runtime to Metal compute shaders under `MTLMathModeSafe` with a per-slot `MTLSharedEvent` scratch pool and zero completion handlers. `libbaremetal.dylib` has zero Apple compute framework dependencies (no `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`).

## Execution Modes and Unified-Memory `BM_HYDRO_HETERO`

A Metal context (`bm_gpu_hydro_create`) operates in one of four modes:

- `BM_HYDRO_GPU`: runs on the 20-core Metal GPU and accepts both `MTLStorageModeShared` and `MTLStorageModePrivate` buffers.
- `BM_HYDRO_CPU`: runs directly on the multi-threaded ARM64 NEON CPU engine over shared buffers, strictly rejecting `MTLStorageModePrivate` on every active buffer slot with `BM_ERR_ARG`.
- `BM_HYDRO_HETERO`: partitions independent river-reach, soil-column, and watershed-basin batches concurrently across the 20-core Metal GPU and 10-core NEON CPU on strict 128-byte cache-line-disjoint output boundaries (`lcm` of per-output element strides), falling back cleanly when no aligned interior split exists.
- `BM_HYDRO_AUTO`: routes private buffers directly to the GPU and picks `BM_HYDRO_CPU`, `BM_HYDRO_GPU`, or `BM_HYDRO_HETERO` on shared buffers from problem geometry.

`BM_HYDRO_HETERO` maintains a 32-slot shape-keyed warm-clock EMA calibration table protected by `cal_lock` (which also guards `split_override` reads). Warm-up calls probe interior GPU/CPU splits, detect GPU completion ahead of the CPU (`gpu_already_done`), trigger a call-3 GPU-alone probe when `gpu_frac >= 0.50`, rate-gate solo CPU probes (`cpu_rate >= 0.35 * gpu_rate` and `gpu_frac < 0.70`), compare measured solo-probe wall-clock times directly against measured split wall-clock time so sub-millisecond workloads avoid GPU launch or P-state wake penalties, and perform 64-call periodic recalibration (including when routed solo to the CPU). `bm_gpu_hydro_set_split` pins an explicit GPU fraction in `(0.0f, 1.0f)` or restores adaptive calibration with `0.0f`.

All six pillars expose composable zero-wait single-command-buffer `bm_gpu_hydro_*_f32_encode` APIs that pre-validate every descriptor, Metal device match, buffer range, input/output overlap, and PSO threadgroup/simdgroup invariant, pre-allocate all pooled scratch before opening any compute encoder on the caller's `MTLCommandBuffer`, accept arbitrary 4-byte-aligned buffer offsets (`off = 4` verified on every slot), and optionally write a 12-word (`48`-byte) device summary buffer (`BM_HYDRO_SUMMARY_WORDS`).

## Error Priority and Numerical Safety Contract

Every CPU, synchronous GPU, and `_encode` entry point enforces one strict status hierarchy:

1. `BM_ERR_ARG`: null required pointers, out-of-bounds dimensions, enums, or flags, non-4-byte buffer offsets, Metal device mismatches (`buf.device != ctx->dev`, `cb.device != ctx->dev`), 32-bit offset wraparound or buffer overruns (validated on required and active optional buffers before any CPU dispatch), input/output or output/output overlap, and private buffers under `BM_HYDRO_CPU` or `BM_HYDRO_HETERO`.
2. `BM_ERR_NONFINITE`: any NaN or Inf in parameters or input arrays, strictly taking precedence over range errors across CPU, shared GPU, and `MTLStorageModePrivate` buffers even when `info == NULL`.
3. `BM_ERR_RANGE`: out-of-domain finite values (negative depths, non-positive grid spacing, conductivity, or Manning/curve-number denominators, invalid porosities, or derived product/reciprocal overflow or underflow). Multi-simdgroup GPU kernels broadcast the shared status word uniformly (`tid == 0u` -> `threadgroup uint tg_skip` + `threadgroup_barrier`, or `simd_broadcast` in single-simdgroup kernels) before any early exit, and persistent multi-item loops use `continue` on per-item range faults so later waves still observe `NONFINITE` priority.

Kernels guard `!isfinite` explicitly before every Metal `fmax`/`clamp` and NEON `vminq`/`vmaxq` (`vceqq_f32` pre-check), divide directly with `/ x` rather than flush-to-zero reciprocal multiplies on G16, validate derived products against `+Inf` alongside `1.0f / (a * b)`, guard zero-able physics coefficients against `0 * +Inf`, align threadgroup vector casts with `alignas(16)`, and gate `device float4 *` paths on `((buf_off & 15u) == 0u)`.

## The Six Hydrology Pillars

### 1. 2D Well-Balanced Shallow-Water Flood Hydraulics (`bm_{cpu,gpu}_hydro_swe2d_f32`)

Evolves 2D free-surface water depth $h(x, y, t) \ge 0$ and depth-integrated discharges $(q_x, q_y) = (hu, hv)$ over arbitrary topography $z_b(x, y)$ with spatially varying Manning roughness $n(x, y)$ and rainfall/infiltration $r(x, y)$ inside a single `MTLCommandBuffer`:

$$\frac{\partial h}{\partial t} + \nabla \cdot (h\mathbf{u}) = r, \qquad \frac{\partial (h\mathbf{u})}{\partial t} + \nabla \cdot \left(h\mathbf{u}\otimes\mathbf{u} + \frac{1}{2}g h^2 \mathbf{I}\right) = -g h \nabla z_b - \frac{g n^2 |\mathbf{u}|}{h^{4/3}} h\mathbf{u}$$

Interfaces use exact Audusse-Bouchut hydrostatic reconstruction ($z_{i+1/2}^* = \max(z_i, z_{i+1})$, $h_{L}^* = \max(0, h_L + z_L - z_{i+1/2}^*)$, $h_{R}^* = \max(0, h_R + z_R - z_{i+1/2}^*)$) paired with positivity-preserving HLLC/Rusanov fluxes, SSP-RK2 time integration, and unconditionally stable semi-implicit Manning friction $q^{n+1} = q^* / (1 + \Delta t \, g n^2 |\mathbf{u}^*| / h^{4/3})$. On Metal GPU, `k_swe_stage` caches `18x18` halo tiles of packed `float4(h, qx, qy, zb)` in threadgroup SRAM.

**Verified proofs:**
- Exact Lake-at-Rest C-property ($\eta = h + z_b = \text{const}, \mathbf{u} = \mathbf{0}$) preserved over submerged humps and emergent dry islands to `< 1e-6`.
- Exact wetting/drying positivity ($h \ge 0$ everywhere), 1D Stoker wet-bed shock height/speed and Ritter dry-bed rarefaction depth $h(0,t) = \frac{4}{9}h_L$ and front speed $2\sqrt{gh_L}$, global rainfall volume conservation to `< 1e-5`, and unconditional Manning decay stability on ultra-shallow films ($h = 10^{-4}\text{ m}$).
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to `< 1e-5` (benchmark `rel_l2 = 4.27e-7 .. 6.91e-7`).

### 2. 1D Batched Open-Channel Saint-Venant River Hydraulics (`bm_{cpu,gpu}_hydro_saint_venant_f32`)

Solves conservative trapezoidal cross-section open-channel hydraulics ($A = (b + my)y$, $T = b + 2my$, $P = b + 2y\sqrt{1 + m^2}$, hydrostatic thrust $I_1 = g y^2 (\frac{1}{2}b + \frac{1}{3}my)$) across thousands of independent river reaches with bed slope $S_0(x)$, roughness $n(x)$, bottom width $b(x)$, lateral inflow $q_{\mathrm{lat}}$, and hydrograph, supercritical, wall, or Manning rating-curve boundary conditions:

$$\frac{\partial A}{\partial t} + \frac{\partial Q}{\partial x} = q_{\mathrm{lat}}, \qquad \frac{\partial Q}{\partial t} + \frac{\partial}{\partial x}\left(\frac{Q^2}{A} + I_1\right) = g A (S_0 - S_f) + I_2$$

Equilibrium-preserving semi-implicit friction factors the bed-slope source alongside $S_f$ so uniform flow stays stationary to float32 precision. On Metal GPU, reaches with `n_cells <= 1024` run persistently inside threadgroup SRAM (`k_sv_tgsram`) using a single HLLC flux evaluation per internal face (halving Riemann work with zero extra SRAM); larger reaches up to `4096` cells execute in a single-CB global fallback.

**Verified proofs:**
- Analytical Manning uniform normal-depth equilibrium $Q = \frac{1}{n} A R_h^{2/3} S_0^{1/2}$ preserved stationarily to `< 1e-5`.
- Analytical Bélanger hydraulic jump sequent depth ratio $y_2 / y_1 = \frac{1}{2}(-1 + \sqrt{1 + 8\,\mathrm{Fr}_1^2})$ verified to `< 1e-2`, exact subcritical/supercritical Froude and gravity-wave celerity $c = \sqrt{g A / T}$, and reach mass conservation.
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree across both SRAM and global tiers to `< 1e-5` (benchmark `rel_l2 = 2.75e-7 .. 2.82e-7`).

### 3. Batched 1D Vertical Richards Vadose-Zone Infiltration (`bm_{cpu,gpu}_hydro_richards_f32`)

Solves the mixed-form 1D vertical Richards equation across thousands of heterogeneous soil columns with van Genuchten-Mualem constitutive curves $\theta(\psi), K(\psi), C(\psi) = d\theta/d\psi$, arithmetic or geometric inter-cell conductivity, root water uptake $S(z)$, Dirichlet/flux top boundaries, and Dirichlet/free-drainage/zero-flux bottom boundaries:

$$\frac{\partial \theta(\psi)}{\partial t} + S_s \frac{\theta}{\theta_s} \frac{\partial \psi}{\partial t} = \frac{\partial}{\partial z}\left[K(\psi)\left(\frac{\partial \psi}{\partial z} + 1\right)\right] - S(z)$$

Each timestep runs Celia's mass-conserving modified Picard iteration with Thomas tridiagonal solves on the 10-core NEON CPU and a register-resident 32-thread simdgroup Parallel Cyclic Reduction (`SG32-PCR`) solver on Metal GPU (`n_layers <= 256`, plus a general global-scratch fallback up to `2048` layers). Both CPU and GPU evaluate van Genuchten-Mualem reusing a single `log(1 + |\alpha\psi|^n)` and `u / a` ratio to eliminate redundant transcendental calls. `BM_HYDRO_HETERO` splits soil columns across GPU and CPU on 128-byte aligned column boundaries.

**Verified proofs:**
- Exact hydrostatic capillary equilibrium ($\psi(z) + z = \text{const} \implies \text{zero flux}$) to `< 1e-6`.
- Exact Celia mixed-form global moisture balance $\Delta \int \theta\,dz = I_{\mathrm{top}} - D_{\mathrm{bot}} - U_{\mathrm{root}}$ to `< 1e-5`, monotone pressure head and saturation bounds $\theta_r \le \theta \le \theta_s$, Philip short-time sorptivity scaling $I(t) \propto \sqrt{t}$, and exact saturated Darcy flux limit.
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to `< 1e-5` (benchmark `rel_l2 = 1.55e-6 .. 2.03e-6`).

### 4. 2D Unconfined Dupuit-Boussinesq & Confined Aquifer Seepage (`bm_{cpu,gpu}_hydro_aquifer_f32`)

Solves 2D heterogeneous confined and nonlinear unconfined Dupuit-Boussinesq groundwater flow with arbitrary pumping/recharge wells $W$, Dirichlet head masks, and Cauchy river leakage $C_r(h - h_r)$ inside a single `MTLCommandBuffer`:

$$S \frac{\partial h}{\partial t} = \nabla \cdot \bigl(T_{\mathrm{eff}}(h)\,\nabla h\bigr) + W - C_r(h - h_r)$$

where $T_{\mathrm{eff}} = T$ (confined) or $K \max(h - z_b, h_{\min})$ (unconfined). Face conductivities use `min`-scaled harmonic averaging $2\,m / (m / k_a + m / k_b)$ ($m = \min(k_a, k_b)$) so wide conductivity contrasts across `[FLT_MIN, FLT_MAX]` never overflow. Both matrix-free Jacobi-preconditioned Conjugate Gradient (using `32x16` threadgroup SRAM halo tiles with fused SpMV + dot reductions on Metal GPU, sustaining **152 GB/s**) and Red-Black SOR are supported.

**Verified proofs:**
- Analytical Dupuit-Forchheimer unconfined parabolic free surface $h^2(x) = h_1^2 - (h_1^2 - h_2^2)\,x / L$ to `< 1e-5`.
- Analytical Thiem steady-state radial drawdown $h(r) - h(r_0) = \frac{Q}{2\pi T}\ln(r / r_0)$ to `< 1e-2`, analytical Theis transient well-function $W(u)$ drawdown parity, RB-SOR/PCG equivalence, and discrete global mass-budget residual `< 1e-5`.
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to `< 1e-5` (benchmark `rel_l2 = 2.14e-9 .. 2.52e-9`).

### 5. Batched Watershed Rainfall-Runoff, Snowmelt & Muskingum-Cunge Routing (`bm_{cpu,gpu}_hydro_runoff_f32`)

Simulates thousands of independent sub-basin hydrographs from precipitation and temperature forcing series, combining degree-day snowpack accumulation and melt, cumulative SCS Curve-Number excess runoff, linear or nonlinear Nash soil-reservoir cascades ($1..8$ stages), and constant or variable-parameter Muskingum-Cunge channel routing:

$$Q_{\mathrm{CN}} = \frac{(P_{\mathrm{cum}} - I_a)^2}{P_{\mathrm{cum}} - I_a + S_{\max}} \quad (P_{\mathrm{cum}} > I_a), \qquad S_{n+1} = S_n + \frac{\Delta t}{2}(I_{n+1} + I_n - Q_{n+1} - Q_n)$$

Variable-parameter Muskingum-Cunge (`BM_HYDRO_RUNOFF_FLAG_VAR_MC`) tracks reach storage explicitly (Todini 2007 form) with clamping $2 K X \le \Delta t \le 2 K (1 - X)$, guaranteeing unconditional non-negativity and exact telescoping hydrograph volume conservation even across steep nonlinear $K(Q)$ swings. On CPU, a 4-basin ARM64 NEON path vectorizes forcing, SCS-CN, linear reservoir, and routing with deferred finite-mask checks; on Metal GPU, `k_runoff_tiled32` runs one 32-thread simdgroup per threadgroup with `8.25 KiB` `float4`-coalesced `32x32` staging and register-resident Nash stages (`0` stack spills), achieving **176.0 GB/s** (`76.9%` of the `229 GB/s` M4 Pro streaming reference).

**Verified proofs:**
- Exact SCS-CN analytical runoff formula to `< 1e-6`, linear reservoir exponential recession $Q(t) = Q_0 e^{-t / K}$ to `< 1e-5`, Nash cascade peak time $t_p = (N - 1) K$, constant and Todini variable Muskingum-Cunge total volume conservation, and exact snowpack water-balance closure.
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to `< 1e-5` (benchmark `rel_l2 = 1.57e-7 .. 2.37e-7`).

### 6. 2D Depth-Averaged Solute Advection-Dispersion & Exner Sediment Morphodynamics (`bm_{cpu,gpu}_hydro_sediment_f32`)

Evolves depth-averaged solute concentration $C(x, y, t)$ with velocity-aligned anisotropic longitudinal/transverse hydrodynamic dispersion ($D_L, D_T$) and first-order decay $\lambda$, coupled with non-cohesive Meyer-Peter-Müller bedload flux $\mathbf{q}_b$ and conservative Exner bed-elevation evolution inside a single `MTLCommandBuffer`:

$$\frac{\partial (h C)}{\partial t} + \nabla \cdot (h\mathbf{u} C - h \mathbf{D} \nabla C) = -\lambda h C, \qquad (1 - \lambda_p)\frac{\partial z_b}{\partial t} + \nabla \cdot \mathbf{q}_b = 0$$

Advective solute fluxes use TVD-MUSCL (Minmod or Van Leer) with SSP-RK2 integration; bed shear stress $\tau_b = \rho_w g n^2 |\mathbf{u}|^2 / h^{1/3}$ feeds the exact Shields excess $\max(0, \theta_s - \theta_c)^{3/2}$ with optional downslope gravity bedload diffusion. On Metal GPU, `k_sed_stage` caches `20x20` two-ring halo tiles (`16x16` interior) in threadgroup SRAM.

**Verified proofs:**
- Analytical 2D Gaussian advection-dispersion plume variance growth $\sigma^2(t) = \sigma_0^2 + 2 D t$ and peak attenuation verified to `< 1e-3`.
- Exact discrete solute mass conservation and TVD maximum principle ($0 \le C \le C_{\max}$), bit-exact Shields critical threshold ($\tau_b \le \tau_c \implies \mathbf{q}_b = \mathbf{0}, \Delta z_b = 0$), and Exner total bed-volume conservation to `< 1e-5`.
- Pure-`double`, 1T, 10T, GPU, HETERO, and AUTO agree to `< 1e-5` (benchmark `rel_l2 = 1.73e-8 .. 2.80e-8`).

## Apple M4 Pro Benchmark Results (`bm vs --cold --reps 3`)

Measured on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`) against the fastest passing Apple baseline (`MPSGraph` `exl1/exl0/l1.ev/l0.ev`, Accelerate `vDSP` / `vForce` + 10-core GCD, and zero-malloc 10-core GCD). All **48/48** hot and cold entries win and pass output checks (`12/12` `--corrupt` probes exit `1`).

| Case | Size | Fastest Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | Ours GB/s | Accuracy (`ours`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gpu.hydro.swe2d.f32` | `128x128x32` | `vdsp.10c` / `gcd.10c` | 5.156 | 0.773 | **6.67x** | **5.88x** | 43.4 | `rel_l2=4.57e-7` |
| `gpu.hydro.swe2d.f32` | `256x256x32` | `gcd.10c` | 16.180 | 1.241 | **13.04x** | **10.41x** | 108.2 | `rel_l2=4.49e-7` |
| `gpu.hydro.swe2d.f32` | `256x256x64` | `vdsp.10c` / `gcd.10c` | 29.784 | 2.381 | **12.51x** | **13.64x** | 112.7 | `rel_l2=6.91e-7` |
| `gpu.hydro.swe2d.f32` | `512x512x32` | `vdsp.10c` | 51.290 | 4.168 | **12.31x** | **12.11x** | 128.8 | `rel_l2=4.27e-7` |
| `gpu.hydro.saint_venant.f32` | `256x128x64` | `vforce.10c` | 2.685 | 0.499 | **5.38x** | **3.24x** | 1.1 | `rel_l2=2.75e-7` |
| `gpu.hydro.saint_venant.f32` | `512x128x64` | `vforce.10c` | 5.328 | 0.896 | **5.95x** | **5.41x** | 1.2 | `rel_l2=2.78e-7` |
| `gpu.hydro.saint_venant.f32` | `512x256x64` | `vforce.10c` | 11.338 | 1.627 | **6.97x** | **6.48x** | 1.3 | `rel_l2=2.82e-7` |
| `gpu.hydro.saint_venant.f32` | `1024x256x64` | `vforce.10c` | 21.113 | 3.093 | **6.83x** | **6.77x** | 1.4 | `rel_l2=2.82e-7` |
| `hydro.hetero.richards.f32` | `1024x64x32` | `vforce.10c` | 20.042 | 5.010 | **4.00x** | **4.07x** | 0.2 | `rel_l2=2.03e-6` |
| `hydro.hetero.richards.f32` | `2048x64x32` | `vforce.10c` | 41.314 | 9.524 | **4.34x** | **4.36x** | 0.2 | `rel_l2=2.03e-6` |
| `hydro.hetero.richards.f32` | `2048x128x32` | `vforce.10c` | 85.406 | 20.678 | **4.13x** | **4.20x** | 0.2 | `rel_l2=1.55e-6` |
| `hydro.hetero.richards.f32` | `4096x128x32` | `vforce.10c` | 168.266 | 38.611 | **4.36x** | **4.48x** | 0.2 | `rel_l2=1.56e-6` |
| `gpu.hydro.aquifer.f32` | `128x128x64` | `vdsp.10c` | 3.310 | 1.106 | **2.99x** | **2.50x** | 37.9 | `rel_l2=2.26e-9` |
| `gpu.hydro.aquifer.f32` | `256x256x64` | `mpsg.exl0` | 7.643 | 1.725 | **4.43x** | **4.57x** | 97.3 | `rel_l2=2.14e-9` |
| `gpu.hydro.aquifer.f32` | `512x512x64` | `mpsg.exl0` | 12.112 | 4.652 | **2.60x** | **2.58x** | 144.3 | `rel_l2=2.52e-9` |
| `gpu.hydro.aquifer.f32` | `512x512x128` | `mpsg.l0.ev` / `exl1` | 23.055 | 8.843 | **2.61x** | **2.63x** | 151.8 | `rel_l2=2.52e-9` |
| `hydro.hetero.runoff.f32` | `4096x512` | `gcd.10c` / `vforce.10c` | 0.511 | 0.240 | **2.13x** | **1.97x** | 105.8 | `rel_l2=2.37e-7` |
| `hydro.hetero.runoff.f32` | `8192x512` | `gcd.10c` / `vforce.10c` | 0.985 | 0.477 | **2.07x** | **2.00x** | 106.7 | `rel_l2=2.33e-7` |
| `hydro.hetero.runoff.f32` | `8192x1024` | `vforce.10c` / `gcd.10c` | 1.978 | 1.116 | **1.77x** | **1.72x** | 90.7 | `rel_l2=1.60e-7` |
| `hydro.hetero.runoff.f32` | `16384x1024` | `vforce.10c` | 3.791 | 1.150 | **3.30x** | **1.99x** | 176.0 | `rel_l2=1.57e-7` |
| `gpu.hydro.sediment.f32` | `128x128x32` | `gcd.10c` | 4.677 | 0.785 | **5.96x** | **6.63x** | 42.7 | `rel_l2=2.43e-8` |
| `gpu.hydro.sediment.f32` | `256x256x32` | `vdsp.10c` | 16.682 | 1.847 | **9.03x** | **9.55x** | 72.7 | `rel_l2=2.11e-8` |
| `gpu.hydro.sediment.f32` | `256x256x64` | `gcd.10c` / `vdsp.10c` | 38.695 | 3.519 | **11.00x** | **10.30x** | 76.3 | `rel_l2=2.80e-8` |
| `gpu.hydro.sediment.f32` | `512x512x32` | `mpsg.l0.ev` | 42.450 | 6.311 | **6.73x** | **6.72x** | 85.1 | `rel_l2=1.73e-8` |

### Non-Default Rectangular & Odd Shape Survey (`20/20` Wins, `20/20` Pass)

| Case | Non-Default Shapes | Speedup Range vs Fastest Apple Baseline |
| --- | --- | ---: |
| `gpu.hydro.swe2d.f32` | `224x384x40`, `176x360x36`, `192x400x44`, `112x112x40` | **9.67x – 10.54x** |
| `gpu.hydro.saint_venant.f32` | `192x160x32`, `600x200x24`, `900x220x36` | **3.03x – 6.14x** |
| `hydro.hetero.richards.f32` | `3072x48x24`, `1400x40x20`, `1600x104x16` | **2.92x – 4.49x** |
| `gpu.hydro.aquifer.f32` | `160x384x48`, `300x300x40`, `384x384x48` | **2.63x – 4.26x** |
| `hydro.hetero.runoff.f32` | `3072x384`, `11264x704`, `3584x608`, `5000x800` | **2.00x – 2.11x** |
| `gpu.hydro.sediment.f32` | `192x384x16`, `360x144x36`, `320x192x36` | **4.34x – 8.48x** |

### Sustained 30-Second Thermal Holds (`6 x 30s`, Zero Failures)

| Pillar | Shape | Wall (s) | Calls | Early 0–5s Median (ms) | Late 25–30s Median (ms) | Retention (`early / late`) | Eff. GB/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu.hydro.swe2d.f32` | `512x512x32` | 30.00 | 7,197 | 4.162 | 4.170 | **0.998x** | 128.8 |
| `gpu.hydro.saint_venant.f32` | `1024x256x64` | 30.00 | 9,527 | 3.146 | 3.146 | **1.000x** | 1.3 |
| `hydro.hetero.richards.f32` | `4096x128x32` | 30.03 | 520 | 54.271 | 56.759 | **0.956x** | 0.1 |
| `gpu.hydro.aquifer.f32` | `512x512x128` | 30.00 | 3,379 | 8.874 | 8.812 | **1.007x** | 152.0 |
| `hydro.hetero.runoff.f32` | `16384x1024` | 30.00 | 22,042 | 1.210 | 1.408 | **0.859x** | 145.4 |
| `gpu.hydro.sediment.f32` | `512x512x32` | 30.00 | 4,609 | 6.894 | 6.459 | **1.067x** | 83.6 |
