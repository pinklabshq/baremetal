# Nuclear Reactor Core Physics, Neutronics & Thermal-Hydraulics Engine (`nuclear`)

`baremetal` provides a self-contained nuclear reactor core physics, multi-group neutron diffusion, CRAM-16 nuclide depletion, stiff point kinetics, 3D nodal expansion, coupled thermal-hydraulic subchannel, and adjoint perturbation reactivity engine in `include/baremetal/nuclear.h`, `src/cpu_nuclear.c`, and `src/gpu_nuclear.m`.

All CPU kernels execute in pure normal-mode ARM64 NEON across the performance-core pool; all GPU kernels compile at runtime to Metal compute shaders under `MTLMathModeSafe` with a per-slot `MTLSharedEvent` scratch pool and zero completion handlers. `libbaremetal.dylib` has zero Apple compute framework dependencies (no `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`).

## Execution Modes and Unified-Memory `BM_NUCLEAR_HETERO`

A Metal context (`bm_gpu_nuclear_create`) runs in one of four modes:

- `BM_NUCLEAR_GPU`: executes on the 20-core Metal GPU and accepts both `MTLStorageModeShared` and `MTLStorageModePrivate` buffers.
- `BM_NUCLEAR_CPU`: executes directly on the multi-threaded ARM64 NEON CPU engine on shared buffers (strictly rejecting `MTLStorageModePrivate` on every active buffer slot with `BM_ERR_ARG`).
- `BM_NUCLEAR_HETERO`: partitions independent depletion zones, kinetics transients, or subchannel assemblies concurrently across the 20-core Metal GPU and 10-core NEON CPU on strict 128-byte cache-line-disjoint output boundaries (`lcm` of per-output alignment steps), falling back cleanly when no aligned interior cut exists.
- `BM_NUCLEAR_AUTO`: routes private buffers directly to the GPU and selects `BM_NUCLEAR_CPU`, `BM_NUCLEAR_GPU`, or `BM_NUCLEAR_HETERO` on shared buffers from problem geometry.

`BM_NUCLEAR_HETERO` maintains a shape-keyed warm-clock EMA calibration table guarded by a per-context mutex (`cal_lock`, also protecting `split_override` reads). Warm-up probes measure interior split throughput, trigger a GPU-alone probe on call 3 whenever `frac >= 0.50` to capture coarse 128B-aligned batches, rate-gate solo CPU probes (`cpu_rate >= 0.35 * gpu_rate` and `gpu_frac < 0.70`), and run periodic recalibration every 64 calls (including when `frac <= 0.0` routes to the CPU). `bm_gpu_nuclear_set_split` lets callers pin an explicit GPU share in `(0.0f, 1.0f)` or restore adaptive calibration with `0.0f`.

All six pillars also expose composable `bm_gpu_nuclear_*_f32_encode` entry points that pre-validate all descriptors, Metal device matches, full buffer bounds, overlaps, and exact PSO threadgroup/simdgroup limits, pre-allocate all pooled scratch before opening any compute encoder on the caller's `MTLCommandBuffer`, and accept arbitrary 4-byte-aligned buffer offsets (`off = 4` supported on every slot) plus an optional 8-word (`32`-byte) device summary buffer.

## Error Priority and Safety Contract

Every CPU, synchronous GPU, and `_encode` entry point enforces one deterministic status hierarchy:

1. `BM_ERR_ARG`: null required pointers, out-of-bounds dimensions/enums/flags, non-4-byte buffer offsets, Metal device mismatches (`buf.device != ctx->dev`, `cb.device != ctx->dev`), 32-bit offset wraparound or buffer range overruns (validated on required and active optional buffers before any CPU dispatch), input/output overlap, and private buffers under `BM_NUCLEAR_CPU` or `BM_NUCLEAR_HETERO`.
2. `BM_ERR_NONFINITE`: any NaN or Inf in parameters or input arrays, strictly taking precedence over range errors across CPU, shared GPU, and `MTLStorageModePrivate` buffers even when `info == NULL`.
3. `BM_ERR_RANGE`: out-of-domain finite values (non-positive diffusion coefficients, negative removal/fission/scattering cross sections, negative fuel densities, or derived-parameter overflow/underflow). Downstream GPU compute kernels read the shared status word and return immediately whenever validation flags `ST_NONFINITE | ST_RANGE`.

Numerical kernels guard `!isfinite` explicitly before every Metal `fmax`/`clamp` and ARM64 NEON `vminq`/`vmaxq` (`vceqq_f32` pre-check), use direct division `/ x` rather than flush-to-zero reciprocal multiplies on G16, align any threadgroup array cast to `float4 *` with `alignas(16)`, and gate any `device float4 *` vector load/store on `((buf_off & 15u) == 0u)`.

## The Six Physics Pillars

### 1. 3D Multi-Group Neutron Diffusion $k_{\mathrm{eff}}$ Eigenvalue Solver (`bm_{cpu,gpu}_nuclear_diff3d_f32`)

Solves the 3D $G$-group ($G \in [1, 8]$) coupled neutron diffusion eigenvalue problem inside a single Metal command buffer:

$$-\nabla \cdot \bigl(D_g \nabla \phi_g\bigr) + \Sigma_{r,g}\phi_g - \sum_{g' \ne g}\Sigma_{s,g'\to g}\phi_{g'} = \frac{\chi_g}{k_{\mathrm{eff}}}\sum_{g'=1}^G \nu\Sigma_{f,g'}\phi_{g'}$$

Interior cell-face diffusion couplings use harmonic averages $D_{i+1/2} = \frac{2 D_i D_{i+1}}{D_i + D_{i+1}}$; outer faces support zero-flux Dirichlet, reflective Neumann, Marshak vacuum ($\alpha = 0$), and general albedo $\alpha \in [0, 1]$ Robin boundary conditions via $c_f = \frac{D_g}{h_f}\,\frac{1 - \alpha}{1 + \alpha + 4(1 - \alpha)D_g / h_f}$. Outer power iterations apply optional Wielandt shifting ($\sigma_w \in [0, 0.75]$) with Rayleigh-quotient eigenvalue updates, while inner solves combine a Galerkin piecewise-constant multigrid V-cycle (down to $\ge 4^3$ coarse grids) with Red-Black SOR smoothing.

**Verified proofs:**
- Bare homogeneous parallelepiped 1-group and 2-group analytical geometric buckling $B_g^2 = (\pi / L_x)^2 + (\pi / L_y)^2 + (\pi / L_z)^2$: exact discrete $\sin^2$ buckling matches to $< 10^{-6}$ and continuous analytical $k_{\mathrm{eff}}$ matches to $< 10^{-4}$ (1-group) and $< 7 \times 10^{-4}$ (2-group coarse axial).
- 4-group heterogeneous core with mixed reflective, vacuum, and albedo faces converges to residual $< 10^{-5}$ with strict flux positivity and $< 10^{-5}$ parity across pure-`double`, 1T, 10T, GPU, HETERO, and AUTO.

### 2. Batched CRAM-16 Bateman Nuclide Depletion & Burnup Engine (`bm_{cpu,gpu}_nuclear_deplete_f32`)

Integrates stiff radioactive decay and neutron transmutation chains across $B$ spatial depletion zones and $M \le 64$ nuclides ($\mathbf{N}'(t) = A(\phi)\mathbf{N}(t)$ in either per-zone `BATCH_MAT` or library `FLUX_LIB` mode $A_b = A_{\mathrm{decay}} + \phi_b A_{\mathrm{xs}}$) using the 16th-order Partial-Fraction Decomposition Chebyshev Rational Approximation Method (`CRAM-16`):

$$\mathbf{N}(t) = \alpha_0 \mathbf{N}_0 + 2 \operatorname{Re}\sum_{j=1}^{8} \alpha_j \bigl(A t - \theta_j I\bigr)^{-1}\mathbf{N}_0$$

Because real-matrix exponentials have conjugate pole pairs $(\theta_j, \bar{\theta}_j)$, only 8 complex $M \times M$ linear solves are required per zone. On the GPU, one 32-thread simdgroup (`sg32` for $M \le 32$, 64-thread `tg64` for $33 \le M \le 64$) executes all 8 shifted LU factorizations with partial pivoting directly in SRAM (`threadgroup` memory), performs one compensated double-float (`df2`) iterative refinement step per pole, and accumulates $\alpha_0 \mathbf{N}_0 + 2\operatorname{Re}\sum_j \alpha_j \mathbf{x}_j$ in `df2` precision.

**Verified proofs:**
- Analytical multi-step Bateman decay chain ($N_1(t) = N_1(0)e^{-\lambda_1 t}$, $N_2(t) = N_1(0)\frac{\lambda_1}{\lambda_2 - \lambda_1}(e^{-\lambda_1 t} - e^{-\lambda_2 t})$) across $> 10^8$ stiffness ratios matches to $< 10^{-5}$.
- Closed non-fission decay/capture chains conserve total atoms $\sum_i N_i(t) = \sum_i N_i(0)$ to $< 10^{-5}$.
- Coupled I-135 $\to$ Xe-135 and Pm-149 $\to$ Sm-149 burnup chains match exact equilibrium poison concentrations and pure-`double` CRAM-16 to $< 10^{-5}$ across all execution modes.

### 3. Batched Stiff 6-Group Delayed-Precursor Reactor Kinetics (`bm_{cpu,gpu}_nuclear_kinetics_f32`)

Integrates $B$ independent stiff 8-state point-reactor kinetics and lumped fuel-temperature ODE systems over $N_t$ time steps:

$$\frac{dn}{dt} = \frac{\rho(t, T) - \beta}{\Lambda}n + \sum_{i=1}^{6}\lambda_i C_i + S, \qquad \frac{dC_i}{dt} = \frac{\beta_i}{\Lambda}n - \lambda_i C_i, \qquad m c_p \frac{dT}{dt} = \kappa n - h(T - T_{\mathrm{ref}})$$

with nonlinear square-root Doppler feedback $\rho(t, T) = \rho_{\mathrm{ext}}(t) + \alpha_D(\sqrt{T} - \sqrt{T_{\mathrm{ref}}})$ (ramp or tabulated external reactivity). An L-stable two-stage TR-BDF2 step starts the integration, followed by L-stable BDF2-Newton steps. Exploiting the exact $8 \times 8$ arrowhead sparsity of the Jacobian eliminates the 6 precursor equations analytically into a closed-form $2 \times 2$ Schur complement in $(\Delta n, \Delta T)$, eliminating matrix allocation and allowing 4-wide NEON vectorization across batches on CPU and register-resident marching on GPU.

**Verified proofs:**
- Critical steady-state invariance ($\rho = 0$ with `INIT_EQUIL`) preserves $n(t) = n_0$ to $< 10^{-5}$.
- Sub-prompt-critical step insertion ($\rho < \beta$) matches the exact Nordheim / Inhour asymptotic reactor period $\rho = \Lambda\omega + \sum_{i=1}^6 \frac{\omega\beta_i}{\omega + \lambda_i}$ and prompt-jump ratio $n(0^+)/n(0) = \beta / (\beta - \rho)$.
- Super-prompt-critical adiabatic Fuchs-Hansen transient conserves pulse energy and matches pure-`double` integration to $< 10^{-5}$ across 1T, 10T, GPU, HETERO, and AUTO.

### 4. 3D Two-Group Nodal Expansion Method (`NEM`) Core Solver (`bm_{cpu,gpu}_nuclear_nem3d_f32`)

Solves coarse-mesh 3D two-group reactor cores on $N_x \times N_y \times N_z$ assembly grids inside a single Metal command buffer using 4th-order Finnemann transverse-integrated polynomial expansions ($f_0 \dots f_4$) per axis, Assembly Discontinuity Factor (`ADF`) interface coupling, quadratic transverse leakage approximation, and nonlinear Coarse-Mesh Finite Difference (`CMFD`) acceleration.

**Optimal Diffusive CMFD (`odCMFD`) Stability:** On optically thick fuel-assembly nodes ($\tau = \Sigma_r h^2 / D \gg 1$), the 4th-order Finnemann polynomial face coupling scales as $\tilde{D}_{\mathrm{NEM}} / (D / h) = 3 + \frac{7\tau}{140 + \tau} \in [3, 10)$, causing standard CMFD (`od_scale = 1.0`) to amplify checkerboard error modes on large assemblies. Applying Optimal Diffusive CMFD (`od_scale = 2.5` during NEM-CMFD cycles and `1.0` during the initial FD warm-up), alternating symmetric Red-Black SOR sweeps, 10 Jacobi face-flux sweeps per NEM cycle, and $|\hat{D}| \le 0.95 \tilde{D}$ damping bounds the checkerboard spectral radius below $0.5$ across all optical thicknesses $\tau \in [0, \infty)$ while preserving exact converged nodal currents.

**Verified proofs:**
- Coarse-mesh 3D homogeneous two-group cores match the analytical buckling eigenvalue to $< 10^{-4}$.
- Node neutron balance $\sum_{\text{faces}} J_{g,f} A_f / V + \Sigma_{r,g}\bar{\phi}_g = S_g$ closes to $< 10^{-5}$ both with uniform ADFs and heterogeneous alternating ADFs (`0.96 / 1.08`).
- Quarter-core mirror symmetry holds to $< 10^{-5}$, and all execution modes match pure-`double` NEM to $< 10^{-5}$.

### 5. Coupled Thermal-Hydraulic Subchannel, Void Fraction & 5-Ring Fuel Pin (`bm_{cpu,gpu}_nuclear_subchannel_f32`)

Marches $B$ fuel channels axially across $N_z$ elevations: first-law enthalpy integration $h_{k+1} = h_k + \frac{q'_k \Delta z}{\dot{m}}$, thermodynamic quality $x(z)$, Zuber-Findlay Drift-Flux void fraction $\alpha(z)$, Darcy-Weisbach (Haaland friction) + Homogeneous Equilibrium Model two-phase multiplier + gravitational pressure drop $\Delta p(z)$, Dittus-Boelter film coefficient, 5-ring radial UO$_2$ fuel-pellet conduction using exact closed-form Kirchhoff logarithmic temperature integration for $k_f(T) = k_{f,0} / (1 + k_{f,t}(T - T_{\mathrm{ref}}))$ across clad, gap, and concentric pellet rings, Tong W-3 `DNBR`, and Doppler plus moderator-density reactivity feedback.

On the GPU, each thread marches one full channel in registers while streaming coalesced channel-major slabs, achieving **124.3 GB/s** on `32768x128` (**54.3%** of the M4 Pro 229 GB/s CPU streaming ceiling).

**Verified proofs:**
- Exact axial first-law enthalpy conservation $\dot{m}(h_{\mathrm{out}} - h_{\mathrm{in}}) = \sum_k q'_k \Delta z$ holds to $< 10^{-6}$.
- Constant-conductivity uniform-power pellet matches the analytical parabolic centerline drop $T_c - T_s = q''' R^2 / (4 k_f)$ to $< 10^{-5}$.
- Subcooled/saturated void bounds, DNBR monotonicity, and pure-`double` parity hold to $< 10^{-5}$ across all modes.

### 6. 3D Multi-Group Adjoint Importance & First-Order Perturbation Reactivity (`bm_{cpu,gpu}_nuclear_adjoint_f32`)

Solves the exact discrete transposed 3D multi-group adjoint eigenvalue system $L^\dagger \boldsymbol{\phi}^\dagger = \frac{1}{k_{\mathrm{eff}}^\dagger} F^\dagger \boldsymbol{\phi}^\dagger$ (transposing scattering $\Sigma_{s,g \to g'}$ and swapping $\chi_g \leftrightarrow \nu\Sigma_{f,g}$ inside the coarsest-grid FMG warm-start and Galerkin MG-RB-SOR solver), then evaluates exact first-order reactivity worth across $P$ batched cross-section perturbations $(\delta\Sigma_r, \delta(\nu\Sigma_f), \delta D, \delta\Sigma_s)$ plus kinetics parameters $\beta_{\mathrm{eff}}$ and $\Lambda_{\mathrm{eff}}$:

$$\Delta\rho_p = \frac{\langle \boldsymbol{\phi}^\dagger, (\Delta F_p / k_{\mathrm{eff}} - \Delta L_p)\boldsymbol{\phi}\rangle}{\langle \boldsymbol{\phi}^\dagger, F \boldsymbol{\phi}\rangle}$$

Diffusion perturbations $\delta D$ use the exact Frechet derivative of the harmonic face coefficient $D_{i+1/2} = \frac{2 D_a D_b}{D_a + D_b}$, namely $\delta D_{i+1/2} = \frac{2(D_b^2 \delta D_a + D_a^2 \delta D_b)}{(D_a + D_b)^2}$, together with the exact Robin boundary derivative.

**Verified proofs:**
- Forward-adjoint eigenvalue equality $|k_{\mathrm{eff}}^\dagger - k_{\mathrm{eff}}| < 10^{-5}$ and bilinear adjoint identity $\langle \boldsymbol{\phi}^\dagger, L\boldsymbol{\phi}\rangle = \langle L^\dagger \boldsymbol{\phi}^\dagger, \boldsymbol{\phi}\rangle$ to $< 10^{-5}$.
- First-order perturbation reactivity worths $\Delta\rho_p$ for absorption, fission, scattering, and diffusion perturbations match direct forward finite-difference re-solves $\Delta(1/k_{\mathrm{eff}})$ to $< 1\%$ for small $\delta\Sigma$.
- `< 1e-5` parity vs pure-`double` across 1T, 10T, GPU, HETERO, and AUTO.

## Benchmarks on Apple M4 Pro (`Mac16,7`)

Measured on Apple M4 Pro (10 P + 4 E cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, macOS 27.2) via `bm vs <case> --cold --reps 3` against the fastest passing candidate among Apple `MPSGraph` (`ex1/ex0/l1/l0` with and without event sync), Accelerate `$NEWLAPACK` (`cgesv_`) / `vDSP` / `vForce` + 10-core GCD, and zero-malloc 10-core GCD. All 12 `--corrupt` checks (`ours` and `base` across all 6 cases) returned `rc=1`.

### Head-to-Head Default Shapes (`--cold --reps 3`, 24/24 Hot + 24/24 Cold Pass & Win)

| Case | Size | Best Base | Hot Base (ms) | Hot Ours (ms) | Hot Speedup | Cold Speedup | Accuracy (Ours) |
|---|---|---|---:|---:|---:|---:|---|
| `gpu.nuclear.diff3d.f32` | `32x32x32` | `vdsp` | 23.478 | 6.570 | **3.57x** | **3.86x** | `dk=0.00e+00 phi=1.45e-7` |
| `gpu.nuclear.diff3d.f32` | `48x48x32` | `vdsp` | 44.359 | 10.350 | **4.29x** | **4.28x** | `dk=0.00e+00 phi=1.58e-7` |
| `gpu.nuclear.diff3d.f32` | `64x64x32` | `gcd10` | 82.777 | 14.102 | **5.87x** | **5.62x** | `dk=1.19e-7 phi=1.43e-7` |
| `gpu.nuclear.diff3d.f32` | `64x64x64` | `vdsp` | 128.321 | 23.600 | **5.44x** | **5.14x** | `dk=1.19e-7 phi=1.49e-7` |
| `nuclear.hetero.deplete.f32` | `4096x16` | `gcd10` | 3.356 | 1.682 | **2.00x** | **2.27x** | `n=1.41e-7 tot=1.38e-7` |
| `nuclear.hetero.deplete.f32` | `8192x16` | `gcd10` | 8.832 | 3.166 | **2.79x** | **1.44x** | `n=1.41e-7 tot=1.38e-7` |
| `nuclear.hetero.deplete.f32` | `4096x32` | `gcd10` | 18.172 | 4.698 | **3.87x** | **2.55x** | `n=1.41e-7 tot=1.34e-7` |
| `nuclear.hetero.deplete.f32` | `8192x32` | `gcd10` | 45.957 | 11.952 | **3.85x** | **3.58x** | `n=1.41e-7 tot=1.34e-7` |
| `nuclear.hetero.kinetics.f32` | `4096x256` | `vforce` | 3.068 | 1.295 | **2.37x** | **2.04x** | `y=6.82e-6 pk=9.66e-6` |
| `nuclear.hetero.kinetics.f32` | `8192x256` | `vforce` | 6.111 | 2.162 | **2.83x** | **2.50x** | `y=6.82e-6 pk=9.66e-6` |
| `nuclear.hetero.kinetics.f32` | `8192x512` | `vforce` | 8.268 | 4.205 | **1.97x** | **2.49x** | `y=1.38e-5 pk=1.93e-5` |
| `nuclear.hetero.kinetics.f32` | `16384x512` | `vforce` | 17.132 | 6.830 | **2.51x** | **2.70x** | `y=1.38e-5 pk=1.94e-5` |
| `gpu.nuclear.nem3d.f32` | `32x32x32` | `vdsp` | 75.866 | 14.264 | **5.32x** | **5.60x** | `dk=2.38e-6 phi=5.59e-5` |
| `gpu.nuclear.nem3d.f32` | `48x48x32` | `vdsp` | 104.132 | 27.928 | **3.73x** | **4.08x** | `dk=1.07e-6 phi=3.34e-5` |
| `gpu.nuclear.nem3d.f32` | `64x64x32` | `gcd10` | 395.872 | 46.157 | **8.58x** | **8.85x** | `dk=8.34e-7 phi=2.60e-5` |
| `gpu.nuclear.nem3d.f32` | `64x64x64` | `vdsp` | 461.941 | 92.232 | **5.01x** | **4.99x** | `dk=3.58e-7 phi=1.94e-5` |
| `nuclear.hetero.subchannel.f32` | `8192x64` | `vforce` | 0.912 | 0.215 | **4.23x** | **1.48x** | `h=4.05e-9 tf=2.64e-7` (108.3 GB/s) |
| `nuclear.hetero.subchannel.f32` | `16384x64` | `gcd10` | 2.149 | 0.422 | **5.10x** | **1.78x** | `h=4.05e-9 tf=2.64e-7` (110.7 GB/s) |
| `nuclear.hetero.subchannel.f32` | `16384x128` | `gcd10` | 4.343 | 0.839 | **5.18x** | **4.56x** | `h=4.68e-9 tf=2.61e-7` (110.6 GB/s) |
| `nuclear.hetero.subchannel.f32` | `32768x128` | `vforce` | 8.448 | 1.494 | **5.66x** | **4.49x** | `h=4.67e-9 tf=2.61e-7` (124.3 GB/s) |
| `gpu.nuclear.adjoint.f32` | `32x32x32x32` | `vdsp` | 22.425 | 7.832 | **2.86x** | **2.80x** | `dk=1.19e-7 adj=1.65e-7 drho=2.63e-8` |
| `gpu.nuclear.adjoint.f32` | `48x48x32x32` | `vdsp` | 43.319 | 11.836 | **3.66x** | **3.65x** | `dk=1.19e-7 adj=1.63e-7 drho=4.51e-8` |
| `gpu.nuclear.adjoint.f32` | `64x64x32x32` | `vdsp` | 72.396 | 15.932 | **4.54x** | **4.57x** | `dk=0.00e+00 adj=1.71e-7 drho=4.72e-8` |
| `gpu.nuclear.adjoint.f32` | `64x64x64x32` | `vdsp` | 127.252 | 27.495 | **4.63x** | **4.55x** | `dk=0.00e+00 adj=1.74e-7 drho=3.24e-8` |

Note on `MPSGraph` in `nuclear.hetero.deplete.f32`: `MPSGraph`'s batched `inverseOfTensor:` passes accuracy checks at `4096x16` (`11.94 s`) and `8192x16` (`23.14 s`)—over `7,000x` slower than `baremetal`'s SRAM CRAM-16 engine (`1.68 ms` and `3.17 ms`).

### 20-Shape Non-Default Prime/Odd Survey (`seed=181`, `20/20` Pass & Win)

| Case | Shapes Tested | Speedup Range | Check |
|---|---|---:|---|
| `gpu.nuclear.diff3d.f32` | `25x23x25`, `41x31x25`, `41x33x29` | **1.69x–2.68x** | pass |
| `nuclear.hetero.deplete.f32` | `2895x15`, `1303x25`, `281x33`, `569x53` | **1.75x–5.28x** | pass (`569x53` beats `lapack` by `5.28x` with `23x` tighter accuracy) |
| `nuclear.hetero.kinetics.f32` | `4353x275`, `4301x329`, `5023x331` | **1.39x–2.42x** | pass |
| `gpu.nuclear.nem3d.f32` | `37x25x19`, `43x19x27`, `35x41x25` | **4.38x–4.98x** | pass |
| `nuclear.hetero.subchannel.f32` | `6493x93`, `10425x65`, `7109x95`, `7743x43` | **1.11x–6.65x** | pass |
| `gpu.nuclear.adjoint.f32` | `39x25x17x23`, `35x35x25x9`, `25x27x25x21` | **1.45x–2.23x** | pass |

### Sustained Thermal Holds (`6 x 30s`, Continuous Execution)

| Pillar | Size | Mode | Calls in 30s | First 10s (ms) | Last 10s (ms) | Drift | End Rel L2 | Check |
|---|---|---|---:|---:|---:|---:|---:|---|
| `gpu.nuclear.diff3d.f32` | `64x64x64` | GPU | 1,500 | 20.009 | 19.987 | -0.11% | `1.59e-7` | PASS |
| `nuclear.hetero.deplete.f32` | `8192x32` | HETERO | 2,649 | 11.216 | 11.488 | +2.43% | `5.23e-8` | PASS |
| `nuclear.hetero.kinetics.f32` | `16384x512` | HETERO | 4,321 | 6.932 | 6.945 | +0.18% | `1.50e-5` | PASS |
| `gpu.nuclear.nem3d.f32` | `64x64x64` | GPU | 364 | 82.421 | 82.600 | +0.22% | `9.56e-6` | PASS |
| `nuclear.hetero.subchannel.f32` | `32768x128` | HETERO | 18,323 | 1.630 | 1.625 | -0.28% | `4.68e-7` | PASS |
| `gpu.nuclear.adjoint.f32` | `64x64x64x32` | GPU | 1,223 | 24.596 | 24.488 | -0.44% | `0.00e+00` | PASS |
