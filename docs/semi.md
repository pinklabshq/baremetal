# Semiconductor TCAD, Quantum Transport & Computational Lithography Engine (`semi`)

`baremetal` provides a self-contained semiconductor device-physics, quantum-transport, process-TCAD, hot-carrier Boltzmann, and computational-lithography engine in `include/baremetal/semi.h`, `src/cpu_semi.c`, and `src/gpu_semi.m`.

All CPU kernels run in normal-mode ARM64 NEON across the performance-core pool; all GPU kernels compile at runtime to Metal compute shaders under `MTLMathModeSafe`. `libbaremetal.dylib` has zero Apple compute framework dependencies (no `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`).

## Execution Modes and Unified-Memory `BM_SEMI_HETERO`

A GPU context (`bm_gpu_semi_create`) operates in one of four modes:

- `BM_SEMI_GPU`: executes on the Metal GPU (accepts both `MTLStorageModeShared` and `MTLStorageModePrivate` buffers).
- `BM_SEMI_CPU`: dispatches directly to the multi-threaded ARM64 NEON CPU engine on shared buffers.
- `BM_SEMI_HETERO`: partitions independent devices or carriers concurrently across the Metal GPU and 10-core NEON CPU on strict 128-byte cache-line-disjoint output boundaries (`lcm` of per-output alignment steps), falling back cleanly when buffers are private or no aligned interior cut exists.
- `BM_SEMI_AUTO`: selects `BM_SEMI_CPU`, `BM_SEMI_GPU`, or `BM_SEMI_HETERO` based on buffer storage mode and problem geometry.

`BM_SEMI_HETERO` maintains a shape-keyed warm-clock EMA calibration table guarded by a per-context mutex (`cal_lock`). Call 0 runs a warm-up interior split, call 1 probes warm GPU throughput before any CPU-only fallback is permitted, and solo CPU probes are rate-gated (`cpu_rate >= 0.35 * gpu_rate` and `gpu_frac < 0.70`). Every 64 calls a periodic recalibration refreshes the split fraction, and `bm_gpu_semi_set_split` lets callers override the GPU share explicitly in `(0, 1)`.

All six operations also expose `bm_gpu_semi_*_f32_encode` entry points that encode validation, solver dispatches, and an optional 8-word device summary into a caller-supplied `MTLCommandBuffer` with arbitrary 4-byte-aligned buffer offsets.

## Error Priority and Safety Contract

Every CPU, synchronous GPU, and `_encode` entry point enforces the same deterministic status hierarchy:

1. `BM_ERR_ARG`: null required pointers, invalid dimensions/enums/flags, non-4-byte buffer offsets, Metal device mismatches (`buf.device != ctx->dev`, `cb.device != ctx->dev`), 32-bit offset wrap or buffer range overruns (checked on required and active optional buffers before any CPU fallback), and input/output overlap.
2. `BM_ERR_NONFINITE`: any NaN or Inf in parameters or input arrays, strictly taking precedence over range errors even on `MTLStorageModePrivate` buffers and when `info == NULL`.
3. `BM_ERR_RANGE`: out-of-domain finite values (negative dopant density, negative optical weights, non-positive physical constants). Downstream GPU kernels check the shared status flag and return immediately whenever validation flags `ST_NONFINITE | ST_RANGE`.

## The Six Physics Pillars

### 1. 2D Scharfetter-Gummel Nonlinear Drift-Diffusion (`bm_{cpu,gpu}_semi_drift_diff_f32`)

Solves coupled 2D semiconductor Poisson and electron/hole continuity equations on an $N_x \times N_y$ grid inside a single Metal command buffer:

$$\nabla \cdot (\varepsilon \nabla \psi) = -q(p - n + N_D^+ - N_A^-), \qquad \nabla \cdot \mathbf{J}_n = q R(n, p), \qquad \nabla \cdot \mathbf{J}_p = -q R(n, p)$$

Edge currents use singularity-guarded Scharfetter-Gummel Bernoulli fluxes $B(x) = x / (e^x - 1)$ (4-term Taylor series for $|x| < 10^{-4}$ and overflow-guarded exponentials for $|x| > 80$), Caughey-Thomas field-dependent mobility $\mu(E) = \mu_0 / (1 + (E / E_c)^\beta)^{1/\beta}$, and combined Shockley-Read-Hall plus Auger recombination $R = (np - n_i^2)(\tau_p(n+n_i) + \tau_n(p+n_i))^{-1} + (C_n n + C_p p)(np - n_i^2)$. Coupled Bank-Rose damped Gummel iterations alternate Red-Black SOR Poisson sweeps (with exponential Boltzmann carrier updates clamped by `damp_max_vt`) and Red-Black continuity sweeps.

**Verified proofs:**
- Thermal equilibrium ($V = 0$): $np = n_i^2$ and terminal current residual $< 10^{-5}$.
- Abrupt p-n junction built-in potential $V_{bi} = V_T \ln(N_A N_D / n_i^2)$ and depletion width match analytical theory.
- Forward-bias Shockley diode sweep ($0.44\text{–}0.56\text{ V}$) exhibits exponential $I\text{–}V$ ideality $n \approx 0.95$ with Kirchhoff terminal current conservation $|J_L - J_R| / |J| < 0.1\%$.

### 2. Batched 1D Schrodinger-Poisson Subband Solver (`bm_{cpu,gpu}_semi_schrodinger_poisson_f32`)

Solves $B$ independent 1D effective-mass quantum-well / MOS inversion stacks simultaneously for the lowest $K \le 32$ eigenpairs $(E_k, \phi_k)$ of the symmetric tridiagonal Hamiltonian $H = -t_0 \Delta_z + (V_0(z) - q\psi(z))$ with $t_0 = \hbar^2 / (2 m^* \Delta z^2)$, 2D Fermi-Dirac sheet densities:

$$n_k = \frac{g_v m_{\mathrm{dos}} k_B T}{\pi \hbar^2} \ln\!\left(1 + \exp\!\frac{E_F - E_k}{k_B T}\right)$$

and under-relaxed exact $O(N_z)$ closed-form Thomas 1D Poisson updates. On the GPU, one 32-thread simdgroup solves each device in threadgroup SRAM using double-float (`df2`, 48-bit significand) arithmetic: 20-step single-precision Sturm bisection followed by guarded `df2` Sturm refinement, parallel tiled `df2` shifted tridiagonal LU inverse iteration with partial pivoting, parallel Modified Gram-Schmidt orthonormalization, `simd_shuffle_xor` `df2` Rayleigh quotients, and `df2` Thomas Poisson integration.

**Verified proofs:**
- Infinite square-well eigenvalues match $E_k = 2 t_0 (1 - \cos(\pi k / (N_z + 1)))$ to $< 10^{-5}$.
- Triangular well energies match analytical Airy zeros $a_k$ and eigenfunctions satisfy $\|\Phi^T \Phi - I\|_\infty < 10^{-5}$.
- Self-consistent Poisson residual converges below `tol_ev` with `< 5e-5` parity across 1T, 10T, GPU, HETERO, and AUTO.

### 3. Batched NEGF Ballistic Quantum Transport (`bm_{cpu,gpu}_semi_negf_rgf_f32`)

Evaluates transmission $T(E)$, local density of states $\mathrm{LDOS}(z, E)$, carrier density $n(z)$, and Landauer-Buttiker current $I_{ds} = \frac{g_s q^2}{h}\int T(E)(f_L(E) - f_R(E))\,dE$ across $B$ devices and $N_E$ energies. Semi-infinite 1D tight-binding lead self-energies $\Sigma_{L,R}(E)$ are computed in closed form with explicit causal branch selection ($\operatorname{Im} \Sigma \le 0$).

Each 32-thread GPU simdgroup processes one 32-energy tile of one device in SRAM using an $O(N_z)$ 3-pass checkpointed Recursive Green's Function (`RGF`) algorithm (saving left/right surface Green's function checkpoints every 8 sites in `ckpt[32][32]`) with log-magnitude accumulation to prevent underflow in deep tunneling barriers.

**Verified proofs:**
- Rectangular barrier $T(E)$ matches a pure-`double` transfer-matrix reference to $< 10^{-5}$.
- Unitarity $0 \le T(E) \le 1 + 10^{-5}$ and time-reversal symmetry $T_{L\to R}(E) = T_{R\to L}(E)$ hold across all energies.
- Symmetric double-barrier resonant tunneling produces Fabry-Perot transmission peaks $T(E_r) > 0.99$.

### 4. 2D/3D Nonlinear Fickian Dopant Diffusion & LSS Ion Implantation (`bm_{cpu,gpu}_semi_dopant_diff_f32`)

Evaluates multi-energy Lindhard-Scharff-Schiott (LSS) joined-half-Gaussian implantation profiles with lateral masking and advances conservative finite-volume concentration-dependent diffusion:

$$\frac{\partial C}{\partial t} = \nabla \cdot \bigl(D(C)\,\nabla C\bigr), \qquad D(C) = D_0\left(1 + \beta\frac{C}{n_i} + \gamma\left(\frac{C}{n_i}\right)^2\right)$$

with reflecting (Neumann), oxide-segregation (Robin), or constant-surface (Dirichlet) boundary conditions inside a single Metal command buffer. The GPU kernel uses 2.5D $Z$-streaming over $16 \times 16$ $XY$ tiles with shared-memory halo caching of both concentration `sm[18][18]` and precomputed diffusivity `sm_d[18][18]`, reducing DRAM reads to one streaming pass per step.

**Verified proofs:**
- Constant-$D$ 1D/2D/3D Gaussian spreading and semi-infinite Dirichlet `erfc` profiles match analytical solutions to $< 10^{-4}$.
- Zero-flux Neumann walls conserve total integrated dopant dose to $< 10^{-5}$ with strict $C \ge 0$ positivity.

### 5. Bit-Identical Philox4x32-10 Ensemble Monte Carlo (`bm_{cpu,gpu}_semi_emc_f32`)

Simulates $N_p$ carriers over $T$ timesteps in non-parabolic $\alpha$-Kane silicon bands $\gamma(k) = \frac{\hbar^2 k^2}{2 m^*} = E(1 + \alpha E)$ under uniform or piecewise-linear tabular electric fields, with acoustic deformation-potential, two-mode detailed-balance optical phonon emission/absorption, and Brooks-Herring ionized-impurity scattering via Rees self-scattering rejection driven by deterministic counter-based Philox4x32-10.

Because Metal `MTLMathModeSafe` permits up to 2.5 ULP on `fdiv` and 3 ULP on `fsqrt` whereas ARM64 `fdiv`/`fsqrt` are 0.5 ULP, both CPU (`src/cpu_semi.c`) and Metal (`src/gpu_semi.m`) execute identical deterministic IEEE-754 FMA-only polynomial/Newton-Raphson implementations (`div_det`, `sqrt_det`, `logf_det`, `sincos_u01_det`), guaranteeing literal `memcmp == 0` bit-identical trajectories across CPU 1T, 10T, Metal GPU, and `BM_SEMI_HETERO`.

**Verified proofs:**
- Zero-field Maxwell-Boltzmann equipartition converges to $\langle E \rangle = \frac{3}{2} k_B T$.
- Low-field diffusivity/mobility obeys the Einstein relation $D / \mu \approx k_B T / q$ and high-field sweeps ($5\text{–}150\text{ kV/cm}$) exhibit monotone drift-velocity saturation ($\mu_{\mathrm{hi}} / \mu_{\mathrm{lo}} \approx 0.32$).
- Exact `0` bit-mismatches across 1T, 10T, Metal GPU, and `BM_SEMI_HETERO`.

### 6. Hopkins SOCS Photolithography & Adjoint Inverse OPC (`bm_{cpu,gpu}_semi_litho_opc_f32`)

Simulates $K$-mode Sum-of-Coherent-Systems (SOCS) partially coherent aerial image intensity, sigmoid resist contours, and $S$ steps of exact adjoint gradient-descent Optical Proximity Correction (OPC) with periodic Tikhonov Laplacian regularization inside a single Metal command buffer:

$$I(x, y) = \sum_{k=1}^{K} \mu_k \left|\mathcal{F}^{-1}\bigl\{H_k \cdot \mathcal{F}\{M\}\bigr\}\right|^2, \qquad R = \sigma\bigl(\alpha(I - t_r)\bigr)$$

$$\nabla_M \mathcal{L} = 2 \operatorname{Re}\!\left[\mathcal{F}^{-1}\!\left\{\sum_{k=1}^{K} \mu_k H_k^* \cdot \mathcal{F}\bigl\{g_I \cdot E_k\bigr\}\right\}\right] - \lambda \nabla^2 M, \qquad g_I = \alpha (R - T) R (1 - R)$$

On the GPU, each OPC step runs in **6 zero-transpose compute dispatches** using mixed radix-4/8/16 Stockham 1D FFTs with bank-conflict-free swizzled SRAM (`swz16`) and constant-cache twiddle tables. Pass 4 fuses all-$K$ column IFFTs, aerial/resist evaluation, $g_I$ register synthesis, and commutative adjoint column FFTs $\mathcal{F}_y\{g_I E_k\}$ in place; Pass 5 executes a 100% row-coalesced fused kernel over all $K$ modes ($\mathcal{F}_x$, $\sum_k \mu_k H_k^* G_k$, and $\mathcal{F}_x^{-1}$); Pass 6 finishes $\mathcal{F}_y^{-1}$, Tikhonov Laplacian, and mask update.

**Verified proofs:**
- SOCS aerial image matches pure-`double` direct convolution and satisfies Parseval intensity conservation to $< 10^{-5}$.
- Analytical adjoint OPC mask gradient matches central finite differences to $< 10^{-4}$.
- Objective loss $\mathcal{L}(M^{(s)})$ decreases monotonically across OPC iterations.

## Benchmarks on Apple M4 Pro (`Mac16,7`)

Measured on Apple M4 Pro (10 P + 4 E cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, macOS 27.2) via `bm vs <case> --cold --reps 3` against the fastest passing candidate among Apple `MPSGraph` (`ex1/ex0/l1/l0` with and without event sync), Accelerate `$NEWLAPACK` (`sstevd_`) / `vDSP` / `vForce` + 10-core GCD, and zero-malloc 10-core GCD.

### Head-to-Head Default Shapes (`--cold --reps 3`, 24/24 Hot + 24/24 Cold Pass)

| Case | Size | Best Base | Hot Base (ms) | Hot Ours (ms) | Hot Speedup | Cold Speedup | Accuracy (Ours) |
|---|---|---|---:|---:|---:|---:|---|
| `gpu.semi.drift_diff.f32` | `128x128x16` | `vforce` | 17.617 | 1.574 | **11.19x** | **10.80x** | `psi=2.1e-7 n=4.6e-6` |
| `gpu.semi.drift_diff.f32` | `256x128x16` | `gcd10` | 18.966 | 2.046 | **9.27x** | **10.68x** | `psi=1.1e-7 n=3.0e-6` |
| `gpu.semi.drift_diff.f32` | `256x256x16` | `vforce` | 24.664 | 2.992 | **8.24x** | **10.19x** | `psi=9.8e-8 n=3.7e-6` |
| `gpu.semi.drift_diff.f32` | `512x256x16` | `vforce` | 45.586 | 4.700 | **9.70x** | **7.41x** | `psi=1.0e-7 n=3.8e-6` |
| `semi.hetero.schrodinger_poisson.f32` | `128x64x8` | `lapack` | 7.286 | 4.168 | **1.75x** | **1.72x** | `E=9.8e-8 psi=9.2e-8` |
| `semi.hetero.schrodinger_poisson.f32` | `256x64x8` | `lapack` | 14.417 | 6.840 | **2.11x** | **2.12x** | `E=9.5e-8 psi=1.0e-7` |
| `semi.hetero.schrodinger_poisson.f32` | `512x64x8` | `lapack` | 28.833 | 12.068 | **2.39x** | **2.39x** | `E=9.5e-8 psi=1.0e-7` |
| `semi.hetero.schrodinger_poisson.f32` | `512x128x8` | `lapack` | 99.491 | 30.259 | **3.29x** | **3.16x** | `E=6.0e-8 psi=5.2e-8` |
| `semi.hetero.negf_rgf.f32` | `16x256x64` | `vforce` | 1.256 | 0.581 | **2.16x** | **2.11x** | `T=1.4e-6 I=4.9e-7` |
| `semi.hetero.negf_rgf.f32` | `32x256x64` | `gcd10` | 2.508 | 0.411 | **6.10x** | **3.85x** | `T=1.4e-6 I=5.0e-7` |
| `semi.hetero.negf_rgf.f32` | `64x256x128` | `vforce` | 8.676 | 0.765 | **11.34x** | **7.73x** | `T=3.5e-6 I=5.3e-7` |
| `semi.hetero.negf_rgf.f32` | `64x512x128` | `gcd10` | 17.989 | 1.323 | **13.60x** | **12.78x** | `T=2.8e-6 I=4.9e-7` |
| `gpu.semi.dopant_diff.f32` | `64x64x64x16` | `ex1.ev` | 2.304 | 0.592 | **3.89x** | **4.10x** | `C=2.2e-8` (60.2 GB/s) |
| `gpu.semi.dopant_diff.f32` | `96x96x64x16` | `ex1.ev` | 4.211 | 1.022 | **4.12x** | **4.07x** | `C=2.2e-8` (78.5 GB/s) |
| `gpu.semi.dopant_diff.f32` | `128x128x64x16` | `vdsp` | 7.098 | 1.613 | **4.40x** | **3.94x** | `C=2.2e-8` (88.4 GB/s) |
| `gpu.semi.dopant_diff.f32` | `128x128x128x16` | `vdsp` | 13.885 | 3.018 | **4.60x** | **4.50x** | `C=1.8e-8` (94.5 GB/s) |
| `semi.hetero.emc.f32` | `65536x64` | `gcd10` | 18.968 | 2.440 | **7.77x** | **4.91x** | `bit_mism=0` |
| `semi.hetero.emc.f32` | `131072x64` | `gcd10` | 37.876 | 4.689 | **8.08x** | **6.64x** | `bit_mism=0` |
| `semi.hetero.emc.f32` | `262144x64` | `gcd10` | 77.021 | 9.132 | **8.43x** | **8.79x** | `bit_mism=0` |
| `semi.hetero.emc.f32` | `524288x64` | `gcd10` | 152.142 | 17.062 | **8.92x** | **8.75x** | `bit_mism=0` |
| `gpu.semi.litho_opc.f32` | `256x8x8` | `ex1.ev` | 1.918 | 1.834 | **1.05x** | **1.04x** | `M=5.3e-8 I=8.3e-8` |
| `gpu.semi.litho_opc.f32` | `512x8x8` | `l1.ev` | 8.654 | 6.249 | **1.38x** | **1.39x** | `M=4.7e-8 I=8.9e-8` |
| `gpu.semi.litho_opc.f32` | `512x16x8` | `ex1.ev` | 18.377 | 12.393 | **1.48x** | **1.47x** | `M=5.0e-8 I=1.1e-7` |
| `gpu.semi.litho_opc.f32` | `1024x8x8` | `ex1.ev` | 43.906 | 26.641 | **1.65x** | **1.61x** | `M=3.9e-8 I=9.5e-8` |

### 20-Shape Non-Default Prime/Odd Survey (`20/20` Pass & Win)

| Case | Shapes Tested | Speedup Range | Check |
|---|---|---:|---|
| `gpu.semi.drift_diff.f32` | `97x83x11`, `131x97x13`, `193x127x11`, `257x191x9` | **9.43x–10.67x** | pass |
| `semi.hetero.schrodinger_poisson.f32` | `97x47x5`, `163x53x7`, `211x73x9` | **1.14x–2.16x** | pass |
| `semi.hetero.negf_rgf.f32` | `19x197x53`, `29x223x71`, `43x181x89`, `53x263x61` | **1.60x–5.56x** | pass |
| `gpu.semi.dopant_diff.f32` | `47x53x43x11`, `71x67x53x13`, `83x79x61x11` | **3.95x–5.75x** | pass |
| `semi.hetero.emc.f32` | `49999x53`, `99991x47`, `199999x59` | **6.31x–9.19x** | pass (`bit_mism=0`) |
| `gpu.semi.litho_opc.f32` | `128x5x5`, `256x7x7`, `512x11x5` | **1.04x–1.39x** | pass |

### Sustained Thermal Holds (`6 x 30s`, Continuous Execution)

| Pillar | Size | Mode | Calls in 30s | Median (ms) | First 5s vs Last 5s Drift | Errors | End Accuracy |
|---|---|---|---:|---:|---:|---:|---|
| `gpu.semi.drift_diff.f32` | `256x256x16` | GPU | 12,005 | 2.494 | -0.16% | 0 | `9.91e-6` |
| `semi.hetero.schrodinger_poisson.f32` | `256x64x8` | HETERO | 2,393 | 12.839 | +0.01% | 0 | `3.57e-7` |
| `semi.hetero.negf_rgf.f32` | `64x256x128` | HETERO | 39,165 | 0.685 | +5.67% | 0 | `4.28e-5` |
| `gpu.semi.dopant_diff.f32` | `128x128x64x16` | GPU | 16,732 | 1.737 | -3.34% | 0 | `8.55e-8` (77.3 GB/s) |
| `semi.hetero.emc.f32` | `262144x64` | HETERO | 5,757 | 4.129 | +3.04% | 0 | `bit_mism=0` |
| `gpu.semi.litho_opc.f32` | `512x8x8` | GPU | 4,185 | 6.914 | -8.79% | 0 | `2.67e-5` |
