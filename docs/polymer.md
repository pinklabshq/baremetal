# Computational Polymer Physics Engine (`polymer`)

`polymer` provides six self-contained computational polymer physics, soft matter, and viscoelastic rheology engines across 10-core pure normal-mode ARM64 NEON CPU (`src/cpu_polymer.c`), 20-core runtime-compiled Metal GPU (`src/gpu_polymer.m`, `MTLMathModeSafe`), and zero-copy unified-memory `BM_POLYMER_HETERO` for Apple Silicon. `libbaremetal.dylib` links zero Apple compute frameworks (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, and `CoreML` are completely absent).

## Architecture

- **CPU path (`src/cpu_polymer.c`):** Pure C11 with normal-mode ARM64 NEON (`vfmaq_f32`, `vrecpeq_f32`/`vrecpsq_f32`, and vectorized `exp`/`log` approximations that restore IEEE-754 special values via `vbslq_f32`) and zero SME/SVE instructions. Independent batched workloads dispatch across the persistent P-core thread pool (`bm_sme_pool_run`) using a lock-protected thread-local scratch arena (`pl_scratch_alloc`) to keep pthread stacks well below macOS limits.
- **GPU path (`src/gpu_polymer.m`):** Runtime-compiled MSL 3.0 compute shaders under `MTLMathModeSafe` with zero dynamic-indexed `thread` arrays on Apple G16 GPU:
  - **SCFT (`k_scft_prop_64x64_simd` & dual-direction `128x128`/`256x256`):** `64x64` 2D grids execute forward and backward propagators in register-only SIMD-shuffle DIT+DIF 32/64-point FFTs (`2` threadgroup barriers per contour step, zero bank conflicts on `64 x 33` complex planes). Larger 2D grids (`128x128`, `256x256`) run parallel dual-direction (`grid.y = 2`) R2C X-FFT, Y-FFT diffusion, and C2R X-IFFT with bit-shift butterfly indexing (zero integer divisions) and a fused single-pass `k_scft_combine_dens` Simpson integrator. Anderson saddle-point mixing uses deterministic 48-bit `Df2` (Dekker/Knuth double-float) tree Gram reductions (`k_scft_and_gram`) and `Df2` Gaussian elimination (`k_scft_and_solve`) with zero float atomics.
  - **Flory-Huggins (`k_flory_m4` & `k_flory_sram`):** `M = 4` systems execute in pure `float4` registers (zero TG-SRAM, hardware `dot`, fully unrolled 4x4 symmetrically diagonally-equilibrated Cholesky) with signed `(xa, -xb)` minority-phase encoding preserving 24-bit precision down to `1e-14 * phi0`. General `M` systems (`M <= 16`) use TG-SRAM Newton solves (caching `chi` in TG-SRAM for `M <= 6` and keeping a compact `7m + 2m^2` per-thread layout for `M >= 7` to sustain 2-TG/core occupancy).
  - **Safety & synchronization:** Multi-simdgroup kernels guard early returns uniformly via `tid == 0 -> tg_skip[0] + threadgroup_barrier(mem_threadgroup)`. Cross-simdgroup device-memory producer-consumer steps synchronize with `threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)`. Scratch buffers are pooled with `MTLSharedEvent` synchronization (zero `addCompletedHandler`).
- **Whole-machine `BM_POLYMER_HETERO`:** Splits independent bead-spring chains, Flory-Huggins phase-diagram points, rheology sweeps, WLC force-extension ensembles, and constitutive tensor trajectories across GPU `[0, split)` and CPU `[split, B)` strictly on **128-byte cache-line-disjoint output boundaries** across all active output buffers (gating in-place mutable buffers against concurrent read/write overlap), falling back cleanly when no aligned split exists. DVFS-ramp-safe shape-keyed warm-clock EMA calibration (`have_hw_gpu_ns`) warms both devices at `0.75` on call 0, keeps `>= 65%` GPU on call 1 to ramp G16 DVFS while measuring warm CPU rate, probes warm GPU-alone on call 2, runs the calibrated split on call 3, probes CPU-alone on call 4 only when `cpu_rate >= 3.0 * gpu_rate && gpu_frac <= 0.25`, invalidates stale cold `gpu_solo_ns` and bypasses hysteresis on `> 1.25x` upward DVFS snaps, recalibrates every 64 calls, and honors `bm_gpu_polymer_set_split` under `ctx->cal_lock`.
- **Composable single-CB `_encode` APIs:** All six pillars provide `bm_gpu_polymer_*_f32_encode` accepting an external `MTLCommandBuffer`, arbitrary 4-byte-aligned sub-buffer offsets (`bm_polymer_buf{buf, off}` guarded against 32-bit shader-offset wraparound), and an optional 48-byte `summary` buffer (`BM_POLYMER_SUMMARY_WORDS = 12`), with zero CPU-peeking of shared input buffers.
- **Numerical & IEEE-754 parity:** Positive parameters and derived products enforce `v >= FLT_MIN` (`1.17549435e-38f`) identically on CPU and GPU, closing Apple G16 FP32 subnormal flush-to-zero divergence. Critical divisions use direct `/ x`, `!isfinite` is checked explicitly before `fmax`/`clamp`/NEON `vminq`/`vmaxq` and on every optional output array, and error precedence is strictly `BM_ERR_NONFINITE > BM_ERR_RANGE`.

## Six Physics Pillars & Analytical Verification

### 1. Kremer-Grest Coarse-Grained Bead-Spring Polymer MD
- **APIs:** `bm_{cpu,gpu}_polymer_beadspring_f32`, `bm_gpu_polymer_beadspring_f32_encode`
- **Formulation:** Evolves batched coarse-grained chains with FENE anharmonic bonds $U_{\text{FENE}}(r) = -\frac{1}{2} k R_0^2 \ln(1 - r^2 / R_0^2)$, optional harmonic bonds, purely repulsive WCA truncated Lennard-Jones excluded volume via periodic minimum-image cell lists, Kratky-Porod 3-bead bending $U_b = \kappa (1 - \cos\theta)$, and Velocity-Verlet (`gamma_lang == 0`) or BAOAB Langevin integration with bit-identical Philox4x32-10 Gaussian noise. Outputs final positions/velocities, $\langle R_e^2 \rangle$, $\langle R_g^2 \rangle$, kinetic temperature, potential/total energy, virial pressure, and optional symmetric 6-component virial stress tensor `{S_xx, S_yy, S_zz, S_xy, S_xz, S_yz}`.
- **Verified identities (`tests/test_polymer.m`):** Ideal-chain Gaussian statistics ($\langle R_e^2 \rangle = (N - 1) b^2$, $\langle R_g^2 \rangle = \frac{1}{6} N b^2$) and Porod-Kratky semiflexible $\langle R_e^2 \rangle = 2 L l_p [1 - (l_p / L)(1 - e^{-L/l_p})]$ (`< 1e-3`), microcanonical (`gamma_lang = 0`) energy and linear/angular momentum conservation ($\Delta E / E_0 < 10^{-4}$, $\|\sum \mathbf{F}_i\|_\infty < 10^{-5}$), central finite-difference force-energy gradient parity (`< 1e-5`), BAOAB equipartition temperature ($2 K / (3 N k_B) = T$), and bit-consistent `1T == 10T == GPU == HETERO == AUTO` parity vs pure-`double` reference (`< 1e-5`).

### 2. Single-CB 2D/3D Self-Consistent Field Theory (`SCFT`) AB-Diblock Copolymer
- **APIs:** `bm_{cpu,gpu}_polymer_scft_f32`, `bm_gpu_polymer_scft_f32_encode`
- **Formulation:** Solves the modified diffusion equation $\partial_s q(\mathbf{r}, s) = \frac{b^2 N}{6} \nabla^2 q - w(\mathbf{r}, s) q$ for AB diblock copolymers ($f_A \in (0, 1)$, $\chi N$) inside a single `MTLCommandBuffer` using custom Apple-free Radix-4/2 pseudo-spectral Baker-Campbell-Hausdorff splitting for forward $q$ and backward $q^\dagger$ propagators, Simpson-rule segment density integration $\phi_A(\mathbf{r}), \phi_B(\mathbf{r})$, partition function $Q$, free energy $F / (n k_B T)$, and Anderson-accelerated saddle-point iteration.
- **Verified identities:** Homogeneous disordered-state free energy $F_{\text{hom}} = \chi N f_A (1 - f_A)$ (`< 1e-6`), spatial incompressibility and volume-fraction conservation ($\frac{1}{V} \int \phi_A\, dV = f_A$, $\max |\phi_A + \phi_B - 1| < 10^{-5}$), Leibler weak-segregation critical point ($\chi N < 10.495$ decays to homogeneous; $\chi N > 10.495$ at $f_A = 0.5$ spontaneously forms lamellar microdomains with $F_{\text{lam}} < F_{\text{hom}}$), propagator adjoint symmetry $Q(s) = \frac{1}{V} \int q(\mathbf{r}, s) q^\dagger(\mathbf{r}, 1 - s)\, dV = Q$ (`< 1e-5`), and pure-`double` / cross-backend parity (`< 1e-4`).

### 3. Batched Multicomponent Flory-Huggins Phase Equilibria
- **APIs:** `bm_{cpu,gpu}_polymer_flory_f32`, `bm_gpu_polymer_flory_f32_encode`
- **Formulation:** Evaluates batched $M$-component Flory-Huggins free-energy density $f(\boldsymbol{\phi}) = \sum_i \frac{\phi_i}{N_i} \ln\phi_i + \frac{1}{2} \sum_{i,j} \chi_{ij} \phi_i \phi_j$, exact chemical potentials $\mu_i / N_i$, osmotic pressure $\Pi$, reduced simplex Hessian $\mathbf{H} = \nabla^2 f_{\text{red}}$ with minimum eigenvalue $\lambda_{\min}$ (exact spinodal test), and damped Newton two-phase binodal coexistence ($\mu_i^\alpha = \mu_i^\beta$, $\Pi^\alpha = \Pi^\beta$, $\theta \boldsymbol{\phi}^\alpha + (1 - \theta)\boldsymbol{\phi}^\beta = \boldsymbol{\phi}^0$) using symmetric diagonal equilibration $D_i = 1 / \sqrt{\max(|H_{ii}|, 10^{-12})}$.
- **Verified identities:** Binary analytical critical point $\phi_c = \frac{\sqrt{N_2}}{\sqrt{N_1} + \sqrt{N_2}}$ and $\chi_c = \frac{1}{2}(\frac{1}{\sqrt{N_1}} + \frac{1}{\sqrt{N_2}})^2$ (`< 1e-6`), symmetric binary binodal $\chi N = \frac{1}{1 - 2\phi} \ln\frac{1 - \phi}{\phi}$ (`< 1e-5`), Gibbs-Duhem and common-tangent equilibrium ($\|\boldsymbol{\mu}^\alpha - \boldsymbol{\mu}^\beta\|_\infty < 10^{-5}$, $|\Pi^\alpha - \Pi^\beta| < 10^{-5}$, mass conservation), strict free-energy descent $F_{\text{2-phase}} \le F_{\text{1-phase}}$, and cross-backend parity (`< 1e-5`).

### 4. Batched Rouse, Zimm & Doi-Edwards / Likhtman-McLeish Linear Viscoelasticity
- **APIs:** `bm_{cpu,gpu}_polymer_rheology_f32`, `bm_gpu_polymer_rheology_f32_encode`
- **Formulation:** Computes batched stress relaxation modulus $G(t)$, storage & loss moduli $G'(\omega), G''(\omega)$, complex viscosity $|\eta^*(\omega)|$, zero-shear viscosity $\eta_0$, and steady-state recoverable compliance $J_e^0$ across frequency/time sweeps for exact normal-mode Rouse chains, pre-averaged Oseen-tensor Zimm chains, and entangled Doi-Edwards reptation + contour-length fluctuation (CLF) + constraint release (double-reptation) tube models.
- **Verified identities:** Exact Rouse spectrum $G_{\text{Rouse}}(t) = \frac{\rho R T}{M} \sum_{p=1}^{P} e^{-2 t / \tau_p}$, $\eta_0 = \frac{\rho R T}{M} \sum \frac{\tau_p}{2}$, high-frequency scaling $G'(\omega) = G''(\omega) \propto \omega^{1/2}$ (`< 1e-5`), terminal Maxwell limits ($G' \propto \omega^2$, $G'' \propto \eta_0 \omega$), Doi-Edwards pure-reptation closed-form sum $\mu(t) = \frac{8}{\pi^2}\sum_{p\text{ odd}} p^{-2} e^{-p^2 t / \tau_d}$ with $\eta_0 = \frac{\pi^2}{12} G_e \tau_d$ (`< 1e-5`), strict positivity and complete monotonicity of $G(t)$, and cross-backend parity (`< 1e-5`).

### 5. Batched Semiflexible WLC, Extensible Bouchiat eWLC & Inverse-Langevin FJC
- **APIs:** `bm_{cpu,gpu}_polymer_wlc_f32`, `bm_gpu_polymer_wlc_f32_encode`
- **Formulation:** Evaluates batched forward force $f(z / L)$, inverse extension $z(f) / L$, differential compliance $dz / df$, thermodynamic work $\int f\, dz$, and Odijk-Skolnick-Fixman electrostatic persistence $l_p = l_{p,0} + l_B / (4 \kappa_D^2 b_{\text{eff}}^2)$ with Manning counterion condensation ($b_{\text{eff}} = \max(b, l_B)$) for Marko-Siggia WLC, Bouchiat 7th-order extensible eWLC, and Newton-polished Padé inverse-Langevin FJC ($\mathcal{L}^{-1}(x)$).
- **Verified identities:** Low-force entropic spring asymptote $f \approx \frac{3 k_B T}{2 l_p}\frac{z}{L}$ and high-force asymptote $1 - z/L \approx \frac{1}{2}\sqrt{k_B T / (f l_p)}$ (`< 1e-5`), forward-inverse identity $z(f(z)) = z$ and $f(z(f)) = f$ (`< 1e-6`), Langevin identity $\coth(u) - 1/u = x$ (`< 1e-6`), thermodynamic work derivative $dW / dz = f(z)$ (`< 1e-5`), Manning condensation threshold $\xi = l_B / b > 1 \implies f_{\text{cond}} = 1 - 1 / \xi$, and cross-backend parity (`< 1e-5`).

### 6. Batched Nonlinear Viscoelastic Melt Constitutive ODE Integrator
- **APIs:** `bm_{cpu,gpu}_polymer_constitutive_f32`, `bm_gpu_polymer_constitutive_f32_encode`
- **Formulation:** Integrates batched symmetric positive-definite (`SPD`) $3 \times 3$ conformation tensors $\mathbf{A}(t)$ (6 packed symmetric entries) under steady shear, uniaxial/planar extensional flow, or LAOS oscillatory velocity gradients $\mathbf{L}(t)$ via Fattal-Kupferman log-conformation ($\boldsymbol{\Psi} = \ln\mathbf{A}$) RK4 evolution for Oldroyd-B, Giesekus, FENE-P, and Rolie-Poly entangled stretch-orientation models, guaranteeing $\mathbf{A}(t) \succ \mathbf{0}$ at arbitrarily high Weissenberg numbers ($\text{Wi} \gg 1$).
- **Verified identities:** Analytical Oldroyd-B startup shear ($\tau_{xy}(t) = \eta_p \dot{\gamma}(1 - e^{-t/\lambda})$, $N_1(t) = 2 \eta_p \lambda \dot{\gamma}^2 [1 - (1 + t/\lambda) e^{-t/\lambda}]$) and uniaxial extensional growth for $\text{Wi} < 0.5$ (`< 1e-5`), steady-state Giesekus shear-thinning viscosity and negative $N_2 / N_1 \in (-0.5, 0)$ matching the exact algebraic steady solution (`< 1e-5`), FENE-P finite-extensibility bound $\operatorname{tr}(\mathbf{A}) < L_{\max}^2$, strict SPD invariant $\lambda_{\min}(\mathbf{A}) > 0$ at $\text{Wi} = 100$, and cross-backend parity (`< 1e-5`).

## M4 Pro Benchmark Results (`Mac16,7`, 24 GiB, macOS 27.2)

### Hold 1: Head-to-Head `bm vs --cold --reps 3` (All 6 Cases, 24 Default Sizes)

Every Apple baseline in `tools/bm/vs_polymer.m` is 100% independent of `libbaremetal` (`Accelerate` `vForce`, `vDSP_fft2d`, `$NEWLAPACK`, `cblas_sgemm`, Apple `MPSGraph` across `exL1/exL0/L1/L0 + .ev`, and zero-malloc 10-core GCD). `ratio = base_ns / ours_ns` (`> 1` means `baremetal` is faster). All 24 default sizes (`48/48` hot + cold) win and pass verification, and all `12/12` `--corrupt base/ours` fault-injection checks fail with `rc = 1`.

| Case | Size | Fastest Passing Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours `rel_l2` vs Ref |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `polymer.hetero.beadspring.f32` | `128x128x16` | `vforce.10c` / `gcd.10c` | 4.591 | 0.902 | **5.09x** | 4.477 | 0.937 | **4.78x** | `1.92e-5` |
| `polymer.hetero.beadspring.f32` | `256x128x16` | `gcd.10c` / `vforce.10c` | 7.727 | 1.482 | **5.21x** | 8.118 | 1.494 | **5.44x** | `2.09e-5` |
| `polymer.hetero.beadspring.f32` | `512x128x16` | `gcd.10c` | 18.601 | 2.481 | **7.50x** | 16.058 | 2.435 | **6.59x** | `1.89e-5` |
| `polymer.hetero.beadspring.f32` | `512x256x16` | `gcd.10c` / `vforce.10c` | 47.556 | 6.534 | **7.28x** | 48.783 | 6.575 | **7.42x** | `2.48e-5` |
| `gpu.polymer.scft.f32` | `64x64x32x8` | `vdsp.10c` | 4.831 | 2.891 | **1.67x** | 4.797 | 2.854 | **1.68x** | `3.51e-4` |
| `gpu.polymer.scft.f32` | `128x128x32x8` | `vdsp.10c` | 22.522 | 5.853 | **3.85x** | 22.382 | 6.045 | **3.70x** | `5.88e-4` |
| `gpu.polymer.scft.f32` | `128x128x64x8` | `vdsp.10c` / `mpsg.exl1` | 42.528 | 9.405 | **4.52x** | 37.587 | 9.325 | **4.03x** | `1.47e-3` |
| `gpu.polymer.scft.f32` | `256x256x32x4` | `mpsg.exl0` / `mpsg.exl1` | 17.570 | 9.787 | **1.80x** | 19.395 | 9.690 | **2.00x** | `4.23e-4` |
| `polymer.hetero.flory.f32` | `8192x4` | `gcd.10c` | 1.943 | 0.484 | **4.01x** | 1.915 | 0.673 | **2.85x** | `7.03e-5` |
| `polymer.hetero.flory.f32` | `16384x4` | `gcd.10c` | 3.878 | 0.669 | **5.80x** | 4.135 | 0.836 | **4.95x** | `8.23e-3` |
| `polymer.hetero.flory.f32` | `16384x8` | `gcd.10c` | 13.467 | 11.513 | **1.17x** | 13.800 | 11.262 | **1.23x** | `3.25e-3` |
| `polymer.hetero.flory.f32` | `32768x8` | `gcd.10c` | 27.037 | 16.792 | **1.61x** | 27.427 | 16.156 | **1.70x** | `3.67e-3` |
| `polymer.hetero.rheology.f32` | `256x256x64` | `mpsg.l1.ev` / `vforce.cblas.10c` | 0.592 | 0.161 | **3.68x** | 0.446 | 0.317 | **1.41x** | `7.04e-8` |
| `polymer.hetero.rheology.f32` | `512x256x64` | `vforce.cblas.10c` | 0.813 | 0.579 | **1.40x** | 0.831 | 0.314 | **2.65x** | `6.80e-8` |
| `polymer.hetero.rheology.f32` | `512x512x64` | `vforce.cblas.10c` | 1.460 | 0.385 | **3.80x** | 1.558 | 0.342 | **4.56x** | `6.88e-8` |
| `polymer.hetero.rheology.f32` | `1024x512x64` | `vforce.cblas.10c` | 2.986 | 0.567 | **5.27x** | 3.017 | 0.592 | **5.10x** | `6.96e-8` |
| `polymer.hetero.wlc.f32` | `262144` | `vforce.10c` | 1.396 | 0.198 | **7.04x** | 1.251 | 0.178 | **7.05x** | `2.37e-6` |
| `polymer.hetero.wlc.f32` | `524288` | `vforce.10c` | 2.840 | 0.292 | **9.72x** | 2.431 | 0.272 | **8.95x** | `2.38e-6` |
| `polymer.hetero.wlc.f32` | `1048576` | `vforce.10c` | 4.895 | 0.497 | **9.86x** | 4.764 | 0.492 | **9.69x** | `2.38e-6` |
| `polymer.hetero.wlc.f32` | `2097152` | `vforce.10c` | 10.094 | 0.908 | **11.11x** | 9.514 | 0.880 | **10.82x** | `2.38e-6` |
| `polymer.hetero.constitutive.f32` | `8192x128` | `vforce.10c` | 29.705 | 3.716 | **7.99x** | 28.969 | 3.742 | **7.74x** | `4.46e-7` |
| `polymer.hetero.constitutive.f32` | `16384x128` | `gcd.10c` | 57.351 | 7.299 | **7.86x** | 57.908 | 7.317 | **7.91x** | `4.34e-7` |
| `polymer.hetero.constitutive.f32` | `32768x128` | `vforce.10c` | 114.183 | 11.801 | **9.68x** | 115.220 | 11.757 | **9.80x** | `4.34e-7` |
| `polymer.hetero.constitutive.f32` | `32768x256` | `gcd.10c` / `vforce.10c` | 234.729 | 23.369 | **10.04x** | 233.798 | 23.491 | **9.95x** | `6.40e-7` |

### 20-Shape Non-Default Survey (`seed=197`, `--reps 2`)

All 20 non-default shapes win and pass verification (`20/20` wins, `20/20` pass):

| Case | Shape | Fastest Passing Base | Base (ms) | Ours (ms) | Ratio | Check |
|---|---:|---|---:|---:|---:|---|
| `polymer.hetero.beadspring.f32` | `192x96x12` | `gcd.10c` | 2.978 | 0.831 | **3.58x** | pass |
| `polymer.hetero.beadspring.f32` | `320x160x20` | `vforce.10c` | 16.870 | 3.123 | **5.40x** | pass |
| `polymer.hetero.beadspring.f32` | `384x192x16` | `gcd.10c` | 21.965 | 3.483 | **6.31x** | pass |
| `gpu.polymer.scft.f32` | `64x128x32x6` | `vdsp.10c` | 7.590 | 3.233 | **2.35x** | pass |
| `gpu.polymer.scft.f32` | `128x64x48x6` | `vdsp.10c` | 10.651 | 4.487 | **2.37x** | pass |
| `gpu.polymer.scft.f32` | `256x128x32x6` | `mpsg.exl0` | 21.505 | 7.297 | **2.95x** | pass |
| `polymer.hetero.flory.f32` | `12288x4` | `gcd.10c` | 2.906 | 0.580 | **5.01x** | pass |
| `polymer.hetero.flory.f32` | `6144x6` | `gcd.10c` | 2.942 | 2.818 | **1.04x** | pass |
| `polymer.hetero.flory.f32` | `12288x8` | `gcd.10c` | 15.713 | 9.847 | **1.60x** | pass |
| `polymer.hetero.flory.f32` | `20480x5` | `gcd.10c` | 7.043 | 6.642 | **1.06x** | pass |
| `polymer.hetero.rheology.f32` | `384x192x48` | `vforce.cblas.10c` | 0.368 | 0.320 | **1.15x** | pass |
| `polymer.hetero.rheology.f32` | `640x384x80` | `vforce.cblas.10c` | 1.707 | 0.660 | **2.59x** | pass |
| `polymer.hetero.rheology.f32` | `768x320x96` | `vforce.cblas.10c` | 2.299 | 0.569 | **4.04x** | pass |
| `polymer.hetero.wlc.f32` | `393216` | `vforce.10c` | 1.847 | 0.244 | **7.57x** | pass |
| `polymer.hetero.wlc.f32` | `786432` | `vforce.10c` | 3.620 | 0.371 | **9.75x** | pass |
| `polymer.hetero.wlc.f32` | `1310720` | `vforce.10c` | 5.923 | 0.604 | **9.81x** | pass |
| `polymer.hetero.wlc.f32` | `1572864` | `vforce.10c` | 7.012 | 0.713 | **9.84x** | pass |
| `polymer.hetero.constitutive.f32` | `12288x96` | `vforce.10c` | 33.473 | 4.426 | **7.56x** | pass |
| `polymer.hetero.constitutive.f32` | `24576x160` | `gcd.10c` | 109.237 | 11.273 | **9.69x** | pass |
| `polymer.hetero.constitutive.f32` | `20480x192` | `vforce.10c` | 111.497 | 11.435 | **9.75x** | pass |

### Sustained Thermal Holds (`6 x 30s`, `info == NULL`)

Total sustained calls: **193,524** across 180 seconds with **0 errors**.

| Engine | Shape | Duration (s) | Calls | Rate (calls/s) | Early (ms) | Late (ms) | Drift | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `beadspring` (`HETERO`) | `512x128x16` | 30.00 | 12,008 | 400.2 | 2.494 | 2.505 | +0.44% | 0 |
| `scft` (`GPU`) | `128x128x32x8` | 30.01 | 5,030 | 167.6 | 5.959 | 5.962 | +0.05% | 0 |
| `flory` (`HETERO`) | `16384x4` | 30.00 | 52,388 | 1,746.2 | 0.563 | 0.570 | +1.36% | 0 |
| `rheology` (`HETERO`) | `512x512x64` | 30.00 | 63,888 | 2,129.6 | 0.460 | 0.508 | +10.50% | 0 |
| `wlc` (`HETERO`) | `1048576` | 30.00 | 56,219 | 1,874.0 | 0.524 | 0.529 | +1.13% | 0 |
| `constitutive` (`HETERO`) | `16384x128` | 30.00 | 3,991 | 133.0 | 7.538 | 7.760 | +2.93% | 0 |

## Scope & Caveats

- **Storage modes:** Synchronous `BM_POLYMER_CPU` and `BM_POLYMER_HETERO` strictly reject `MTLStorageModePrivate` on every active buffer slot with `BM_ERR_ARG`, whereas `BM_POLYMER_GPU`, `BM_POLYMER_AUTO`, and all six `bm_gpu_polymer_*_f32_encode` functions accept both `MTLStorageModePrivate` and `MTLStorageModeShared`.
- **High-component Flory-Huggins blends (`M >= 5`):** `M = 4` systems run in pure `float4` registers (`k_flory_m4`, `4.01x–5.80x` over 10-core GCD). Systems with `M >= 5` use general TG-SRAM Cholesky Newton solves (`k_flory_sram`), where per-thread SRAM footprint (`7m + 2m^2` floats) scales quadratically in `M` (`1.04x–1.70x` over 10-core GCD across `M = 5..8`).
- **SCFT grid sizes:** `nx`, `ny`, and `nz` must be powers of two (`nx, ny in [8, 512]`, `nz in [1, 64]`, `n_s` even in `[4, 512]`), and `scft` executes on Metal GPU inside a single `MTLCommandBuffer` under `BM_POLYMER_GPU`, `BM_POLYMER_HETERO`, and `BM_POLYMER_AUTO`.
