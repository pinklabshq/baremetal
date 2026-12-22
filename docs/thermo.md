# Baremetal Computational Thermodynamics, Phase-Equilibrium Flash, Stiff Chemical Kinetics, Transport & Gibbs Equilibrium Engine (`thermo`)

A whole-machine Apple Silicon (M4 Pro: 10-core pure normal-mode ARM64 NEON CPU + 20-core runtime-compiled Metal GPU) batched computational thermodynamics, multiphase cubic equation-of-state flash, NASA-7 chemical kinetics, stiff 0D implicit autoignition reactor, Chapman-Enskog gas transport, NASA CEA Gibbs chemical equilibrium, and gray diffuse enclosure radiosity engine in `libbaremetal.dylib`.

Every kernel inside `libbaremetal.dylib` is written from scratch in C11/NEON and Metal Shading Language with **zero** Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `vDSP`, `vForce`, `vImage`, `BNNS`, `BLAS`, `LAPACK`, `CoreML` are absent from `otool -L` and `nm -u`) and **zero** SVE instructions outside SME streaming mode (`sme_streaming_only` passes with `0` stray SVE instructions).

---

## Architecture & Public API

Public header: `include/baremetal/thermo.h` (included from `include/baremetal/baremetal.h`). Every operation provides:

- A standalone CPU entry point (`bm_cpu_thermo_*_f32`) parallelized across M4 Pro performance cores (`BM_THERMO_MAX_THREADS = 16`) with `pthread_key_t` destructor-managed per-thread scratch and `noinline` worker isolation.
- A synchronous GPU / whole-machine entry point (`bm_gpu_thermo_*_f32`) supporting `BM_THERMO_AUTO`, `BM_THERMO_CPU`, `BM_THERMO_GPU`, and `BM_THERMO_HETERO`.
- A composable single-command-buffer encoder (`bm_gpu_thermo_*_f32_encode`) writing an optional 8-word (`32`-byte) on-device summary buffer (`BM_THERMO_SUMMARY_WORDS = 8`: `total_value`, `output_rms`, `output_peak`, `status`, `item_count`, `status_flags`) so callers can chain all six thermodynamics operators inside one `MTLCommandBuffer`.

### Six Core Operations

1. **Batched Peng-Robinson & Soave-Redlich-Kwong Cubic EOS + Isothermal `VLE` Flash (`vle_flash_f32`)**
   - Solves $B$ multi-component isothermal-isobaric $(T, P, z_1 \dots z_C)$ flash problems ($C \le 32$ components with critical properties $T_c, P_c$, acentric factors $\omega$, and symmetric binary interaction matrix $k_{ij}$) using closed-form trigonometric/Cardano cubic compressibility roots ($Z_L, Z_V$ selecting minimum Gibbs energy with Newton polish), exact fugacity coefficients $\phi_i^L, \phi_i^V$, Michelsen tangent-plane distance (`TPD`) phase stability checks, and safeguarded Newton-Raphson Rachford-Rice + successive-substitution / `GDEM` accelerated $K$-value iteration.
   - **CPU (`src/cpu_thermo.c`):** Double-precision EOS, TPD, and Rachford-Rice across 10 performance cores.
   - **GPU (`src/gpu_thermo.m`):** `th_vle_prep` + split register-lean `th_vle_solve_c16` ($C \le 16$) and `th_vle_solve_c32` ($16 < C \le 32$) pipelines compiled under `MTLMathModeSafe`, using double-float (`df2`) fugacity mixing and cubic polish for high accuracy with compact per-thread register footprints.
   - **Thermodynamic Guarantees:** Exact overall mole conservation $(1-\beta) x_i + \beta y_i = z_i$ (`< 1e-6`), probability simplex $\sum x_i = \sum y_i = 1$, cubic EOS residual $|Z^3 - (1-B)Z^2 + (A - 3B^2 - 2B)Z - (AB - B^2 - B^3)| < 10^{-5}$, two-phase iso-fugacity $|\ln(x_i \phi_i^L) - \ln(y_i \phi_i^V)| < 10^{-4}$ for $0 < \beta < 1$, pure-component saturation check, and cross-device `1T == 10T == GPU == HETERO == AUTO` parity.

2. **Batched NASA-7 Thermochemistry & Reversible Arrhenius/Troe Chemical Production Rates (`chem_rates_f32`)**
   - Evaluates two-temperature-range NASA-7 species polynomials ($C_{p,k}/R, H_k/RT, S_k/R, G_k/RT$) and net molar species production rates $\dot{\omega}_k$ across $B$ thermochemical states $(T, P, Y_1 \dots Y_K)$ and $R \le 256$ elementary, three-body, and Troe-falloff reversible reactions.
   - **GPU:** `th_chem_prep_rxns` packs sparse stoichiometric bitmasks and up-to-4-species fast-path descriptors (`ThGpuRxn`, 128 bytes) into private device memory, followed by `th_chem_solve` with threadgroup-cached NASA-7/MW tables and small-argument `expm1` cancellation protection near equilibrium.
   - **Thermodynamic Guarantees:** Exact zero total mass creation $\sum_k W_k \dot{\omega}_k = 0$ (`< 1e-6` relative), exact elemental atom balance $\sum_k E_{ek} \dot{\omega}_k = 0$, exact polynomial identities $d(H/R)/dT = C_p/R$ and $G_k = H_k - T S_k$, microscopic reversibility ($\dot{\omega}_k = 0$ at $Q_r = K_{c,r}(T)$), and `< 1e-5` parity vs pure-`double` reference.

3. **Batched Stiff 0D Implicit Rosenbrock-2 Autoignition Reactor (`reactor_f32`)**
   - Integrates $B$ independent constant-pressure (`CONST_P`) or constant-volume (`CONST_V`) stiff 0D chemical reactors $(T, Y_1 \dots Y_K)$ ($K \le 32$) over residence time $\Delta t$ across $N_{\text{sub}}$ fixed or adaptive L-stable two-stage Rosenbrock-2 (`gamma = 1 - 1/sqrt(2)`) steps with exact analytical chemical Jacobian $J = \partial \dot{\omega}/\partial(T, Y)$, partial-pivoted LU solve of $W = I - \gamma h J$, and per-step First-Law enthalpy / internal-energy Newton polish inside a single `MTLCommandBuffer`.
   - **GPU:** Simdgroup-cooperative (`threadExecutionWidth == 32u`) threadgroup-SRAM kernels `th_reactor_sg16` ($K \le 16$) and `th_reactor_sg32` ($16 < K \le 32$) where 32 threads evaluate reactions, assemble $W$, factor LU, and solve both Rosenbrock stages cooperatively with zero device-memory Jacobian spills.
   - **Thermodynamic Guarantees:** Strict mass conservation $\sum_k Y_k = 1$, elemental mole invariance $\sum_k (E_{ek}/W_k) Y_k = \text{const}$ (`< 1e-5`), First-Law constant-pressure enthalpy / constant-volume internal-energy conservation (`< 1e-4`), strict positivity $Y_k \ge 0$, and `< 1e-4` parity vs pure-`double` stiff integration on GRI-Mech H2/O2 ignition.

4. **Batched Chapman-Enskog Multi-Component Mixture Transport (`transport_f32`)**
   - Computes species and mixture dynamic viscosity $\mu_{\text{mix}}$ (Wilke mixing rule), thermal conductivity $\lambda_{\text{mix}}$ (Mathur-Todon-Saxena and Wassiljewa mixing rules with modified Eucken species conductivity), symmetric binary diffusion matrix $D_{jk}(T, P)$, mixture-averaged diffusion coefficients $D_{k,m}$, and Stefan-Maxwell zero-sum corrected diffusive mass fluxes $j_k$ across $B$ gas states ($K \le 32$).
   - **GPU:** `th_trans_prep` precomputes species-pair Lennard-Jones/Wilke factors once per call, followed by split register-lean `th_trans_solve_k16` ($K \le 16$) and `th_trans_solve_k32` ($16 < K \le 32$) kernels computing the symmetric upper triangle of $D_{jk}$.
   - **Thermodynamic Guarantees:** Exact binary symmetry $D_{jk} = D_{kj}$, pure-species limit ($X_i = 1 \implies \mu_{\text{mix}} = \mu_i, \lambda_{\text{mix}} = \lambda_i$), exact zero-sum corrected mass flux $\sum_k j_k = 0$, strict positivity $\mu, \lambda, D_{k,m} > 0$, and `< 1e-5` parity vs pure-`double` reference.

5. **Batched NASA CEA Element-Potential Gibbs Free Energy Equilibrium (`gibbs_eq_f32`)**
   - Solves $B$ multi-species constant-$(T, P)$ and constant-$(H, P)$ adiabatic flame chemical equilibrium problems minimizing $G(n) = \sum_k n_k (\mu_k^\circ(T)/RT + \ln(n_k/n_{\text{tot}}) + \ln(P/P^\circ))$ subject to $\sum_k a_{ek} n_k = b_e$ ($E \le 12$ elements, $K \le 32$ species) via safeguarded Gordon-McBride logarithmic Newton-Raphson on the reduced $(E+1)\times(E+1)$ or $(E+2)\times(E+2)$ element-potential system.
   - **CPU:** Per-worker compact sparse element-incidence lists (`sp_ne`, `sp_ei`, `sp_ev`) with outer-$k$ symmetric Newton assembly.
   - **GPU:** Split `th_gibbs_solve_tp_k16` ($K \le 16, E \le 6$) and `th_gibbs_solve_tp_k32` ($16 < K \le 32, E \le 6$) TP kernels using threadgroup-SRAM sparse element lists and in-place register-resident double-float (`df2`) Cholesky + Schur-complement solves (full 48-bit mantissa accuracy at `TG = 128` high occupancy), plus general `df2` pivoted-LU kernels `th_gibbs_solve_small` and `th_gibbs_solve_gen` for HP adiabatic flame and $E > 6$.
   - **Thermodynamic Guarantees:** Exact elemental balance $\|A n - b\|_\infty / (\|b\|_\infty + 1) < 10^{-5}$, KKT stationarity $|\mu_k - \sum_e a_{ek} \pi_e|/RT < 10^{-4}$ for active species, strict Gibbs descent $G(n^*) \le G(n_{\text{init}})$, analytical $2\text{H}_2 + \text{O}_2 \rightleftharpoons 2\text{H}_2\text{O}$ and $\text{N}_2\text{O}_4 \rightleftharpoons 2\text{NO}_2$ equilibrium constants, and cross-device parity.

6. **Whole-Machine Gray Diffuse Enclosure Radiosity & Radiative-Convective Equilibrium (`radiosity_f32`)**
   - Solves $B$ diffuse gray-surface thermal radiation enclosures of $N \le 512$ surfaces with per-batch or shared view-factor matrix $F \in \mathbb{R}^{N \times N}$, surface areas $A_i$, emissivities $\epsilon_i \in (0, 1]$, specified-temperature (`SPEC_T`), specified-flux (`SPEC_Q`), or coupled radiative-convective (`CONVECT`, solving $h_i(T_i - T_{\infty,i}) + \epsilon_i \sigma T_i^4 = \epsilon_i G_i + q_{\text{gen},i}$ via exact quartic Newton-Raphson + outer Jacobian updates) boundary conditions.
   - **CPU:** Blocked $BP = 32$ right-looking partial-pivoted float32 LU with a `4x16` element-indexed (`vfmsq_laneq_f32`) normal-mode NEON trailing GEMM microkernel across 10 cores.
   - **GPU:** Four specialized tiers: `th_rad_solve_sram` ($N \le 64$, fully threadgroup-SRAM resident), `th_rad_solve_sg128` ($64 < N \le 128$, `TG = 128`, disjoint-lifetime `10.1 KiB` SRAM reuse for 3 TGs/core, register-resident `U12` + `simdgroup_float8x8` trailing GEMM, coalesced row-major `simd_sum` triangular solve), `th_rad_solve_sg256` ($128 < N \le 256$, `TG = 256`, 8-way `simdgroup_float8x8`), and `th_rad_solve_blocked` ($256 < N \le 512$), with double-float (`df2`) final flux cancellation protection `q = (J - F J) E_ref`.
   - **Thermodynamic Guarantees:** Closed-enclosure energy conservation $|\sum_i A_i q_i| < 10^{-5}$, isothermal zero-flux theorem ($T_i = T_0 \implies q_i = 0, J_i = \sigma T_0^4$), exact parallel-plate Stefan-Boltzmann law $q_{12} = \sigma (T_1^4 - T_2^4) / (1/\epsilon_1 + 1/\epsilon_2 - 1)$, and `< 1e-5` parity vs pure-`double` reference.

---

## Execution Modes, Safety & Hardening Contract

- **Strict Error Priority (`NONFINITE > RANGE > ARG`):** Every parameter validator and every CPU/GPU data validator checks all required and active optional inputs and surfaces `BM_ERR_NONFINITE` ahead of `BM_ERR_RANGE` whenever both defects coexist (including across `MTLStorageModePrivate` buffers and on-device summary words).
- **`MTLStorageModePrivate` Acceptance Matrix:**
  - `BM_THERMO_CPU` and `BM_THERMO_HETERO` reject any `MTLStorageModePrivate` buffer with `BM_ERR_ARG` before dispatching work.
  - `BM_THERMO_GPU` and `BM_THERMO_AUTO` accept `MTLStorageModePrivate` buffers and execute wholly on-device.
- **Pre-Encoder Atomicity & Bounds Safety:** Every synchronous and `_encode` entry point verifies `buf.device == ctx->dev` and `cb.device == ctx->dev`, 4-byte alignment, 32-bit offset wraparound (`need > UINT32_MAX || off > UINT32_MAX - need`), complete output-output and output-input overlap across all required and optional buffers (before `eff == BM_THERMO_CPU` dispatch), PSO threadgroup and `threadExecutionWidth == 32u` invariants, and scratch caps (`UINT32_MAX` per buffer, `4 GiB` total) **before** calling `[cb computeCommandEncoder]`.
- **Zero-Callback Scratch Pool & Concurrency:** GPU scratch uses a per-slot `MTLSharedEvent` pool (`encodeSignalEvent` / `signaledValue >= doneSig`) with zero `addCompletedHandler` callbacks, verified under 10 concurrent in-flight command buffers and 4-thread shared-context ThreadSanitizer stress (`0` data races).
- **Adaptive `BM_THERMO_HETERO` Scheduler:** Partitions independent batch items on strict 128-byte cacheline-disjoint output boundaries across GPU and 10-core CPU (falling back cleanly when no interior aligned split exists), calibrates per-shape GPU/CPU throughput EMAs with periodic 64-call recalibration (preserved even from `frac <= 0.0` or `frac >= 1.0` when `info == NULL`), 32-call GPU-alone guard, and explicit `bm_gpu_thermo_set_split` override.

---

## M4 Pro Benchmarks

Hardware: Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming roofs, macOS 27.2 `26B123`). Every row passed independent reference verification (`check=pass`), and all `12/12` `--corrupt ours|base` probes exited with status `1`.

### 1. Default 24-Size Hot & Cold Matrix (`bm vs --cold --reps 3`, 48 Measurements)

Each case races Apple's fastest applicable public APIs (`MPSGraph` `exL1/exL0/L1/L0` with `MTLSharedEvent`, `Accelerate` `$NEWLAPACK` / `cblas` / `vForce` on 10-core GCD, and zero-malloc 10-core GCD) and retains the fastest verified baseline per size.

| Case | Size | Winning Base (Hot) | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours GB/s | Check |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `thermo.hetero.vle_flash.f32` | `8192x8` | `gcd.10c` | 2.727 | 3.345 | 0.82x | 3.308 | 1.915 | **1.73x** | 0.26 | `pass` |
| `thermo.hetero.vle_flash.f32` | `16384x12` | `vforce.10c` | 6.807 | 3.506 | **1.94x** | 6.803 | 2.924 | **2.33x** | 0.73 | `pass` |
| `thermo.hetero.vle_flash.f32` | `32768x12` | `vforce.10c` | 14.006 | 3.824 | **3.66x** | 13.497 | 3.795 | **3.56x** | 1.34 | `pass` |
| `thermo.hetero.vle_flash.f32` | `32768x16` | `gcd.10c` | 16.698 | 5.201 | **3.21x** | 16.487 | 4.938 | **3.34x** | 1.29 | `pass` |
| `thermo.hetero.chem_rates.f32` | `8192x16x32` | `gcd.10c` | 0.963 | 0.397 | **2.43x** | 1.371 | 0.260 | **5.28x** | 2.82 | `pass` |
| `thermo.hetero.chem_rates.f32` | `16384x16x32` | `L0.ev` | 1.042 | 0.308 | **3.38x** | 0.972 | 0.292 | **3.33x** | 7.25 | `pass` |
| `thermo.hetero.chem_rates.f32` | `32768x16x32` | `L1.ev` | 1.400 | 0.274 | **5.11x** | 1.605 | 0.364 | **4.41x** | **16.30** | `pass` |
| `thermo.hetero.chem_rates.f32` | `16384x24x64` | `L0.ev` | 1.338 | 0.297 | **4.51x** | 1.531 | 0.451 | **3.40x** | 11.11 | `pass` |
| `thermo.hetero.reactor.f32` | `1024x12x16` | `lapack.10c` | 6.386 | 1.890 | **3.38x** | 5.811 | 1.998 | **2.91x** | 0.06 | `pass` |
| `thermo.hetero.reactor.f32` | `2048x12x16` | `lapack.10c` | 11.482 | 3.197 | **3.59x** | 11.580 | 3.040 | **3.81x** | 0.07 | `pass` |
| `thermo.hetero.reactor.f32` | `4096x12x16` | `lapack.10c` | 23.167 | 5.844 | **3.96x** | 24.786 | 5.826 | **4.25x** | 0.08 | `pass` |
| `thermo.hetero.reactor.f32` | `2048x16x16` | `lapack.10c` | 18.616 | 4.139 | **4.50x** | 17.976 | 4.413 | **4.07x** | 0.07 | `pass` |
| `thermo.hetero.transport.f32` | `8192x16` | `L0.ev` | 0.737 | 0.293 | **2.52x** | 0.812 | 0.422 | **1.93x** | 4.03 | `pass` |
| `thermo.hetero.transport.f32` | `16384x16` | `L1.ev` | 1.289 | 0.389 | **3.31x** | 1.103 | 0.403 | **2.74x** | 6.06 | `pass` |
| `thermo.hetero.transport.f32` | `32768x16` | `L0.ev` | 1.672 | 0.443 | **3.78x** | 2.254 | 0.637 | **3.54x** | 10.66 | `pass` |
| `thermo.hetero.transport.f32` | `16384x24` | `L0.ev` | 1.539 | 0.467 | **3.30x** | 2.057 | 0.670 | **3.07x** | 7.30 | `pass` |
| `thermo.hetero.gibbs_eq.f32` | `4096x16x5` | `gcd.10c` | 5.513 | 1.971 | **2.80x** | 2.748 | 2.004 | **1.37x** | 0.19 | `pass` |
| `thermo.hetero.gibbs_eq.f32` | `8192x16x5` | `gcd.10c` | 5.433 | 3.085 | **1.76x** | 5.591 | 2.885 | **1.94x** | 0.24 | `pass` |
| `thermo.hetero.gibbs_eq.f32` | `16384x16x5` | `gcd.10c` | 11.395 | 3.191 | **3.57x** | 10.946 | 4.040 | **2.71x** | 0.47 | `pass` |
| `thermo.hetero.gibbs_eq.f32` | `8192x24x6` | `gcd.10c` | 7.748 | 2.617 | **2.96x** | 8.278 | 2.652 | **3.12x** | 0.40 | `pass` |
| `thermo.hetero.radiosity.f32` | `64x128` | `lapack.10c` | 0.407 | 0.525 | 0.77x | 0.455 | 0.521 | 0.87x | 0.50 | `pass` |
| `thermo.hetero.radiosity.f32` | `128x128` | `lapack.10c` | 0.745 | 0.583 | **1.28x** | 0.827 | 0.592 | **1.40x** | 0.79 | `pass` |
| `thermo.hetero.radiosity.f32` | `256x128` | `lapack.10c` | 1.461 | 1.000 | **1.46x** | 1.434 | 1.013 | **1.42x** | 0.85 | `pass` |
| `thermo.hetero.radiosity.f32` | `128x256` | `lapack.10c` | 3.529 | 2.382 | **1.48x** | 3.546 | 3.096 | **1.15x** | 0.44 | `pass` |

### 2. Non-Default 20-Shape Survey (`seed=172`, `--reps 3`)

All 20 prime/odd/non-default shapes across `C=5..20`, `K=10..28`, `R=19..41`, `E=4..6`, and `N=96..192` passed verification (`20/20 pass`, 18 wins from `1.01x` to `5.56x`, with two sub-millisecond dispatch crossovers at `4097x10x19` `0.76x` and `48x96` `0.31x`):

- `vle_flash`: `4099x5` (`1.01x`), `12345x9` (`2.30x`), `20003x14` (`2.91x`), `24577x20` (`2.80x`)
- `chem_rates`: `4097x10x19` (`0.76x`), `10007x14x29` (`3.30x`), `20011x18x41` (`5.56x`)
- `reactor`: `769x10x12` (`1.73x`), `1537x14x14` (`4.28x`), `3073x11x20` (`3.75x`)
- `transport`: `6007x11` (`1.12x`), `12007x15` (`3.40x`), `24007x19` (`3.84x`), `10009x28` (`3.27x`)
- `gibbs_eq`: `3001x12x4` (`1.05x`), `6143x18x5` (`1.44x`), `12289x15x6` (`2.31x`)
- `radiosity`: `48x96` (`0.31x`), `96x144` (`1.19x`), `160x192` (`1.05x`)

### 3. Sustained Thermal Stability (`6 x 30s` Holds)

| Case | Size | Duration | Runs | Median Ours (ms) | Drift (First -> Last) | Median Ratio | Check |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `thermo.hetero.vle_flash.f32` | `16384x12` | 30.4 s | 61 | 3.600 | -7.3% | **1.91x** | `pass` |
| `thermo.hetero.chem_rates.f32` | `16384x16x32` | 30.1 s | 72 | 0.257 | -6.4% | **3.66x** | `pass` |
| `thermo.hetero.reactor.f32` | `2048x12x16` | 30.2 s | 49 | 3.181 | +3.5% | **3.71x** | `pass` |
| `thermo.hetero.transport.f32` | `16384x16` | 30.3 s | 80 | 0.298 | -25.5% | **3.22x** | `pass` |
| `thermo.hetero.gibbs_eq.f32` | `8192x16x5` | 30.3 s | 63 | 3.179 | +1.1% | **1.58x** | `pass` |
| `thermo.hetero.radiosity.f32` | `128x128` | 31.2 s | 8 | 0.688 | -1.0% | **1.19x** | `pass` |
