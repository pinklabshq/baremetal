# Baremetal Computational Combustion, Detailed Chemical Kinetics, Stiff Autoignition, Gibbs Equilibrium, 1D Laminar Flamelets, CJ/ZND Detonation & Evaporating Spray Engine (`combust`)

A whole-machine Apple Silicon (M4 Pro: 10-core pure normal-mode ARM64 NEON CPU + 20-core runtime-compiled Metal GPU) computational combustion and reactive-flow kinetics engine in `libbaremetal.dylib`.

Every kernel inside `libbaremetal.dylib` is written from scratch in C11/NEON and Metal Shading Language with **zero** Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `vDSP`, `vForce`, `vImage`, `BNNS`, `BLAS`, `LAPACK`, and `CoreML` are absent from `otool -L` and `nm -u`) and **zero** SVE instructions outside SME streaming mode (`sme_streaming_only` passes with `0` stray SVE instructions).

---

## Architecture & Public API

Public header: `include/baremetal/combust.h` (included from `include/baremetal/baremetal.h`). Every physical operator provides three entry points:

- **Direct CPU API (`bm_cpu_combust_*_f32`):** Parallelized across M4 Pro performance cores (`BM_COMBUST_MAX_THREADS = 16`) with pure normal-mode ARM64 NEON math, `noinline` worker isolation, and stack/heap scratch freed before return. Thread-safe for concurrent callers with disjoint mutable outputs.
- **Synchronous GPU / Whole-Machine API (`bm_gpu_combust_*_f32`):** Accepts `BM_COMBUST_AUTO`, `BM_COMBUST_GPU`, `BM_COMBUST_CPU`, and `BM_COMBUST_HETERO`, backed by 20 runtime-compiled Metal compute pipelines (`MTLMathModeSafe`, zero Xcode or offline compiler dependency) and a per-device cached PSO table.
- **Composable Single-Command-Buffer Encoder (`bm_gpu_combust_*_f32_encode`):** Encodes into a caller-owned `MTLCommandBuffer` without CPU peeking of shared input buffers (so upstream GPU kernels can produce inputs in the same command buffer) and writes an optional 12-word (`48`-byte) on-device summary buffer (`BM_COMBUST_SUMMARY_WORDS = 12`: `{total_value, aux_value, output_peak, status_code, items_processed, aux_count, iters_used, 0, ssq_sc, ssq_ss, output_rms, status_mask}`).

### Six Core Combustion Operators

1. **Batched Detailed Gas-Phase Chemical Kinetics & NASA-7 Thermochemistry (`kinetics_f32`)**
   - Evaluates two-temperature-range NASA-7 species polynomials ($c_{p,k}(T), H_k(T), S_k(T), G_k(T)$), mixture molecular weight $W_{\text{mix}}$, density $\rho = P W_{\text{mix}} / (R_u T)$, specific heat $c_{p,\text{mix}}$, Arrhenius forward rates $k_f = A T^\beta \exp(-E_a / (R_u T))$, enhanced third-body concentrations $[M] = \sum_k \alpha_{rk} C_k$, Lindemann and Troe pressure-dependent falloff blending, detailed-balance reverse rates $k_r = k_f / K_c(T)$, net molar production rates $\dot{\omega}_k$, volumetric heat-release rate $\dot{q} = -\sum_k H_k \dot{\omega}_k$, and optional analytical chemical Jacobian $\partial \dot{\omega}_i / \partial C_j$ across up to $1{,}048{,}576$ reacting CFD cells ($K \le 64$ species, $R \le 256$ reactions).
   - **GPU (`src/gpu_combust.m`):** `k_kin_validate_tab` validates NASA-7/reaction/stoichiometry tables once per dispatch, followed by register-resident `k_kin_eval16` ($K \le 16$) or general `k_kin_eval_gen` ($16 < K \le 64$), streaming reaction chunks into threadgroup SRAM and protecting near-equilibrium cancellation.
   - **Verified Analytical Identities:** Exact NASA-7 derivatives $dH_k/dT = c_{p,k}$ and $T\,dS_k/dT = c_{p,k}$ (`< 1e-5`), exact elemental atom conservation $\sum_k E_{ek}\dot{\omega}_k = 0$ (`< 1e-6`), exact total mass conservation $\sum_k W_k \dot{\omega}_k = 0$ (`< 1e-6`), exact detailed balance at chemical equilibrium ($Q_c = K_c(T) \implies \dot{\omega}_k = 0$ to `< 1e-6`), exact Lindemann/Troe low- and high-pressure asymptotes, exact analytical Jacobian vs centered finite differences, and `< 1e-5` parity against pure-`double` reference across `1T == 10T == GPU == HETERO == AUTO`.

2. **Batched Stiff 0D Constant-Pressure (`HP`) & Constant-Volume (`UV`) Autoignition ODE Integrator (`ignite_f32`)**
   - Integrates up to $262{,}144$ stiff homogeneous reacting cells ($2 \le K \le 24$ species, $R \le 64$ reactions) across radical induction, thermal runaway, and post-flame equilibration using L-stable two-stage Rosenbrock-2 steps with Verwer's positivity-friendly parameter $\gamma = 1 + 1/\sqrt{2}$, exact analytical chemical+thermal Jacobian assembly, partial-pivoted LU factorization of $W = I - \gamma h J$, optional adaptive Richardson error control, damped Stage-1 safeguard on extreme-stiffness fixed steps, mass-fraction simplex projection, and per-step First-Law enthalpy (`HP`) or internal-energy (`UV`) Newton projection.
   - **GPU:** Simdgroup-cooperative (`threadExecutionWidth == 32u`) threadgroup-SRAM kernels `k_ign_sg16` ($K \le 15$, dimension $N = K + 1 \le 16$) and `k_ign_sg32` ($15 < K \le 24$, $N \le 25$) evaluate reactions, assemble $W$, perform pivoted LU factorization, and solve both ROS2 stages cooperatively inside threadgroup SRAM with zero device-memory Jacobian spills.
   - **Verified Analytical Identities:** Closed-system First-Law conservation ($\Delta h = 0$ for `HP` and $\Delta u = 0$ for `UV` to `< 1e-4`), species mass-fraction simplex $\sum_k Y_k = 1, Y_k \ge 0$ and elemental conservation (`< 1e-5`), single-step irreversible adiabatic flame temperature $T_{\text{ad}} = T_0 + Q Y_{F,0} / c_p$ (`< 1e-4`), Frank-Kamenetskii thermal explosion ignition-delay scaling $\tau_{\text{ign}} \propto \frac{c_p R_u T_0^2}{Q E_a A Y_{F,0}} \exp(E_a/(R_u T_0))$, L-stability on ultra-stiff $\mathrm{Da} \ge 10^6$ steps, and `< 1e-4` parity vs pure-`double` reference.

3. **Batched Gibbs Free-Energy Minimization Chemical Equilibrium & Adiabatic Flame Temperature (`equil_f32`)**
   - Minimizes mixture Gibbs free energy $G(T, P, \mathbf{n}) = \sum_k n_k (\mu_k^\circ(T) + R_u T \ln(n_k/n) + R_u T \ln(P/P^\circ))$ subject to elemental conservation $\sum_k E_{ek} n_k = b_e$ ($2 \le K \le 32$ species, $1 \le E \le 8$ elements) in isothermal-isobaric (`TP`) or constant-enthalpy adiabatic (`HP`) modes via the Gordon-McBride (NASA CEA) element-potential Newton-Raphson solver with under-relaxation damping and high-temperature HP initialization.
   - **GPU:** `k_eq_validate_tab` validates NASA-7 and elemental stoichiometry tables once, followed by `k_eq_eval16` ($K \le 16$, threadgroup-cached NASA-7/element tables) and `k_eq_eval32` ($16 < K \le 32$), solving the reduced $(E+1)\times(E+1)$ or $(E+2)\times(E+2)$ element-potential Newton system per thread with partial-pivoted LU.
   - **Verified Analytical Identities:** Exact law of mass action $K_p(T) = \prod_k (X_k P / P^\circ)^{\nu_k}$ for dissociation $A_2 \rightleftharpoons 2A$ and water-gas shift $\mathrm{CO} + \mathrm{H}_2\mathrm{O} \rightleftharpoons \mathrm{CO}_2 + \mathrm{H}_2$ (`< 1e-5`), exact elemental balance $\|E\mathbf{n} - \mathbf{b}\|_\infty < 10^{-6}$, monotone Gibbs free-energy descent $G(\mathbf{n}_{\text{eq}}) \le G(\mathbf{n}_0)$, constant-enthalpy `HP` closure $H(T_{\text{ad}}, \mathbf{n}_{\text{eq}}) = H_0$ (`< 1e-5`), and `< 1e-5` parity vs pure-`double` reference.

4. **Single-CB Batched 1D Laminar Premixed Flames & Peters Counterflow Diffusion Flamelets (`flame1d_f32`)**
   - Solves batched 1D reacting flames ($8 \le N \le 1024$ grid cells, up to $4{,}194{,}304$ total grid cells) in mixture-fraction space $Z \in [0, 1]$ (Peters counterflow flamelet equations $\partial_t \phi = \frac{\chi(Z)}{2\,\mathrm{Le}_\phi} \partial_{ZZ}\phi + \dot{\omega}_\phi$) or physical space $x$ (conservative 1D premixed flame with mass flux $\dot{m}$) inside a single `MTLCommandBuffer` using Strang-split unconditionally positive, enthalpy-conserving implicit Arrhenius chemistry and Crank-Nicolson exact tridiagonal diffusion.
   - **GPU:** `k_flame_pcr` keeps the entire 4-field state $(Y_F, Y_O, Y_P, T)$ for flames with $N \le 256$ inside 16 KiB of threadgroup SRAM across all `n_steps`, solving all four tridiagonal systems simultaneously via vectorized `float4` Parallel Cyclic Reduction (`PCR`) with zero global-memory traffic between steps; `k_flame_gen` handles $256 < N \le 1024$ via single-CB per-step threadgroup sweeps.
   - **Verified Analytical Identities:** Exact Burke-Schumann infinitely-fast non-premixed piecewise-linear flamelet profile peaking at stoichiometric $Z_{\text{st}}$ (`< 1e-3`), exact frozen pure-mixing linear solution $Y_k(Z) = (1-Z)Y_{k,0} + Z Y_{k,1}$ (`< 1e-6`), steady 1D premixed enthalpy and elemental flux conservation, Zeldovich-Frank-Kamenetskii (`ZFK`) laminar flame speed scaling $S_L \propto \sqrt{\alpha / \tau_{\text{chem}}}$, and `< 1e-5` parity vs pure-`double` reference.

5. **Single-CB 1D Reactive Compressible Euler Detonation & Analytical `CJ`/`ZND` Structure (`detonation_f32`)**
   - Evolves batched 1D reactive Euler tubes $(\rho, \rho u, \rho E, \rho \lambda)$ ($8 \le N \le 4096$ cells) with exothermic heat release $q$ and Arrhenius reaction progress $\lambda \in [0, 1]$ using MUSCL slope-limited reconstruction (minmod or van Leer, or first-order), HLLC Riemann fluxes, SSP-RK2 time integration, and Strang-split implicit Newton Arrhenius burn under reflective wall, transmissive outflow, or periodic boundary conditions, alongside exact polytropic Chapman-Jouguet (`CJ`) detonation jump conditions and Zeldovich-von Neumann-Doring (`ZND`) induction/half-reaction length quadrature.
   - **GPU:** `k_det_tgsram` keeps all 4 conserved fields for tubes with $N \le 512$ resident in 16 KiB of threadgroup SRAM across all `n_steps` inside one dispatch; larger tubes ($512 < N \le 4096$) execute inside the same single `MTLCommandBuffer` via `k_det_gen_init`, `k_det_gen_burn`, `k_det_gen_prim`, `k_det_gen_stage`, and `k_det_gen_fin`.
   - **Verified Analytical Identities:** Exact analytical polytropic Chapman-Jouguet velocity $D_{\text{CJ}} = \sqrt{c_0^2 + \frac{\gamma^2 - 1}{2} q} + \sqrt{\frac{\gamma^2 - 1}{2} q}$ (`< 1e-5`), exact Rankine-Hugoniot von Neumann spike jump $(p_{\text{vN}}, \rho_{\text{vN}}, u_{\text{vN}})$ (`< 1e-5`), exact sonic CJ plane Mach number $\mathrm{Ma}_{\text{CJ}} = 1.0000$ (`< 1e-4`), global mass/momentum/total reactive energy conservation in periodic HLLC shock tubes (`< 1e-5`), and `< 1e-5` parity vs pure-`double` reference.

6. **Batched Evaporating Fuel Spray Droplets & MOMIC Soot Moments (`spray_f32`)**
   - Integrates up to $524{,}288$ evaporating fuel spray droplets (2D trajectory, exponential Schiller-Naumann or Stokes aerodynamic drag, Clausius-Clapeyron vapor pressure, Spalding mass/heat transfer numbers $B_M, B_T$, Ranz-Marshall convective $\mathrm{Nu}, \mathrm{Sh}$, $D^2$ diameter regression, droplet heating/wet-bulb equilibration, and exact vapor mass/energy accounting) coupled with Frenklach Method-of-Moments with Interpolative Closure (`MOMIC`) soot moments $(M_0, M_1, M_2)$ covering nucleation, exact Riccati Smoluchowski coagulation, HACA surface growth, and $\mathrm{O}_2/\mathrm{OH}$ oxidation.
   - **GPU:** `k_spray_eval` integrates all `n_steps` per droplet/soot packet in registers with direct `/` division (avoiding G16 flush-to-zero reciprocal inaccuracies on `FLT_MIN` inputs) and subnormal-safe diameter clamping.
   - **Verified Analytical Identities:** Exact Spalding $D^2$ law $D^2(t) = D_0^2 - K_{\text{evap}} t$ at constant wet-bulb temperature (`< 1e-5`), exact Stokes drag velocity relaxation $v(t) = v_g + (v_0 - v_g)e^{-t/\tau_p}$ (`< 1e-6`), exact droplet + vapor mass conservation $m_d(t) + m_{\text{vap}}(t) = m_d(0)$ (`< 1e-6`), exact Smoluchowski free-coagulation moment decay $M_0(t) = M_0(0) / (1 + \frac{1}{2}\beta M_0(0)t)$ with constant soot volume fraction $M_1(t) = M_1(0)$ (`< 1e-5`), and `< 1e-5` parity vs pure-`double` reference.

---

## Execution Modes, Safety & Hardening Contract

- **Strict Validation Priority (`ARG -> NONFINITE -> RANGE`):** Structural, NULL, device-mismatch, alignment, 32-bit byte-offset wraparound, buffer-overlap, and invalid enum/flag errors return `BM_ERR_ARG` before any work is encoded or dispatched (`check_range` runs before `eff == BM_COMBUST_CPU`). Across all parameter structs, shared buffers, and `MTLStorageModePrivate` buffers — whether `info == NULL` or `info != NULL` — non-finite floats return `BM_ERR_NONFINITE` strictly before out-of-range values return `BM_ERR_RANGE`.
- **`MTLStorageModePrivate` Matrix:** `BM_COMBUST_CPU` and `BM_COMBUST_HETERO` reject any `MTLStorageModePrivate` buffer with `BM_ERR_ARG` before dispatching; `BM_COMBUST_GPU` and `BM_COMBUST_AUTO` accept `MTLStorageModePrivate` buffers and execute wholly on-device.
- **Zero-Wait Async `_encode` Safety & Pre-Encoder Atomicity:** All six `_encode` entry points validate `buf.device == ctx->dev`, `cb.device == ctx->dev`, alignment, bounds, overlap, and scratch caps before calling `[cb computeCommandEncoder]`. Encoders never CPU-peek shared input buffers, enabling back-to-back GPU producer-to-consumer chains inside a single `MTLCommandBuffer` (verified across a 6-`_encode` chain at `off4 = 4u` with `0xA5` sentinel canaries and 8 concurrent in-flight command buffers).
- **Subnormal & Floating-Point Hardening:** Direct `/ x` division (no G16 FTZ `1.0f / x`), explicit `!isfinite` checks before MSL `fmax`/`clamp` and on all outputs, derived-product `+Inf` checks, zero-coefficient `0 * +Inf` guards, and `FLT_MIN` subnormal parity across CPU and GPU.
- **Unified-Memory `BM_COMBUST_HETERO` Scheduler:** Partitions independent batch items (`kinetics`, `ignite`, `equil`, `spray`) across 20-core Metal GPU + 10-core NEON CPU on strict **128-byte cache-line-disjoint output boundaries** (falling back cleanly when no aligned split exists), with a 32-slot shape-keyed warm-clock EMA table, 64-call periodic recalibration preserved across `frac <= 0.0` CPU fallback when `info == NULL`, call-3 GPU-alone probe at `tr->frac >= 0.50`, rate-gated CPU solo probes, mutex-protected `split_override` under `ctx->cal_lock`, and explicit `bm_gpu_combust_set_split` override.

---

## M4 Pro Benchmarks

Hardware: Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming roofs, macOS 27.2 `26B123`). Every entry passed independent reference verification (`check=pass`), and all `12/12` `--corrupt ours|base` probes across all 6 cases exited with status `1`.

### 1. Default 24-Size Hot & Cold Matrix (`bm vs --cold --reps 3`, 48 Measurements)

Each case races Apple's fastest applicable public APIs (`MPSGraph` `exL1/exL0/L1/L0` with `MTLSharedEvent`, `Accelerate` `vForce` / `vDSP` / `$NEWLAPACK sgesv_` on 10-core GCD, and zero-malloc 10-core GCD) and retains the fastest verified baseline per size. All **48/48** hot and cold entries win (`1.84x` to `30.17x`).

| Case | Size | Winning Base (Hot) | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours GB/s | Check |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `combust.hetero.kinetics.f32` | `16384x16x32` | `mpsg.exl0` | 4.314 | 2.264 | **1.91x** | 3.320 | 1.012 | **3.28x** | 1.10 | `pass` |
| `combust.hetero.kinetics.f32` | `32768x16x32` | `mpsg.l0.ev` | 1.792 | 0.383 | **4.67x** | 2.035 | 0.923 | **2.21x** | 12.99 | `pass` |
| `combust.hetero.kinetics.f32` | `32768x16x64` | `mpsg.l1.ev` | 3.336 | 0.569 | **5.86x** | 3.208 | 0.591 | **5.43x** | 8.75 | `pass` |
| `combust.hetero.kinetics.f32` | `65536x16x64` | `mpsg.l0.ev` | 8.045 | 0.883 | **9.11x** | 7.909 | 0.966 | **8.19x** | 11.28 | `pass` |
| `combust.hetero.ignite.f32` | `4096x8x64` | `gcd.10c` | 49.385 | 21.205 | **2.33x** | 51.427 | 27.994 | **1.84x** | 0.02 | `pass` |
| `combust.hetero.ignite.f32` | `8192x8x64` | `gcd.10c` | 135.991 | 46.055 | **2.95x** | 773.854 | 69.368 | **11.16x** | 0.01 | `pass` |
| `combust.hetero.ignite.f32` | `8192x12x64` | `vforce.10c` | 319.992 | 91.612 | **3.49x** | 231.898 | 91.570 | **2.53x** | 0.01 | `pass` |
| `combust.hetero.ignite.f32` | `16384x12x64` | `vforce.10c` | 458.146 | 143.736 | **3.19x** | 441.610 | 122.769 | **3.60x** | 0.01 | `pass` |
| `combust.hetero.equil.f32` | `8192x12x4` | `gcd.10c` | 6.891 | 1.807 | **3.81x** | 6.149 | 1.686 | **3.65x** | 0.49 | `pass` |
| `combust.hetero.equil.f32` | `16384x12x4` | `lapack.10c` | 36.033 | 2.033 | **17.72x** | 16.216 | 2.074 | **7.82x** | 0.87 | `pass` |
| `combust.hetero.equil.f32` | `16384x16x5` | `gcd.10c` | 24.670 | 3.425 | **7.20x** | 28.199 | 3.519 | **8.01x** | 0.67 | `pass` |
| `combust.hetero.equil.f32` | `32768x16x5` | `gcd.10c` | 40.301 | 6.137 | **6.57x** | 33.305 | 6.155 | **5.41x** | 0.75 | `pass` |
| `gpu.combust.flame1d.f32` | `128x128x64` | `gcd.10c` | 11.217 | 1.317 | **8.51x** | 20.823 | 2.160 | **9.64x** | 25.47 | `pass` |
| `gpu.combust.flame1d.f32` | `256x128x64` | `vdsp.10c` | 50.551 | 2.149 | **23.52x** | 21.900 | 2.156 | **10.16x** | 31.23 | `pass` |
| `gpu.combust.flame1d.f32` | `256x256x64` | `vdsp.10c` | 34.161 | 4.604 | **7.42x** | 36.321 | 4.869 | **7.46x** | 29.15 | `pass` |
| `gpu.combust.flame1d.f32` | `512x256x64` | `gcd.10c` | 59.283 | 8.799 | **6.74x** | 61.726 | 8.759 | **7.05x** | 30.51 | `pass` |
| `gpu.combust.detonation.f32` | `128x256x64` | `gcd.10c` | 7.341 | 2.264 | **3.24x** | 7.031 | 2.278 | **3.09x** | 29.64 | `pass` |
| `gpu.combust.detonation.f32` | `256x256x64` | `gcd.10c` | 14.518 | 3.924 | **3.70x** | 16.788 | 3.955 | **4.25x** | 34.20 | `pass` |
| `gpu.combust.detonation.f32` | `256x512x64` | `vdsp.10c` | 27.210 | 6.402 | **4.25x** | 31.853 | 6.369 | **5.00x** | 41.93 | `pass` |
| `gpu.combust.detonation.f32` | `512x512x64` | `gcd.10c` | 39.223 | 12.079 | **3.25x** | 39.964 | 12.081 | **3.31x** | **44.45** | `pass` |
| `combust.hetero.spray.f32` | `16384x64` | `vforce.10c` | 3.889 | 0.345 | **11.26x** | 4.732 | 0.786 | **6.02x** | 6.07 | `pass` |
| `combust.hetero.spray.f32` | `32768x64` | `vforce.10c` | 7.788 | 0.440 | **17.70x** | 9.120 | 1.335 | **6.83x** | 9.53 | `pass` |
| `combust.hetero.spray.f32` | `32768x128` | `vforce.10c` | 18.103 | 0.887 | **20.41x** | 17.594 | 2.501 | **7.03x** | 4.73 | `pass` |
| `combust.hetero.spray.f32` | `65536x128` | `vforce.10c` | 32.700 | 1.084 | **30.17x** | 31.887 | 1.112 | **28.68x** | 7.74 | `pass` |

### 2. Non-Default 20-Shape Survey (`seed=192`, `--reps 1`)

All 20 prime, odd, and rectangular shapes spanning every specialized and fallback GPU kernel tier (`k_kin_eval_gen` at $K=24$, `k_ign_sg32` at $K=19$, `k_eq_eval32` at $K=21$, `k_flame_gen` at $N=321$, `k_det_gen_*` at $N=641$) passed verification (**20/20 `pass`**, **18/20 wins** up to **49.05x**):

- `combust.hetero.kinetics.f32`: `11111x11x23` (**5.43x**), `25003x15x47` (**5.67x**), `19997x24x37` (**2.10x**, `k_kin_eval_gen`), `49157x13x53` (**7.55x**)
- `combust.hetero.ignite.f32`: `3331x7x31` (0.97x, small-batch parity under heavy host load), `6143x11x45` (**1.30x**), `2053x19x25` (**2.02x**, `k_ign_sg32`)
- `combust.hetero.equil.f32`: `7777x9x3` (**3.54x**), `15013x15x5` (**3.93x**), `6007x21x6` (0.45x, $K=21, E=6$ `k_eq_eval32` register-spilled fallback)
- `gpu.combust.flame1d.f32`: `97x99x33` (**3.42x**), `193x191x49` (**7.76x**), `67x321x27` (**1.93x**, `k_flame_gen`)
- `gpu.combust.detonation.f32`: `97x193x33` (**2.52x**), `173x333x45` (**3.43x**), `67x641x29` (**4.86x**, `k_det_gen_*`), `311x401x51` (**5.67x**)
- `combust.hetero.spray.f32`: `19191x47` (**20.17x**), `41017x93` (**49.05x**), `55555x111` (**4.74x**)

### 3. Sustained Thermal Stability (`6 x 30s` Holds)

Each case ran continuously at its largest default shape for 30 seconds (`58,556` total GPU/HETERO dispatches across 180 seconds, `0` errors), comparing the median per-call time during the early `0-5s` window against the late `25-30s` window:

| Case | Shape | Dispatches (30 s) | Early 0-5 s (ms) | Late 25-30 s (ms) | Overall Median (ms) | Throughput Retention |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `combust.hetero.kinetics.f32` | `65536x16x64` | 21,308 | 0.889 | 0.822 | 0.893 | **108.2%** |
| `combust.hetero.ignite.f32` | `16384x12x64` | 155 | 180.339 | 182.592 | 181.359 | **98.8%** |
| `combust.hetero.equil.f32` | `32768x16x5` | 3,798 | 7.071 | 6.155 | 6.186 | **114.9%** |
| `gpu.combust.flame1d.f32` | `512x256x64` | 3,241 | 8.888 | 9.713 | 9.005 | **91.5%** |
| `gpu.combust.detonation.f32` | `512x512x64` | 2,397 | 12.548 | 12.129 | 12.199 | **103.5%** |
| `combust.hetero.spray.f32` | `65536x128` | 27,657 | 1.082 | 1.075 | 1.079 | **100.6%** |
