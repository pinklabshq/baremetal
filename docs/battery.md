# Electrochemical Energy Storage, Lithium-Ion Battery Physics & BMS Engine (`battery`)

`baremetal` provides a self-contained lithium-ion battery physics, porous-electrode electrochemical transport, frequency-domain impedance, degradation aging, 3D electro-thermal runaway, and battery management state-estimation engine in `include/baremetal/battery.h`, `src/cpu_battery.c`, and `src/gpu_battery.m`.

All CPU kernels execute in pure normal-mode ARM64 NEON across the performance-core pool; all GPU kernels compile at runtime to Metal compute shaders under `MTLMathModeSafe` with a per-slot `MTLSharedEvent` scratch pool and zero completion handlers. `libbaremetal.dylib` has zero Apple compute framework dependencies (no `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`).

## Execution Modes and Unified-Memory `BM_BATTERY_HETERO`

A Metal context (`bm_gpu_battery_create`) runs in one of four modes:

- `BM_BATTERY_GPU`: executes on the 20-core Metal GPU and accepts both `MTLStorageModeShared` and `MTLStorageModePrivate` buffers.
- `BM_BATTERY_CPU`: executes directly on the multi-threaded ARM64 NEON CPU engine on shared buffers (strictly rejecting `MTLStorageModePrivate` on every active buffer slot with `BM_ERR_ARG`).
- `BM_BATTERY_HETERO`: partitions independent cell batches across the 20-core Metal GPU and 10-core NEON CPU on strict 128-byte cache-line-disjoint output boundaries across all active outputs, falling back cleanly when no aligned interior split exists.
- `BM_BATTERY_AUTO`: routes private buffers directly to the GPU and selects `BM_BATTERY_GPU` or `BM_BATTERY_HETERO` on shared buffers from batch geometry.

`BM_BATTERY_HETERO` maintains a shape-keyed warm-clock EMA calibration table guarded by a per-context mutex (`cal_lock`, also protecting `split_override` reads). Initial probes measure interior split throughput (`c = 1, 2`), trigger a GPU-alone probe at `c = 3` whenever `frac >= 0.50` to capture coarse 128B-aligned batches, rate-gate solo CPU probes (`cpu_rate >= 0.35 * gpu_rate` and `gpu_frac < 0.70`), re-probe once GPU DVFS clocks stabilize (`c = 8..10`, resetting stale cold baselines on a `1.25x` rate snap), and run periodic recalibration every 64 calls (preserving recalibration even when `frac <= 0.0` routes to the CPU). `bm_gpu_battery_set_split` pins an explicit GPU fraction in `(0.0f, 1.0f)` or restores adaptive calibration with `0.0f`.

All six pillars expose composable `bm_gpu_battery_*_f32_encode` entry points that pre-validate all descriptors, Metal device matches, full buffer bounds, overlaps, and exact PSO threadgroup/simdgroup limits, pre-allocate pooled scratch before opening a compute encoder on the caller's `MTLCommandBuffer`, and accept arbitrary 4-byte-aligned buffer offsets (`off = 4` verified across all six APIs inside one shared command buffer) plus an optional 12-word (`48`-byte) device summary buffer.

## Error Priority and Safety Contract

Every CPU, synchronous GPU, and `_encode` entry point enforces one deterministic status hierarchy:

1. `BM_ERR_ARG`: null required pointers, out-of-bounds dimensions/enums/flags, non-4-byte buffer offsets, Metal device mismatches (`buf.device != ctx->dev`, `cb.device != ctx->dev`), 32-bit offset wraparound or buffer range overruns (validated on required and active optional buffers before any CPU dispatch), input/output overlap, and private buffers under `BM_BATTERY_CPU` or `BM_BATTERY_HETERO`.
2. `BM_ERR_NONFINITE`: any NaN or Inf in parameters or input arrays, strictly taking precedence over range errors across CPU, shared GPU, and `MTLStorageModePrivate` buffers even when `info == NULL`.
3. `BM_ERR_RANGE`: out-of-domain finite values (out-of-bounds initial stoichiometry, non-positive diffusivity/porosity/temperature, non-PSD EKF covariance, non-monotonic OCV table, or derived-parameter overflow/underflow). Downstream GPU compute kernels read the shared status word uniformly (`simd_broadcast` / `threadgroup_barrier`) and exit immediately when upstream validation sets `ST_NONFINITE | ST_RANGE`.

Numerical kernels check `!isfinite` explicitly before every Metal `fmax`/`clamp` and ARM64 NEON `vminq`/`vmaxq` (`vceqq_f32` pre-check) and use direct division `/ x` rather than flush-to-zero reciprocal multiplies on G16.

## The Six Physics Pillars

### 1. Batched Single-Particle Model with Electrolyte (`SPMe`, `bm_{cpu,gpu}_battery_spme_f32`)

Integrates $B$ independent lithium-ion cells over $N_t$ time steps by coupling conservative spherical finite-volume solid-phase Fickian diffusion in anode and cathode particles with 1D three-region (anode / separator / cathode) electrolyte diffusion, nonlinear Butler-Volmer reaction overpotential, and ohmic drop:

$$\frac{\partial c_s}{\partial t} = \frac{1}{r^2}\frac{\partial}{\partial r}\!\left(r^2 D_s \frac{\partial c_s}{\partial r}\right), \qquad V_k = \frac{4}{3}\pi\bigl(r_{k+1/2}^3 - r_{k-1/2}^3\bigr) \propto 3k^2 + 3k + 1$$

$$\eta = \frac{2RT}{F}\operatorname{asinh}\!\left(\frac{j}{2 j_0}\right), \qquad V(t) = \bigl(U_p(y_s) - U_n(x_s)\bigr) + (\eta_p - \eta_n) + \frac{2RT(1-t_+)}{F}\ln\!\frac{\bar{c}_{e,p}}{\bar{c}_{e,n}} - I R_{\mathrm{ohm}}$$

Both spherical and electrolyte Crank-Nicolson ($\theta = 0.5$) / Backward-Euler ($\theta = 1.0$) tridiagonal solves are formulated in delta form $(V + \theta \lambda L)\,\Delta c = -\lambda L c + b$, guaranteeing bit-exact zero-current equilibrium and sub-ppm total lithium and electrolyte salt conservation. On CPU, four cells march in lockstep across 10 performance cores using 4-wide NEON (`float32x4_t`); on GPU, `k_spme_sram` ($N_r \le 16, N_e \le 12$) packs all state and tridiagonal diagonals into `15.6 KiB` of bank-conflict-free threadgroup SRAM with `32 x 17` coalesced I/O transposes and recomputes upper-diagonal Thomas multipliers in registers to eliminate local spills.

**Verified proofs:**
- Exact conservative spherical-shell lithium mass conservation $\sum_k V_k c_{s,k}(t) = \sum_k V_k c_{s,k}(0) - \frac{4\pi R_p^2}{F}\int_0^t j(\tau)\,d\tau$ to $< 10^{-5}$.
- Exact zero-current OCV equilibrium ($I = 0 \implies V(t) = U_p - U_n$, exact zero concentration drift) and total electrolyte salt conservation to $< 10^{-5}$.
- Exact analytical Carslaw-Jaeger spherical step-flux diffusion series parity and $< 10^{-5}$ parity across pure-`double`, 1T, 10T, GPU, HETERO, and AUTO.

### 2. Doyle-Fuller-Newman Pseudo-2D (`DFN` / `P2D`) Porous-Electrode Solver (`bm_{cpu,gpu}_battery_dfn_f32`)

Solves the fully coupled 1D through-thickness ($N_x = N_n + N_s + N_p$) and 1D radial ($N_r$) porous-electrode PDE system inside a single Metal command buffer:

$$\varepsilon_e \frac{\partial c_e}{\partial t} = \frac{\partial}{\partial x}\!\left(D_e^{\mathrm{eff}}\frac{\partial c_e}{\partial x}\right) + (1 - t_+)a j, \qquad -\frac{\partial}{\partial x}\!\left(\kappa_e^{\mathrm{eff}}\frac{\partial \phi_e}{\partial x} - \kappa_D^{\mathrm{eff}}\frac{\partial \ln c_e}{\partial x}\right) = a F j, \qquad -\frac{\partial}{\partial x}\!\left(\sigma_s^{\mathrm{eff}}\frac{\partial \phi_s}{\partial x}\right) = -a F j$$

At each time step, exact radial Schur-complement elimination writes surface concentration as $c_{s,\mathrm{surf}}(x) = c_{s,\mathrm{free}}(x) - \alpha_s j(x)$ via the normalized-flux impulse response $g_{\mathrm{imp}} = M_s^{-1}(s_c e_{N_r-1})$, reducing the coupled $(\phi_s, \phi_e)$ system to a strictly SPD $2 \times 2$ block-tridiagonal damped Newton solve coupled to an implicit electrolyte solve. On the GPU (`k_dfn_fast`, $N_x \le 32, N_r \le 8$), one 32-thread simdgroup maps 1-to-1 onto the $N_x$ spatial nodes using only `1.2 KiB` of threadgroup SRAM (`s_cs[8][32]` + radial prefactors), zero barriers inside the time-stepping loop, and 5-step register-only `simd_shuffle` Parallel Cyclic Reduction (`PCR`) for both the $2 \times 2$ block-tridiagonal and scalar electrolyte linear solves.

**Verified proofs:**
- Exact macroscopic charge neutrality $\int_0^{L_n} a_n F j_n\,dx = +I_{\mathrm{app}}$ and $\int_{L_n+L_s}^L a_p F j_p\,dx = -I_{\mathrm{app}}$ to $< 10^{-5}$.
- Exact total electrolyte salt conservation $\int_0^L \varepsilon_e(x) c_e(x,t)\,dx = \text{const}$ to $< 10^{-5}$.
- Exact low-C-rate convergence to `SPMe` and $< 10^{-5}$ parity across pure-`double`, 1T, 10T, GPU, HETERO, and AUTO.

### 3. Batched Complex Electrochemical Impedance Spectroscopy (`EIS`, `bm_{cpu,gpu}_battery_eis_f32`)

Evaluates batched complex impedance $Z(j\omega) = Z'(\omega) + j Z''(\omega)$ across $B$ cells and $N_\omega$ frequencies for three models: Randles + Constant Phase Element (`CPE`, $Y_{\mathrm{CPE}} = Q_{\mathrm{dl}}(j\omega)^\alpha$) + Finite-Length / Blocking Warburg diffusion ($\tanh(\sqrt{j\omega\tau})/\sqrt{j\omega\tau}$ or $\coth(\sqrt{j\omega\tau})/\sqrt{j\omega\tau}$), porous-electrode de Levie transmission line ($Z_{\mathrm{pore}} = \sqrt{R_{\mathrm{ion}} Z_{\mathrm{int}}}\coth\sqrt{R_{\mathrm{ion}}/Z_{\mathrm{int}}}$), and linearized P2D spherical solid-phase diffusion ($\tanh(z)/(z - \tanh(z))$), plus optional Cauchy principal-value Kramers-Kronig Hilbert transform residual and Nyquist characteristic features. Both CPU and GPU precompute $\log(\omega_k)$ / $\log_2(\omega_k)$ once across the shared frequency grid so CPE evaluation uses `expf` / `exp2` rather than per-cell `pow`.

**Verified proofs:**
- Exact high-frequency ohmic limit ($\lim_{\omega\to\infty} Z = R_0$), low-frequency DC resistance limit ($\lim_{\omega\to 0} Z = R_0 + R_{\mathrm{ct}} + R_W$), Randles semicircle peak ($\omega_{\mathrm{peak}} = 1/(R_{\mathrm{ct}} C_{\mathrm{dl}}) \implies Z'' = -R_{\mathrm{ct}}/2$), exact complex $\tanh(\sqrt{j\omega\tau})/\sqrt{j\omega\tau}$ identity, de Levie porous limit, and Kramers-Kronig Hilbert consistency to $< 10^{-5}$ across all execution modes.

### 4. Batched Calendar & Cycle Aging (`SEI` + Lithium Plating, `bm_{cpu,gpu}_battery_aging_f32`)

Integrates multi-thousand-cycle degradation across $B$ cells with exact analytical parabolic step updates for solvent-diffusion-limited SEI film growth, Arrhenius temperature scaling, cold high-rate lithium plating onset ($\eta_{\mathrm{pl}} < 0$), Loss of Lithium Inventory (`LLI`), Loss of Active Material (`LAM`), internal resistance growth, and interpolated 80% SoH End-of-Life (`EoL`) cycle prediction:

$$\frac{dL_{\mathrm{SEI}}}{dt} = \frac{k_{\mathrm{SEI}}(T)\exp(-\alpha_s F \eta_{\mathrm{SEI}} / (RT))}{L_{\mathrm{SEI}} + L_{\mathrm{lim}}}, \qquad \Delta L_{\mathrm{SEI}} = \frac{2 k_{\mathrm{eff}} \Delta t}{\sqrt{u^2 + 2 k_{\mathrm{eff}} \Delta t} + u}, \quad u = L_{\mathrm{SEI}} + L_{\mathrm{lim}}$$

**Verified proofs:**
- Exact analytical parabolic calendar SEI law $L_{\mathrm{SEI}}(t) = \sqrt{L_0^2 + 2 k_{\mathrm{SEI}} t}$ ($L_{\mathrm{lim}} = 0$) to $< 10^{-5}$.
- Strict monotonic capacity fade and resistance growth, exact zero-plating threshold ($\eta_{\mathrm{pl}} \ge 0 \implies Q_{\mathrm{pl}} = 0$), exact Arrhenius temperature scaling ratio, and $< 10^{-5}$ parity across pure-`double` and all execution modes.

### 5. 3D Coupled Electro-Thermal Pack & 4-Stage Arrhenius Runaway (`bm_{cpu,gpu}_battery_thermal3d_f32`)

Solves 3D anisotropic heat conduction with Bernardi irreversible + entropic electrical heating and 4-stage Hatchard/Kim exothermic decomposition kinetics (SEI, anode-electrolyte, cathode-electrolyte, electrolyte) inside a single Metal command buffer via explicit-Arrhenius / 3-sweep implicit ADI operator splitting:

$$\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot \bigl((k_x, k_y, k_z)\nabla T\bigr) + I(V_{\mathrm{ocv}} - V) - I T \frac{\partial U}{\partial T} + \sum_{s=1}^{4} \Delta H_s W_s R_s(T, c_s) - h_{\mathrm{conv}}(T - T_{\mathrm{amb}})$$

On the GPU, Z-sweeps fuse the 4-stage Arrhenius update and Z-Thomas solve, Y-sweeps run coalesced along X, and X-sweeps transpose 32 rows (`MAX_NX = 128`) or 16 rows (`MAX_NX = 256`) into bank-conflict-free threadgroup SRAM (`s_row[RBLK][MAX_NX + 1]`) for coalesced global reads/writes, reaching **128.6 GB/s** on `96x96x64x32` (**56.2%** of the 229 GB/s CPU reference).

**Verified proofs:**
- Exact adiabatic exothermic energy conservation $\Delta T_{\mathrm{adiab}} = \sum_{s=1}^4 \Delta H_s / c_p$ to $< 10^{-5}$.
- Exact analytical 1D steady-state parabolic conduction $T(x) = T_0 + \frac{q}{2k}x(L - x)$ and zero-source thermal equilibration conservation to $< 10^{-5}$.
- $< 10^{-5}$ parity across pure-`double`, 1T, 10T, GPU, and AUTO.

### 6. Batched 2-RC Thevenin `ECM` + Joseph-Form `EKF` BMS Estimator (`bm_{cpu,gpu}_battery_bms_ekf_f32`)

Estimates $x = [\mathrm{SoC}, V_1, V_2]^T$ across $B$ EV pack cells over $N_t$ steps with exact discrete exponential RC dynamics, analytic or piecewise-linear tabulated $\mathrm{OCV}(\mathrm{SoC})$ and Jacobian $H = [\frac{dU}{d\,\mathrm{SoC}}, -1, -1]$, symmetric positive-semidefinite Joseph-form covariance update $P^+ = (I - K H) P^- (I - K H)^T + K R K^T$, Normalized Innovation Squared (`NIS`) $\chi^2$ fault flagging, and optional online $R_0$/$\mathrm{SoH}$ adaptation. On the GPU, `k_ekf_run` streams `(I, V)` measurements and `(SoC, V_pred, NIS)` outputs through bank-conflict-free `32 x 33` threadgroup SRAM tiles while keeping all 3-state and 6-entry symmetric covariance registers on chip.

**Verified proofs:**
- Exact analytical RC exponential voltage relaxation $V_k(t) = I R_k (1 - e^{-t/\tau_k})$ to $< 10^{-6}$.
- Strict symmetric PSD covariance preservation ($P = P^T$, $\lambda_{\min}(P) > 0$) on every step.
- Exact pure Coulomb-counting limit ($R_{\mathrm{meas}} \to \infty \implies \mathrm{SoC}(t) = \mathrm{SoC}_0 - \frac{1}{Q}\int I\,dt$ to $< 10^{-6}$), synthetic SoC convergence from initial offset, and $< 10^{-5}$ parity across pure-`double` and all execution modes.

## Apple M4 Pro Benchmarks (`Mac16,7`, 10 P + 4 E Cores, 20-Core G16 GPU, 24 GiB)

### Default Shapes (`bm vs --cold --reps 3`, All 24/24 Hot and 24/24 Cold Win, `check=pass`)

| Case | Size | Fastest Passing Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | Ours `rel_l2` |
|---|---|---|---:|---:|---:|---:|---:|
| `battery.hetero.spme.f32` | `1024x128` | `vforce.10c` | 0.675 | 0.504 | **1.34x** | **1.32x** | `8.40e-08` |
| `battery.hetero.spme.f32` | `2048x128` | `vforce.10c` | 1.245 | 0.935 | **1.33x** | **1.31x** | `8.25e-08` |
| `battery.hetero.spme.f32` | `2048x256` | `vforce.10c` | 2.448 | 1.819 | **1.35x** | **1.33x** | `1.11e-07` |
| `battery.hetero.spme.f32` | `4096x256` | `vforce.10c` | 4.789 | 2.368 | **2.02x** | **1.89x** | `1.11e-07` |
| `gpu.battery.dfn.f32` | `64x64` | `vforce.10c` (`mpsg` 658 ms) | 6.196 | 3.359 | **1.84x** | **1.84x** | `2.13e-07` |
| `gpu.battery.dfn.f32` | `128x64` | `vforce.10c` (`mpsg` 660 ms) | 11.728 | 4.345 | **2.70x** | **2.67x** | `2.44e-07` |
| `gpu.battery.dfn.f32` | `128x128` | `vforce.10c` (`mpsg` 1320 ms) | 23.253 | 8.529 | **2.73x** | **2.76x** | `4.51e-07` |
| `gpu.battery.dfn.f32` | `256x128` | `vforce.10c` (`mpsg` 1317 ms) | 46.580 | 13.308 | **3.50x** | **3.40x** | `4.72e-07` |
| `battery.hetero.eis.f32` | `4096x128` | `mpsg.l0.ev` | 1.845 | 0.325 | **5.69x** | **2.29x** | `1.97e-05` |
| `battery.hetero.eis.f32` | `8192x128` | `vforce.10c` | 3.943 | 0.768 | **5.13x** | **5.83x** | `2.04e-05` |
| `battery.hetero.eis.f32` | `8192x256` | `vforce.10c` | 7.662 | 1.104 | **6.94x** | **6.56x** | `1.89e-05` |
| `battery.hetero.eis.f32` | `16384x256` | `vforce.10c` | 15.424 | 1.496 | **10.31x** | **10.41x** | `1.83e-05` |
| `battery.hetero.aging.f32` | `4096x2000` | `vforce.10c` | 3.162 | 0.745 | **4.24x** | **3.60x** | `1.91e-07` |
| `battery.hetero.aging.f32` | `8192x2000` | `vforce.10c` | 6.289 | 1.109 | **5.67x** | **5.34x** | `1.87e-07` |
| `battery.hetero.aging.f32` | `8192x4000` | `vforce.10c` | 12.528 | 1.675 | **7.48x** | **6.40x** | `1.99e-07` |
| `battery.hetero.aging.f32` | `16384x4000` | `vforce.10c` | 25.879 | 2.756 | **9.39x** | **9.01x** | `2.46e-07` |
| `gpu.battery.thermal3d.f32` | `64x64x32x32` | `mpsg.exl1` | 9.020 | 3.108 | **2.90x** | **2.88x** | `1.07e-09` |
| `gpu.battery.thermal3d.f32` | `64x64x64x32` | `mpsg.exl0` | 15.439 | 5.380 | **2.87x** | **2.88x** | `7.54e-10` |
| `gpu.battery.thermal3d.f32` | `96x96x64x32` | `mpsg.l0.ev` | 35.018 | 8.294 | **4.22x** | **4.27x** | `5.03e-10` |
| `gpu.battery.thermal3d.f32` | `128x128x64x32` | `mpsg.exl0` | 78.756 | 17.037 | **4.62x** | **4.61x** | `3.77e-10` |
| `battery.hetero.bms_ekf.f32` | `4096x256` | `vforce.10c` | 1.347 | 1.235 | **1.09x** | **1.87x** | `3.50e-07` |
| `battery.hetero.bms_ekf.f32` | `8192x256` | `vforce.10c` | 2.654 | 0.992 | **2.68x** | **2.47x** | `3.52e-07` |
| `battery.hetero.bms_ekf.f32` | `8192x512` | `vforce.10c` | 5.344 | 2.269 | **2.36x** | **3.23x** | `3.99e-07` |
| `battery.hetero.bms_ekf.f32` | `16384x512` | `vforce.10c` | 10.882 | 2.808 | **3.88x** | **3.81x** | `4.00e-07` |

### Non-Default Prime/Odd 20-Shape Survey (`--reps 3`, 20/20 Pass and Win)

| Case | Prime/Odd Shapes | Speedup Range | Max `rel_l2` |
|---|---|---:|---:|
| `battery.hetero.spme.f32` | `773x97`, `1543x131`, `2311x193`, `3571x227` | **1.31x–1.36x** | `1.07e-07` |
| `gpu.battery.dfn.f32` | `47x53`, `97x71`, `193x101` | **1.39x–3.99x** | `3.75e-07` |
| `battery.hetero.eis.f32` | `3079x97`, `6151x131`, `9221x193`, `12301x227` | **1.34x–6.83x** | `2.10e-05` |
| `battery.hetero.aging.f32` | `3079x1511`, `6151x2503`, `12301x3511` | **1.89x–9.10x** | `2.03e-07` |
| `gpu.battery.thermal3d.f32` | `47x53x29x23`, `71x67x43x29`, `101x89x53x31` | **3.19x–4.73x** | `1.44e-09` |
| `battery.hetero.bms_ekf.f32` | `3079x193`, `6151x311`, `12301x419` | **1.10x–3.34x** | `3.84e-07` |

### Sustained 6 x 30s Thermal Holds (`info == NULL`, Steady-State Stability)

| Case | Shape | Calls (30s) | First-10s Median | Last-10s Median | Drift | End `rel_l2` | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `battery.hetero.spme.f32` | `2048x256` | 13,291 | 1.933 ms | 2.119 ms | `+9.61%` | `0.00e+00` | PASS |
| `gpu.battery.dfn.f32` | `128x64` | 7,219 | 4.154 ms | 4.155 ms | `+0.02%` | `2.84e-07` | PASS |
| `battery.hetero.eis.f32` | `8192x256` | 33,138 | 0.914 ms | 0.889 ms | `-2.80%` | `2.82e-07` | PASS |
| `battery.hetero.aging.f32` | `8192x4000` | 18,160 | 1.683 ms | 1.604 ms | `-4.72%` | `1.44e-07` | PASS |
| `gpu.battery.thermal3d.f32` | `96x96x64x32` | 3,539 | 8.460 ms | 8.499 ms | `+0.46%` | `2.08e-07` | PASS |
| `battery.hetero.bms_ekf.f32` | `8192x512` | 19,095 | 1.585 ms | 1.509 ms | `-4.78%` | `9.81e-08` | PASS |
