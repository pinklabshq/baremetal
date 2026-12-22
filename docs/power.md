# Baremetal Bulk Electric Power Systems & Transmission Grid Simulation Engine (`power`)

## Architecture Overview

The `power` module provides a self-contained, Apple-compute-free bulk electric power systems and transmission grid simulation engine inside `libbaremetal.dylib`, targeting Apple Silicon across three execution tiers:

- **10-Core Normal-Mode ARM64 NEON CPU (`src/cpu_power.c`):** Pure C11 with normal-mode NEON SIMD (`0` SVE instructions outside streaming mode), lock-free per-thread scratch managed via `pthread_key_t` destructors, contiguous-stride NEON SPD Cholesky inversion ($A^{-1} = L^{-T} L^{-1}$, $n^3/2$ FLOPs with Gauss-Jordan fallback), direct `/ scale` rescaling without flush-to-zero reciprocals, and deterministic multi-threading via `bm_pool_run`.
- **20-Core Metal GPU (`src/gpu_power.m`):** Runtime-compiled pure compute Metal Shading Language (`MTLMathModeSafe`), single-`MTLCommandBuffer` pipelines for all six simulation pillars, `threadExecutionWidth == 32u` guards on simdgroup-32 pipelines, per-slot `MTLSharedEvent` scratch pooling (`0` `addCompletedHandler` callbacks), and composable `_encode` entry points that validate descriptors and pre-allocate all scratch buffers (`<= UINT32_MAX` per buffer, `<= 4 GiB` total) before opening `[cb computeCommandEncoder]`.
- **Whole-Machine Unified-Memory Heterogeneous Execution (`BM_POWER_HETERO`):** Splits batched operating scenarios (`ybus_mismatch`, `acpf`, `dcopf`, `transient_swing`), single-branch outage sets (`contingency_n1`), and faulted-bus sweeps (`short_circuit`) across the 20-core Metal GPU and 10-core NEON CPU on strict **128-byte cache-line-disjoint output boundaries** (falling back cleanly when no aligned split exists). Shape-keyed warm-clock EMA calibration runs two GPU warmup dispatches before measuring solo GPU, solo CPU, and split wall-clock timings, retains 64-call periodic recalibration even on `frac <= 0.0` CPU-only paths, enforces a GPU-alone guard, and supports explicit `bm_gpu_power_set_split` overrides.

`libbaremetal.dylib` links strictly against `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libSystem`, and `libobjc` (`0` undefined symbols from `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`).

---

## Simulation Pillars & Mathematical Proofs

### 1. Sparse Complex Bus Admittance (`Y_bus`) Assembly & Kirchhoff Power Mismatch (`bm_{cpu,gpu}_power_ybus_mismatch_f32`)

Assembles the sparse CSR complex bus admittance matrix $Y_{\text{bus}} = G + jB$ from transmission-line $\pi$-models $(R, X, B_{\text{sh}})$, off-nominal tap-changing phase-shifting transformers ($a e^{j\phi}$), and bus shunts ($G_s + jB_s$), then evaluates batched complex power injections $S_i = V_i (Y_{\text{bus}} V)_i^* = P_i + jQ_i$ and exact PQ/PV/Slack active and reactive mismatches $(\Delta P_i, \Delta Q_i)$ across $B$ scenarios:

- **Off-nominal transformer $\pi$-stamp:** With series admittance $y = 1/(R + jX)$ computed via overflow-safe complex division,
  $$Y_{tt} = y + j\frac{B_{\text{sh}}}{2}, \quad Y_{ff} = \frac{Y_{tt}}{a^2}, \quad Y_{ft} = -\frac{y}{a e^{-j\phi}}, \quad Y_{tf} = -\frac{y}{a e^{+j\phi}}.$$
- **GPU & CPU kernels:** `k_asm_ybus_all` fuses shunt and branch atomic-float CSR assembly; `k_ybus_mis_tg` caches per-scenario rectangular voltages $V_i = |V_i|(\cos\theta_i + j\sin\theta_i)$ in threadgroup SRAM (up to 4,096 buses) with fused `vm/va/ps/qs` validation (`NONFINITE > RANGE`) and hardware `sincos`. Larger grids spill cleanly to `k_ybus_rect_large` + `k_ybus_mis_large`.
- **Verification:** Matches independent pure-`double` complex $I = Y_{\text{bus}} V, S = V \odot I^*$ to `rel_l2 < 1e-6`, satisfies exact zero-loss conservation $\sum_i P_i = 0$ on lossless networks ($R = G_s = 0$), reproduces the exact analytical 2-bus power-angle curve $P_{\text{from}} = \frac{|V_f||V_t|}{X}\sin(\theta_f - \theta_t)$, and confirms asymmetric phase-shifter currents ($Y_{ft} \ne Y_{tf}$) with exact complex power balance $S_{\text{from}} + S_{\text{to}} = S_{\text{loss}}$.

### 2. Polar Newton-Raphson & Stott-Alsac Fast-Decoupled (`XB`/`BX`) AC Power Flow (`bm_{cpu,gpu}_power_acpf_f32`)

Solves full nonlinear AC power flow $P_i(V, \theta) = P_i^{\text{spec}}$, $Q_i(V, \theta) = Q_i^{\text{spec}}$ across $B$ stochastic renewable/load scenarios inside a single `MTLCommandBuffer`, supporting full damped polar Newton-Raphson (`BM_POWER_ACPF_NR`), Stott-Alsac Fast-Decoupled Load Flow (`BM_POWER_ACPF_FDLF_XB` and `BM_POWER_ACPF_FDLF_BX`), and PV-to-PQ reactive-limit switching (`BM_POWER_ACPF_ENFORCE_QLIM`, $Q_{\min} \le Q_i \le Q_{\max}$):

- **Register-blocked TG-SRAM FDLF (`k_fdlf_tg4_solve` / `k_fdlf_tg_solve`):** For shared-memory FDLF without dynamic Q-limit switching ($N \le 256$), `bm_power_acpf_prep_host` validates topology, assembles $Y_{\text{bus}}$, constructs constant symmetric matrices $B'$ and $B''$, and Cholesky-inverts both on the CPU in ~30 µs; `k_fdlf_tg4_solve` then solves 4 scenarios per threadgroup in `float4` registers with contiguous symmetric-matrix reads and fused per-scenario input validation (`NONFINITE > RANGE`). Private-buffer and `_encode` paths retain 100% on-device GPU assembly and Gauss-Jordan inversion (`k_dense_invert`).
- **Full Polar Newton-Raphson (`k_nr_batch`):** Assembles the exact polar Jacobian $J = \begin{bmatrix} H & N \\ M & L \end{bmatrix}$ per scenario with backtracking damping and PV-to-PQ reactive-limit enforcement.
- **Verification:** Converges to $\|\Delta P, \Delta Q\|_\infty < 10^{-5}$ on 5/14/30/57/118/300-bus meshed test grids with `1T == 10T == GPU == HETERO == AUTO` parity (`< 1e-5` on $|V|$ and $\theta$), verified quadratic Newton convergence rate, and strict PV reactive-limit enforcement $Q_{\min} \le Q_i \le Q_{\max}$.

### 3. Sherman-Morrison-Woodbury `N-1` Contingency & LODF/PTDF Security Screening (`bm_{cpu,gpu}_power_contingency_n1_f32`)

Screens $K$ single-branch (`N-1`) outages across an $N$-bus, $M$-branch network and $B$ load scenarios directly from the DC bus reactance matrix $X_{\text{bus}} = B_{\text{bus}}^{-1}$:

- **Exact Woodbury update:** For outaged branch $k = (f_k, t_k)$ with susceptance $b_k$, let $z_k = X_{\text{bus}}[f_k, :] - X_{\text{bus}}[t_k, :]$. Then $\text{PTDF}_{l, k} = b_l (z_k[f_l] - z_k[t_l])$, $\text{LODF}_{l, k} = \frac{\text{PTDF}_{l, k}}{1 - \text{PTDF}_{k, k}}$ ($l \ne k$, $\text{LODF}_{k, k} = -1$), and post-contingency flow is $f_l^{(k)} = f_l^0 + \text{LODF}_{l, k} f_k^0$.
- **Islanding detection:** Radial and bridge cuts satisfy $|1 - \text{PTDF}_{k, k}| < \epsilon_{\text{island}}$ (`island_tol`), detected before division so `0/0 = NaN` never occurs and flagged deterministically in `is_island_out`.
- **GPU & CPU kernels:** `k_cont_n1_tg` caches $z_k$ in threadgroup SRAM (up to 7,168 buses) and performs simdgroup reductions with double-float (`df_add`) severity accumulation ($\text{PI} = \frac{1}{2}\sum_l (|f_l^{(k)}|/F_l^{\max})^2$) and deterministic lowest-index tie breaking for `worst_branch_out`. The CPU worker (`cont_range_worker`) runs 4-wide NEON with exact `float64x2_t` severity accumulation.
- **Verification:** Every non-islanding post-contingency flow matches full branch removal and refactorization of $B_{\text{bus}}^{(-k)}\theta^{(-k)} = P$ to `max_abs < 1e-5`, and radial/bridge branches are flagged with zero `NaN`s.

### 4. Batched DC Optimal Power Flow (`DC-OPF`) & Exact Locational Marginal Prices (`bm_{cpu,gpu}_power_dcopf_f32`)

Solves quadratic-cost economic dispatch across $B$ demand/capacity scenarios inside a single `MTLCommandBuffer`:
$$\min_{p_g, \theta} \sum_{g=1}^G \left(\tfrac{1}{2} c_{2,g} p_g^2 + c_{1,g} p_g\right) \quad \text{s.t.} \quad B_{\text{bus}}\theta = C_g p_g - p_d, \;\; p_g^{\min} \le p_g \le p_g^{\max}, \;\; |b_l(\theta_{f_l} - \theta_{t_l})| \le F_l^{\max}.$$

- **Scaled ADMM + exact dual LMP recovery:** Eliminates $\theta$ via $\theta = X_{\text{bus}}(C_g p_g - p_d)$, forms the $G \times G$ SPD KKT matrix $Q_{\text{ADMM}} = \operatorname{diag}(c_{2,s} + \sigma) + \rho A_{\text{con}}^T A_{\text{con}}$ once across the batch, Cholesky-inverts $Q_{\text{ADMM}}^{-1}$ via NEON (`bm_power_dcopf_prep_host`), and runs over-relaxed ADMM (`alpha`, `rho`) in threadgroup SRAM (`k_dcopf_tg_solve` for smaller batches to saturate all 20 GPU cores, and 4-scenario register-blocked `k_dcopf_tg4_solve` for $B \ge 200$). Exact nodal Locational Marginal Prices are recovered via $\lambda_i = \lambda_{\text{sys}} - (X_{\text{bus}} q_{\text{cong}})_i$.
- **Verification:** Primal power-balance and thermal feasibility `< 1e-4`, dual stationarity $c_{2,g} p_g^* + c_{1,g} - \lambda_{b(g)} - \underline{\mu}_g + \overline{\mu}_g = 0$ and complementarity `< 1e-4`, uniform equal-marginal-cost LMPs on uncongested grids, and exact analytical congested 3-bus triangle LMP parity.

### 5. Multi-Machine Electromechanical Swing-Equation Transient Stability (`bm_{cpu,gpu}_power_transient_swing_f32`)

Integrates $B$ fault/clearing contingency scenarios across $G$ synchronous generators inside a single `MTLCommandBuffer`:
$$M_i \ddot{\delta}_i + D_i \dot{\delta}_i = P_{m,i} - P_{e,i}(\boldsymbol{\delta}), \qquad P_{e,i}(\boldsymbol{\delta}) = \sum_{j=1}^G E_i E_j \bigl(G_{ij}\cos(\delta_i - \delta_j) + B_{ij}\sin(\delta_i - \delta_j)\bigr),$$
with exact pre-fault / during-fault / post-fault Kron-reduced admittance bank switching at $t_{\text{fault}}$ and $t_{\text{clear}}$ using classical RK4 (`BM_POWER_INTEG_RK4`) or symplectic Velocity-Verlet (`BM_POWER_INTEG_VERLET`):

- **Coalesced transposed banks & simdgroup-32 tier:** `k_swing_transpose` transposes $Y_{\text{red}}$ banks once into contiguous-stride `yg_t`/`yb_t` layout; for $G \le 32$, `k_swing_sg32` packs 4 scenarios per 128-thread threadgroup (1 simdgroup per scenario) using `simd_shuffle` exchange with **zero threadgroup barriers** inside the time-stepping loop. For $32 < G \le 256$, `k_swing_fast` uses ping-pong double-buffered threadgroup SRAM and `sincos`.
- **Verification:** On undamped ($D_i = 0$) lossless Single-Machine Infinite-Bus (`SMIB`) and multi-machine classical grids, total Hamiltonian transient energy $V(\delta, \omega) = \sum_i \frac{1}{2} M_i \omega_i^2 - \sum_i P_{m,i}\delta_i - \sum_{i<j} E_i E_j B_{ij}\cos(\delta_i - \delta_j)$ is conserved to `< 1e-5` across hundreds of steps, and SMIB critical clearing angle matches exact analytical equal-area $\cos\delta_{\text{cr}} = (\pi - 2\delta_0)\sin\delta_0 - \cos\delta_0$.

### 6. Symmetrical-Component 3-Phase & SLG Short-Circuit Analysis (`bm_{cpu,gpu}_power_short_circuit_f32`)

Computes balanced 3-phase ($I_f^{(3\phi)} = V_i^{\text{pre}} / (Z_{ii}^{(1)} + Z_{f,i})$) and unbalanced single-line-to-ground ($I_f^{(\text{SLG})} = 3 V_i^{\text{pre}} / (Z_{ii}^{(0)} + Z_{ii}^{(1)} + Z_{ii}^{(2)} + 3 Z_{f,i})$) fault currents, post-fault bus voltage magnitudes, sag counts (`|V| < v_sag_thresh`), and optional full $N \times N$ 3-phase post-fault voltage profiles across all $N$ faulted buses in parallel:

- **Fused squared-magnitude inner loop:** Both `k_sc_solve` (GPU) and `sc_range_worker` (4-wide NEON CPU) fuse 3-phase and SLG sweeps into a single pass over sequence matrices using squared-magnitude comparisons (avoiding per-element `sqrt`/division in the $O(N^2)$ loop, with automatic overflow-safe `cabs_safe` fallback on extreme or non-finite values and strict `NONFINITE > RANGE` status priority).
- **Verification:** Matches independent pure-`double` Fortescue sequence solves to `rel_l2 < 1e-6`, verifies exact zero voltage at bolted 3-phase faulted buses ($V_i^{(1),\text{fault}} = 0$ when $Z_f = 0$), and reproduces exact `Z2 == Z1` symmetric-network aliasing.

---

## API & Validation Contract

Header: `include/baremetal/power.h` (re-exported via `include/baremetal/baremetal.h`).

- **Status priority:** `BM_ERR_NONFINITE > BM_ERR_RANGE > BM_ERR_ARG` across all six descriptor validators (`bm_power_*_desc_check`) and data validation paths (including `MTLStorageModePrivate` GPU buffers).
- **Aliasing & bounds:** All CPU functions enforce `check_ptr_overlaps` (`BM_ERR_ARG`); all GPU and `_encode` functions enforce `check_mtl_overlaps` and 32-bit offset-wraparound guards in `check_range`.
- **Private-buffer matrix:** `BM_POWER_CPU` and `BM_POWER_HETERO` reject any `MTLStorageModePrivate` buffer with `BM_ERR_ARG`; `BM_POWER_GPU` and `BM_POWER_AUTO` accept private inputs and outputs (routing `AUTO` to GPU whenever any buffer is private).
- **Composable `_encode` APIs:** All six pillars provide `bm_gpu_power_*_encode` entry points accepting a caller-owned `MTLCommandBuffer`, arbitrary 4-byte-aligned buffer offsets, and an optional 4-word summary buffer (`BM_POWER_SUMMARY_WORDS`). All scratch buffers are reserved before `[cb computeCommandEncoder]` is opened.

---

## Apple M4 Pro Benchmark Results (`bm vs --sweeps 3 --cold`)

Measured under exclusive hardware lock on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, macOS 27.2, `load = 3.78–8.55`) with `info = NULL` in all timed loops. Every case passed accuracy verification (`24/24 pass`), and all 12 `--corrupt` negative probes (`6 cases × {base, ours}`) returned exit code `1`.

### 1. `power.hetero.ybus_mismatch.f32` (CSR `Y_bus` Assembly & Batched Kirchhoff Mismatch)

Races all 10 passing baselines (`mpsg.ex1/ex0/l1/l0` with and without `.ev`, Accelerate `vForce + 10c GCD`, and zero-malloc `10c GCD`):

| Size ($B \times N$) | Winning Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Sweep Ratios | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s | Check |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `256x1024` | `gcd10,vf+gcd10` | 0.383 | 0.255 | **1.51x** | 1.30–1.53 | 0.382 | 0.298 | **1.28x** | 33.1 | `p=1.53e-07 q=1.83e-06 m=9.91e-08` |
| `512x2048` | `vf+gcd10` | 0.864 | 0.445 | **1.94x** | 1.89–2.18 | 0.871 | 0.295 | **2.95x** | 75.7 (114.1 cold) | `p=1.58e-07 q=1.97e-06 m=1.10e-07` |
| `1024x4096` | `vf+gcd10` | 3.926 | 1.156 | **3.40x** | 2.71–3.39 | 4.234 | 1.536 | **2.76x** | 116.3 | `p=1.64e-07 q=2.13e-06 m=1.16e-07` |
| `2048x4096` | `vf+gcd10` | 7.718 | 2.204 | **3.50x** | 3.43–3.55 | 7.638 | 2.216 | **3.45x** | **121.9** | `p=1.63e-07 q=2.10e-06 m=1.13e-07` |

### 2. `power.hetero.acpf_batch.f32` (Batched Stott-Alsac FDLF AC Power Flow)

Races Accelerate `$NEWLAPACK` + 10c GCD (`lap+gcd10`), Accelerate `cblas_sgemm` + 10c GCD (`blas+gcd10`), and zero-malloc `10c GCD`:

| Size ($B \times N$) | Winning Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Sweep Ratios | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `256x30` | `lap+gcd10` | 0.153 | 0.062 | **2.47x** | 2.45–2.50 | 0.163 | 0.083 | **1.96x** | `vm=8.34e-07 va=1.29e-05 conv=256/256` |
| `512x57` | `lap+gcd10` | 0.447 | 0.245 | **1.83x** | 1.82–1.84 | 0.445 | 0.263 | **1.70x** | `vm=8.34e-07 va=9.22e-07 conv=512/512` |
| `1024x118` | `blas+gcd10` | 1.384 | 1.123 | **1.23x** | 1.19–1.25 | 1.349 | 1.112 | **1.21x** | `vm=9.54e-07 va=2.10e-06 conv=1024/1024` |
| `2048x118` | `blas+gcd10` | 2.335 | 1.365 | **1.71x** | 1.64–1.75 | 2.258 | 1.417 | **1.59x** | `vm=9.54e-07 va=2.35e-06 conv=2048/2048` |

### 3. `power.hetero.contingency_n1.f32` (Woodbury `N-1` LODF/PTDF Contingency Screening)

Races all 10 baselines (`mpsg.ex1/ex0/l1/l0` ± `.ev`, Accelerate `cblas_sgemm`, and zero-malloc `10c GCD`):

| Size ($K \times M$) | Winning Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Sweep Ratios | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `512x1024` | `gcd10` | 0.096 | 0.073 | **1.31x** | 1.27–1.87 | 0.098 | 0.091 | **1.08x** | `ml=7.37e-09 sv=4.99e-07 ovd=0` |
| `1024x2048` | `gcd10` | 0.323 | 0.232 | **1.39x** | 1.35–1.41 | 0.312 | 0.241 | **1.30x** | `ml=5.71e-09 sv=6.84e-07 ovd=0` |
| `2048x4096` | `gcd10` | 1.250 | 0.705 | **1.77x** | 1.77–1.78 | 1.198 | 0.692 | **1.73x** | `ml=0.00e+00 sv=1.05e-06 ovd=0` |
| `4096x8192` | `gcd10` | 5.131 | 0.964 | **5.32x** | 5.30–5.49 | 5.095 | 1.412 | **3.61x** | `ml=0.00e+00 sv=1.07e-06 ovd=0` |

### 4. `power.hetero.dcopf_batch.f32` (Batched ADMM DC-OPF & Exact LMPs)

Races Accelerate `cblas_sgemm` + 10c GCD (`blas+gcd10`) and zero-malloc `10c GCD`:

| Size ($B \times N$) | Winning Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Sweep Ratios | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `128x57` | `gcd10` | 0.736 | 1.113 | 0.66x | 0.63–1.09 | 0.734 | 1.142 | 0.64x | `pg=1.38e-05 lmp=3.65e-06 obj=1.06e-05` |
| `256x118` | `gcd10` | 5.514 | 2.490 | **2.22x** | 2.21–2.22 | 5.498 | 2.482 | **2.22x** | `pg=3.47e-05 lmp=5.85e-06 obj=7.69e-06` |
| `512x118` | `gcd10` | 11.020 | 4.337 | **2.54x** | 2.54–2.54 | 11.007 | 4.331 | **2.54x** | `pg=3.49e-05 lmp=5.66e-06 obj=7.82e-06` |
| `1024x118` | `blas+gcd10` | 18.430 | 7.073 | **2.61x** | 2.59–2.62 | 18.422 | 7.063 | **2.61x** | `pg=3.46e-05 lmp=5.88e-06 obj=7.76e-06` |

*(At the smallest 57-bus, 7-generator grid (`128x57`, 0.73 ms), sub-millisecond L1-resident CPU ADMM beats Metal dispatch/calibration overhead on two of three sweeps; above 118 buses, register-blocked `k_dcopf_tg4_solve` delivers 2.22x–2.61x consistently hot and cold.)*

### 5. `power.hetero.transient_swing.f32` (Single-CB Multi-Machine RK4 Swing Stability)

Races all 10 baselines (`mpsg.ex1/ex0/l1/l0` ± `.ev`, Accelerate `vForce + 10c GCD`, and zero-malloc `10c GCD`):

| Size ($B \times G \times S$) | Winning Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Sweep Ratios | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `512x32x256` | `mg.ex0.ev,mg.ex1.ev` | 25.160 | 4.114 | **6.12x** | 6.11–6.12 | 25.165 | 4.100 | **6.14x** | `d=6.88e-08 w=1.54e-07 sp=6.21e-08` |
| `1024x32x256` | `mg.ex1,mg.ex0.ev` | 32.740 | 7.781 | **4.21x** | 4.15–4.46 | 32.461 | 7.802 | **4.16x** | `d=6.88e-08 w=1.54e-07 sp=6.50e-08` |
| `1024x64x256` | `mg.ex0.ev,mg.l1.ev` | 52.727 | 14.411 | **3.66x** | 3.65–3.66 | 52.683 | 14.412 | **3.66x** | `d=6.89e-08 w=1.52e-07 sp=6.25e-08` |
| `2048x64x256` | `mg.l1.ev,mg.ex1` | 87.837 | 27.949 | **3.14x** | 3.14–3.15 | 87.674 | 27.932 | **3.14x** | `d=6.84e-08 w=1.51e-07 sp=6.35e-08` |

### 6. `power.hetero.short_circuit.f32` (All-Bus 3-Phase & SLG Short-Circuit Screening)

Races all 10 baselines (`mpsg.ex1/ex0/l1/l0` ± `.ev`, Accelerate `cblas_cgemm`, and zero-malloc `10c GCD`):

| Size ($N$) | Winning Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Sweep Ratios | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s | Check |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `512` | `gcd10` | 0.177 | 0.082 | **2.14x** | 2.13–2.15 | 0.178 | 0.102 | **1.74x** | 76.7 | `i3=8.16e-08 is=8.94e-08 v=6.48e-08` |
| `1024` | `gcd10` | 0.677 | 0.276 | **2.45x** | 2.42–2.43 | 0.680 | 0.285 | **2.39x** | 91.4 | `i3=8.27e-08 is=8.65e-08 v=6.37e-08` |
| `2048` | `gcd10` | 2.787 | 0.518 | **5.38x** | 3.85–5.53 | 2.703 | 0.739 | **3.66x** | 194.4 | `i3=8.04e-08 is=8.76e-08 v=6.30e-08` |
| `4096` | `gcd10` | 11.318 | 1.633 | **6.93x** | 6.87–6.99 | 11.199 | 1.664 | **6.73x** | **246.6** | `i3=7.86e-08 is=8.57e-08 v=6.36e-08` |

---

## 20-Shape Non-Default Survey (`seed=167`, `--reps 5`)

All 20 deterministically sampled non-default shapes across all six cases passed verification (`20/20 pass`, `16/20 wins`, geometric mean **1.900x**, peak **6.256x**):

| # | Case | Size | Winning Base | Base (µs) | Ours (µs) | Ratio | Check |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | `power.hetero.ybus_mismatch.f32` | `448x768` | `vf+gcd10` | 201.0 | 239.1 | 0.841x | `pass` |
| 2 | `power.hetero.ybus_mismatch.f32` | `640x3072` | `vf+gcd10` | 1293.8 | 845.6 | **1.530x** | `pass` |
| 3 | `power.hetero.ybus_mismatch.f32` | `640x768` | `vf+gcd10` | 274.8 | 364.9 | 0.753x | `pass` |
| 4 | `power.hetero.ybus_mismatch.f32` | `1536x768` | `gcd10` | 801.3 | 557.0 | **1.438x** | `pass` |
| 5 | `power.hetero.acpf_batch.f32` | `768x118` | `blas+gcd10` | 1113.7 | 859.9 | **1.295x** | `pass` |
| 6 | `power.hetero.acpf_batch.f32` | `384x30` | `lap+gcd10` | 197.7 | 89.6 | **2.206x** | `pass` |
| 7 | `power.hetero.acpf_batch.f32` | `1536x30` | `lap+gcd10` | 740.3 | 330.8 | **2.238x** | `pass` |
| 8 | `power.hetero.contingency_n1.f32` | `640x2560` | `gcd10` | 251.2 | 224.7 | **1.118x** | `pass` |
| 9 | `power.hetero.contingency_n1.f32` | `1280x5120` | `gcd10` | 943.0 | 550.5 | **1.713x** | `pass` |
| 10 | `power.hetero.contingency_n1.f32` | `640x6144` | `gcd10` | 575.2 | 342.5 | **1.679x** | `pass` |
| 11 | `power.hetero.contingency_n1.f32` | `3072x3072` | `gcd10` | 1345.7 | 814.0 | **1.653x** | `pass` |
| 12 | `power.hetero.dcopf_batch.f32` | `192x42` | `gcd10` | 1154.8 | 1652.9 | 0.699x | `pass` |
| 13 | `power.hetero.dcopf_batch.f32` | `160x42` | `gcd10` | 1095.3 | 1395.3 | 0.785x | `pass` |
| 14 | `power.hetero.dcopf_batch.f32` | `160x118` | `gcd10` | 3486.6 | 2427.5 | **1.436x** | `pass` |
| 15 | `power.hetero.transient_swing.f32` | `384x24x192` | `vf+gcd10` | 10989.9 | 2429.2 | **4.524x** | `pass` |
| 16 | `power.hetero.transient_swing.f32` | `1280x48x128` | `mg.l1.ev` | 27120.8 | 6860.3 | **3.953x** | `pass` |
| 17 | `power.hetero.transient_swing.f32` | `768x48x128` | `mg.ex1.ev` | 20838.2 | 3803.5 | **5.479x** | `pass` |
| 18 | `power.hetero.short_circuit.f32` | `1536` | `gcd10` | 1368.4 | 340.5 | **4.019x** | `pass` |
| 19 | `power.hetero.short_circuit.f32` | `3072` | `gcd10` | 5585.5 | 1370.8 | **4.074x** | `pass` |
| 20 | `power.hetero.short_circuit.f32` | `3584` | `gcd10` | 8071.1 | 1290.2 | **6.256x** | `pass` |

---

## 30-Second Sustained Thermal Holds (`BM_POWER_HETERO`)

Continuous back-to-back execution on flagship shapes with `info = NULL` (no throttling regression, `0` errors):

| Case | Size | Duration | Calls | First 10s | Mid 10s | Last 10s | Throughput Drift | Errors |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | ---: | ---: |
| `ybus_mismatch` | `2048x4096` | 30 s | 11,627 | 104.93 GB/s (2.56 ms) | 105.08 GB/s (2.55 ms) | 102.12 GB/s (2.63 ms) | `-2.68%` | `0` |
| `short_circuit` | `4096` | 30 s | 18,001 | 135.88 GB/s (1.98 ms) | 166.67 GB/s (1.61 ms) | 181.14 GB/s (1.48 ms) | `+33.31%` | `0` |
| `transient_swing` | `2048x64x256` | 30 s | 769 | 11.74 Msc-step/s (44.65 ms) | 13.60 Msc-step/s (38.55 ms) | 14.96 Msc-step/s (35.05 ms) | `+27.38%` | `0` |
