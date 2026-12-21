# Discrete Element Method Granular Physics Engine (`dem`)

The `dem` module implements a 100% Apple-compute-free Discrete Element Method
granular physics and multi-sphere rigid-body contact engine for Apple Silicon
across three execution backends:

- **10-core pure normal-mode ARM64/NEON CPU (`src/cpu_dem.c`)** with
  `pthread_key_t`-managed thread-local scratch pools (`BM_DEM_CPU`)
- **20-core Metal GPU (`src/gpu_dem.m`)** with 24 runtime-compiled pure compute
  MSL kernels (`MTLMathModeSafe`), per-slot `MTLSharedEvent` scratch pooling
  (zero `addCompletedHandler`), and single-command-buffer composable `_encode`
  entry points (`BM_DEM_GPU`)
- **Whole-machine unified-memory execution (`BM_DEM_HETERO`)** partitioning work
  concurrently across the Metal GPU and 10-core P-core CPU on strict 128B
  cache-line-disjoint boundaries with warm-clock EMA split calibration

`libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`,
`CoreFoundation`, `libobjc.A.dylib`, and `libSystem.B.dylib`, with zero calls to
`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`,
`vImage`, or `CoreML`.

Public C11 API: `include/baremetal/dem.h` (included via `<baremetal/baremetal.h>`).

---

## Architecture

### Five Pillars

1. **Deterministic 3D Spatial-Hash Broad-Phase (`bm_{cpu,gpu}_dem_broadphase_f32`, `_encode`)**
   - Bins $N$ polydisperse spheres (cell size $h \ge 2 r_{\max} + s_{\text{skin}}$)
     in periodic or bounded 3D domains using deterministic counting-sort /
     prefix-scan CSR offsets (`cell_offsets[0..n_cells]`, `cell_particles[0..n-1]`)
     with strictly ascending particle IDs inside every cell.
   - Traverses the 27-cell neighborhood via a **9-row contiguous X-range CSR
     stencil** (1–2 contiguous particle ranges per $(y, z)$ row instead of 27
     scalar cell lookups) and emits sorted `(i, j)` pairs ($i < j$) within
     $r_i + r_j + s_{\text{skin}}$.
   - Bitwise identical across `1T`, `10T`, `GPU`, and `HETERO`.

2. **Hertz-Mindlin-Tsuji Frictional Contact Forces & Torques (`bm_{cpu,gpu}_dem_forces_f32`, `_encode`)**
   - Pairwise particle-particle and particle-wall (`PLANE`, `CYLINDER`, `CONE`,
     `TRIANGLE`) forces and torques using precomputed symmetric material-pair
     tables ($E^*$, $G^*$, $\beta$, $\mu_s$, $\mu_r$, cohesion).
   - **Normal contact:** Hertz nonlinear spring plus Tsuji-Tanaka-Ishida
     viscoelastic damping:
     $$F_n = \frac{4}{3} E^* \sqrt{R^*} \delta_n^{3/2} - 2\sqrt{\frac{5}{6}} \beta \sqrt{S_n m^*} v_{n,\text{rel}}, \quad \beta = \frac{\ln e}{\sqrt{\ln^2 e + \pi^2}}, \quad S_n = 2 E^* \sqrt{R^* \delta_n}$$
     with non-adhesive clamp $F_n \ge 0$ (`BM_DEM_COH_NONE`) or optional linear
     / JKR cohesive pull-off (`BM_DEM_COH_LINEAR`, `BM_DEM_COH_JKR`). Under the
     non-adhesive clamp, late-unloading tensile dashpot truncation shifts the
     effective rebound slightly above nominal $e$ at strong damping (Antypov &
     Elliott; Thornton, Cummins & Cleary), while the unclamped ODE reproduces
     $e$ exactly.
   - **Tangential contact:** Mindlin-Deresiewicz shear spring and dashpot with
     persistent contact history `(partner_id, delta_t[3])` rotated onto the
     current contact tangent plane ($\boldsymbol{\delta}_t \leftarrow \boldsymbol{\delta}_t - (\boldsymbol{\delta}_t \cdot \mathbf{n})\mathbf{n}$)
     and Coulomb yield scaling $\|\mathbf{F}_t\| \le \mu_s F_n$ rescaling
     $\boldsymbol{\delta}_t$ when sliding.
   - **Rolling resistance:** Constant-directional-torque (`BM_DEM_ROLL_CDT`) or
     elastic-plastic spring-dashpot (`BM_DEM_ROLL_EPSD`) capped at
     $\mu_r R^* F_n$.
   - **Exact torque lever-arm partition:** Contact lever arms
     $\ell_i = d \frac{r_i}{r_i + r_j}$, $\ell_j = d \frac{r_j}{r_i + r_j}$
     satisfy $\ell_i + \ell_j = d$, guaranteeing exact pairwise angular-momentum
     balance $\mathbf{x}_i \times \mathbf{F}_{ij} + \boldsymbol{\tau}_{ij} + \mathbf{x}_j \times \mathbf{F}_{ji} + \boldsymbol{\tau}_{ji} = \mathbf{0}$.

3. **Single-Command-Buffer Multi-Substep Velocity-Verlet (`bm_{cpu,gpu}_dem_step_f32`, `_encode`)**
   - Advances $B$ independent granular ensembles of $N$ spheres through $K$
     Velocity-Verlet substeps (`half-kick -> drift -> spatial-hash rebin -> sorted-pack -> HMT + wall forces + persistent history update -> half-kick`)
     inside one single `MTLCommandBuffer` on GPU and parallel 10-core NEON on CPU.
   - Ping-pongs private double-buffered particle state and tangential history
     without host synchronization between substeps.

4. **Multi-Sphere Rigid Clump Assembly & Symplectic Quaternion Dynamics (`bm_{cpu,gpu}_dem_clump_step_f32`, `_encode`)**
   - Expands $N_c$ rigid clumps of $S_c$ body-frame constituent spheres into
     world poses and velocities, excludes intra-clump contacts (`j / S_c == c`),
     accumulates constituent forces and lever-arm torques
     $\sum_k (\mathbf{r}_k \times \mathbf{F}_k + \boldsymbol{\tau}_k)$ onto the
     parent clump, and advances principal-axis body rotation via symmetric
     Strang Dullweber-Leimkuhler-McLachlan (DLM) quaternion splitting
     $\Phi_1(\Delta t/2) \circ \Phi_2(\Delta t/2) \circ \Phi_3(\Delta t) \circ \Phi_2(\Delta t/2) \circ \Phi_1(\Delta t/2)$
     inside one `MTLCommandBuffer`.

5. **Micro-Macro Continuum Diagnostics (`bm_{cpu,gpu}_dem_diagnostics_f32`, `_encode`)**
   - Computes global and per-particle Love-Weber Cauchy stress tensor
     $\sigma_{\alpha\beta} = \frac{1}{V}\left(\sum_c l_{c,\alpha} F_{c,\beta} + \sum_i m_i v'_{i,\alpha} v'_{i,\beta}\right)$,
     contact fabric tensor $\Phi_{\alpha\beta} = \frac{1}{N_c} \sum_c n_{c,\alpha} n_{c,\beta}$,
     coordination number $Z = 2 N_c / N$, solid packing fraction $\phi$, kinetic
     energy, and granular kinetic temperature.
   - Uses exponent-separated double-single GPU accumulators (`DemXAcc`) and
     scaled sum-of-squares (`ssq_add`/`ssq_merge` with direct `/ scale` division
     to prevent G16 flush-to-zero) so inputs from `1e-35f` to `1e35f` stay exact
     with zero false overflow or underflow.

### Memory, Concurrency, and Whole-Machine Splitting

- **Strict `MTLStorageModePrivate` matrix:** `BM_DEM_GPU` and `BM_DEM_AUTO`
  accept private Metal buffers on any input or output slot; `BM_DEM_CPU` and
  `BM_DEM_HETERO` reject any private buffer with `BM_ERR_ARG`.
- **Composable `_encode` atomicity:** All validation, range/overlap checks
  (including 32-bit offset wraparound protection), `UINT32_MAX` per-buffer /
  `4 GiB` total scratch caps, and per-slot scratch allocation happen before
  opening `[cb computeCommandEncoder]`. Failed `_encode` calls leave the
  caller's command buffer untouched.
- **Whole-machine `BM_DEM_HETERO`:** Computes the LCM cache-line step so every
  output buffer splits on a 128B boundary between GPU `[0, split)` and 10-core
  CPU `[split, total)`. On probe calls (`info != NULL` or calibration probes)
  GPU timing uses hardware `GPUEndTime - GPUStartTime`; on steady-state
  `info == NULL` calls a zero-overhead `MTLSharedEvent` spin-wait tracks early
  GPU completion and runs periodic call-32 alone-probing and call-64
  recalibration. For batched `step` and `clump_step` where the CPU batch slice
  is smaller than the P-core count, each CPU ensemble parallelizes across all
  10 P-cores rather than leaving cores idle.

---

## Physics & Conservation Verification (`tests/test_dem.m`)

Every test runs in Release, Debug, ASan+UBSan, and TSan builds:

| Check | Measured Accuracy |
|---|---|
| Broad-phase brute-force 4:1 polydisperse + `1T == 10T == GPU == HETERO` | `0` missed pairs, exact sorted pair list & CSR cells |
| Newton's 3rd law ($\|\sum \mathbf{F}_i\| / \sum \|\mathbf{F}_i\|$) | `2.18e-09` |
| Angular momentum balance ($\|\sum (\mathbf{x}_i \times \mathbf{F}_i + \boldsymbol{\tau}_i)\|$) | `3.84e-09` |
| Pure-`double` HMT force & torque parity + all 4 wall primitives | Force `3.09e-07`, Torque `5.50e-07` |
| Landau-Lifshitz elastic Hertz impact ($\delta_{\max}$, $t_c$, energy $E$) | $\delta_{\max}$ `3.92e-06`, $t_c$ `2.78e-08`, $E$ `1.92e-05` |
| Damped restitution ($e = 0.90, 0.80$ clamped; $e = 0.70, 0.40$ clamped ODE + unclamped) | Clamped `< 1e-2` (`0.90, 0.80`) & `< 2e-3` vs ODE (`0.70, 0.40`); unclamped `< 2e-3` |
| Inclined-plane 4-sphere flat-base rigid block ($\tan\theta \lessgtr \mu_s$) | Stick drift `2.54e-05 m`; slip `8.27e-03 m` vs `8.05e-03 m` analytical |
| Free-fall & elastic floor bounce (`E` conservation) | Trajectory exact `< 1e-5`; bounce `E` error `1.10e-05` |
| Rotating drum inelastic stability to static equilibrium | `0` NaN/Inf, `0` wall escape, monotonic KE decay to jammed equilibrium |
| Dzhanibekov asymmetric top (1,000 steps, $I_1 < I_2 < I_3$) | $\|\|\mathbf{q}\| - 1\|$ `7.46e-08`, $\Delta T/T$ `4.37e-05`, $\Delta\|\mathbf{L}\|/\|\mathbf{L}\|$ `2.14e-05` |
| Love-Weber diagnostics (`Z`, $\mathrm{tr}(\Phi)$, symmetry, `1e-35f`..`1e35f`) | `Z = 6.0`, $\mathrm{tr}(\Phi) = 1.000000$, CPU/GPU/HETERO exact at `1e-35f` & `1e35f` |
| Single-CB 5-op `_encode` chain (`off4 = 4u`, `0xA5` canaries), private matrix, 66-call `info == NULL` recalibration, 4-thread CPU & 4-caller GPU/HETERO TSan | All pass |

---

## Apple M4 Pro Benchmarks

Measured on Apple M4 Pro (`Mac16,7`, 10 P + 4 E cores, 20-core G16 Metal GPU,
24 GiB LPDDR5X unified memory, macOS 27.2).

### Head-to-Head `bm vs --cold --reps 3` (24 / 24 `check=pass`)

Every case races the fastest passing Apple baseline (`gcd.10c`, `vdsp.10c`, and
cell-packed `MPSGraph` `L1/L0/exL1/exL0 + .ev` on diagnostics) with strict
100%-element verification against independent references. All 12 `--corrupt`
probes (`6 cases x {ours, base}`) exit `1`.

| Case | Shape | Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
|---|---|---|---|---|---|---|---|---|---|
| `gpu.dem.broadphase.f32` | `65536` | `gcd.10c` | 4.614 | 0.802 | **5.75x** | 5.952 | 1.203 | **4.95x** | exact 191,155 pairs |
| `gpu.dem.broadphase.f32` | `262144` | `gcd.10c` | 18.366 | 2.561 | **7.17x** | 18.102 | 2.576 | **7.03x** | exact 765,197 pairs |
| `gpu.dem.broadphase.f32` | `1048576` | `gcd.10c` | 79.634 | 9.158 | **8.70x** | 79.254 | 9.161 | **8.65x** | exact 3,046,765 pairs |
| `gpu.dem.broadphase.f32` | `2097152` | `gcd.10c` | 145.061 | 18.728 | **7.75x** | 147.212 | 18.722 | **7.86x** | exact 6,094,931 pairs |
| `dem.hetero.forces.f32` | `65536` | `gcd.10c` | 3.560 | 1.111 | **3.20x** | 3.500 | 1.458 | **2.40x** | `F 4.59e-7, T 4.71e-7` |
| `dem.hetero.forces.f32` | `262144` | `gcd.10c` | 14.279 | 3.751 | **3.81x** | 14.269 | 3.782 | **3.77x** | `F 3.66e-7, T 3.90e-7` |
| `dem.hetero.forces.f32` | `524288` | `gcd.10c` | 27.700 | 6.853 | **4.04x** | 27.693 | 6.835 | **4.05x** | `F 4.50e-7, T 4.75e-7` |
| `dem.hetero.forces.f32` | `1048576` | `gcd.10c` | 55.652 | 13.682 | **4.07x** | 55.663 | 13.588 | **4.10x** | `F 4.27e-7, T 4.50e-7` |
| `gpu.dem.step.f32` | `65536x8` | `gcd.10c` | 34.264 | 10.595 | **3.23x** | 34.856 | 10.608 | **3.29x** | `pos 9.28e-10, vel 3.26e-7` |
| `gpu.dem.step.f32` | `131072x8` | `gcd.10c` | 71.928 | 19.893 | **3.62x** | 71.874 | 19.901 | **3.61x** | `pos 1.20e-09, vel 2.95e-7` |
| `gpu.dem.step.f32` | `262144x8` | `gcd.10c` | 138.084 | 38.423 | **3.59x** | 139.824 | 38.461 | **3.64x** | `pos 1.35e-09, vel 2.57e-7` |
| `gpu.dem.step.f32` | `524288x8` | `gcd.10c` | 277.624 | 73.952 | **3.75x** | 319.630 | 74.074 | **4.32x** | `pos 1.17e-09, vel 3.26e-7` |
| `dem.hetero.step_batch.f32` | `16384x16x8` | `gcd.10c` | 413.179 | 34.982 | **11.81x** | 363.416 | 59.440 | **6.11x** | `pos 9.24e-10, vel 2.95e-7` |
| `dem.hetero.step_batch.f32` | `32768x16x8` | `gcd.10c` | 526.125 | 70.100 | **7.51x** | 546.228 | 94.910 | **5.76x** | `pos 1.19e-09, vel 2.45e-7` |
| `dem.hetero.step_batch.f32` | `65536x8x8` | `gcd.10c` | 718.493 | 96.215 | **7.47x** | 721.163 | 129.806 | **5.56x** | `pos 9.56e-10, vel 3.27e-7` |
| `dem.hetero.step_batch.f32` | `131072x8x8` | `gcd.10c` | 1781.271 | 355.175 | **5.02x** | 1449.705 | 371.251 | **3.90x** | `pos 1.18e-09, vel 2.93e-7` |
| `dem.hetero.clump_step.f32` | `8192x4x8` | `gcd.10c` | 37.572 | 3.883 | **9.67x** | 37.111 | 3.692 | **10.05x** | `p 1.31e-7, q 2.60e-7` |
| `dem.hetero.clump_step.f32` | `16384x4x8` | `gcd.10c` | 57.993 | 6.326 | **9.17x** | 65.105 | 6.037 | **10.78x** | `p 1.22e-7, q 2.59e-7` |
| `dem.hetero.clump_step.f32` | `32768x4x8` | `gcd.10c` | 109.899 | 9.275 | **11.85x** | 160.588 | 9.240 | **17.38x** | `p 1.36e-7, q 2.57e-7` |
| `dem.hetero.clump_step.f32` | `65536x4x8` | `gcd.10c` | 259.077 | 17.589 | **14.73x** | 323.641 | 17.395 | **18.61x** | `p 1.45e-7, q 2.54e-7` |
| `dem.hetero.diagnostics.f32` | `65536` | `gcd.10c` | 9.059 | 1.850 | **4.90x** | 5.548 | 3.373 | **1.65x** | `sig 3.93e-8, fab 4.62e-9` |
| `dem.hetero.diagnostics.f32` | `262144` | `vdsp.10c` | 27.124 | 3.752 | **7.23x** | 12.688 | 3.348 | **3.79x** | `sig 3.85e-8, fab 4.61e-9` |
| `dem.hetero.diagnostics.f32` | `524288` | `gcd.10c` | 24.362 | 5.279 | **4.61x** | 24.653 | 5.433 | **4.54x** | `sig 3.84e-8, fab 1.09e-6` |
| `dem.hetero.diagnostics.f32` | `1048576` | `gcd.10c` | 48.490 | 10.494 | **4.62x** | 52.966 | 10.327 | **5.13x** | `sig 3.77e-8, fab 5.10e-9` |

*(Diagnostics rows report the clean-load run; cell-packed `MPSGraph` `.ev`
variants pass all sizes at 168–2642 ms, ~84–250x slower than `BM_DEM_HETERO`.)*

### 20-Shape Survey (`seed=159`, CPU vs GPU vs `BM_DEM_HETERO`)

| # | Op | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | GPU / CPU | HETERO / CPU | Parity |
|---|---|---|---|---|---|---|---|---|
| 1 | `broadphase` | `16384` | 8.253 | 1.629 | 4.091 | 5.07x | 2.02x | exact (48,453) |
| 2 | `broadphase` | `65536` | 26.511 | 3.968 | 8.317 | 6.68x | 3.19x | exact (191,385) |
| 3 | `broadphase` | `262144` | 94.023 | 12.084 | 23.345 | 7.78x | 4.03x | exact (764,718) |
| 4 | `broadphase` | `1048576` | 357.497 | 21.293 | 85.103 | 16.79x | 4.20x | exact (3,046,121) |
| 5 | `forces` | `32768` | 12.519 | 3.564 | 3.285 | 3.51x | 3.81x | `2.96e-07` |
| 6 | `forces` | `65536` | 21.077 | 2.508 | 2.944 | 8.40x | 7.16x | `3.19e-07` |
| 7 | `forces` | `262144` | 98.859 | 15.682 | 9.045 | 6.30x | 10.93x | `3.36e-07` |
| 8 | `forces` | `524288` | 204.158 | 21.212 | 8.275 | 9.62x | 24.67x | `3.50e-07` |
| 9 | `step` | `16384x1x8` | 63.786 | 13.436 | 5.603 | 4.75x | 11.38x | `1.31e-07` |
| 10 | `step` | `65536x1x8` | 253.206 | 22.252 | 16.538 | 11.38x | 15.31x | `1.37e-07` |
| 11 | `step` | `8192x16x8` | 522.300 | 32.189 | 48.485 | 16.23x | 10.77x | `1.25e-07` |
| 12 | `step` | `32768x8x8` | 1811.804 | 66.039 | 46.923 | 27.44x | 38.61x | `1.46e-07` |
| 13 | `clump_step` | `2048x4x8` | 137.018 | 31.170 | 20.663 | 4.40x | 6.63x | `9.16e-08` |
| 14 | `clump_step` | `8192x4x8` | 479.084 | 44.594 | 31.417 | 10.74x | 15.25x | `1.02e-07` |
| 15 | `clump_step` | `16384x4x8` | 1129.228 | 75.553 | 60.358 | 14.95x | 18.71x | `1.11e-07` |
| 16 | `clump_step` | `4096x8x4` | 545.476 | 65.435 | 54.815 | 8.34x | 9.95x | `7.72e-08` |
| 17 | `diagnostics` | `32768` | 13.361 | 1.497 | 2.678 | 8.93x | 4.99x | `2.08e-07` |
| 18 | `diagnostics` | `65536` | 23.870 | 2.146 | 2.962 | 11.12x | 8.06x | `2.09e-07` |
| 19 | `diagnostics` | `262144` | 95.696 | 14.116 | 6.884 | 6.78x | 13.90x | `2.13e-07` |
| 20 | `diagnostics` | `524288` | 191.326 | 17.682 | 15.295 | 10.82x | 12.51x | `2.14e-07` |

### Sustained 30-Second Thermal Holds (`BM_DEM_HETERO`, `info == NULL`)

| Workload | Shape | Calls (30s) | Median (ms) | First 5s (ms) | Last 5s (ms) | Drift | Thermal State | Post-Hold `rel_l2` |
|---|---|---|---|---|---|---|---|---|
| `dem.hetero.forces.f32` | `262144` | 3,013 | 9.307 | 10.703 | 7.379 | -31.06% | `fair` | `3.45e-07` |
| `dem.hetero.step_batch.f32` | `32768x16x8` | 163 | 159.734 | 215.505 | 160.548 | -25.50% | `fair` | `1.36e-07` |
| `dem.hetero.diagnostics.f32` | `262144` | 3,259 | 7.481 | 6.226 | 7.868 | +26.37% | `fair` | `2.01e-07` |
