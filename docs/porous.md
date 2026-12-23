# Whole-Machine Baremetal Subsurface Reservoir Simulation, Multiphase Flow, Biot Poroelasticity, Dual-Porosity, Reactive Transport & ES-MDA Engine (`porous`)

## Hardware & Measurement Environment

All measurements in this document were collected on **Apple M4 Pro (`Mac16,7`)**:

- **CPU:** 10 Performance cores (`P-cores`) + 4 Efficiency cores (`E-cores`), `229 GB/s` 10-thread streaming reference (`bm mem`).
- **GPU:** 20-core Apple G16 Metal GPU (`applegpu_g16s`, `1578 MHz` peak), `7.85 TFLOPS` FP32 ceiling, `247 GB/s` streaming reference, `32 KiB` threadgroup SRAM per threadgroup.
- **Memory:** `24 GiB` LPDDR5X unified memory shared coherently across CPU and GPU.
- **OS & Toolchain:** macOS `27.2` (`26B123`), Apple clang 21, CMake `4.0.3`, Metal 3.1 runtime-compiled shaders (`MTLMathModeSafe`).
- **Clean-room constraint:** `libbaremetal.dylib` links **zero** Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `vImage`, `CoreML`), verified via `otool -L` and `nm -u`. Every CPU and GPU numerical routine (scale-free Galerkin 3D geometric multigrid PCG, Corey relative permeabilities and capillary pressure, upstream-weighted Buckley-Leverett transport, staggered-MAC Biot fixed-stress elasticity and flow solvers, Schur-complement Warren-Root NEON Thomas and SRAM Parallel Cyclic Reduction, Van Leer / Superbee TVD reactive Langmuir transport, anisotropic Peaceman wellbore modeling, Philox4x32-10 Gaussian perturbations, baremetal Cholesky, and `simdgroup_float8x8` ES-MDA ensemble updates) is implemented from scratch.

---

## Architecture Overview

The `porous` engine provides six subsurface reservoir simulation and poromechanics engines across `BM_POROUS_CPU` (10-core pure normal-mode ARM64 NEON), `BM_POROUS_GPU` (20-core Metal G16), `BM_POROUS_HETERO` (whole-machine unified-memory concurrent execution), and `BM_POROUS_AUTO`, plus composable single-command-buffer `bm_gpu_porous_*_encode` entry points:

| Engine | Public Sync API | Composable `_encode` API | Primary Acceleration Strategy |
|---|---|---|---|
| **3D TPFA Darcy Pressure & Fluxes** | `bm_{cpu,gpu}_porous_darcy3d_f32` | `bm_gpu_porous_darcy3d_f32_encode` | Scale-free harmonic-transmissibility Galerkin cell-centered geometric multigrid (`MG-PCG`) inside a single Metal command buffer with 1-pre/1-post symmetric Red-Black Gauss-Seidel smoothers, `12 KiB` single-TG SRAM coarse solver (`n <= 512`), hardware indirect convergence exit, 16-iteration synchronous chunking, and conservative face Darcy flux reconstruction `(ux, uy, uz)` |
| **Two-Phase Oil-Water IMPES** | `bm_{cpu,gpu}_porous_impes_f32` | `bm_gpu_porous_impes_f32_encode` | Single-CB two-phase immiscible water-oil IMPES loop with Corey `krw(Sw), kro(Sw)`, power-law capillary pressure `pc(Sw)`, total-mobility harmonic transmissibility `MG-PCG` pressure solves (warm-started across steps), and substepped upstream-weighted conservative saturation transport enforcing `swr <= Sw <= 1 - sor` |
| **Coupled Biot Poroelasticity** | `bm_{cpu,gpu}_porous_biot_f32` | `bm_gpu_porous_biot_f32_encode` | Single-CB unconditionally stable fixed-stress splitting in 2D plane-strain and 3D on a locking-free staggered MAC grid with symmetric Jacobi-preconditioned Chebyshev elasticity `MG-PCG` (exact `R = P^T` across even and odd axes, `9 KiB` SRAM coarse solver for `n <= 256`), Galerkin pore-pressure `MG-PCG`, and total/effective Cauchy stress recovery |
| **Batched Warren-Root Dual-Porosity** | `bm_{cpu,gpu}_porous_dual_poro_f32` | `bm_gpu_porous_dual_poro_f32_encode` | Exact Schur-complement elimination of matrix storage into block-implicit / Crank-Nicolson fracture tridiagonal (1D) and ADI/RBGS (2D, plus optional dual-permeability `k_mat_flow > 0`) systems; 4-batch NEON Thomas on CPU (`cpu_porous.c`) and threadgroup-SRAM Parallel Cyclic Reduction (`nx <= 1024`) on GPU (`gpu_porous.m`), partitioned concurrently via `BM_POROUS_HETERO` |
| **3D TVD Reactive ADR Transport** | `bm_{cpu,gpu}_porous_transport_f32` | `bm_gpu_porous_transport_f32_encode` | Single-CB 2.5D Z-streaming 16×16 XY-tiled Metal kernel (`20×20` halo SRAM, 4-plane Z register queue) with ratio-free Van Leer / Superbee / Upwind TVD flux limiters, anisotropic Scheidegger mechanical dispersion, conservative linear and quadratic-inversion Langmuir sorption, first-order decay, and optional SSP-RK2 stepping |
| **Batched Peaceman + ES-MDA** | `bm_{cpu,gpu}_porous_esmda_f32` | `bm_gpu_porous_esmda_f32_encode` | Batched anisotropic Peaceman `r0`/well-rate evaluation (or dense linear `H * M` via `simdgroup_float8x8` MMA), bit-identical Philox4x32-10 Gaussian perturbations (plus optional exact-covariance orthogonalization/whitening), register-resident SRAM Cholesky & triangular solve (`Nd <= 64`), zero-materialization `16 KiB` SRAM fused `C_MD * X` MMA ensemble update on GPU, and L2-tiled 256-row strip-mined multi-threaded CPU execution partitioned concurrently via `BM_POROUS_HETERO` |

### Whole-Machine Scheduling (`BM_POROUS_HETERO`), Scratch Pool, & Safety Contracts

- **128 B cache-line-disjoint partitioning:** Every heterogeneous split aligns the GPU/CPU boundary to an exact multiple of `128 / gcd(128, stride_bytes)` across all active mutable outputs, eliminating false sharing between GPU and P-core caches. For `esmda`, the CPU tail stages its tiny per-batch misfit summary (`(Na + 1) * 4` bytes) in host memory and merges after GPU completion so `batch` splits remain aligned to `1`-batch granularity without sharing cache lines.
- **Shape-keyed warm-clock calibration:** Each operation maintains a shape-keyed calibration tracker protected by `ctx->cal_lock` (which also guards every read of `ctx->split_override` set by `bm_gpu_porous_set_split`). Call 0 runs an interior warm split; call 1 runs a GPU-alone probe; call 2 runs a rate-gated CPU-alone probe only when `cpu_rate >= 0.35 * gpu_rate` and `gpu_frac < 0.70`, avoiding slow CPU probes on GPU-dominant shapes. Steady-state calls keep `frac <= 0.0` CPU fallback paths wired into 64-call periodic recalibration.
- **Composable `_encode` atomicity & scratch lifecycle:** Every `bm_gpu_porous_*_encode` entry point validates `ctx`, `cb.device == ctx->dev`, every required and active optional buffer's `buf.device == ctx->dev`, 4-byte offset alignment, exact byte bounds with 32-bit wraparound protection, full output-output and output-input overlap checks, and pre-allocates all scratch buffers **before** creating `[cb computeCommandEncoder]`. Scratch bundles recycle through a per-slot `MTLSharedEvent` pool with **zero** `[cb addCompletedHandler:...]` callbacks. Optional 16-byte summary buffers (`BM_POROUS_SUMMARY_FLOATS = 4`) report `{rms, peak, primary_metric, status_code}`.
- **Private-buffer matrix & numerical hygiene:** `BM_POROUS_GPU`, `BM_POROUS_AUTO`, and all `_encode` APIs operate natively on `MTLStorageModePrivate` buffers; `BM_POROUS_CPU` and `BM_POROUS_HETERO` reject private buffers on every active required or optional slot with `BM_ERR_ARG` before CPU early-exit. Validation enforces strict `NONFINITE > RANGE > ARG` priority across CPU, GPU, HETERO, and `info == NULL` / non-NULL paths. MSL shaders compile with `MTLMathModeSafe`, guard `device float4 *` vector paths on `((buf_off & 15u) == 0u)`, mark threadgroup arrays `alignas(16)`, place explicit `!isfinite` guards before min/max clamps, and use `mem_device | mem_threadgroup` barriers across cross-simdgroup device writes.

---

## Mathematical Proofs & Verification

All six pillars are verified in `tests/test_porous.m` (CPU analytical proof suite + GPU/`HETERO`/`AUTO` hardware parity, 4-mode private-buffer matrices with `NONFINITE > RANGE` priority, single-CB chaining of all six `_encode` APIs at `off = 4` between `0xA5` guard canaries, pre-encoder atomicity, 10 concurrent in-flight CBs, 66-call `info == NULL` calibration, and 4-caller TSan concurrency stress):

1. **3D Heterogeneous TPFA Darcy Solver:**
   - Exact linear patch test (`p(x) = a + b x`) to `< 10^{-5}` relative error across 1T, 10T, GPU, and HETERO.
   - Cellwise discrete mass conservation `|div_h(u) - q| < 10^{-5}`.
   - Exact harmonic-mean effective permeability `K_eff = (sum d_k) / (sum d_k / K_k)` across layered heterogeneous media, extreme SI permeability scaling (`K = 10^{-15} m^2` without underflow/FTZ), and analytical Peaceman radial well drawdown parity.

2. **Two-Phase Oil-Water IMPES & Buckley-Leverett:**
   - Exact total water-volume balance `|V_w(T) - V_w(0) - F_net| / V_w(0) < 10^{-5}`.
   - Strict physical saturation bounds `swr <= Sw <= 1 - sor` across every cell and timestep.
   - `< 1%` agreement with the analytical 1D Buckley-Leverett Welge shock-front position and rarefaction profile (`nx = 512`, `600` steps).

3. **Coupled Biot Poroelastic Consolidation:**
   - Exact undrained Skempton `B` pore-pressure jump at `t = 0^+`.
   - `< 10^{-4}` agreement with the exact Fourier-series 1D Terzaghi consolidation pore pressure `p(y, t)` and surface settlement `u_y(H, t)`.
   - Exact convergence across both power-of-two and doubly-odd rectangular grids via symmetric `R = P^T` odd-axis multigrid coarsening.

4. **Batched Warren-Root Dual-Porosity & Dual-Permeability:**
   - `< 10^{-5}` agreement with closed-form zero-gradient fracture-matrix exponential equilibration `dp(t) = dp_0 exp(-lambda t)`.
   - Exact global fluid-mass conservation `sum (phi_f c_f p_f + phi_m c_m p_m)`, exact zero-transfer (`sigma = 0`) decoupling, and two-slope Warren-Root pressure drawdown transition.

5. **3D TVD Reactive ADR Solute Transport:**
   - `< 10^{-3}` agreement with the closed-form 1D Ogata-Banks complementary error-function breakthrough profile (`nx = 512`, `2000` steps).
   - Strict non-negativity (`c >= 0`) and discrete maximum principle (zero TVD overshoot under Van Leer and Superbee limiters).
   - `< 10^{-5}` total solute-plus-sorbed mass conservation in closed domains under linear and nonlinear Langmuir isotherms when `decay_lambda = 0`.

6. **Batched Peaceman Wellbore Productivity & ES-MDA History Matching:**
   - Exact `< 10^{-5}` agreement of `Na`-step inflated ES-MDA (`sum alpha_k^{-1} = 1`) with the exact single-step Linear-Gaussian Kalman posterior mean and covariance on linear observation operators under `BM_POROUS_ESMDA_EXACT_COV`.
   - Exact anisotropic Peaceman `r0` parity, strict monotonic observation data-misfit reduction, and bit-identical Philox4x32-10 Gaussian perturbations across 1T, 10T, GPU, and HETERO.

---

## Head-to-Head `bm vs` Benchmarks (M4 Pro, 24 GiB)

All 6 cases were measured under the exclusive hardware lock with:

```sh
./build/bm vs \
  gpu.porous.darcy3d.f32 \
  gpu.porous.impes.f32 \
  gpu.porous.biot.f32 \
  porous.hetero.dual_poro.f32 \
  gpu.porous.transport.f32 \
  porous.hetero.esmda.f32 \
  --cold --reps 3
```

Every baseline is auto-selected per size from the fastest verified passing Apple candidate (`MPSGraph` `ex1`/`ex1.ev`/`ex0`/`ex0.ev`/`l1`/`l1.ev`/`l0`/`l0.ev`, 10-core `Accelerate` `vDSP` / `vForce` / `$NEWLAPACK` + BLAS, and zero-malloc 10-core GCD). Every default size passed **24/24 hot** and **24/24 cold** output checks (`check=pass`), and all **12/12** `--corrupt ours|base` sentinel checks exited `1` with `check=FAIL`.

**Overall default-grid summary:** **24/24 hot wins** (geomean **`3.006×`**, median **`2.818×`**, range `1.133×–7.117×`) and **24/24 cold wins** (geomean **`2.911×`**, median **`2.795×`**, range `1.184×–7.034×`).

### 1. `gpu.porous.darcy3d.f32` (`Nx × Ny × Nz`, 3D Heterogeneous TPFA Darcy MG-PCG + Fluxes)

Wins **4/4 hot** (`3.846×–4.251×`) and **4/4 cold** (`3.864×–4.512×`) vs fastest of Accelerate `vDSP` + 10-core GCD, 10-core GCD, and Apple `MPSGraph` (disqualified on 3D multigrid accuracy/convergence):

| Size (`Nx × Ny × Nz`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `64x64x64` | `vdsp` | 30.286 | 7.451 | **4.065×** | 29.495 | 7.633 | **3.864×** | pass |
| `96x96x64` | `vdsp` | 61.158 | 14.801 | **4.132×** | 58.830 | 14.786 | **3.979×** | pass |
| `128x128x64` | `vdsp` | 118.050 | 27.769 | **4.251×** | 125.054 | 27.713 | **4.512×** | pass |
| `128x128x128` | `gcd10` | 239.812 | 62.354 | **3.846×** | 239.025 | 59.163 | **4.040×** | pass |

### 2. `gpu.porous.impes.f32` (`Nx × Ny × T`, Two-Phase Oil-Water IMPES + Buckley-Leverett)

Wins **4/4 hot** (`1.872×–7.117×`) and **4/4 cold** (`1.859×–7.034×`) vs fastest of Accelerate `vForce` + 10-core GCD, 10-core GCD, and Apple `MPSGraph`:

| Size (`Nx × Ny × T`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `128x128x32` | `vforce` | 121.285 | 64.782 | **1.872×** | 121.981 | 65.605 | **1.859×** | pass |
| `256x256x32` | `vforce` | 541.915 | 97.743 | **5.544×** | 537.740 | 97.947 | **5.490×** | pass |
| `512x512x16` | `vforce` | 657.287 | 93.611 | **7.022×** | 659.835 | 93.801 | **7.034×** | pass |
| `512x512x32` | `vforce` | 1322.628 | 185.834 | **7.117×** | 1060.990 | 186.524 | **5.688×** | pass |

### 3. `gpu.porous.biot.f32` (`Nx × Ny × T`, Coupled 2D Biot Poroelastic Consolidation)

Wins **4/4 hot** (`1.831×–4.901×`) and **4/4 cold** (`1.748×–4.840×`) vs zero-malloc 10-core GCD Jacobi-Chebyshev MG-PCG:

| Size (`Nx × Ny × T`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `128x128x16` | `gcd10` | 137.549 | 75.111 | **1.831×** | 134.587 | 76.994 | **1.748×** | pass |
| `256x256x16` | `gcd10` | 367.882 | 111.196 | **3.308×** | 323.068 | 111.297 | **2.903×** | pass |
| `512x512x8` | `gcd10` | 567.977 | 115.889 | **4.901×** | 564.252 | 116.569 | **4.840×** | pass |
| `512x512x16` | `gcd10` | 820.404 | 197.592 | **4.152×** | 812.774 | 197.427 | **4.117×** | pass |

### 4. `porous.hetero.dual_poro.f32` (`B × N × T`, Batched Warren-Root Dual-Porosity)

Wins **4/4 hot** (`2.013×–3.695×`) and **4/4 cold** (`2.032×–2.953×`) vs zero-malloc 10-core GCD:

| Size (`B × N × T`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `256x256x64` | `gcd10` | 1.787 | 0.888 | **2.013×** | 1.786 | 0.879 | **2.032×** | pass |
| `512x256x64` | `gcd10` | 3.553 | 1.328 | **2.675×** | 3.572 | 1.435 | **2.489×** | pass |
| `512x512x64` | `gcd10` | 7.535 | 2.681 | **2.811×** | 7.042 | 2.571 | **2.739×** | pass |
| `1024x512x64` | `gcd10` | 14.069 | 3.808 | **3.695×** | 15.647 | 5.299 | **2.953×** | pass |

### 5. `gpu.porous.transport.f32` (`Nx × Ny × Nz × T`, 3D TVD Reactive Langmuir ADR Plume Transport)

Wins **4/4 hot** (`1.532×–2.826×`) and **4/4 cold** (`1.636×–2.851×`) vs fastest of Apple `MPSGraph` (`l0.ev`/`ex1.ev`/`l1.ev`/`ex0`), Accelerate `vForce` + 10-core GCD, and 10-core GCD (**10.9×** faster than 10-core GCD at `128^3×16`):

| Size (`Nx × Ny × Nz × T`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours BW (GB/s) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `64x64x64x16` | `l0.ev` / `ex0` | 3.043 | 1.986 | **1.532×** | 3.277 | 2.003 | **1.636×** | `16.90` / `16.75` | pass |
| `96x96x96x16` | `l0.ev` / `ex1.ev` | 9.110 | 3.771 | **2.416×** | 9.174 | 3.782 | **2.425×** | `30.03` / `29.94` | pass |
| `128x128x64x16` | `ex1.ev` | 10.955 | 4.339 | **2.525×** | 10.957 | 4.354 | **2.516×** | `30.94` / `30.83` | pass |
| `128x128x128x16` | `l1.ev` | 24.399 | 8.635 | **2.826×** | 24.606 | 8.630 | **2.851×** | `31.09` / `31.10` | pass |

### 6. `porous.hetero.esmda.f32` (`B × M × Ne × Nd`, Batched Peaceman + ES-MDA History Matching)

Wins **4/4 hot** (`1.133×–2.419×`) and **4/4 cold** (`1.184×–2.309×`) vs fastest of Accelerate `$NEWLAPACK`/BLAS + 10-core GCD, Apple `MPSGraph` (**3.7×–5.4×** faster than `MPSGraph`), and 10-core GCD:

| Size (`B × M × Ne × Nd`) | Best Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `8x4096x256x64` | `blas+lap` | 7.929 | 6.999 | **1.133×** | 8.321 | 7.030 | **1.184×** | pass |
| `16x4096x256x64` | `blas+lap` | 16.554 | 9.317 | **1.777×** | 15.643 | 9.282 | **1.685×** | pass |
| `16x8192x256x64` | `blas+lap` | 31.669 | 13.534 | **2.340×** | 31.093 | 13.467 | **2.309×** | pass |
| `32x8192x256x64` | `blas+lap` | 58.527 | 24.200 | **2.419×** | 55.776 | 25.327 | **2.202×** | pass |

---

## Non-Default Odd/Prime Shape Survey & `6 × 30 s` Thermal Holds

### 20-Shape Non-Default Survey (`seed=177`, `--reps 3`)

Twenty deterministic odd/prime rectangular shapes spanning all six engines (`4` Darcy3D, `3` IMPES, `3` Biot, `3` Dual-Porosity, `4` Transport, `3` ES-MDA) achieved **`20/20 check=pass`**, **`19/20` wins** (one `0.987×` near-tie on doubly-odd `13x4161x221x55` ES-MDA where odd `Ne = 221` disables `float4` vectorization), **median `2.388×`**, **geomean `2.563×`**, and **max `5.669×`**:

- `gpu.porous.darcy3d.f32`: `63x81x51` `3.371×`, `111x59x53` `3.539×`, `99x107x73` `4.000×`, `121x121x95` `5.669×`.
- `gpu.porous.impes.f32`: `143x153x16` `1.998×`, `293x279x25` `4.546×`, `423x379x17` `5.115×`.
- `gpu.porous.biot.f32`: `179x185x15` `2.273×`, `327x251x14` `2.826×`, `363x289x11` `3.370×`.
- `porous.hetero.dual_poro.f32`: `269x377x59` `2.035×`, `449x439x70` `2.084×`, `693x381x66` `3.527×`.
- `gpu.porous.transport.f32`: `57x71x51x17` `1.837×`, `91x93x71x16` `2.202×`, `111x89x61x11` `2.131×`, `131x137x111x17` `2.503×`.
- `porous.hetero.esmda.f32`: `13x4161x221x55` `0.987×`, `19x7359x255x47` `1.321×`, `19x7695x237x57` `1.307×`.

### `6 × 30 s` Sustained Thermal Holds (`info == NULL`, `bm_clocks`)

| Case | Shape | Calls (30 s) | Early Med (ms) | Late Med (ms) | Kept (`early/late`) | Mean GPU Clock | GPU Power | CPU Busy (`ECPU,PCPU,PCPU1`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `gpu.porous.darcy3d.f32` | `128x128x64` | 958 | 31.222 | 31.089 | **1.0043** | `1540.5 MHz` | `10.26 W` | `0.211, 0.829, 0.987` |
| `gpu.porous.impes.f32` | `512x512x16` | 103 | 292.119 | 292.601 | **0.9984** | `1515.0 MHz` | `7.48 W` | `0.284, 0.594, 0.764` |
| `gpu.porous.biot.f32` | `512x512x8` | 73 | 415.476 | 415.089 | **1.0009** | `1445.1 MHz` | `4.93 W` | `0.229, 0.537, 0.464` |
| `porous.hetero.dual_poro.f32` | `1024x512x64` | 6035 | 4.762 | 4.838 | **0.9843** | `1333.9 MHz` | `19.35 W` | `0.223, 0.986, 0.865` |
| `gpu.porous.transport.f32` | `128x128x128x16` | 3484 | 8.603 | 8.602 | **1.0001** | `1577.2 MHz` | `16.83 W` | `0.169, 0.597, 0.408` |
| `porous.hetero.esmda.f32` | `32x8192x256x64` | 1052 | 27.060 | 28.855 | **0.9378** | `1326.0 MHz` | `12.89 W` | `0.209, 0.987, 0.663` |
