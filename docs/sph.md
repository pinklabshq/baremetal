# Whole-Machine Baremetal Smoothed Particle Hydrodynamics (`sph`) Engine

`sph` is a 100% Apple-compute-free Smoothed Particle Hydrodynamics (WCSPH and Divergence-Free DFSPH) free-surface fluid simulation engine for Apple Silicon, written in C11 (`src/cpu_sph.c`) and Objective-C / runtime-compiled Metal (`src/gpu_sph.m`), exposed through [`include/baremetal/sph.h`](../include/baremetal/sph.h).

`libbaremetal.dylib` links only Foundation, Metal, IOKit, CoreFoundation, libobjc, and libSystem. It contains zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML` references (`otool -L` and `nm -u` verified), compiles with `-Wall -Wextra -Werror`, and emits zero SVE instructions outside streaming mode (`tests/check_streaming.sh`).

All measurements below were taken on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`; streaming reference ceilings `229 GB/s` CPU / `247 GB/s` GPU).

---

## 1. Architecture Overview

The engine spans six fluid-simulation pillars across three execution backends (`BM_SPH_CPU`, `BM_SPH_GPU`, `BM_SPH_HETERO`, plus `BM_SPH_AUTO`) and six composable zero-wait single-command-buffer `_encode` APIs:

| Pillar | CPU (`src/cpu_sph.c`, 10-core normal-mode NEON) | GPU (`src/gpu_sph.m`, `MTLMathModeSafe` Metal) | Whole-Machine `BM_SPH_HETERO` |
| --- | --- | --- | --- |
| **1. Spatial Grid & Morton Sort** | 30-bit Z-order Morton key (`1024^3` max), dynamic-pass 8-bit parallel radix sort (`<= 32 MiB` pooled scratch with `__attribute__((destructor))`), exact `[start, end)` cell ranges, AoS/SoA reorder | Dynamic-pass 2-bank 4096-element TG-coalesced ballot radix sort (`sph_radix_hist_4k`, `sph_radix_scan_chunks`, `sph_radix_scan_global`, `sph_radix_scatter_4k_kv`), bit-identical Morton hashing, O(1) cell ranges | Single-CB GPU (up to `1.05M` particles in `1.60 ms`) |
| **2. Density & Tait EOS Pressure** | 4-wide NEON (`vld4q_f32` / `vsqrtq_f32` / `vfmaq_f32`) 27-cell traversal for Wendland-$C^2$ and Cubic B-Spline kernels on $q = r/h \in [0, 1]$, exact Tait EOS with optional negative-pressure clamp | Cache-coherent Morton-ordered 27-neighbor `sph_density_f32` (`MTLMathModeSafe`), specialized $\gamma = 1$ / $\gamma = 7$ paths | 128B cache-line-disjoint particle range split (`644.4 Mpart/s`, `both/sum = 0.971`) |
| **3. Symmetric Fluid Forces** | 2-pass 4-wide NEON Akinci surface normals + Monaghan pressure gradient, Morris laminar viscosity, Monaghan artificial viscosity, Akinci cohesion/curvature surface tension, and body gravity | 2-pass `sph_normals_f32` + `sph_forces_f32` with exact pairwise symmetry and optional Akinci surface tension | 128B cache-line-disjoint split (`147.9 Mpart/s`, `both/sum = 0.977`) |
| **4. Multi-Substep WCSPH** | Multi-substep symplectic Euler fluid tank integrator (grid rebuild + density + forces + box/sphere/plane collisions + optional original-order scatter) | All `n_substeps` chained inside **ONE** `MTLCommandBuffer` (`sph_hash_morton` + radix + reorder + density + normals + forces + `sph_integrate_f32` + `sph_scatter_out_f32`) | Single-CB GPU (`10.9x–25.9x` vs 10-core CPU) |
| **5. Divergence-Free DFSPH** | Bender & Koschier constant-density ($\rho^* \le \rho_0$) and divergence-free ($D\rho/Dt = 0$) Jacobi pressure projections with stiffness factors $\alpha_i = 1 / D_i$ and early exit | All `n_substeps` and both Jacobi loops inside **ONE** `MTLCommandBuffer` using isolated `ind[0]` / `ind[1]` indirect-dispatch early termination (`sph_dfsph_eval_stop_f32`, `sph_dfsph_apply_k_f32`) | Single-CB GPU (`10.6x–13.1x` vs 10-core CPU) |
| **6. Multi-Channel Neighbor Query** | 4-particle same-cell NEON fast path streaming neighbor `attr_in[j]` once across 4 particles for `INTERP`, `SHEPARD`, and `XSPH` smoothing (`K in [1, 1024]`) | 8-simdgroup/TG `sph_query_sg_f32` (`K >= 8`) with 4-particle same-cell coalesced neighbor streaming (4x `attr_in` traffic reduction) + `sph_query_small_f32` (`K < 8`) | 128B cache-line-disjoint split (`36.56 GB/s`, `both/sum = 0.985`) |

### Resource, Concurrency, and Adaptive Split Hygiene

- **Zero completion handlers**: Composable `_encode` calls recycle device scratch strictly via a per-slot `MTLSharedEvent` pool (`BmSphScratchPool`). Synchronous `BM_SPH_GPU` and steady-state `BM_SPH_HETERO` calls wait on `MTLSharedEvent` (`info == NULL`) with a `60 s` spin timeout.
- **Pre-allocation and strict guards**: All scratch allocation, full `M x M` and `M x N` buffer overlap checks, parameter/range/alignment checks, and exact `pso.maxTotalThreadsPerThreadgroup` checks execute before opening any `MTLComputeCommandEncoder`. Every `[cb computeCommandEncoder]` checks `if (enc == nil) return BM_ERR_METAL;`.
- **Exact readbacks and status codes**: Iteration counts, convergence flags, and item counts are read back as exact `uint32_t` values (`df_from_u32` for float summary slots, avoiding 24-bit float truncation). Every `_encode` API supports an optional 16-byte `summary_buf` encoding distinct error codes in `summary_out[3]`: `0.0f = BM_OK`, `1.0f = BM_ERR_NONFINITE`, `2.0f = BM_ERR_RANGE`.
- **Private-buffer contract**: `MTLStorageModePrivate` buffers are strictly rejected with `BM_ERR_ARG` on every active slot under `BM_SPH_CPU` and `BM_SPH_HETERO`, and fully supported on every active slot under `BM_SPH_GPU`, `BM_SPH_AUTO` (including minimal `N = 1` edge cases), and all six `_encode` APIs.
- **P-state-resilient `BM_SPH_HETERO` calibration**: Each operation tracks shape-keyed rate state (`sph_hetero_state`), warming the GPU on calls `0..1` before calibrating on calls `2..5`, snapping immediately on upward P-state boosts (`> 1.15x`), damping downward gently (`0.20`), deferring recalibration after `> 20 ms` idle pauses, and triggering periodic recalibration every 64 calls — including across `frac <= 0.0` pure-CPU fallback intervals (`hetero_record_cpu_fallback` + `MIN_FRAC` probe).

---

## 2. Public C11 API Summary

Header: [`include/baremetal/sph.h`](../include/baremetal/sph.h) (re-exported by [`include/baremetal/baremetal.h`](../include/baremetal/baremetal.h)).

- **Pure helpers & validators**: `bm_sph_morton3d_encode`, `bm_sph_morton3d_decode`, `bm_sph_kernel_w_f32`, `bm_sph_kernel_dw_dr_over_r_f32`, `bm_sph_grid_desc_check`, `bm_sph_bounds_check`, `bm_sph_{build_grid,density,forces,wcsph,dfsph,query}_params_check`.
- **Direct CPU API**: `bm_cpu_sph_{build_grid,density_pressure,forces,wcsph_step,dfsph_step,neighbor_query}_f32`.
- **GPU / HETERO lifecycle**: `bm_gpu_sph_create`, `bm_gpu_sph_free`, `bm_gpu_sph_set_split`.
- **Synchronous GPU / CPU / AUTO / HETERO API**: `bm_gpu_sph_{build_grid,density_pressure,forces,wcsph_step,dfsph_step,neighbor_query}_f32`.
- **Composable zero-wait Metal encoders**: `bm_gpu_sph_{build_grid,density_pressure,forces,wcsph_step,dfsph_step,neighbor_query}_f32_encode` (supporting 4-byte-aligned `off4 = 4u` offsets on every buffer slot and optional 16-byte `summary_buf`).

---

## 3. Physical Conservation & Numerical Proofs Verified

Every invariant below is asserted automatically in [`tests/test_sph.m`](../tests/test_sph.m) across CPU, GPU, HETERO, and chained single-CB `_encode`:

1. **Exact 3D Compact-Support Kernel Partition of Unity & Analytic Derivatives**:
   - Both 3D Wendland-$C^2$ (`W(r,h) = (21 / (2 pi h^3)) (1-q)^4 (4q+1)`) and Cubic B-Spline (`W(r,h) = (8 / (pi h^3)) * {6(q^3-q^2)+1 for q<=0.5; 2(1-q)^3 for 0.5<q<=1}`) integrate to $\int_{\mathbb{R}^3} W(\|\mathbf{x}\|, h)\,dV = 1.000000$ under 3D Gauss-Legendre radial quadrature (`err < 1e-6`), and `bm_sph_kernel_dw_dr_over_r_f32` matches central finite differences $(W(r+\delta)-W(r-\delta))/(2\delta r)$ across $q \in (0, 1)$ (`rel_err < 1e-4`).
2. **100% Exact Spatial-Grid Neighbor Recall & Bit-Identical Morton Bijection**:
   - With `cell_size >= h`, 27-cell traversal recovers 100% of brute-force pure-`double` $O(N^2)$ neighbors (zero dropped or duplicated particles, bijective `orig_id`, exact `[start, end)` ranges, bit-identical CPU vs GPU Morton ordering).
3. **Antisymmetric Newton 3rd-Law Internal Momentum Conservation**:
   - With gravity disabled ($\mathbf{g} = 0$) and unequal particle masses, densities, pressures, velocities, viscosity, artificial viscosity, and Akinci surface tension all active simultaneously, every pairwise term satisfies $\mathbf{F}_{ij} = -\mathbf{F}_{ji}$, yielding exact net internal force balance $\|\sum_i m_i \mathbf{a}_i\| / \sum_i \|m_i \mathbf{a}_i\| < 10^{-5}$ on CPU, GPU, and HETERO.
4. **Viscous Energy Dissipation & Hydrostatic Pressure Profile**:
   - Under pure Morris + Monaghan viscosity with zero pressure and gravity, kinetic energy dissipation is strictly non-positive ($\sum_i m_i \mathbf{v}_i \cdot \mathbf{a}_i < 0$).
   - A vertical column of fluid particles in a gravitational field exhibits monotonic pressure increase with depth ($\partial p / \partial y \approx -\rho_0 g$), verified directly against pure-`double` $O(N^2)$ reference (`rel_l2 < 1e-4`).
5. **WCSPH Mass Conservation & DFSPH Incompressibility Convergence**:
   - Multi-substep WCSPH preserves total mass identically (`0` drift), matches pure-`double` trajectories (`rel_l2 < 1e-3`), and satisfies exact box/sphere/plane boundary clamping.
   - DFSPH with stiffness factors $D_i = \|\sum_j m_j \nabla W_{ij}\|^2 + \sum_j m_i m_j \|\nabla W_{ij}\|^2$ (scale-invariant clamp $\epsilon_\alpha = 10^{-6}(\rho_0/h)^2$) monotonically drives compression error $\max_i (\rho_i^* - \rho_0)_+ / \rho_0$ and divergence error below $\eta$, matches pure-`double` trajectories (`rel_l2 < 1e-3`), and triggers GPU indirect-dispatch early exit identically to CPU.
6. **Shepard Constant-Field Reproduction & XSPH Conservation**:
   - `BM_SPH_QUERY_SHEPARD` reproduces constant fields $f_j \equiv c$ identically to `< 1e-6`, `BM_SPH_QUERY_XSPH` preserves global channel average for equal-mass/equal-density fields, and all modes match pure-`double` reference (`rel_l2 < 1e-4`).

---

## 4. Whole-Machine Shootout (CPU vs GPU vs HETERO) & `gpu_frac` Sweeps

Measured standalone on M4 Pro (`BM_SPH_CPU`, `BM_SPH_GPU`, `BM_SPH_HETERO`; warmup + 15 timed calls, `info = NULL`):

| Workload | 10-Core NEON CPU (ms) | 20-Core G16 GPU (ms) | Whole-Machine HETERO (ms) | HETERO / Best Single | `both/sum` Efficiency | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `density 262144` (Wendland-$C^2$ + Tait) | 4.205 | 0.727 | **0.485** | **1.50x** | **1.280** | **540.8 Mpart/s** |
| `density 524288` (Wendland-$C^2$ + Tait) | 8.402 | 1.538 | **1.107** | **1.39x** | **1.175** | **473.7 Mpart/s** |
| `density 1048576` (Wendland-$C^2$ + Tait) | 16.626 | 1.746 | **1.627** | **1.07x** | **0.971** | **644.4 Mpart/s** |
| `forces 262144` (P + Morris + Akinci ST) | 9.726 | 2.232 | **1.972** | **1.13x** | **0.920** | **132.9 Mpart/s** |
| `forces 524288` (P + Morris + Akinci ST) | 19.431 | 4.353 | **3.732** | **1.17x** | **0.953** | **140.5 Mpart/s** |
| `forces 1048576` (P + Morris + Akinci ST) | 38.925 | 8.427 | **7.092** | **1.19x** | **0.977** | **147.9 Mpart/s** |
| `neighbor_query 131072x64` (Shepard) | 5.358 | 3.348 | **1.965** | **1.70x** | **1.049** | **35.88 GB/s** |
| `neighbor_query 262144x64` (Shepard) | 10.388 | 5.917 | **3.932** | **1.50x** | **0.959** | **35.83 GB/s** |
| `neighbor_query 524288x64` (Shepard) | 20.844 | 11.950 | **7.708** | **1.55x** | **0.985** | **36.56 GB/s** |

### `gpu_frac` Split Sweeps (`density 524288`, `forces 524288`, `neighbor_query 262144x64`)

Adaptive `frac=auto` beats every coarse manual fixed split across all three heterogeneous workloads:

| `gpu_frac` | `density 524288` (ms) | `density` (Mpart/s) | `forces 524288` (ms) | `forces` (Mpart/s) | `query 262144x64` (ms) | `query` (GB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` (CPU only) | 8.402 | 62.4 | 19.431 | 27.0 | 10.388 | 13.57 |
| `0.25` | 6.293 | 83.3 | 14.688 | 35.7 | 7.855 | 17.94 |
| `0.50` | 4.110 | 127.6 | 9.754 | 53.7 | 5.292 | 26.63 |
| `0.65` | 2.921 | 179.5 | 6.907 | 75.9 | 4.004 | 35.20 |
| `0.75` | 2.122 | 247.1 | 4.997 | 104.9 | 4.589 | 30.70 |
| `0.85` | 1.298 | 403.9 | 3.833 | 136.8 | 5.165 | 27.28 |
| `0.95` | 0.914 | 573.6 | 4.263 | 123.0 | 5.678 | 24.82 |
| `1.00` (GPU only) | 1.538 | 340.8 | 4.353 | 120.4 | 5.917 | 23.81 |
| **`auto` (adaptive)** | **0.894** | **586.2** | **3.702** | **141.6** | **3.945** | **35.72** |

---

## 5. Head-to-Head `bm vs --cold` Results (6 Cases, 24 Default Sizes)

Every case pre-allocates all buffers/scratch outside timing (`<= 6 GiB` cap enforced), passes `info = NULL` inside timed loops, verifies 100% of outputs on both sides against an independent pure-`double` reference (`check=pass`), races Apple `MPSGraph` (`L1/L0/exL1/exL0 + .ev` shared-event spin-wait), `Accelerate` (`vDSP_vsma`, `vForce vvsqrtf`), and zero-malloc 10-core GCD baselines, and exits `1` on all 12 `--corrupt ours|base` probes.

### 5.1 `gpu.sph.build_grid.f32` (`N`, 3D Uniform-Grid Morton Hash + Radix Sort + Reorder)

| Size (`N`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours GB/s (Hot / Cold) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `65536` | `gcd.1t` / `gcd.1t` | 0.441 | **0.332** | **1.330x** | 0.467 | **0.356** | **1.310x** | 13.86 / 12.91 | pass (exact) |
| `262144` | `gcd.10c` / `gcd.10c` | 2.752 | **1.053** | **2.614x** | 3.192 | **1.131** | **2.823x** | 17.32 / 16.12 | pass (exact) |
| `524288` | `mpsg.exL1.ev` / `mpsg.exL0.ev` | 3.192 | **1.436** | **2.223x** | 2.866 | **0.893** | **3.210x** | 25.37 / **40.80** | pass (exact) |
| `1048576` | `mpsg.L0.ev` / `mpsg.exL0.ev` | 3.574 | **1.607** | **2.224x** | 4.410 | **1.600** | **2.756x** | **45.24** / **45.43** | pass (exact) |

### 5.2 `sph.hetero.density.f32` (`N`, Whole-Machine 27-Neighbor Wendland-$C^2$ Density + Tait Pressure)

| Size (`N`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours GB/s (Hot / Cold) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `65536` | `gcd.10c` / `gcd.10c` | 4.421 | **0.680** | **6.499x** | 3.405 | **0.721** | **4.723x** | 2.52 / 2.38 | pass (`rel=1.09e-07`) |
| `262144` | `gcd.10c` / `vforce.10c` | 15.099 | **1.976** | **7.640x** | 20.076 | **2.738** | **7.332x** | 3.39 / 2.45 | pass (`rel=1.10e-07`) |
| `524288` | `mpsg.exL1.ev` / `mpsg.exL0.ev` | 36.652 | **1.869** | **19.608x** | 29.290 | **0.969** | **30.233x** | 7.15 / **13.79** | pass (`rel=1.09e-07`) |
| `1048576` | `gcd.10c` / `vforce.10c` | 33.780 | **1.856** | **18.205x** | 52.216 | **2.511** | **20.799x** | **14.32** / 10.58 | pass (`rel=1.10e-07`) |

### 5.3 `sph.hetero.forces.f32` (`N`, Whole-Machine Symmetric Pressure + Morris Viscosity + Akinci Surface Tension)

| Size (`N`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours GB/s (Hot / Cold) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `65536` | `gcd.10c` / `vforce.10c` | 10.514 | **3.283** | **3.203x** | 12.229 | **3.182** | **3.843x** | 1.16 / 1.20 | pass (`rel=3.91e-07`) |
| `262144` | `vforce.10c` / `gcd.10c` | 46.189 | **2.963** | **15.586x** | 46.226 | **7.010** | **6.594x** | **5.09** / 2.15 | pass (`rel=3.98e-07`) |
| `524288` | `gcd.10c` / `gcd.10c` | 79.685 | **9.260** | **8.605x** | 40.121 | **4.652** | **8.624x** | 3.26 / **6.48** | pass (`rel=3.98e-07`) |
| `1048576` | `vforce.10c` / `gcd.10c` | 201.845 | **12.829** | **15.734x** | 92.882 | **14.422** | **6.440x** | 4.69 / 4.17 | pass (`rel=3.99e-07`) |

### 5.4 `gpu.sph.wcsph_step.f32` (`N x substeps`, Single-CB Multi-Substep WCSPH Dam-Break)

| Size (`N x sub`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours GB/s (Hot / Cold) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `32768x4` | `vforce.10c` / `vforce.10c` | 46.033 | **1.932** | **23.828x** | 47.538 | **1.964** | **24.209x** | 6.67 / 6.56 | pass (`pos=2.86e-08`) |
| `65536x4` | `gcd.10c` / `gcd.10c` | 81.366 | **3.424** | **23.762x** | 70.527 | **3.820** | **18.465x** | 7.51 / 6.74 | pass (`pos=2.59e-08`) |
| `131072x4` | `gcd.10c` / `vforce.10c` | 148.416 | **6.055** | **24.510x** | 154.022 | **5.953** | **25.873x** | 8.47 / **8.62** | pass (`pos=2.90e-08`) |
| `262144x2` | `gcd.10c` / `gcd.10c` | 64.436 | **5.907** | **10.908x** | 143.429 | **5.985** | **23.966x** | **8.66** / 8.55 | pass (`pos=2.57e-08`) |

### 5.5 `gpu.sph.dfsph_step.f32` (`N x substeps`, Single-CB Indirect-Exit DFSPH Incompressible Solver)

| Size (`N x sub`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `32768x1` | `vforce.10c` / `vforce.10c` | 74.942 | **7.093** | **10.565x** | 77.122 | **7.084** | **10.887x** | pass (`pos=1.99e-08`) |
| `65536x1` | `vforce.10c` / `gcd.10c` | 143.346 | **12.321** | **11.635x** | 139.116 | **12.318** | **11.294x** | pass (`pos=1.77e-08`) |
| `131072x1` | `gcd.10c` / `gcd.10c` | 271.948 | **22.935** | **11.857x** | 272.269 | **22.908** | **11.885x** | pass (`pos=1.67e-08`) |
| `262144x1` | `vforce.10c` / `vforce.10c` | 580.597 | **44.193** | **13.138x** | 579.343 | **44.185** | **13.112x** | pass (`pos=1.50e-08`) |

### 5.6 `sph.hetero.neighbor_query.f32` (`N x K`, Whole-Machine Coalesced Shepard Neighbor Query)

| Size (`N x K`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours GB/s (Hot / Cold) | vs `MPSGraph` | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `65536x64` | `vdsp.10c` / `vdsp.10c` | 10.525 | **4.193** | **2.510x** | 10.998 | **4.520** | **2.433x** | 8.41 / 7.80 | 4.0x | pass (`rel=1.64e-07`) |
| `131072x64` | `gcd.10c` / `gcd.10c` | 9.587 | **2.391** | **4.009x** | 5.373 | **2.343** | **2.293x** | 29.48 / 30.09 | 13.0x | pass (`rel=1.65e-07`) |
| `262144x64` | `gcd.10c` / `gcd.10c` | 16.220 | **4.727** | **3.431x** | 16.082 | **4.402** | **3.654x** | 29.81 / **32.01** | 11.5x | pass (`rel=1.66e-07`) |
| `524288x64` | `gcd.10c` / `vdsp.10c` | 32.090 | **9.235** | **3.475x** | 39.328 | **10.019** | **3.925x** | **30.51** / 28.13 | **12.1x** | pass (`rel=1.66e-07`) |

---

## 6. 20-Shape Random Survey (`SplitMix64`, `seed=136`)

Twenty randomly drawn odd-particle shapes across all six operations, both smoothing kernels (`W2` = Wendland-$C^2$, `CB` = Cubic B-Spline), optional surface tension / artificial viscosity / negative-pressure flags, multi-substep WCSPH & DFSPH, and all three neighbor-query modes (`INT`, `SHP`, `XSP`) verified GPU vs CPU and HETERO vs CPU parity (**20/20 PASS**):

| # | Workload | `GPU vs CPU` `rel_l2` | `HETERO vs CPU` `rel_l2` | Median (ms) | Status |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `build_grid N=7325 15x15x15` | `0.00e+00` | `0.00e+00` | 0.252 | PASS |
| 2 | `density N=4205 CB` | `2.37e-06` | `9.36e-07` | 0.277 | PASS |
| 3 | `forces N=8743 W2+AV` | `3.63e-07` | `1.61e-07` | 0.417 | PASS |
| 4 | `wcsph N=3067x1 W2` | `1.47e-06` | `1.47e-06` | 0.831 | PASS |
| 5 | `dfsph N=4071x2 W2` | `2.75e-06` | `2.75e-06` | 4.076 | PASS |
| 6 | `query N=8515x17 W2 SHP` | `1.28e-07` | `8.55e-08` | 0.234 | PASS |
| 7 | `build_grid N=6261 15x15x15` | `0.00e+00` | `0.00e+00` | 0.146 | PASS |
| 8 | `density N=9219 W2` | `1.91e-06` | `1.59e-06` | 0.150 | PASS |
| 9 | `forces N=4153 W2+AV` | `3.53e-07` | `1.84e-07` | 0.201 | PASS |
| 10 | `wcsph N=7923x4 CB` | `2.04e-06` | `2.04e-06` | 0.854 | PASS |
| 11 | `dfsph N=4307x2 W2` | `2.81e-06` | `2.81e-06` | 4.086 | PASS |
| 12 | `query N=13723x96 CB INT` | `1.30e-07` | `8.96e-08` | 0.429 | PASS |
| 13 | `build_grid N=9645 16x16x16` | `0.00e+00` | `0.00e+00` | 0.126 | PASS |
| 14 | `density N=9091 W2` | `1.92e-06` | `1.52e-06` | 0.155 | PASS |
| 15 | `forces N=8387 W2` | `3.56e-07` | `2.57e-07` | 0.182 | PASS |
| 16 | `wcsph N=1741x1 CB` | `1.52e-06` | `1.52e-06` | 0.254 | PASS |
| 17 | `dfsph N=5179x2 W2` | `2.83e-06` | `2.83e-06` | 4.095 | PASS |
| 18 | `query N=3585x64 CB XSP` | `3.64e-08` | `2.54e-08` | 0.194 | PASS |
| 19 | `build_grid N=10109 16x16x16` | `0.00e+00` | `0.00e+00` | 0.146 | PASS |
| 20 | `density N=9687 CB` | `2.31e-06` | `1.80e-06` | 0.154 | PASS |

---

## 7. 30-Second Continuous Whole-Machine Thermal Holds

Three consecutive 30-second sustained `BM_SPH_HETERO` runs bucketed into six 5-second windows (`41,652` total whole-machine calls, `0` errors):

### 7.1 `HETERO density 524288` (`kept = 0.973`, `total_errs = 0`)

| Window | Calls | Median (ms) | Throughput (Mpart/s) | Errors |
| --- | ---: | ---: | ---: | ---: |
| `0–5s` | 5,447 | 0.883 | 593.48 | 0 |
| `5–10s` | 5,422 | 0.913 | 574.38 | 0 |
| `10–15s` | 4,909 | 0.975 | 537.80 | 0 |
| `15–20s` | 4,400 | 1.095 | 479.00 | 0 |
| `20–25s` | 4,994 | 0.911 | 575.28 | 0 |
| `25–30s` | 5,447 | 0.908 | 577.70 | 0 |

### 7.2 `HETERO forces 524288` (`kept = 1.109`, `total_errs = 0`)

| Window | Calls | Median (ms) | Throughput (Mpart/s) | Errors |
| --- | ---: | ---: | ---: | ---: |
| `0–5s` | 1,056 | 4.640 | 112.99 | 0 |
| `5–10s` | 1,148 | 4.115 | 127.41 | 0 |
| `10–15s` | 1,270 | 3.893 | 134.67 | 0 |
| `15–20s` | 1,246 | 3.933 | 133.32 | 0 |
| `20–25s` | 1,204 | 4.177 | 125.52 | 0 |
| `25–30s` | 1,201 | 4.184 | 125.31 | 0 |

### 7.3 `HETERO neighbor_query 262144x64` (`kept = 0.757`, `total_errs = 0`, 60–90s cumulative)

| Window | Calls | Median (ms) | Effective BW (GB/s) | Errors |
| --- | ---: | ---: | ---: | ---: |
| `0–5s` | 942 | 5.127 | 27.49 | 0 |
| `5–10s` | 639 | 6.536 | 21.56 | 0 |
| `10–15s` | 578 | 7.136 | 19.75 | 0 |
| `15–20s` | 596 | 7.099 | 19.85 | 0 |
| `20–25s` | 557 | 6.782 | 20.78 | 0 |
| `25–30s` | 596 | 6.775 | 20.80 | 0 |

---

## 8. Verification & Build Hygiene

- **Compiler warnings**: `0` warnings under `-Wall -Wextra -Werror` across Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`), and TSan (`-DBM_SANITIZE=thread`).
- **Strict C11 header**: `clang -std=c11 -pedantic -Wall -Wextra -Werror -fsyntax-only` passes cleanly on `include/baremetal/baremetal.h` and `include/baremetal/sph.h`.
- **Sanitizers**: `test_sph` (CPU + `hw`) passes under Debug, ASan+UBSan (`halt_on_error=1`, plus all 6 `bm vs --quick` cases), and TSan (`halt_on_error=1`, `0` data races across 4-thread CPU and 4-caller shared-handle GPU/HETERO/`_encode` stress).
- **Streaming-mode safety**: `tests/check_streaming.sh` reports `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `tests/test_sph`.
- **Negative probes**: All 12 `--corrupt ours` and `--corrupt base` invocations across all 6 `bm vs` cases exit with `rc = 1` and `check=FAIL`.
- **Canaries & private buffers**: Every composable `_encode` output is verified in a single chained command buffer at `off4 = 4u` with `0xA5` trailing guard bytes, and `MTLStorageModePrivate` buffers are verified across minimal `N = 1` and full-slot matrices on `BM_SPH_GPU`, `BM_SPH_AUTO`, and `_encode`, while cleanly rejected (`BM_ERR_ARG`) on `BM_SPH_CPU` and `BM_SPH_HETERO`.
