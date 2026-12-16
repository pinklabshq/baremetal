# 3D Computational Fluid Dynamics Engine (`cfd`)

Baremetal 3D Lattice-Boltzmann (D3Q19), Semi-Lagrangian / MacCormack advection, Geometric Multigrid V-Cycle Poisson, and Incompressible Navier-Stokes Chorin projection engine for Apple Silicon (`Mac16,7` / M4 Pro: 10 P-cores + 4 E-cores + 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, 229 GB/s CPU / 247 GB/s GPU streaming references). `libbaremetal.dylib` is 100% free of Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`) and verifies 100% of output elements against independent pure-`double` references.

---

## 1. Public C11 API & Engine Architecture

Header: `include/baremetal/cfd.h` (included from `include/baremetal/baremetal.h`; compiles cleanly with `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` without Objective-C or Metal headers).

### Supported Primitives & Execution Modes

| Primitive | Public API (`bm_{cpu,gpu}_cfd_*` + `_encode`) | Formulation & Key Properties |
|---|---|---|
| **D3Q19 Lattice-Boltzmann** | `lbm_d3q19_init_f32`, `lbm_d3q19_step_f32`, `lbm_d3q19_macro_f32` | Exact Structure-of-Arrays (SoA, `19 x N_cells`), BGK relaxation (`0 < omega < 2`), exact 2nd-order Maxwell-Boltzmann equilibrium, periodic domain + half-way bounce-back on `uint8_t solid[]`, constant 3D body force `3 * w_q * (c_q . F)`, single-CB multi-step ping-pong (`n_steps >= 1`) |
| **3D Advection** | `advect_f32` | Semi-Lagrangian (`BM_CFD_ADVECT_SEMI_LAGRANGIAN`) & 2nd-order predictor-corrector MacCormack (`BM_CFD_ADVECT_MACCORMACK`) clamped to the 8-corner backtraced stencil min/max (zero overshoot), scalar (`C=1`) and velocity (`C=3`), Dirichlet / Neumann / Periodic BCs |
| **Geometric Multigrid Poisson** | `poisson_mg_f32` | 7-point 3D `-Delta_h p = rhs` V-cycle with RBGS / 3-color odd-torus GS smoother, `2x2x2` cell-centered finite-volume full-weighting restriction, exact coarse solve, `(3/4, 1/4)^3` trilinear prolongation, exact geometric Dirichlet ghost reflection `g_l = (2^l - 1)/(2^l + 1)`, arbitrary `>= 2` grid sizes (graceful single-level fallback on odd axes) |
| **Chorin Projection & Navier-Stokes** | `divergence_f32`, `project_f32`, `ns_step_f32` | Central-difference `scale * div(u)`, pressure-gradient subtraction `u - scale * grad(p)` (in-place safe), and single-CB `ns_step_f32` (`advect -> optional implicit viscous diffusion -> div -> poisson_mg -> project`) |
| **Execution Modes** | `BM_CFD_AUTO`, `BM_CFD_GPU`, `BM_CFD_CPU`, `BM_CFD_HETERO` | `BM_CFD_AUTO` routes each shape/primitive to the fastest engine from call #1; `_encode` APIs chain arbitrary pipelines into a single caller `MTLCommandBuffer` at non-zero byte offsets with zero completion callbacks |
| **Private Buffers** | `MTLStorageModePrivate` | Strictly rejected (`BM_ERR_ARG`) on every active buffer slot under `BM_CFD_CPU` and `BM_CFD_HETERO`; natively supported under `BM_CFD_GPU`, `BM_CFD_AUTO` (routes to GPU), and all `_encode` APIs |

### 10-Core NEON CPU Engine (`src/cpu_cfd.c`)
- **Pure normal-mode NEON (`0` SVE outside streaming):** Verified via `tests/check_streaming.sh` across `libbaremetal.dylib`, `bm`, and `tests/test_cfd`.
- **L1D-alias-free X-strip LBM (`CFD_LBM_STRIP_X = 128`):** Processes 128-cell X-strips across all 19 SoA planes in 4-wide NEON (`float32x4_t`), avoiding 64 KiB / 4 KiB L1D set thrashing on power-of-2 plane strides (`128x128` = `64 KiB`), while fast-pathing interior fluid cells with branch-free periodic wrap and bounce-back checks.
- **NEON Multigrid & Projection:** 4-wide NEON (`vld2q_f32`) `2x2x2` full-weighting restriction, unrolled 8-float interior NEON central-difference divergence and pressure-gradient projection, and bitmask periodic wrapping on power-of-2 axes.
- **Bounded Scratch Cache:** Global CPU scratch pool capped at `<= 32 MiB`, reclaimed automatically on library unload via `__attribute__((destructor))`.

### 20-Core Metal GPU Engine (`src/gpu_cfd.m`, `MTLMathModeSafe`)
- **Strict Resource & Error Discipline:** `clear_cfd_cache()` releases all partially built PSOs under ARC on shader/pipeline init failure; every dispatch checks `pso.maxTotalThreadsPerThreadgroup` (`BM_ERR_UNSUPPORTED`) before opening any encoder; every `_encode` entry point validates all descriptors, offsets, and ranges and pre-allocates all scratch slots before opening `[cb computeCommandEncoder]`; every synchronous wait inspects `cb.status == MTLCommandBufferStatusError`.
- **Callback-Free `MTLSharedEvent` Scratch Pool:** Composable `_encode` APIs acquire scratch arenas from a per-slot `MTLSharedEvent` ring (`0` `[cb addCompletedHandler:...]`, zero TSan races), signaling each slot's event on the caller's command buffer after encoding and sizing reused scratch slots to `max(grid_a, grid_b)`.
- **Coalesced 3D Kernels:** `16x8x1` coalesced X-major threadgroups for D3Q19 pull-collide-stream (zero branch divergence on interior fluid cells), division-free `* (1/6)` interior RBGS smoothing, threadgroup-memory coarse-grid solver (`mg_coarse_rbgs_tg` for bottom grids `<= 8^3`), and bitmask periodic sampling in MSL.

### Exact Cell-Centered Multigrid & 3-Color Odd-Torus Gauss-Seidel
1. **Geometric Dirichlet Ghost Factor `g_l = (2^l - 1) / (2^l + 1)`:** On level 0 with homogeneous Dirichlet zero outside the grid (`p[-1] = 0`), a cell center at coarsening level `l` lies at distance `(0.5 + 2^{-(l+1)}) * h_l` from the zero plane. Linear interpolation to zero gives the exact ghost reflection `e[-1] = -g_l * e[0]` (`g_0 = 0`, `g_1 = 1/3`, `g_2 = 3/5`, ...), matching `2x2x2` cell-averaged restriction and `(3/4, 1/4)^3` trilinear prolongation to yield grid-independent `~0.09–0.10` residual contraction per V-cycle across `16^3`, `32^3`, and `64^3`.
2. **Exact 3-Color Torus Gauss-Seidel for Odd Periodic Grids:** A 3D periodic torus with any odd dimension is non-bipartite under 2-color Red-Black coloring (`x = 0` and `x = N - 1` both have parity `0` and wrap onto each other, creating parallel read/write hazards). Whenever `bc == BM_CFD_BC_PERIODIC` and `((nx | ny | nz) & 1) != 0`, both CPU and GPU switch automatically to exact 3-color axis coloring `c_a(i) = ((N_a & 1) && i == N_a - 1) ? 2 : (i & 1)` with cell color `(c_x + c_y + c_z) % 3`. Adjacent neighbors along every axis always have distinct colors, guaranteeing deterministic, race-free CPU == GPU == pure-`double` parity (`<= 8.3e-7`) across every odd-periodic shape.

### Whole-Machine Unified-Memory Execution (`BM_CFD_HETERO`)
- **128B Cache-Line Disjointness:** `plan_hetero_z_split` computes `step = cacheline_step_u64(nx * ny * sizeof(float))` (`128 / gcd(plane_bytes, 128)`) so the GPU owns `z in [0, gpu_nz)` and the 10 P-cores own `z in [gpu_nz, nz)` with zero shared 128-byte cache lines across every SoA plane (`0..18` in LBM, `0..2` in velocity fields), including aligned `max_gpu` clamps and guard slabs on non-128B-aligned planes.
- **Shape-Key-Aware Adaptive Calibration:** Tracks per-primitive EMA timings indexed by `(op, shape_key)` with `cal_wait = (tr->key != key || tr->calls < 4u)`, using `waitUntilCompleted` during calibration and `MTLSharedEvent` spin-wait in steady state, with independent Pass-1 / Pass-2 split state for MacCormack advection.

---

## 2. Physical Conservation & Numerical Convergence Proofs

All physical invariants are verified automatically in `tests/test_cfd.m` against independent pure-`double` references and analytical PDE solutions:

| Physical Test | Setup | Measured Result | Criterion |
|---|---|---:|---|
| **D3Q19 Exact Mass Conservation** | `16x12x10`, 20 steps, random solid obstacles (`~9%`) + 3D body force | Relative drift `3.47e-07` (`1745.711413` -> `1745.712018`) | `< 5e-6` (FP32 precision) |
| **Poiseuille Channel Parabolic Profile** | `8x16x4`, bounce-back walls at `y=0,15`, `fx=1e-4`, `omega=1.0`, 1000 steps | Analytical parabola `rel_l2 = 2.13e-03` (`0.21%`), wall symmetry `1.02e-08`, `u_center/u_wall = 7.00x` | `< 3e-2` & symmetric |
| **MacCormack Boundedness (Zero Overshoot)** | `16^3` sharp `0/1` box discontinuity advected 5 steps (`CFL ~ 0.87`) | Strictly within `[0.0, 1.0]` at every cell (`0` overshoot) | `[-1e-6, 1 + 1e-6]` |
| **Multigrid 3D Dirichlet `16^3` (3 lvls)** | Analytical `sin(pi*x)*sin(pi*y)*sin(pi*z)`, 6 V-cycles `(nu=2,2)` | Cycle contractions `0.126, 0.089, 0.089, 0.090`; `r6/r0 = 3.25e-06`; **sol err `3.06e-07`** | `O(1)` `< 0.25`/cyc, `< 1e-4` |
| **Multigrid 3D Dirichlet `32^3` (4 lvls)** | Analytical 3D sinusoidal eigenmode, 6 V-cycles `(nu=2,2)` | Cycle contractions `0.136, 0.096, 0.097, 0.098`; `r6/r0 = 1.25e-05`; **sol err `7.10e-07`** | `O(1)` `< 0.25`/cyc, `< 1e-4` |
| **Multigrid 3D Dirichlet `64^3` (5 lvls)** | Analytical 3D sinusoidal eigenmode, 6 V-cycles `(nu=2,2)` | Cycle contractions `0.140, 0.099, 0.100, 0.110`; `r6/r0 = 4.92e-05`; **sol err `8.58e-07`** | `O(1)` `< 0.25`/cyc, `< 1e-4` |
| **Chorin NS Divergence Suppression** | `32^3` periodic Taylor-Green + large irrotational perturbation (`dt=0.02`) | `||div(u_raw)||_2 = 958.91` -> `||div(u_proj)||_2 = 9.21` (**`104.1x` reduction**, ratio `9.61e-03`) | `< 2e-2` |

---

## 3. Engine Shootout: CPU vs GPU vs HETERO vs AUTO (M4 Pro `Mac16,7`)

All modes run on the same unified-memory buffers under the exclusive hardware lock. `BM_CFD_AUTO` tracks the fastest engine at every shape.

### D3Q19 LBM Single-Step (ms & MLUPS)

| Shape | 10-Core NEON CPU | 20-Core Metal GPU | Whole-Machine HETERO | `BM_CFD_AUTO` | Fastest Mode |
|---|---:|---:|---:|---:|---|
| `64x64x64` | `0.558 ms` (`470 MLUPS`) | `0.329 ms` (`797 MLUPS`) | **`0.291 ms` (`901 MLUPS`)** | **`0.289 ms` (`906 MLUPS`)** | HETERO / AUTO (`1.93x` vs CPU) |
| `128x128x64` | `2.247 ms` (`467 MLUPS`) | `0.924 ms` (`1135 MLUPS`) | **`0.778 ms` (`1347 MLUPS`)** | **`0.798 ms` (`1314 MLUPS`)** | HETERO / AUTO (`1.19x` vs GPU) |
| `128x128x128` | `4.269 ms` (`491 MLUPS`) | **`1.497 ms` (`1401 MLUPS`)** | `1.735 ms` (`1208 MLUPS`) | **`1.531 ms` (`1370 MLUPS`)** | GPU / AUTO (`2.85x` vs CPU) |
| `256x128x128` | `8.524 ms` (`492 MLUPS`) | **`2.914 ms` (`1439 MLUPS`)** | `3.260 ms` (`1287 MLUPS`) | **`2.907 ms` (`1443 MLUPS`)** | GPU / AUTO (`2.93x` vs CPU) |

### 3D MacCormack Velocity Advection (`C = 3`, ms)

| Shape | 10-Core NEON CPU | 20-Core Metal GPU | Whole-Machine HETERO | `BM_CFD_AUTO` | GPU vs CPU |
|---|---:|---:|---:|---:|---:|
| `64x64x64` | `1.866 ms` | **`0.182 ms`** | `0.387 ms` | **`0.202 ms`** | `10.25x` |
| `128x128x64` | `7.092 ms` | **`0.822 ms`** | `1.244 ms` | **`0.739 ms`** | `9.60x` |
| `128x128x128` | `14.348 ms` | **`1.008 ms`** | `1.256 ms` | **`0.974 ms`** | `14.73x` |
| `256x128x128` | `26.251 ms` | **`1.836 ms`** | `2.573 ms` | **`1.886 ms`** | `14.30x` |

### 3D Divergence + Pressure-Gradient Projection (ms & Effective Ideal 32B/cell GB/s)

| Shape | 10-Core NEON CPU | 20-Core Metal GPU | Whole-Machine HETERO | `BM_CFD_AUTO` | Note |
|---|---:|---:|---:|---:|---|
| `64x64x64` | `0.086 ms` (`98 GB/s`) | `0.220 ms` (`38 GB/s`) | `0.088 ms` (`96 GB/s`) | **`0.084 ms` (`99 GB/s`)** | L2-resident CPU/AUTO (`2.62x` vs GPU) |
| `128x128x64` | `0.144 ms` (`233 GB/s`) | `0.332 ms` (`101 GB/s`) | `0.185 ms` (`181 GB/s`) | **`0.137 ms` (`244 GB/s`)** | L2-hot NEON (`2.42x` vs GPU) |
| `128x128x128` | `0.350 ms` (`192 GB/s`) | `0.558 ms` (`120 GB/s`) | `0.397 ms` (`169 GB/s`) | **`0.334 ms` (`201 GB/s`)** | L2/DRAM CPU/AUTO (`1.67x` vs GPU) |
| `256x128x128` | `1.135 ms` (`118 GB/s`) | `0.925 ms` (`145 GB/s`) | `0.941 ms` (`143 GB/s`) | **`0.883 ms` (`152 GB/s`)** | DRAM-bound GPU/AUTO (`209 GB/s` actual 44B/cell) |
| `256x256x128` | `2.328 ms` (`115 GB/s`) | **`1.698 ms` (`158 GB/s`)** | `1.788 ms` (`150 GB/s`) | `1.796 ms` (`149 GB/s`) | DRAM-bound (`217 GB/s` actual 44B/cell) |

### 3D Geometric Multigrid Poisson (2 V-Cycles, `nu=2,2`, ms)

| Shape | MG Levels | 10-Core NEON CPU | 20-Core Metal GPU | `BM_CFD_AUTO` | GPU vs CPU |
|---|---:|---:|---:|---:|---:|
| `64x64x64` | 5 | `0.812 ms` | `0.784 ms` | **`0.773 ms`** | `1.05x` |
| `128x128x64` | 5 | `3.168 ms` | **`1.487 ms`** | `1.495 ms` | `2.13x` |
| `128x128x128` | 6 | `5.551 ms` | **`2.677 ms`** | `2.700 ms` | `2.07x` |
| `256x128x128` | 6 | `19.572 ms` | `4.464 ms` | **`4.450 ms`** | `4.40x` |

---

## 4. Head-to-Head `bm vs` Results (Hot + Cold, `--cold --reps 5`)

All 6 CFD benchmark cases pre-allocate all inputs, outputs, and scratch strictly outside timing, verify 100% of output elements on BOTH sides against independent pure-`double` references (**24/24 hot + 24/24 cold `check=pass`**), and fail cleanly (`rc=1`) across **12/12 `--corrupt ours|base`** probes.

Baselines include single-thread C (`cpu.1t`), 10-core GCD (`gcd.10c`), and compiled Apple `MPSGraph` graphs (`L1`/`L0`/`exL1`/`exL0` with optional `.ev` shared-event synchronization) for Multigrid Poisson and fused Divergence+Projection. `bm vs` automatically races against the fastest baseline at each shape.

| Case | Size | Fastest Baseline (Hot) | Base Hot | Ours Hot | **Hot Ratio** | Ours BW / Rate | Cold Base | Cold Ours | **Cold Ratio** | 100%-Elem Check |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gpu.cfd.lbm.d3q19.f32` (4-step) | `64x64x64` | `gcd.10c` | `12.160 ms` | `0.663 ms` | **`18.34x`** | `240.4 GB/s` (`1582 MLUPS`) | `11.096 ms` | `1.042 ms` | **`10.65x`** | `pass` (`1.31e-7`) |
| `gpu.cfd.lbm.d3q19.f32` (4-step) | `128x128x64` | `gcd.10c` | `40.904 ms` | `2.793 ms` | **`14.65x`** | `228.3 GB/s` (`1502 MLUPS`) | `47.489 ms` | `2.802 ms` | **`16.95x`** | `pass` (`1.34e-7`) |
| `gpu.cfd.lbm.d3q19.f32` (4-step) | `128x128x128` | `gcd.10c` | `87.308 ms` | `5.727 ms` | **`15.24x`** | `222.6 GB/s` (`1465 MLUPS`) | `85.706 ms` | `5.745 ms` | **`14.92x`** | `pass` (`1.36e-7`) |
| `gpu.cfd.lbm.d3q19.f32` (4-step) | `256x128x128` | `gcd.10c` | `195.591 ms` | `11.447 ms` | **`17.09x`** | `222.8 GB/s` (`1466 MLUPS`) | `160.242 ms` | `11.413 ms` | **`14.04x`** | `pass` (`1.42e-7`) |
| `cfd.hetero.lbm.d3q19.f32` (1-step) | `64x64x64` | `gcd.10c` | `2.705 ms` | `0.327 ms` | **`8.27x`** | `121.8 GB/s` (`801 MLUPS`) | `2.601 ms` | `0.478 ms` | **`5.44x`** | `pass` (`1.63e-7`) |
| `cfd.hetero.lbm.d3q19.f32` (1-step) | `128x128x64` | `gcd.10c` | `10.538 ms` | `0.836 ms` | **`12.60x`** | `190.6 GB/s` (`1254 MLUPS`) | `11.914 ms` | `1.084 ms` | **`11.00x`** | `pass` (`1.47e-7`) |
| `cfd.hetero.lbm.d3q19.f32` (1-step) | `128x128x128` | `gcd.10c` | `20.255 ms` | `1.538 ms` | **`13.17x`** | `207.2 GB/s` (`1363 MLUPS`) | `19.830 ms` | `1.766 ms` | **`11.23x`** | `pass` (`1.60e-7`) |
| `cfd.hetero.lbm.d3q19.f32` (1-step) | `256x128x128` | `gcd.10c` | `42.085 ms` | `3.212 ms` | **`13.10x`** | `198.5 GB/s` (`1306 MLUPS`) | `40.505 ms` | `3.198 ms` | **`12.67x`** | `pass` (`1.63e-7`) |
| `cfd.hetero.advect.f32` (MacCormack) | `64x64x64` | `gcd.10c` | `2.167 ms` | `0.814 ms` | **`2.66x`** | `11.6 GB/s` | `2.757 ms` | `0.802 ms` | **`3.44x`** | `pass` (`3.98e-6`) |
| `cfd.hetero.advect.f32` (MacCormack) | `128x128x64` | `gcd.10c` | `10.234 ms` | `2.213 ms` | **`4.62x`** | `17.1 GB/s` | `11.311 ms` | `2.074 ms` | **`5.45x`** | `pass` (`6.74e-6`) |
| `cfd.hetero.advect.f32` (MacCormack) | `128x128x128` | `gcd.10c` | `34.165 ms` | `5.902 ms` | **`5.79x`** | `12.8 GB/s` | `34.739 ms` | `8.931 ms` | **`3.89x`** | `pass` (`8.12e-6`) |
| `cfd.hetero.advect.f32` (MacCormack) | `256x128x128` | `gcd.10c` | `66.774 ms` | `12.967 ms` | **`5.15x`** | `11.6 GB/s` | `63.776 ms` | `8.392 ms` | **`7.60x`** | `pass` (`1.37e-5`) |
| `gpu.cfd.poisson_mg.f32` (2 V-cyc) | `64x64x64` | `mpsg.mg.L0` | `6.078 ms` | `1.171 ms` | **`5.19x`** | `14.3 GB/s` | `3.293 ms` | `1.054 ms` | **`3.12x`** | `pass` (`5.35e-7`) |
| `gpu.cfd.poisson_mg.f32` (2 V-cyc) | `128x128x64` | `mpsg.mg.exL0.ev` | `4.637 ms` | `1.508 ms` | **`3.07x`** | `44.5 GB/s` | `4.594 ms` | `1.510 ms` | **`3.04x`** | `pass` (`5.26e-7`) |
| `gpu.cfd.poisson_mg.f32` (2 V-cyc) | `128x128x128` | `mpsg.mg.exL0.ev` | `8.541 ms` | `2.703 ms` | **`3.16x`** | `49.7 GB/s` | `8.753 ms` | `2.685 ms` | **`3.26x`** | `pass` (`8.38e-7`) |
| `gpu.cfd.poisson_mg.f32` (2 V-cyc) | `256x128x128` | `mpsg.mg.L1` | `15.452 ms` | `4.432 ms` | **`3.49x`** | `60.6 GB/s` | `15.268 ms` | `4.384 ms` | **`3.48x`** | `pass` (`3.55e-7`) |
| `cfd.hetero.divergence.f32` | `64x64x64` | `gcd.10c` | `0.319 ms` | `0.092 ms` | **`3.45x`** | `90.9 GB/s` | `0.192 ms` | `0.070 ms` | **`2.72x`** | `pass` (`1.59e-7`) |
| `cfd.hetero.divergence.f32` | `128x128x128` | `gcd.10c` | `1.039 ms` | `0.426 ms` | **`2.44x`** | `157.4 GB/s` | `0.718 ms` | `0.387 ms` | **`1.86x`** | `pass` (`1.33e-6`) |
| `cfd.hetero.divergence.f32` | `256x128x128` | `gcd.10c` | `2.070 ms` | `1.031 ms` | **`2.01x`** | `130.2 GB/s` | `2.021 ms` | `1.158 ms` | **`1.75x`** | `pass` (`1.23e-6`) |
| `cfd.hetero.divergence.f32` | `256x256x128` | `gcd.10c` | `3.991 ms` | `2.053 ms` | **`1.94x`** | `130.8 GB/s` | `3.995 ms` | `2.128 ms` | **`1.88x`** | `pass` (`1.23e-6`) |
| `gpu.cfd.ns_step.f32` (Chorin) | `64x64x64` | `gcd.10c` | `5.145 ms` | `0.970 ms` | **`5.30x`** | `7.6 GB/s` | `6.064 ms` | `1.325 ms` | **`4.58x`** | `pass` (`4.37e-7`) |
| `gpu.cfd.ns_step.f32` (Chorin) | `128x128x64` | `gcd.10c` | `14.618 ms` | `2.171 ms` | **`6.73x`** | `13.5 GB/s` | `12.405 ms` | `2.161 ms` | **`5.74x`** | `pass` (`1.08e-6`) |
| `gpu.cfd.ns_step.f32` (Chorin) | `128x128x128` | `gcd.10c` | `26.876 ms` | `3.995 ms` | **`6.73x`** | `14.7 GB/s` | `26.269 ms` | `4.014 ms` | **`6.55x`** | `pass` (`1.56e-3`) |
| `gpu.cfd.ns_step.f32` (Chorin) | `256x128x128` | `gcd.10c` | `51.357 ms` | `7.063 ms` | **`7.27x`** | `16.6 GB/s` | `50.210 ms` | `6.927 ms` | **`7.25x`** | `pass` (`3.11e-5`) |

*Note:* On `gpu.cfd.lbm.d3q19.f32`, 4-step ping-pong sustains **`222.6–240.4 GB/s`** (`90%–97%` of M4 Pro's `247 GB/s` GPU DRAM streaming ceiling, **`1465–1582 MLUPS`**). On `gpu.cfd.poisson_mg.f32`, our baremetal Metal Multigrid beats compiled Apple `MPSGraph` (`mpsg.mg.*`) by **`3.04x–5.19x`** while achieving `10x–20x` tighter numerical parity against pure `double` (`3.55e-7` vs `1.95e-5`). On `cfd.hetero.divergence.f32`, `gcd.10c` already outperformed Apple `MPSGraph` (`mpsg.divproj.*`, e.g., `2.07 ms` vs `2.96 ms` at `256x128x128`), and our whole-machine engine beats `gcd.10c` by **`1.94x–3.45x`** (`2.87x–4.24x` faster than `MPSGraph`).

---

## 5. 20-Shape `seed=113` Random Survey

Twenty randomly sampled 3D shapes (`seed=113`, mixing even/odd/non-cubic grids and Dirichlet/Neumann/Periodic boundary conditions, including 1-to-4-level multigrid hierarchies and 7 odd-dimension periodic tori) were tested across all 5 primitives (`LBM`, `Advect`, `Poisson MG`, `Div+Project`, `Navier-Stokes`) comparing CPU, GPU, HETERO, and AUTO modes element-for-element (**20/20 PASS**, max error `<= 2.44e-06`):

| # | Shape | BC | MG Lvls | LBM Err | Adv Err | MG Err | DivProj Err | NS Err | GPU LBM (ms) | HET LBM (ms) | Status |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `16x64x64` | DIR | 3 | 1.49e-07 | 0.00e+00 | 4.82e-07 | 0.00e+00 | 1.26e-07 | 2.389 | 0.197 | PASS |
| 2 | `26x8x23` | PER | 1 | 1.19e-07 | 0.00e+00 | 6.02e-07 | 0.00e+00 | 1.49e-07 | 0.204 | 0.152 | PASS |
| 3 | `37x65x48` | PER | 1 | 1.49e-07 | 0.00e+00 | 7.90e-07 | 0.00e+00 | 2.29e-07 | 0.762 | 0.365 | PASS |
| 4 | `64x16x64` | NEU | 3 | 2.98e-08 | 0.00e+00 | 2.12e-06 | 0.00e+00 | 6.87e-07 | 0.689 | 0.256 | PASS |
| 5 | `27x44x31` | PER | 1 | 5.96e-08 | 0.00e+00 | 7.72e-07 | 0.00e+00 | 2.20e-07 | 0.307 | 0.323 | PASS |
| 6 | `45x21x46` | DIR | 1 | 2.98e-08 | 0.00e+00 | 1.10e-07 | 0.00e+00 | 6.86e-08 | 0.350 | 0.301 | PASS |
| 7 | `96x48x24` | DIR | 3 | 5.96e-08 | 0.00e+00 | 1.07e-06 | 0.00e+00 | 2.57e-07 | 0.781 | 0.360 | PASS |
| 8 | `49x75x47` | DIR | 1 | 1.49e-07 | 0.00e+00 | 2.40e-07 | 0.00e+00 | 9.25e-08 | 0.937 | 0.575 | PASS |
| 9 | `15x77x53` | NEU | 1 | 2.98e-08 | 0.00e+00 | 4.22e-07 | 0.00e+00 | 1.56e-07 | 0.630 | 0.336 | PASS |
| 10 | `64x96x32` | DIR | 4 | 1.49e-07 | 0.00e+00 | 2.44e-06 | 0.00e+00 | 2.80e-07 | 1.006 | 0.319 | PASS |
| 11 | `56x32x29` | NEU | 1 | 5.96e-08 | 0.00e+00 | 2.23e-07 | 0.00e+00 | 1.32e-07 | 0.696 | 0.235 | PASS |
| 12 | `18x52x17` | PER | 1 | 1.49e-08 | 0.00e+00 | 6.86e-07 | 0.00e+00 | 1.90e-07 | 0.240 | 0.263 | PASS |
| 13 | `128x24x96` | DIR | 3 | 1.49e-07 | 0.00e+00 | 1.39e-06 | 0.00e+00 | 2.15e-07 | 1.258 | 0.410 | PASS |
| 14 | `90x31x72` | NEU | 1 | 2.98e-08 | 0.00e+00 | 1.36e-07 | 0.00e+00 | 7.53e-08 | 1.122 | 0.607 | PASS |
| 15 | `82x73x23` | PER | 1 | 1.49e-07 | 0.00e+00 | 8.30e-07 | 0.00e+00 | 2.79e-07 | 0.805 | 0.466 | PASS |
| 16 | `96x16x24` | NEU | 3 | 2.98e-08 | 0.00e+00 | 2.35e-06 | 0.00e+00 | 7.26e-07 | 0.318 | 0.158 | PASS |
| 17 | `33x10x41` | PER | 1 | 2.98e-08 | 0.00e+00 | 7.17e-07 | 0.00e+00 | 1.99e-07 | 0.195 | 0.158 | PASS |
| 18 | `50x58x49` | PER | 1 | 5.96e-08 | 0.00e+00 | 8.11e-07 | 0.00e+00 | 2.15e-07 | 0.658 | 0.435 | PASS |
| 19 | `16x32x48` | NEU | 3 | 1.49e-07 | 0.00e+00 | 1.30e-06 | 0.00e+00 | 3.95e-07 | 0.218 | 0.131 | PASS |
| 20 | `44x51x23` | NEU | 1 | 5.96e-08 | 0.00e+00 | 1.29e-07 | 0.00e+00 | 9.35e-08 | 0.266 | 0.373 | PASS |

---

## 6. 30-Second Sustained Thermal Holds (M4 Pro `Mac16,7`)

Five representative workloads ran continuously for 30 seconds each (76,227 total invocations) with zero thermal throttling collapse (`kept = 0.971–1.011`, drift `-1.04%` to `+2.96%`):

| Workload | Shape | Calls (30s) | First-5s | Last-5s | Mean | Kept | Drift | Sustained Throughput |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gpu.cfd.lbm.d3q19.f32 (4-step)` | `128x128x128` | 5,084 | `6.097 ms` | `6.182 ms` | `5.901 ms` | `0.986` | `+1.39%` | **`1421.5 MLUPS`** |
| `cfd.hetero.lbm.d3q19.f32 (1-step)` | `128x128x64` | 24,419 | `1.221 ms` | `1.257 ms` | `1.229 ms` | `0.971` | `+2.96%` | **`853.5 MLUPS`** |
| `gpu.cfd.poisson_mg.f32 (2 V-cyc)` | `128x128x128` | 11,149 | `2.709 ms` | `2.681 ms` | `2.691 ms` | `1.011` | `-1.04%` | **`779.3 Mcells/s`** |
| `cfd.hetero.divergence.f32` | `256x128x128` | 28,314 | `1.059 ms` | `1.057 ms` | `1.060 ms` | `1.001` | `-0.11%` | **`174.2 GB/s`** |
| `gpu.cfd.ns_step.f32 (Chorin)` | `128x128x128` | 7,261 | `4.035 ms` | `4.054 ms` | `4.132 ms` | `0.995` | `+0.48%` | **`507.6 Mcells/s`** |
