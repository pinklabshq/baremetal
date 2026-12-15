# Whole-Machine Baremetal Classical Particle Physics, N-Body & Molecular Dynamics (`nbody`)

Baremetal classical particle physics, N-Body, and molecular dynamics engine for Apple Silicon (`Mac16,7` / Apple M4 Pro: 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming references, macOS 27.2 `26B123`). The shared library (`libbaremetal.dylib`) is 100% free of Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `BLAS`, `LAPACK`), compiles Metal shaders at runtime under strict `MTLMathModeSafe`, executes pure normal-mode ARM64 NEON on the CPU (`0` SVE outside streaming mode), and verifies 100% of particles against pure-`double` references (`bound=acc_f32` / `bound=acc_f64`).

---

## 1. Public C11 API & Engine Architecture

Header: `include/baremetal/nbody.h` (included from `include/baremetal/baremetal.h`; compiles cleanly as standalone C11 with `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only -Iinclude include/baremetal/nbody.h` without Objective-C or Metal headers).

### Supported Operations, Data Shapes, & Contracts

| Component | Support |
|---|---|
| Direct All-Pairs N-Body | Exact Plummer-softened Newtonian / Coulomb acceleration `a_i = G * sum_j m_j (r_j - r_i) / (||r_j - r_i||^2 + eps^2)^(3/2)` and optional potential `U_i = -G * sum_{j != i} m_j / sqrt(||r_j - r_i||^2 + eps^2)` in `FP32` (`bm_nbody_vec4f` on CPU, GPU, HETERO) and `FP64` (`bm_nbody_vec4d` on 10-core NEON CPU) |
| Multi-Step Velocity-Verlet | Symplectic `n_steps` integrator (`v_{1/2} = v + 0.5 dt a`, `r' = r + dt v_{1/2}`, `a' = F(r')`, `v' = v_{1/2} + 0.5 dt a'`) executing all steps in ONE Metal command buffer (GPU) or ONE persistent thread-pool epoch (CPU), preserving exact linear momentum and symplectic energy (`\|dE/E\| < 1e-4` over 100 bound-orbit steps) |
| `O(N)` Periodic LJ 12-6 MD | Periodic orthorhombic box `[Lx, Ly, Lz]` (`L_axis >= 2 r_c`) with minimum-image convention, raw / potential-shifted / force-shifted (`BM_NBODY_LJ_SHIFT_FORCE`) cutoff `r_c` (default `2.5 sigma`), `O(N)` counting-sort 3D cell-list builder, per-particle forces and potential energy, 6-component symmetric virial tensor `bm_nbody_lj_thermo`, and multi-step Velocity-Verlet with neighbor-skin rebuild (`bm_{cpu,gpu}_nbody_lj_verlet_steps`) |
| 3D Pairwise KDE & SPH | Gaussian RBF (open-space all-pairs), Epanechnikov (`r_c = h`), and Monaghan M4 cubic-spline (`r_c = 2 h`) density evaluation (`rho_i = sum_j m_j W(\|\|r_i - r_j\|\|, h)`) supporting both open-space tiled all-pairs and periodic `O(N)` cell-list cutoff |
| Execution Modes | `BM_NBODY_AUTO`, `BM_NBODY_GPU`, `BM_NBODY_CPU`, `BM_NBODY_HETERO`, plus zero-wait composable single-command-buffer `bm_gpu_nbody_*_encode` APIs with 16-byte-aligned byte offsets for `bm_nbody_vec4f` buffers and 4-byte-aligned offsets for scalar `rho_out` and `thermo_buf` |
| Private Buffers | `MTLStorageModePrivate` strictly rejected (`BM_ERR_ARG`) on every active buffer slot under `BM_NBODY_CPU` and `BM_NBODY_HETERO`; fully accepted under `BM_NBODY_GPU`, `BM_NBODY_AUTO` (routes automatically to GPU), and all `_encode` APIs |

### 10-Core Normal-Mode NEON CPU Engine (`src/cpu_nbody.c`)
- **Pure normal-mode ARM64 NEON:** Zero streaming SVE instructions (`tests/check_streaming.sh` verifies `0` SVE outside streaming across `libbaremetal.dylib`, `bm`, and `tests/test_nbody`). Parallelized across 10 P-cores via `bm_sme_pool_run`.
- **Zero-spill `i`-vectorized microkernels:**
  - `FP64` direct all-pairs (`2x2` `float64x2_t`, `4` target particles per inner pass, `17` live vector registers, scalar `vdupq_n_f64` source broadcasts, IEEE-exact `vsqrtq_f64 + vdivq_f64`) sustains `340–380 GF/s` (`rel_l2 = 2.0e-16` vs pure double — `6–12x` tighter than `Accelerate vForce`).
  - `FP32` direct all-pairs (`3x4` `float32x4_t`, `12` target particles per inner pass, `23` live vector registers, IEEE-exact `vsqrtq_f32 + vdivq_f32`) sustains `826 GF/s` across 10 P-cores and provides the CPU half of `BM_NBODY_HETERO` direct.
- **Periodic `O(N)` LJ 12-6 cell list:** Parallel counting sort into contiguous cell-ordered `bm_nbody_vec4f` positions with 27-neighbor traversal, interior-cell branchless fast path (skipping minimum-image wrapping for interior cells), exact `double`-accumulated virial/potential reductions, and a hidden `zrange` entry point shared directly by `BM_NBODY_HETERO`.
- **Bounded scratch hygiene:** 4-slot mutex-protected scratch pool capped at `32 MiB` per slot, released cleanly via `__attribute__((destructor))`.

### Metal GPU Engine (`src/gpu_nbody.m`, `MTLMathModeSafe`)
- **Runtime shader compilation & lifecycle hygiene:** Compiles the full MSL kernel library at runtime under strict `MTLMathModeSafe` into a per-device cached `nbody_gpu_cache`. Partial PSO initialization failure invokes `clear_nbody_cache()` to release all ARC handles. Dynamic threadgroup sizes are clamped against `pso.maxTotalThreadsPerThreadgroup`.
- **Adaptive all-pairs dispatch:**
  - `N <= 20480`: `nbody_direct_splitj_t32_r2` (`4`-way split-J, barrier-free `simd_broadcast` across 32-thread SIMDgroups, `2` targets per thread, zero threadgroup memory, `167–1196 us` / up to `4.49 TF/s` at `N = 16384`) followed by a lightweight 4-way partial-sum reduction.
  - `20480 < N <= 49152`: `nbody_direct_t64_r2` (`64`-thread tile, `1 KiB` TG memory, `2` targets/thread, low register pressure, `4.54 TF/s` isolated / `4.04 TF/s` end-to-end at `N = 32768`).
  - `N > 49152`: `nbody_direct_t128_r2` (`128`-thread tile, `2 KiB` TG memory, `2` targets/thread, `4.57 TF/s` at `N = 65536`).
- **Single-command-buffer multi-step Velocity-Verlet:** Ping-pongs positions/velocities across all `n_steps` force evaluations and half-kick/drift updates inside ONE `MTLCommandBuffer` (`0` host stalls between steps).
- **`O(N)` GPU LJ 12-6 cell-list pipeline:** Counting sort into contiguous cell-ordered positions (`sorted_pos`), storing each sorted particle's `(cx, cy, cz)` in `sorted_cell` (`scell`) to eliminate per-thread binary search, per-axis interior-cell zero-`min_img` fast path (`nx/ny/nz >= 5 && 0 < c < n - 1`), native `metal::fast::rsqrt`, and occupancy-tuned `t128` (`N <= 131072`) / `t64` (`N > 131072`) force dispatches sustaining `191–213 Mpart/s`.
- **Callback-free `MTLSharedEvent` scratch pooling:** Composable `bm_gpu_nbody_*_encode` APIs borrow from a per-slot `MTLSharedEvent` scratch pool (`encodeSignalEvent:` at command-buffer tail, recycled only once `doneEvent.signaledValue >= doneSig`) with zero completion handlers (`0` TSan races) and mandatory `cb.status == MTLCommandBufferStatusError` verification after every spin wait.

### Whole-Machine Unified-Memory Engine (`BM_NBODY_HETERO`)
- **Strict 128-byte cache-line disjointness:** Every `BM_NBODY_HETERO` output split over `MTLStorageModeShared` computes `cacheline_step = 128 / gcd(item_bytes & 127, 128)` (`8` particles for 16-byte `bm_nbody_vec4f`, `32` floats for `float`) and clamps GPU target counts inside aligned `[min_g, max_g]`, guaranteeing GPU and CPU writes never share an Apple Silicon 128-byte cache line even under extreme pinned splits (`0.01` / `0.99`).
- **Pipelined two-command-buffer LJ concurrency:** On macOS 27.2, a mid-command-buffer `encodeSignalEvent:` does not wake the host until the entire command buffer finishes. Splitting `BM_NBODY_HETERO` LJ into two back-to-back command buffers on the same `MTLCommandQueue` (`cb1`: GPU cell-list build + signal `sig1`; `cb2`: GPU Z-slab force evaluation + signal `sig2`) achieves zero GPU bubble while waking the 10-core NEON CPU immediately on `cb1` completion to process its disjoint Z-cell slab `[gz, nz)` in parallel with `cb2`.
- **Cold-DVFS-safe adaptive split calibration:** When `pinned_split <= 0`, calls `0..5` run `cal_wait` (`[cb waitUntilCompleted]`), skipping idle-DVFS calls `0..1` before recording steady-state `gpu_rate` / `cpu_rate` EMA (`0.5` weight, `1.35x` P-state snap, `0.02` hysteresis). On steady-state calls where the GPU finishes ahead of the CPU (`t_wake <= t_cpu1 + 5 us`), the tracker nudges `gpu_frac` upward by `+0.025` so a cold-start split never stalls on the CPU.

---

## 2. Hardware Shootouts (M4 Pro `Mac16,7`)

Effective direct N-Body FLOPs use the standard `20 * N^2` pairwise convention (`3` sub, `3` mul, `3` add, `1` softening add, `1` `rsqrt`, `2` mul for `r^-3`, `1` mass scale, `3` mul, `3` acc add).

### Shootout 1: GPU Direct `rsqrt` Accuracy & Tile / Register-Blocking / `simd_broadcast` Split-J

Measured under `MTLMathModeSafe` on M4 Pro's 20-core G16 GPU. First, `rsqrt` precision (`rel_l2` at `N = 4096` vs pure double) and throughput (`N = 32768`, `t64_r4`):

| `rsqrt` Variant | `rel_l2` vs Pure Double (`N = 4096`) | `N = 32768` Time | Effective Throughput | Verdict |
|---|---:|---:|---:|---|
| **`metal::fast::rsqrt` (native G16 SFU)** | **`9.418e-7`** | **`5.596 ms`** | **`3.84 TF/s`** | **Selected (`~23`-bit native accuracy, `1.58x` vs `precise`)** |
| `metal::fast::rsqrt` + 1 Newton-Raphson | `9.433e-7` | `6.741 ms` | `3.19 TF/s` | `-17%` slower, identical accuracy |
| `metal::precise::rsqrt` | `9.424e-7` | `8.832 ms` | `2.43 TF/s` | `-37%` slower, identical accuracy |

Second, tile size, register blocking (`r1`/`r2`/`r3`/`r4`), and barrier-free `simd_broadcast` split-J (`sj2`/`sj4`) across `N = 4096..65536` (`metal::fast::rsqrt`):

| `N` | `t64_r4` (`4` tgt/thr) | `t64_r1` (`1` tgt/thr) | `t64_r2` (`1 KiB` TG) | `t128_r2` (`2 KiB` TG) | `sj4_t32_r2` (`simd_broadcast`) | Shipped Policy |
|---:|---:|---:|---:|---:|---:|---|
| `4096` | `687.0 us` | — | `232.9 us` | — | **`167.5 us` (`2.00 TF/s`)** | **`sj4_t32_r2` (`N <= 20480`)** |
| `8192` | `1201.0 us` | — | `661.5 us` | — | **`389.5 us` (`3.45 TF/s`)** | **`sj4_t32_r2` (`N <= 20480`)** |
| `16384` | `1906.1 us` (`2.82 TF`) | `1468.5 us` | `1371.3 us` (`3.92 TF`) | — | **`1195.8 us` (`4.49 TF/s`)** | **`sj4_t32_r2` (`N <= 20480`)** |
| `32768` | `5596.0 us` (`3.84 TF`) | `5709.5 us` (`3.76 TF`) | **`4735.1 us` (`4.54 TF/s`)** | — | `5169.5 us` (`t32_r2_simd`) | **`t64_r2` (`20480 < N <= 49152`)** |
| `65536` | — | — | `19.105 ms` (`4.50 TF`) | **`18.810 ms` (`4.57 TF/s`)** | — | **`t128_r2` (`N > 49152`)** |

`r4` register blocking spilled registers on G16 (`2.82–3.84 TF/s`), whereas `r2` kept every threadgroup at peak occupancy (`4.54–4.57 TF/s`), and `sj4_t32_r2` filled all 20 GPU cores at `N = 4096..16384` without threadgroup barriers.

### Shootout 2: 10-Core Normal-Mode NEON CPU Direct Microkernels (`FP64` & `FP32`, `N = 8192`)

| Precision | Microkernel Variant | Live Vector Regs | `N = 8192` Time (10 P-cores) | Effective Throughput | Gain vs Baseline |
|---|---|---:|---:|---:|---:|
| `FP64` | `j`-vec `4x2` `vrsqrteq_f64 + 3 NR` | `29` (spills) | `5,984 us` | `224.2 GF/s` | `1.00x` |
| `FP64` | `i`-vec `3x2` `vrsqrteq_f64 + 3 NR` | `24` | `5,639 us` | `238.0 GF/s` | `1.06x` |
| `FP64` | `i`-vec `3x2` `vsqrtq_f64 + vdivq_f64` | `24` | `5,541 us` | `242.2 GF/s` | `1.08x` |
| `FP64` | `i`-vec `4x2` `vsqrtq_f64 + vdivq_f64` | `30` | `5,205 us` | `257.8 GF/s` | `1.15x` |
| `FP64` | `i`-vec `2x2` `vsqrtq_f64 + vdivq_f64` (`u2` element-bcast) | `21` | `4,875 us` | `275.3 GF/s` | `1.23x` |
| **`FP64`** | **`i`-vec `2x2` `vsqrtq_f64 + vdivq_f64` (scalar `vdupq`)** | **`17` (zero spills)** | **`3,536 us`** | **`379.6 GF/s`** | **`1.69x` (shipped)** |
| `FP32` | `i`-vec `1x4` `u2` `vsqrtq_f32 + vdivq_f32` | `13` | `3,240 us` | `414.3 GF/s` | `0.75x` |
| `FP32` | `i`-vec `2x4` `vsqrtq_f32 + vdivq_f32` | `18` | `3,023 us` | `444.0 GF/s` | `0.80x` |
| `FP32` | `i`-vec `3x4` `vrsqrteq_f32 + 2 NR` | `23` | `2,422 us` | `554.2 GF/s` | `1.00x` |
| `FP32` | `i`-vec `3x4` `vrsqrteq_f32 + 1 NR` | `23` | `1,980 us` | `678.0 GF/s` | `1.22x` |
| **`FP32`** | **`i`-vec `3x4` `vsqrtq_f32 + vdivq_f32`** | **`23` (zero spills)** | **`1,626 us`** | **`825.6 GF/s`** | **`1.49x` (shipped, IEEE-exact)** |

Apple M4's pipelined `fsqrt` + `fdiv` FP pipes beat multi-step `vrsqrteq` Newton-Raphson chains in both latency and register pressure while delivering IEEE-exact results (`rel_l2 = 1.99e-16` in `FP64`).

### Shootout 3: GPU Periodic 3D Lennard-Jones 12-6 Cell-List Kernel (`rho = 0.80`, `r_c = 2.5 sigma`)

| Variant | `N = 65536` (`17^3` cells) | `N = 262144` (`27^3` cells) | Key Change |
|---|---:|---:|---|
| `bsearch + nr1 + t256` | `1,711.8 us` (`38.3 Mp/s`) | `1,849.6 us` (`141.7 Mp/s`) | Initial binary-search cell lookup + 1-NR `rsqrt` |
| `scell + nr1 + t256` | `597.1 us` (`109.8 Mp/s`) | `1,514.6 us` (`173.1 Mp/s`) | Direct `sorted_cell[i]` lookup (zero binary search) |
| `scell + fast::rsqrt + t256` | `580.4 us` (`112.9 Mp/s`) | `1,410.1 us` (`185.9 Mp/s`) | Native G16 SFU `fast::rsqrt` (`rel_l2 <= 5.3e-6`) |
| `scell + fast::rsqrt + t128` | **`560.2 us` (`117.0 Mp/s`)** | `1,260.9 us` (`207.9 Mp/s`) | Higher threadgroup occupancy (`N <= 131072`) |
| `scell + fast::rsqrt + t64` | `631.5 us` (`103.8 Mp/s`) | **`1,232.0 us` (`212.8 Mp/s`)** | Peak occupancy for large grids (`N > 131072`, `1.50x` vs V1) |

Adding the per-axis interior-cell zero-`min_img` fast path and pipelined two-CB `BM_NBODY_HETERO` dispatch pushed `gpu.nbody.lj.f32 65536` to `511.8 us` (`128.1 Mp/s`) and `nbody.hetero.lj.f32 524288` to `2.512 ms` (`208.7 Mp/s`).

---

## 3. Head-to-Head `bm vs` Benchmarks vs Apple `MPSGraph` & `Accelerate`

All 6 cases pre-build every Apple `MPSGraph` executable (`L1`, `L0`, `exL1`, `exL0`, plus `.ev` shared-event spin-wait) and 10-core `Accelerate` (`vForce` `vvrsqrt`/`vvrsqrtf` + `vDSP`) plan strictly outside timing, race every valid Apple candidate per sweep, and verify 100% of particles against pure-`double` references (`bound=acc_f32` / `bound=acc_f64`). Pooled medians across `--reps 12 --sweeps 5 --cold`:

### All 6 Default Cases (`24/24` Hot Wins, `24/24` Cold Wins, `24/24 check=pass`)

| Case | Size | Apple Fastest Base | Hot Base | Hot Ours | **Hot Ratio** (`5-sweep range`) | **Cold Ratio** | Ours Rate | Ours `rel_l2` | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `gpu.nbody.direct.f32` | `4096` | `mpsg.mm.*.ev` | `904.8 us` | `199.8 us` | **`4.528x`** (`4.51–4.80x`) | **`4.421x`** | `1.68 TF/s` | `2.54e-7` | `pass` |
| `gpu.nbody.direct.f32` | `8192` | `mpsg.mm.exL0*` | `3.383 ms` | `403.6 us` | **`8.381x`** (`8.31–9.03x`) | **`8.009x`** | `3.33 TF/s` | `3.42e-7` | `pass` |
| `gpu.nbody.direct.f32` | `16384` | `mpsg.mm.exL*.ev` | `13.234 ms` | `1.283 ms` | **`10.318x`** (`9.41–10.35x`) | **`10.144x`** | `4.19 TF/s` | `4.81e-7` | `pass` |
| `gpu.nbody.direct.f32` | `32768` | `mpsg.mm.*L1.ev` | `54.373 ms` | `5.315 ms` | **`10.230x`** (`9.37–10.24x`) | **`10.208x`** | `4.04 TF/s` | `2.63e-6` | `pass` |
| `nbody.hetero.direct.f32` | `8192` | `mpsg.mm.*` | `3.572 ms` | `375.2 us` | **`9.522x`** (`8.55–9.70x`) | **`9.241x`** | `3.58 TF/s` | `5.18e-7` | `pass` |
| `nbody.hetero.direct.f32` | `16384` | `mpsg.mm.ex*` | `13.331 ms` | `1.205 ms` | **`11.061x`** (`10.93–11.21x`) | **`11.022x`** | `4.46 TF/s` | `7.40e-7` | `pass` |
| `nbody.hetero.direct.f32` | `32768` | `mpsg.mm.*L1*` | `54.276 ms` | `4.937 ms` | **`10.995x`** (`10.81–10.99x`) | **`10.990x`** | `4.35 TF/s` | `2.63e-6` | `pass` |
| `nbody.hetero.direct.f32` | `65536` | `mpsg.mm.exL0.ev` | `227.329 ms` | `17.650 ms` | **`12.880x`** (`12.85–13.39x`) | **`12.868x`** | `4.87 TF/s` | `3.75e-6` | `pass` |
| `cpu.nbody.direct.f64` | `1024` | `vforce.b512/1024` | `226.2 us` | `62.7 us` | **`3.607x`** (`3.07–3.64x`) | **`2.898x`** | `334 GF/s` | `1.99e-16` | `pass` |
| `cpu.nbody.direct.f64` | `2048` | `vforce.b256/512` | `819.3 us` | `238.2 us` | **`3.439x`** (`3.43–3.57x`) | **`3.236x`** | `352 GF/s` | `2.06e-16` | `pass` |
| `cpu.nbody.direct.f64` | `4096` | `vforce.b512` | `3.677 ms` | `939.6 us` | **`3.913x`** (`3.72–3.94x`) | **`3.856x`** | `357 GF/s` | `1.96e-16` | `pass` |
| `cpu.nbody.direct.f64` | `8192` | `vforce.b512` | `16.327 ms` | `3.946 ms` | **`4.138x`** (`3.90–4.21x`) | **`4.129x`** | `340 GF/s` | `1.99e-16` | `pass` |
| `gpu.nbody.verlet.f32` | `4096x10` | `mpsg.verlet.ex*.ev` | `8.297 ms` | `1.071 ms` | **`7.747x`** (`7.69–7.78x`) | **`7.515x`** | `3.13 TF/s` | `6.23e-8` | `pass` |
| `gpu.nbody.verlet.f32` | `8192x10` | `mpsg.verlet.*.ev` | `29.534 ms` | `3.297 ms` | **`8.957x`** (`8.90–9.12x`) | **`8.891x`** | `4.07 TF/s` | `6.34e-8` | `pass` |
| `gpu.nbody.verlet.f32` | `16384x4` | `mpsg.verlet.*.ev` | `50.092 ms` | `4.884 ms` | **`10.256x`** (`10.20–10.30x`) | **`10.212x`** | `4.40 TF/s` | `4.77e-8` | `pass` |
| `gpu.nbody.verlet.f32` | `16384x8` | `mpsg.verlet.*L1.ev` | `100.281 ms` | `9.678 ms` | **`10.362x`** (`10.25–10.41x`) | **`10.293x`** | `4.44 TF/s` | `6.03e-8` | `pass` |
| `gpu.nbody.lj.f32` | `16384` | `accel.lj.10c` | `3.098 ms` | `512.1 us` | **`6.049x`** (`5.86–8.43x`) | **`10.827x`** | `32.0 Mp/s` | `1.75e-6` | `pass` |
| `gpu.nbody.lj.f32` | `65536` | `accel.lj.10c` | `10.414 ms` | `511.8 us` | **`20.350x`** (`20.22–20.56x`) | **`12.657x`** | `128.1 Mp/s` | `2.63e-6` | `pass` |
| `gpu.nbody.lj.f32` | `131072` | `accel.lj.10c` | `19.235 ms` | `825.8 us` | **`23.293x`** (`23.13–31.35x`) | **`15.224x`** | `158.7 Mp/s` | `2.60e-6` | `pass` |
| `gpu.nbody.lj.f32` | `262144` | `accel.lj.10c` | `36.861 ms` | `1.371 ms` | **`26.879x`** (`26.56–50.68x`) | **`26.316x`** | `191.2 Mp/s` | `5.27e-6` | `pass` |
| `nbody.hetero.lj.f32` | `65536` | `accel.lj.10c` | `10.391 ms` | `711.6 us` | **`14.603x`** (`14.06–16.35x`) | **`5.976x`** | `92.1 Mp/s` | `2.63e-6` | `pass` |
| `nbody.hetero.lj.f32` | `131072` | `accel.lj.10c` | `19.272 ms` | `1.073 ms` | **`17.953x`** (`17.82–32.99x`) | **`14.901x`** | `122.1 Mp/s` | `2.60e-6` | `pass` |
| `nbody.hetero.lj.f32` | `262144` | `accel.lj.10c` | `36.436 ms` | `1.377 ms` | **`26.456x`** (`25.89–52.16x`) | **`19.042x`** | `190.3 Mp/s` | `5.27e-6` | `pass` |
| `nbody.hetero.lj.f32` | `524288` | `accel.lj.10c` | `75.420 ms` | `2.512 ms` | **`30.024x`** (`29.68–42.70x`) | **`27.104x`** | `208.7 Mp/s` | `3.68e-6` | `pass` |

Notes on Apple baselines and whole-machine scaling:
- **Whole-machine direct scaling:** `nbody.hetero.direct.f32` beats pure GPU at every overlapping size (`375.2 us` vs `403.6 us` at `8192`; `1.205 ms` vs `1.283 ms` at `16384`; `4.937 ms` vs `5.315 ms` at `32768`, `+7.7%`; and `17.650 ms` = `4.87 TF/s` vs `18.810 ms` pure GPU at `65536`, `+6.6%`).
- **LJ `MPSGraph` trials:** Apple's `MPSGraph` cell-list LJ baseline (`mpsg.lj`) ran `14.2 ms` (`16K`), `68.7 ms` (`65K`), `130.8 ms` (`131K`), `274–278 ms` (`262K`, `~200x` slower than ours), and `546–554 ms` (`524K`, `~217x` slower than ours), so the harness selected 10-core `Accelerate` (`accel.lj.10c`) as Apple's strongest verified LJ opponent.
- **Verifier corruption probes (`12/12` exit `1`):** Every one of the 6 cases fails verification with exit code `1` on both `--corrupt ours` and `--corrupt base`.

---

## 4. 20-Shape Random Survey (`seed = 103`)

Twenty deterministic non-power-of-two and prime particle counts drawn with `random.Random(103)` across all 6 `bm vs` cases (`--reps 5 --sweeps 1`, 100%-particle pure-`double` verification on both sides).

**Summary:** **`20/20 check=pass`**, **`20/20` wins**, **geomean = `9.455x`**, **median = `9.657x`**, **min = `3.535x`**, **max = `29.936x`**.

| # | Case | Size | Apple Fastest Base | Base (`us`) | Ours (`us`) | **Ratio** | Ours `rel_l2` | Check |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `gpu.nbody.direct.f32` | `5003` | `mpsg.mm.L1.ev` | `1,603.2` | `311.8` | **`5.141x`** | `2.69e-7` | `pass` |
| 2 | `gpu.nbody.direct.f32` | `7919` | `mpsg.mm.exL0.ev` | `3,116.5` | `392.7` | **`7.936x`** | `3.40e-7` | `pass` |
| 3 | `gpu.nbody.direct.f32` | `12289` | `mpsg.mm.exL0.ev` | `7,475.8` | `792.9` | **`9.429x`** | `4.07e-7` | `pass` |
| 4 | `gpu.nbody.direct.f32` | `24571` | `mpsg.mm.exL1.ev` | `31,302.3` | `3,166.4` | **`9.886x`** | `2.30e-6` | `pass` |
| 5 | `nbody.hetero.direct.f32` | `12007` | `mpsg.mm.exL0.ev` | `7,245.4` | `699.8` | **`10.354x`** | `6.45e-7` | `pass` |
| 6 | `nbody.hetero.direct.f32` | `22229` | `mpsg.mm.exL1.ev` | `25,814.6` | `2,415.0` | **`10.689x`** | `2.17e-6` | `pass` |
| 7 | `nbody.hetero.direct.f32` | `30011` | `mpsg.mm.exL1.ev` | `46,107.8` | `4,194.6` | **`10.992x`** | `2.53e-6` | `pass` |
| 8 | `nbody.hetero.direct.f32` | `40009` | `mpsg.mm.exL0.ev` | `87,347.5` | `7,434.5` | **`11.749x`** | `2.94e-6` | `pass` |
| 9 | `cpu.nbody.direct.f64` | `1543` | `vforce.b1024` | `482.0` | `136.3` | **`3.535x`** | `2.06e-16` | `pass` |
| 10 | `cpu.nbody.direct.f64` | `2053` | `vforce.b512` | `839.5` | `237.3` | **`3.538x`** | `1.99e-16` | `pass` |
| 11 | `cpu.nbody.direct.f64` | `5003` | `vforce.b512` | `5,552.5` | `1,388.3` | **`4.000x`** | `1.98e-16` | `pass` |
| 12 | `gpu.nbody.verlet.f32` | `2053x9` | `mpsg.verlet.exL0` | `2,253.0` | `460.3` | **`4.894x`** | `6.12e-8` | `pass` |
| 13 | `gpu.nbody.verlet.f32` | `5003x6` | `mpsg.verlet.L1.ev` | `5,787.8` | `865.8` | **`6.685x`** | `5.39e-8` | `pass` |
| 14 | `gpu.nbody.verlet.f32` | `10007x3` | `mpsg.verlet.exL1.ev` | `13,720.5` | `1,495.5` | **`9.175x`** | `4.17e-8` | `pass` |
| 15 | `gpu.nbody.lj.f32` | `20011` | `accel.lj.10c` | `3,620.1` | `405.3` | **`8.932x`** | `1.63e-6` | `pass` |
| 16 | `gpu.nbody.lj.f32` | `90001` | `accel.lj.10c` | `13,388.3` | `850.3` | **`15.746x`** | `2.84e-6` | `pass` |
| 17 | `gpu.nbody.lj.f32` | `180001` | `accel.lj.10c` | `25,942.7` | `1,000.4` | **`25.933x`** | `2.38e-6` | `pass` |
| 18 | `nbody.hetero.lj.f32` | `98317` | `accel.lj.10c` | `15,392.9` | `958.5` | **`16.060x`** | `2.54e-6` | `pass` |
| 19 | `nbody.hetero.lj.f32` | `240007` | `accel.lj.10c` | `36,231.0` | `1,591.0` | **`22.773x`** | `4.40e-6` | `pass` |
| 20 | `nbody.hetero.lj.f32` | `350003` | `accel.lj.10c` | `51,663.4` | `1,725.8` | **`29.936x`** | `3.99e-6` | `pass` |

---

## 5. 30-Second Sustained Thermal Holds

Two continuous whole-machine (`BM_NBODY_HETERO`, 20-core G16 GPU + 10 P-core NEON) workloads executed back-to-back for 30 seconds each on M4 Pro (`Mac16,7`), reporting `5`-second mean-rate bins and `end / start` retention:

| Hold | Workload | Total Calls (`30.00 s`) | `0–5 s` | `5–10 s` | `10–15 s` | `15–20 s` | `20–25 s` | `25–30 s` | 30 s Mean | Retention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hold A | `nbody.hetero.direct.f32` `N = 32768` | `6,057` | `4.33 TF/s` | `4.34 TF/s` | `4.33 TF/s` | `4.33 TF/s` | `4.34 TF/s` | `4.34 TF/s` | **`4.34 TF/s`** | **`100.2%`** |
| Hold B | `nbody.hetero.lj.f32` `N = 262144` | `22,207` | `193.7 Mp/s` | `194.3 Mp/s` | `193.8 Mp/s` | `194.5 Mp/s` | `193.4 Mp/s` | `194.5 Mp/s` | **`194.0 Mp/s`** | **`100.5%`** |
