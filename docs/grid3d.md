# Whole-Machine Baremetal 3D Volumetric Compute (`grid3d`)

Baremetal 3D volumetric compute engine for Apple Silicon (`Mac16,7` / M4 Pro: 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming references). The shared library (`libbaremetal.dylib`) is 100% free of Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `BLAS`, `LAPACK`), compiles shaders at runtime under strict `MTLMathModeSafe`, runs pure normal-mode ARM64 NEON on the CPU (`0` SVE outside streaming mode), and verifies outputs against 100%-element pure-`double` references (`bound=acc_f32`).

---

## 1. Public C11 API & Engine Architecture

Header: `include/baremetal/grid3d.h` (included from `include/baremetal/baremetal.h`; compiles cleanly with `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` without Objective-C or Metal headers).

### Supported Operations, Layouts, & Contracts

| Component | Support |
|---|---|
| 3D Power-of-Two FFT | C2C (`[Dz, Dy, Dx]` `bm_cfloat`, in-place supported), R2C (`[Dz, Dy, Dx]` `float` -> `[Dz, Dy, Dx/2 + 1]` `bm_cfloat`), and C2R (`[Dz, Dy, Dx/2 + 1]` -> `[Dz, Dy, Dx]`), arbitrary power-of-2 dimensions in `[2, 512]`, forward/inverse, optional `1 / (Dz * Dy * Dx)` scaling |
| 3D Stencils | 7-point star and general 27-point `3x3x3` stencils (`float32` on CPU/GPU/HETERO, `float64` on CPU) with `BM_GRID3D_BC_ZERO` (Dirichlet), `BM_GRID3D_BC_CLAMP` (Neumann zero-gradient), and `BM_GRID3D_BC_PERIODIC` (toroidal wrap) |
| Multi-Step PDE FDTD | 3D Heat Diffusion (`u^{t+1} = u^t + alpha * lap7(u^t)`) and 3D 2nd-Order Acoustic Wave FDTD (`u^{t+1} = (2 u^t - (1 - g) u^{t-1} + c^2 lap(u^t)) / (1 + g)`) supporting 2nd-order 7-pt, 4th-order 13-pt, and 8th-order 25-pt star stencils plus optional uniform damping or quadratic boundary sponge/PML |
| 3D Volumetric Filtering & Conv | Separable `[C, Dz, Dy, Dx]` filtering (odd radii `0..7` per axis) and depthwise 3D convolution `[B, C, Dz, Dy, Dx]` (`3x3x3` and `5x5x5` kernels, optional per-channel bias, `NONE` / `ReLU` / `SiLU` activation) |
| Execution Modes | `BM_GRID3D_AUTO`, `BM_GRID3D_GPU`, `BM_GRID3D_CPU`, `BM_GRID3D_HETERO`, plus zero-wait composable single-command-buffer `bm_gpu_grid3d_*_encode` APIs with 4-byte-aligned byte offsets |
| Private Buffers | `MTLStorageModePrivate` strictly rejected (`BM_ERR_ARG`) on every active buffer slot under `BM_GRID3D_CPU` and `BM_GRID3D_HETERO`; fully supported under `BM_GRID3D_GPU`, `BM_GRID3D_AUTO` (routes automatically to GPU), and all `_encode` encoders |

### 10-Core Normal-Mode NEON CPU Engine (`src/cpu_grid3d.c`)
- **Pure normal-mode NEON:** Zero streaming SVE instructions (`tests/check_streaming.sh` verifies `0` SVE outside streaming mode). Parallelized across the 10 P-cores via `bm_sme_pool_run` (falling back cleanly to single-thread on tiny volumes).
- **3D FFT (`bm_cpu_grid3d_fft_{c2c,r2c,c2r}`):** Cache-blocked Stockham radix-4/2 X-pencils, 4-wide NEON SIMD-vectorized strided Y- and Z-pencils, and half-length `Dx/2` complex packing/unpacking for R2C/C2R.
- **Stencils, PDE FDTD, & 3D Conv:** 4-wide `float32x4_t` (and 2-wide `float64x2_t` for FP64 stencils) interior vector loops with boundary-condition peel logic and hidden `zrange`/`x_cols` entry points shared directly by `BM_GRID3D_HETERO`.
- **Bounded scratch cleanup:** 4-slot mutex-protected CPU scratch cache capped at `32 MiB` per slot, released at library unload via `__attribute__((destructor))`.

### Metal GPU Engine (`src/gpu_grid3d.m`, `MTLMathModeSafe`)
- **Runtime shader compilation & lifecycle hygiene:** Compiles 3D FFT (`FFT_INV = 0, 1`) and volumetric stencil/PDE/conv libraries under strict `MTLMathModeSafe` into a per-device cached `grid3d_gpu_cache`. Partial pipeline creation failure calls `clear_grid3d_cache()` to release all ARC handles cleanly. Every dispatch validates or clamps threadgroup size against `pso.maxTotalThreadsPerThreadgroup`.
- **Tiled 3D FFT kernels:** Device-memory twiddle LUTs (L1D banked, never constant-buffer broadcast), XOR-swizzled (`swz16`) zero-bank-conflict threadgroup transposes, fused 2-pass `64x64` XY shared-memory slab (`fft3d_xy_slab_64`), 1-barrier `r16 x r8` `128`-point row/pencil kernels, 128-byte cacheline-aligned `B=16` `256`-point pencils, and volume-adaptive L2 (`4 MiB`) / SLC (`16 MiB`) Z-slab chunking.
- **2.5D Register-Queue Z-Streaming Stencils & Depthwise Conv3D:**
  - `stencil7_zstream_f4` (when `dx % 4 == 0` and 16-byte aligned): zero threadgroup memory, zero barriers, `32x8` threads reading 2 rows of `float4` (`128x16` XY tile) and streaming through Z in registers (`prev`, `curr`, `next`), reading every voxel from DRAM once (`8 B/voxel` ideal).
  - `stencil27_zstream_f4` and `dw_conv3d_k3_f4` (when `dx >= 128`, `dx % 4 == 0`, 16-byte aligned): zero threadgroup memory, zero barriers, `float4` 3-plane Z-accumulator (`acc_prev`, `acc_curr`, `acc_next`) that loads each XY plane once, computes 3x3 XY contractions via `simd_shuffle_up`/`simd_shuffle_down`, and accumulates directly into three Z output planes simultaneously.
  - General fallback kernels (`stencil7_zstream`, `stencil27_zstream`, `dw_conv3d_k3`, `dw_conv3d_k5`) use 32x16 / 32x8 threadgroup halo rings to support arbitrary odd, prime, or unaligned grids and all three boundary conditions.
- **SLC-Adaptive Multi-Step Wave & Heat FDTD:** `wave_tb4_zero` packs an exact `16 KiB` (`sm[32][32]`) 4-plane ring buffer (`24x24` interior, `4`-voxel XY halo, `simd_shuffle` X neighbors) to advance `4` wave time-steps per DRAM pass on out-of-SLC grids (`> 16 MiB/grid`). On SLC-resident grids (`<= 16 MiB/grid`, `BC_ZERO`, undamped, `dx % 4 == 0`), `wave_want_tb4` dispatches the zero-SMEM `float4` single-step kernel (`wave_step1_o2_f4`) to avoid the `1.78x` XY halo tax.
- **Callback-free `MTLSharedEvent` scratch pooling:** Composable `bm_gpu_grid3d_*_encode` calls borrow from a per-slot `MTLSharedEvent` scratch pool (`encodeSignalEvent:` at command-buffer tail, recycled only once `doneEvent.signaledValue >= doneSig`) with zero completion callbacks (`0` TSan races).

### Whole-Machine Unified-Memory Engine (`BM_GRID3D_HETERO`)
- **Zero-copy disjoint writes:** Splits Z-slabs `[0, gz)` on the 20-core G16 GPU and `[gz, Dz)` on the 10 P-cores (plus X-columns `[0, gx)` / `[gx, Hx)` on the 3D FFT Z-pass), with exact read-only boundary halo overlap and disjoint output ranges.
- **Adaptive host-completion-time calibration (`cal_wait`):** Calls `0..3` (when `user_split_frac <= 0`) wait with `[cb waitUntilCompleted]` so adaptive split balancing reads valid `GPUStartTime` / `GPUEndTime` timestamps; steady-state calls spin on `MTLSharedEvent` (`60 s` safety timeout), tracking GPU/CPU rates with `0.5` EMA weight, `1.35x` P-state snap, `0.02` hysteresis, and `[0.30, 0.96]` split clamping.

---

## 2. Volumetric Roofline Model

On M4 Pro (`229 GB/s` 10-thread CPU / `247 GB/s` GPU streaming references, `24 MiB` SLC), volumetric kernels are memory-bandwidth bound unless multi-step temporal blocking raises arithmetic intensity:

| Operation | Ideal Bytes / Voxel | Naive DRAM Passes | Baremetal Passes | Achieved Throughput |
|---|---:|---:|---:|---:|
| 3D C2C FFT (`256^3`) | `16 B` (`8 B` read + `8 B` write) | `6` (3 axes unchunked) | `2` (`64^2` fused XY) / `3` L2/SLC-chunked | **`86.0 GB/s`** (`1.19x` Apple `MPSGraph`) |
| 7-Point Stencil (`GPU`) | `8 B` (`4 B` read + `4 B` write) | `7` reads + `1` write | **`1` read + `1` write** (2.5D Z-stream) | **`190–204 GB/s`** (`1.90x–2.12x` Apple) |
| 7-Point Stencil (`HETERO`) | `8 B` (`4 B` read + `4 B` write) | `7` reads + `1` write | **Whole-machine GPU + 10-core NEON** | **`209–216 GB/s`** (`1.81x–2.37x` Apple) |
| 27-Point Stencil (`GPU`) | `8 B` (`4 B` read + `4 B` write) | `27` reads + `1` write | **`1` read + `1` write** (`float4` Z-acc) | **`182–206 GB/s`** (`5.83x–6.86x` `vDSP`, `147x–166x` `MPSGraph`) |
| Acoustic Wave FDTD (`8` steps) | `16 B` (`2` grids read + `2` written) | `8` step passes (`256 B`) | **`2` `TB=4` passes** (`64 B` out-of-SLC) | **`2.01x–2.39x`** `MPSGraph` shift (`121x–128x` `conv3d`) |
| Depthwise Conv3D `3x3x3` (`GPU`) | `8 B` + `112 B/ch` weights | `27` reads + `1` write | **`1` read + `1` write** (`float4` Z-acc) | **`140–158 GB/s`** (`5.17x–11.67x` `vDSP`, `114x–128x` `MPSGraph`) |

---

## 3. Hardware Shootouts (M4 Pro `Mac16,7`)

### Shootout 1: 3D FFT Pencil Layout & L2/SLC Slab Chunk Budget

Replacing 2-barrier `128`-point FFTs with 1-barrier `r16 x r8` kernels (`fft3d_{row,pencil}_128`) and aligning `256`-point pencils to `B=16` (`128 B` cacheline coalescing) eliminated bank conflicts and cut `128^3` from `521 us` to `446 us` and `64x128x256` from `514 us` to `451 us`. On `64^3`, the fused 2-pass `fft3d_xy_slab_64` saved one full DRAM pass vs 3-pass `row_64 + pencil_64 + pencil_64` (`214.3 us` `1.18x` vs `210.7 us` `1.02x` in isolated trial; `153.0 us` pooled warm).

Slab chunking budget shootout across L2 (`4 MiB`), SLC (`16 MiB`), and unchunked (`128 MiB`):

| Volume | `4 MiB` L2 Chunk | `16 MiB` SLC Chunk | `128 MiB` Unchunked | Selected Policy |
|---|---:|---:|---:|---|
| `128x128x128` (`16 MiB`) | **`445.7 us`** (`75.3 GB/s`) | `482.5 us` | `482.1 us` | **`4 MiB` (`total <= 32 MiB`)** |
| `64x128x256` (`16 MiB`) | **`451.4 us`** (`74.3 GB/s`) | `473.8 us` | `474.1 us` | **`4 MiB` (`total <= 32 MiB`)** |
| `256x256x256` (`128 MiB`) | `3,205 us` (`83.8 GB/s`) | **`3,065 us`** (`87.6 GB/s`) | `3,647 us` (`73.6 GB/s`) | **`16 MiB` (`total > 32 MiB`, `1.19x` vs unchunked)** |

### Shootout 2: 7-Point Stencil SMEM vs Zero-SMEM `float4` vs Whole-Machine `HETERO`

| Shape | V1 SMEM `32x8` (2 barriers) | V2 Zero-SMEM `float4` 2-Row GPU | **V3 Whole-Machine `HETERO`** | V2 vs V1 | `HETERO` vs GPU |
|---|---:|---:|---:|---:|---:|
| `128x128x128` | `199.0 us` (`84.3 GB/s`) | **`131.3 us`** (`127.8 GB/s`) | — | **`1.52x`** | — |
| `256x256x256` | `1,037.0 us` (`129.4 GB/s`) | `707.9 us` (`189.6 GB/s`) | **`621.6 us`** (`215.9 GB/s`) | **`1.46x`** | **`+13.9%`** |
| `128x256x512` | `1,004.0 us` (`133.7 GB/s`) | `701.2 us` (`191.4 GB/s`) | **`620.7 us`** (`216.2 GB/s`) | **`1.43x`** | **`+13.0%`** |
| `384x384x384` | `3,330.0 us` (`136.0 GB/s`) | `2,222.0 us` (`203.9 GB/s`) | **`2,134.1 us`** (`212.3 GB/s`) | **`1.50x`** | **`+4.1%`** |

### Shootout 3: 27-Point Stencil & `3x3x3` Depthwise Conv3D SMEM Ring vs `float4` Z-Accumulator

| Case & Shape | V1 SMEM `32x8` Ring | V2 Zero-Div `32x16` Ring | **V3 `float4` Z-Accumulator (`dx >= 128`)** | Speedup (Shipped vs V1) |
|---|---:|---:|---:|---:|
| `stencil27` `256x256x256` | `946.0 us` (`141.9 GB/s`) | `892.0 us` (`150.5 GB/s`) | **`738.9 us`** (`181.6 GB/s`) | **`1.28x`** |
| `stencil27` `384x384x384` | `3,012.0 us` (`150.4 GB/s`) | `2,870.0 us` (`157.8 GB/s`) | **`2,201.9 us`** (`205.7 GB/s`) | **`1.37x`** |
| `dwconv3d` `16x64x64x64` | `482.0 us` (`69.6 GB/s`) | **`438.0 us`** (`76.6 GB/s`, `dx < 128`) | `510.0 us` (half-SIMD) | **`1.10x`** (keeps V2 for `dx < 128`) |
| `dwconv3d` `32x64x64x64` | `881.0 us` (`76.2 GB/s`) | **`779.0 us`** (`86.1 GB/s`, `dx < 128`) | `925.0 us` (half-SIMD) | **`1.13x`** (keeps V2 for `dx < 128`) |
| `dwconv3d` `16x128x128x128` | `3,086.0 us` (`87.0 GB/s`) | `2,840.0 us` (`94.5 GB/s`) | **`1,915.4 us`** (`140.2 GB/s`) | **`1.61x`** |
| `dwconv3d` `8x128x256x256` | `5,699.0 us` (`94.2 GB/s`) | `5,290.0 us` (`101.5 GB/s`) | **`3,402.1 us`** (`157.8 GB/s`) | **`1.68x`** |

Gating `f4` on `dx >= 128` guarantees 100% SIMD width utilization (`32` threads x `float4` = `128` elements), while `dx < 128` keeps the zero-division `32x16` SMEM ring.

### Shootout 4: Multi-Step Acoustic Wave FDTD Temporal Blocking (`TB=1` vs `TB=2` vs `TB=4`)

Initial generic `wave_tb4` used `sm[32][33]` (`16.9 KiB > 16 KiB` single-bank occupancy cliff) and per-voxel `bc_idx`/`pml_damp` calls. Specializing `wave_tb4_zero` to an exact `16 KiB` `sm[32][32]` layout with `simd_shuffle_up`/`simd_shuffle_down` X neighbors nearly doubled speed, and pairing it with `TB=1` `wave_step1_o2_f4` inside the 24 MiB SLC won every grid size:

| Shape (Grid Size) | Generic `TB=4` (`16.9 KiB`) | `TB=2` Zero (`sm[32][32]`) | `TB=1` Zero-SMEM `float4` | Specialized `TB=4` (`16 KiB`) | Shipped SLC-Adaptive Policy |
|---|---:|---:|---:|---:|---|
| `128x128x128x8` (`8 MiB`) | `2.00 ms` | `1.32 ms` | **`0.743 ms`** | `1.15 ms` | **`TB=1` `float4` (`<= 16 MiB/grid`, `1.55x` faster than `TB=4`)** |
| `256x256x256x8` (`64 MiB`) | `13.31 ms` | `10.40 ms` | `7.37 ms` | **`7.21 ms`** | **`TB=4` (`> 16 MiB/grid`, `2.03x` vs `MPSGraph` shift)** |
| `256x256x256x16` (`64 MiB`) | `26.51 ms` | `20.42 ms` | `15.19 ms` | **`14.35 ms`** | **`TB=4` (`> 16 MiB/grid`, `2.01x` vs `MPSGraph` shift)** |
| `384x384x384x4` (`216 MiB`) | `19.25 ms` | `16.40 ms` | `14.40 ms` | **`11.56 ms`** | **`TB=4` (`> 16 MiB/grid`, `2.39x` vs `MPSGraph` shift)** |

`TB=2` lost to either `TB=1` or `TB=4` on every shape and was removed from the shipped library.

---

## 4. Head-to-Head `bm vs` Benchmarks vs Apple `MPSGraph` & `Accelerate vDSP`

All 6 cases pre-allocate Apple's `MPSGraph` executables (`L1`, `L0`, `exL1`, `exL0`, plus `.ev` shared-event spin-wait) and 10-core `Accelerate vDSP` setups strictly outside timing, race every valid Apple candidate per sweep, and verify 100% of output elements against pure-`double` references (`bound=acc_f32`). Pooled medians across `--reps 12 --sweeps 5 --cold`:

### All 6 Default Cases (`24/24` Hot Wins, `24/24` Cold Wins, `24/24 check=pass`)

| Case | Size | Apple Fastest Base | Hot Base | Hot Ours | **Hot Ratio** | **Cold Ratio** | Ours GB/s | Ours / 229 | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `gpu.grid3d.fft3d.f32` | `64x64x64` | `mpsg.fft3d.*` | `172.1 us` | `153.0 us` | **`1.124x`** | **`1.028x`** | `27.4` | `0.120` | `pass` |
| `gpu.grid3d.fft3d.f32` | `128x128x128` | `mpsg.fft3d.*` | `547.2 us` | `470.9 us` | **`1.162x`** | **`1.133x`** | `71.3` | `0.311` | `pass` |
| `gpu.grid3d.fft3d.f32` | `64x128x256` | `mpsg.fft3d.*` | `573.6 us` | `475.2 us` | **`1.207x`** | **`1.129x`** | `70.6` | `0.308` | `pass` |
| `gpu.grid3d.fft3d.f32` | `256x256x256` | `mpsg.fft3d.*` | `3.718 ms` | `3.121 ms` | **`1.191x`** | **`1.178x`** | `86.0` | `0.376` | `pass` |
| `gpu.grid3d.stencil7.f32` | `128x128x128` | `vdsp.10c` | `190.6 us` | `131.3 us` | **`1.452x`** | **`1.391x`** | `127.8` | `0.558` | `pass` |
| `gpu.grid3d.stencil7.f32` | `256x256x256` | `vdsp.10c`, `mpsg.shift` | `1.429 ms` | `707.9 us` | **`2.019x`** | **`1.965x`** | `189.6` | `0.828` | `pass` |
| `gpu.grid3d.stencil7.f32` | `128x256x512` | `vdsp.10c` | `1.486 ms` | `701.2 us` | **`2.120x`** | **`2.095x`** | `191.4` | `0.836` | `pass` |
| `gpu.grid3d.stencil7.f32` | `384x384x384` | `vdsp.10c`, `mpsg.shift` | `4.225 ms` | `2.222 ms` | **`1.902x`** | **`1.823x`** | `203.9` | `0.890` | `pass` |
| `grid3d.hetero.stencil7.f32` | `256x256x256` | `vdsp.10c`, `mpsg.shift` | `1.436 ms` | `621.6 us` | **`2.311x`** | **`2.147x`** | `215.9` | `0.943` | `pass` |
| `grid3d.hetero.stencil7.f32` | `128x256x512` | `vdsp.10c` | `1.469 ms` | `620.7 us` | **`2.367x`** | **`2.414x`** | `216.2` | `0.944` | `pass` |
| `grid3d.hetero.stencil7.f32` | `384x384x384` | `vdsp.10c` | `4.232 ms` | `2.134 ms` | **`1.983x`** | **`1.919x`** | `212.3` | `0.927` | `pass` |
| `grid3d.hetero.stencil7.f32` | `512x512x256` | `vdsp.10c`, `mpsg.shift` | `4.645 ms` | `2.564 ms` | **`1.812x`** | **`1.919x`** | `209.4` | `0.914` | `pass` |
| `gpu.grid3d.stencil27.f32` | `128x128x128` | `vdsp.10c` | `621.9 us` | `218.3 us` | **`2.849x`** | **`3.343x`** | `76.9` | `0.336` | `pass` |
| `gpu.grid3d.stencil27.f32` | `256x256x256` | `vdsp.10c` | `4.730 ms` | `738.9 us` | **`6.401x`** | **`4.308x`** | `181.6` | `0.793` | `pass` |
| `gpu.grid3d.stencil27.f32` | `128x256x512` | `vdsp.10c` | `4.154 ms` | `712.7 us` | **`5.828x`** | **`4.142x`** | `188.3` | `0.822` | `pass` |
| `gpu.grid3d.stencil27.f32` | `384x384x384` | `vdsp.10c` | `15.103 ms` | `2.202 ms` | **`6.859x`** | **`9.084x`** | `205.7` | `0.898` | `pass` |
| `gpu.grid3d.wave3d.f32` | `128x128x128x8` | `mpsg.shift.*.ev` | `1.443 ms` | `748.1 us` | **`1.929x`** | **`1.877x`** | `44.9` | `0.196` | `pass` |
| `gpu.grid3d.wave3d.f32` | `256x256x256x8` | `mpsg.shift.*.ev` | `14.669 ms` | `7.215 ms` | **`2.033x`** | **`2.031x`** | `37.2` | `0.162` | `pass` |
| `gpu.grid3d.wave3d.f32` | `256x256x256x16` | `mpsg.shift.*` | `28.865 ms` | `14.354 ms` | **`2.011x`** | **`2.004x`** | `18.7` | `0.082` | `pass` |
| `gpu.grid3d.wave3d.f32` | `384x384x384x4` | `mpsg.shift.L1.ev` | `27.666 ms` | `11.556 ms` | **`2.394x`** | **`2.392x`** | `78.4` | `0.342` | `pass` |
| `gpu.grid3d.dwconv3d.f32` | `16x64x64x64` | `vdsp.10c` | `2.022 ms` | `797.1 us` | **`2.536x`** | **`4.562x`** | `42.1` | `0.184` | `pass` |
| `gpu.grid3d.dwconv3d.f32` | `32x64x64x64` | `vdsp.10c` | `3.646 ms` | `973.6 us` | **`3.745x`** | **`3.937x`** | `68.9` | `0.301` | `pass` |
| `gpu.grid3d.dwconv3d.f32` | `16x128x128x128` | `vdsp.10c` | `22.345 ms` | `1.915 ms` | **`11.666x`** | **`5.705x`** | `140.2` | `0.612` | `pass` |
| `gpu.grid3d.dwconv3d.f32` | `8x128x256x256` | `vdsp.10c` | `17.588 ms` | `3.402 ms` | **`5.170x`** | **`5.569x`** | `157.8` | `0.689` | `pass` |

Note on `MPSGraph` 3D convolution trials: across `stencil27`, `dwconv3d`, and `wave3d`, Apple's `MPSGraph` `convolution3DWithSourceTensor:` was `56x–166x` slower than our GPU kernels (`108.6 ms` vs `738.9 us` on `stencil27 256^3`; `366.2 ms` vs `2.202 ms` on `stencil27 384^3`; `436.9 ms` vs `3.402 ms` on `dwconv3d 8x128x256x256`; `1.750 s` vs `14.354 ms` on `wave3d 256^3x16`), so the harness selected 10-core `Accelerate vDSP` (for stencils/dwconv3d) and `MPSGraph` slice-shift (for `wave3d`) as Apple's strongest verified opponents.

### Verifier Corruption Probes (`12/12` Exit `1`)
Every one of the 6 cases rejects both `--corrupt ours` and `--corrupt base` with exit code `1` (`12/12`).

---

## 5. 20-Shape Random Survey (`seed = 101`)

Twenty deterministic shapes drawn with `random.Random(101)` spanning non-cubic power-of-2 3D FFTs plus arbitrary odd, prime, and non-cubic volumetric grids across all 6 cases (`--reps 5 --sweeps 1`, 100%-element pure-`double` verification on both sides).

**Summary:** **`20/20 check=pass`**, **`15/20` wins**, **geomean = `1.249x`**, **median = `1.165x`**, **min = `0.210x`**, **max = `3.545x`**.

| # | Case | Size | Apple Fastest Base | Base (us) | Ours (us) | **Ratio** | Ours GB/s | Check |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `gpu.grid3d.fft3d.f32` | `256x32x256` | `mpsg.fft3d.L0.ev` | `597.3` | `492.8` | **`1.212x`** | `68.1` | `pass` |
| 2 | `gpu.grid3d.fft3d.f32` | `64x128x16` | `mpsg.fft3d.L0.ev` | `211.1` | `198.2` | **`1.065x`** | `10.6` | `pass` |
| 3 | `gpu.grid3d.fft3d.f32` | `32x64x128` | `mpsg.fft3d.exL0.ev` | `262.4` | `229.6` | **`1.143x`** | `18.3` | `pass` |
| 4 | `gpu.grid3d.fft3d.f32` | `256x64x32` | `mpsg.fft3d.exL0.ev` | `327.4` | `349.3` | `0.937x` | `24.0` | `pass` |
| 5 | `gpu.grid3d.stencil7.f32` | `167x227x189` | `vdsp.10c` | `376.5` | `676.5` | `0.557x` | `84.7` | `pass` |
| 6 | `gpu.grid3d.stencil7.f32` | `210x267x283` | `vdsp.10c` | `966.1` | `1004.3` | `0.962x` | `126.4` | `pass` |
| 7 | `gpu.grid3d.stencil7.f32` | `100x93x287` | `vdsp.10c` | `154.8` | `735.7` | `0.210x` | `29.0` | `pass` |
| 8 | `gpu.grid3d.stencil7.f32` | `166x216x175` | `vdsp.10c` | `328.0` | `478.2` | `0.686x` | `105.0` | `pass` |
| 9 | `grid3d.hetero.stencil7.f32` | `183x319x299` | `vdsp.10c` | `1210.2` | `955.1` | **`1.267x`** | `146.2` | `pass` |
| 10 | `grid3d.hetero.stencil7.f32` | `329x345x280` | `vdsp.10c` | `2094.9` | `1234.8` | **`1.697x`** | `205.9` | `pass` |
| 11 | `grid3d.hetero.stencil7.f32` | `343x190x370` | `vdsp.10c` | `1489.0` | `1298.3` | **`1.147x`** | `148.6` | `pass` |
| 12 | `gpu.grid3d.stencil27.f32` | `249x242x297` | `vdsp.10c` | `4010.0` | `1131.2` | **`3.545x`** | `126.6` | `pass` |
| 13 | `gpu.grid3d.stencil27.f32` | `60x294x320` | `vdsp.10c` | `1330.4` | `432.1` | **`3.079x`** | `104.5` | `pass` |
| 14 | `gpu.grid3d.stencil27.f32` | `114x207x131` | `vdsp.10c` | `723.2` | `329.5` | **`2.195x`** | `75.1` | `pass` |
| 15 | `gpu.grid3d.wave3d.f32` | `151x78x173x12` | `mpsg.shift.exL1.ev` | `1964.5` | `1835.3` | **`1.070x`** | `17.8` | `pass` |
| 16 | `gpu.grid3d.wave3d.f32` | `155x75x146x8` | `mpsg.shift.exL1.ev` | `1252.3` | `1181.7` | **`1.060x`** | `23.0` | `pass` |
| 17 | `gpu.grid3d.wave3d.f32` | `102x81x189x3` | `mpsg.shift.exL0.ev` | `1233.0` | `1042.5` | **`1.183x`** | `24.0` | `pass` |
| 18 | `gpu.grid3d.dwconv3d.f32` | `8x45x81x156` | `vdsp.10c` | `854.2` | `519.5` | **`1.644x`** | `70.1` | `pass` |
| 19 | `gpu.grid3d.dwconv3d.f32` | `16x97x85x180` | `vdsp.10c` | `5139.6` | `1763.7` | **`2.914x`** | `107.7` | `pass` |
| 20 | `gpu.grid3d.dwconv3d.f32` | `16x124x44x74` | `vdsp.10c` | `1712.5` | `808.2` | **`2.119x`** | `63.9` | `pass` |

**Honest gap analysis on rows 4–8:**
- Rows 5–8 all drew odd `dx` (`189`, `283`, `287`, `175`), which falls back from zero-SMEM `stencil7_zstream_f4` (`dx % 4 == 0`, `190–204 GB/s`) to the 2-barrier scalar SMEM kernel (`~126 GB/s`). On `100x93x287` (`10.7 MiB`), the working set fits inside the M4 Pro P-cluster 16 MiB L2 (so 10-core `vDSP` bursts at `138 GB/s`) while short alternating GPU blocks drop P-state. Adding an unaligned zero-SMEM scalar Z-streaming `stencil7` kernel for `dx % 4 != 0` is a clean follow-up.
- Row 4 (`256x64x32`) has narrow `dx = 32` across `dz = 256`, yielding only 2 threadgroups along X in the `256`-point Z-pencil (`B=16`) pass (`0.937x`).

---

## 6. 30-Second Sustained Thermal Holds

Four heavy volumetric workloads executed continuously back-to-back for 30 seconds each on M4 Pro (`Mac16,7`), comparing early (`0–5 s`) vs steady-state (`25–30 s`) median latency, sustained bandwidth/FLOPS, and retention (`early / late`):

| Hold | Workload | Total Calls (30 s) | `0–5 s` Median | `25–30 s` Median | 30 s Sustained Median | Retention | Non-Finite |
|---|---|---:|---:|---:|---:|---:|---:|
| Hold A | `gpu.grid3d.fft3d.f32` `256x256x256` | `9,625` | `3.069 ms` (`87.5 GB/s`) | `3.134 ms` (`85.6 GB/s`) | `3.121 ms` (`86.0 GB/s`, `645.0 GF/s`) | **`97.9%`** | `0` |
| Hold B | `grid3d.hetero.stencil7.f32` `384x384x384` | `13,973` | `2.125 ms` (`213.1 GB/s`) | `2.141 ms` (`211.5 GB/s`) | `2.136 ms` (`212.1 GB/s`, `344.6 GF/s`) | **`99.3%`** | `0` |
| Hold C | `gpu.grid3d.wave3d.f32` `256x256x256x8` | `4,159` | `7.222 ms` (`37.2 GB/s`) | `7.213 ms` (`37.2 GB/s`) | `7.214 ms` (`37.2 GB/s`, `297.7 GF/s`) | **`100.1%`** | `0` |
| Hold D | `gpu.grid3d.dwconv3d.f32` `16x128x128x128` | `17,118` | `1.747 ms` (`153.6 GB/s`) | `1.752 ms` (`153.2 GB/s`) | `1.750 ms` (`153.4 GB/s`, `1.054 TF/s`) | **`99.8%`** | `0` |
