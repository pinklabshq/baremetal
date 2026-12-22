# Baremetal Geospatial Terrain & DEM Hydrology Engine (`terrain`)

A whole-machine Apple Silicon (M4 Pro: 10-core pure normal-mode ARM64 NEON CPU + 20-core runtime-compiled Metal GPU) geospatial terrain analysis, DEM hydrology, line-of-sight viewshed, and spatial vector-join engine in `libbaremetal.dylib`.

Every kernel inside `libbaremetal.dylib` is written from scratch in C11/NEON and Metal Shading Language with **zero** Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `vDSP`, `vForce`, `vImage`, `BNNS`, `BLAS`, `LAPACK` are absent from `otool -L` and `nm -u`) and **zero** SVE instructions outside SME streaming mode (`0 run SVE outside it`).

---

## Architecture & Public API

Public header: `include/baremetal/terrain.h` (included from `include/baremetal/baremetal.h`).

### Six Core Operations

1. **Exact WGS84 Ellipsoidal Geodesic & Haversine Matrix (`geodesic_f32`)**
   - Computes pairwise `M x N` geodesic distance (meters) and optional forward/back azimuths (`[0, 360)` degrees) between `(lat_deg, lon_deg)` point arrays on WGS84 (`a = 6378137.0 m`, `f = 1/298.257223563`) or custom ellipsoids / Haversine spheres.
   - **Symmetry & antipodal exactness:** Canonicalizes `(A, B)` via `|lat1| < |lat2| || (|lat1| == |lat2| && lat1 > lat2)` before Vincenty/Karney evaluation so `d(A, B) == d(B, A)` and `back_az(A, B) == fwd_az(B, A)` hold even on near-antipodal and equator-symmetric pairs (`dl = 179.9 deg`, `lat = +-30 deg`).
   - **CPU (`src/cpu_terrain.c`):** 4-wide NEON `f32x4` minimax `sincos` + `tan(pi/8)`-reduced `atan2` (`< 1.5e-7` rad error) for interior non-antipodal distance pairs, falling back to full IEEE-`double` Karney series (`A1`, `I1`, `I3`) near poles/antipodes or when azimuths are requested.
   - **GPU (`src/gpu_terrain.m`):** `16x64` SRAM-tiled kernel (`ter_geod_tile`, `16x16` threadgroup, 4 outputs/thread) with 48-bit compensated Dekker/Karney fallback compiled under `MTLMathModeSafe`.
   - **HETERO (`BM_TERRAIN_HETERO`):** Adaptive 128-byte cacheline-aligned row partition (`split` rows on GPU, `M - split` rows concurrently on 10-core NEON CPU).

2. **Fused DEM Surface Morphometry (`morphometry_f32`)**
   - Single-pass `3x3` stencil computing any subset of **7 outputs**: Horn `3x3` slope (`atan(hypot_safe(p, q))`) & compass aspect (`[0, 2pi)`), Zevenbergen-Thorne planform / profile / mean curvature (normalized by `max(|G|, |H|)` for overflow/underflow immunity), single-direction or 4-direction weighted hillshade (`225/270/315/360 deg`), and Terrain Ruggedness Index (`TRI = sqrt(sum(dz_k^2))`).
   - **CPU:** Pure normal-mode ARM64 NEON row-parallel kernel.
   - **GPU:** `32x8` threadgroups loading `34x10` clamp-to-edge DEM halo tiles once into SRAM (`sh[10][34]`) so all requested derivatives share a single DRAM read per pixel.
   - **HETERO:** Concurrent GPU + 10-core CPU row partition achieving **135.8 GB/s** (`59.3%` of M4 Pro's 229 GB/s memory roof at `8192x8192`).

3. **Single-Command-Buffer Parallel Planchon-Darboux Depression Filling (`fill_sinks_f32`)**
   - Exact 8-connected Planchon-Darboux fixed point `W*(p) = max(Z(p), min_{q in N8(p)} W*(q) + eps)` with `W(p) = Z(p)` on boundary pixels, supporting both flat filling (`eps = 0`) and strict drainage carving (`eps > 0`).
   - **CPU:** Exact Priority-Flood (`N <= 65536` or 1 thread) and 4-color tiled Planchon-Darboux with atomic active-tile frontier marks (`_Atomic uint8_t`) and automatic Priority-Flood fallback for adversarial spirals.
   - **GPU:** Single-CB indirect-dispatch pipeline:
     1. Coalesced 8-neighbor vertical (`ter_fill_sweep_cols`, 64-thread groups with `simd_shuffle_up`/`simd_shuffle_down`) and horizontal (`ter_fill_sweep_rows_sg32`, `32x32` SRAM transpose + `simd_shuffle`) global sweeps settle >90% of terrain immediately.
     2. 4-color active-tile compaction (`ter_fill_compact`) into `MTLDispatchThreadgroupsIndirectArguments`.
     3. `256`-thread (`32x8` = 8 simdgroups) SRAM ping-pong Jacobi relaxation (`ter_fill_tile_relax_sg32`) holding `Z` in 4 registers per thread, `sW[2][34][34]` in SRAM, 1-barrier-per-step `s_any[3]` ring termination, early `W == Z` skip, and exact 4-edge `edge_mask` neighbor activation (never re-queuing self or untouched neighbors).

4. **Single-Command-Buffer D8 & Tarboton D-Infinity Flow Direction, Topological Accumulation & TWI (`flow_accum_f32`)**
   - Computes steepest-descent D8 codes (`0..8`) or Tarboton 8-facet triangular D-Infinity flow angle (`[0, 2pi)`, `-1` at outlets) + proportional neighbor weights, exact topological upslope flow accumulation (`>= 1.0`), and Topographic Wetness Index `TWI = ln(a * sqrt(cx * cy) / max(tan_beta, min_slope))`.
   - **Mass Conservation Invariant:** For every depressionless DEM, `sum_{p : outlet(p)} accum(p) == H * W` (bit-exact integer sum in D8, `< 1e-4` relative in D-Infinity).
   - **GPU:** Single-CB active-tile Kahn topological peel (`ter_flow_tile_peel`) with ping-pong external boundary accumulators (`ext_acc0/1`, `ext_dec0/1`, `tq0/1` — eliminating separate apply-ext dispatches) and a 1-barrier-per-wave `s_any[3]` SRAM-push loop over `16x16` tiles (`256` threads/tile).

5. **Exact Hi-Z 3D Viewshed & Horizon-Angle Clearance (`viewshed_f32`)**
   - Multi-observer line-of-sight viewshed (`BM_TERRAIN_VIEW_CUMULATIVE` or `BM_TERRAIN_VIEW_PER_OBSERVER`) with optional signed vertical clearance (meters) and Earth curvature + atmospheric refraction adjustment:
     `z_eff(d) = z - (1 - k) * d^2 / (2 * R)` (exact horizon distance `d_h = sqrt(2 * R * h_0 / (1 - k))`).
   - Builds a 4-level max-elevation Hi-Z pyramid (`2x2`, `4x4`, `8x8`, `16x16`) on-device to reject 16-step non-occluding ray chunks with zero false positives or false negatives, and uses identical explicit `fma(t, dx_c, ox)` ray-coordinate evaluation on both CPU and GPU for bit-exact parity.
   - **HETERO:** Splits rows (`CUMULATIVE`) or observers (`PER_OBSERVER`) across GPU and 10-core CPU concurrently.

6. **Batched Morton-BVH Exact Winding-Number Point-in-Polygon & BBox Join (`pip_join_f32`)**
   - Supports arbitrary non-convex polygons, multi-ring polygons with holes (`poly_ring_offsets`), nonzero winding or even-odd parity rules, configurable boundary inclusion, lowest-index matching `poly_id_out` (`-1` if outside), exact `hit_count_out`, and `bbox_hit_count_out`.
   - **Exactness:** Balanced Morton-sorted 2D BVH (built completely on-device via parallel Batcher odd-even mergesort + iterative top-down balanced split in `ter_pip_build_bvh`) paired with 48-bit overflow/underflow-rescaled Dekker FMA orientation signs (`dev_cross_sign`) matching IEEE-`double` bit-for-bit across `[1e-20f, 1e20f]`, guaranteeing exact Jordan-curve invariance under cyclic vertex rotation.
   - **HETERO:** 128-byte cacheline-aligned point-batch split between GPU and 10-core CPU.

---

## Execution Modes, Safety & Hardening Contract

- **Strict Error Priority (`NONFINITE > RANGE`):** Every parameter descriptor validator and every CPU/GPU data validator checks all inputs and reports `BM_ERR_NONFINITE` ahead of `BM_ERR_RANGE` whenever both defects coexist (including across `MTLStorageModePrivate` buffers and on-device summary words).
- **`MTLStorageModePrivate` Acceptance Matrix:**
  - `BM_TERRAIN_CPU` and `BM_TERRAIN_HETERO` reject any `MTLStorageModePrivate` buffer with `BM_ERR_ARG` before launching work.
  - `BM_TERRAIN_GPU` and `BM_TERRAIN_AUTO` accept `MTLStorageModePrivate` buffers cleanly and execute fully on-device.
- **Buffer & Pre-Encoder Atomicity:** Every synchronous and `_encode` entry point validates 4-byte alignment, 32-bit shader-offset wraparound (`need > UINT32_MAX || off > UINT32_MAX - need`), full `M x M` output-output and `M x N` output-input overlap checks across all required and optional buffers (including on `eff == BM_TERRAIN_CPU`), PSO threadgroup limits (`maxTotalThreadsPerThreadgroup` and `threadExecutionWidth == 32u` for simdgroup kernels), and scratch allocation caps (`UINT32_MAX` per buffer, `4 GiB` total) **before** calling `[cb computeCommandEncoder]`.
- **Zero-Callback Scratch Pool & Thread Safety:** GPU scratch uses a per-slot `MTLSharedEvent` pool (`encodeSignalEvent` / `signaledValue >= doneSig`) with zero `addCompletedHandler` callbacks, supporting arbitrary concurrent in-flight command buffers. CPU scratch uses a `pthread_key_t` destructor-managed per-thread pool. Pipeline caches clear ARC references cleanly.
- **Adaptive `BM_TERRAIN_HETERO` Scheduler:** Tracks per-shape throughput EMA in a 64-entry table, aligns all splits to 128-byte cacheline boundaries, and recalibrates periodically (every 32 calls) even when `info == NULL`.

---

## M4 Pro Benchmarks (`bm vs --cold --reps 3`)

Hardware: Apple M4 Pro (10 performance/efficiency CPU cores, 20 GPU cores, 229 GB/s memory bandwidth roof). Every row passed independent numerical verification (`check=pass`), and all 12 `--corrupt ours|base` probes exited `1`.

> **Baseline notes:** Each case races Apple's fastest applicable public APIs (`MPSGraph` `exL1/exL0/L1/L0` with `MTLSharedEvent`, `Accelerate` `vForce`/`vDSP` on 10c GCD, Barnes Priority-Flood, Kahn topological sort, Hi-Z 10c GCD, and BVH 10c GCD) and selects the fastest valid candidate per size. To stay strictly within the 6 GiB memory budget, `MPSGraph` is capped at `<= 2048x2048` on geodesic (4 unrolled Vincenty iterations) and `<= 4096x4096` on morphometry (7-channel `3x3` convolution + fused derivatives).

### Default 24-Size Hot & Cold Matrix (48 Measurements)

| Case | Size | Winning Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours GB/s | Check |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `terrain.hetero.geodesic.f32` | `512x512` | `vforce.10c` | 0.567 | 0.451 | **1.26x** | 0.578 | 0.471 | **1.23x** | 2.34 | `pass` |
| `terrain.hetero.geodesic.f32` | `1024x1024` | `vforce.10c` | 2.188 | 1.440 | **1.52x** | 2.184 | 1.528 | **1.43x** | 2.93 | `pass` |
| `terrain.hetero.geodesic.f32` | `2048x2048` | `vforce.10c` | 8.716 | 5.190 | **1.68x** | 8.722 | 5.234 | **1.67x** | 3.24 | `pass` |
| `terrain.hetero.geodesic.f32` | `4096x4096` | `vforce.10c` | 36.657 | 20.738 | **1.77x** | 43.828 | 20.202 | **2.17x** | 3.24 | `pass` |
| `terrain.hetero.morphometry.f32` | `1024x1024` | `mpsg.exl1` | 0.803 | 0.383 | **2.10x** | 0.849 | 0.393 | **2.16x** | 65.67 | `pass` |
| `terrain.hetero.morphometry.f32` | `2048x2048` | `mpsg.l1.ev` | 3.316 | 0.843 | **3.93x** | 3.315 | 1.086 | **3.05x** | 119.4 | `pass` |
| `terrain.hetero.morphometry.f32` | `4096x4096` | `mpsg.exl0` | 13.336 | 3.113 | **4.28x** | 13.313 | 3.274 | **4.07x** | 129.4 | `pass` |
| `terrain.hetero.morphometry.f32` | `8192x8192` | `vdsp.10c` | 82.180 | 11.857 | **6.93x** | 81.697 | 12.005 | **6.81x** | **135.8** | `pass` |
| `gpu.terrain.fill_sinks.f32` | `256x256` | `gcd.10c` | 0.755 | 0.587 | **1.29x** | 0.788 | 0.904 | 0.87x | 0.89 | `pass` |
| `gpu.terrain.fill_sinks.f32` | `512x512` | `gcd.10c` | 2.280 | 1.079 | **2.11x** | 2.782 | 1.553 | **1.79x** | 1.94 | `pass` |
| `gpu.terrain.fill_sinks.f32` | `1024x1024` | `gcd.10c` | 6.807 | 2.735 | **2.49x** | 7.101 | 2.750 | **2.58x** | 3.07 | `pass` |
| `gpu.terrain.fill_sinks.f32` | `2048x2048` | `gcd.10c` | 35.709 | 8.149 | **4.38x** | 36.269 | 8.165 | **4.44x** | 4.12 | `pass` |
| `gpu.terrain.flow_accum.f32` | `256x256` | `gcd.10c` | 0.700 | 0.725 | 0.97x | 0.567 | 1.780 | 0.32x | 1.45 | `pass` |
| `gpu.terrain.flow_accum.f32` | `512x512` | `gcd.10c` | 2.684 | 1.341 | **2.00x** | 2.131 | 1.337 | **1.59x** | 3.13 | `pass` |
| `gpu.terrain.flow_accum.f32` | `1024x1024` | `gcd.10c` | 9.473 | 3.128 | **3.03x** | 11.769 | 3.921 | **3.00x** | 5.36 | `pass` |
| `gpu.terrain.flow_accum.f32` | `2048x2048` | `gcd.10c` | 29.179 | 10.908 | **2.68x** | 29.218 | 10.926 | **2.67x** | 6.15 | `pass` |
| `terrain.hetero.viewshed.f32` | `512x512x8` | `gcd.hiz` | 14.527 | 2.620 | **5.54x** | 13.314 | 2.611 | **5.10x** | 0.80 | `pass` |
| `terrain.hetero.viewshed.f32` | `1024x1024x8` | `gcd.hiz` | 71.034 | 8.196 | **8.67x** | 71.061 | 7.741 | **9.18x** | 1.02 | `pass` |
| `terrain.hetero.viewshed.f32` | `2048x2048x4` | `gcd.hiz` | 182.141 | 18.511 | **9.84x** | 186.663 | 19.385 | **9.63x** | 1.81 | `pass` |
| `terrain.hetero.viewshed.f32` | `4096x4096x1` | `gcd.hiz` | 263.041 | 27.161 | **9.68x** | 264.424 | 26.992 | **9.80x** | 4.94 | `pass` |
| `terrain.hetero.pip_join.f32` | `262144x256` | `gcd.aabb` | 5.629 | 3.642 | **1.55x** | 3.062 | 2.013 | **1.52x** | 1.45 | `pass` |
| `terrain.hetero.pip_join.f32` | `524288x512` | `gcd.10c` | 7.458 | 3.814 | **1.96x** | 7.475 | 3.819 | **1.96x** | 2.77 | `pass` |
| `terrain.hetero.pip_join.f32` | `1048576x512` | `gcd.10c` | 14.865 | 5.316 | **2.80x** | 14.865 | 5.367 | **2.77x** | 3.96 | `pass` |
| `terrain.hetero.pip_join.f32` | `2097152x1024` | `gcd.10c` | 37.852 | 11.210 | **3.38x** | 37.441 | 11.166 | **3.35x** | 3.75 | `pass` |

Versus secondary reference baselines on the largest default sizes:
- `geodesic` `2048x2048`: **5.06x** vs `MPSGraph` (`26.27 ms`) and **21.0x** vs `gcd.10c` (`109.1 ms`).
- `fill_sinks` `2048x2048`: **44.1x** vs Barnes Priority-Flood 1T (`359.1 ms`).
- `flow_accum` `2048x2048`: **11.1x** vs Kahn 1T (`121.4 ms`).
- `viewshed` `4096x4096x1`: **40.1x** vs brute-force `gcd.10c` (`1,090 ms`).
- `pip_join` `2097152x1024`: **19.2x** vs `gcd.aabb` (`215.6 ms`).

---

## 20-Shape Non-Default Irregular Survey (`--reps 2`)

Prime and odd rectangular shapes verifying zero alignment regressions and consistent acceleration off power-of-two sizes:

| # | Case | Shape | Winning Base | Base (ms) | Ours (ms) | **Ratio** | Check |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | `terrain.hetero.geodesic.f32` | `333x777` | `vforce.10c` | 0.572 | 0.725 | 0.79x | `pass (rel=5.82e-06)` |
| 2 | `terrain.hetero.geodesic.f32` | `613x1237` | `vforce.10c` | 2.637 | 1.119 | **2.36x** | `pass (rel=2.20e-06)` |
| 3 | `terrain.hetero.geodesic.f32` | `1511x2003` | `vforce.10c` | 9.514 | 3.845 | **2.47x** | `pass (rel=5.27e-06)` |
| 4 | `terrain.hetero.geodesic.f32` | `2777x3119` | `vforce.10c` | 25.503 | 11.559 | **2.21x** | `pass (rel=4.94e-06)` |
| 5 | `terrain.hetero.morphometry.f32` | `773x1319` | `mpsg.exl1` | 0.886 | 0.356 | **2.49x** | `pass (sl=7.8e-08)` |
| 6 | `terrain.hetero.morphometry.f32` | `1559x2333` | `mpsg.exl1` | 2.996 | 0.812 | **3.69x** | `pass (sl=5.2e-08)` |
| 7 | `terrain.hetero.morphometry.f32` | `3001x2503` | `mpsg.exl0` | 6.794 | 1.501 | **4.53x** | `pass (sl=5.1e-08)` |
| 8 | `terrain.hetero.morphometry.f32` | `5003x3011` | `mpsg.exl0` | 13.530 | 2.796 | **4.84x** | `pass (sl=5.3e-08)` |
| 9 | `gpu.terrain.fill_sinks.f32` | `197x311` | `gcd.10c` | 0.606 | 0.595 | **1.02x** | `pass (max_abs=0.00e+00)` |
| 10 | `gpu.terrain.fill_sinks.f32` | `389x617` | `gcd.10c` | 1.948 | 1.078 | **1.81x** | `pass (max_abs=0.00e+00)` |
| 11 | `gpu.terrain.fill_sinks.f32` | `769x1153` | `gcd.10c` | 5.500 | 2.531 | **2.17x** | `pass (max_abs=0.00e+00)` |
| 12 | `gpu.terrain.flow_accum.f32` | `211x353` | `gcd.10c` | 0.532 | 0.546 | 0.97x | `pass (mass=1 dmism=0)` |
| 13 | `gpu.terrain.flow_accum.f32` | `431x677` | `gcd.10c` | 2.179 | 1.474 | **1.48x** | `pass (mass=1 dmism=0)` |
| 14 | `gpu.terrain.flow_accum.f32` | `887x1223` | `gcd.10c` | 8.330 | 2.979 | **2.80x** | `pass (mass=1 dmism=0)` |
| 15 | `terrain.hetero.viewshed.f32` | `383x613x5` | `gcd.hiz` | 7.144 | 1.840 | **3.88x** | `pass (mism=0/1024)` |
| 16 | `terrain.hetero.viewshed.f32` | `751x1103x6` | `gcd.hiz` | 41.593 | 4.410 | **9.43x** | `pass (mism=0/1024)` |
| 17 | `terrain.hetero.viewshed.f32` | `1511x1777x3` | `gcd.hiz` | 78.229 | 8.448 | **9.26x** | `pass (mism=0/1024)` |
| 18 | `terrain.hetero.pip_join.f32` | `177777x193` | `gcd.10c` | 2.020 | 1.662 | **1.22x** | `pass (mism=0/2048)` |
| 19 | `terrain.hetero.pip_join.f32` | `411111x389` | `gcd.10c` | 5.507 | 3.436 | **1.60x** | `pass (mism=0/2048)` |
| 20 | `terrain.hetero.pip_join.f32` | `911111x733` | `gcd.10c` | 14.776 | 4.983 | **2.97x** | `pass (mism=0/2048)` |

---

## 6 x 30-Second Sustained Thermal Holds

Continuous back-to-back execution (`info == NULL`) at the largest default size of each case with end-of-hold numerical verification:

| Case | Size | Duration | Iterations | Mean (ms) | First 10s (ms) | Last 10s (ms) | Drift | Min / Max (ms) | Check |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `terrain.hetero.geodesic.f32` | `4096x4096` | 30.02 s | 1,103 | 27.215 | 26.404 | 27.784 | +5.23% | 25.630 / 58.504 | `PASS` |
| `terrain.hetero.morphometry.f32` | `8192x8192` | 30.00 s | 2,263 | 13.257 | 12.880 | 13.748 | +6.73% | 11.689 / 41.605 | `PASS` |
| `gpu.terrain.fill_sinks.f32` | `2048x2048` | 30.01 s | 1,669 | 17.978 | 10.528 | 20.478 | +94.50% | 10.248 / 278.254 | `PASS` |
| `gpu.terrain.flow_accum.f32` | `2048x2048` | 30.01 s | 3,325 | 9.024 | 9.009 | 9.060 | +0.58% | 8.816 / 10.665 | `PASS` |
| `terrain.hetero.viewshed.f32` | `4096x4096x1` | 30.02 s | 917 | 32.734 | 34.750 | 31.821 | -8.43% | 30.661 / 60.711 | `PASS` |
| `terrain.hetero.pip_join.f32` | `2097152x1024` | 30.01 s | 2,770 | 10.833 | 10.655 | 10.906 | +2.36% | 9.519 / 21.195 | `PASS` |
