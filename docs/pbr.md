# Baremetal Physically-Based Monte Carlo Path Tracing, BVH2, ReSTIR DI & SVGF Engine (`pbr`)

A whole-machine physically-based Monte Carlo rendering engine on Apple Silicon covering BVH2 acceleration-structure construction, primary ray tracing, GGX-VNDF multiple-importance-sampled direct illumination, reservoir-based spatiotemporal importance resampling (ReSTIR DI), multi-bounce Monte Carlo path tracing, and spatiotemporal variance-guided À-Trous denoising (SVGF). It executes on the 10-core normal-mode ARM64 NEON CPU (`src/cpu_pbr.c`), the Metal GPU (`src/gpu_pbr.m`, MSL compiled at runtime with `MTLMathModeSafe`), and both processors simultaneously across unified memory (`BM_PBR_HETERO`). `libbaremetal.dylib` links no Apple compute or ray-tracing framework: `nm -u` finds zero `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `vForce`, `vImage`, `BNNS`, `MPS`, `MPSGraph`, `CoreML`, or `MTLAccelerationStructure` symbols, and `otool -L` lists only `Foundation`, `Metal`, `IOKit`, `libSystem`, `CoreFoundation`, and `libobjc`.

Both engines evaluate the same expressions in the same order with floating-point contraction disabled, explicit fused multiply-adds, correctly rounded division and square root, identical Philox-4x32-10 random streams, and shared polynomial approximations for `exp`, `log`, and `sincos`. Closest-hit queries break equal-distance ties by the lower input triangle index, so CPU, Metal GPU, and `BM_PBR_HETERO` agree down to floating-point subnormal flushing across every pixel.

## Hardware & Measurement Baseline

All measurements below were collected on:
- **Machine:** Apple M4 Pro (`Mac16,7`), 10 P-cores + 4 E-cores, 20-core Metal GPU, 24 GiB LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references)
- **Software:** macOS (`26B123`), AppleClang 21.0.0 (`21000401`), CMake, Command Line Tools only (MSL 3.2 compiled at runtime with `MTLMathModeSafe`)
- **Build:** Release (`-O3`, `-Wall -Wextra -Werror`, zero warnings), `info = NULL` inside every timed loop, zero `addCompletedHandler` callbacks, per-slot `MTLSharedEvent` scratch recycling

## Architecture Overview

| Pillar | Public API | CPU Engine (`src/cpu_pbr.c`) | GPU Engine (`src/gpu_pbr.m`) | `BM_PBR_HETERO` |
|---|---|---|---|---|
| **1. BVH2 construction** | `bm_{cpu,gpu}_pbr_build_bvh_f32` (+ `_encode`) | Top-down 16-bin Surface Area Heuristic (SAH) over 64-byte dual-child BVH2 nodes (`BM_PBR_LEAF_MAX = 4`, object-median fallback below depth 40), parallelized across the 10 P-core pool above 4096 triangles | Parallel 30-bit Morton centroid encoding (direct `/ ext` division without reciprocal FTZ underflow), 8-bit 4-pass GPU radix sort, Karras (2012) parallel binary radix tree construction, and lock-free bottom-up atomic AABB refit (`max(1, n_tri - 1)` nodes) | Runs whole on the GPU (LBVH is 10–29× faster than 10-core SAH) |
| **2. Primary ray trace** | `bm_{cpu,gpu}_pbr_trace_primary_f32` (+ `_encode`) | 4-ray NEON packet traversal (`2x2` tiles) with SIMD slab box tests and watertight Möller-Trumbore triangle intersection, outputting hit distance, triangle index, barycentrics, shading normal, view vector, material properties, world position, and motion vectors | One thread per pixel traversing the flattened BVH2 in near-to-far child order with a 64-entry register stack; identical tie-breaking by lower input triangle index | Splits image rows on 128-byte-disjoint boundaries |
| **3. Direct MIS** | `bm_{cpu,gpu}_pbr_direct_mis_f32` (+ `_encode`) | Walker alias table ($O(1)$ power-proportional light sampling) for Next-Event Estimation (NEE), Heitz (2018) GGX Visible Normal Distribution Function (VNDF) + Kulla-Conty multiple-scattering albedo compensation (`32x32` LUT) for BSDF sampling, combined via Veach's power heuristic ($\beta = 2$) | One thread per pixel running identical Philox streams, alias lookup, GGX-VNDF sampling, shadow/BSDF BVH queries, and power-heuristic MIS weights | Splits image rows on 128-byte-disjoint boundaries |
| **4. ReSTIR DI** | `bm_{cpu,gpu}_pbr_restir_di_f32` (+ `_encode`) | Bitterli et al. (2020) reservoir resampling: $M$ initial candidates weighted by unshadowed $\hat{p} = \operatorname{lum}(f L_e G)$, visibility ray on the survivor, temporal reuse via motion vectors, and spatial reuse over $n_{\text{spatial}}$ deduplicated neighbors using the unbiased visibility-aware generalized balance heuristic | Three-stage compute pipeline (`init + temporal` -> `spatial reuse` -> `final shade`) using ping-pong reservoir scratch from the `MTLSharedEvent` slot pool | Halo-aware row split (`halo = ceil(radius)`); each device computes its output rows plus the halo rows read during spatial reuse |
| **5. Multi-bounce path tracing** | `bm_{cpu,gpu}_pbr_pathtrace_f32` (+ `_encode`) | 1 to 8 scattering events per path supporting Lambertian, GGX metallic/dielectric (single and Kulla-Conty multiscatter), and delta mirror materials; NEE + power-heuristic MIS at every non-delta vertex, exact specular delta bounces, and throughput-clamped Russian roulette from bounce 3 onward | One thread per pixel tracing the full multi-bounce path with shared material, MIS, and Philox routines | Splits image rows on 128-byte-disjoint boundaries |
| **6. À-Trous SVGF denoising** | `bm_{cpu,gpu}_pbr_svgf_denoise_f32` (+ `_encode`) | Schied et al. (2017) temporal accumulation with normal/depth rejection, luminance moment history, `3x3` spatial variance fallback for history length $< 4$, and up to 5 `5x5` À-Trous wavelet passes (`step = 1, 2, 4, 8, 16`) with `max(0, n_p \cdot n_q)^{128}`, depth-gradient, and filtered-variance edge-stopping weights | Temporal reprojection + `3x3` variance + 5 ping-pong `5x5` À-Trous compute passes with level-1 color history feedback | Halo-aware row split (`halo = 2 * (2^{\text{levels}} - 1) + 1`, `63` rows for 5 levels); falls back to GPU-alone whenever the halo cost exceeds the CPU's parallel gain |
| **7. Whole-machine HETERO** | `bm_gpu_pbr_create(..., BM_PBR_HETERO, ...)`, `bm_gpu_pbr_set_split` | Executes the bottom row band on the 10 P-cores concurrently with the GPU | Commits the GPU share in one command buffer before launching CPU threads, waiting on an `MTLSharedEvent` (or `waitUntilCompleted` on calibration calls) | Shape- and parameter-keyed calibration with true halo work accounting and 64-call recalibration |

### Key Implementation Details

- **Watertight intersection and deterministic tie-breaking.** Both `bm_pbr_intersect`, the 4-wide NEON packet kernel, and the Metal BVH kernel test Möller-Trumbore barycentrics with a scale-relative `1e-6 * |det|` edge tolerance and clamp $(u, v)$ into $[0, 1]$, preventing shared-diagonal cracks between coplanar quad triangles. Equal-distance hits break ties by the smaller input triangle index, making ray outputs independent of BVH topology (SAH vs LBVH) and traversal order.
- **Energy-conserving GGX-VNDF and Kulla-Conty multiscattering.** Rough conductors and dielectrics sample microfacet normals from the visible normal distribution (Heitz 2018) with exact Smith height-correlated masking-shadowing ($G_2$) and Schlick Fresnel. When `BM_PBR_MAT_MULTISCATTER` is set, the Kulla-Conty compensation lobe $(1 - E(\mu_o))(1 - E(\mu_i)) / (\pi (1 - E_{\text{avg}}))$ restores full white-furnace energy conservation across all roughness values $\alpha \in [0.02, 1.0]$ and grazing angles.
- **Unbiased visibility-aware ReSTIR DI.** Spatial neighbor reuse deduplicates candidate pixels and evaluates the exact visibility-included target $\hat{p}_q(y_i)$ for every neighbor's sample under the generalized balance heuristic, preventing occluded neighbors from introducing dark-edge bias while dramatically cutting variance on 1,024–4,096 emissive lights.
- **Halo-aware 128-byte-disjoint `BM_PBR_HETERO`.** Every split row aligns all output buffers to 128-byte cache-line boundaries so the CPU and GPU never write to the same cache line. For spatial stencil operations (`restir_di` and `svgf_denoise`), the calibrated split solves $(f + h_{\text{frac}})/r_g + L/W = (1 - f + h_{\text{frac}})/r_c$ and accounts for true halo-inclusive row work; when the duplicate halo fraction makes splitting slower than GPU-alone (`f + h_frac >= 0.985` or `h_frac >= 0.45`), `BM_PBR_HETERO` automatically runs whole on the GPU while still recalibrating every 64 calls.
- **Scratch atomicity and lifetime safety.** Every `_encode` call validates all arguments and reserves/populates its `MTLSharedEvent`-gated scratch slot before opening a compute command encoder, so any error leaves the caller's `MTLCommandBuffer` untouched. No `addCompletedHandler` callback is registered anywhere; CPU per-thread BVH scratch is reclaimed via a `pthread_key_t` destructor, and cached CPU tables are released via `__attribute__((destructor))`.
- **Status priority.** First match wins: `BM_ERR_ARG` (NULL handle/pointer or foreign command buffer), `BM_ERR_RANGE` (out-of-range dimensions, counts, enums, or parameters), `BM_ERR_ARG` (`MTLStorageModePrivate` buffer under `BM_PBR_CPU` or `BM_PBR_HETERO`, short buffer, misaligned offset, 32-bit offset wraparound, or input/output overlap), `BM_ERR_NONFINITE` (non-finite or out-of-range vertex, camera, or material field).

## Physical & Mathematical Verification Proofs

`tests/test_pbr.m` verifies every physical conservation law, analytical solution, BVH invariant, Metal kernel, single-command-buffer encoder, and concurrency contract. `test_pbr` (CPU) and `pbr_hw` (Metal) pass under Release, Debug, ASan+UBSan (`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1`), and TSan (`TSAN_OPTIONS=halt_on_error=1`) with zero warnings and zero sanitizer reports.

| Property | What the test checks | Result |
|---|---|---|
| Philox-4x32-10 RNG | Golden reference vectors, stream independence across counter/key coordinates, empirical mean (`0.5`), variance (`1/12`), and 16-bin chi-squared uniformity | Exact golden vectors, uniform |
| GGX directional albedo LUT | $E(\mu, \alpha) \in (0, 1]$, monotonic decrease in roughness $\alpha$ and in hemispherical average $E_{\text{avg}}(\alpha)$, direct Monte Carlo integration parity | Pass |
| Walker alias table | Exact probability reconstruction (`prob_i = P_i / \sum P`) over skewed power distributions and empirical sampling frequency agreement | Pass |
| BVH2 structural & brute-force parity | `bm_pbr_bvh_check` across 1 to 40,000 triangles (crossing the parallel cutover) + negative corruption detection (bad box, duplicate leaf, cycle, deep path) + 100% brute-force $O(N_{\text{tri}})$ ray parity (SAH CPU and Karras LBVH GPU up to 65,536 triangles) | 0 mismatches |
| White Furnace energy conservation | Uniform `1.0` environment radiance on Lambertian, single-scatter GGX, and Kulla-Conty multiscatter conductors across $\alpha \in [0.02, 1.0]$ and grazing $\cos\theta_o \in [0.05, 1.0]$ | Single-scatter $\le 1.0$, multiscatter $= 1.0 \pm 0.015$ |
| Analytical Nusselt square irradiance & MIS | Exact closed-form area-light irradiance $E = \frac{2 L_e}{\pi}\left(\frac{a}{\sqrt{a^2+h^2}}\arctan\frac{a}{\sqrt{a^2+h^2}}\right)$, $O(1/\sqrt{N})$ Monte Carlo error decay, and Veach MIS variance strictly below both NEE-only and BSDF-only | Exact analytical convergence, MIS wins |
| ReSTIR DI unbiasedness & variance | 4,096 occluded area lights: temporal + spatial ReSTIR mean matches brute-force NEE reference without dark-edge bias and cuts MSE by $> 5\times$ | Unbiased, $> 5\times$ MSE reduction |
| Multi-bounce path tracing | White Furnace closed enclosure, analytical parallel-plane radiosity series $\rho/(1-\rho)$ for two albedos, exact mirror reflection law across shared quad diagonals, and symmetric Cornell-box left/right invariance | Exact physical limits |
| À-Trous SVGF denoising | Constant-field preservation to $< 10^{-5}$, zero color bleeding across orthogonal normal and depth discontinuities, and $> 4\times$ MSE drop on noisy scenes | Pass |
| Status priority & private buffers | Every error class in priority order on CPU and Metal; strict `MTLStorageModePrivate` matrix (`CPU`/`HETERO` reject `BM_ERR_ARG`, `GPU`/`AUTO` accept) | Pass |
| Metal parity & HETERO splits | CPU vs `GPU`, `AUTO`, `HETERO`, and fixed `0.01 / 0.5 / 0.99` 128-byte-disjoint splits across aligned, odd, and tiny shapes; 66 consecutive `info == NULL` calls exercising call-32 probe and call-64 recalibration | Pass |
| Single-CB `_encode` chaining | All 6 `_encode` APIs chained in one `MTLCommandBuffer` at 4-byte offsets (`off4 = 4`) surrounded by `0xA5` guard canaries, 10 command buffers in flight, and pre-encoder OOM/error atomicity | Canaries intact, 0 errors |
| Concurrency | 4 host threads sharing CPU worker pool; 4 callers concurrently sharing `BM_PBR_GPU` and `BM_PBR_HETERO` handles | 0 TSan reports |

## Head-to-Head `bm vs` Benchmarks (Hot & Cold)

Apple ships no standalone BVH2 builder, GGX-VNDF MIS integrator, ReSTIR DI resampler, or multi-bounce path tracer in Accelerate or MPS, and `MTLAccelerationStructure` is excluded from `libbaremetal.dylib`. Each case therefore races the fastest passing baseline built from what Apple ships: zero-malloc 10-core GCD C/NEON ports of the exact same algorithms for all six cases, plus five compiled `MPSGraph` implementations (`exL1`, `exL0`, `L1`, `L0`, and `.ev` event wait on the fastest) of the full 5-level À-Trous SVGF filter in `pbr.hetero.svgf_denoise.f32`.

Every timed run checks both sides against an independent reference before timing (`bm_pbr_bvh_check` + 128 brute-force ray probes for `build_bvh`; exact triangle ID and hit distance for `trace_primary`; per-pixel radiance parity for `direct_mis`, `restir_di`, `pathtrace`, and `svgf_denoise`). All tables below were collected with `bm vs <case> --cold --reps 3` under the hardware lock with `info = NULL` inside every timed loop. Ratios above `1.0x` mean ours is faster. Verification is live: running `--corrupt ours` and `--corrupt base` across all six cases triggers immediate failure and exits `1` on **12 of 12** runs.

| Case | Operation | Fastest Apple baseline | Hot ratio | Cold ratio |
|---|---|---|---:|---:|
| `gpu.pbr.build_bvh.f32` | BVH2 build (`65K–1M` tris) | `gcd.10T.sah` | **10.82x to 28.79x** | **6.51x to 29.48x** |
| `pbr.hetero.trace_primary.f32` | Primary BVH2 ray trace | `gcd.10T.neon` | **3.36x to 4.57x** | **4.24x to 4.71x** |
| `pbr.hetero.direct_mis.f32` | Direct GGX-VNDF MIS | `gcd.10T.mis` | **3.05x to 9.34x** | **6.34x to 8.91x** |
| `pbr.hetero.restir_di.f32` | ReSTIR DI (`1K–4K` lights) | `gcd.10T.restir` | **11.65x to 15.45x** | **11.68x to 12.85x** |
| `pbr.hetero.pathtrace.f32` | Multi-bounce path tracing | `gcd.10T.path` | **4.74x to 5.85x** | **4.77x to 5.92x** |
| `pbr.hetero.svgf_denoise.f32` | 5-level À-Trous SVGF | `gcd.10T.svgf` (beats `mpsg.*`) | **10.46x to 10.74x** | **10.45x to 10.98x** |

### `gpu.pbr.build_bvh.f32`: BVH2 construction

Sizes are triangle counts (`n_tri`).

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `65536` | `gcd.10T.sah` | 5.088 | 0.470 | **10.815x** | 4.878 | 0.749 | **6.511x** | `bvh_check=ok depth=21 probe_miss=0/128` | pass |
| `262144` | `gcd.10T.sah` | 19.537 | 0.786 | **24.855x** | 20.103 | 1.003 | **20.035x** | `bvh_check=ok depth=23 probe_miss=0/128` | pass |
| `524288` | `gcd.10T.sah` | 40.021 | 1.536 | **26.060x** | 42.448 | 1.636 | **25.951x** | `bvh_check=ok depth=24 probe_miss=0/128` | pass |
| `1048576` | `gcd.10T.sah` | 81.946 | 2.847 | **28.788x** | 85.497 | 2.900 | **29.484x** | `bvh_check=ok depth=25 probe_miss=0/128` (`57.5 GB/s`) | pass |

### `pbr.hetero.trace_primary.f32`: Primary ray tracing into G-buffer

Sizes are `width x height x n_tri`.

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `1280x720x65536` | `gcd.10T.neon` | 24.148 | 7.197 | **3.355x** | 24.044 | 5.209 | **4.616x** | `id_miss=0 nan=0 max_dt=0.00e+00` | pass |
| `1920x1080x65536` | `gcd.10T.neon` | 49.428 | 10.913 | **4.529x** | 46.801 | 9.940 | **4.708x** | `id_miss=0 nan=0 max_dt=0.00e+00` | pass |
| `1920x1080x262144` | `gcd.10T.neon` | 74.410 | 17.055 | **4.363x** | 76.723 | 17.012 | **4.510x** | `id_miss=0 nan=0 max_dt=0.00e+00` | pass |
| `2560x1440x262144` | `gcd.10T.neon` | 124.118 | 27.184 | **4.566x** | 118.486 | 27.962 | **4.237x** | `id_miss=0 nan=0 max_dt=0.00e+00` | pass |

### `pbr.hetero.direct_mis.f32`: Direct illumination with GGX-VNDF and Veach MIS

Sizes are `width x height x n_light` (1 spp).

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `1280x720x64` | `gcd.10T.mis` | 17.445 | 5.712 | **3.054x** | 24.161 | 3.064 | **7.886x** | `max_abs=9.54e-07 bad=0 mean=0.3684` | pass |
| `1920x1080x64` | `gcd.10T.mis` | 39.044 | 4.326 | **9.025x** | 38.986 | 6.150 | **6.339x** | `max_abs=1.01e-06 bad=0 mean=0.3688` (`53.7 GB/s`) | pass |
| `1920x1080x256` | `gcd.10T.mis` | 39.966 | 6.280 | **6.364x** | 41.965 | 6.242 | **6.723x** | `max_abs=2.83e-07 bad=0 mean=0.2806` | pass |
| `2560x1440x256` | `gcd.10T.mis` | 73.890 | 7.911 | **9.341x** | 70.357 | 7.900 | **8.906x** | `max_abs=3.43e-07 bad=0 mean=0.2803` (`52.2 GB/s`) | pass |

### `pbr.hetero.restir_di.f32`: Reservoir-based many-light direct illumination

Sizes are `width x height x n_light` (`M = 32` candidates, temporal + spatial reuse).

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `1280x720x1024` | `gcd.10T.restir` | 167.740 | 14.393 | **11.654x** | 167.847 | 14.369 | **11.681x** | `max_abs=0.00e+00 bad=0 mean=0.2575` | pass |
| `1920x1080x1024` | `gcd.10T.restir` | 412.471 | 31.500 | **13.094x** | 389.604 | 31.445 | **12.390x** | `max_abs=0.00e+00 bad=0 mean=0.2576` | pass |
| `1920x1080x4096` | `gcd.10T.restir` | 646.860 | 41.879 | **15.446x** | 412.457 | 32.441 | **12.714x** | `max_abs=0.00e+00 bad=0 mean=0.2519` | pass |
| `2560x1440x4096` | `gcd.10T.restir` | 745.158 | 59.310 | **12.564x** | 725.240 | 56.451 | **12.847x** | `max_abs=0.00e+00 bad=0 mean=0.2519` | pass |

### `pbr.hetero.pathtrace.f32`: Multi-bounce Monte Carlo path tracing

Sizes are `width x height x max_bounces` (1 spp).

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `640x480x4` | `gcd.10T.path` | 18.816 | 3.972 | **4.737x** | 18.405 | 3.672 | **5.012x** | `max_abs=1.28e-04 bad=0 mean=1.1238` | pass |
| `1280x720x4` | `gcd.10T.path` | 51.639 | 9.635 | **5.360x** | 50.540 | 8.530 | **5.925x** | `max_abs=2.33e-04 bad=0 mean=1.0342` | pass |
| `1920x1080x4` | `gcd.10T.path` | 110.613 | 18.902 | **5.852x** | 109.857 | 18.901 | **5.812x** | `max_abs=2.44e-04 bad=0 mean=1.0319` | pass |
| `1920x1080x8` | `gcd.10T.path` | 116.924 | 24.435 | **4.785x** | 116.830 | 24.501 | **4.768x** | `max_abs=1.06e-03 bad=0 mean=1.0714` | pass |

### `pbr.hetero.svgf_denoise.f32`: 5-level À-Trous SVGF denoiser

Sizes are `width x height` (5 À-Trous wavelet levels).

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `1280x720` | `gcd.10T.svgf` | 59.466 | 5.667 | **10.493x** | 59.135 | 5.660 | **10.447x** | `max_abs=4.77e-05 bad=0 mean=0.8607` | pass |
| `1920x1080` | `gcd.10T.svgf` | 133.035 | 12.722 | **10.457x** | 133.129 | 12.736 | **10.453x** | `max_abs=1.93e-04 bad=0 mean=0.8589` | pass |
| `2560x1440` | `gcd.10T.svgf` | 240.883 | 22.424 | **10.742x** | 243.881 | 22.413 | **10.881x** | `max_abs=7.44e-05 bad=0 mean=0.8575` | pass |
| `3840x2160` | `gcd.10T.svgf` | 556.765 | 52.175 | **10.671x** | 556.271 | 50.654 | **10.982x** | `max_abs=2.67e-05 bad=0 mean=0.8587` | pass |

All five `MPSGraph` 5-level À-Trous SVGF variants (`exL1`, `exL0`, `L1`, `L0`, `.ev`) passed verification (`max_abs <= 1.93e-04`) at every resolution up to 4K (`3840x2160`) but were slower than both `gcd.10T.svgf` and our engine (hot, fastest `MPSGraph` variant): `1280x720` `mpsg.exL1.ev` `112.3 ms` (`19.8x` slower than ours), `1920x1080` `mpsg.L0.ev` `276.5 ms` (`21.7x` slower), `2560x1440` `mpsg.L0.ev` `520.4 ms` (`23.2x` slower), `3840x2160` `mpsg.L0` `1229 ms` (`23.6x` slower hot; `1225 ms`, `24.2x` slower cold).

## 20-Shape Random Survey (`seed=157`)

Twenty random shapes drawn by `splitmix64(157)` cycling through all six operations: `build_bvh` (`38K–181K` tris), `trace_primary` (`688x368` to `1520x960`, `20K–61K` tris), `direct_mis` (`44–101` lights, `1–4` spp), `restir_di` (`765–1901` lights, `M = 13..27`), `pathtrace` (`2–8` bounces), and `svgf_denoise` (`3–4` levels). Each shape measures the 10-core CPU median of 5 calls, `BM_PBR_GPU` median of 5 after 3 warm-ups, and a fresh `BM_PBR_HETERO` handle median of 5 after 10 calibration calls (`info = NULL` in every timed loop), followed by 6 `info != NULL` calls to inspect the converged GPU/CPU row split. Every GPU and HETERO output is verified directly against the CPU output.

| # | Operation | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | HETERO/CPU | split (gpu/cpu) | Check (GPU, HETERO) | Result |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `build_bvh` | `n_tri=121856` | 10.576 | 1.545 | 0.582 | **18.17x** | `121856/0` | `bvh=ok/ok d=23` | PASS |
| 2 | `trace_primary` | `1520x960 tri=20480` | 24.394 | 3.876 | 3.504 | **6.96x** | `830/130` | `id=0/0 dt=0.0e+00/0.0e+00` | PASS |
| 3 | `direct_mis` | `1248x656 L=70 spp=3` | 164.813 | 21.273 | 19.604 | **8.41x** | `586/70` | `max=0.0e+00/0.0e+00` | PASS |
| 4 | `restir_di` | `592x640 L=1901 M=14` | 80.713 | 15.800 | 13.736 | **5.88x** | `560/80` | `max=0.0e+00/0.0e+00` | PASS |
| 5 | `pathtrace` | `544x464 b=8` | 69.330 | 13.953 | 11.844 | **5.85x** | `390/74` | `max=0.0e+00/0.0e+00` | PASS |
| 6 | `svgf_denoise` | `2176x560 lvl=4` | 64.183 | 6.368 | 6.360 | **10.09x** | `560/0` | `max=1.2e-07/1.2e-07` | PASS |
| 7 | `build_bvh` | `n_tri=181248` | 7.969 | 1.061 | 0.705 | **11.30x** | `181248/0` | `bvh=ok/ok d=25` | PASS |
| 8 | `trace_primary` | `896x832 tri=61440` | 13.782 | 2.334 | 2.054 | **6.71x** | `715/117` | `id=0/0 dt=0.0e+00/0.0e+00` | PASS |
| 9 | `direct_mis` | `1632x1088 L=101 spp=4` | 440.878 | 57.332 | 51.647 | **8.54x** | `961/127` | `max=0.0e+00/0.0e+00` | PASS |
| 10 | `restir_di` | `592x512 L=905 M=13` | 56.987 | 11.481 | 10.196 | **5.59x** | `467/45` | `max=0.0e+00/0.0e+00` | PASS |
| 11 | `pathtrace` | `1184x448 b=4` | 123.507 | 19.609 | 17.212 | **7.18x** | `400/48` | `max=0.0e+00/0.0e+00` | PASS |
| 12 | `svgf_denoise` | `544x800 lvl=3` | 18.042 | 2.148 | 1.903 | **9.48x** | `800/0` | `max=1.8e-07/1.8e-07` | PASS |
| 13 | `build_bvh` | `n_tri=38912` | 5.756 | 0.280 | 0.275 | **20.93x** | `38912/0` | `bvh=ok/ok d=22` | PASS |
| 14 | `trace_primary` | `688x368 tri=44032` | 4.888 | 0.966 | 0.866 | **5.64x** | `306/62` | `id=0/0 dt=0.0e+00/0.0e+00` | PASS |
| 15 | `direct_mis` | `1136x784 L=44 spp=1` | 63.995 | 8.115 | 7.315 | **8.75x** | `710/74` | `max=0.0e+00/0.0e+00` | PASS |
| 16 | `restir_di` | `336x736 L=765 M=27` | 65.863 | 11.028 | 11.036 | **5.97x** | `662/74` | `max=0.0e+00/0.0e+00` | PASS |
| 17 | `pathtrace` | `768x640 b=2` | 86.568 | 10.814 | 9.706 | **8.92x** | `581/59` | `max=0.0e+00/0.0e+00` | PASS |
| 18 | `svgf_denoise` | `768x976 lvl=4` | 40.581 | 3.940 | 3.932 | **10.32x** | `976/0` | `max=9.5e-07/9.5e-07` | PASS |
| 19 | `build_bvh` | `n_tri=91136` | 7.344 | 1.312 | 0.794 | **9.25x** | `91136/0` | `bvh=ok/ok d=23` | PASS |
| 20 | `trace_primary` | `1008x992 tri=40960` | 17.995 | 2.994 | 2.627 | **6.85x** | `855/137` | `id=0/0 dt=0.0e+00/0.0e+00` | PASS |

**20/20 PASS.** Geometric mean across the 20 shapes: **GPU alone `7.09x`** vs 10-core CPU, **`BM_PBR_HETERO` `8.43x`** vs 10-core CPU (`+19%` faster than GPU alone). `BM_PBR_HETERO` beat the CPU on all 20 shapes (`5.59x` to `20.93x`), beat GPU alone on 19 of 20 shapes (and tied within 0.07% on shape 16), and automatically selected GPU-alone on the 3–4 level SVGF shapes where the À-Trous halo outweighs CPU parallelism.

## 30-Second Sustained Holds

Each workload ran back to back on one context for 30 seconds after 16 warm-up calls with `info = NULL`. `w0..w5` report call throughput in consecutive 5-second windows, `Kept (w5/w0)` measures sustained throughput retention, and `p50`/`p95` report per-call wall latencies over the entire hold.

| Workload | Shape | Mode | Calls | `w0..w5` (calls/s) | Kept (`w5/w0`) | `p50` (ms) | `p95` (ms) | Errors |
|---|---|---|---:|---|---:|---:|---:|---:|
| BVH2 LBVH build | `1048576 tris` | GPU | 8267 | `274.6, 275.0, 274.0, 276.4, 276.0, 277.4` | **101.0%** | 3.586 | 3.861 | 0 |
| Primary ray trace | `1920x1080, 65536 tris` | HETERO | 5304 | `167.8, 178.0, 178.6, 178.2, 180.8, 177.4` | **105.7%** | 5.543 | 6.019 | 0 |
| Direct MIS (GGX-VNDF) | `1920x1080, 64 lights, 1 spp` | HETERO | 1767 | `60.4, 60.2, 59.2, 58.4, 57.8, 57.4` | **95.0%** | 17.061 | 17.451 | 0 |
| ReSTIR DI (`M=32`) | `1280x720, 1024 lights` | HETERO | 756 | `26.2, 22.6, 25.0, 26.0, 25.6, 25.8` | **98.5%** | 38.653 | 39.888 | 0 |
| Path tracing (4 bounces) | `1280x720, 4 bounces, 1 spp` | HETERO | 836 | `28.0, 28.2, 26.2, 27.6, 28.4, 28.8` | **102.9%** | 34.932 | 37.690 | 0 |
| SVGF 5-level À-Trous | `1920x1080, 5 levels` | HETERO | 2302 | `77.0, 78.4, 78.2, 78.4, 78.0, 70.4` | **91.4%** | 12.762 | 15.280 | 0 |

All 19,232 sustained calls returned `BM_OK` with 0 errors and sustained 91.4%–105.7% throughput across three minutes of continuous combined GPU and 10-core CPU load.

## Quick Usage

### Pure C11 CPU API

```c
#include <baremetal/pbr.h>

// Build a 16-bin SAH BVH2 and Walker light alias table over n_tri triangles.
uint32_t n_nodes = 0, n_light = 0;
float light_power = 0.0f;
bm_status st = bm_cpu_pbr_build_bvh_f32(n_tri, raw_tris, tri_mats,
                                        nodes, packed_tris, perm, &n_nodes,
                                        NULL);
st = bm_pbr_lights_build(n_tri, raw_tris, tri_mats, n_mat, mats,
                         lights, max_lights, &n_light, &light_power);

bm_pbr_scene scene = {
    .n_tri = n_tri, .n_nodes = n_nodes, .n_mat = n_mat, .n_light = n_light,
    .nodes = nodes, .tris = packed_tris, .mats = mats, .lights = lights,
    .light_power = light_power, .env = {0.05f, 0.06f, 0.08f},
};

// Trace primary rays -> ReSTIR DI -> 5-level A-Trous SVGF denoise.
bm_pbr_restir_cfg rcfg = bm_pbr_restir_cfg_default();
bm_pbr_svgf_cfg scfg = bm_pbr_svgf_cfg_default();
st = bm_cpu_pbr_trace_primary_f32(&scene, &view, NULL, gbuf, NULL);
st = bm_cpu_pbr_restir_di_f32(&scene, &view, &rcfg, gbuf, NULL, NULL,
                              res_out, noisy_rad, NULL);
st = bm_cpu_pbr_svgf_denoise_f32(view.width, view.height, &scfg, noisy_rad,
                                 gbuf, NULL, NULL, hist_out, clean_rad, NULL);
```

### Single-Command-Buffer GPU Chaining (`build_bvh -> trace -> ReSTIR -> SVGF`)

```objc
#import <Metal/Metal.h>
#include <baremetal/pbr.h>

id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
id<MTLCommandQueue> q = [dev newCommandQueue];
bm_gpu_pbr *ctx = NULL;
bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                  BM_PBR_GPU, &ctx, NULL, 0);

bm_pbr_restir_cfg rcfg = bm_pbr_restir_cfg_default();
bm_pbr_svgf_cfg scfg = bm_pbr_svgf_cfg_default();

// Chain the entire frame into one MTLCommandBuffer with zero host stalls.
id<MTLCommandBuffer> cb = [q commandBuffer];
bm_gpu_pbr_build_bvh_f32_encode(ctx, (__bridge void *)cb, n_tri,
    (__bridge void *)raw_tri_buf, 0, (__bridge void *)raw_mat_buf, 0,
    (__bridge void *)nodes_buf, 0, (__bridge void *)tris_buf, 0,
    (__bridge void *)perm_buf, 0);
bm_gpu_pbr_trace_primary_f32_encode(ctx, (__bridge void *)cb, &gscene, &view,
    NULL, 0, (__bridge void *)gbuf_buf, 0);
bm_gpu_pbr_restir_di_f32_encode(ctx, (__bridge void *)cb, &gscene, &view,
    &rcfg, (__bridge void *)gbuf_buf, 0, NULL, 0, NULL, 0,
    (__bridge void *)res_buf, 0, (__bridge void *)noisy_buf, 0);
bm_gpu_pbr_svgf_denoise_f32_encode(ctx, (__bridge void *)cb,
    view.width, view.height, &scfg, (__bridge void *)noisy_buf, 0,
    (__bridge void *)gbuf_buf, 0, NULL, 0, NULL, 0,
    (__bridge void *)hist_buf, 0, (__bridge void *)out_buf, 0);
[cb commit];
[cb waitUntilCompleted];
bm_gpu_pbr_free(ctx);
```

Each `_encode` call validates all inputs and reserves its `MTLSharedEvent`-recycled scratch slot before opening a compute encoder, never waits on the host, and installs no completion handlers.

## Known Limits

- **Scene & image limits:** Up to `BM_PBR_MAX_TRIS` (`4,194,304`) triangles, `BM_PBR_MAX_MATERIALS` (`65,536`) materials, `BM_PBR_MAX_LIGHTS` (`1,048,576`) emissive triangles, `BM_PBR_MAX_DIM` (`16,384`) per axis, `BM_PBR_MAX_PIXELS` (`33,554,432`) pixels, `BM_PBR_MAX_SPP` (`4,096`), and `BM_PBR_MAX_BOUNCES` (`8`). Vertex and camera coordinates must lie within `[-1e6, 1e6]`; GGX roughness $\alpha$ must lie in `[0.02, 1.0]`.
- **Threads:** `params->threads` above `16` returns `BM_ERR_RANGE`; `0` selects all performance cores.
- **Private buffers:** Accepted by every `_encode` API and by synchronous `BM_PBR_GPU` / `BM_PBR_AUTO` handles; rejected with `BM_ERR_ARG` under `BM_PBR_CPU` and `BM_PBR_HETERO` because the CPU cannot read `MTLStorageModePrivate` memory.
- **HETERO row alignment & halos:** Row splitting requires a positive row stride step where every output buffer aligns to 128 bytes; images with incompatible widths run whole on one device. For spatial stencil operations (`restir_di`, `svgf_denoise`), small images or deep À-Trous levels where the duplicate halo dominates automatically run whole on the GPU.
- **Subnormal flushing:** The CPU and Metal GPU use identical math and polynomial approximations, but Apple Metal GPUs flush subnormal `float32` intermediates to zero; grazing microfacet evaluations or near-zero radiances can differ by `~1e-7` to `1e-4` when a subnormal intermediate is flushed.
- **Calibration keying:** `BM_PBR_HETERO` split tables key by operation, dimensions, triangle/light/spatial/bounce parameters, thread count, and whether `info != NULL`. Always pass `info = NULL` inside timed rendering loops so calibration shares the hot `MTLSharedEvent` path rather than waiting on `waitUntilCompleted`.
