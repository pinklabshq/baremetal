# Computational Seismology, 3D FDTD, RTM, Eikonal & Kirchhoff Migration (`geo`)

Whole-machine baremetal computational seismology engine for Apple M4 Pro (`Mac16,7`, 10 performance cores + 4 efficiency cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming references). All production algorithms inside `libbaremetal.dylib` run directly on 10-core normal-mode ARM64 NEON (`src/cpu_geo.c`), runtime-compiled `MTLMathModeSafe` Metal compute shaders (`src/gpu_geo.m`), and zero-copy unified-memory concurrent GPU + CPU execution (`BM_GEO_HETERO`), with zero dependencies on Apple Accelerate, MPS, MPSGraph, BNNS, vDSP, vForce, or CoreML.

Public API: [`include/baremetal/geo.h`](../include/baremetal/geo.h).

## Architecture

1. **8th-Order 3D Acoustic Wave FDTD with CFS-CPML (`bm_{cpu,gpu}_geo_acoustic_fdtd_f32` + `_encode`):**
   - Evolves $\partial_{tt} u = v_p^2(x)\,\nabla^2 u + f(x, t)$ across $n_{\text{shots}} \ge 1$ shots sharing $v_p(x)$ using 8th-order central finite differences (`c0 = -205/72, c1 = 8/5, c2 = -1/5, c3 = 8/315, c4 = -1/560`), 2nd-order leapfrog time stepping, and face-compact Pasalic-McGarry CFS-CPML absorbing strips (`psi` and `zeta` stored exclusively on the six thin boundary faces rather than full volumes).
   - CPU path uses 4-wide ARM64 NEON FMA interior row loops across the 10-core thread pool (`bm_sme_pool_run`).
   - Metal GPU path uses 2.5D Z-streaming (`16×16` threadgroups, `24×24` threadgroup SRAM XY halo tiles, 9-plane Z register queue) with all time steps, source injections, receiver trace extractions, and overflow-proof scaled summaries encoded inside **one** `MTLCommandBuffer`.

2. **3D Virieux Staggered-Grid Elastic Velocity-Stress FDTD (`bm_{cpu,gpu}_geo_elastic_fdtd_f32` + `_encode`):**
   - Evolves the 9-field isotropic velocity-stress system $(v_x, v_y, v_z, \sigma_{xx}, \sigma_{yy}, \sigma_{zz}, \sigma_{xy}, \sigma_{xz}, \sigma_{yz})$ in Structure-of-Arrays float32 layout using 4th-order Levander staggered differences (`d1 = 9/8, d2 = -1/24`), heterogeneous Lamé $(\lambda, \mu)$ and buoyancy $1/\rho$ media, overflow-safe scaled 4-point harmonic shear averages, optional $z = 0$ zero-traction free surface (`BM_GEO_ELASTIC_FREE_SURFACE_TOP`), explosive or directional force sources, and 6-plane face-compact CPML in **one** `MTLCommandBuffer`.
   - Metal GPU path streams $Z$ slabs through `16×16` threadgroups with padded `16×20`, `20×16`, and `20×20` threadgroup SRAM stress/velocity tiles and Z register queues.

3. **Boundary-Reconstructed Reverse-Time Migration & Adjoint-State FWI (`bm_{cpu,gpu}_geo_rtm_f32` + `_encode`):**
   - Runs forward source wavefield propagation while storing only 4-cell boundary strips around the interior $[p_x, n_x-p_x)\times[p_y, n_y-p_y)\times[p_z, n_z-p_z)$ ($O(N_t N^2)$ memory instead of $O(N_t N^3)$ full-volume history).
   - Reconstructs the source wavefield backward in time alongside receiver adjoint propagation and accumulates zero-lag cross-correlation with source-illumination normalization, unnormalized exact discrete Born adjoint (`BM_GEO_RTM_UNNORMALIZED`), or FWI second-time-derivative sensitivity (`BM_GEO_RTM_FWI_GRAD`) inside **one** `MTLCommandBuffer`.

4. **3D Upwind Godunov Eikonal First-Arrival Travel-Time Solver (`bm_{cpu,gpu}_geo_eikonal3d_f32` + `_encode`):**
   - Solves $|\nabla T(x)| = s(x)$ ($s > 0$) with arbitrary multi-source initial times and optional $3\times 3\times 3$ source-neighborhood pinning (`BM_GEO_EIKONAL_INIT_NEIGHBORHOOD`).
   - CPU path executes block-plane parallel ($16\times 16\times 16$ blocks along anti-diagonal hyperplanes) 8-octant Fast Sweeping with cancellation-free shifted quadratic discriminants.
   - Metal GPU path runs a single-command-buffer red-black $8\times 8\times 8$ threadgroup-SRAM brick-active Block-FIM solver where each of the 256 threads owns one red and one black cell (100% SIMD utilization), with GPU-side indirect-dispatch convergence exit (`converged = 1` vs error `2`).

5. **Whole-Machine 3D Kirchhoff Pre-Stack Depth Migration (`bm_{cpu,gpu}_geo_kirchhoff_f32` + `_encode`):**
   - Accumulates diffraction-stack depth images using straight-ray RMS velocity (`BM_GEO_TT_STRAIGHT_RAY`) or precomputed travel-time tables (`BM_GEO_TT_TABLES`), linear or Catmull-Rom cubic trace interpolation, obliquity and 3D geometric spreading weights, and cosine aperture tapering.
   - Metal GPU stages 64 traces per threadgroup SRAM tile; CPU processes Z slabs with 4-wide NEON vectorization.

6. **Whole-Machine Unified-Memory `BM_GEO_HETERO` & Composability:**
   - Splits Kirchhoff Z-slabs and multi-shot acoustic wavefield batches concurrently across the 20-core Metal GPU and 10-core NEON CPU on strict 128-byte cache-line-disjoint boundaries, with per-shape cost-keyed adaptive calibration, `frac <= 0.0` CPU routing, and 64-call periodic recalibration.
   - All five `_encode` APIs accept `MTLStorageModePrivate` and `MTLStorageModeShared` buffers at arbitrary 4-byte-aligned offsets (`off = 4`), recycle temporary scratch via a per-slot `MTLSharedEvent` pool with zero completion handlers, and write deterministic `BM_ERR_NONFINITE > BM_ERR_RANGE` status codes into optional 16-byte GPU summary buffers.

## Verification Proofs (`tests/test_geo.m`)

Every algorithm is verified against independent pure-`double` references (`rel_l2 < 1e-4`), analytical seismology solutions, strict private-buffer matrices, single-command-buffer 5-op `_encode` chains at `off4 = 4` with `0xA5` guard canaries, extreme `0.01 / 0.99` hetero splits, 68-call adaptive recalibration with `info == NULL`, `1e20f` / `1e-35f` scaled GPU summary reductions, and 4-thread CPU + 4-caller shared-handle GPU/HETERO/`_encode` ThreadSanitizer tests.

| Proof | Exact Analytical / Discrete Target | Measured Result |
|---|---|---|
| 3D Acoustic Green's function (`r1=70m, r2=130m`) | $t_1 = 0.1150\text{ s}$, $t_2 = 0.1450\text{ s}$, $(r_1 u_1)/(r_2 u_2) = 1.0$, $u_k / G_k = 1.0$ | `t1 = 0.1151 s`, `t2 = 0.1447 s`, `(r1*u1)/(r2*u2) = 1.0002`, `u1/G1 = 0.9998`, `u2/G2 = 0.9996` |
| 3D CFS-CPML absorption (`44^3` vs `120^3` free space) | Reflection $< -50\text{ dB}$ | **`-62.77 dB`** (`max_err = 1.805e-13`, `peak = 2.484e-10`) |
| 3D Virieux elastic P/S separation (`vP=3000, vS=1500`) | $t_P = 0.1200\text{ s}$, $t_S = 0.1800\text{ s}$, $v_P/v_S = 2.000$ | `tP = 0.1214 s`, `tS = 0.1815 s`, `vP/vS = 1.980` |
| 3D Virieux $\mu = 0$ acoustic limit | $\max|\sigma_{xy,xz,yz}| = 0$, $\sigma_{xx}=\sigma_{yy}=\sigma_{zz}$ | `max_shear = 0.000e+00`, `max_aniso = 1.192e-07` (`max_norm = 5.515e+00`) |
| RTM boundary reconstruction vs full-volume `double` | `rel_l2 < 1e-4` with $O(N_t N^2)$ boundary strips | **`rel_l2 = 1.553e-07`** (`bnd_bytes = 113664`) |
| RTM discrete Born adjoint dot-product identity | $\langle \mathcal{F}\,\delta m, r \rangle = \langle \delta m, \mathcal{F}^* r \rangle$ (`rel_err < 1e-4`) | `-2.201165e-08` vs `-2.201164e-08` (**`rel_err = 8.197e-07`**) |
| RTM 2-layer reflector-depth recovery (`true z = 20`) | Peak within $\pm 1$ cell of interface | `imaged z = 19` (`peak = 6.082e-07`) |
| 3D Eikonal homogeneous Euclidean ($T = \|x - x_0\| / v$) | Exact on axes + $O(h)$ convergence (`24^3 -> 48^3`) | `axis_err = 8.285e-09`, `rel_l2(48^3) = 0.0431 < rel_l2(24^3) = 0.0649` |
| 3D Eikonal constant-gradient $v(z) = v_0 + gz$ `arccosh` | Closed-form $T = \frac{1}{g}\operatorname{arccosh}(1 + \frac{g^2 r^2}{2 v_0 v(z)})$ | `rel_l2 = 0.0332` |
| 3D Kirchhoff point-diffractor focusing (`16, 14, 18`) | Exact voxel `(16, 14, 18)`, `peak/rms > 10` | **`peak = (16, 14, 18)`**, **`peak/rms = 39.39`** |

## Head-to-Head Benchmarks (`bm vs --cold --reps 3`, Apple M4 Pro)

Every case checks 100% of output elements against independent pure-`double` references (`rel_l2` and `max_abs`, strict `&&`) and verifies `--corrupt ours` and `--corrupt base` both exit `1`. Baselines race Apple `MPSGraph` (`exL1/exL0/L1/L0` + `MTLSharedEvent` `.ev`), Apple Accelerate (`vDSP` / `vForce` + 10-core GCD), and zero-malloc 10-core GCD / sequential Fast Sweeping; the fastest passing baseline is shown for each size.

| Case | Size | Fastest Passing Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Cold Speedup | Ours Throughput |
|---|---|---|---:|---:|---:|---:|---:|
| `gpu.geo.acoustic_fdtd.f32` | `64x64x64x16` | `vdsp.gcd10` | 8.121 | 1.062 | **7.65x** | 5.34x | `63.2 GB/s` |
| `gpu.geo.acoustic_fdtd.f32` | `96x96x96x16` | `mpsg.exL0.ev` | 10.552 | 2.387 | **4.42x** | 4.80x | `94.9 GB/s` |
| `gpu.geo.acoustic_fdtd.f32` | `128x128x128x16` | `mpsg.exL1.ev` | 20.576 | 5.744 | **3.58x** | 3.57x | `93.5 GB/s` |
| `gpu.geo.acoustic_fdtd.f32` | `160x160x160x12` | `vdsp.gcd10` | 26.676 | 8.403 | **3.18x** | 3.20x | `93.6 GB/s` |
| `gpu.geo.elastic_fdtd.f32` | `48x48x48x16` | `gcd10` | 10.423 | 1.845 | **5.65x** | 5.59x | `92.1 GB/s` |
| `gpu.geo.elastic_fdtd.f32` | `64x64x64x16` | `mpsg.exL1.ev` | 29.810 | 4.497 | **6.63x** | 6.75x | `89.5 GB/s` |
| `gpu.geo.elastic_fdtd.f32` | `96x96x96x12` | `gcd10` | 46.866 | 11.594 | **4.04x** | 4.21x | `87.9 GB/s` |
| `gpu.geo.elastic_fdtd.f32` | `128x128x128x8` | `mpsg.L1.ev` | 88.914 | 17.166 | **5.18x** | 5.16x | `93.8 GB/s` |
| `gpu.geo.rtm.f32` | `48x48x48x16` | `mpsg.exL1.ev` | 15.744 | 2.035 | **7.74x** | 6.66x | `48.7 GB/s` |
| `gpu.geo.rtm.f32` | `64x64x64x16` | `mpsg.exL1` | 15.900 | 2.720 | **5.85x** | 4.81x | `86.4 GB/s` |
| `gpu.geo.rtm.f32` | `80x80x80x16` | `mpsg.exL1` | 16.579 | 4.327 | **3.83x** | 3.84x | `106.0 GB/s` |
| `gpu.geo.rtm.f32` | `96x96x96x12` | `mpsg.L1.ev` | 15.058 | 5.166 | **2.92x** | 2.91x | `115.1 GB/s` |
| `gpu.geo.eikonal3d.f32` | `48x48x48` | `gcd10.blk` | 4.974 | 0.737 | **6.75x** | 3.35x | `4.8 GB/s` |
| `gpu.geo.eikonal3d.f32` | `64x64x64` | `gcd10.blk` | 9.696 | 0.864 | **11.23x** | 8.12x | `9.7 GB/s` |
| `gpu.geo.eikonal3d.f32` | `96x96x96` | `gcd10.blk` | 39.642 | 1.925 | **20.60x** | 19.30x | `14.7 GB/s` |
| `gpu.geo.eikonal3d.f32` | `128x128x128` | `gcd10.blk` | 74.587 | 3.982 | **18.73x** | 18.47x | `16.9 GB/s` |
| `geo.hetero.kirchhoff.f32` | `32x32x64x256` | `vforce.gcd10` | 6.598 | 1.758 | **3.75x** | 3.77x | `0.45 GB/s` |
| `geo.hetero.kirchhoff.f32` | `48x48x64x512` | `vforce.gcd10` | 30.745 | 4.108 | **7.48x** | 7.41x | `0.42 GB/s` |
| `geo.hetero.kirchhoff.f32` | `64x64x64x1024` | `vforce.gcd10` | 100.562 | 14.577 | **6.90x** | 7.05x | `0.22 GB/s` |
| `geo.hetero.kirchhoff.f32` | `64x64x96x2048` | `vforce.gcd10` | 307.735 | 33.098 | **9.30x** | 9.50x | `0.16 GB/s` |
| `geo.hetero.acoustic_shots.f32` | `4x64x64x64x8` | `mpsg.exL0.ev` | 7.132 | 3.234 | **2.21x** | 2.20x | `41.5 GB/s` |
| `geo.hetero.acoustic_shots.f32` | `8x64x64x64x8` | `mpsg.exL1.ev` | 12.097 | 3.239 | **3.73x** | 3.85x | `82.9 GB/s` |
| `geo.hetero.acoustic_shots.f32` | `4x96x96x96x8` | `mpsg.L1.ev` | 19.066 | 6.749 | **2.83x** | 2.82x | `67.1 GB/s` |
| `geo.hetero.acoustic_shots.f32` | `8x96x96x96x8` | `mpsg.L0.ev` | 40.869 | 13.433 | **3.04x** | 2.83x | `67.4 GB/s` |

## Deterministic 20-Shape Random Survey (`seed=140`, `--reps 3`)

All 20 irregular non-default shapes across all six cases passed 100% pure-`double` verification and won every shape (`2.51x` to `21.22x`).

| # | Case | Size | Fastest Baseline | Base (ms) | Ours (ms) | Speedup |
|---:|---|---|---|---:|---:|---:|
| 1 | `gpu.geo.acoustic_fdtd.f32` | `56x48x80x6` | `vdsp.gcd10` | 2.282 | 0.666 | **3.43x** |
| 2 | `gpu.geo.acoustic_fdtd.f32` | `112x48x128x8` | `vdsp.gcd10` | 4.381 | 1.235 | **3.55x** |
| 3 | `gpu.geo.acoustic_fdtd.f32` | `48x112x72x12` | `vdsp.gcd10` | 5.866 | 1.161 | **5.05x** |
| 4 | `gpu.geo.acoustic_fdtd.f32` | `128x96x80x6` | `mpsg.exL0.ev` | 4.202 | 1.075 | **3.91x** |
| 5 | `gpu.geo.elastic_fdtd.f32` | `56x64x64x12` | `gcd10` | 13.435 | 3.332 | **4.03x** |
| 6 | `gpu.geo.elastic_fdtd.f32` | `96x72x40x12` | `gcd10` | 10.597 | 3.399 | **3.12x** |
| 7 | `gpu.geo.elastic_fdtd.f32` | `88x64x96x6` | `gcd10` | 14.728 | 3.979 | **3.70x** |
| 8 | `gpu.geo.rtm.f32` | `80x64x80x10` | `mpsg.exL0.ev` | 10.312 | 2.425 | **4.25x** |
| 9 | `gpu.geo.rtm.f32` | `48x48x80x14` | `mpsg.exL1` | 14.148 | 2.242 | **6.31x** |
| 10 | `gpu.geo.rtm.f32` | `80x72x40x14` | `mpsg.exL1` | 13.947 | 2.392 | **5.83x** |
| 11 | `gpu.geo.eikonal3d.f32` | `72x88x72` | `gcd10.blk` | 24.458 | 1.342 | **18.23x** |
| 12 | `gpu.geo.eikonal3d.f32` | `112x64x112` | `gcd10.blk` | 38.382 | 1.809 | **21.22x** |
| 13 | `gpu.geo.eikonal3d.f32` | `96x56x80` | `gcd10.blk` | 25.593 | 1.269 | **20.17x** |
| 14 | `geo.hetero.kirchhoff.f32` | `56x40x40x256` | `vforce.gcd10` | 8.541 | 1.601 | **5.34x** |
| 15 | `geo.hetero.kirchhoff.f32` | `56x64x80x512` | `vforce.gcd10` | 55.655 | 11.349 | **4.90x** |
| 16 | `geo.hetero.kirchhoff.f32` | `48x56x64x512` | `vforce.gcd10` | 33.539 | 4.313 | **7.78x** |
| 17 | `geo.hetero.kirchhoff.f32` | `64x48x64x512` | `vforce.gcd10` | 35.830 | 4.597 | **7.79x** |
| 18 | `geo.hetero.acoustic_shots.f32` | `8x88x64x72x10` | `mpsg.L1.ev` | 24.504 | 8.750 | **2.80x** |
| 19 | `geo.hetero.acoustic_shots.f32` | `6x88x64x64x8` | `mpsg.exL0.ev` | 12.704 | 3.522 | **3.61x** |
| 20 | `geo.hetero.acoustic_shots.f32` | `4x64x80x72x8` | `mpsg.exL0.ev` | 8.983 | 3.580 | **2.51x** |

## Sustained 30-Second Thermal Holds (Six 5-Second Windows)

Continuous back-to-back execution with `info == NULL` on Apple M4 Pro:

| Workload | Metric | W1 (0–5s) | W2 (5–10s) | W3 (10–15s) | W4 (15–20s) | W5 (20–25s) | W6 (25–30s) | Drift (W6 vs W1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GPU Acoustic FDTD (`128x128x128x16`) | Ideal GB/s (calls) | 101.07 (942) | 100.46 (936) | 100.43 (936) | 100.35 (935) | 100.41 (936) | 100.38 (935) | **-0.69%** |
| GPU Elastic FDTD (`96x96x96x12`) | Ideal GB/s (calls) | 87.49 (430) | 87.45 (430) | 87.42 (429) | 87.33 (429) | 87.32 (429) | 87.33 (429) | **-0.18%** |
| HETERO Kirchhoff PSDM (`64x64x64x1024`) | GFLOP/s (calls) | 1109.61 (450) | 1049.08 (425) | 1022.27 (415) | 1016.08 (412) | 1025.44 (416) | 1017.26 (412) | **-8.32%** |
| HETERO Acoustic Shots (`8x64x64x64x8`) | Ideal GB/s (calls) | 76.01 (1416) | 77.23 (1439) | 78.36 (1460) | 78.17 (1456) | 79.55 (1482) | 80.23 (1495) | **+5.56%** |
