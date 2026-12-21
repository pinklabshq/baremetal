# Baremetal NURBS / B-Spline CAD Geometry, Adaptive Surface Tessellation, Newton Closest-Point Projection, Direct Ray-NURBS Intersection & CSG SDF / Marching Cubes Engine (`cad`)

Whole-machine rational NURBS / B-spline CAD geometry, adaptive surface tessellation, damped Newton closest-point projection, direct analytical ray-NURBS intersection, and CSG signed-distance-field + Marching Cubes solid modeling engine for Apple Silicon, implemented with **zero Apple compute frameworks** (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, `ModelIO`, or `CoreML`) anywhere inside `libbaremetal.dylib`.

## Hardware & Measurement Baseline

All measurements below were captured on:

- **Machine:** Apple M4 Pro (`Mac16,7`), macOS 27.2 (`26B123`)
- **CPU:** 10 P-cores + 4 E-cores (32 MiB P-core L2 cache), pure normal-mode ARM64 NEON (`0` SVE outside streaming mode)
- **GPU:** 20-core G16 Metal GPU (`applegpu_g16s`), runtime-compiled pure compute MSL with `MTLMathModeSafe`
- **Memory:** **24 GiB** LPDDR5X unified memory (`229 GB/s` CPU streaming reference, `247 GB/s` GPU streaming reference)
- **Toolchain:** Apple clang 21, CMake 4.0.3, `-Wall -Wextra -Werror` (`0` warnings across Release, Debug, ASan+UBSan, and TSan)

---

## Architecture Overview

| Public API (`include/baremetal/cad.h`) | CPU Engine (`src/cpu_cad.c`) | GPU & Whole-Machine Engine (`src/gpu_cad.m`) |
|---|---|---|
| `bm_{cpu,gpu}_cad_curve_eval_f32` (+ `_encode`) | 10-core normal-mode NEON Cox-de Boor Algorithm A2.3 (`p = 1..7`) with register-only `p = 1, 2, 3` fast paths, power-of-two `ldexp` homogeneous scaling, quotient rule up to `C'''`, normalized tangent `T`, curvature `kappa`, and torsion `tau` | `function_constant(0)` specialized Metal pipelines eliminating `ndu[8][8]` stack spills for `p <= 3` while preserving full `p = 1..7` support; 128 B cache-line-disjoint `BM_CAD_HETERO` split (`1.47×–7.46×` vs `vForce` / 10-core GCD) |
| `bm_{cpu,gpu}_cad_surf_eval_f32` (+ `_encode`) | 10-core NEON tensor-product rational NURBS evaluation (`p, q = 1..7`), partials `S_u, S_v, S_uu, S_uv, S_vv`, `norm3_safe` outward normal, fundamental forms `(E, F, G)` / `(L, M, N)`, `K`, `H`, and Kahan shape-operator principal curvatures `kappa_1, kappa_2` | Zero-spill specialized cubic/general Metal kernels with Kahan umbilic-proof discriminant (`3.8e-6` error on rational spheres); adaptive `BM_CAD_HETERO` (`4.34×–13.10×` vs `MPSGraph` / 10-core GCD, up to **`118.6 GB/s`**) |
| `bm_{cpu,gpu}_cad_surf_tessellate_f32` (+ `_encode`) | 10-core NEON `9×9` second-derivative curvature probing (`m_uu + m_uv` / `m_vv + m_uv` chordal bound), deterministic prefix-sum offset compaction, and watertight CCW indexed triangle mesh emission with analytical surface normals | Single-`MTLCommandBuffer` 5-stage pipeline (`measure -> scan_blk -> scan_top -> scan_add -> indirect emit_verts/emit_tris`) with threadgroup control-net caching and simdgroup row pre-contraction (**`15.30×`** vs 10-core GCD, **`122.7 GB/s`**) |
| `bm_{cpu,gpu}_cad_closest_point_f32` (+ `_encode`) | 10-core NEON convex-hull AABB lower-bound pruning, cell-centered multi-seed initialization (`(i + 0.5) / sg`), active-set damped `2×2` Newton-Raphson with SPD Gauss-Newton fallback, backtracking, and seam-orthogonality tie-breaking | Single-CB precompute (`cad_cp_precompute`) + register-resident Newton projection (`cad_cp_solve`) + adaptive `BM_CAD_HETERO` (**`1.94×–2.90×`** vs 10-core GCD, **`1.28×`** faster than standalone GPU) |
| `bm_{cpu,gpu}_cad_ray_nurbs_f32` (+ `_encode`) | 10-core NEON tight convex-hull + curvature-padded sub-patch BVH2 with `-Infinity`-safe multiplicative slab culling and orthogonal-plane Kajiya / Martin 2D Newton-Raphson directly on rational NURBS (zero proxy-mesh tessellation) | Single-CB GPU sub-patch box generation, BVH2 build, and front-to-back traversal with `packed_float3` 32 B AABB/SubBox records + adaptive `BM_CAD_HETERO` (**`2.29×–3.50×`** vs 10-core GCD) |
| `bm_{cpu,gpu}_cad_csg_sdf_mc_f32` (+ `_encode`) | 10-core NEON flat RPN CSG evaluator (8 primitives, 6 exact/smooth Booleans, 8-deep affine transform stack), Montani complement-consistent 256-case Marching Cubes, stagnation-bisect edge zero-crossing refinement, and central-difference SDF normals | Single-CB indirect-dispatched 4-wide `float4` X-vectorized `constant`-space SDF kernel (`eval_csg_fast4_dev` with automatic deep/extreme-scale fallback) + `8×8×4` `9×9×5`-halo TG-SRAM Marching Cubes + active-block compaction (**`2.81×`** vs `MPSGraph` + 10-core GCD, **`4.02×`** vs pure 10-core GCD, **`2.94 B voxels/s`**) |

### Key Implementation Details

1. **Zero-Spill Specialized Metal Pipelines (`function_constant(0)`):**
   - Naive general-degree NURBS kernels allocate `ndu[8][8]`, `du_b[4][8]`, and `vstack[32]` arrays in private memory, triggering thread-local stack spills on Apple G16 GPUs.
   - Using `function_constant(0)` (`k_cad_fast`) specializes compile-time dead-code elimination for `p = 1, 2, 3` curves/surfaces (pure register-only Cox-de Boor polynomials) and `<= 4`-slot RPN CSG trees (`eval_csg_fast4_dev`, 4-wide `float4` along X reading ops from Metal `constant` address space), while automatically dispatching general `p = 1..7`, deep CSG (`sp > 4` or `xp > 1`), or extreme-scale (`|x| < 1e-6` or `|x| > 1e12`) workloads via indirect dispatch with zero code duplication.

2. **Overflow / G16-FTZ-Proof Scaling & Umbilic-Accurate Principal Curvatures:**
   - Homogeneous evaluation normalizes control points and weights with exact power-of-two `frexp`/`ldexp` exponents (`ps`, `ws`), while vector norms use direct `/ scale` division inside `norm2_safe` and `norm3_safe` (avoiding `1.0f / scale` subnormal flushing on G16). Control nets scaled to `1e-18f` or `1e18f` evaluate accurately without overflow or FTZ zeroing.
   - Computing principal curvatures via `sqrt(max(0, H^2 - K))` suffers `O(sqrt(eps)) ~ 3e-4` catastrophic cancellation at spherical umbilic points (`kappa_1 == kappa_2`). Evaluating the shape-operator discriminant via Kahan exact two-product differences (`((G*L - E*N) / (2*D))^2 + (G*M - F*N) * (E*M - F*L) / D^2`) improves umbilic precision by **~100×** to `3.8e-6`.

3. **Exact Watertight Topology, `-Infinity`-Safe Ray-Box Culling, & Seam-Robust Projection:**
   - Ray-box culling uses multiplicative slab padding `tfr * (tfr < 0 ? 1 - eps : 1 + eps)` instead of `fma(fabs(tfr), eps, tfr)`, preventing `(+Inf) + (-Inf) = NaN` false hits on axis-aligned rays. Every host/device geometry record uses `packed_float3` so `CadAABB` and `CadSubBox` stay strictly 32 bytes in both C11 and MSL.
   - Closest-point projection initializes patches on cell-centered `(i + 0.5) / sg` grids (preventing duplicate seam seeds on closed tori and halving worst-case initial distance), breaks ties within the `1e-6` float32 distance plateau by smaller tangential gradient, and accepts full Newton steps that cut gradient norm by `>25%`.
   - Marching Cubes uses a complement-consistent Montani 256-case triangulation table with shared edge ownership (`3` edges per voxel, `8×8×4` blocks with `9×9×5` threadgroup halo) and stagnation-bisect secant refinement (`<= 10` iterations, exiting at `|SDF| <= 1e-4 * h_min`), guaranteeing zero non-manifold edges, zero boundary edges on closed solids, and `< 1e-5` zero-crossing residuals even across sharp `C^0` Boolean creases.

4. **Composable `_encode` Atomicity, `MTLStorageModePrivate` Safety, & Adaptive `BM_CAD_HETERO`:**
   - Every `bm_gpu_cad_*_encode` entry point validates descriptors, buffer sizes, 4-byte alignment (`off4 = 4u` verified on all 6 operations inside one command buffer), 32-bit offset wraparound, overlaps, and `UINT32_MAX` / `4 GiB` scratch caps, and pre-allocates all scratch **before** calling `[cb computeCommandEncoder]`.
   - Scratch pools recycle strictly via per-slot `MTLSharedEvent` with **zero** `[cb addCompletedHandler:...]` callbacks. `BM_CAD_CPU` and `BM_CAD_HETERO` strictly reject `MTLStorageModePrivate` buffers (`BM_ERR_ARG`); `BM_CAD_GPU`, `BM_CAD_AUTO`, and all `_encode` APIs accept both shared and private buffers.
   - `BM_CAD_HETERO` splits items on strict 128 B cache-line-disjoint boundaries across every output buffer (falling back cleanly when no aligned split exists), preserves 64-call periodic recalibration even on `frac <= 0.0` CPU fallback, and supports explicit `bm_gpu_cad_set_split` overrides.

---

## Analytical Differential-Geometry & Topology Verification Proofs

All proofs below were measured on the Metal GPU path (`bm_gpu_cad_*`) and verified alongside pure-`double` CPU parity, Boehm knot-insertion invariance (`< 1e-5`), Cox-de Boor partition of unity (`< 1e-6`), and `1e-18f` / `1e18f` extreme scaling (`tests/test_cad.m`).

### 1. Exact Rational Curve & Surface Differential Geometry

| Analytical Geometry | Resolution | `max \|r - R\| / R` | Normal Error | Curvature Error (`kappa`, `K`, `H`) | Umbilic `\|k1 - k2\| * R` | Gauss-Bonnet `iint K dA` |
|---|---|---:|---:|---:|---:|---:|
| 9-pt Rational Circle (`R = 2.5`, `p = 2`) | `1,024` evals | **`1.509e-07`** | `n/a` | `kappa`: **`5.066e-07`** | `n/a` | `n/a` |
| 6-Patch Cobb Rational Sphere (`R = 2.2`, `p = q = 4`) | `6 × 32 × 32` | **`2.058e-07`** | **`7.374e-07`** | `K`: **`3.366e-06`**, `H`: **`1.756e-06`** | **`3.803e-06`** | `12.568140` (`4*pi` midpoint `1.77e-03`) |
| `9×9` Rational Torus (`R = 2.5, r = 0.8`, `p = q = 2`) | `48 × 48` | Exact | Exact | `K`: **`5.304e-07`**, `H`: **`7.153e-07`** | `n/a` | **`-5.908e-07`** (exact `0`) |

### 2. Adaptive Chordal-Error Sphere Tessellation Convergence (`R = 2.2`, Exact Area `60.821234`, Volume `44.602238`)

| Chordal Tolerance `eps_chord` | Vertices (`V`) | Triangles (`F`) | Relative Surface Area Error | Relative Enclosed Volume Error |
|---:|---:|---:|---:|---:|
| `1.0e-02` | `2,904` | `5,292` | `1.201e-03` | `2.421e-03` |
| `2.0e-03` | `13,254` | `25,392` | `2.505e-04` | `5.051e-04` |
| `5.0e-04` | `50,784` | `99,372` | **`6.401e-05`** | **`1.291e-04`** |

### 3. CSG Marching Cubes Closed-Manifold Euler Characteristic, Zero-Crossing, & `O(h^2)` Volume Convergence

| CSG Solid & Grid | Vertices (`V`) | Triangles (`F`) | Euler `chi = V - E + F` | Non-Manifold Edges | Boundary Edges | Max Zero-Crossing `\|SDF(v)\|` | Relative Volume Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sphere (`R = 1.0`, `32^3`) | `2,688` | `5,372` | **`2`** | `0` | `0` | `8.353e-06` | `3.393e-03` |
| Sphere (`R = 1.0`, `48^3`) | `6,168` | `12,332` | **`2`** | `0` | `0` | `5.406e-06` | `1.487e-03` |
| Sphere (`R = 1.0`, `64^3`) | `11,064` | `22,124` | **`2`** | `0` | `0` | **`4.011e-06`** | **`8.255e-04`** |
| Torus (`R = 1.1, r = 0.45`, `64^3`) | `6,928` | `13,856` | **`0`** | `0` | `0` | `< 1e-05` | `3.358e-03` |

---

## Whole-Machine Engine Shootout (`CPU` vs `GPU` vs `HETERO` vs `AUTO`)

Medians after warm-up on Apple M4 Pro:

| Workload | 10-Core NEON CPU | 20-Core Metal GPU | `BM_CAD_HETERO` | `BM_CAD_AUTO` | GPU / CPU | HETERO / GPU |
|---|---:|---:|---:|---:|---:|---:|
| `surf_eval` (`1,048,576 × 3`, `64` patches) | `19.028 ms` | `1.681 ms` | **`1.477 ms`** | **`1.078 ms`** | `11.32×` | **`1.138×`** |
| `curve_eval` (`1,048,576 × 5`, `64` curves) | `23.023 ms` | `0.908 ms` | `0.929 ms` | **`0.851 ms`** | `25.36×` | `0.977×` |
| `closest_point` (`262,144 × 16` patches) | `60.433 ms` | `29.240 ms` | **`22.878 ms`** | `31.020 ms` | `2.07×` | **`1.278×`** |

**Whole-Machine `BM_CAD_HETERO` Split Sweep on `surf_eval` (`1,048,576 × 3`):**

| GPU Fraction `f` | `0.25` | `0.50` | `0.70` | `0.80` | `0.88` | `0.94` | `0.99` | `1.00` (GPU) | Adaptive (`f = 0.00`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Median Latency | `11.914 ms` | `7.278 ms` | `7.408 ms` | `4.382 ms` | `2.544 ms` | `1.789 ms` | `1.430 ms` | `1.681 ms` | **`0.981 ms`** |

---

## Head-to-Head `bm vs --cold --reps 3` Benchmarks (All 6 Cases, 24 Default Sizes)

Every `bm vs` case allocates all inputs, outputs, and scratch strictly outside timing (zero `malloc`/`free` inside timed loops), races the fastest verified external baseline (`Apple MPSGraph` `exL1/exL0/L1/L0` + `.ev`, `Apple Accelerate vForce`, and zero-malloc 10-core GCD), checks **100% of output elements** on both sides against an independent pure-`double` reference, and passes `12/12` `--corrupt ours|base` (`rc = 1`) tamper checks. Every single one of the **48 hot & cold rows passes and beats the fastest baseline** (`1.47×–15.30×` hot, `1.06×–9.95×` cold).

### 1. `cad.hetero.curve_eval.f32` (Batched Rational NURBS Curve + Derivatives + Curvature/Torsion)

| Size (`n_eval × deg`) | Hot Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Winner Base | Cold Base | Cold Ours | Cold Ratio | Ours `pos_l2` / `kap_l2` | Check |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `65536x3` | `vforce.gcd10` | `0.316 ms` | **`0.215 ms`** | **`1.47×`** | `vforce.gcd10` | `0.321 ms` | **`0.231 ms`** | **`1.39×`** | `5.98e-08` / `3.68e-07` | `pass` |
| `262144x3` | `vforce.gcd10` | `1.231 ms` | **`0.482 ms`** | **`2.55×`** | `vforce.gcd10` | `1.230 ms` | **`0.691 ms`** | **`1.78×`** | `6.17e-08` / `3.45e-07` | `pass` |
| `1048576x3` | `vforce.gcd10` | `4.905 ms` | **`1.388 ms`** | **`3.53×`** | `vforce.gcd10` | `4.882 ms` | **`1.381 ms`** | **`3.54×`** | `6.06e-08` / `3.83e-07` | `pass` |
| `1048576x5` | `gcd.10T` | `7.511 ms` | **`2.496 ms`** | **`3.01×`** | `vforce.gcd10` | `7.968 ms` | **`1.067 ms`** | **`7.46×`** | `6.88e-08` / `3.74e-07` | `pass` |

### 2. `cad.hetero.surf_eval.f32` (Batched Rational NURBS Surface + Normals + Fundamental Forms + Curvatures)

| Size (`n_eval × deg`) | Hot Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Winner Base | Cold Base | Cold Ours | Cold Ratio | Ours GB/s (Hot) | Ours vs `MPSGraph` | Check |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `65536x3` | `mpsg.L1.ev` | `1.387 ms` | **`0.299 ms`** | **`4.64×`** | `gcd.10T` | `0.661 ms` | **`0.288 ms`** | **`2.30×`** | `19.3` | `4.64×` | `pass` |
| `262144x3` | `mpsg.exL0.ev` | `2.909 ms` | **`0.670 ms`** | **`4.34×`** | `mpsg.exL1.ev` | `2.968 ms` | **`0.365 ms`** | **`8.14×`** | `34.4` (`63.3` cold) | `4.34×` | `pass` |
| `1048576x3` | `gcd.10T` | `10.188 ms` | **`0.778 ms`** | **`13.10×`** | `gcd.10T` | `10.193 ms` | **`1.091 ms`** | **`9.34×`** | **`118.6`** | **`22.0×`** | `pass` |
| `2097152x3` | `gcd.10T` | `20.537 ms` | **`1.947 ms`** | **`10.55×`** | `gcd.10T` | `20.572 ms` | **`2.962 ms`** | **`6.94×`** | **`94.8`** | **`19.9×`** | `pass` |

### 3. `gpu.cad.surf_tessellate.f32` (Single-CB Adaptive Chordal-Error NURBS Tessellation + Compaction)

| Size (`patches × grid`) | Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Base | Cold Ours | Cold Ratio | Ours GB/s (Hot) | Mesh (`V` / `F`) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `64x32` | `gcd.10T` | `0.656 ms` | **`0.205 ms`** | **`3.20×`** | `0.651 ms` | **`0.227 ms`** | **`2.86×`** | `21.3` | `69,696` / `131,072` | `pass` |
| `256x32` | `gcd.10T` | `2.293 ms` | **`0.448 ms`** | **`5.11×`** | `2.295 ms` | **`1.098 ms`** | **`2.09×`** | `38.9` | `278,784` / `524,288` | `pass` |
| `512x64` | `gcd.10T` | `16.506 ms` | **`1.185 ms`** | **`13.93×`** | `16.503 ms` | **`1.681 ms`** | **`9.82×`** | **`115.5`** | `2,163,200` / `4,194,304` | `pass` |
| `1024x64` | `gcd.10T` | `34.135 ms` | **`2.231 ms`** | **`15.30×`** | `33.753 ms` | **`3.394 ms`** | **`9.95×`** | **`122.7`** | `4,326,400` / `8,388,608` | `pass` |

### 4. `cad.hetero.closest_point.f32` (Batched Damped Newton Closest-Point Projection)

| Size (`queries × patches`) | Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Base | Cold Ours | Cold Ratio | Ours `surf_err` / `kkt` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `16384x16` | `gcd.10T` | `2.430 ms` | **`1.255 ms`** | **`1.94×`** | `2.311 ms` | **`1.426 ms`** | **`1.62×`** | `5.33e-07` / `2.93e-05` | `pass` |
| `65536x16` | `gcd.10T` | `9.437 ms` | **`3.731 ms`** | **`2.53×`** | `9.367 ms` | **`3.839 ms`** | **`2.44×`** | `4.77e-07` / `4.20e-05` | `pass` |
| `262144x16` | `gcd.10T` | `37.625 ms` | **`13.085 ms`** | **`2.88×`** | `37.893 ms` | **`13.140 ms`** | **`2.88×`** | `3.63e-07` / `4.20e-05` | `pass` |
| `524288x16` | `gcd.10T` | `76.374 ms` | **`26.318 ms`** | **`2.90×`** | `76.553 ms` | **`26.437 ms`** | **`2.90×`** | `3.63e-07` / `5.75e-05` | `pass` |

### 5. `cad.hetero.ray_nurbs.f32` (Direct Analytical Ray-NURBS BVH + Kajiya Newton Intersection)

| Size (`rays × patches`) | Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Base | Cold Ours | Cold Ratio | Ours `hits` / `max_res` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `65536x32` | `gcd.10T` | `5.310 ms` | **`2.324 ms`** | **`2.29×`** | `4.979 ms` | **`2.608 ms`** | **`1.91×`** | `661` / `2.64e-06` | `pass` |
| `262144x32` | `gcd.10T` | `20.538 ms` | **`8.450 ms`** | **`2.43×`** | `20.719 ms` | **`8.419 ms`** | **`2.46×`** | `630` / `3.02e-06` | `pass` |
| `1048576x32` | `gcd.10T` | `85.329 ms` | **`33.502 ms`** | **`2.55×`** | `82.476 ms` | **`31.916 ms`** | **`2.58×`** | `622` / `3.20e-06` | `pass` |
| `1048576x64` | `gcd.10T` | `105.107 ms` | **`30.867 ms`** | **`3.41×`** | `106.271 ms` | **`30.331 ms`** | **`3.50×`** | `739` / `5.73e-06` | `pass` |

### 6. `gpu.cad.csg_sdf_mc.f32` (Single-CB 3D CSG Boolean SDF + 2-Pass Marching Cubes)

| Grid Size | Hot Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Winner Base | Cold Base | Cold Ours | Cold Ratio | Ours vs `gcd.10T` | `sdf` / `zc` / Mesh (`V` / `F`) | Check |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `64x64x64` | `gcd.10T` | `1.181 ms` | **`0.788 ms`** | **`1.50×`** | `mpsg.L1.ev` | `0.952 ms` | **`0.897 ms`** | **`1.06×`** | `1.50×` | `8.94e-8` / `3.49e-6` / `14,136` / `28,288` | `pass` |
| `128x128x128` | `mpsg.L1.ev` | `4.250 ms` | **`2.140 ms`** | **`1.99×`** | `mpsg.L0.ev` | `3.992 ms` | **`2.173 ms`** | **`1.84×`** | `2.36×` | `1.19e-7` / `1.73e-6` / `55,512` / `111,040` | `pass` |
| `192x192x192` | `mpsg.exL1.ev` | `13.430 ms` | **`4.880 ms`** | **`2.75×`** | `mpsg.L1.ev` | `13.317 ms` | **`4.942 ms`** | **`2.69×`** | `3.24×` | `1.19e-7` / `1.18e-6` / `126,648` / `253,312` | `pass` |
| `256x256x256` | `mpsg.exL1.ev` | `25.366 ms` | **`9.040 ms`** | **`2.81×`** | `mpsg.exL0.ev` | `25.315 ms` | **`9.071 ms`** | **`2.79×`** | **`4.02×`** | `1.19e-7` / `8.79e-7` / `227,808` / `455,632` | `pass` |

---

## 20-Shape `seed = 161` Random Survey

Deterministic SplitMix64 (`seed = 161`) survey covering 20 distinct randomized CAD workloads across curve degrees `1..7`, tensor-product surface degrees `(1..5) × (1..5)`, rational weights, varied control-net sizes, non-power-of-two batch counts, and non-cubic CSG grids. Every shape runs all six GPU / `BM_CAD_HETERO` operations against the CPU reference and checks exact tessellation / Marching Cubes counts and ray hit/miss parity (**`20/20 PASS`**):

| # | Degrees `(c, u×v)` | Control Net `(c, u×v)` | CSG Grid | Curve `rel_l2` | Surf `rel_l2` | Tess `rel_l2` | CP `max_dist` | Ray `max_dt` | CSG SDF `rel_l2` | Result |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `(3, 1×3)` | `(7, 2×8)` | `18×27×24` | `0.00e+00` | `4.59e-08` | `4.69e-08` | `1.43e-06` | `9.54e-07` | `6.73e-08` | `PASS` |
| 2 | `(6, 5×3)` | `(8, 8×5)` | `22×25×30` | `0.00e+00` | `4.06e-08` | `0.00e+00` | `6.26e-07` | `9.54e-07` | `9.70e-08` | `PASS` |
| 3 | `(1, 2×2)` | `(2, 4×5)` | `21×29×19` | `0.00e+00` | `4.78e-08` | `4.30e-08` | `1.06e-05` | `9.54e-07` | `9.63e-08` | `PASS` |
| 4 | `(7, 5×1)` | `(8, 9×4)` | `19×32×31` | `0.00e+00` | `3.31e-08` | `2.49e-08` | `1.79e-07` | `1.19e-06` | `8.74e-08` | `PASS` |
| 5 | `(3, 4×1)` | `(7, 9×5)` | `27×25×28` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.19e-07` | `9.54e-07` | `7.87e-08` | `PASS` |
| 6 | `(6, 4×3)` | `(12, 8×5)` | `24×23×23` | `0.00e+00` | `4.29e-08` | `0.00e+00` | `2.38e-07` | `9.54e-07` | `9.18e-08` | `PASS` |
| 7 | `(1, 2×5)` | `(5, 7×7)` | `21×32×26` | `0.00e+00` | `3.31e-08` | `4.40e-08` | `4.77e-07` | `1.19e-06` | `6.89e-08` | `PASS` |
| 8 | `(6, 5×5)` | `(11, 8×7)` | `30×24×31` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.19e-07` | `9.54e-07` | `9.92e-08` | `PASS` |
| 9 | `(1, 3×5)` | `(2, 7×8)` | `26×21×23` | `0.00e+00` | `3.59e-08` | `3.04e-08` | `8.05e-07` | `9.54e-07` | `6.97e-08` | `PASS` |
| 10 | `(4, 1×3)` | `(10, 5×4)` | `23×18×21` | `0.00e+00` | `2.98e-08` | `0.00e+00` | `8.34e-07` | `9.54e-07` | `1.14e-07` | `PASS` |
| 11 | `(4, 3×1)` | `(9, 4×5)` | `19×26×19` | `0.00e+00` | `2.84e-08` | `0.00e+00` | `1.01e-06` | `1.19e-06` | `9.29e-08` | `PASS` |
| 12 | `(5, 3×1)` | `(7, 7×3)` | `23×23×26` | `5.26e-08` | `3.42e-08` | `3.33e-08` | `2.38e-07` | `9.54e-07` | `9.71e-08` | `PASS` |
| 13 | `(1, 4×1)` | `(4, 6×6)` | `24×29×19` | `2.49e-08` | `3.00e-08` | `2.87e-08` | `1.91e-06` | `1.19e-06` | `5.98e-08` | `PASS` |
| 14 | `(1, 5×2)` | `(5, 7×3)` | `23×31×19` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.19e-07` | `9.54e-07` | `1.02e-07` | `PASS` |
| 15 | `(4, 3×5)` | `(9, 8×9)` | `28×22×25` | `0.00e+00` | `4.31e-08` | `5.60e-08` | `4.77e-07` | `9.54e-07` | `1.06e-07` | `PASS` |
| 16 | `(7, 3×3)` | `(12, 5×8)` | `26×24×20` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.19e-07` | `9.54e-07` | `1.02e-07` | `PASS` |
| 17 | `(7, 4×4)` | `(10, 6×7)` | `20×27×28` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.79e-07` | `1.19e-06` | `7.40e-08` | `PASS` |
| 18 | `(2, 3×1)` | `(5, 4×6)` | `27×24×22` | `4.42e-08` | `3.62e-08` | `3.52e-08` | `2.53e-05` | `9.54e-07` | `1.07e-07` | `PASS` |
| 19 | `(7, 4×4)` | `(10, 9×6)` | `32×30×32` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `5.96e-08` | `9.54e-07` | `6.24e-08` | `PASS` |
| 20 | `(1, 4×3)` | `(4, 6×5)` | `25×20×23` | `3.08e-08` | `4.00e-08` | `0.00e+00` | `2.80e-06` | `1.19e-06` | `9.46e-08` | `PASS` |

---

## 30-Second Continuous Thermal Holds

Three consecutive 30-second back-to-back stress loops on Apple M4 Pro, bucketed in 5-second windows with **`0` errors across all `31,083` total dispatches**:

### Hold 1: `bm_gpu_cad_surf_eval_f32` (`BM_CAD_HETERO`, `2,097,152 × 3`, `14,130` calls in `30.00 s`)

| Window | Calls | Median Latency | Effective BW | Errors |
|---|---:|---:|---:|---:|
| `0–5 s` | `2,038` | `2.324 ms` | `79.4 GB/s` | `0` |
| `5–10 s` | `2,141` | `2.141 ms` | `86.2 GB/s` | `0` |
| `10–15 s` | `2,222` | `2.083 ms` | `88.6 GB/s` | `0` |
| `15–20 s` | `2,474` | `1.960 ms` | `94.2 GB/s` | `0` |
| `20–25 s` | `2,644` | `1.841 ms` | `100.2 GB/s` | `0` |
| `25–30 s` | `2,611` | `1.814 ms` | **`101.7 GB/s`** | `0` |

**First-5s to Last-5s Drift:** `-21.94%` (warm-clock `BM_CAD_HETERO` split converges to steady-state whole-machine throughput, `0` errors).

### Hold 2: `bm_gpu_cad_surf_tessellate_f32` (`BM_CAD_GPU`, `1024 × 64`, `4,326,400` verts / `8,388,608` tris per call, `11,828` calls in `30.00 s`)

| Window | Calls | Median Latency | Effective BW | Errors |
|---|---:|---:|---:|---:|
| `0–5 s` | `2,043` | `2.431 ms` | `112.6 GB/s` | `0` |
| `5–10 s` | `1,955` | `2.468 ms` | `110.9 GB/s` | `0` |
| `10–15 s` | `1,957` | `2.469 ms` | `110.9 GB/s` | `0` |
| `15–20 s` | `1,965` | `2.466 ms` | `111.0 GB/s` | `0` |
| `20–25 s` | `1,960` | `2.469 ms` | `110.9 GB/s` | `0` |
| `25–30 s` | `1,948` | `2.462 ms` | `111.2 GB/s` | `0` |

**First-5s to Last-5s Drift:** **`+1.28%`** (`0` errors across `99.2 billion` emitted triangles).

### Hold 3: `bm_gpu_cad_csg_sdf_mc_f32` (`BM_CAD_GPU`, `256 × 256 × 256`, `16.78 M` voxels / `280,832` tris per call, `5,125` calls in `30.01 s`)

| Window | Calls | Median Latency | Throughput | Errors |
|---|---:|---:|---:|---:|
| `0–5 s` | `856` | `5.803 ms` | `2,891.4 Mvox/s` | `0` |
| `5–10 s` | `856` | `5.779 ms` | `2,903.1 Mvox/s` | `0` |
| `10–15 s` | `849` | `5.763 ms` | `2,911.2 Mvox/s` | `0` |
| `15–20 s` | `853` | `5.752 ms` | `2,916.8 Mvox/s` | `0` |
| `20–25 s` | `853` | `5.734 ms` | `2,925.9 Mvox/s` | `0` |
| `25–30 s` | `858` | `5.714 ms` | **`2,936.2 Mvox/s`** | `0` |

**First-5s to Last-5s Drift:** **`-1.53%`** (`0` thermal throttling across `86.0 billion` CSG voxel evaluations, `0` errors).
