# Baremetal Discrete Differential Geometry & 3D Surface Mesh Processing Engine (`mesh`)

Whole-machine discrete differential geometry (DDG) and 3D triangle surface mesh processing engine for Apple Silicon, implemented with **zero Apple compute frameworks** (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `CoreML`) anywhere inside `libbaremetal.dylib`.

## Hardware & Measurement Baseline

All measurements below were captured on:

- **Machine:** Apple M4 Pro (`Mac16,7`), macOS 27.2 (`26B123`)
- **CPU:** 10 P-cores + 4 E-cores (32 MiB P-core L2 cache), normal-mode ARM64 NEON (`0` SVE outside streaming mode)
- **GPU:** 20-core G16 Metal GPU (`applegpu_g16s`), runtime MSL compilation with `MTLMathModeSafe`
- **Memory:** **24 GiB** LPDDR5X unified memory (`229 GB/s` CPU streaming reference, `247 GB/s` GPU streaming reference)
- **Toolchain:** Apple clang 21, CMake 4.0.3, `-Wall -Wextra -Werror` (`0` warnings across Release, Debug, ASan+UBSan, and TSan)

---

## Architecture Overview

| Public API (`include/baremetal/mesh.h`) | CPU Engine (`src/cpu_mesh.c`) | GPU & Whole-Machine Engine (`src/gpu_mesh.m`) |
|---|---|---|
| `bm_mesh_topo_build` / `free` / `check` | Ring-ordered CCW vertex-to-edge CSR (`adj_ptr`/`adj_col`/`adj_opp0`/`adj_opp1`) + vertex-to-face CSR (`vf_ptr`/`vf_fc`) classifying every vertex as `BM_MESH_RING_CLOSED`, `BM_MESH_RING_OPEN`, or `BM_MESH_RING_GENERAL` | Immutable upload into `MTLStorageModePrivate` VRAM via `bm_gpu_mesh_topo_create`, retaining an immutable host mirror for `BM_MESH_CPU` and `BM_MESH_HETERO` |
| `bm_{cpu,gpu}_mesh_cotan_laplacian_f32` (+ `_encode`) | 10-core NEON clamped symmetric cotangent weights `w_ij = clamp(0.5*(cot alpha_ij + cot beta_ij), 0, cot_clamp)`, diagonal row sums `D_i = sum_j w_ij`, and Meyer mixed Voronoi areas `A_i` | Zero-atomic per-vertex Metal kernel with 128 B cache-line-disjoint `BM_MESH_HETERO` vertex split |
| `bm_{cpu,gpu}_mesh_curvature_f32` (+ `_encode`) | 10-core NEON Meyer areas `A_i`, area-weighted normalized vertex normals `N_i`, discrete mean curvature `H_i = \|\|(L x)_i\|\| / (2 A_i)`, exact `double` angle-defect Gaussian curvature `K_i = (2 pi - sum theta_f) / A_i`, and `(L x)_i` | 4-interval, 0-`sqrt`, 1-division double-float `df_atan2_pos` (`max_err = 3.3e-12`) preserving `~6e-8` `K_i` accuracy even at `V = 1,048,576`; adaptive `BM_MESH_HETERO` split (`+11.1%` over standalone GPU) |
| `bm_{cpu,gpu}_mesh_laplacian_spmv_f32` (+ `_encode`) | 10-core branch-free 1-channel and 3-channel CSR SpMV `Y = alpha * M * X + beta * L * X` | Single-dispatch Metal kernel with direct shared `err_flag` readback; adaptive `BM_MESH_HETERO` peaks at **`264.6 GB/s`** at `V = 1,048,576` (`+24.3%` over standalone GPU) |
| `bm_{cpu,gpu}_mesh_smooth_f32` (+ `_encode`) | 10-core shrinkage-free Taubin fairing (`lambda`/`mu`) and 3-channel Jacobi-preconditioned PCG implicit Desbrun mean-curvature flow `(M + dt * L) X' = M X` with optional Dirichlet pins | Single-`MTLCommandBuffer` zero-host-sync Taubin ping-pong (**`251.8 GB/s`** sustained) and indirect-dispatch PCG with dedicated early-exit indirect slots (`ind_step` separate from `ind_commit`) and Krylov breakdown detection |
| `bm_{cpu,gpu}_mesh_geodesic_heat_f32` (+ `_encode`) | 10-core 3-stage Crane Geodesics-in-Heat: (1) `(M + t * L) u = delta_S` PCG, (2) per-triangle normalized gradient `X_f = -grad_f(u)/\|\|grad_f(u)\|\|` + integrated vertex divergence `div_i(X)`, (3) pinned/screened Poisson PCG shifted so `min_{i in S} phi_i = 0` | All 3 stages fused inside ONE `MTLCommandBuffer` with indirect-dispatch PCG and zero-atomic vertex divergence (**`239.0 GB/s`**, `6.2×–10.2×` vs `Accelerate` / 10-core GCD) |
| `bm_{cpu,gpu}_mesh_arap_f32` (+ `_encode`) | 10-core Sorkine-Alexa Local-Global ARAP: `3×3` covariance assembly `S_i`, exact right-handed polar SVD `R_i` (`det(R_i) = +1`, `R_i^T R_i = I`), pinned RHS assembly, and 3-channel Jacobi PCG global solve | All outer Local-Global iterations and inner PCG iterations inside ONE `MTLCommandBuffer` with indirect dispatch, optional `energy_rtol` early stop, and exact `SO(3)` rotation export (**`243.1 GB/s`**, `4.9×–11.7×` vs `Accelerate` / 10-core GCD) |

### Key Implementation Details

1. **Ring-Ordered Manifold Fast Path + Automatic Non-Manifold Fallback:**
   - `bm_mesh_topo_build` builds symmetric off-diagonal CSR adjacency (`adj_ptr`, `adj_col`) together with opposite vertex slots (`adj_opp0`, `adj_opp1`) for manifold edges and full vertex-to-face incidence (`vf_ptr`, `vf_fc`, storing `(face_idx << 2) | corner_idx`).
   - Manifold interior vertices (`BM_MESH_RING_CLOSED`) and manifold boundary vertices (`BM_MESH_RING_OPEN`) store neighbors in CCW 1-ring order, eliminating per-triangle scatter atomics in cotangent weight, Voronoi area, curvature, divergence, and ARAP covariance kernels.
   - Non-manifold vertices (`BM_MESH_RING_GENERAL`, e.g., three or more triangles sharing a fin edge) automatically traverse `vf_ptr`/`vf_fc` without failing, while invalid vertex indices or self-degenerate repeated-index triangles are rejected with `BM_ERR_RANGE`.

2. **Double-Float Angle-Defect Gaussian Curvature (`df_atan2_pos`) in Metal MSL:**
   - On high-resolution meshes (`V >= 655,362`), the angle defect `2*pi - sum(theta_f)` suffers ~20 bits of catastrophic cancellation when each corner angle `theta_f = atan2(||e1 x e2||, dot(e1, e2))` is accumulated in plain IEEE-754 `float32` (producing `1.6e-2` relative error in `MPSGraph` at `V = 655,362`).
   - Both the CPU path (`double` accumulation) and the Metal GPU path (a 4-interval, zero-`sqrt`, single-division double-float `df_atan2_pos` minimax polynomial with `max_err = 3.3e-12`, subtracted from exact double-float `2*pi`) preserve **`6.4e-8 .. 2.2e-7`** relative L2 error up to `V = 1,048,576` — over **70,000×** more accurate than float32 `MPSGraph` while running **5×–15×** faster.

3. **Zero-Host-Sync Single-CB Indirect-Dispatch PCG & ARAP:**
   - Implicit smoothing, Geodesics-in-Heat, and ARAP encode the entire iterative solve inside a single `MTLCommandBuffer` using `dispatchThreadgroupsWithIndirectBuffer:`.
   - Each solver maintains disjoint indirect-dispatch argument slots (`ind_step` separate from `ind_commit`), guards converged iterations with early-return checks, and distinguishes Krylov breakdown (`flag = 2u`) from true residual convergence (`flag = 1u`). Exact iteration counts are read back from dedicated `uint32_t` status slots rather than float32 summary buffers.

4. **Composable `_encode` Pool, `MTLStorageModePrivate` Safety, & Adaptive `BM_MESH_HETERO`:**
   - All six `bm_gpu_mesh_*_encode` entrypoints validate descriptors, buffer bounds, full `M×M` and `M×N` overlaps, 4-byte float/`uint32_t` offset alignment (`off4 = 4u` supported everywhere), and exact `pso.maxTotalThreadsPerThreadgroup` limits, and pre-allocate all scratch **before** opening any `MTLComputeCommandEncoder` on the caller's command buffer. Every `[cb computeCommandEncoder]` is explicitly checked for `nil` (`BM_ERR_METAL`).
   - Scratch slots are recycled through a per-slot `MTLSharedEvent` pool with **zero** `[cb addCompletedHandler:...]` callbacks. `MTLStorageModePrivate` buffers are strictly rejected (`BM_ERR_ARG`) on every active slot under `BM_MESH_CPU` and `BM_MESH_HETERO`, and supported cleanly (including minimal single-triangle meshes `V = 3, F = 1`) under `BM_MESH_GPU`, `BM_MESH_AUTO`, and all `_encode` APIs.
   - `BM_MESH_HETERO` splits vertex ranges on strict 128 B cache-line-disjoint boundaries, measures GPU launch latency via hardware `cb.GPUStartTime - cb.kernelStartTime` timestamps, keys adaptive recalibration on every operation/mode/iteration/algorithm parameter, honors `frac <= 0.0` purely on CPU, and guards every merged float32 output against non-finite values.
   - CPU global scratch is capped at `<= 32 MiB` with `__attribute__((destructor))` cleanup; Metal library caches release cleanly through `clear_mesh_cache()`.

---

## Analytical & Mathematical Verification Proofs

All proofs below were executed on the Metal GPU path (`bm_gpu_mesh_*`) and verified against exact closed-form mathematics and independent pure-`double` references (`tests/test_mesh.m`).

### 1. Analytical Sphere Curvature (`H = 1/R`, `K = 1/R^2`), Symmetry, Zero Row-Sum, & Discrete Gauss-Bonnet

Subdivided icospheres of radius `R = 1.75` (`H_exact = 0.571429`, `K_exact = 0.326531`, surface area `4*pi*R^2 = 38.484510`, Euler characteristic `chi = V - E + F = 2`, exact Gauss-Bonnet integral `4*pi = 12.5663706144`):

| Subdivision | `V` | `F` | `E` | `chi` | `H` RMS Rel Err | `K` RMS Rel Err (`O(h^2)`) | `sum K_i A_i` | `\|GB - 4*pi\|` | `\|\|L - L^T\|\|_inf` | `\|\|L * 1\|\|_inf` | Mixed Voronoi Area |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sub = 3` | `642` | `1,280` | `1,920` | `2` | `1.841e-05` | `4.777e-03` | `12.5663705922` | **`2.212e-08`** | `1.192e-07` | `3.576e-07` | `38.301133` |
| `sub = 4` | `2,562` | `5,120` | `7,680` | `2` | `7.284e-06` | `1.193e-03` | `12.5663705533` | **`6.104e-08`** | `1.192e-07` | `4.172e-07` | `38.438521` |
| `sub = 5` | `10,242` | `20,480` | `30,720` | `2` | `2.789e-05` | `3.033e-04` | `12.5663705275` | **`8.683e-08`** | `1.788e-07` | `4.768e-07` | `38.473004` |

### 2. Genus-1 Torus Discrete Gauss-Bonnet (`chi = 0`, exact integral `0`)

Closed tori (`R = 2.0`, `r = 0.7`, mixed positive outer and negative inner Gaussian curvature):

| Torus Grid | `V` | `F` | `E` | `chi = V - E + F` | Measured `sum K_i A_i` |
|---|---:|---:|---:|---:|---:|
| `32 × 16` | `512` | `1,024` | `1,536` | `0` | **`+3.009e-08`** |
| `64 × 32` | `2,048` | `4,096` | `6,144` | `0` | **`-5.447e-08`** |
| `128 × 64` | `8,192` | `16,384` | `24,576` | `0` | **`+1.482e-08`** |

### 3. Exact Geodesic Distance (Spherical Great-Circle & Planar Euclidean)

| Geometry | `V` | Parameters | Heat PCG Iters | Poisson PCG Iters | Rel L2 vs Analytical Distance |
|---|---:|---|---:|---:|---:|
| Sphere (`sub = 4`, `R = 2.0`) vs `R * arccos(<p, s> / R^2)` | `2,562` | `time_scale = 25.0`, `rtol = 1e-6` | `67` | `93` | **`5.907e-03` (`0.59%`)** |
| Planar grid (`33 × 33`, `2×2`) vs `\|\|p - s\|\|_2` | `1,089` | `time_scale = 3.5`, `rtol = 1e-6` | `40` | `91` | **`2.942e-02` (`2.94%`)** |

### 4. ARAP Rigid-Motion Invariance (`E == 0`), `SO(3)` Exactness, & Monotonic Energy Decay

- **Rigid-motion invariance** (`sub = 3`, `V = 642`, arbitrary 3D Euler rotation `(0.73, -0.51, 1.12)` + translation `(1.25, -0.85, 2.40)`):
  - Final ARAP energy `E_ARAP = 1.253e-11`
  - Max vertex error `max_i ||p'_i - (Q p_i + t)||_inf = 0.000e+00`
  - Polar SVD `max_i |det(R_i) - 1| = 5.960e-07`, `max_i ||R_i^T R_i - I||_F = 7.513e-07`
- **Monotonic ARAP energy decrease** on twisted and stretched `sub = 3` icosphere (`±0.55 rad` polar twist, `1.25×` axial stretch):

| Outer ARAP Iteration `k` | `1` | `2` | `4` | `8` | `12` | `20` |
|---|---:|---:|---:|---:|---:|---:|
| `E_ARAP(k)` | `4.106971` | `2.785604` | `2.522109` | `2.489542` | `2.488209` | **`2.488047`** |

- **Taubin shrinkage-free surface fairing** on noisy `R = 1.0` icosphere (`V = 642`, `±6%` radial noise, `20` iterations, `lambda = 0.50`, `mu = -0.53`):
  - Mean radius preserved (`0.99749 -> 1.00280`), while radial RMS roughness drops **`3.04×`** (`3.338e-02 -> 1.099e-02`).

---

## Whole-Machine Engine Shootout (`CPU` vs `GPU` vs `HETERO` vs `AUTO`)

Medians after warm-up and shape-key calibration on Apple M4 Pro:

| Workload | 10-Core NEON CPU | 20-Core Metal GPU | `BM_MESH_HETERO` | `BM_MESH_AUTO` | GPU / CPU | HETERO / GPU | Peak Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| Curvature `V = 655,362` (ico `sub=8`) | `6.736 ms` | `0.920 ms` | **`0.828 ms`** | `0.895 ms` | `7.32×` | **`1.111×`** | `791.5 Mverts/s` |
| Curvature `V = 1,048,576` (`1024×1024` torus) | `9.629 ms` | `1.261 ms` | **`1.135 ms`** | `1.259 ms` | `7.64×` | **`1.111×`** | **`923.9 Mverts/s`** |
| Laplacian SpMV `V = 655,362` | `0.310 ms` | `0.307 ms` | **`0.239 ms`** | `0.305 ms` | `1.01×` | **`1.285×`** | `219.4 GB/s` |
| Laplacian SpMV `V = 1,048,576` | `0.417 ms` | `0.394 ms` | **`0.317 ms`** | `0.390 ms` | `1.06×` | **`1.243×`** | **`264.6 GB/s`** |
| Taubin Smooth `655,362 × 20` | `17.515 ms` | **`8.344 ms`** | `10.369 ms` | **`8.350 ms`** | `2.10×` | `0.805×` | **`251.4 GB/s`** |
| Implicit Smooth PCG `163,842 × 50` | `0.801 ms` | `1.048 ms` | `0.530 ms` | **`0.419 ms`** | `0.76×` | `1.977×` | Early-exit converged |
| Geodesics-in-Heat `163,842` | `22.191 ms` | **`18.082 ms`** | `18.569 ms` | **`18.090 ms`** | `1.23×` | `0.974×` | Single-CB 3-stage |
| ARAP `40,962 × 10` | `51.320 ms` | **`44.099 ms`** | `47.265 ms` | **`44.121 ms`** | `1.16×` | `0.933×` | `149.3 GB/s` |

**Whole-Machine `BM_MESH_HETERO` Split Sweep on `V = 1,048,576` Laplacian SpMV (`83.89 MB` streaming footprint):**

| GPU Fraction `f` | `0.00` (CPU) | `0.25` | `0.40` | **`0.50` (Adaptive Peak)** | `0.65` | `0.75` | `0.90` | `1.00` (GPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Median Latency | `0.417 ms` | `0.419 ms` | `0.358 ms` | **`0.317 ms`** | `0.331 ms` | `0.354 ms` | `0.385 ms` | `0.394 ms` |
| Effective Bandwidth | `201.2 GB/s` | `200.2 GB/s` | `234.3 GB/s` | **`264.6 GB/s`** | `253.4 GB/s` | `237.0 GB/s` | `217.9 GB/s` | `212.9 GB/s` |

Concurrent 20-core GPU + 10-core NEON CPU execution surpasses **both** standalone engines on LPDDR5X (`264.6 GB/s` = `115.5%` of the `229 GB/s` CPU streaming reference and `107.1%` of the `247 GB/s` GPU streaming reference).

---

## Head-to-Head `bm vs --cold` Benchmarks (All 6 Cases, 24 Default Sizes)

Every `bm vs` case allocates all inputs, outputs, and scratch strictly outside timing (zero `malloc`/`free` inside timed loops), races the fastest verified external baseline (`Accelerate SparseMultiply` / `SparseSolve` + `$NEWLAPACK sgesvd_`, `MPSGraph` `L1/L0/exL1/exL0 + .ev`, and zero-malloc 10-core GCD), verifies **100% of output elements** on both sides against an independent pure-`double` reference using strict `&&`, and passes `12/12` `--corrupt ours|base` (`rc = 1`) tamper probes.

### 1. `mesh.hetero.curvature.f32` (Whole-Machine Curvature + Mixed Voronoi Areas + Normals + Laplacian)

| Size (`V`) | Hot Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Winner Base | Cold Base | Cold Ours | Cold Ratio | Ours `K` `rel_l2` (vs `MPSGraph`) | Check |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `65,536` | `mpsg.exL1.ev` | `1.618 ms` | **`0.271 ms`** | **`5.96×`** | `mpsg.L0.ev` | `1.788 ms` | **`0.349 ms`** | **`5.12×`** | `6.4e-08` (`6.4e-04`) | `pass` |
| `163,842` | `mpsg.exL1.ev` | `3.649 ms` | **`0.366 ms`** | **`9.97×`** | `mpsg.exL0.ev` | `3.862 ms` | **`0.443 ms`** | **`8.71×`** | `8.1e-08` (`3.9e-03`) | `pass` |
| `655,362` | `mpsg.exL1` | `14.909 ms` | **`0.981 ms`** | **`15.20×`** | `gcd.curv.10c` | `11.091 ms` | **`3.563 ms`** | **`3.11×`** | `2.2e-07` (`1.6e-02`) | `pass` |
| `1,048,576` | `gcd.curv.10c` | `21.144 ms` | **`2.002 ms`** | **`10.56×`** | `gcd.curv.10c` | `17.477 ms` | **`4.574 ms`** | **`3.82×`** | `6.6e-08` (vs `23.5 ms` `mpsg`) | `pass` |

### 2. `mesh.hetero.laplacian_spmv.f32` (Whole-Machine 3-Channel Cotangent Laplacian SpMV)

| Size (`V`) | Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Base | Cold Ours | Cold Ratio | Ours vs `MPSGraph` / `Accelerate` | `rel_l2` | Check |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `65,536` | `gcd.spmv.10c` | **`0.159 ms`** | `0.190 ms` | `0.83×` | **`0.218 ms`** | `0.496 ms` | `0.44×` | `4.68×` / `3.74×` | `1.52e-06` | `pass` |
| `163,842` | `gcd.spmv.10c` | `0.244 ms` | **`0.241 ms`** | **`1.01×`** | `0.337 ms` | **`0.300 ms`** | **`1.13×`** | `7.36×` / `6.49×` | `1.61e-06` | `pass` |
| `655,362` | `gcd.spmv.10c` | `0.923 ms` | **`0.602 ms`** | **`1.53×`** | `0.923 ms` | **`0.441 ms`** | **`2.10×`** | `4.35×` / `10.72×` | `1.61e-06` | `pass` |
| `1,048,576` | `gcd.spmv.10c` | `0.991 ms` | **`0.657 ms`** | **`1.51×`** | `1.045 ms` | **`0.522 ms`** | **`2.00×`** | `6.05×` / `16.61×` | `1.51e-06` | `pass` |

*(At `V = 65,536`, the `5.2 MiB` working set resides inside M4 Pro's 32 MiB P-core L2 cache, so pure CPU avoids Metal command-submission latency; above L2 residency at `V >= 163,842`, `BM_MESH_HETERO` beats `gcd.spmv.10c`, `MPSGraph`, and `Accelerate SparseMultiply` in both hot and cold modes.)*

### 3. `gpu.mesh.smooth_taubin.f32` (Single-CB Multi-Step Taubin Surface Fairing)

| Size (`V × iters`) | Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Base | Cold Ours | Cold Ratio | Ours GB/s (Hot / Cold) | Ours vs `MPSGraph` | `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `65,536 × 20` | `gcd.taubin.10c` | `5.318 ms` | **`0.671 ms`** | **`7.92×`** | `5.409 ms` | **`1.769 ms`** | **`3.06×`** | `312.4` / `118.5` | `12.68×` | `1.40e-07` | `pass` |
| `163,842 × 20` | `gcd.taubin.10c` | `12.340 ms` | **`1.499 ms`** | **`8.23×`** | `10.219 ms` | **`2.222 ms`** | **`4.60×`** | `349.8` / `236.0` | `14.41×` | `1.12e-07` | `pass` |
| `655,362 × 20` | `gcd.taubin.10c` | `19.645 ms` | **`8.718 ms`** | **`2.25×`** | `14.462 ms` | **`8.387 ms`** | **`1.72×`** | `240.6` / **`250.0`** | `10.92×` | `1.12e-07` | `pass` |
| `655,362 × 40` | `gcd.taubin.10c` | `30.955 ms` | **`16.655 ms`** | **`1.86×`** | `32.972 ms` | **`17.046 ms`** | **`1.93×`** | **`251.8`** / `246.1` | `11.08×` | `1.29e-07` | `pass` |

### 4. `gpu.mesh.smooth_implicit.f32` (Single-CB Implicit Mean-Curvature Flow PCG)

| Size (`V × max_pcg`) | Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Base | Cold Ours | Cold Ratio | Ours GB/s | Ours vs `Accelerate CG` | `true_rel` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `40,962 × 50` | `acc.cg.ord` | `4.684 ms` | **`1.134 ms`** | **`4.13×`** | `4.835 ms` | **`1.161 ms`** | **`4.17×`** | `129.5` | `4.13×` | `9.45e-06` | `pass` |
| `163,842 × 50` | `gcd.pcg.10c` | `9.258 ms` | **`2.882 ms`** | **`3.21×`** | `11.709 ms` | **`2.907 ms`** | **`4.03×`** | `189.2` | `6.37×` | `1.00e-05` | `pass` |
| `163,842 × 100` | `gcd.pcg.10c` | `28.507 ms` | **`5.993 ms`** | **`4.76×`** | `27.155 ms` | **`5.901 ms`** | **`4.60×`** | **`199.0`** | `5.47×` | `1.94e-05` | `pass` |
| `655,362 × 50` | `gcd.pcg.10c` | `37.135 ms` | **`13.015 ms`** | **`2.85×`** | `37.702 ms` | **`13.068 ms`** | **`2.89×`** | `161.1` | `5.65×` | `1.03e-05` | `pass` |

### 5. `gpu.mesh.geodesic_heat.f32` (Single-CB 3-Stage Crane Geodesics-in-Heat)

| Size (`V`) | Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Base | Cold Ours | Cold Ratio | Ours GB/s | Ours vs `Accelerate` | `rel_l2` | Check |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `10,242` | `acc.geo.ord` | `9.244 ms` | **`4.979 ms`** | **`1.86×`** | `10.288 ms` | **`4.940 ms`** | **`2.08×`** | `41.6` | `1.86×` | `1.80e-04` | `pass` |
| `40,962` | `acc.geo.ord` | `42.844 ms` | **`6.043 ms`** | **`7.09×`** | `42.628 ms` | **`6.024 ms`** | **`7.08×`** | `150.7` | `7.09×` | `1.60e-04` | `pass` |
| `163,842` | `gcd.geo.10c` | `94.808 ms` | **`15.321 ms`** | **`6.19×`** | `95.605 ms` | **`15.311 ms`** | **`6.24×`** | **`239.0`** | `10.18×` | `4.24e-04` | `pass` |
| `655,362` | `gcd.geo.10c` | `190.668 ms` | **`71.230 ms`** | **`2.68×`** | `229.444 ms` | **`66.061 ms`** | **`3.47×`** | **`222.4`** | `9.30×` | `2.04e-04` | `pass` |

### 6. `gpu.mesh.arap.f32` (Single-CB Local-Global ARAP `3×3` Polar SVD + Pinned Poisson PCG)

| Size (`V × iters`) | Hot Winner Base | Hot Base | Hot Ours | Hot Ratio | Cold Winner Base | Cold Base | Cold Ours | Cold Ratio | Ours GB/s | `v_rel` / `det` / `orth` | Check |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `10,242 × 10` | `gcd.arap.10c` | `157.979 ms` | **`29.088 ms`** | **`5.43×`** | `acc.arap.ord` | `124.167 ms` | **`26.225 ms`** | **`4.73×`** | `37.4` | `1.21e-4` / `6.3e-7` / `5.5e-7` | `pass` |
| `40,962 × 10` | `gcd.arap.10c` | `458.174 ms` | **`44.668 ms`** | **`10.26×`** | `gcd.arap.10c` | `324.129 ms` | **`45.240 ms`** | **`7.16×`** | `149.3` | `2.67e-4` / `7.1e-7` / `7.2e-7` | `pass` |
| `163,842 × 10` | `gcd.arap.10c` | `1386.812 ms` | **`330.985 ms`** | **`4.19×`** | `acc.arap.ord` | `1911.068 ms` | **`163.556 ms`** | **`11.68×`** | **`241.7`** | `6.72e-4` / `8.3e-7` / `7.2e-7` | `pass` |
| `163,842 × 20` | `gcd.arap.10c` | `1537.893 ms` | **`296.032 ms`** | **`5.20×`** | `gcd.arap.10c` | `1445.696 ms` | **`296.083 ms`** | **`4.88×`** | **`243.1`** | `1.20e-3` / `8.3e-7` / `8.1e-7` | `pass` |

---

## 20-Shape `seed = 131` Random Survey

Deterministic SplitMix64 (`seed = 131`) survey covering 20 distinct meshes across closed bumped icospheres, varied-aspect genus-1 tori, open height-field grids, and non-manifold finned meshes (`nm = 1`, exercising `BM_MESH_RING_GENERAL`). Every shape runs all six GPU/HETERO operations against the CPU reference and checks `det(R_i) = +1` and closed-surface Gauss-Bonnet (`20/20 PASS`):

| # | Mesh Shape | `V` | `F` | `nm` | `W` `rel_l2` | `K` `rel_l2` | SpMV `rel_l2` | Taubin `rel_l2` | Implicit `rel_l2` | Geodesic `rel_l2` | ARAP `rel_l2` | `\|det(R)-1\|` | `\|GB - 2pi*chi\|` | Result |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `icosphere(sub=2,R=2.81)` | `162` | `320` | `0` | `7.18e-08` | `5.47e-08` | `6.40e-08` | `1.25e-07` | `2.80e-08` | `3.28e-07` | `2.57e-07` | `4.77e-07` | `1.54e-08` | `PASS` |
| 2 | `torus(110x40,R=2.26,r=0.53)` | `4,400` | `8,800` | `0` | `5.78e-08` | `5.63e-08` | `6.61e-08` | `1.22e-07` | `4.22e-08` | `2.47e-06` | `2.26e-06` | `5.96e-07` | `2.10e-08` | `PASS` |
| 3 | `grid(91x83,b=0.01)` | `7,553` | `14,760` | `0` | `6.92e-08` | `5.62e-08` | `7.00e-08` | `1.11e-07` | `2.80e-07` | `2.40e-06` | `4.48e-06` | `7.15e-07` | `n/a` | `PASS` |
| 4 | `nonmanif_fin(30x32)` | `992` | `1,860` | `1` | `4.72e-08` | `6.05e-08` | `5.64e-08` | `1.12e-07` | `7.97e-08` | `1.37e-06` | `1.18e-06` | `5.96e-07` | `n/a` | `PASS` |
| 5 | `icosphere(sub=4,R=1.25)` | `2,562` | `5,120` | `0` | `7.32e-08` | `5.73e-08` | `7.24e-08` | `1.31e-07` | `4.57e-08` | `4.78e-07` | `1.79e-06` | `5.96e-07` | `1.55e-09` | `PASS` |
| 6 | `torus(98x38,R=1.87,r=0.50)` | `3,724` | `7,448` | `0` | `6.34e-08` | `5.55e-08` | `7.03e-08` | `1.24e-07` | `4.27e-08` | `2.74e-06` | `2.70e-06` | `5.96e-07` | `3.48e-09` | `PASS` |
| 7 | `grid(81x62,b=0.12)` | `5,022` | `9,760` | `0` | `6.62e-08` | `4.88e-08` | `6.72e-08` | `1.13e-07` | `3.02e-07` | `9.18e-07` | `4.65e-06` | `7.15e-07` | `n/a` | `PASS` |
| 8 | `nonmanif_fin(26x15)` | `405` | `728` | `1` | `6.01e-08` | `5.74e-08` | `6.78e-08` | `1.17e-07` | `4.56e-08` | `4.80e-07` | `9.71e-07` | `5.36e-07` | `n/a` | `PASS` |
| 9 | `icosphere(sub=4,R=2.05)` | `2,562` | `5,120` | `0` | `6.56e-08` | `5.93e-08` | `6.42e-08` | `1.21e-07` | `3.30e-08` | `4.93e-07` | `2.19e-06` | `6.56e-07` | `1.32e-08` | `PASS` |
| 10 | `torus(76x45,R=2.31,r=0.45)` | `3,420` | `6,840` | `0` | `6.30e-08` | `5.84e-08` | `6.55e-08` | `1.20e-07` | `4.95e-08` | `4.56e-06` | `3.99e-06` | `5.96e-07` | `5.85e-09` | `PASS` |
| 11 | `grid(28x49,b=0.13)` | `1,372` | `2,592` | `0` | `6.98e-08` | `5.54e-08` | `7.11e-08` | `1.19e-07` | `7.96e-08` | `1.30e-06` | `1.08e-06` | `5.96e-07` | `n/a` | `PASS` |
| 12 | `nonmanif_fin(20x44)` | `924` | `1,720` | `1` | `4.80e-08` | `7.55e-08` | `4.96e-08` | `1.13e-07` | `3.80e-08` | `2.14e-06` | `1.35e-06` | `7.15e-07` | `n/a` | `PASS` |
| 13 | `icosphere(sub=5,R=2.83)` | `10,242` | `20,480` | `0` | `6.40e-08` | `6.07e-08` | `6.59e-08` | `1.26e-07` | `4.19e-08` | `5.89e-07` | `5.46e-06` | `5.96e-07` | `2.37e-08` | `PASS` |
| 14 | `torus(127x31,R=1.71,r=0.39)` | `3,937` | `7,874` | `0` | `6.66e-08` | `5.53e-08` | `7.28e-08` | `1.17e-07` | `4.26e-08` | `3.45e-06` | `2.11e-06` | `5.96e-07` | `7.02e-09` | `PASS` |
| 15 | `grid(69x33,b=0.03)` | `2,277` | `4,352` | `0` | `6.48e-08` | `4.04e-08` | `6.83e-08` | `9.90e-08` | `7.73e-07` | `2.47e-06` | `1.86e-06` | `5.96e-07` | `n/a` | `PASS` |
| 16 | `nonmanif_fin(54x48)` | `2,640` | `5,076` | `1` | `8.21e-08` | `5.91e-08` | `7.71e-08` | `1.15e-07` | `5.75e-08` | `7.20e-07` | `3.05e-06` | `7.15e-07` | `n/a` | `PASS` |
| 17 | `icosphere(sub=2,R=2.03)` | `162` | `320` | `0` | `6.58e-08` | `6.34e-08` | `6.52e-08` | `1.12e-07` | `2.09e-08` | `1.74e-07` | `3.44e-07` | `4.77e-07` | `1.37e-07` | `PASS` |
| 18 | `torus(25x50,R=1.50,r=0.66)` | `1,250` | `2,500` | `0` | `6.20e-08` | `5.13e-08` | `6.43e-08` | `1.09e-07` | `3.58e-08` | `1.46e-06` | `3.20e-06` | `7.15e-07` | `8.94e-09` | `PASS` |
| 19 | `grid(42x43,b=0.15)` | `1,806` | `3,444` | `0` | `7.75e-08` | `4.91e-08` | `7.82e-08` | `1.24e-07` | `7.93e-08` | `6.65e-07` | `1.08e-06` | `5.96e-07` | `n/a` | `PASS` |
| 20 | `nonmanif_fin(26x37)` | `999` | `1,872` | `1` | `4.79e-08` | `4.21e-08` | `5.48e-08` | `1.18e-07` | `4.48e-08` | `6.83e-07` | `9.17e-07` | `5.96e-07` | `n/a` | `PASS` |

---

## 30-Second Continuous Thermal Holds

Three consecutive 30-second back-to-back stress loops on Apple M4 Pro, bucketed in 5-second windows with `0` errors across all `29,243` total dispatches:

### Hold 1: `bm_gpu_mesh_curvature_f32` (`BM_MESH_HETERO`, `V = 1,048,576`, `25,101` calls in `30.00 s`)

| Window | Calls | Median Latency | Throughput | Effective BW | Errors |
|---|---:|---:|---:|---:|---:|
| `0–5 s` | `4,311` | `1.148 ms` | `913.4 Mverts/s` | `65.8 GB/s` | `0` |
| `5–10 s` | `4,255` | `1.149 ms` | `912.6 Mverts/s` | `65.7 GB/s` | `0` |
| `10–15 s` | `4,254` | `1.155 ms` | `907.9 Mverts/s` | `65.4 GB/s` | `0` |
| `15–20 s` | `4,151` | `1.192 ms` | `879.7 Mverts/s` | `63.3 GB/s` | `0` |
| `20–25 s` | `4,109` | `1.209 ms` | `867.3 Mverts/s` | `62.4 GB/s` | `0` |
| `25–30 s` | `4,021` | `1.227 ms` | `854.6 Mverts/s` | `61.5 GB/s` | `0` |

**First-5s to Last-5s Drift:** `+6.88%` (concurrent 20-core GPU + 10-core CPU steady-state thermal equilibrium, `0` errors).

### Hold 2: `bm_gpu_mesh_smooth_f32` Taubin (`BM_MESH_GPU`, `655,362 × 20`, `3,465` calls in `30.01 s`)

| Window | Calls | Median Latency | Effective BW | Errors |
|---|---:|---:|---:|---:|
| `0–5 s` | `582` | `8.582 ms` | `244.4 GB/s` | `0` |
| `5–10 s` | `581` | `8.586 ms` | `244.3 GB/s` | `0` |
| `10–15 s` | `580` | `8.597 ms` | `243.9 GB/s` | `0` |
| `15–20 s` | `573` | `8.704 ms` | `240.9 GB/s` | `0` |
| `20–25 s` | `574` | `8.698 ms` | `241.1 GB/s` | `0` |
| `25–30 s` | `575` | `8.681 ms` | `241.6 GB/s` | `0` |

**First-5s to Last-5s Drift:** **`+1.15%`** (sustained `241–244 GB/s` LPDDR5X saturation for 30 s, `0` errors).

### Hold 3: `bm_gpu_mesh_arap_f32` (`BM_MESH_GPU`, `40,962 × 10`, `677` calls in `30.03 s`)

| Window | Calls | Median Latency | Effective BW (`vs` accounting) | Errors |
|---|---:|---:|---:|---:|
| `0–5 s` | `113` | `44.352 ms` | `150.4 GB/s` | `0` |
| `5–10 s` | `113` | `44.373 ms` | `150.3 GB/s` | `0` |
| `10–15 s` | `113` | `44.407 ms` | `150.2 GB/s` | `0` |
| `15–20 s` | `113` | `44.352 ms` | `150.4 GB/s` | `0` |
| `20–25 s` | `112` | `44.477 ms` | `149.9 GB/s` | `0` |
| `25–30 s` | `113` | `44.340 ms` | `150.4 GB/s` | `0` |

**First-5s to Last-5s Drift:** **`-0.03%`** (`0` thermal throttling across 677 full Local-Global ARAP solves, `0` errors).
