# Large-Scale Sparse Linear, Quadratic, and Second-Order Cone Optimization (`lp`)

`include/baremetal/lp.h` provides a self-contained sparse convex optimization
engine across Apple Silicon CPU, Metal GPU, and unified-memory heterogeneous
execution (`BM_LP_CPU`, `BM_LP_GPU`, `BM_LP_AUTO`, `BM_LP_HETERO`).
`libbaremetal.dylib` links no Apple compute frameworks (`Accelerate`, `MPS`,
`MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML`).

## Architecture

- **CPU (`src/cpu_lp.c`)**: Normal-mode 10-core NEON execution (`0` SVE
  instructions outside streaming mode) dispatched through `bm_sme_pool_run`.
  Uniform 8-element SOC and rotated SOC cones execute 4 cones per iteration
  using 4-wide `vsqrtq_f32` and `vdivq_f32` with inline exponent-bit finiteness
  checks.
- **Metal GPU (`src/gpu_lp.m`)**: Runtime-compiled Metal shaders built with
  `MTLMathModeSafe` and cached per `id<MTLDevice>` with ARC-safe cleanup.
  All iterative solvers execute inside a single `MTLCommandBuffer` using
  `dispatchThreadgroupsWithIndirectBuffer` for early KKT convergence exit and
  48-bit Knuth `TwoSum` compensated `float2` reductions.
- **Scratch pool & composability**: Composable `bm_gpu_lp_*_encode` entry
  points accept arbitrary 4-byte-aligned buffer offsets, arbitrary
  `MTLStorageModePrivate` inputs/outputs, and optional `BM_LP_SUMMARY_FLOATS`
  summary buffers. Scratch slots are gated by per-slot `MTLSharedEvent`
  signaling without `addCompletedHandler`.
- **Whole-machine `BM_LP_HETERO`**: Partitions batched cone projections, Ruiz
  equilibration row sweeps, and multi-scenario PDLP/QP batches across the
  20-core Metal GPU and 10 P-cores on 128-byte cache-line-disjoint boundaries
  with EMA throughput calibration, automatic `frac <= 0.0` CPU fallback for
  L2-resident workloads, and periodic 64-call recalibration.

## Operations and Mathematical Guarantees

1. **Modified Ruiz + Pock-Chambolle Equilibration
   (`bm_{cpu,gpu}_lp_equilibrate_f32`, `_encode`)**
   - Alternates $L_\infty$ Ruiz row/column scaling passes with an optional
     final $L_1$ Pock-Chambolle pass on CSR matrix $A \in \mathbb{R}^{m \times n}$,
     producing strictly positive diagonal factors $(D_r, D_c)$ and
     $\tilde{A}_{ij} = D_{r,i} A_{ij} D_{c,j}$ in one command buffer.
   - Reduces row/column $\infty$-norm condition ratios monotonically while
     clamping scale updates to `[1 / max_scale, max_scale]` and matching a
     pure-`double` reference to `rel_l2 < 1e-5`.

2. **Restarted Adaptive PDLP Linear Program Solver
   (`bm_{cpu,gpu}_lp_pdlp_f32`, `_encode`)**
   - Solves $\min_{l_x \le x \le u_x} c^T x$ subject to
     $l_c \le A x \le u_c$ (single or batched right-hand sides/costs over shared
     sparse CSR $A$, with optional pre-transposed CSR $A^T$).
   - Combines adaptive primal-dual step sizes $\eta$ from movement-to-interaction
     bounds, KKT-monitored ergodic restarts, primal-weight $\omega$ updates,
     48-bit compensated inner products, and Farkas primal/dual infeasibility
     ray certificates.
   - Verified for strong duality
     $|c^T x - d(y)| / (1 + |c^T x| + |d(y)|) < 10^{-4}$ and relative primal/dual
     KKT residuals $< 10^{-4}$.

3. **Matrix-Free Sparse Convex QP ADMM Solver
   (`bm_{cpu,gpu}_lp_qp_admm_f32`, `_encode`)**
   - Solves $\min_x \frac{1}{2} x^T P x + q^T x$ subject to $l \le A x \le u$
     ($P \succeq 0$ symmetric CSR) via OSQP-style over-relaxed ADMM with
     Jacobi-preconditioned inner Conjugate Gradient (zero dense fill-in) and
     adaptive $\rho$ updates.
   - Inner CG fuses step-length $\alpha$ reduction into `lp_qp_cg_xr` and
     $\beta$ + search-direction update into `lp_qp_cg_beta_p` via parity-slotted
     dot-product state, eliminating per-iteration control dispatches and
     achieving stationarity $\|P x + q + A^T y\|_\infty < 10^{-4}$ and
     complementary slackness $y^T(A x - z) = 0$.

4. **Product-Cone Euclidean Projections & Sparse SOCP
   (`bm_{cpu,gpu}_lp_cone_project_f32`, `bm_{cpu,gpu}_lp_socp_f32`, `_encode`)**
   - Projects Cartesian products of Zero ($\{0\}$), Non-negative Orthant
     ($\mathbb{R}_+^d$), Box ($[l, u]$), Second-Order Cone ($\mathcal{Q}_d$),
     Rotated Second-Order Cone ($\mathcal{Q}_d^r$ via orthogonal isometry), and
     Free ($\mathbb{R}^d$) cones. Uniform 16-byte-aligned 8-element SOC/RSOC
     cones execute in a single `float4` streaming GPU pass (`lp_cone_uniform8`)
     and 4-cone NEON SIMD on CPU.
   - Verified for idempotence $\Pi_K(\Pi_K(z)) = \Pi_K(z)$, Moreau decomposition
     $z = \Pi_K(z) - \Pi_{K^*}(-z)$ with
     $|\langle \Pi_K(z), \Pi_{K^*}(-z) \rangle| < 10^{-6}$, and
     non-expansiveness $\|\Pi_K(x) - \Pi_K(y)\|_2 \le \|x - y\|_2$.
   - Sparse SOCP solves $\min c^T x$ subject to $A x + s = b,\; s \in \mathcal{K}$
     in a single command buffer with dual-cone projection, KKT restarts, and
     Farkas conic infeasibility detection.

## Validation and Numerical Contract

- **Error priority**: `BM_ERR_NONFINITE` strictly outranks `BM_ERR_RANGE` across
  CPU, GPU, HETERO slices, and auxiliary buffers (`box_l`, `box_u`, bounds, CSR
  values, and initial iterates).
- **Scale safety**: Cone norms and GPU summary L2 reductions use max-scaled
  accumulation to prevent `float32` overflow/underflow across `[1e-35, 1e20]`
  (respecting G16 normal-range `float32` flush-to-zero behavior).
- **Finiteness parity**: Pure-GPU executions detect non-finite KKT objectives
  and summary outputs identically whether `info` is `NULL` or non-`NULL`.

## Benchmarks on Apple M4 Pro (`Mac16,7`)

Measured with `./build/bm vs <case> --cold --reps 3` (`info = NULL` inside
timed loops, 12/12 `--corrupt` probes verified exit `1`, CPU reference
`229 GB/s`, GPU reference `247 GB/s`).

| Case | Size | Winning Apple Baseline | Hot Base | Hot Ours | Hot Ratio | Cold Ratio | Ours GB/s (Hot) | Check |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `lp.hetero.cone_project.f32` | `262144` | `GCD10` | `71.4 us` | `23.3 us` | **3.07x** | **1.30x** | `90.1` | pass |
| `lp.hetero.cone_project.f32` | `1048576` | `vForce+GCD10` | `100.1 us` | `101.8 us` | `0.98x` | `0.91x` | `82.4` | pass |
| `lp.hetero.cone_project.f32` | `4194304` | `vForce+GCD10` | `280.0 us` | `149.9 us` | **1.87x** | **1.86x** | `223.9` | pass |
| `lp.hetero.cone_project.f32` | `8388608` | `vForce+GCD10` | `536.4 us` | `383.1 us` | **1.40x** | **1.94x** | `175.2` (`241.5` cold) | pass |
| `gpu.lp.equilibrate.f32` | `16384x16` | `MPSGraph.L1.ev` | `1.13 ms` | `251.8 us` | **4.48x** | **3.83x** | `112.4` | pass |
| `gpu.lp.equilibrate.f32` | `65536x16` | `MPSGraph.L0.ev` | `3.58 ms` | `1.04 ms` | **3.44x** | **3.47x** | `108.7` | pass |
| `gpu.lp.equilibrate.f32` | `131072x16` | `MPSGraph.L1.ev` | `7.17 ms` | `1.68 ms` | **4.26x** | **4.15x** | `134.5` | pass |
| `gpu.lp.equilibrate.f32` | `262144x16` | `MPSGraph.L0.ev` | `15.01 ms` | `3.30 ms` | **4.55x** | **4.53x** | `137.4` | pass |
| `gpu.lp.pdlp_solve.f32` | `4096x256` | `GCD10+vDSP` | `4.43 ms` | `3.70 ms` | **1.20x** | **1.23x** | `31.7` | pass |
| `gpu.lp.pdlp_solve.f32` | `16384x256` | `GCD10+vDSP` | `17.71 ms` | `4.65 ms` | **3.81x** | **4.34x** | `101.1` | pass |
| `gpu.lp.pdlp_solve.f32` | `65536x256` | `GCD10+vDSP` | `65.63 ms` | `11.11 ms` | **5.91x** | **5.20x** | `169.1` | pass |
| `gpu.lp.pdlp_solve.f32` | `131072x128` | `GCD10+vDSP` | `57.05 ms` | `10.27 ms` | **5.56x** | **6.05x** | `183.0` | pass |
| `gpu.lp.qp_admm.f32` | `4096x128` | `SparseMultiply+vDSP` | `8.52 ms` | `8.11 ms` | **1.05x** | **1.00x** | `85.3` | pass |
| `gpu.lp.qp_admm.f32` | `16384x128` | `SparseMultiply+vDSP` | `35.18 ms` | `9.05 ms` | **3.89x** | **3.76x** | `306.0` | pass |
| `gpu.lp.qp_admm.f32` | `65536x128` | `GCD10+vDSP` | `101.33 ms` | `14.26 ms` | **7.11x** | **7.78x** | `776.5` | pass |
| `gpu.lp.qp_admm.f32` | `131072x64` | `GCD10+vDSP` | `180.00 ms` | `11.46 ms` | **15.71x** | **14.36x** | `966.3` | pass |
| `gpu.lp.socp_solve.f32` | `4096x128` | `GCD10+vDSP` | `3.52 ms` | `3.73 ms` | `0.95x` | `0.94x` | `24.8` | pass |
| `gpu.lp.socp_solve.f32` | `16384x128` | `SparseMultiply+GCD10` | `12.19 ms` | `4.81 ms` | **2.53x** | **3.07x** | `76.7` | pass |
| `gpu.lp.socp_solve.f32` | `32768x128` | `GCD10+vDSP` | `25.23 ms` | `6.59 ms` | **3.83x** | **3.93x** | `112.1` | pass |
| `gpu.lp.socp_solve.f32` | `65536x128` | `GCD10+vDSP` | `47.94 ms` | `11.17 ms` | **4.29x** | **3.93x** | `132.1` | pass |
| `lp.hetero.batch_pdlp.f32` | `32x1024x128` | `GCD10+vDSP` | `3.34 ms` | `3.47 ms` | `0.96x` | `0.83x` | `135.4` | pass |
| `lp.hetero.batch_pdlp.f32` | `64x1024x128` | `GCD10+vDSP` | `6.63 ms` | `4.35 ms` | **1.52x** | **2.06x** | `215.8` (`283.5` cold) | pass |
| `lp.hetero.batch_pdlp.f32` | `128x1024x128` | `GCD10+vDSP` | `12.47 ms` | `5.97 ms` | **2.09x** | **3.14x** | `315.0` | pass |
| `lp.hetero.batch_pdlp.f32` | `64x2048x128` | `GCD10+vDSP` | `12.01 ms` | `6.77 ms` | **1.77x** | **3.21x** | `277.8` (`387.0` cold) | pass |

## 20-Shape Deterministic Survey (`seed=142`, `--reps 3`)

All 20 non-default shapes (including odd dimensions and non-multiple-of-8 tail
cones) pass verification (`20/20`).

| # | Case | Size | Base | Base | Ours | Ratio | Ours GB/s |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `lp.hetero.cone_project.f32` | `6291456` | `vForce+GCD10` | `728.8 us` | `404.7 us` | **1.80x** | `124.4` |
| 2 | `lp.hetero.cone_project.f32` | `3145731` | `GCD10` | `546.1 us` | `631.9 us` | `0.86x` | `39.8` |
| 3 | `lp.hetero.cone_project.f32` | `384000` | `vForce+GCD10` | `73.5 us` | `157.6 us` | `0.47x` | `19.5` |
| 4 | `lp.hetero.cone_project.f32` | `3145728` | `vForce+GCD10` | `418.0 us` | `330.4 us` | **1.27x** | `76.2` |
| 5 | `gpu.lp.equilibrate.f32` | `86861x14` | `MPSGraph.L0.ev` | `4.32 ms` | `1.02 ms` | **4.25x** | `131.2` |
| 6 | `gpu.lp.equilibrate.f32` | `80640x8` | `MPSGraph.L1.ev` | `2.32 ms` | `534.5 us` | **4.33x** | `144.8` |
| 7 | `gpu.lp.equilibrate.f32` | `88711x24` | `MPSGraph.L0.ev` | `7.63 ms` | `2.07 ms` | **3.68x** | `106.9` |
| 8 | `gpu.lp.equilibrate.f32` | `158151x24` | `MPSGraph.exL1.ev` | `14.55 ms` | `3.89 ms` | **3.74x** | `101.4` |
| 9 | `gpu.lp.pdlp_solve.f32` | `76402x128` | `GCD10+vDSP` | `31.26 ms` | `7.19 ms` | **4.35x** | `152.4` |
| 10 | `gpu.lp.pdlp_solve.f32` | `68280x160` | `GCD10+vDSP` | `34.63 ms` | `7.83 ms` | **4.42x** | `156.2` |
| 11 | `gpu.lp.pdlp_solve.f32` | `19044x192` | `GCD10+vDSP` | `18.67 ms` | `3.72 ms` | **5.02x** | `110.1` |
| 12 | `gpu.lp.qp_admm.f32` | `74260x96` | `GCD10+vDSP` | `73.89 ms` | `11.83 ms` | **6.25x** | `795.4` |
| 13 | `gpu.lp.qp_admm.f32` | `17340x64` | `GCD10+vDSP` | `17.11 ms` | `4.74 ms` | **3.61x** | `308.8` |
| 14 | `gpu.lp.qp_admm.f32` | `69394x112` | `GCD10+vDSP` | `77.84 ms` | `13.02 ms` | **5.98x** | `787.7` |
| 15 | `gpu.lp.socp_solve.f32` | `13851x96` | `GCD10+vDSP` | `8.67 ms` | `3.58 ms` | **2.42x** | `65.3` |
| 16 | `gpu.lp.socp_solve.f32` | `6307x128` | `SparseMultiply+GCD10` | `5.36 ms` | `4.13 ms` | **1.30x** | `34.4` |
| 17 | `gpu.lp.socp_solve.f32` | `21853x128` | `GCD10+vDSP` | `16.65 ms` | `5.29 ms` | **3.15x** | `93.0` |
| 18 | `lp.hetero.batch_pdlp.f32` | `96x768x128` | `GCD10+vDSP` | `3.61 ms` | `3.02 ms` | **1.20x** | `349.6` |
| 19 | `lp.hetero.batch_pdlp.f32` | `80x1536x96` | `GCD10+vDSP` | `4.88 ms` | `3.37 ms` | **1.45x** | `391.5` |
| 20 | `lp.hetero.batch_pdlp.f32` | `24x1280x96` | `GCD10+vDSP` | `1.46 ms` | `1.76 ms` | `0.83x` | `187.3` |

## 30-Second Sustained Thermal Holds (`6 x 5s` Windows, `info = NULL`)

| Workload | Shape | W1 (GB/s) | W2 | W3 | W4 | W5 | W6 (GB/s) | Drift (W6 vs W1) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu.lp.equilibrate.f32` | `131072x16` | `124.68` | `121.56` | `99.27` | `109.80` | `117.04` | `110.17` | `-11.64%` |
| `lp.hetero.cone_project.f32` | `4194304` | `82.47` | `81.17` | `78.01` | `86.49` | `77.78` | `80.20` | `-2.75%` |
| `gpu.lp.pdlp_solve.f32` | `65536x128` | `184.35` | `184.81` | `184.80` | `184.91` | `184.83` | `184.75` | `+0.22%` |
| `lp.hetero.batch_pdlp.f32` | `64x1024x128` | `300.12` | `280.47` | `292.60` | `295.18` | `296.79` | `294.09` | `-2.01%` |
