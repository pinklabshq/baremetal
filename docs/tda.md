# Baremetal Topological Data Analysis & Persistent Homology Engine (`tda`)

## Architecture Overview

The `tda` module provides a self-contained, Apple-compute-free topological data analysis and persistent homology engine inside `libbaremetal.dylib`, targeting Apple Silicon across three execution tiers:

- **10-Core Normal-Mode ARM64 NEON CPU (`src/cpu_tda.c`):** Pure C11 with normal-mode NEON SIMD (`0` SVE instructions outside streaming mode), lock-free per-thread scratch managed via `pthread_key_t` destructors, direct `/ scale` rescaling for extreme magnitudes ($10^{\pm 20}$), and deterministic multi-threading via `bm_sme_pool_run`.
- **20-Core Metal GPU (`src/gpu_tda.m`):** Runtime-compiled pure compute Metal Shading Language (`MTLMathModeSafe`), single-`MTLCommandBuffer` pipelines for every operation, `threadExecutionWidth == 32u` guards on every simdgroup-32 pipeline, per-slot `MTLSharedEvent` scratch pooling (zero `addCompletedHandler`), and composable `_encode` entry points that validate all descriptors and pre-allocate all scratch buffers (`<= UINT32_MAX` per buffer, `<= 4 GiB` total) before opening `[cb computeCommandEncoder]`.
- **Whole-Machine Unified-Memory Heterogeneous Execution (`BM_TDA_HETERO`):** Splits independent cloud batches (`h0_persistence`), diagram batches (`vectorize`), and upper-triangular diagram-pair blocks (`diagram_dist`) across the 20-core GPU and 10-core CPU on strict **128-byte cache-line-disjoint output boundaries**. Warm-clock EMA calibration uses hardware `cb.GPUStartTime..GPUEndTime` timestamps on calibration probes and periodic 64-call recalibration ticks, with a 32-call GPU-alone guard and explicit `bm_gpu_tda_set_split` override.

`libbaremetal.dylib` links strictly against `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libSystem`, and `libobjc` (`0` undefined symbols from `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`).

---

## Algorithms & Topological Guarantees

### 1. Batched Exact $H_0$ Persistence (`bm_{cpu,gpu}_tda_h0_persistence_f32`)

Computes exact 0-dimensional Vietoris–Rips persistence diagrams `(birth = 0, death = d_e)` and essential component counts $\beta_0$ across $B$ point clouds in $\mathbb{R}^D$ ($D \in [1, 64]$) or explicit sparse weighted graphs (`BM_TDA_H0_EDGES`):

- **Point clouds ($N \le 512$):** One threadgroup per cloud (`128` threads for $N \le 256$, `256` threads for $N \le 512$) keeping vertex coordinates in named `float4` registers (`a0..a3`, `b0..b3`) for $D \le 16$ at normal scale, eliminating device-memory traffic inside the Prim inner loop. Larger clouds ($N > 512$) run 256-thread device-scratch Prim with parallel Batcher odd-even mergesort.
- **Explicit edge lists:** Parallel multi-pass Borůvka minimum spanning forest with exact lexicographic tie-breaking `(weight, min(u, v), max(u, v))`.
- **Verification:** Matches independent pure-`double` Kruskal MST to `< 1e-6` relative $L_2$ on deaths and `< 1e-5` on total persistence, recovers exact $K$ clusters at intermediate radius and $K-1$ inter-cluster deaths at full radius, and satisfies the Bottleneck Stability Theorem $d_\infty(\operatorname{Dgm}_0(X), \operatorname{Dgm}_0(Y)) \le 2\,d_H(X, Y)$.

### 2. Single-CB Vietoris–Rips Filtered Clique Complex (`bm_{cpu,gpu}_tda_rips_build_f32`)

Constructs the thresholded Vietoris–Rips 1-skeleton and 2-skeleton up to radius $r_{\max}$ inside a single `MTLCommandBuffer`:

1. Validates coordinates and computes overflow-safe distance scaling (`NONFINITE > RANGE`).
2. Computes exact per-vertex upper-triangular degrees (1 simdgroup per row, squared-distance early reject before `sqrt`), 3-level exclusive prefix scan, and atomic-free CSR adjacency fill.
3. Sorts edges by `(diameter, Macaulay(i, j))` where $\operatorname{Macaulay}(i, j) = \binom{j}{2} + i$ using adaptive multi-pass 8-bit GPU LSB radix sort.
4. Counts and enumerates ordered triangles $(i < j < k)$ via simdgroup-parallel CSR intersection with filtration diameter $f(i, j, k) = \max(d_{ij}, d_{jk}, d_{ik})$, sorts by `(diameter, Macaulay(i, j, k))` where $\operatorname{Macaulay}(i, j, k) = \binom{k}{3} + \binom{j}{2} + i$, and emits exact sparse $\mathbb{F}_2$ boundary columns $(\partial_1, \partial_2)$.

Every triangle satisfies the exact chain-complex identity $\partial_1 \circ \partial_2 = 0 \pmod 2$ (every vertex of the 3 boundary edges cancels in pairs under XOR), and capacity exceedance returns `BM_ERR_RANGE` deterministically.

### 3. Ripser Bottom-Up Cohomology $\mathbb{F}_2$ Reduction (`bm_{cpu,gpu}_tda_ph_reduce_u32`)

Executes exact persistent homology over $\mathbb{F}_2$ on filtered simplicial complexes $(\partial_1, \partial_2, \partial_3)$ by persistent cohomology duality ($\partial_1 \to \delta^1 = \partial_2^\perp \to \delta^2 = \partial_3^\perp$):

- **Parallel Directed Elder-Rule Borůvka ($H_0$):** First commits all apparent 0-dimensional pairs (`min_cof[max(u, v)] == e`) in one pass and flattens chains via 5-hop race-free ping-pong pointer jumping. Surviving cross-component edges run indirect-dispatched Directed Elder-Rule Borůvka passes: for any component root $y$ whose strict minimum-index incident cross-edge $e = (u, v)$ connects $y = \max(r_u, r_v)$ to $o = \min(r_u, r_v) < y$, no earlier edge touches $y$ and $o$'s root at time $e$ is $\le o < y$, so Elder Rule mathematically guarantees $(y, e)$ is an exact $H_0$ persistence pair. All $V - \beta_0$ death edges are marked in `clr_edge` for cohomology clearing.
- **Cohomology Clearing & Bauer Apparent Pairs ($\delta^1, \delta^2$):** In reversed column/row indexing $u = (n_{\text{rows}} - 1) - r$, $v = (n_{\text{cols}} - 1) - f$, every death $k$-simplex from dimension $k-1$ has a coboundary column strictly dependent on earlier columns (Bauer's cohomology clearing lemma) and is skipped. Every remaining facet $r$ whose oldest cofacet $f = \min\operatorname{cof}(r)$ satisfies $r = \max\partial(f)$ is an apparent pair committed immediately with zero column additions.
- **Swap-Enabled Indirect Wavefronts:** Remaining active columns execute Zhang–Xiao–Wang swap-enabled parallel elimination passes using 12-byte `MTLDispatchThreadgroupsIndirectArguments` so completed queues dispatch `0` threadgroups with zero host synchronization.
- **Verification:** Bit-exact pair parity (`memcmp == 0`) against an independent standard left-to-right $\mathbb{F}_2$ reducer, exact Euler–Poincaré identity $\beta_0 - \beta_1 + \beta_2 - \beta_3 = V - E + F - T$, and exact canonical manifold Betti numbers: sampled circle $S^1$ $(1, 1, 0)$, triangulated sphere $S^2$ $(1, 0, 1)$, flat torus $T^2$ $(1, 2, 1)$, disjoint union $S^1 \sqcup S^2 \sqcup T^2$ $(3, 3, 2)$, and solid 3-ball with $\partial_3$ $(1, 0, 0, 0)$.

### 4. Single-CB 2D/3D Cubical Lower-Star Discrete Morse Persistence (`bm_{cpu,gpu}_tda_cubical_ph_f32`)

Implements the exact Robins–Wood–Sheppard (2011) `ProcessLowerStars` algorithm on 2D fields ($N_x \times N_y$) and 3D scalar volumes ($N_x \times N_y \times N_z$) in a single `MTLCommandBuffer`:

- Each `8×8×4` threadgroup loads a `10×10×6` halo tile into 2.4 KiB of threadgroup SRAM, classifying every voxel's lower-star link directly from SRAM without stack-spilling neighbor tables, emitting only sparse critical cells $(c_0, c_1, c_2, c_3)$ and discrete Morse gradient pointers.
- Parallel steepest-descent tracing resolves exact $H_0$ merge-tree persistence; Alexander-dual tracing resolves exact top homology (2D $H_1$ and 3D $H_2$); 3D $H_1$ extracts exact Morse boundary columns between critical 1- and 2-cells and reduces over $\mathbb{F}_2$.
- **Verification:** Exact Discrete Morse Euler invariant $c_0 - c_1 + c_2 - c_3 = 1$ on the contractible grid box, exact sublevel-set Euler characteristic $\chi(\{f \le t\}) = \beta_0(t) - \beta_1(t) + \beta_2(t)$ at arbitrary thresholds, bit-exact CPU/GPU parity, and exact sublevel stability $d_\infty(\operatorname{Dgm}(f), \operatorname{Dgm}(f+\delta)) \le \|\delta\|_\infty$.

### 5. Whole-Machine Persistence Vectorization (`bm_{cpu,gpu}_tda_vectorize_f32`)

Computes batched Persistence Images (`PI`), top-$K$ Persistence Landscapes (`PL`), and Betti curves across $B$ diagrams:

- **Separable `simdgroup_matrix` MMA Persistence Images:** Exploits the exact Gaussian factorization
  $$I_b(y, x) = \sum_{i=1}^{m_b} w(p_i)\exp\!\left(-\frac{(v_y - p_i)^2}{2\sigma^2}\right)\exp\!\left(-\frac{(u_x - b_i)^2}{2\sigma^2}\right) = \bigl(E_y^{(b)}\,E_x^{(b)}\bigr)_{y,x},$$
  tiling $E_y$ and $E_x$ on-the-fly in threadgroup SRAM and accumulating `32×32` output tiles with hardware `simdgroup_float8x8` matrix multiply-accumulate instructions (`BM_TDA_WEIGHT_LINEAR`, `BM_TDA_WEIGHT_RAMP`, `BM_TDA_WEIGHT_ARCTAN`).
- **Top-$K$ Landscapes & Betti Curves:** Exact monotone envelopes $\Lambda_1(t) \ge \Lambda_2(t) \ge \dots \ge \Lambda_K(t) \ge 0$ and exact counts $\beta(t) = |\{i : b_i \le t < d_i\}|$.

### 6. Batched Exact Bottleneck & $p$-Wasserstein Distances (`bm_{cpu,gpu}_tda_diagram_dist_f32`)

Computes exact symmetric $B \times B$ pairwise diagram distance matrices:

- **Bottleneck ($d_\infty$):** Exact binary search over IEEE-754 monotonic float keys paired with deterministic 64-bit-word bitset Hopcroft–Karp bipartite matching (two GPU tiers: 4 simdgroups/TG for $M \le 64$, 256-thread TG for $64 < M \le 256$).
- **$p$-Wasserstein ($p \in \{1, 2\}$):** Exact shortest-augmenting-path Jonker–Volgenant / Hungarian linear assignment with diagonal projection costs $\frac{1}{2}(d_i - b_i)$ on the augmented diagram matching problem.
- **Verification:** Matches pure-`double` augmented $(m+n) \times (m+n)$ Hungarian reference to `< 1e-5` and satisfies exact metric axioms ($D_{aa} = 0$, $D_{ab} = D_{ba}$, triangle inequality $D_{ac} \le D_{ab} + D_{bc} + 10^{-5}$).

---

## API & Validation Contract

Header: `include/baremetal/tda.h` (re-exported via `include/baremetal/baremetal.h`).

- **Status priority:** `BM_ERR_NONFINITE > BM_ERR_RANGE > BM_ERR_ARG` across both descriptor parameter checks (`bm_tda_*_params_check`) and data validation (including `MTLStorageModePrivate` GPU buffers).
- **Private-buffer matrix:** `BM_TDA_CPU` and `BM_TDA_HETERO` reject any `MTLStorageModePrivate` buffer with `BM_ERR_ARG`; `BM_TDA_GPU` and `BM_TDA_AUTO` accept private inputs and outputs (routing `AUTO` to GPU whenever any buffer is private) and mirror exact `uint32_t` counts into `bm_tda_info` via a dedicated 64-byte shared status buffer.
- **Composable `_encode` APIs:** All 6 operations provide `bm_gpu_tda_*_encode` entry points taking a caller-owned `MTLCommandBuffer` and arbitrary 4-byte-aligned buffer offsets with 32-bit offset-wraparound guards and optional 12-word summary output (`BM_TDA_SUMMARY_WORDS`).

---

## Apple M4 Pro Benchmark Results (`bm vs --cold --reps 3`)

Measured on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, macOS 27.2) with `info = NULL` in all timed loops and all 12 `--corrupt` negative probes (`6 cases × {ours, base}`) verified returning `rc = 1`.

### 1. `tda.hetero.h0_persistence.f32` (Batched $H_0$ Persistence, $D=16$)

| Size ($B \times N$) | Winning Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `64x256` | `gcd.10c` | 3.037 | 0.631 | **4.81x** | 1.938 | 0.934 | **2.07x** | `deaths rel=3.54e-08 b0=1` |
| `128x256` | `gcd.10c` | 3.822 | 2.238 | **1.71x** | 3.773 | 1.794 | **2.10x** | `deaths rel=4.58e-08 b0=1` |
| `256x256` | `gcd.10c` | 7.589 | 3.352 | **2.26x** | 7.331 | 1.828 | **4.01x** | `deaths rel=4.78e-08 b0=1` |
| `256x512` | `gcd.10c` | 24.227 | 6.501 | **3.73x** | 24.515 | 5.819 | **4.21x** | `deaths rel=4.86e-08 b0=1` |

### 2. `gpu.tda.rips_build.f32` (Single-CB Vietoris–Rips Clique Builder)

| Size ($N \times D$) | Winning Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `512x16` | `gcd.10c` | 0.974 | 0.776 | **1.26x** | 0.902 | 0.798 | **1.13x** | `E=2708 F=5670 ed=6.35e-08 d1d2=1` |
| `1024x16` | `gcd.10c` | 2.137 | 0.963 | **2.22x** | 2.249 | 0.998 | **2.25x** | `E=5220 F=10435 ed=6.58e-08 d1d2=1` |
| `2048x16` | `gcd.10c` | 5.690 | 1.509 | **3.77x** | 6.602 | 1.537 | **4.30x** | `E=9934 F=18853 ed=6.28e-08 d1d2=1` |
| `4096x16` | `gcd.10c` | 17.627 | 3.245 | **5.43x** | 17.322 | 3.349 | **5.17x** | `E=17953 F=30308 ed=6.23e-08 d1d2=1` |

### 3. `gpu.tda.ph_reduce.u32` (Ripser Bottom-Up Cohomology $\mathbb{F}_2$ Reducer on Triangulated $T^2$)

| Size ($N_{\text{simplices}}$) | Winning Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `65536` | `gcd.10c` | 0.360 | 0.805 | 0.45x | 0.461 | 0.803 | 0.57x | `b=(1,2,1) eul=1 pairs=1` |
| `131072` | `gcd.10c` | 0.797 | 1.016 | 0.78x | 0.918 | 1.000 | 0.92x | `b=(1,2,1) eul=1 pairs=1` |
| `262144` | `gcd.10c` | 1.902 | 1.297 | **1.47x** | 1.969 | 1.597 | **1.23x** | `b=(1,2,1) eul=1 pairs=1` |
| `524288` | `gcd.10c` | 4.442 | 1.763 | **2.52x** | 4.689 | 1.749 | **2.68x** | `b=(1,2,1) eul=1 pairs=1` |

*(At 65k–131k simplices, sub-millisecond CPU cache-resident cohomology beats Metal command-buffer dispatch latency; GPU overtakes CPU above ~160k simplices and reaches 2.52x–2.68x at 524k simplices.)*

### 4. `gpu.tda.cubical_ph.f32` (Single-CB 3D Robins–Wood–Sheppard Discrete Morse PH)

| Size ($N_x \times N_y \times N_z$) | Winning Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `64x64x64` | `gcd.10c` | 9.277 | 1.736 | **5.35x** | 9.249 | 1.756 | **5.27x** | `chi=1 c=(123,310,222,34) h0=0 hd=0` |
| `128x128x128` | `gcd.10c` | 54.832 | 6.943 | **7.90x** | 53.598 | 6.958 | **7.70x** | `chi=1 c=(128,315,222,34) h0=0 hd=0` |
| `192x192x192` | `gcd.10c` | 157.689 | 16.332 | **9.66x** | 155.737 | 16.202 | **9.61x** | `chi=1 c=(119,319,235,34) h0=0 hd=0` |
| `256x256x256` | `gcd.10c` | 469.420 | 33.518 | **14.01x** | 362.580 | 32.804 | **11.05x** | `chi=1 c=(116,300,220,35) h0=0 hd=0` |

### 5. `tda.hetero.vectorize.f32` (Batched 64×64 Persistence Images + 5×128 Persistence Landscapes)

Races all 6 passing baselines (`mpsg.exl1.ev`, `mpsg.exl0.ev`, `mpsg.l1.ev`, `mpsg.l0.ev`, Accelerate `vforce.10c`, and `gcd.10c`):

| Size ($B \times M$) | Winning Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `256x512` | `mpsg.exl0.ev` / `mpsg.l0.ev` | 6.286 | 0.960 | **6.55x** | 6.280 | 0.987 | **6.36x** | `PI=7.09e-08 PL=0.00e+00 ord=1` |
| `512x512` | `mpsg.l0.ev` | 12.452 | 2.944 | **4.23x** | 12.431 | 1.945 | **6.39x** | `PI=7.12e-08 PL=0.00e+00 ord=1` |
| `1024x512` | `mpsg.exl1.ev` / `mpsg.exl0.ev` | 24.517 | 6.403 | **3.83x** | 24.901 | 3.621 | **6.88x** | `PI=7.12e-08 PL=0.00e+00 ord=1` |
| `2048x512` | `mpsg.exl1.ev` / `mpsg.l0.ev` | 48.447 | 6.344 | **7.64x** | 48.425 | 6.344 | **7.63x** | `PI=7.11e-08 PL=0.00e+00 ord=1` |

### 6. `tda.hetero.diagram_dist.f32` (All-Pairs Exact Bottleneck $d_\infty$ + 2-Wasserstein Distance Matrices)

| Size ($B \times M$) | Winning Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Check |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `32x64` | `gcd.10c` | 14.102 | 4.757 | **2.97x** | 12.254 | 4.757 | **2.58x** | `BN=0.00e+00 W2=5.51e-08 sym=1` |
| `64x64` | `gcd.10c` | 59.537 | 13.551 | **4.39x** | 62.955 | 16.814 | **3.74x** | `BN=0.00e+00 W2=5.32e-08 sym=1` |
| `128x64` | `gcd.10c` | 238.064 | 45.502 | **5.23x** | 254.323 | 47.085 | **5.40x** | `BN=0.00e+00 W2=5.48e-08 sym=1` |
| `256x64` | `gcd.10c` | 1534.440 | 189.275 | **8.11x** | 1375.608 | 150.392 | **9.15x** | `BN=0.00e+00 W2=5.50e-08 sym=1` |

---

## 20-Shape Non-Default Survey (`seed=165`, `--reps 2`)

All 20 non-default shapes across all 6 cases (including anisotropic 3D volumes and the $M > 64$ 256-thread distance-matrix tier) passed verification (`20/20 pass`):

| # | Case | Size | Winning Base | Base (ms) | Ours (ms) | Ratio | Check |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | `tda.hetero.h0_persistence.f32` | `48x192` | `gcd.10c` | 0.834 | 0.504 | **1.65x** | `pass (rel=4.24e-08 b0=1)` |
| 2 | `tda.hetero.h0_persistence.f32` | `96x320` | `gcd.10c` | 4.299 | 2.517 | **1.71x** | `pass (rel=4.28e-08 b0=1)` |
| 3 | `tda.hetero.h0_persistence.f32` | `160x384` | `gcd.10c` | 9.424 | 3.594 | **2.62x** | `pass (rel=4.56e-08 b0=1)` |
| 4 | `tda.hetero.h0_persistence.f32` | `192x448` | `gcd.10c` | 14.776 | 4.272 | **3.46x** | `pass (rel=4.71e-08 b0=1)` |
| 5 | `gpu.tda.rips_build.f32` | `384x12` | `gcd.10c` | 0.684 | 0.656 | **1.04x** | `pass (E=2061 F=4360 d1d2=1)` |
| 6 | `gpu.tda.rips_build.f32` | `768x20` | `gcd.10c` | 1.409 | 0.869 | **1.62x** | `pass (E=3944 F=7918 d1d2=1)` |
| 7 | `gpu.tda.rips_build.f32` | `1536x12` | `gcd.10c` | 3.088 | 1.118 | **2.76x** | `pass (E=7686 F=14935 d1d2=1)` |
| 8 | `gpu.tda.rips_build.f32` | `3072x24` | `gcd.10c` | 12.795 | 2.975 | **4.30x** | `pass (E=13055 F=21627 d1d2=1)` |
| 9 | `gpu.tda.ph_reduce.u32` | `49152` | `gcd.10c` | 0.211 | 0.830 | 0.25x | `pass (b=(1,2,1) eul=1 pairs=1)` |
| 10 | `gpu.tda.ph_reduce.u32` | `98304` | `gcd.10c` | 1.124 | 0.914 | **1.23x** | `pass (b=(1,2,1) eul=1 pairs=1)` |
| 11 | `gpu.tda.ph_reduce.u32` | `196608` | `gcd.10c` | 1.256 | 1.140 | **1.10x** | `pass (b=(1,2,1) eul=1 pairs=1)` |
| 12 | `gpu.tda.ph_reduce.u32` | `393216` | `gcd.10c` | 5.527 | 1.541 | **3.59x** | `pass (b=(1,2,1) eul=1 pairs=1)` |
| 13 | `gpu.tda.cubical_ph.f32` | `48x56x64` | `gcd.10c` | 5.990 | 1.357 | **4.41x** | `pass (chi=1 h0=0 hd=0)` |
| 14 | `gpu.tda.cubical_ph.f32` | `96x112x104` | `gcd.10c` | 26.601 | 4.975 | **5.35x** | `pass (chi=1 h0=0 hd=0)` |
| 15 | `gpu.tda.cubical_ph.f32` | `160x144x128` | `gcd.10c` | 64.871 | 8.360 | **7.76x** | `pass (chi=1 h0=0 hd=0)` |
| 16 | `tda.hetero.vectorize.f32` | `192x384` | `vforce.10c` | 3.213 | 1.699 | **1.89x** | `pass (PI=7.10e-08 PL=0 ord=1)` |
| 17 | `tda.hetero.vectorize.f32` | `640x448` | `vforce.10c` | 13.550 | 2.794 | **4.85x** | `pass (PI=7.06e-08 PL=0 ord=1)` |
| 18 | `tda.hetero.vectorize.f32` | `1536x320` | `vforce.10c` | 21.627 | 4.536 | **4.77x** | `pass (PI=7.09e-08 PL=0 ord=1)` |
| 19 | `tda.hetero.diagram_dist.f32` | `48x48` | `gcd.10c` | 14.771 | 5.891 | **2.51x** | `pass (BN=0 W2=5.56e-08 sym=1)` |
| 20 | `tda.hetero.diagram_dist.f32` | `96x80` | `gcd.10c` | 188.864 | 99.611 | **1.90x** | `pass (BN=0 W2=5.47e-08 sym=1)` |

---

## 6 × 30-Second Sustained Thermal Holds

Continuous back-to-back execution at the largest default size of each case with end-of-hold numerical verification:

| Case | Size | Duration | Iterations | Mean (ms) | First 10s (ms) | Last 10s (ms) | Drift | Min / Max (ms) | Check |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `tda.hetero.h0_persistence.f32` | `256x512` | 30.00 s | 5,208 | 5.761 | 5.980 | 5.679 | -5.03% | 5.569 / 20.231 | `PASS` |
| `gpu.tda.rips_build.f32` | `4096x16` | 30.00 s | 9,337 | 3.213 | 3.206 | 3.220 | +0.44% | 3.158 / 4.128 | `PASS` |
| `gpu.tda.ph_reduce.u32` | `524288` | 30.00 s | 17,665 | 1.698 | 1.692 | 1.670 | -1.28% | 1.604 / 20.032 | `PASS` |
| `gpu.tda.cubical_ph.f32` | `256x256x256` | 30.05 s | 949 | 31.667 | 31.181 | 32.647 | +4.70% | 31.114 / 143.938 | `PASS` |
| `tda.hetero.vectorize.f32` | `2048x512` | 30.00 s | 4,008 | 7.486 | 7.268 | 8.068 | +11.01% | 6.516 / 215.431 | `PASS` |
| `tda.hetero.diagram_dist.f32` | `256x64` | 30.22 s | 167 | 180.977 | 174.704 | 236.752 | +35.52% | 143.514 / 589.003 | `PASS` |
