# Whole-Machine Baremetal Parallel Graph Analytics & Shortest-Path Engine (`graph`)

`baremetal` provides a clean-room, Apple-compute-free parallel graph analytics and shortest-path engine spanning 10-core normal-mode ARM64 NEON CPU (`src/cpu_graph.c`), Metal GPU (`src/gpu_graph.m`, compiled at runtime under `MTLMathModeSafe`), and concurrent whole-machine unified-memory execution (`BM_GRAPH_HETERO`):

1. **Direction-Optimizing Push-Pull BFS (`bm_{cpu,gpu}_graph_bfs`, `bm_gpu_graph_bfs_encode`):** Beamer direction-optimizing traversal combining top-down push and zero-atomic word-exclusive bottom-up pull with growing-frontier hysteresis (`cur_size >= prev_size` and `edges > edges_rem / alpha`), optional exact parent-tree reconstruction, SIMDgroup cooperative hub push on GPU, and a `restrict` single-queue L2-resident fast path on low-degree meshes.
2. **Parallel Shortest Paths — Delta-Stepping & Batched Frontier SSSP (`bm_{cpu,gpu}_graph_sssp`, `bm_gpu_graph_sssp_encode`):** 10-core CPU Delta-Stepping with 64 rolling bins plus overflow re-bucketing and bit-preserving non-negative IEEE-754 float min-CAS (`0.0f` and high-dynamic-range weights handled exactly), paired with GPU indirect-dispatch batched-frontier relaxation (`batch_k = 64` default) running all atomics in `MTLStorageModePrivate` memory.
3. **Fused Pull PageRank (`bm_{cpu,gpu}_graph_pagerank`, `bm_gpu_graph_pagerank_encode`):** `BM_GRAPH_F32` (CPU, GPU, HETERO) and `BM_GRAPH_F64` (CPU) with exact dangling-node mass conservation and L1 convergence check. The Metal GPU executes 3 degree-adaptive buckets (`<= 32` 1T/row, `33..512` 8T/row SIMDgroup, `> 512` 1024-NNZ chunked TG + 48-bit `TwoSum` `float2` reduction) inside one command buffer; `BM_GRAPH_HETERO` runs GPU and 10-core CPU concurrently in a single command buffer synchronized via hardware `MTLSharedEvent` lockstep.
4. **Lock-Free Afforest / Shiloach-Vishkin Connected Components (`bm_{cpu,gpu}_graph_cc`, `bm_gpu_graph_cc_encode`):** canonical minimum-vertex-ID labels using neighbor sampling, mode-sampled giant-component skipping (strictly guarded on undirected graphs), lock-free atomic `high -> low` linking, and 16-hop pointer-doubling compression in GPU-private memory.
5. **Exact 64-Bit Degree-Ordered DAG Triangle Counting (`bm_{cpu,gpu}_graph_prepare_triangles`, `bm_{cpu,gpu}_graph_triangles`, `bm_gpu_graph_triangles_encode`):** lazy mutex-protected construction of an exact simple undirected degree-ordered DAG relabeled by ascending `(deg, id)` rank (stripping self-loops and multi-edges), half-range intersection `N^+(a)[p+1..] \cap N^+(b)`, NEON 4x4 `vceqq_u32`+`vextq_u32` merge-path and exponential galloping on CPU, 2-bucket (`1T/edge` + `1-SIMDgroup/edge`) portable lo/hi 64-bit SIMDgroup reductions on GPU, and work-prefix-balanced concurrent `BM_GRAPH_HETERO` execution.

All public declarations live in [`include/baremetal/graph.h`](../include/baremetal/graph.h) as strict C11 (`clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only`, zero Objective-C or Metal headers). `libbaremetal.dylib` links zero Apple compute frameworks (`otool -L` lists only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem`), and `tests/check_streaming.sh` verifies `0` SVE instructions outside streaming functions across `libbaremetal.dylib`, `bm`, and `tests/test_graph`.

---

## Hardware Ceilings & Platform Architecture

Measured on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU STREAM / `247 GB/s` GPU streaming references, macOS 27.2 `26B123`):

| Resource | M4 Pro (`Mac16,7`) Reference | Architectural Impact on `graph` |
| --- | --- | --- |
| Unified DRAM bandwidth | `229 GB/s` CPU / `247 GB/s` GPU streaming | Irregular RMAT gather (`gpu.graph.pagerank.f32`) sustains `215.9–218.0 GB/s` (`88%` of GPU streaming peak); regular 3D grids hit `414.5 GB/s` via GPU SLC/L2 reuse; whole-machine `graph.hetero.triangles` reaches `249.3 GB/s` (`1.09x` of CPU streaming peak) by driving GPU and 10 P-cores simultaneously. |
| Dual 5-core P-CPU clusters | Two 5-core P-clusters (`PCPU` + `PCPU1`), 16 MiB L2 per cluster | On scale-free RMAT (`262K–1M` vertices), 10-core Beamer Push-Pull BFS achieves `196.6–246.4 GB/s` (`12.8x–15.1x` over 10-core GCD push). On low-degree high-diameter 3D meshes (`80x80x80`), keeping `dist[]` owned in one core's private L2 without cross-cluster CAS or 64-bit bitmap store-to-load forwarding stalls beats both 10-core GCD (`2.35x`) and scalar serial queue BFS (`1.03x`). |
| 20-core G16 Metal GPU | `MTLMathModeSafe`, indirect dispatch, `MTLSharedEvent` | Single-CB indirect dispatch removes per-level host synchronization in BFS, SSSP, PageRank, and CC. Staging SSSP and CC atomics in `MTLStorageModePrivate` with an in-CB blit to shared outputs keeps atomic traffic in GPU-private L2/SLC. |
| Unified memory (`MTLStorageModeShared`) | Zero-copy CPU + GPU coherence, 128-byte cache lines | `BM_GRAPH_HETERO` aligns both the split boundary and `max_gpu` (`((total - align) / align) * align`) to 128-byte cache lines (`32` float32 / `32` int32 elements) so GPU and CPU write strictly disjoint lines. |

### Resource Hygiene, Scratch Pooling, & Private-Buffer Policy

- **Callback-Free `MTLSharedEvent` Scratch Pool:** Composable `bm_gpu_graph_*_encode` APIs acquire per-slot scratch from a fixed `8`-slot `BmGraphScratchPool` guarded by `MTLSharedEvent` signals with **zero `[cb addCompletedHandler:...]`** callbacks, avoiding ARC retain cycles and completion-handler thread dispatch overhead.
- **CPU Scratch Pool & Destructor Cleanup:** `src/cpu_graph.c` uses a `4`-slot mutex-protected 128-byte-aligned scratch pool capped at `<= 32 MiB` per slot (plus `+640 B` power-of-2 cache-set skew) with `__attribute__((destructor))` teardown on library unload.
- **Partial-Init Cleanup & Threadgroup Clamping:** `clear_graph_cache()` releases partial pipelines on any shader initialization failure; every compute dispatch clamps dynamic threadgroup size via `clamp_tg` / `align_tg_simd` against `pso.maxTotalThreadsPerThreadgroup`.
- **Adaptive `BM_GRAPH_HETERO` Calibration (`cal_wait`):** Calls `0..3` (when `user_split_frac <= 0`) synchronize with `waitUntilCompleted` so `cb.GPUStartTime` / `cb.GPUEndTime` populate exact GPU compute rates before switching to fast `MTLSharedEvent` spin-waiting (and single-CB lockstep `encodeSignalEvent` / `encodeWaitForEvent` for PageRank).
- **Strict `MTLStorageModePrivate` Policy:** Every active buffer slot (`dist`, `parent`, `ranks`, `comp`, `count`) is validated before dispatch. `BM_GRAPH_CPU` and `BM_GRAPH_HETERO` reject any private buffer with `BM_ERR_ARG`; `BM_GRAPH_GPU`, `BM_GRAPH_AUTO` (routing automatically to GPU), and all composable `bm_gpu_graph_*_encode` APIs accept private buffers natively.

---

## Architectural Shootouts

All shootouts were timed on M4 Pro (`Mac16,7`) with graph structures and DAGs pre-built strictly outside timing:

### 1. PageRank: CPU vs GPU (Single-CB vs 20-CB) vs Whole-Machine `BM_GRAPH_HETERO` (`20` Iters FP32, RMAT)

| Shape | 10-Core CPU (`bm_cpu`) | GPU 20-CB (`batch_k=1`) | GPU 1-CB (`batch_k=20`) | 1-CB Gain | **Whole-Machine `HETERO` (1-CB Lockstep)** | `HETERO` vs Best Single |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `262144x16` | `6.078 ms` | `6.971 ms` | `5.560 ms` | `1.25x` | **`4.958 ms`** | **`1.12x`** |
| `524288x16` | `13.608 ms` | `9.422 ms` | `8.337 ms` | `1.13x` | **`7.671 ms`** | **`1.09x`** |
| `1048576x16` | `29.848 ms` | `17.735 ms` | `16.555 ms` | `1.07x` | **`15.144 ms`** | **`1.09x`** |

Encoding all 20 iterations in one command buffer with mid-CB `MTLSharedEvent` (`encodeSignalEvent` / `encodeWaitForEvent`) handshakes alongside one static-NNZ-balanced CPU thread-pool epoch eliminates 20 command-buffer commits, 20 pool wakeups, single-core initialization, and final host copies (binding `ranks_buf` directly into the final iteration's output slot).

### 2. Triangle Counting: 10-Core NEON CPU vs GPU (2-Bucket) vs Whole-Machine `BM_GRAPH_HETERO`

| Topology | Exact Triangles | 10-Core CPU NEON | GPU (2-Bucket) | **Whole-Machine `HETERO`** | `HETERO` vs Best Single |
| --- | ---: | ---: | ---: | ---: | ---: |
| RMAT `65536x16` | `3,895,990` | `3.949 ms` | `1.419 ms` | **`0.740 ms`** | **`1.92x`** |
| RMAT `131072x16` | `8,785,209` | `9.707 ms` | `4.951 ms` | **`2.567 ms`** | **`1.93x`** |
| RMAT `262144x16` | `19,536,641` | `23.865 ms` | `6.535 ms` | **`4.964 ms`** | **`1.32x`** |
| 3D Mesh `64x64x64` | `3,024,378` | `0.653 ms` | `0.273 ms` | **`0.218 ms`** | **`1.25x`** |

Because DAG edge intersections are read-only and reduce to two independent 64-bit scalars (`gpu_tris + cpu_tris`), `BM_GRAPH_HETERO` splits the DAG work prefix across GPU `[0, split_e)` and 10-core NEON CPU `[split_e, M)` with zero shared writes, outperforming both standalone devices by `1.25x–1.93x`.

### 3. BFS (Push-Only vs Beamer Push-Pull) & SSSP (CPU Delta-Stepping vs GPU Frontier)

- **Push-Only vs Beamer Push-Pull BFS (10-Core CPU):** On scale-free RMAT (`524288x16` and `1048576x16`), Beamer direction-optimizing push-pull (`0.346 ms` / `0.666 ms`) outperforms 10-core parallel top-down push (`gcd.10t`, `4.422 ms` / `10.048 ms`) by **`12.79x–15.09x`** and Apple Accelerate `SparseMultiply` SpMV-BFS (`8.124 ms` / `15.90 ms`) by **`23.5x–23.9x`**.
- **Low-Degree 3D Mesh BFS (`80x80x80`, 237 levels):** Adding the Beamer growing-frontier guard (`cur_size >= prev_size`) prevents late-tail switches into Pull mode on shrinking cube wavefronts, cutting `80x80x80` from `3.05 ms` to `2.38 ms` (vs `2.44 ms` `cpu.1t`, `5.59 ms` `gcd.10t`, and `135.9 ms` `acc.spmv`).
- **SSSP (CPU Delta-Stepping vs GPU Frontier):** On low-diameter weighted RMAT `262144x16`, 10-core CPU Delta-Stepping (`3.963 ms`) is competitive with warm GPU Batched Frontier (`3.269 ms` hot in `bm vs`), whereas on high-diameter weighted 3D grids (`80x80x80`), GPU Batched Frontier (`4.362 ms` hot, `batch_k = 64`, GPU-private atomics) outperforms both 10-core CPU Delta-Stepping (`8.646 ms`, `1.98x`) and 10-core GCD Bellman-Ford (`22.121 ms`, `5.07x`).

---

## Head-to-Head Benchmarks (`bm vs`)

All graph structures, Apple `Accelerate Sparse BLAS` (`SparseMultiply` and `sparse_matrix_vector_product_dense_float`), `MPSGraph` (`L1`, `L0`, `exL1`, `exL0`, and symmetric `.ev` spin-wait), and degree-ordered DAGs are pre-built strictly outside timing. Every benchmark verifies 100% of vertices (or exact 64-bit triangle counts) on both sides and passes `12/12` `--corrupt ours|base` fault-injection gates (`rc = 1`).

> **3D Grid Topology Note:** `64x64x64` and `80x80x80` use a 6-neighbor undirected 3D grid for BFS, SSSP, PageRank, and CC. Because a 6-neighbor grid is bipartite (`0` triangles), `graph.hetero.triangles` uses the 14-neighbor Freudenthal 3D tetrahedral mesh on 3D dimensions (`64x64x64` yields `3,024,378` exact triangles).

| Case | Size | Winning Baseline | Hot Base | Hot Ours | **Hot Ratio** | Cold Base | Cold Ours | **Cold Ratio** | Ours GB/s | Check |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gpu.graph.pagerank.f32` | `65536x16` | `acc.blas` (`mpsg=3.97 ms`) | `3.242 ms` | `1.138 ms` | **`2.85x`** | `2.945 ms` | `1.480 ms` | **`1.99x`** | `157.3` | pass |
| `gpu.graph.pagerank.f32` | `262144x16` | `acc.blas` (`mpsg=15.55 ms`) | `8.692 ms` | `3.392 ms` | **`2.56x`** | `8.481 ms` | `3.392 ms` | **`2.50x`** | `216.6` | pass |
| `gpu.graph.pagerank.f32` | `524288x16` | `acc.blas` (`mpsg=31.44 ms`) | `14.782 ms` | `7.794 ms` | **`1.90x`** | `14.906 ms` | `7.790 ms` | **`1.91x`** | `190.5` | pass |
| `gpu.graph.pagerank.f32` | `64x64x64` | `acc.blas` (`mpsg=6.33 ms`) | `4.730 ms` | `0.817 ms` | **`5.79x`** | `4.277 ms` | `1.087 ms` | **`3.93x`** | `431.7` | pass |
| `graph.hetero.pagerank.f32` | `262144x16` | `acc.blas` (`mpsg=15.52 ms`) | `8.717 ms` | `7.030 ms` | **`1.24x`** | `8.550 ms` | `8.270 ms` | **`1.03x`** | `104.7` | pass |
| `graph.hetero.pagerank.f32` | `524288x16` | `acc.blas` (`mpsg=31.46 ms`) | `14.907 ms` | `8.555 ms` | **`1.74x`** | `14.933 ms` | `8.894 ms` | **`1.68x`** | `173.6` | pass |
| `graph.hetero.pagerank.f32` | `1048576x16` | `acc.blas` (`mpsg=63.62 ms`) | `30.204 ms` | `15.098 ms` | **`2.00x`** | `30.078 ms` | `15.023 ms` | **`2.00x`** | `198.3` | pass |
| `graph.hetero.pagerank.f32` | `80x80x80` | `acc.blas` (`mpsg=12.27 ms`) | `5.788 ms` | `4.753 ms` | **`1.22x`** | `5.767 ms` | `4.884 ms` | **`1.18x`** | `145.2` | pass |
| `cpu.graph.bfs` | `262144x16` | `gcd.10t` (`acc.spmv=4.10 ms`) | `1.989 ms` | `0.135 ms` | **`14.73x`** | `1.956 ms` | `0.169 ms` | **`11.59x`** | `248.9` | pass |
| `cpu.graph.bfs` | `524288x16` | `gcd.10t` (`acc.spmv=7.87 ms`) | `4.402 ms` | `0.329 ms` | **`13.39x`** | `4.182 ms` | `0.355 ms` | **`11.80x`** | `206.8` | pass |
| `cpu.graph.bfs` | `1048576x16` | `gcd.10t` (`acc.spmv=15.76 ms`) | `9.997 ms` | `0.661 ms` | **`15.13x`** | `10.047 ms` | `0.679 ms` | **`14.79x`** | `207.5` | pass |
| `cpu.graph.bfs` | `80x80x80` | `cpu.1t` (`gcd=5.44 ms`) | `2.450 ms` | `2.327 ms` | **`1.05x`** | `2.456 ms` | `2.343 ms` | **`1.05x`** | `12.1` | pass |
| `gpu.graph.sssp.f32` | `131072x16` | `gcd.10t` (`mpsg=7.29 ms`) | `2.957 ms` | `2.244 ms` | **`1.32x`** | `2.924 ms` | `2.247 ms` | **`1.30x`** | `10.8` | pass |
| `gpu.graph.sssp.f32` | `262144x16` | `gcd.10t` (`mpsg=15.26 ms`) | `6.165 ms` | `3.293 ms` | **`1.87x`** | `6.045 ms` | `3.312 ms` | **`1.83x`** | `14.9` | pass |
| `gpu.graph.sssp.f32` | `64x64x64` | `gcd.10t` (`mpsg=70.81 ms`) | `12.529 ms` | `2.936 ms` | **`4.27x`** | `12.466 ms` | `2.936 ms` | **`4.25x`** | `7.1` | pass |
| `gpu.graph.sssp.f32` | `80x80x80` | `gcd.10t` (`mpsg=178.4 ms`) | `22.407 ms` | `4.367 ms` | **`5.13x`** | `22.200 ms` | `4.348 ms` | **`5.11x`** | `9.4` | pass |
| `gpu.graph.cc` | `262144x16` | `gcd.10t` (`mpsg=29.16 ms`) | `2.538 ms` | `0.653 ms` | **`3.88x`** | `2.666 ms` | `0.638 ms` | **`4.18x`** | `53.1` | pass |
| `gpu.graph.cc` | `524288x16` | `gcd.10t` (`mpsg=58.50 ms`) | `6.406 ms` | `0.960 ms` | **`6.67x`** | `6.475 ms` | `1.209 ms` | **`5.36x`** | `73.1` | pass |
| `gpu.graph.cc` | `1048576x16` | `gcd.10t` (`mpsg=117.7 ms`) | `15.242 ms` | `1.630 ms` | **`9.35x`** | `14.499 ms` | `1.619 ms` | **`8.96x`** | `86.6` | pass |
| `gpu.graph.cc` | `80x80x80` | `gcd.10t` (`mpsg=16.88 ms`) | `0.633 ms` | `0.864 ms` | `0.73x` | `0.564 ms` | `0.854 ms` | `0.66x` | `35.3` | pass |
| `graph.hetero.triangles` | `65536x16` | `gcd.merge` (`cpu=73.1 ms`) | `7.955 ms` | `0.925 ms` | **`8.60x`** | `7.953 ms` | `1.625 ms` | **`4.89x`** | `173.1` | pass |
| `graph.hetero.triangles` | `131072x16` | `gcd.merge` (`cpu=184.2 ms`) | `20.450 ms` | `1.772 ms` | **`11.54x`** | `20.298 ms` | `1.732 ms` | **`11.72x`** | `229.0` | pass |
| `graph.hetero.triangles` | `262144x16` | `gcd.merge` (`cpu=474.8 ms`) | `51.605 ms` | `4.266 ms` | **`12.10x`** | `51.596 ms` | `4.052 ms` | **`12.73x`** | `240.5` | pass |
| `graph.hetero.triangles` | `64x64x64` | `gcd.merge` (`cpu=8.35 ms`) | `1.120 ms` | `0.417 ms` | **`2.69x`** | `0.938 ms` | `0.409 ms` | **`2.30x`** | `183.7` | pass |

*(On regular 6-neighbor `80x80x80` CC, the `2 MiB` component array fits inside CPU P-L2 cache with strictly local edges so 10-core CPU Union-Find occasionally finishes in a single L2 sweep while GPU CC remains `19.5x` faster than `MPSGraph` and `2.5x` faster than `cpu.uf`.)*

---

## 20-Shape Random Survey (`seed=102`)

Twenty deterministically sampled non-power-of-two RMAT graphs and anisotropic 3D grids/meshes (`seed=102`) across all six `bm vs` cases (`--reps 10`). All `20/20` passed 100%-vertex / exact triangle verification, with `19/20` faster than the fastest winning baseline (`0.81x–18.31x`):

| # | Case | Random Shape | Winning Baseline | Base | Ours | Ratio | Ours GB/s | Check |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `gpu.graph.pagerank.f32` | `71x54x42` | `acc.blas` | `3.496 ms` | `0.577 ms` | **`6.05x`** | `374.2` | pass |
| 2 | `graph.hetero.pagerank.f32` | `406510x24` | `acc.blas` | `16.219 ms` | `8.486 ms` | **`1.91x`** | `192.8` | pass |
| 3 | `cpu.graph.bfs` | `50x71x59` | `cpu.1t` | `0.881 ms` | `0.874 ms` | **`1.01x`** | `13.2` | pass |
| 4 | `gpu.graph.sssp.f32` | `51330x12` | `gcd.10t` | `1.351 ms` | `1.128 ms` | **`1.20x`** | `6.5` | pass |
| 5 | `gpu.graph.cc` | `257719x20` | `gcd.10t` | `2.628 ms` | `0.615 ms` | **`4.28x`** | `67.5` | pass |
| 6 | `graph.hetero.triangles` | `32x29x27` | `gcd.merge` | `0.222 ms` | `0.144 ms` | **`1.54x`** | `47.8` | pass |
| 7 | `gpu.graph.pagerank.f32` | `379457x24` | `acc.blas` | `15.323 ms` | `7.924 ms` | **`1.93x`** | `193.2` | pass |
| 8 | `graph.hetero.pagerank.f32` | `322689x12` | `acc.blas` | `9.465 ms` | `6.135 ms` | **`1.54x`** | `119.0` | pass |
| 9 | `cpu.graph.bfs` | `335586x12` | `gcd.10t` | `2.417 ms` | `0.232 ms` | **`10.43x`** | `146.2` | pass |
| 10 | `gpu.graph.sssp.f32` | `148010x20` | `gcd.10t` | `4.538 ms` | `2.497 ms` | **`1.82x`** | `14.0` | pass |
| 11 | `gpu.graph.cc` | `189205x24` | `gcd.10t` | `2.326 ms` | `0.706 ms` | **`3.29x`** | `51.3` | pass |
| 12 | `graph.hetero.triangles` | `45x48x36` | `gcd.merge` | `0.438 ms` | `0.224 ms` | **`1.95x`** | `98.8` | pass |
| 13 | `gpu.graph.pagerank.f32` | `451962x24` | `acc.blas` | `18.004 ms` | `9.125 ms` | **`1.97x`** | `198.7` | pass |
| 14 | `graph.hetero.pagerank.f32` | `268895x12` | `acc.blas` | `8.753 ms` | `6.980 ms` | **`1.25x`** | `87.4` | pass |
| 15 | `cpu.graph.bfs` | `147560x16` | `gcd.10t` | `1.369 ms` | `0.075 ms` | **`18.31x`** | `257.2` | pass |
| 16 | `gpu.graph.sssp.f32` | `69x47x72` | `gcd.10t` | `10.873 ms` | `2.834 ms` | **`3.84x`** | `6.5` | pass |
| 17 | `gpu.graph.cc` | `40x67x71` | `gcd.10t` | `0.533 ms` | `0.654 ms` | `0.81x` | `17.2` | pass |
| 18 | `graph.hetero.triangles` | `94033x12` | `gcd.merge` | `7.188 ms` | `0.744 ms` | **`9.66x`** | `186.0` | pass |
| 19 | `gpu.graph.pagerank.f32` | `306485x24` | `acc.blas` | `12.484 ms` | `6.550 ms` | **`1.91x`** | `190.1` | pass |
| 20 | `graph.hetero.pagerank.f32` | `388058x24` | `acc.blas` | `15.524 ms` | `8.409 ms` | **`1.85x`** | `186.0` | pass |

*(On shape #17, small `190K`-vertex 3D grid `40x67x71`, GPU CC is still `10.1x` faster than `MPSGraph` `6.631 ms` and `1.24x` faster than `cpu.uf` `0.809 ms`, while `BM_GRAPH_AUTO` routes small sub-65K-edge graphs directly to CPU.)*

---

## 30-Second Sustained Thermal Holds

Continuous back-to-back whole-machine (`BM_GRAPH_HETERO`, GPU + 10 P-cores simultaneously) execution for `30.0` seconds on M4 Pro (`Mac16,7`):

| Workload | Shape | Calls in `30.0 s` | First 5 s Median | Last 5 s Median | Thermal Drift |
| --- | --- | ---: | ---: | ---: | ---: |
| `graph.hetero.pagerank.f32` | RMAT `1048576x16` (`20` iters) | `1,914` | `15.152 ms` (`197.5 GB/s`) | `15.558 ms` (`192.4 GB/s`) | `+2.68%` |
| `graph.hetero.triangles` | RMAT `262144x16` (`19,536,641` tris) | `6,938` | `4.348 ms` | `4.367 ms` | `+0.44%` |
