# Whole-Machine Optimal Transport, Flash-Sinkhorn, Sliced Wasserstein & Auction Assignment Engine (`ot`)

Baremetal Optimal Transport and Linear Sum Assignment engine for Apple Silicon (`Mac16,7` / M4 Pro: 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming references). `libbaremetal.dylib` is 100% free of Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `CoreML`) and verifies 100% of outputs against independent pure-`double` and exact $O(N^3)$ Kuhn-Munkres Hungarian references.

---

## 1. Public C11 API & Engine Architecture

Header: `include/baremetal/ot.h` (included from `include/baremetal/baremetal.h`; compiles cleanly under `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` without Objective-C or Metal headers).

### Supported Primitives & Execution Modes

| Primitive | Public API (`bm_{cpu,gpu}_ot_*` + `_encode`) | Formulation & Key Properties |
|---|---|---|
| **Flash-Sinkhorn OT** | `sinkhorn_f32`, `sinkhorn_encode` | Zero-materialization `O(N + M)` log-domain Sinkhorn on point clouds `X[N x D]`, `Y[M x D]` (`L2^2`, `L2`, or Cosine cost); supports Balanced Sinkhorn-Knopp, Unbalanced KL-penalized Sinkhorn (`tau = rho / (rho + eps)`), epsilon-scaling annealing (`eps_init -> eps`), Feydy Sinkhorn Divergence `S_eps(a, b) = OT_eps(a, b) - 0.5 OT_eps(a, a) - 0.5 OT_eps(b, b)`, and single-CB multi-iter GPU execution |
| **Dense-Cost Sinkhorn** | `sinkhorn_dense_f32`, `sinkhorn_dense_encode` | Exact log-domain Sinkhorn on arbitrary explicit `C[N x M]` cost matrices (asymmetric / non-metric), coalesced row-wise and row-chunked column-wise log-sum-exp, optional materialized transport plan `P[N x M]` |
| **Flash Barycentric Map** | `barycentric_map_f32`, `barycentric_map_encode` | Single-pass zero-materialization normalized projection `T_i = (sum_j P_ij V_j) / (sum_j P_ij)` for arbitrary payload `V[M x K]` (`O(N * K)` output, zero `N x M` DRAM materialization) |
| **Sliced Wasserstein-p** | `sliced_wasserstein_f32`, `sliced_wasserstein_encode` | Exact `W_1` and `W_2` Sliced Wasserstein distance over `L` deterministic Philox or orthogonalized L2-normalized random directions `theta[L x D]`, 2D batched exact radix sort, uniform equal-size `N == M` fast path and general weighted `(a[N], b[M])` merge-path CDF integration |
| **Parallel Auction LSAP** | `auction_f32`, `auction_encode` | Parallel Bertsekas epsilon-scaling Auction Linear Sum Assignment on dense `N x N` cost matrices (`eps_0 -> eps < 1 / (N + 1)`), returning a verified optimal bijection `assign[N]` |
| **Execution Modes** | `BM_OT_AUTO`, `BM_OT_GPU`, `BM_OT_CPU`, `BM_OT_HETERO` | `BM_OT_AUTO` routes each workload across CPU / GPU / HETERO; composable `_encode` APIs chain all 5 operations into one caller `MTLCommandBuffer` at arbitrary byte offsets |
| **Private Buffers** | `MTLStorageModePrivate` | Strictly rejected (`BM_ERR_ARG`) on every active buffer slot under `BM_OT_CPU` and `BM_OT_HETERO`; natively supported (including `N == 1`) under `BM_OT_GPU`, `BM_OT_AUTO`, and every `_encode` API |

### 10-Core NEON + Dual-SME2 CPU Engine (`src/cpu_ot.c`)
- **Zero SVE Outside Streaming Mode:** Verified by `tests/check_streaming.sh` across `libbaremetal.dylib`, `bm`, and `tests/test_ot` (`0` violations). Only packed `FMOPA` panel microkernels enter `__arm_locally_streaming`; all online log-sum-exp, `exp2`, radix sort, CDF merge, and Auction passes execute in pure normal-mode NEON.
- **L1D-Resident Flash-Sinkhorn & Barycentric Tiles:** Packs `X` and `Y` into `32`-row transposed panels (`OT_MR32 = 32`), runs Dual-SME2 `32x32` `FMOPA` tiles into L1D-resident `64 x 128` score buffers (`34 KiB` per thread), and reduces online max/sum-exp across all 10 P-cores with branch-free polynomial `exp2` NEON intrinsics.
- **Parallel Radix Sort & Auction:** 8-bit 4-pass float-key radix sort (IEEE-754 order-preserving bit flip) with parallel projection dispatch for Sliced Wasserstein, plus row/column cost reduction and epsilon-scaling Gauss-Seidel/Jacobi Auction.
- **Bounded Scratch Cache:** Global CPU scratch pool capped at `<= 32 MiB`, released cleanly via `__attribute__((destructor))`.

### 20-Core Metal GPU Engine (`src/gpu_ot.m`, `MTLMathModeSafe`)
- **Three Runtime-Compiled MSL 3.1 Libraries:** Sinkhorn/Barycentric, Sliced Wasserstein, and Auction compile at runtime under `MTLMathModeSafe` (`clear_ot_cache()` releases partial ARC state on error; every kernel dispatch verifies `pso.maxTotalThreadsPerThreadgroup` before encoding).
- **Register-Resident `d <= 64` & Row-Major `64x64` Flash-Sinkhorn:**
  - For `d <= 64`, `ot_flash_lse_d64_f32` stages each 32-row `X` tile once into 8 named `simdgroup_float8x8` registers (`q0..q7`, `13.7 KiB` TG SRAM, 2+ threadgroups/core) and streams `32`-column `Y` blocks with hardware transposed `simdgroup_load` and branchless `exp2` reductions.
  - For `d > 64`, `ot_flash_lse_64x64_f32` uses 8 simdgroups (`64x64` output tile, explicit named scalar accumulators `c00..c13`, row-major `float4` loads + hardware transposed `simdgroup_load`, `11.0 KiB` TG SRAM, 2–3 threadgroups/core) to sustain high arithmetic intensity without register spilling.
- **Single-Pass Flash Barycentric Map:** `ot_bary_flash_d64_f32` (`d <= 64, k <= 64`) keeps `X` in `q0..q7` and `O` in `o0..o7`; `ot_bary_flash_32x128_f32` (`k > 64`) assigns 2 K-groups (64 output columns each) per row-group with zero-spill `K = 32` aliased threadgroup streaming so `X * Y^T` and `exp2` execute once per 128 output columns.
- **Coalesced Dense-Cost Sinkhorn:** Row LSE uses 1 simdgroup per row with `float4` loads (`ot_dense_lse_row_f32`); column LSE partitions rows across chunks with consecutive threads reading consecutive columns (`100%` 128-byte coalesced) followed by a lightweight merge (`ot_dense_lse_col_chunk_f32` + `ot_dense_lse_col_merge_f32`), sustaining `257.7 GB/s` at `4096x4096` (exceeding the `247 GB/s` GPU streaming reference).
- **2D Batched Acyclic Sliced Wasserstein:** `64x64` `simdgroup_matrix` projection GEMM followed by true 2D batched 4-pass 8-bit radix sort (`(num_tiles, l_chunk)` histogram/scan/scatter, single-TG fast path for `N <= 4096`) and coalesced uniform or merge-path weighted `W_p` integration.
- **Bulk-to-In-SRAM Gauss-Seidel GPU Auction:** Parallel multi-TG Jacobi bidding (`ot_auc_bid_f32`, 1 TG per active row via indirect dispatch) drains the active queue across all 20 GPU cores down to `active <= 32`, where a fused single-TG kernel (`ot_auc_resolve_and_tail_f32`, `24.2 KiB` TG SRAM) performs claim, commit, stage control, and in-SRAM Gauss-Seidel tail resolution without per-sweep host or dispatch stalls.
- **Callback-Free `MTLSharedEvent` Scratch Pool:** Composable `_encode` APIs borrow arenas from a per-slot `MTLSharedEvent` pool (`0` `[cb addCompletedHandler:...]`), pre-allocating all buffers before opening any compute encoder and signaling the slot event on the caller's command buffer.

### Whole-Machine Unified-Memory Execution (`BM_OT_HETERO`)
- **128B Cache-Line Disjointness:** Splits output rows/columns/projections strictly at multiples of `cacheline_step_u64(elem_bytes)` (`32` floats = `128 B`) with aligned `max_gpu` clamps so Metal GPU and 10 P-cores never share a cache line on any output buffer.
- **Shape-Key-Aware Adaptive Calibration:** Tracks per-operation `(op, shape_key)` EMA throughput rates (`cal_wait = (tr->key != key || tr->calls < 4u)`), calibrating on warm iterations (`it == 1, 2` for Flash-Sinkhorn) and switching to low-latency `MTLSharedEvent` spin-waits in steady state.

---

## 2. Memory Reduction Proof (Flash-Sinkhorn vs Materialized Cost Matrix)

Explicit-cost Sinkhorn and barycentric map implementations materialize the `N x M` FP32 cost matrix `C` (and often an `N x M` plan `P`), consuming `4 * N * M` to `8 * N * M` bytes of DRAM. Flash-Sinkhorn and Flash Barycentric Map tile `X` and `Y` in threadgroup SRAM / CPU L1D and require only `O((N + M) * D)` input storage plus `O(N + M)` working vectors (`x_norm`, `y_norm`, `log2_a`, `log2_b`, `col_vec`, `err_part`).

| Problem Size `(N x M x D)` | Explicit `C[N x M]` FP32 | Explicit `C + P` FP32 | Flash-Sinkhorn Inputs + Scratch | **DRAM Reduction (vs `C`)** |
|---|---:|---:|---:|---:|
| `2048 x 2048 x 64` | `16.0 MiB` | `32.0 MiB` | `1.04 MiB` | **`15.4x`** |
| `4096 x 4096 x 64` | `64.0 MiB` | `128.0 MiB` | `2.08 MiB` | **`30.8x`** |
| `8192 x 8192 x 64` | `256.0 MiB` | `512.0 MiB` | `4.16 MiB` | **`61.5x`** |
| `8192 x 8192 x 128` | `256.0 MiB` | `512.0 MiB` | `8.16 MiB` | **`31.4x`** |
| `16384 x 16384 x 64` | `1024.0 MiB` | `2048.0 MiB` | `8.31 MiB` | **`123.2x`** |
| `32768 x 32768 x 64` | `4096.0 MiB` | `8192.0 MiB` | `16.63 MiB` | **`246.4x`** |

At `16384 x 16384 x 64`, Flash-Sinkhorn uses `< 8.4 MiB` total (inputs + potentials + scratch) compared to `1024 MiB` for a single explicit cost matrix (`> 123x` smaller; `> 3000x` smaller for scratch alone: `0.31 MiB` vs `1024 MiB`), eliminating SLC spills and making `32768+` point-cloud OT feasible within 24 GiB unified memory.

---

## 3. Mathematical Invariants & Correctness Proofs

All invariants are verified automatically in `tests/test_ot.m` (`test_ot` and `ot_hw`) against independent pure-`double` and exact $O(N^3)$ Kuhn-Munkres Hungarian references:

| Invariant / Proof | Verification Setup | Measured Behavior |
|---|---|---|
| **Balanced Marginal Conservation & Primal-Dual Gap** | Flash-Sinkhorn & Dense Sinkhorn (`L2^2`, `L2`, Cosine) vs pure-`double` reference | Row/col marginal `L1` error `< 1e-5`, primal `<P, C> + eps * KL(P || a x b)` matches dual `<a, f> + <b, g>` within FP32 precision (`rel_l2 <= 4.7e-6`) |
| **Zero-Materialization == Explicit Dense Parity** | Flash-Sinkhorn `(f, g, cost)` vs Dense Sinkhorn on explicitly constructed `C[N x M]` | Identical potentials and transport costs across balanced, unbalanced KL (`rho > 0`), and epsilon-annealed schedules |
| **Feydy Sinkhorn Divergence Axioms** | `S_eps(a, b)` on symmetric & self-transport problems | Non-negative (`S_eps(a, b) >= 0`), symmetric (`|S_eps(a, b) - S_eps(b, a)| < 1e-5`), and exact zero self-distance (`|S_eps(a, a)| < 1e-5`) |
| **Barycentric Map Exact Dirac Identity** | Small-`eps` permutation point clouds & general `V[M x K]` vs pure-`double` | Exact recovery of target points on sharp permutation plans; general map matches pure-`double` (`rel_l2 <= 2.2e-6`, `max_abs <= 3.3e-8`) |
| **Sliced Wasserstein Analytical & Weighted CDF** | 1D exact quantile formula, multi-D shifted Gaussian `W_2(N(mu_1, I), N(mu_2, I))`, weighted `N != M` merge-path | Matches analytical `W_2` and pure-`double` exact sorted/merge-path reference (`rel_err <= 4.8e-7`, `1e-11` on equal-size uniform) |
| **Auction Exact Optimality vs Kuhn-Munkres** | Uniform, clustered/near-degenerate, and 2D metric `N x N` costs (`N` up to `2048`) | Verified exact bijection (`bij = 1`) and **`0.00e+00`** optimality gap against exact $O(N^3)$ pure-`double` Hungarian on all `bm vs` and survey cases |
| **Private Buffers, Offset Canaries & Concurrency** | Every active buffer slot `MTLStorageModePrivate` (including `N == 1`), 5-op single-CB `_encode` chain with 12 `0xA5` guard canaries, 4-thread CPU + 4-caller GPU/HETERO stress | `BM_ERR_ARG` on every private slot under CPU/HETERO; full pass under GPU/AUTO/`_encode`; 12/12 canaries intact; `0` TSan races, `0` ASan/UBSan errors |

---

## 4. Head-to-Head `bm vs` Results (Hot + Cold, Apple M4 Pro `Mac16,7`)

All 6 benchmark cases pre-allocate all inputs, outputs, and scratch strictly outside timing, verify 100% of outputs on BOTH sides against independent pure-`double` / exact Hungarian references (**24/24 hot + 24/24 cold `check=pass`**), and fail cleanly (`rc = 1`) across **12/12 `--corrupt ours|base`** probes.

Baselines include compiled Apple `MPSGraph` graphs (`L1`/`L0`/`exL1`/`exL0` with optional `.ev` shared-event synchronization), 10-core `Accelerate` (`cblas_sgemm` / `vForce` / `vDSP_vsort`) + GCD, 10-core GCD Auction, and single-thread exact Kuhn-Munkres Hungarian (`cpu.hungarian.1t`). `bm vs` races against the fastest baseline at each shape.

Command (run in two exclusive hardware-lock sessions: `--cold --reps 10` for the 4 fast cases and `--cold --reps 5` for the 2 Flash-Sinkhorn cases):

| Case | Size | Fastest Baseline (Hot) | Base Hot | Ours Hot | **Hot Ratio** | Cold Base | Cold Ours | **Cold Ratio** | Ours Effective Rate | 100%-Elem Check |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gpu.ot.sinkhorn.f32` | `2048x2048x64` | `mpsg.exL1.ev` | `5.085 ms` | `9.071 ms` | `0.561x` | `5.172 ms` | `9.051 ms` | `0.571x` | `3.56 TFLOPS` | `pass` (`3.76e-6`) |
| `gpu.ot.sinkhorn.f32` | `4096x4096x64` | `mpsg.L0.ev` | `28.228 ms` | `30.548 ms` | `0.924x` | `27.913 ms` | `30.539 ms` | `0.914x` | `4.22 TFLOPS` | `pass` (`3.57e-6`) |
| `gpu.ot.sinkhorn.f32` | `8192x8192x64` | `mpsg.exL0.ev` | `132.753 ms` | `104.233 ms` | **`1.274x`** | `131.927 ms` | `104.265 ms` | **`1.265x`** | `4.94 TFLOPS` | `pass` (`4.09e-6`) |
| `gpu.ot.sinkhorn.f32` | `16384x16384x64` | `mpsg.exL1.ev` | `549.702 ms` | `403.438 ms` | **`1.363x`** | `550.359 ms` | `403.368 ms` | **`1.364x`** | `5.11 TFLOPS` | `pass` (`4.69e-6`) |
| `ot.hetero.sinkhorn.f32` | `4096x4096x64` | `mpsg.exL1.ev` | `27.711 ms` | `29.937 ms` | `0.926x` | `27.798 ms` | `29.967 ms` | `0.928x` | `4.31 TFLOPS` | `pass` (`3.66e-6`) |
| `ot.hetero.sinkhorn.f32` | `8192x8192x64` | `mpsg.L1.ev` | `131.357 ms` | `99.427 ms` | **`1.321x`** | `131.674 ms` | `99.386 ms` | **`1.325x`** | `5.18 TFLOPS` | `pass` (`4.17e-6`) |
| `ot.hetero.sinkhorn.f32` | `8192x8192x128` | `mpsg.exL0.ev` | `133.382 ms` | `186.740 ms` | `0.714x` | `132.849 ms` | `179.969 ms` | `0.738x` | `5.52–5.73 TFLOPS` | `pass` (`5.86e-6`) |
| `ot.hetero.sinkhorn.f32` | `16384x16384x64` | `mpsg.exL1.ev` | `550.545 ms` | `348.472 ms` | **`1.580x`** | `551.623 ms` | `356.447 ms` | **`1.548x`** | **`5.92 TFLOPS`** | `pass` (`4.24e-6`) |
| `gpu.ot.barycentric.f32` | `4096x4096x64` | `mpsg.exL1.ev` | `1.725 ms` | `1.097 ms` | **`1.573x`** | `1.722 ms` | `1.113 ms` | **`1.547x`** | `3.92 TFLOPS` | `pass` (`1.22e-6`) |
| `gpu.ot.barycentric.f32` | `8192x8192x64` | `mpsg.exL0.ev` | `6.976 ms` | `3.734 ms` | **`1.868x`** | `6.959 ms` | `3.727 ms` | **`1.867x`** | `4.60 TFLOPS` | `pass` (`1.68e-6`) |
| `gpu.ot.barycentric.f32` | `8192x8192x128` | `mpsg.exL1.ev` | `9.322 ms` | `9.479 ms` | `0.983x` | `9.333 ms` | `9.467 ms` | `0.986x` | `3.63 TFLOPS` | `pass` (`1.86e-6`) |
| `gpu.ot.barycentric.f32` | `16384x16384x64` | `mpsg.exL0.ev` | `31.244 ms` | `13.653 ms` | **`2.288x`** | `31.276 ms` | `13.652 ms` | **`2.291x`** | **`5.03 TFLOPS`** | `pass` (`2.17e-6`) |
| `gpu.ot.sinkhorn_dense.f32` | `1024x1024` | `mpsg.exL0.ev` | `1.507 ms` | `0.906 ms` | **`1.662x`** | `2.022 ms` | `1.225 ms` | **`1.650x`** | `277.7 GB/s` (SLC) | `pass` (`9.43e-6`) |
| `gpu.ot.sinkhorn_dense.f32` | `2048x2048` | `mpsg.exL0.ev` | `5.233 ms` | `2.734 ms` | **`1.914x`** | `5.180 ms` | `2.859 ms` | **`1.811x`** | `368.2 GB/s` (SLC) | `pass` (`1.88e-5`) |
| `gpu.ot.sinkhorn_dense.f32` | `4096x4096` | `mpsg.L1.ev` | `32.202 ms` | `15.623 ms` | **`2.061x`** | `32.216 ms` | `15.651 ms` | **`2.058x`** | **`257.7 GB/s`** | `pass` (`1.35e-5`) |
| `gpu.ot.sinkhorn_dense.f32` | `8192x8192` | `mpsg.exL0.ev` | `135.416 ms` | `62.930 ms` | **`2.152x`** | `135.106 ms` | `62.841 ms` | **`2.150x`** | **`255.9 GB/s`** | `pass` (`2.83e-5`) |
| `ot.hetero.sliced_w2.f32` | `16384x64x128` | `mpsg.exL0.ev` | `1.827 ms` | `1.026 ms` | **`1.780x`** | `2.231 ms` | `1.045 ms` | **`2.135x`** | `4.09 Gelem/s` | `pass` (`7.01e-10`) |
| `ot.hetero.sliced_w2.f32` | `65536x64x128` | `mpsg.exL0.ev` | `16.327 ms` | `4.577 ms` | **`3.567x`** | `16.287 ms` | `4.551 ms` | **`3.579x`** | `3.67 Gelem/s` | `pass` (`3.14e-11`) |
| `ot.hetero.sliced_w2.f32` | `131072x64x128` | `mpsg.exL0.ev` | `45.496 ms` | `9.585 ms` | **`4.747x`** | `45.533 ms` | `9.545 ms` | **`4.770x`** | `3.50 Gelem/s` | `pass` (`9.92e-10`) |
| `ot.hetero.sliced_w2.f32` | `262144x64x128` | `mpsg.L0.ev` | `118.479 ms` | `24.558 ms` | **`4.824x`** | `116.588 ms` | `24.458 ms` | **`4.767x`** | `2.73 Gelem/s` | `pass` (`6.06e-10`) |
| `gpu.ot.auction.f32` | `256x256` | `cpu.hungarian.1t` | `1.295 ms` | `1.836 ms` | `0.705x` | `1.288 ms` | `1.814 ms` | `0.710x` | `35.7 Mpairs/s` | `pass` (`gap=0.00e+00`) |
| `gpu.ot.auction.f32` | `512x512` | `gcd.auction.10c` | `3.740 ms` | `2.964 ms` | **`1.262x`** | `3.535 ms` | `3.278 ms` | **`1.078x`** | `88.4 Mpairs/s` | `pass` (`gap=0.00e+00`) |
| `gpu.ot.auction.f32` | `1024x1024` | `gcd.auction.10c` | `11.413 ms` | `6.413 ms` | **`1.780x`** | `11.644 ms` | `6.305 ms` | **`1.847x`** | `163.5 Mpairs/s` | `pass` (`gap=0.00e+00`) |
| `gpu.ot.auction.f32` | `2048x2048` | `gcd.auction.10c` | `50.864 ms` | `17.896 ms` | **`2.842x`** | `51.935 ms` | `17.603 ms` | **`2.950x`** | **`234.4 Mpairs/s`** | `pass` (`gap=0.00e+00`) |

### Analysis of Regimes & Tradeoffs
- **Flash-Sinkhorn Crossover (`N >= 8192`):** At `2048x2048x64` (`16 MiB` cost matrix fits inside Apple Silicon SLC) and `8192x8192x128` (where MPSGraph materializes `C` once in `256 MiB` DRAM so its 60 log-sum-exp passes do not scale with `D`), explicit-cost `MPSGraph` does less arithmetic per iteration (`O(N * M)` vs Flash-Sinkhorn's `O(N * M * D)`). Even at `8192x8192x128`, whole-machine Flash-Sinkhorn reaches **`5.73 TFLOPS` FP32** (near M4 Pro's hardware ceiling) while cutting DRAM by `31x`. Once `N >= 8192` at `D = 64`, `C` overflows SLC (`256 MiB` -> `1024 MiB`), and Flash-Sinkhorn overtakes `MPSGraph` by **`1.27x`–`1.36x` on GPU** and **`1.32x`–`1.58x` (`5.92 TFLOPS`) in `BM_OT_HETERO`** (15.8% faster than GPU-only!).
- **Small-`N` Auction Crossover (`N = 256`):** At `256x256` (`256 KiB` matrix fits completely in one P-core L1/L2 cache), single-threaded $O(N^3)$ Kuhn-Munkres (`1.295 ms`) beats GPU dispatch latency (`1.836 ms`), while `BM_OT_AUTO` routes small `N` directly to CPU (`0.074 ms` at `97x97`). For `N >= 512`, GPU Auction pulls ahead (`1.26x` at `512`, `1.78x` at `1024`, and **`2.84x` hot / `2.95x` cold** at `2048x2048`), reaching exact `0.00e+00` optimality gap against Hungarian at every size.

---

## 5. 20-Shape `seed=116` Random Survey

Twenty deterministic (`seed=116`) odd/prime/rectangular shapes spanning all 5 operations, all 4 modes (`CPU`, `GPU`, `HETERO`, `AUTO`), all 3 metrics (`L2^2`, `L2`, `Cos`), balanced and unbalanced KL Sinkhorn, uniform and weighted `W_1`/`W_2`, and uniform/clustered/metric Auction — verified 100% against independent pure-`double` and exact Hungarian references (**`20/20 PASS`**):

| # | Op | Mode | Shape | Variant | Time (ms) | Throughput | Max Err | Status |
|---:|---|---|---|---|---:|---|---:|---|
| 1 | `flash_sinkhorn` | CPU | `317x283x19` | `L2^2 bal` | `0.919` | `189.2 GFLOPS` | `2.32e-06` | PASS |
| 2 | `flash_sinkhorn` | GPU | `521x787x37` | `L2 bal` | `5.257` | `294.3 GFLOPS` | `2.79e-05` | PASS |
| 3 | `flash_sinkhorn` | HETERO | `613x577x64` | `Cos bal` | `19.884` | `116.1 GFLOPS` | `2.87e-05` | PASS |
| 4 | `flash_sinkhorn` | AUTO | `1021x997x64` | `L2^2 unbal` | `4.524` | `1468.9 GFLOPS` | `6.33e-08` | PASS |
| 5 | `flash_sinkhorn` | HETERO | `1531x1277x97` | `L2^2 bal` | `12.836` | `1211.5 GFLOPS` | `9.88e-06` | PASS |
| 6 | `flash_sinkhorn` | GPU | `769x643x131` | `L2 unbal` | `6.490` | `818.4 GFLOPS` | `4.80e-08` | PASS |
| 7 | `sinkhorn_dense` | CPU | `137x211` | `bal+plan` | `0.832` | `8.6 GB/s` | `1.27e-06` | PASS |
| 8 | `sinkhorn_dense` | GPU | `509x499` | `unbal+plan` | `2.633` | `23.9 GB/s` | `1.50e-07` | PASS |
| 9 | `sinkhorn_dense` | HETERO | `1031x773` | `bal` | `7.831` | `24.4 GB/s` | `7.42e-06` | PASS |
| 10 | `sinkhorn_dense` | AUTO | `2053x2039` | `bal` | `5.719` | `175.7 GB/s` | `6.06e-06` | PASS |
| 11 | `barycentric` | CPU | `389x419x29x43` | `L2` | `0.057` | `411.5 GFLOPS` | `5.01e-07` | PASS |
| 12 | `barycentric` | GPU | `1531x1277x64x64` | `L2^2` | `0.918` | `545.1 GFLOPS` | `1.24e-06` | PASS |
| 13 | `barycentric` | HETERO | `1031x997x95x113` | `Cos` | `1.149` | `372.1 GFLOPS` | `6.17e-07` | PASS |
| 14 | `sliced_w2` | CPU | `1009x1009x17x64` | `uniform` | `0.157` | `822 Melem/s` | `8.13e-09` | PASS |
| 15 | `sliced_w1` | GPU | `2027x1511x33x48` | `weighted` | `0.774` | `219 Melem/s` | `4.18e-08` | PASS |
| 16 | `sliced_w2` | HETERO | `16411x16411x64x96` | `uniform` | `2.858` | `1102 Melem/s` | `1.94e-11` | PASS |
| 17 | `sliced_w2` | AUTO | `12347x9973x47x64` | `weighted` | `3.584` | `399 Melem/s` | `4.76e-07` | PASS |
| 18 | `auction` | CPU | `97x97` | `uniform` | `0.074` | `127.6 Mpairs/s` | `0.00e+00` | PASS |
| 19 | `auction` | GPU | `257x257` | `clustered` | `12.123` | `5.4 Mpairs/s` | `0.00e+00` | PASS |
| 20 | `auction` | AUTO | `521x521` | `metric` | `13.643` | `19.9 Mpairs/s` | `0.00e+00` | PASS |

---

## 6. 30-Second Continuous Thermal Holds

Four sustained 30-second back-to-back runs under the exclusive hardware lock comparing first-5s median latency against last-5s median latency (`4/4 PASS`, `< 3%` thermal drift across all workloads):

| Workload | Shape | Mode | Calls | First-5s Med (ms) | Last-5s Med (ms) | Sustained Throughput | Drift | Check |
|---|---|---|---:|---:|---:|---|---:|---|
| Flash-Sinkhorn | `8192x8192x64` (30 iters) | HETERO | `285` | `102.33` | `102.46` | **`5.03 TFLOPS`** | `+0.12%` | PASS |
| Barycentric Map | `8192x8192x64x64` | GPU | `8038` | `3.75` | `3.73` | **`4.61 TFLOPS`** | `-0.53%` | PASS |
| Dense Sinkhorn | `4096x4096` (30 iters) | GPU | `1928` | `15.29` | `15.74` | **`255.9 GB/s`** | `+2.92%` | PASS |
| Sliced W2 | `131072x64x128` | HETERO | `3497` | `8.53` | `8.60` | **`3.90 Gelem/s`** | `+0.91%` | PASS |

---

## 7. Verification Summary

- **Compiler Cleanliness (`-Wall -Wextra -Werror`):** `0` warnings across Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`), and TSan (`-DBM_SANITIZE=thread`).
- **Strict C11 Header:** `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` passes cleanly on `include/baremetal/ot.h` and `include/baremetal/baremetal.h`.
- **Sanitizers:** Debug (`test_ot`, `ot_hw`), ASan+UBSan (`halt_on_error=1`, `0` errors), and TSan (`halt_on_error=1`, `0` data races across 4-thread CPU + 4-caller GPU/HETERO stress) all pass 100%.
- **Full Test Suite:** `171/171` CTest targets pass (`100%`).
- **Streaming-Mode Safety:** `tests/check_streaming.sh` confirms `0` SVE instructions outside streaming mode across `libbaremetal.dylib` (`120` streaming functions), `bm` (`6`), and `tests/test_ot` (`0`).
- **Apple-Compute-Free Library:** `otool -L` and `nm -u` on `build/libbaremetal.dylib` confirm zero linkage or symbols from `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML`.
- **Shootout Integrity:** `12/12` `--corrupt ours|base` invocations fail cleanly with `rc = 1`.
