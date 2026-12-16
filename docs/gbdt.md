# Whole-Machine Baremetal Histogram GBDT & Forest Inference Engine (`gbdt`)

Pure C11, Objective-C, and Metal whole-machine Histogram Gradient-Boosted Decision Tree (GBDT) training and batched tree-ensemble inference engine (XGBoost / LightGBM histogram algorithm) for Apple M4 Pro (`Mac16,7`: 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming references, macOS 27.2 `26B123`). `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` — 100% free of Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, and `CoreML`).

Public C11 header: `include/baremetal/gbdt.h` (included from `include/baremetal/baremetal.h`; passes `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` without Objective-C or Metal headers). Implementations: `src/cpu_gbdt.c` and `src/gpu_gbdt.m`. Tests: `tests/test_gbdt.m`. Head-to-head benchmarks: `tools/bm/vs_gbdt.m`.

---

## 1. Architecture & Algorithmic Proofs

### 1.1 Exact Columnar 8-Bit Quantile Feature Binning (`fit_bins_f32`, `quantize_f32`, + `_encode`)

- **Exact Quantile Fitting (`bm_{cpu,gpu}_gbdt_fit_bins_f32`):** Each feature column is filtered for finite values (`!isnan(x)`) and sorted in `O(N)` via parallel per-feature 4-pass 8-bit IEEE-754 order-preserving radix sort (flipping all bits for negative floats and the sign bit for non-negative floats). Distinct upper-bound thresholds `edges[f * 256 + 0 .. nb - 2]` are extracted at exact quantile indices `q_k = floor((k * m - 1) / max_bins)` (`max_bins <= 255`), strictly deduplicated, and padded with `+INFINITY` through entry `255`.
- **Deterministic Quantization & Transposition (`bm_{cpu,gpu}_gbdt_quantize_f32`):** Maps `isnan(x) -> 255` (`BM_GBDT_MISSING_BIN`) and every non-NaN value to the smallest `b in [0, n_bins[f] - 1]` satisfying `x <= edges[f * 256 + b]`. Emits coalesced feature-major `uint8_t X_bin_col[F x N]` and/or row-major `uint8_t X_bin_row[N x F]` via branchless 8-step binary search (`256`-padded edges) on 10-core NEON CPU and `32x32` bank-conflict-free (`[32][33]`) threadgroup-tiled transpose on Metal GPU, matching the pure-`double` reference with `0` mismatches across 100% of elements.

### 1.2 Zero-Global-Atomic 256-Bin Gradient/Hessian Histogram & Exact Sibling Subtraction (`hist_f32`, `hist_sub_f32`, + `_encode`)

- **10-Core NEON CPU (`src/cpu_gbdt.c`):** Normal-mode ARM64 NEON (`0` SVE outside streaming) processes 4 features simultaneously in L1-resident `double` accumulators (`4 x 256 x 24 B = 24 KiB`), vectorizing `float -> double` widening (`vzipq_f32` + `vcvt_f64_f32`) and paired `(sum_g, sum_h)` updates (`vld1q_f64` / `vaddq_f64` / `vst1q_f64`) with zero cross-core atomics.
- **20-Core Metal GPU (`src/gpu_gbdt.m`, `MTLMathModeSafe`):** Each `128`-thread threadgroup (`4` SIMDgroups of `32` threads) owns **4 private 256-bin threadgroup count banks** (`4 x 256 x 4 B = 4 KiB`) plus a compact `1024`-sample bucket-scatter buffer (`8 KiB` for packed `(g, h)`), totaling **`12.5 KiB` TG SRAM** for maximum core residency and zero cross-SIMDgroup bank contention.
  - Phase 1 counts each SIMDgroup's tile slice into its private bank (`tg_cnt[sg][b]`), computes a 1-pass `256`-bin exclusive prefix sum across `b0 = lid` and `b1 = lid + 128`, and scatters `(g, h)` contiguously by bin inside TG SRAM.
  - Phase 2 assigns 2 bins per thread (`lid`, `lid + 128`) and accumulates every sample in that bin using branchless 6-op FP32 Knuth `TwoSum` (`48`-bit exact mantissa, `isfinite(s)` guard via conditional select), emitting zero global atomics.
  - Pass 2 (`gbdt_hist_merge`) merges partial threadgroup chunks using hardware 48-bit FP32 double-float addition (`df_add`, exact under `MTLMathModeSafe`), achieving **`0.00e+00`** relative error on all 20 survey shapes and `<= 2.68e-08` relative L2 error on `1M x 128` histograms against pure `double`.
- **Exact Sibling Subtraction (`H_large = H_parent - H_small`):** During tree growth, only the smaller child (`n_small <= n_large`) builds a histogram from `X_bin_col`; the larger sibling is computed by exact bin-wise subtraction in 48-bit double-float (`df_sub`) on GPU and `double` on CPU, cutting DRAM traffic by `~2x` at every internal level.

### 1.3 Regularized Split-Gain Evaluation, Missing Routing, & Order-Preserving Partition (`find_splits_f32`, `partition`, + `_encode`)

- **Exact XGBoost / LightGBM Regularized Objective:** For every candidate split `(f, b)` (`b in [0, 254]`):
  - `soft(G, alpha) = (G > alpha) ? (G - alpha) : ((G < -alpha) ? (G + alpha) : 0)`
  - `w*(G, H) = -soft(G, alpha) / (H + lambda)` (`0` when `H + lambda <= 0`)
  - `score(G, H) = 0.5 * soft(G, alpha)^2 / (H + lambda)`
  - `gain(L, R, P) = score(L) + score(R) - score(P) - gamma`
  - Missing bin `255` is evaluated in both directions (`default_left = 1` adding `(G_m, H_m, C_m)` to the left child for `b < 254`, and `default_left = 0` adding to the right child when `C_m > 0`) subject to `min_child_samples` and `min_child_weight`.
  - **Deterministic Tie-Breaking:** Strictly larger gain wins; ties break deterministically by lowest `feature_id`, then lowest `bin_id`, then `default_left == 1` before `0`.
- **Parallel 256-Thread 48-Bit Prefix Split Scan (`gbdt_train_find_splits_feat`):** Launches 1 threadgroup of `256` threads per `(node, feature)` pair: loads all `256` `TrainHistBin` entries coalesced, computes an 8-step parallel inclusive prefix sum of `(sum_g, sum_h, count)` in 48-bit `df_add` using `simd_shuffle_up` across 8 SIMDgroups + single TG prefix barrier, evaluates all `255` candidate splits in parallel in `O(1)` time per bin, and reduces the winning `(gain, bin, default_left, left_weight, right_weight)` per feature before `gbdt_train_find_splits` selects the winning feature across `F`. Replacing 55-iteration bitwise software `f64` division with hardware 48-bit `df_*` + parallel prefix scan cut `131072x32x6x20` training from `101.8 ms` to **`27.5 ms`** (`6.46x` vs 10-core GCD) while preserving **`sp_bad = 0`** bit-exact split parity on 100% of trees.
- **Order-Preserving 2-Way Sample Partition (`partition`):** Fused 3-pass `simd_ballot` 1-bit predicate compaction on GPU (`4096`-row tiles packed into `128 x uint32_t` bitmasks, exact chunk/global exclusive prefix scan, and coalesced left/right scatter) and branchless 2-pass compaction on 10-core CPU, preserving exact ascending sample index order inside both left `[0, n_left)` and right `[n_left, n_active)` partitions (supporting exact in-place `out_idx == in_idx`).

### 1.4 Single-CB Multi-Tree Trainer & TG-Staged Forest Inference (`train_f32`, `predict_f32`, + `_encode`)

- **End-to-End Multi-Tree Trainer (`bm_{cpu,gpu}_gbdt_train_f32`):** Trains complete `n_trees` ensembles of depth `1..12` for both **L2 Squared-Error Regression** (`g = pred - y`, `h = 1`) and **Binary Logistic Cross-Entropy** (`p = sigmoid(pred)`, `g = p - y`, `h = p * (1 - p)`) with learning rate `eta`, deterministic `colsample_bytree` feature masks, and exact sibling histogram subtraction. The GPU trainer encodes all `n_trees` boosting steps and all depth levels inside a **single `MTLCommandBuffer`** with zero mid-training host stalls, verifying `0` split mismatches (`sp_bad = 0`) and monotonic training-loss decrease against the independent pure-`double` reference.
- **Batched Tree-Ensemble Inference (`bm_{cpu,gpu}_gbdt_predict_{f32,packed_f32}`):** Supports both flat level-order heap arrays (`8 B/node`, branchless `u = 2*u + 1 + go_right`) and arbitrary acyclic general trees (`16 B/node`, cyclic trees rejected with `BM_ERR_FORMAT`), plus optional logistic sigmoid output.
  - **20-Core Metal GPU (`gbdt_predict_tgx` / `gbdt_predict_wide`):** Stages compact tree tiles in TG SRAM, loads row feature vectors coalesced via `packed_float4` when `F <= 128`, and unrolls **2 trees concurrently** per inner loop step (`u0`, `u1`) to double instruction-level parallelism and hide gather latency (`17.8x–27.3x` vs 10-core GCD, **`93x–107x` vs Apple `MPSGraph`**, up to **`25.5 G-evals/s`**).
  - **10-Core NEON CPU (`src/cpu_gbdt.c`):** Tiled 4-row interleaved traversal hoisting the root node `tn[0]` across all 4 rows simultaneously to eliminate ARM64 GPR spills while hiding L1/L2 gather latency.

### 1.5 Whole-Machine Unified-Memory Disjointness (`BM_GBDT_HETERO`) & Composable `_encode` Safety

- **128-Byte Cache-Line Disjointness Proof:**
  - **`hist_f32`:** Partitions `F` features (`[0, g_f)` GPU, `[g_f, F)` 10 P-cores). Every feature histogram occupies `256 x 16 = 4096` bytes (`32` full 128B cache lines), yielding 100% cache-line-disjoint output with **zero merge pass** and additive whole-machine scaling (**`48.0 G-entries/s` / `51.2 GB/s`**, **`1.54x` faster than pure GPU** and **`2.19x` faster than our own 10-core NEON CPU** on `1M x 128`).
  - **`predict_f32`:** Partitions `N` rows using `step = cacheline_step_u64(sizeof(float)) = 32` rows (`128 B`) with aligned `max_gpu` clamps (`g_rows` multiple of `32`), so `pred_out[0 .. g_rows)` and `pred_out[g_rows .. N)` share zero 128B cache lines.
  - **`quantize_f32` (Odd Multi-Plane Guard Seam Proof):** Row-major `x_bin_row[N x F]` uses `step = cacheline_step_u64(F)`. Feature-major `x_bin_col[F x N]` has plane stride `N` bytes; when `N % 128 == 0`, any `g % 128 == 0` aligns every plane boundary. When `N % 128 != 0`, adjacent planes `[f, 0..g)` and `[f-1, g..N)` can touch the same 128B line at row `0` and row `g`. `plan_quantize_split` reserves two 128-row guard seams (`[0, 128)` and `[g, g + 128)`) executed strictly on the CPU after the GPU finishes, guaranteeing every GPU byte and every concurrent CPU byte lie `>= 128` bytes apart across all `F` planes (`0` data races under TSan even on odd `N = 513`, `F = 37`, extreme `0.01`/`0.99` splits).
- **Shape-Key-Aware Adaptive Calibration:** Tracks per-primitive EMA timings indexed by `(op, shape_key)` with `cal_wait = (tr->key != key || tr->calls < 4u || tr->recal != 0u)`, `250 us` launch-overhead cap, `0.004` hysteresis, and `(1 - gpu_frac)` proportional step scaling so both `gbdt.hetero.hist.f32` and `gbdt.hetero.predict.f32` outperform pure GPU across every default shape.
- **Composable `_encode` Contracts & Resource Hygiene:** All 6 `_encode` APIs pre-validate every descriptor/offset/range and pre-allocate all scratch before opening any compute encoder, recycle scratch via a callback-free **per-slot `MTLSharedEvent` pool** (`0` `[cb addCompletedHandler:...]`), check `pso.maxTotalThreadsPerThreadgroup` (`BM_ERR_UNSUPPORTED`), never write to handle-shared `dummy_buf`, check `cb.status == MTLCommandBufferStatusError` after spin waits, and write exact documented byte counts verified with `0xA5` guard canaries immediately before `off` and immediately at `off + documented_bytes`:

| Composable `_encode` API | Output Buffer(s) | Exact Documented Bytes Written |
|---|---|---|
| `bm_gpu_gbdt_quantize_f32_encode` | `x_bin_col_buf`, `x_bin_row_buf` | `F * N` bytes, `N * F` bytes |
| `bm_gpu_gbdt_hist_f32_encode` | `hist_out_buf` | `F * 256 * 16` bytes (`BM_GBDT_HIST_BIN_BYTES`) |
| `bm_gpu_gbdt_hist_sub_f32_encode` | `hist_out_buf` | `F * 256 * 16` bytes |
| `bm_gpu_gbdt_find_splits_f32_encode` | `splits_out_buf` | `n_nodes * 32` bytes (`BM_GBDT_SPLIT_RESULT_BYTES`) |
| `bm_gpu_gbdt_partition_encode` | `out_idx_buf`, `n_left_out_buf` | `n_active * 4` bytes, `4` bytes (`BM_GBDT_PART_COUNT_BYTES`) |
| `bm_gpu_gbdt_predict_f32_encode` | `pred_out_buf` | `n_samples * 4` bytes |

- **Private Buffer Matrix (`MTLStorageModePrivate`):** Strictly rejected (`BM_ERR_ARG`) on every active buffer slot (32 slots across all 9 synchronous APIs, including optional `x_bin_row`, `sample_idx`, `feature_mask`, `in_idx`, `edges`, and `pred_out`) under `BM_GBDT_CPU` and `BM_GBDT_HETERO`; natively supported under `BM_GBDT_GPU`, `BM_GBDT_AUTO` (routes to GPU), and all 6 `_encode` APIs.
- **Lifecycle:** CPU scratch pool capped `<= 32 MiB` with `__attribute__((destructor))` cleanup; GPU cache rolls back cleanly via `clear_gbdt_cache()` on partial PSO init failure.

---

## 2. Engine Shootout: CPU vs GPU vs HETERO vs AUTO (M4 Pro `Mac16,7`)

Measured on unified-memory `MTLStorageModeShared` buffers under exclusive hardware lock (`15` timed medians after warmup for `hist`/`quantize`/`predict`, `5` medians for `train`).

### 2.1 256-Bin Gradient/Hessian Histogram (`N x F`)

| Shape | 10-Core NEON CPU | 20-Core Metal GPU | Whole-Machine HETERO | `BM_GBDT_AUTO` | Peak Rate (HETERO) |
|---|---:|---:|---:|---:|---:|
| `262144 x 64` | `0.863 ms` | `0.672 ms` | **`0.448 ms`** | `0.498 ms` | **`37.5 G-ent/s`** (`42.7 GB/s`) |
| `524288 x 64` | `1.735 ms` | `1.167 ms` | `0.904 ms` | **`0.891 ms`** | **`37.7 G-ent/s`** (`42.7 GB/s`) |
| `1048576 x 64` | `3.494 ms` | `2.215 ms` | **`1.644 ms`** | `1.645 ms` | **`40.8 G-ent/s`** (`46.1 GB/s`) |
| `1048576 x 128` | `6.125 ms` | `4.292 ms` | **`2.793 ms`** | `2.812 ms` | **`48.0 G-ent/s`** (`51.2 GB/s`, **`1.54x` vs GPU**) |

### 2.2 Quantile Binning & Transpose (`N x F`)

| Shape | 10-Core NEON CPU | 20-Core Metal GPU | Whole-Machine HETERO | `BM_GBDT_AUTO` | Peak BW (HETERO/AUTO) |
|---|---:|---:|---:|---:|---:|
| `262144 x 64` | `3.909 ms` | `0.781 ms` | `0.701 ms` | **`0.687 ms`** | **`122.2 GB/s`** |
| `524288 x 64` | `7.825 ms` | `1.452 ms` | **`1.305 ms`** | `1.316 ms` | **`128.6 GB/s`** |
| `1048576 x 64` | `15.641 ms` | `2.821 ms` | **`2.614 ms`** | `2.641 ms` | **`128.4 GB/s`** |
| `1048576 x 128` | `32.558 ms` | `5.618 ms` | `5.312 ms` | **`5.298 ms`** | **`126.7 GB/s`** |

### 2.3 Multi-Tree L2 Histogram GBDT Training (`N x F x depth x trees`)

| Shape | 10-Core NEON CPU | 20-Core Metal GPU | `BM_GBDT_AUTO` | GPU vs Own CPU | GPU Rate |
|---|---:|---:|---:|---:|---:|
| `131072 x 32 x 6 x 20` | `74.972 ms` | `24.889 ms` | **`24.846 ms`** | `3.02x` | **`805 trees/s`** |
| `262144 x 64 x 6 x 20` | `162.323 ms` | `69.692 ms` | **`69.650 ms`** | `2.33x` | **`287 trees/s`** |
| `524288 x 64 x 6 x 20` | `267.038 ms` | `130.134 ms` | **`130.043 ms`** | `2.05x` | **`154 trees/s`** |
| `1048576 x 64 x 6 x 10` | `262.762 ms` | **`132.436 ms`** | `132.463 ms` | `1.98x` | **`75.5 trees/s`** |

### 2.4 Batched Tree-Ensemble Inference (`N x F x depth x trees`)

| Shape | 10-Core NEON CPU | 20-Core Metal GPU | Whole-Machine HETERO | `BM_GBDT_AUTO` | Peak Rate (HETERO/AUTO) |
|---|---:|---:|---:|---:|---:|
| `262144 x 64 x 6 x 100` | `12.810 ms` | `1.188 ms` | `1.125 ms` | **`1.113 ms`** | **`23.6 G-evals/s`** (`61.3 GB/s`) |
| `524288 x 64 x 6 x 100` | `25.612 ms` | `2.269 ms` | **`2.112 ms`** | `2.124 ms` | **`24.8 G-evals/s`** (`64.6 GB/s`) |
| `1048576 x 64 x 6 x 100` | `51.215 ms` | `4.437 ms` | `4.110 ms` | **`4.103 ms`** | **`25.6 G-evals/s`** (`66.5 GB/s`) |
| `1048576 x 64 x 8 x 100` | `76.696 ms` | `6.335 ms` | **`5.878 ms`** | `5.889 ms` | **`17.8 G-evals/s`** (`46.5 GB/s`) |

---

## 3. Head-to-Head `bm vs` Benchmarks (M4 Pro, Hot 3-Sweep & `--cold`)

All 6 cases pre-allocate every baremetal, `MPSGraph` (`L1`/`L0`/`exL1`/`exL0` + symmetric `.ev` shared-event wait), `Accelerate` `vDSP_mtrans`, and zero-malloc 10-core `GCD` baseline buffer strictly outside timing (`info = NULL` in timed loops), verify 100% of output elements on BOTH sides using strict `&&` (both `rel_l2` and scale-aware `max_abs` + bit-exact counts/splits/bins) against independent pure-`double` references (**24/24 hot + 24/24 cold `check=pass`**), and fail cleanly (`rc=1`) across **12/12 `--corrupt ours|base`** probes.

Hot numbers are official 3-sweep medians (`--reps 20 --sweeps 3`); cold numbers are `--cold --reps 5 --sweeps 1`.

| Case | Size | Fastest Base | Base Hot | Ours Hot | **Hot Ratio** | Cold Base | Cold Ours | **Cold Ratio** | Ours Throughput | 100%-Elem Check |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gpu.gbdt.hist.f32` | `262144x64` | `gcd.10c` | `1.179 ms` | `0.768 ms` | **`1.54x`** | `1.089 ms` | `0.733 ms` | **`1.49x`** | `21.8 G-ent/s` (`24.9 GB/s`) | `pass` (`rel_g=2.54e-8`) |
| `gpu.gbdt.hist.f32` | `524288x64` | `gcd.10c` | `2.240 ms` | `1.276 ms` | **`1.76x`** | `2.228 ms` | `1.286 ms` | **`1.73x`** | `26.3 G-ent/s` (`29.8 GB/s`) | `pass` (`rel_g=2.53e-8`) |
| `gpu.gbdt.hist.f32` | `1048576x64` | `gcd.10c` | `4.389 ms` | `2.431 ms` | **`1.81x`** | `4.280 ms` | `2.440 ms` | **`1.75x`** | `27.6 G-ent/s` (`31.2 GB/s`) | `pass` (`rel_g=2.52e-8`) |
| `gpu.gbdt.hist.f32` | `1048576x128` | `gcd.10c` | `8.694 ms` | `4.710 ms` | **`1.85x`** | `8.605 ms` | `4.710 ms` | **`1.83x`** | `28.5 G-ent/s` (`30.4 GB/s`) | `pass` (`rel_g=2.53e-8`) |
| `gbdt.hetero.hist.f32` | `262144x64` | `gcd.10c` | `1.098 ms` | `0.496 ms` | **`2.22x`** | `1.178 ms` | `0.583 ms` | **`2.02x`** | **`33.8 G-ent/s`** (`38.6 GB/s`) | `pass` (`rel_g=2.54e-8`) |
| `gbdt.hetero.hist.f32` | `524288x64` | `gcd.10c` | `2.295 ms` | `0.980 ms` | **`2.34x`** | `2.209 ms` | `0.950 ms` | **`2.33x`** | **`34.2 G-ent/s`** (`38.8 GB/s`) | `pass` (`rel_g=2.53e-8`) |
| `gbdt.hetero.hist.f32` | `1048576x64` | `gcd.10c` | `4.388 ms` | `1.782 ms` | **`2.46x`** | `4.824 ms` | `1.890 ms` | **`2.55x`** | **`37.7 G-ent/s`** (`42.5 GB/s`) | `pass` (`rel_g=2.52e-8`) |
| `gbdt.hetero.hist.f32` | `1048576x128` | `gcd.10c` | `8.688 ms` | `3.080 ms` | **`2.82x`** | `8.715 ms` | `2.998 ms` | **`2.91x`** | **`43.6 G-ent/s`** (`46.5 GB/s`) | `pass` (`rel_g=2.53e-8`) |
| `gbdt.hetero.quantize.f32` | `262144x64` | `gcd.10c` | `5.016 ms` | `0.746 ms` | **`6.72x`** | `4.473 ms` | `1.250 ms` | **`3.58x`** | `112.5 GB/s` (`22.5 G-el/s`) | `pass` (`0` mismatches) |
| `gbdt.hetero.quantize.f32` | `524288x64` | `gcd.10c` | `9.331 ms` | `1.349 ms` | **`6.92x`** | `9.087 ms` | `1.525 ms` | **`5.96x`** | `124.4 GB/s` (`24.9 G-el/s`) | `pass` (`0` mismatches) |
| `gbdt.hetero.quantize.f32` | `1048576x64` | `gcd.10c` | `17.909 ms` | `2.603 ms` | **`6.88x`** | `17.632 ms` | `2.556 ms` | **`6.90x`** | **`128.9 GB/s`** (`25.8 G-el/s`) | `pass` (`0` mismatches) |
| `gbdt.hetero.quantize.f32` | `1048576x128` | `gcd.10c` | `36.980 ms` | `5.239 ms` | **`7.06x`** | `36.568 ms` | `5.234 ms` | **`6.99x`** | **`128.1 GB/s`** (`25.6 G-el/s`) | `pass` (`0` mismatches) |
| `gpu.gbdt.train.f32` | `131072x32x6x20` | `gcd.10c` | `178.089 ms` | `27.550 ms` | **`6.46x`** | `176.482 ms` | `27.535 ms` | **`6.41x`** | **`726 trees/s`** | `pass` (`sp_bad=0`, `3.25e-8`) |
| `gpu.gbdt.train.f32` | `262144x64x6x20` | `gcd.10c` | `369.026 ms` | `76.561 ms` | **`4.82x`** | `368.625 ms` | `76.508 ms` | **`4.82x`** | **`261 trees/s`** | `pass` (`sp_bad=0`, `3.21e-8`) |
| `gpu.gbdt.train.f32` | `524288x64x6x20` | `gcd.10c` | `591.293 ms` | `140.635 ms` | **`4.20x`** | `591.575 ms` | `140.927 ms` | **`4.20x`** | **`142 trees/s`** | `pass` (`sp_bad=0`, `3.29e-8`) |
| `gpu.gbdt.train.f32` | `1048576x64x6x10` | `gcd.10c` | `549.583 ms` | `146.063 ms` | **`3.76x`** | `550.028 ms` | `146.052 ms` | **`3.77x`** | **`68.5 trees/s`** | `pass` (`sp_bad=0`, `3.70e-8`) |
| `gpu.gbdt.predict.f32` | `262144x64x6x100` | `gcd.10c` | `21.244 ms` | `1.194 ms` | **`17.79x`** | `21.214 ms` | `1.210 ms` | **`17.53x`** | `22.0 G-evals/s` (`57.2 GB/s`) | `pass` (`rel_l2=7.10e-8`) |
| `gpu.gbdt.predict.f32` | `524288x64x6x100` | `gcd.10c` | `42.417 ms` | `2.277 ms` | **`18.63x`** | `42.432 ms` | `2.294 ms` | **`18.50x`** | `23.0 G-evals/s` (`59.9 GB/s`) | `pass` (`rel_l2=7.10e-8`) |
| `gpu.gbdt.predict.f32` | `1048576x64x6x100` | `gcd.10c` | `84.822 ms` | `4.445 ms` | **`19.08x`** | `84.862 ms` | `4.450 ms` | **`19.07x`** | `23.6 G-evals/s` (`61.4 GB/s`) | `pass` (`rel_l2=7.11e-8`) |
| `gpu.gbdt.predict.f32` | `1048576x64x8x100` | `gcd.10c` | `164.351 ms` | `6.391 ms` | **`25.72x`** | `164.035 ms` | `6.391 ms` | **`25.67x`** | `16.4 G-evals/s` (`42.7 GB/s`) | `pass` (`rel_l2=7.46e-8`) |
| `gbdt.hetero.predict.f32` | `262144x64x6x100` | `gcd.10c` | `21.199 ms` | `1.146 ms` | **`18.50x`** | `21.245 ms` | `1.152 ms` | **`18.44x`** | **`22.9 G-evals/s`** (`59.6 GB/s`) | `pass` (`rel_l2=8.93e-8`) |
| `gbdt.hetero.predict.f32` | `524288x64x6x100` | `gcd.10c` | `42.430 ms` | `2.151 ms` | **`19.73x`** | `42.893 ms` | `2.151 ms` | **`19.94x`** | **`24.4 G-evals/s`** (`63.4 GB/s`) | `pass` (`rel_l2=8.38e-8`) |
| `gbdt.hetero.predict.f32` | `1048576x64x6x100` | `gcd.10c` | `84.797 ms` | `4.173 ms` | **`20.32x`** | `85.240 ms` | `4.174 ms` | **`20.42x`** | **`25.1 G-evals/s`** (`65.4 GB/s`) | `pass` (`rel_l2=8.89e-8`) |
| `gbdt.hetero.predict.f32` | `1048576x64x8x100` | `gcd.10c` | `164.364 ms` | `6.013 ms` | **`27.33x`** | `164.014 ms` | `6.008 ms` | **`27.30x`** | **`17.4 G-evals/s`** (`45.4 GB/s`) | `pass` (`rel_l2=9.00e-8`) |

**24/24 hot wins (`1.54x–27.33x`) and 24/24 cold wins (`1.49x–27.30x`).** Against compiled Apple `MPSGraph` trials measured in the same runs:
- `MPSGraph scatterAlongAxis` (`mpsg.hist.*`) takes `62.1–773.7 ms` across `262K x 64 .. 1M x 128` due to global atomic contention, beaten **`81x–164x`** by `gpu.gbdt.hist.f32` and **`125x–251x`** by `gbdt.hetero.hist.f32`.
- `MPSGraph` binary-search quantization (`mpsg.qtz.*`) takes `64.4–260.8 ms` and `Accelerate vDSP_mtrans + GCD` takes `23.0–98.0 ms`, beaten **`49x–50x`** and **`17x–19x`** respectively by `gbdt.hetero.quantize.f32`.
- `MPSGraph` tree-ensemble gather (`mpsg.pred.*`) takes `111.2–645.5 ms`, beaten **`93x–103x`** by `gpu.gbdt.predict.f32` and **`97x–107x`** by `gbdt.hetero.predict.f32`.

---

## 4. 20-Shape `seed=115` Random Survey

Twenty randomly sampled shapes (`seed = 115`, mixing odd/prime and even row counts `N in [2521, 65393]`, feature counts `F in [10, 128]`, depths `2..7`, tree counts `3..10`, both `L2` and `LOG` binary logistic objectives, `2%` injected `NaN`s, L1/L2/gamma regularization, and `colsample_bytree = 0.75..1.0`) verified 100% element-for-element across CPU, GPU, and HETERO (`20/20 PASS`, `0` quantization mismatches, `0.00e+00` histogram relative error, and **`0` split decision mismatches across every node of every tree**):

| # | Shape (`N x F x D x T`) | Obj | `q_bad` | `h_rel` | `sp_bad` | `loss_diff` | `pred_err` | `qH (ms)` | `hG (ms)` | `hH (ms)` | `tG (ms)` | `pH (ms)` | Status |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `30573x76x5x5` | LOG | 0 | 0.00e+00 | 0 | 1.03e-08 | 8.94e-08 | 0.80 | 0.63 | 0.24 | 4.60 | 0.19 | PASS |
| 2 | `25535x108x4x10` | L2 | 0 | 0.00e+00 | 0 | 2.65e-10 | 2.38e-07 | 0.91 | 0.62 | 0.30 | 8.27 | 0.17 | PASS |
| 3 | `24043x57x2x9` | L2 | 0 | 0.00e+00 | 0 | 6.81e-09 | 1.19e-07 | 0.35 | 0.65 | 0.17 | 2.45 | 0.15 | PASS |
| 4 | `25113x120x2x3` | LOG | 0 | 0.00e+00 | 0 | 8.20e-09 | 2.98e-08 | 1.17 | 0.71 | 0.28 | 1.73 | 0.16 | PASS |
| 5 | `41467x65x7x6` | L2 | 0 | 0.00e+00 | 0 | 8.77e-11 | 2.38e-07 | 0.84 | 0.61 | 0.26 | 31.15 | 0.21 | PASS |
| 6 | `36972x10x7x4` | L2 | 0 | 0.00e+00 | 0 | 8.67e-10 | 0.00e+00 | 0.22 | 0.21 | 0.19 | 3.25 | 0.14 | PASS |
| 7 | `37785x128x3x9` | LOG | 0 | 0.00e+00 | 0 | 4.42e-10 | 5.96e-08 | 1.53 | 0.82 | 0.36 | 6.70 | 0.22 | PASS |
| 8 | `61458x39x6x4` | L2 | 0 | 0.00e+00 | 0 | 2.45e-09 | 0.00e+00 | 0.36 | 0.60 | 0.22 | 5.61 | 0.16 | PASS |
| 9 | `65393x114x3x8` | L2 | 0 | 0.00e+00 | 0 | 6.82e-09 | 1.19e-07 | 1.25 | 0.99 | 0.54 | 8.29 | 0.34 | PASS |
| 10 | `29304x99x6x6` | LOG | 0 | 0.00e+00 | 0 | 2.39e-08 | 5.96e-08 | 1.09 | 0.62 | 0.27 | 13.39 | 0.23 | PASS |
| 11 | `2521x107x2x8` | L2 | 0 | 0.00e+00 | 0 | 4.10e-10 | 1.19e-07 | 0.16 | 0.20 | 0.17 | 1.62 | 0.15 | PASS |
| 12 | `49206x18x5x6` | L2 | 0 | 0.00e+00 | 0 | 1.11e-09 | 1.79e-07 | 0.32 | 0.21 | 0.20 | 3.41 | 0.14 | PASS |
| 13 | `52465x104x7x6` | LOG | 0 | 0.00e+00 | 0 | 1.43e-08 | 7.45e-08 | 1.35 | 0.86 | 0.34 | 39.03 | 0.22 | PASS |
| 14 | `7322x25x4x5` | L2 | 0 | 0.00e+00 | 0 | 8.04e-09 | 1.19e-07 | 0.20 | 0.17 | 0.14 | 1.80 | 0.12 | PASS |
| 15 | `60605x87x3x3` | L2 | 0 | 0.00e+00 | 0 | 4.04e-09 | 0.00e+00 | 1.14 | 0.78 | 0.37 | 3.00 | 0.25 | PASS |
| 16 | `57271x31x4x8` | LOG | 0 | 0.00e+00 | 0 | 1.48e-08 | 8.94e-08 | 0.43 | 0.58 | 0.24 | 3.81 | 0.15 | PASS |
| 17 | `63007x105x7x5` | L2 | 0 | 0.00e+00 | 0 | 8.28e-10 | 2.38e-07 | 1.46 | 0.87 | 0.35 | 41.08 | 0.36 | PASS |
| 18 | `61201x50x6x6` | L2 | 0 | 0.00e+00 | 0 | 1.45e-09 | 2.38e-07 | 0.69 | 0.64 | 0.27 | 9.44 | 0.18 | PASS |
| 19 | `46089x99x5x10` | LOG | 0 | 0.00e+00 | 0 | 1.64e-08 | 1.19e-07 | 1.21 | 0.71 | 0.32 | 13.75 | 0.26 | PASS |
| 20 | `25042x113x2x5` | L2 | 0 | 0.00e+00 | 0 | 2.41e-11 | 5.96e-08 | 1.08 | 0.67 | 0.24 | 2.26 | 0.20 | PASS |

---

## 5. 30-Second Sustained Thermal Holds (M4 Pro `Mac16,7`)

Four representative workloads executed continuously back-to-back for 30 seconds each (`23,342` total invocations, zero errors):

| Workload | Shape | Calls (30 s) | First 5 s | Last 5 s | Median | Kept | Drift | Sustained Median Rate (p05 / max) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gbdt.hetero.hist.f32` | `1048576x128` | `9,528` | `2.814 ms` | `3.982 ms` | `3.022 ms` | `0.707` | `+41.50%` | **`44.43 G-ent/s`** (`34.00 / 50.16`) |
| `gbdt.hetero.quantize.f32` | `1048576x64` | `9,121` | `3.289 ms` | `3.374 ms` | `3.148 ms` | `0.975` | `+2.58%` | **`106.59 GB/s`** (`86.17 / 123.41`) |
| `gpu.gbdt.train.f32` | `524288x64x6x20` | `229` | `134.319 ms` | `130.581 ms` | `130.488 ms` | `1.029` | **`-2.78%`** | **`153.27 trees/s`** (`147.91 / 153.58`) |
| `gbdt.hetero.predict.f32` | `1048576x64x8x100` | `4,464` | `6.724 ms` | `6.643 ms` | `6.728 ms` | `1.012` | **`-1.19%`** | **`15.59 G-evals/s`** (`15.27 / 17.44`) |

During the initial `gbdt.hetero.hist.f32` hold, simultaneous 100% GPU + 10 P-core power transitioned from cold boost clocks (`2.814 ms` / `47.7 G-ent/s`) into sustained thermal steady state (`3.982 ms` in the final 5 s, still beating pure GPU `4.29 ms`, with an overall median of `44.43 G-ent/s`). Once thermally settled, the subsequent three 30-second holds (`quantize`, `train`, and `predict`) held rock-solid within **`-2.78%` to `+2.58%`** drift (`kept = 0.975–1.029`).
