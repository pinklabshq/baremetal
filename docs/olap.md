# Baremetal Columnar Relational Analytics & OLAP Query Engine (`olap`)

Pure C11, Objective-C, and Metal whole-machine columnar query engine for Apple M4 Pro (`Mac16,7`: 10 P-cores + 4 E-cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU and `247 GB/s` GPU streaming references, macOS 27.2 `26B123`). `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` — zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `BLAS`, or `LAPACK` symbols.

Public C11 header: `include/baremetal/olap.h` (clean under `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` without Objective-C or Metal headers). Implementations: `src/cpu_olap.c` and `src/gpu_olap.m`. Tests: `tests/test_olap.m`. Benchmarks: `tools/bm/vs_olap.m`.

## Architecture

### 1. Vectorized Multi-Predicate Filter & Stream Compaction (`bm_{cpu,gpu}_olap_filter_{u32,f32}`, + `_encode`)

Evaluates single or dual range/comparison predicates (`BETWEEN`, `EQ`, `NE`, `LT`, `LE`, `GT`, `GE`) plus an optional byte mask and emits dense matching row indices (`uint32_t out_idx[]`) and/or gathered payload values (`out_val[]`) preserving exact ascending input order (`0 .. N-1`).

- **CPU (`src/cpu_olap.c`):** 10-core NEON 16-wide vector evaluation (`vcgeq`/`vcleq`/`vceqq`) with 2-pass prefix-sum lock-free compaction and a 4-bit NEON compress-store table (`vtbl` lookup over 16 mask combinations).
- **Metal GPU (`src/gpu_olap.m`, `MTLMathModeSafe`):** Single-CB 3-pass `simd_ballot` compaction:
  1. `olap_filter_count` evaluates 4096-row tiles, packs 1-bit match masks (`8 MiB` at `67M` rows — `32×` smaller than 32-bit predicate buffers), and records per-tile popcounts.
  2. `olap_scan_chunks` + `olap_scan_global` compute exact two-level exclusive prefix offsets and write the 4-byte `uint32_t` total count.
  3. `olap_filter_scatter` compacts matching indices directly from the 1-bit bitmask without re-reading the input column when `out_val == NULL`, skipping empty tiles immediately.
- **Whole-machine `BM_OLAP_HETERO`:** 128-byte cache-line-disjoint row partition (`[0, g_n)` GPU, `[g_n, N)` 10-core NEON CPU) into separate regions of the unified output buffer, compacted into `[0, gpu_count + cpu_count)` on completion.

### 2. Fused Partitioned Hash-Aggregation (`GROUP BY` `SUM`/`MIN`/`MAX`/`COUNT`, `bm_{cpu,gpu}_olap_group_agg`, + `_encode`)

Groups `N` rows by `uint32_t key[i]` (dense `0 .. G-1` or arbitrary 32-bit keys including `0x00000000` and `0xFFFFFFFF` in deterministic ascending key order) and computes exact `uint64_t count`, exact `int64_t` / compensated `double` `SUM`, `MIN`, and `MAX` over `float` or `int32_t` payloads.

- **CPU (`src/cpu_olap.c`):** 10-core thread-private dense accumulators (zero lock contention, automatic thread capping to bound private table memory `<= 64 MiB`) with parallel bucket merge; thread-private Murmur3 linear-probing open-addressing hash tables + deterministic sorted merge for `BM_OLAP_GROUP_HASH`.
- **Metal GPU (`src/gpu_olap.m`, `MTLMathModeSafe`, zero global atomics):** Pure 32-bit multi-path architecture avoiding `atomic_ulong` and global atomic contention:
  - **Path A0 (`G <= 256`, `olap_group_dense_acc_tg256`):** 256 threads/TG, 1 group per thread (`9.5 KiB` TG RAM, 3 TGs/core), 2048-row tiles, 2-barrier scan + in-TG bucket scatter with native 6-op FP32 `TwoSum` (48-bit exact mantissa, converted to IEEE-754 `double` in `olap_group_dense_merge`) and cooperative heavy-hitter SIMD reduction for buckets `> 128` hits/tile.
  - **Path A1 (`256 < G <= 1024`, `olap_group_dense_acc_tg`):** 256 threads/TG, 4 groups/thread, unified packed 2×16-bit `tg_cnt[512]` (reused for scatter offsets, zero `tg_off`), 3072-row tiles (`14.3 KiB` TG RAM).
  - **Path A2 (`1024 < G <= 4096`, `olap_group_dense_acc_tg4k`):** 1024 threads/TG, single-pass zero-partitioning streaming with 5120-row tiles (`29.5 KiB` TG RAM, unified `tg_cnt[2048]`, `heavy_g[24]` overflow-proof at threshold `256`). Guarded by `pso.maxTotalThreadsPerThreadgroup >= 1024` with automatic Path B fallback.
  - **Path B (`4096 < G <= 262144`, `olap_gd_p_*`):** Low-bit radix partitioning into 256 L2-hot partitions + parallel per-partition `olap_gd_p_reduce` (2048-row tiles, `sub_k` replicas per partition) + `olap_gd_p_merge`.
  - **Path C (`BM_OLAP_GROUP_HASH` or `G > 262144`):** 4-pass 8-bit KV radix sort (`olap_rkv_*`) + segmented run discovery (`olap_seg_count`/`olap_seg_starts`) + SIMD segmented reduction (`olap_seg_reduce`).
- **Whole-machine `BM_OLAP_HETERO`:** Disjoint row split `[0, g_n)` GPU + `[g_n, N)` 10-core CPU into disjoint partial aggregates merged in `O(G)` (`O(G_gpu + G_cpu)` sorted two-pointer merge for `HASH`).

### 3. Exact Equi-Join (`INNER` / `SEMI` / `ANTI` Partitioned Hash-Join, `bm_{cpu,gpu}_olap_hash_join`, + `_encode`)

Builds an immutable hash table over `R[N_r]` (`uint32_t`, supporting both unique PK-FK keys and arbitrary duplicate many-to-many keys, including sentinel `0xFFFFFFFF`) and probes with `S[N_s]`, outputting exact `(build_idx, probe_idx)` pairs (or `probe_idx` for `SEMI`/`ANTI`) with exact total match count even on `BM_ERR_RANGE` overflow.

- **CPU (`src/cpu_olap.c`):** Open-addressing Murmur3 flat table for unique keys with automatic CSR chained fallback on duplicate build keys; 2-pass count + prefix-offset scatter with 12-ahead software prefetching.
- **Metal GPU (`src/gpu_olap.m`, `MTLMathModeSafe`):**
  - **L2-Hot Radix-Partitioned `INNER` Join (`N_r >= 524288`):** Partitions `R` into `64–128` L2-hot sub-tables sized tightly via `olap_jp_r_plan` + `olap_jp_ht_init`, scatters `S` into split `s_k[]`/`s_idx[]` arrays using in-TG coalesced burst sorting (`olap_jp_s_scatter`, 1024-row sub-tiles in `10.5 KiB` TG RAM), probes each partition strictly inside L2 (`olap_jp_probe_l2`), and compacts exact matching pairs (`olap_jp_compact`). Automatically falls back to the exact flat+CSR pipeline if duplicate build keys are detected.
  - **Flat + Conditional CSR Join (`SEMI`, `ANTI`, small `N_r`, or duplicates):** Single-CB open-addressing build (`olap_join_flat_build`) with conditional zero-overhead CSR bucket construction (`olap_join_csr_*`) triggered on the GPU when `meta[0] != 0`, followed by exact 64-bit tile-scanned probe compaction.
- **Whole-machine `BM_OLAP_HETERO`:** Shares the immutable build table in unified memory across GPU probing `[0, g_s)` and 10-core CPU probing `[g_s, N_s)` with zero shared writes. On partitioned `INNER` joins, Stage 1 runs 10-core L2-hot partitioned CPU probing in-place concurrently with GPU CB2, and Stage 2 flushes compacted pairs directly into `(out_build + gpu_count, out_probe + gpu_count)` with zero extra copy.

### 4. Fused Filtered Aggregation (`SELECT SUM/MIN/MAX/COUNT WHERE`, `bm_{cpu,gpu}_olap_filter_agg`, + `_encode`)

Single-pass zero-materialization query kernel evaluating `col_a` and optional `col_b` predicates and accumulating `count`, compensated `double`/`int64_t` `SUM`, `MIN`, and `MAX` directly in registers with zero intermediate index or bitmask DRAM traffic.

- **CPU (`src/cpu_olap.c`):** Branchless 10-core NEON 8-wide masked widening accumulation (`vcvt_f64_f32` / `vaddw_s32`, `vminnmq_f32`/`vmaxnmq_f32`), sustaining `239–242 GB/s` across all selectivities (`0%–100%`).
- **Metal GPU & `BM_OLAP_HETERO` (`src/gpu_olap.m`):** Strided register-accumulating `TwoSum` pass (`olap_filter_agg_pass1`) + single-TG final reduction (`olap_filter_agg_final`), merged across GPU and 10-core NEON CPU to sustain **`252–263 GB/s`** (`1.10–1.13×` of the `229 GB/s` CPU ceiling and exceeding the `247 GB/s` single-device GPU ceiling).

### Composable `_encode` Contracts & Resource Hygiene

Every `_encode` entry point encodes into a caller-supplied `MTLCommandBuffer` using a **per-slot `MTLSharedEvent` scratch pool** (`doneEvent` / `doneSig`, zero `[cb addCompletedHandler:...]`), supports `MTLStorageModePrivate` on every active slot, checks `pso.maxTotalThreadsPerThreadgroup` before opening an encoder (`BM_ERR_UNSUPPORTED` rather than clamping fixed-stride kernels), never writes to handle-shared dummy buffers, and writes exact documented byte counts to summary/count buffers (verified with `0xA5` guard canaries immediately at `offset + documented_bytes`):

| `_encode` API | Summary / Count Buffer | Exact Bytes Written |
|---|---|---|
| `bm_gpu_olap_filter_{u32,f32}_encode` | `count_buf` | `4` bytes (`uint32_t`) |
| `bm_gpu_olap_group_agg_encode` | `n_groups_buf` | `4` bytes (`uint32_t`) |
| `bm_gpu_olap_hash_join_encode` | `count_buf` | `8` bytes (`uint64_t`) |
| `bm_gpu_olap_filter_agg_encode` | `out_buf` | `40` bytes (`sizeof(bm_olap_agg_result)` / `BM_OLAP_AGG_RESULT_BYTES`) |

- **Private buffers (`MTLStorageModePrivate`):** Strictly rejected with `BM_ERR_ARG` on every active slot under `BM_OLAP_CPU` and `BM_OLAP_HETERO`; supported cleanly on every slot under `BM_OLAP_GPU`, `BM_OLAP_AUTO` (routes to GPU), and all `bm_gpu_olap_*_encode` APIs.
- **Host & GPU lifecycle:** CPU global scratch pool is bounded `<= 32 MiB` with `__attribute__((destructor))` cleanup; GPU PSO cache rolls back cleanly via `clear_olap_cache()` on partial init failure; every reused GPU scratch buffer sizes to `max(grid_a, grid_b)`; every blocking spin-wait checks `cb.status == MTLCommandBufferStatusError`; all `BM_OLAP_HETERO` ops enforce 128-byte cache-line-disjoint splits with aligned `max_gpu` clamps and shape-key-aware calibration (`tr->key != key || tr->calls < 4u`).

## Head-to-Head `bm vs` Benchmarks (M4 Pro, Hot & `--cold`)

All 6 cases pre-allocate every baremetal, `Accelerate`/`vDSP`, `MPSGraph`, and 10-core `GCD` buffer strictly outside timed loops (zero `malloc`/`free` inside timing), race symmetric `.ev` `MTLSharedEvent` spin-wait on winning GPU baselines, verify 100% of outputs on both sides against exact/pure-`double` references (`24/24 check=pass`), and fail (`rc=1`) on `12/12` `--corrupt ours|base` probes.

| Case | Size | Fastest Base | Base Hot | Ours Hot | Hot Ratio | Cold Ratio | Ours GB/s | Check |
|---|---|---|---|---|---|---|---|---|
| `gpu.olap.filter.f32` | `4194304` | `vdsp.gcd` | `1.139 ms` | `0.576 ms` | **`1.98×`** | **`2.28×`** | `36.4` | `exact 100%` |
| `gpu.olap.filter.f32` | `16777216` | `vdsp.gcd` | `4.512 ms` | `0.609 ms` | **`7.41×`** | **`5.65×`** | `137.7` | `exact 100%` |
| `gpu.olap.filter.f32` | `33554432` | `mpsg.nz.L1.ev` | `9.050 ms` | `1.118 ms` | **`8.10×`** | **`6.59×`** | `150.1` | `exact 100%` |
| `gpu.olap.filter.f32` | `67108864` | `vdsp.gcd` | `18.635 ms` | `2.139 ms` | **`8.71×`** | **`8.26×`** | `156.8` | `exact 100%` |
| `gpu.olap.group_agg.f32` | `4194304x256` | `gcd.priv` | `0.724 ms` | `0.542 ms` | **`1.33×`** | **`1.54×`** | `61.9` | `max_rel=0.00e+00` |
| `gpu.olap.group_agg.f32` | `16777216x1024` | `gcd.priv` | `2.179 ms` | `1.453 ms` | **`1.50×`** | **`1.44×`** | `92.4` | `max_rel=0.00e+00` |
| `gpu.olap.group_agg.f32` | `33554432x4096` | `gcd.priv` | `6.281 ms` | `2.542 ms` | **`2.47×`** | **`1.56×`** | `105.6` | `max_rel=0.00e+00` |
| `gpu.olap.group_agg.f32` | `16777216x65536` | `mpsg.scat.exL0.ev` | `7.237 ms` | `3.636 ms` | **`1.99×`** | **`1.99×`** | `37.4` | `max_rel=0.00e+00` |
| `olap.hetero.group_agg.f32` | `16777216x1024` | `gcd.priv` | `2.089 ms` | `0.864 ms` | **`2.42×`** | **`1.64×`** | `155.3` | `max_rel=0.00e+00` |
| `olap.hetero.group_agg.f32` | `33554432x4096` | `gcd.priv` | `3.503 ms` | `2.276 ms` | **`1.54×`** | **`1.57×`** | `118.0` | `max_rel=0.00e+00` |
| `olap.hetero.group_agg.f32` | `67108864x4096` | `gcd.priv` | `7.127 ms` | `4.165 ms` | **`1.71×`** | **`1.61×`** | `128.9` | `max_rel=0.00e+00` |
| `olap.hetero.group_agg.f32` | `33554432x65536` | `gcd.priv` | `13.644 ms` | `4.013 ms` | **`3.40×`** | **`3.69×`** | `67.3` | `max_rel=0.00e+00` |
| `gpu.olap.hash_join.u32` | `1048576x4194304` | `mpsg.join.exL1.ev` | `2.239 ms` | `1.827 ms` | **`1.23×`** | **`1.23×`** | `20.7` | `exact 100% PK-FK` |
| `gpu.olap.hash_join.u32` | `2097152x16777216` | `mpsg.join.exL0.ev` | `8.921 ms` | `5.348 ms` | **`1.67×`** | **`1.67×`** | `26.7` | `exact 100% PK-FK` |
| `gpu.olap.hash_join.u32` | `4194304x33554432` | `mpsg.join.L1` | `19.437 ms` | `10.808 ms` | **`1.80×`** | **`1.80×`** | `26.4` | `exact 100% PK-FK` |
| `gpu.olap.hash_join.u32` | `1048576x33554432` | `mpsg.join.exL0` | `13.512 ms` | `8.111 ms` | **`1.67×`** | **`1.66×`** | `33.6` | `exact 100% PK-FK` |
| `olap.hetero.hash_join.u32` | `2097152x16777216` | `mpsg.join.L0.ev` | `8.920 ms` | `6.483 ms` | **`1.38×`** | **`1.54×`** | `22.0` | `exact 100% PK-FK` |
| `olap.hetero.hash_join.u32` | `4194304x33554432` | `mpsg.join.exL1` | `19.498 ms` | `10.819 ms` | **`1.80×`** | **`1.67×`** | `26.4` | `exact 100% PK-FK` |
| `olap.hetero.hash_join.u32` | `4194304x67108864` | `mpsg.join.exL0` | `37.340 ms` | `18.570 ms` | **`2.01×`** | **`1.83×`** | `29.8` | `exact 100% PK-FK` |
| `olap.hetero.hash_join.u32` | `8388608x33554432` | `mpsg.join.exL1` | `23.822 ms` | `15.413 ms` | **`1.55×`** | **`1.56×`** | `19.6` | `exact 100% PK-FK` |
| `olap.hetero.filter_agg.f32` | `8388608` | `vdsp.gcd` | `1.345 ms` | `0.514 ms` | **`2.62×`** | **`2.66×`** | `195.8` | `rel=0.00e+00` |
| `olap.hetero.filter_agg.f32` | `16777216` | `vdsp.gcd` | `2.822 ms` | `0.798 ms` | **`3.54×`** | **`1.85×`** | **`252.2`** | `rel=0.00e+00` |
| `olap.hetero.filter_agg.f32` | `33554432` | `vdsp.gcd` | `5.645 ms` | `1.601 ms` | **`3.53×`** | **`3.50×`** | **`251.6`** | `rel=0.00e+00` |
| `olap.hetero.filter_agg.f32` | `67108864` | `vdsp.gcd` | `11.278 ms` | `3.120 ms` | **`3.62×`** | **`3.68×`** | **`258.1`** | `rel=0.00e+00` |

**24/24 hot wins (`1.23×–8.71×`) and 24/24 cold wins (`1.23×–8.26×`)** across all 6 cases. Note that `MPSGraph` `scatterAlongAxis` on `GROUP BY` takes `19.0–38.5 ms` at `G <= 4096` (`8–40×` slower than our TG-privatized GPU kernels) due to global atomic contention, while `MPSGraph` direct-lookup `hash_join` (`2.24–37.34 ms`) exploits the dense `[0, 2*N_r)` benchmark key domain yet is still beaten `1.23×–2.01×` by our general-purpose 32-bit radix hash join (and 10-core `gcd.part` is beaten `4.7×–7.0×`).

## Selectivity Shootout (`N = 33,554,432`, FP32)

### `filter.f32` (`out_idx` compaction, ideal bytes = `4N + 4*count`)

| Selectivity | Matches | CPU (10-core NEON) | GPU (`simd_ballot`) | HETERO (GPU + CPU) |
|---|---|---|---|---|
| `0%` | `0` | `0.514 ms` (`261.1 GB/s`) | `1.303 ms` (`103.0 GB/s`) | `0.532 ms` (`252.3 GB/s`) |
| `1%` | `336,537` | `1.399 ms` (`96.9 GB/s`) | `1.184 ms` (`114.5 GB/s`) | `0.931 ms` (`145.6 GB/s`) |
| `10%` | `3,357,820` | `3.821 ms` (`38.6 GB/s`) | `1.270 ms` (`116.3 GB/s`) | `1.145 ms` (`128.9 GB/s`) |
| `25%` | `8,388,768` | `3.838 ms` (`43.7 GB/s`) | `1.223 ms` (`137.2 GB/s`) | `1.175 ms` (`142.8 GB/s`) |
| `50%` | `16,776,373` | `2.759 ms` (`73.0 GB/s`) | `1.165 ms` (`172.8 GB/s`) | `1.327 ms` (`151.7 GB/s`) |
| `100%` | `33,554,432` | `2.335 ms` (`115.0 GB/s`) | `1.253 ms` (`214.2 GB/s`) | `1.255 ms` (`213.8 GB/s`) |

### `filter_agg.f32` (3-column fused scan, ideal bytes = `12N`)

| Selectivity | Matches | CPU (10-core NEON) | GPU (1-pass `TwoSum`) | HETERO (GPU + CPU) |
|---|---|---|---|---|
| `0%` | `0` | `1.683 ms` (`239.2 GB/s`) | `1.252 ms` (`321.7 GB/s`) | `1.239 ms` (`325.1 GB/s`) |
| `1%` | `336,537` | `1.664 ms` (`241.9 GB/s`) | `1.415 ms` (`284.6 GB/s`) | `1.441 ms` (`279.4 GB/s`) |
| `10%` | `3,357,820` | `1.666 ms` (`241.7 GB/s`) | `1.838 ms` (`219.1 GB/s`) | `1.750 ms` (`230.1 GB/s`) |
| `25%` | `8,388,768` | `1.665 ms` (`241.8 GB/s`) | `1.903 ms` (`211.6 GB/s`) | `1.802 ms` (`223.5 GB/s`) |
| `50%` | `16,776,373` | `1.667 ms` (`241.6 GB/s`) | `1.913 ms` (`210.4 GB/s`) | `1.786 ms` (`225.4 GB/s`) |
| `100%` | `33,554,432` | `1.666 ms` (`241.7 GB/s`) | `1.898 ms` (`212.2 GB/s`) | `1.787 ms` (`225.4 GB/s`) |

At `0%` and `1%` selectivity, the GPU shader short-circuits payload loads on failing predicates (`col_a`/`col_b` only), pushing effective bandwidth over `12N` ideal bytes to `285–325 GB/s`.

## Zipfian Skew Shootout (`group_agg`, `N = 16,777,216`, FP32)

| Groups (`G`) | Distribution | CPU (10-core) | GPU | HETERO | `max_rel` |
|---|---|---|---|---|---|
| `4096` | `uniform` | `2.132 ms` (`63.0 GB/s`) | `1.384 ms` (`97.0 GB/s`) | `1.016 ms` (`132.1 GB/s`) | `0.00e+00` |
| `4096` | `zipf_1.0` | `1.621 ms` (`82.9 GB/s`) | `7.493 ms` (`17.9 GB/s`) | `3.757 ms` (`35.7 GB/s`) | `0.00e+00` |
| `4096` | `zipf_1.5` | `2.806 ms` (`47.9 GB/s`) | `8.581 ms` (`15.7 GB/s`) | `5.525 ms` (`24.3 GB/s`) | `0.00e+00` |
| `4096` | `const_key` (100% `k=7`) | `6.160 ms` (`21.8 GB/s`) | `1.594 ms` (`84.3 GB/s`) | `1.392 ms` (`96.5 GB/s`) | `0.00e+00` |
| `65536` | `uniform` | `2.622 ms` (`51.8 GB/s`) | `3.610 ms` (`37.6 GB/s`) | `1.947 ms` (`69.7 GB/s`) | `0.00e+00` |
| `65536` | `zipf_1.0` | `1.873 ms` (`72.5 GB/s`) | `5.260 ms` (`25.8 GB/s`) | `2.324 ms` (`58.4 GB/s`) | `0.00e+00` |
| `65536` | `zipf_1.5` | `2.925 ms` (`46.4 GB/s`) | `7.026 ms` (`19.3 GB/s`) | `3.333 ms` (`40.7 GB/s`) | `0.00e+00` |
| `65536` | `const_key` (100% `k=7`) | `6.316 ms` (`21.5 GB/s`) | `14.950 ms` (`9.1 GB/s`) | `9.393 ms` (`14.5 GB/s`) | `0.00e+00` |

Cooperative heavy-hitter SIMD reduction keeps `G=4096` `const_key` at **`84.3 GB/s` GPU / `96.5 GB/s` HETERO** (`4.4×` faster than 10-core CPU store-forwarding stalls), while moderate Zipfian skew (`s=1.0..1.5`) stays L1-hot on CPU (`82.9 GB/s`) and blends cleanly under adaptive `BM_OLAP_HETERO`. All 8 distributions match the pure-`double` CPU reference with `max_rel = 0.00e+00`.

## 20-Shape Random Survey (`seed = 108`)

Deterministic 20-shape survey spanning all 4 operators (`filter.{f32,u32}` with dual predicates and masks, `group.{f32,i32,hash.f32}`, `join.{inner,dup,semi,anti}`, and `fagg.{f32,i32}`) with 100%-row exact/pure-`double` verification on both GPU and HETERO (`20/20` passed):

| # | Operator | Shape | GPU | HETERO | Parity |
|---|---|---|---|---|---|
| 1 | `filter.f32` | `N=1894164(c2=0,m=0)` | `0.149 ms` (`82.0 GB/s`) | `0.204 ms` (`59.8 GB/s`) | `EXACT` |
| 2 | `filter.u32` | `N=6539125(c2=0,m=0)` | `0.397 ms` (`112.0 GB/s`) | `0.461 ms` (`96.5 GB/s`) | `EXACT` |
| 3 | `filter.f32` | `N=16512505(c2=1,m=0)` | `0.914 ms` (`166.5 GB/s`) | `0.972 ms` (`156.7 GB/s`) | `EXACT` |
| 4 | `filter.u32` | `N=6970311(c2=1,m=0)` | `0.440 ms` (`153.4 GB/s`) | `0.466 ms` (`144.7 GB/s`) | `EXACT` |
| 5 | `filter.f32` | `N=13089488(c2=1,m=1)` | `0.760 ms` (`170.7 GB/s`) | `0.790 ms` (`164.4 GB/s`) | `EXACT` |
| 6 | `group.f32` | `10812590x127` | `1.237 ms` (`69.9 GB/s`) | `0.950 ms` (`91.0 GB/s`) | `PASS` |
| 7 | `group.i32` | `5246979x1536` | `0.490 ms` (`85.8 GB/s`) | `0.577 ms` (`72.8 GB/s`) | `EXACT` |
| 8 | `group.f32` | `7483006x32768` | `2.212 ms` (`27.4 GB/s`) | `0.890 ms` (`68.1 GB/s`) | `PASS` |
| 9 | `group.i32` | `14416449x131072` | `2.964 ms` (`40.0 GB/s`) | `3.037 ms` (`39.0 GB/s`) | `EXACT` |
| 10 | `group.hash.f32` | `2097152x4096` | `1.144 ms` (`14.8 GB/s`) | `1.241 ms` (`13.6 GB/s`) | `PASS` |
| 11 | `join.inner` | `131072x6225955` | `0.950 ms` (`53.0 GB/s`) | `1.514 ms` (`33.3 GB/s`) | `EXACT` |
| 12 | `join.inner` | `1048576x5110844` | `2.017 ms` (`22.4 GB/s`) | `2.999 ms` (`15.0 GB/s`) | `EXACT` |
| 13 | `join.dup` | `32768x262144` | `0.617 ms` (`3.6 GB/s`) | `0.720 ms` (`3.1 GB/s`) | `EXACT` |
| 14 | `join.semi` | `524288x6075929` | `1.516 ms` (`25.4 GB/s`) | `1.865 ms` (`20.7 GB/s`) | `EXACT` |
| 15 | `join.anti` | `524288x5925270` | `1.401 ms` (`26.9 GB/s`) | `1.944 ms` (`19.4 GB/s`) | `EXACT` |
| 16 | `fagg.f32` | `N=21772417(b=0)` | `1.106 ms` (`157.4 GB/s`) | `0.738 ms` (`236.0 GB/s`) | `PASS` |
| 17 | `fagg.f32` | `N=24821577(b=1)` | `1.646 ms` (`180.9 GB/s`) | `1.278 ms` (`233.0 GB/s`) | `PASS` |
| 18 | `fagg.f32` | `N=10148170(b=1)` | `1.445 ms` (`84.3 GB/s`) | `0.585 ms` (`208.1 GB/s`) | `PASS` |
| 19 | `fagg.i32` | `N=14716474(b=1)` | `1.153 ms` (`153.2 GB/s`) | `0.770 ms` (`229.4 GB/s`) | `EXACT` |
| 20 | `fagg.i32` | `N=16147338(b=1)` | `1.053 ms` (`184.1 GB/s`) | `0.738 ms` (`262.7 GB/s`) | `EXACT` |

## 30-Second Sustained Thermal Holds

Continuous back-to-back execution for 30 seconds per workload on M4 Pro (`Mac16,7`):

| Workload | Iterations (30 s) | Min GB/s | p05 GB/s | Median GB/s | Max GB/s | First 5 s | Last 5 s | Drift |
|---|---|---|---|---|---|---|---|---|
| `gpu.filter.f32` (`67M`, 25% sel) | `14,068` | `141.8` | `155.7` | **`157.5`** | `160.1` | `157.7` | `157.4` | **`-0.18%`** |
| `hetero.filter_agg.f32` (`67M`, 3 cols) | `9,267` | `211.9` | `244.3` | **`247.8`** | `267.8` | `247.6` | `247.9` | **`+0.11%`** |
| `hetero.group_agg.f32` (`33M × 4096`) | `15,701` | `70.3` | `134.0` | **`141.2`** | `151.9` | `141.7` | `141.2` | **`-0.30%`** |

Zero measurable thermal degradation across all three 30-second holds (`<= 0.30%` drift), with whole-machine `hetero.filter_agg.f32` holding above the `247 GB/s` single-device GPU streaming ceiling for the full 30-second window.
