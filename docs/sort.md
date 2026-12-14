# Baremetal Parallel Radix Sort, Top-K, and Prefix Scan (`bm_cpu_sort` and `bm_gpu_sort`)

Parallel sorting (key-only, key-value, and `ArgSort`), exact `Top-K` selection (`K = 1..256`), and inclusive/exclusive prefix scan engine across `uint32_t` (`BM_SORT_U32`), `int32_t` (`BM_SORT_I32`), and `float32` (`BM_SORT_F32`) for multi-threaded ARM64 NEON CPU, Metal GPU, and whole-machine concurrent GPU + CPU execution over unified memory, with **zero Apple compute frameworks linked into `libbaremetal.dylib`**:

- **`bm_cpu_sort` (`src/cpu_sort.c`)**: pure normal-mode ARM64 NEON engine (`0` SME2 streaming-mode transitions, `0` SVE instructions) executing 10-core persistent-pool 3-pass `11-11-10`-bit LSD radix sort, L2-waved NEON prefix scan, and NEON `vminvq_u32` threshold-rejecting Top-K heaps on a single thread pool (`bm_sme_pool_run_report` + `bm_sme_barrier`).
- **`bm_gpu_sort` (`src/gpu_sort.m`)**: 100% deadlock-free Metal GPU engine compiling shaders at runtime into a per-device cached `MTLLibrary` (`MTLMathModeSafe`), combining single-threadgroup zero-scratch sorts (`n <= 4096` keys / `n <= 2048` KV), coalesced tile-major 8-bit multi-block radix sort (`tm-8k` + `full4k-512`), `8 MiB` SLC-waved coalesced prefix scan, two-stage atomic-compaction threshold-rejecting bitonic Top-K, and whole-machine `BM_SORT_HETERO` concurrent GPU + 10-core CPU execution (both batched row splitting and zero-merge 1D MSB-256 concurrent partitioning).

All measurements below were collected on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 GPU, 24 GiB unified memory, macOS 27.2 / build `26B123`).

---

## Hardware ceilings and platform realities

| Resource | Apple M4 Pro (`Mac16,7`) measurement | Architectural impact on sort, scan, and Top-K |
| --- | --- | --- |
| Unified DRAM bandwidth | `273 GB/s` nominal (`~229 GB/s` CPU STREAM, `~247 GB/s` GPU 1-pass read) | 4-pass 8-bit GPU key sort reads/writes `9 * 4N` B (`36 B/key` -> `~6.8 Gkeys/s` raw ceiling before scatter contention); 2-pass prefix scan moves `12 B/elem` across DRAM unless wave-tiled in SLC (`8 B/elem` DRAM traffic). |
| GPU threadgroup memory | `32 KiB` per threadgroup, 32 banks (`4 B` stride) | `full4k-512` holds `4096` ordered keys (`16 KiB`) plus `512`-thread warp-ranking histograms inside `32 KiB`, eliminating L1 re-reads during local scatter. Single-TG sort holds `4096` keys (`16 KiB`) or `2048` key-value pairs (`16 KiB`). |
| GPU L2 / System Level Cache | `6.7 MiB` GPU L2 / `24 MiB` SLC | Waving GPU prefix scan at `2M` elements (`8 MiB` per wave) keeps Pass 1 block reductions hot in SLC for Pass 2, jumping from `157 GB/s` to `184 GB/s` (`80%` of CPU STREAM). |
| P-cluster L2 cache | `16 MiB` per 5-core P-cluster (`32 MiB` combined) | Waving 10-core CPU prefix scan at `512K` elements/core (`20 MiB/wave`) keeps Pass 1 -> Pass 2 inputs resident in L2 (`225–269 GB/s` on `4M–10M` elements). |
| Metal forward progress | No independent inter-threadgroup forward progress guarantee on Apple G16 | Single-pass decoupled look-back (spin-waiting across arbitrary threadgroups) can deadlock on Apple Silicon. Every GPU kernel here uses strictly acyclic multi-kernel synchronization (`hist -> scan_chunks -> scan_global -> scatter`). |
| Metal dispatch floor | `~55–75 us` wall via `MTLSharedEvent` spin-wait | Single-command-buffer encoding, single-TG fast paths, and symmetric `MTLSharedEvent` polling minimize submission overhead. |

---

## Public C11 API and exactness contracts (`include/baremetal/sort.h`)

### Supported types, operations, and descriptor rules

- **Data types (`bm_sort_dtype`)**: `BM_SORT_U32` (`uint32_t`), `BM_SORT_I32` (`int32_t`), `BM_SORT_F32` (`float`).
- **Operations (`bm_sort_op`)**:
  - `BM_SORT_OP_KEYS`: sort keys only (`[batch, n]` -> `[batch, n]`).
  - `BM_SORT_OP_KV`: sort keys together with caller-supplied `uint32_t` payload values (`[batch, n]`).
  - `BM_SORT_OP_ARGSORT`: emit sorted `uint32_t` original indices (`[batch, n]`), with `keys_out` optional (`NULL` for indices-only, matching `MPSGraph argSortWithTensor`).
  - `BM_SORT_OP_SCAN_INC` / `BM_SORT_OP_SCAN_EXC`: inclusive / exclusive prefix sum along each row (`[batch, n]` -> `[batch, n]`).
  - `BM_SORT_OP_TOPK`: exact largest (`descending = 1`) or smallest (`descending = 0`) `k` values and `uint32_t` indices (`1 <= k <= min(n, 256)`, output `[batch, k]`).
- **Execution modes (`bm_sort_mode`)**: `BM_SORT_AUTO`, `BM_SORT_GPU`, `BM_SORT_CPU`, `BM_SORT_HETERO`.
- **Validation**: `bm_sort_desc_check` rejects `NULL`, `batch == 0`, `n == 0`, `n > (1u << 30)`, invalid enum values, `descending` outside `{0, 1}`, invalid Top-K `k` (`k == 0 || k > n || k > 256`), and `batch * n * 4` byte-size overflows.

### Exact key bijections, stability, and arithmetic contracts

- **IEEE-754 `float32` total-order bijection**:
  - Forward (ascending): `u = (bits >> 31) ? ~bits : (bits ^ 0x80000000u)`
  - Inverse: `bits = (u >> 31) ? (u ^ 0x80000000u) : ~u`
  - Descending order flips `u -> ~u` (and inverts `~u` on decode), preserving exact IEEE total order across `-Inf`, finite negatives, `-0.0 < +0.0` (retaining exact sign-bit identity), subnormals, finite positives, and `+Inf`.
- **Signed `int32_t` bijection**: `u = bits ^ 0x80000000u` (inverse identical), handling `INT32_MIN` and `INT32_MAX` without signed overflow.
- **Deterministic stability & Top-K tie-breaking**: equal keys strictly preserve original ascending input order across CPU, GPU, and whole-machine modes; `TOPK` breaks equal-key ties strictly by lowest original index (`idx_a < idx_b`).
- **Prefix scan semantics**: exact wraparound modulo `2^32` for `BM_SORT_U32` and `BM_SORT_I32` (bit-for-bit identical between CPU and GPU); strict IEEE `float32` arithmetic (`MTLMathModeSafe` on GPU) verified against `double` accumulation for `BM_SORT_F32`.
- **In-place, offset, private-buffer, and thread-safety guarantees**:
  - `KEYS`, `KV`, `SCAN_INC`, and `SCAN_EXC` support both out-of-place and in-place (`keys_out == keys_in`, `vals_out == vals_in`) execution.
  - `bm_gpu_sort_encode` accepts arbitrary 4-byte-aligned byte offsets on `MTLStorageModeShared` and `MTLStorageModePrivate` buffers; vectorized `uint4`/`float4` loads and stores are gated by `in_aligned16`, `out_aligned16`, and `row_aligned16` flags so misaligned offsets (`4 B`) and odd row lengths never issue misaligned 16-byte accesses or touch bytes outside the active slice.
  - `bm_gpu_sort_run` strictly rejects `MTLStorageModePrivate` (or `contents == NULL`) with `BM_ERR_ARG` across every active buffer slot on `BM_SORT_CPU` and `BM_SORT_HETERO`, accepts private buffers on `BM_SORT_GPU`, and falls back cleanly to GPU on `BM_SORT_AUTO`.
  - Both `bm_cpu_sort` and `bm_gpu_sort` serialize shared-handle scratch and `MTLSharedEvent` signal+commit under an internal `pthread_mutex_t` (0 races under TSan).

---

## Apple baseline reconnaissance (`vDSP`, `qsort`, and `MPSGraph`)

Before designing kernels, every official Apple sorting, selection, and prefix-scan API on macOS 27.2 was audited directly on M4 Pro:

### Apple `Accelerate` `vDSP` and `qsort` (CPU)

| `N` | `vDSP_vsort` (unsorted) | `vDSP_vsort` (already sorted) | `vDSP_vsorti` | `qsort` | `vDSP_vrsum` (inclusive) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `65,536` | `4.737 ms` (`0.014 Gk/s`) | `0.203 ms` (`23x` faster) | `4.881 ms` | `4.588 ms` | - |
| `1,048,576` | `92.987 ms` (`0.011 Gk/s`) | `2.189 ms` (`42x` faster) | `238.232 ms` | `94.072 ms` | `0.148 ms` (`56.7 GB/s`) |
| `4,194,304` | `397.393 ms` (`0.011 Gk/s`) | `8.832 ms` (`45x` faster) | `1,257.5 ms` | `378.453 ms` | `0.600 ms` (`55.9 GB/s`) |
| `16,777,216` | `1,630.6 ms` (`0.010 Gk/s`) | `33.253 ms` (`49x` faster) | `15,100.7 ms` | `~1,480 ms` | `2.499 ms` (`53.7 GB/s`) |
| `33,554,432` | `3,272.6 ms` (`0.010 Gk/s`) | `65.254 ms` (`50x` faster) | `33,324.5 ms` | `~3,030 ms` | `5.048 ms` (`53.2 GB/s`) |
| `67,108,864` | - | - | - | - | `10.117 ms` (`53.1 GB/s`) |

Two subtle platform behaviors require careful handling in fair head-to-head benchmarks:

1. **`vDSP_vsort` already-sorted fast path**: `vDSP_vsort` sorts in-place and runs `23x–50x` faster if called repeatedly on its own already-sorted output. In `bm vs cpu.sort.f32` and `sort.hetero.f32`, every `vDSP_vsort` and `qsort` call copies fresh unsorted input (`memcpy`) into its working buffer before sorting, matching our out-of-place `bm_cpu_sort_run(in, out)` contract.
2. **`vDSP_vrsum` shifted-zero semantics**: `vDSP_vrsum([10, 20, 30, 40, 50])` writes `[0.0, 20.0, 50.0, 90.0, 140.0]` (`C[0] = 0`, skipping `A[0]`). In `bm vs gpu.scan.f32`, `vDSP_vrsum` receives a pre-padded `N + 1` buffer (`A_pad[0] = 0`, `A_pad[1..N] = in[0..N-1]`) once before timing so `out_pad[1..N]` computes the exact inclusive prefix sum with zero per-call copy overhead.

### Apple `MPSGraph` (GPU)

All four `MPSGraph` primitives (`sortWithTensor`, `argSortWithTensor`, `cumulativeSumWithTensor`, and `topKWithSourceTensor`) were probed across `Level1`, `Level0`, and compiled `MPSGraphExecutable` (`exL1`, `exL0`) with explicit `feedTensors` and `targetTensors` mapping plus symmetric `MTLSharedEvent` `.ev` spin-wait:

- **`sortWithTensor` (FP32 asc)**: strong native GPU radix sort reaching `3.81 Gkeys/s` (`17.63 ms` at `64M`, `8.91 ms` at `32M`, `4.57 ms` at `16M`, `0.682 ms` at `1M`).
- **`argSortWithTensor` (FP32 asc)**: returns `MPSDataTypeInt32` and preserves duplicate stability (`[5,2,5,2,2,1,5,2] -> [5,1,3,4,7,0,2,6]`), but throughput collapses sharply with `N` (`1.25 Gk/s` at `1M`, `1.08 Gk/s` at `4M`, `0.57 Gk/s` at `16M`, `0.52 Gk/s` at `32M` / `64.0 ms`).
- **`cumulativeSumWithTensor` (FP32 inc)**: reaches `145–154 GB/s` ideal (`0.925 ms` at `16M`, `1.797 ms` at `32M`, `3.488 ms` at `64M`); slower than `vDSP_vrsum` at `1M` (`0.208 ms` vs `0.148 ms`) when cold.
- **`topKWithSourceTensor` (FP32 desc)**: passed exact value and index verification across all 11 probed shapes on macOS 27.2, peaking at `1.28–1.45 Gkeys/s` on batched vocabulary shapes (`3.18 ms` on `32x128256x64`) and dropping to `0.56 Gkeys/s` (`30.02 ms`) on `1x16777216x64`.

---

## CPU 10-core NEON architecture and shootout (`src/cpu_sort.c`)

`src/cpu_sort.c` compiles as pure normal-mode C11 + ARM64 NEON (`0` SME2 streaming functions, `0` SVE instructions) and runs on one persistent thread pool (`bm_sme_pool_run_report` + `bm_sme_barrier`) to keep wakeups under `2 us` and avoid thread oversubscription.

### Parallel CPU radix sort shootout (`FP32` ascending, 10 P-cores)

| `N` | 8-bit 4-pass LSD (`pthread`) | MSB-256 + L2 LSD | 3-pass `11-11-10` LSD (`pthread`) | **3-pass `11-11-10` LSD (persistent pool)** |
| ---: | ---: | ---: | ---: | ---: |
| `65,536` | `0.201 ms` (`0.33 Gk/s`) | `0.143 ms` (`0.46 Gk/s`) | `0.129 ms` (`0.51 Gk/s`) | **`0.085 ms` (`0.77 Gk/s`)** |
| `1,048,576` | `1.215 ms` (`0.86 Gk/s`) | `1.075 ms` (`0.98 Gk/s`) | `0.500 ms` (`2.10 Gk/s`) | **`0.430 ms` (`2.44 Gk/s`)** |
| `4,194,304` | `4.468 ms` (`0.94 Gk/s`) | `4.238 ms` (`0.99 Gk/s`) | `1.604 ms` (`2.61 Gk/s`) | **`1.567 ms` (`2.68 Gk/s`)** |
| `16,777,216` | `17.556 ms` (`0.96 Gk/s`) | `16.742 ms` (`1.00 Gk/s`) | `6.451 ms` (`2.60 Gk/s`) | **`6.516 ms` (`2.57 Gk/s`)** |
| `33,554,432` | `35.053 ms` (`0.96 Gk/s`) | `31.196 ms` (`1.08 Gk/s`) | `13.834 ms` (`2.43 Gk/s`) | **`13.932 ms` (`2.41 Gk/s`)** |

Why 3-pass `11-11-10` beats both 8-bit 4-pass and MSB-256+L2 by `2.4x–2.8x`:

- **One fewer full DRAM pass**: `11 + 11 + 10 = 32` bits cuts total global read+write passes from 4 to 3 while each `2048`-entry (`8 KiB`) per-thread histogram stays cleanly inside each M4 P-core's `128 KiB` L1D cache.
- **No FP32 exponent skew bottleneck**: MSB-256 partitioning skews heavily on normal/uniform floats because the IEEE-754 exponent clusters into a handful of top-byte values, stranding threads on oversized buckets; 3-pass LSD is completely distribution-invariant.
- **Production tiering**:
  - `n <= 64`: exact stable insertion sort (zero scratch).
  - `65 <= n <= 8192`: single-thread 4-pass 8-bit LSD with a fused 1-pass 4-byte histogram (`1 KiB` stack table).
  - `8192 < n < 65536` (or per-row batched): 3-pass `11-11-10` LSD with fused 1-pass 3-level histogram (`20 KiB`).
  - `n >= 65536` 1D: 10-core persistent-pool 3-pass `11-11-10` LSD (`2.45–2.68 Gkeys/s`, `9.98` active P-core scaling on `32M`).
  - Hidden helper `bm_cpu_sort_msb24_buckets`: per-bucket 10-core parallel (4-core below `262,144`, sequential below `65,536`) 2-pass `12+12`-bit LSD sorter for the lower 24 bits of pre-partitioned MSB-256 buckets in 1D whole-machine hetero mode.

### L2-waved NEON prefix scan and NEON Top-K

- **Prefix scan**: each wave processes `512K` elements per core (`5M` elements = `20 MiB/wave < 32 MiB` combined P-cluster L2). Pass 1 scans `in` directly into `out` locally per core with 4-wide NEON (`vaddq_u32` / `vaddq_f32`) while recording each core's local total; after a `bm_sme_barrier`, each core computes its prefix offset `wave_off + sum_{t < tid} sums[t]` and Pass 2 adds that scalar offset in-place to L2-hot `out`, followed by thread 0 advancing `wave_off` between two barrier fences. Reaches **`225.6 GB/s`** on `10M` FP32 and **`268.7 GB/s`** on `11x400009` INT32.
- **Top-K**: each worker maintains a `K`-element threshold-rejecting max-heap on `(ord_key, orig_idx)` (breaking ties by lowest index). A vectorized NEON `vminvq_u32(vld1q_u32(...))` fast-skip checks 4 ordered keys per cycle against the current heap threshold, bypassing scalar heap work on `>99.9%` of elements (`20 us` on `1x151936x17`, `130 us` = **`170.4 GB/s`** on `1x5555555x256`).

---

## Metal GPU deadlock-free architecture and shootouts (`src/gpu_sort.m`)

### 1. Deadlock-free 8-bit multi-block radix sort

Every radix pass executes four strictly acyclic dispatches with zero cross-threadgroup spin-waits:

1. **Coalesced tile-major histogram (`sort_hist_4k` / `sort_hist_8k`)**: each threadgroup loads `4096` or `8192` keys via `uint4` (when 16-byte aligned), accumulates a `256`-bin threadgroup histogram, and writes a **100% coalesced** tile-major row `tile_hists[tid * 256 + digit]`. Switching from digit-major (`th[digit * num_tiles + tid]`, which caused 1 GiB/pass write amplification at `64M`) to tile-major cut `64M` sort time from `19.66 ms` to `17.09 ms`.
2. **Chunked prefix scan (`sort_scan_chunks`)**: 64 threadgroups scan contiguous chunks of `tiles_per_chunk` tile rows in parallel across all 256 digits.
3. **Global prefix scan (`sort_scan_global`)**: a single 256-thread threadgroup scans `num_chunks` per digit, computes the 256-entry global digit prefix (`simd_prefix_exclusive_sum`), and optionally emits `boff[0..256]` for 1D MSB-256 hetero partitioning.
4. **Warp-ranked TG local sort + coalesced global scatter (`sort_scatter_8k_keys` / `sort_scatter_4k_keys` / `sort_scatter_4k_kv`)**: threads compute exact stable per-warp digit ranks via `simd_ballot` (`popcount(ballot & low_mask)` across 8 bit-planes, zero atomics!), locally sort all keys into threadgroup memory by digit so global DRAM writes stream in contiguous per-digit runs, and apply the inverse key bijection on the final pass.

#### GPU radix sort shootout (`FP32` ascending)

| Candidate | `1M` | `4M` | `16M` | `32M` | `64M` | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4-bit (`RADIX=16`, 8 passes) | `0.64 ms` | `1.97 ms` | `7.59 ms` | `15.39 ms` | `30.90 ms` (`2.17 Gk/s`) | 2x passes saturate DRAM |
| 8-bit digit-major (`8b-2k-b1`) | `1.36 ms` | `1.73 ms` | `4.62 ms` | `9.65 ms` | `19.66 ms` (`3.41 Gk/s`) | Strided histogram writes |
| 8-bit tile-major `tm-4k` (256T) | `0.84 ms` | `1.41 ms` | `4.49 ms` | `8.97 ms` | `18.07 ms` (`3.71 Gk/s`) | 2x sub-tiled scatter |
| 8-bit tile-major `tm-8k` (256T) | **`0.53 ms`** | **`1.33 ms`** | `4.63 ms` | `9.33 ms` | `18.67 ms` (`3.60 Gk/s`) | **Selected for KEYS `n <= 4M`** |
| 8-bit L1-reread `full6k-256` | `0.76 ms` | `2.38 ms` | `7.16 ms` | `14.26 ms` | `28.50 ms` (`2.35 Gk/s`) | L1 thrash during scatter |
| 8-bit pipelined `pipe4k-512` | `1.24 ms` | `2.30 ms` | `5.73 ms` | `9.40 ms` | `17.24 ms` (`3.89 Gk/s`) | Extra register pressure |
| **8-bit `full4k-512` (512T, 16 KiB smem)** | `1.22 ms` | `1.57 ms` | **`4.28 ms`** | **`8.47 ms`** | **`17.09 ms` (`3.93 Gk/s`)** | **Selected for `n > 4M` & KV/ARGSORT** |

Single-pass phase breakdown of `full4k-512` at `64M` keys (`16.99 ms` total across 4 passes):

- `sort_hist_4k`: **`1.080 ms`** (`248.5 GB/s` — 100% of GPU DRAM read ceiling)
- `sort_scan_chunks` + `sort_scan_global`: **`0.103 ms`** (`2.4%` of pass time)
- `sort_scatter_4k_keys`: **`3.064 ms`** (`175.2 GB/s` combined read + scattered write)

Small rows (`n <= 4096` KEYS, `n <= 2048` KV/ARGSORT) bypass multi-block scratch completely via 1-dispatch single-threadgroup 4-pass 8-bit radix sort (`sort_single_tg_keys` / `sort_single_tg_kv`).

### 2. SLC-waved coalesced GPU prefix scan

For `n <= 4096`, `scan_single_{u32,f32}` completes in one single-TG dispatch. For `n > 4096`, waving the 2-pass reduce-then-scan in `2M`-element (`8 MiB`) waves keeps Pass 1 inputs warm in the `24 MiB` SLC for Pass 2, eliminating the third DRAM pass while carrying a single 4-byte scalar prefix across waves:

| `N` (`FP32` inc) | Un-waved 2-pass (`4k/512`) | Wave `1.0M` (`4 MiB`) | **Wave `2.0M` (`8 MiB`, shipped)** | Wave `4.0M` (`16 MiB`) |
| ---: | ---: | ---: | ---: | ---: |
| `4,194,304` | `0.240 ms` (`139.9 GB/s`) | `0.257 ms` (`130.4 GB/s`) | **`0.234 ms` (`143.1 GB/s`)** | `0.240 ms` |
| `16,777,216` | `0.883 ms` (`151.9 GB/s`) | `0.840 ms` (`159.8 GB/s`) | **`0.769 ms` (`174.5 GB/s`)** | `0.843 ms` (`159.3 GB/s`) |
| `33,554,432` | `1.894 ms` (`141.7 GB/s`) | `1.635 ms` (`164.2 GB/s`) | **`1.463 ms` (`183.5 GB/s`)** | `1.644 ms` (`163.3 GB/s`) |
| `67,108,864` | `3.380 ms` (`158.8 GB/s`) | `4.552 ms` (`117.9 GB/s`) | **`2.912 ms` (`184.4 GB/s`)** | `3.223 ms` (`166.6 GB/s`) |

### 3. Two-stage atomic-compaction threshold-rejecting bitonic Top-K

- **Split-N stage 1 (`topk_stage1`) + merge stage 2 (`topk_stage2`)**: each 256-thread TG maintains a sorted `P`-element (`P = next_pow2(K)`, `<= 256`) Top-K buffer `(tk[P], ti[P])` initialized to the collision-free sentinel `(0xFFFFFFFFu, 0xFFFFFFFFu)` (guaranteed impossible for real indices since `n <= 1 << 30`).
- **Fast-skip compaction**: threads scan `uint4` chunks against the shared threshold `g_th_k = tk[K - 1]` (published after an explicit `threadgroup_barrier` so all `K <= 256` values are visible before thread 0 reads `tk[K - 1]`). Qualifying elements atomically compact into a `P`-entry (`<= 256`) threadgroup staging buffer (`ck`, `ci`) and trigger a bitonic merge only when the staging buffer fills or at chunk end — slashing `32x128256x64` from `1.007 ms` (naive `uint4` merge) down to **`0.266 ms`** (`1x16777216x64`: `1.351 ms -> 0.473 ms`).
- **`K == 1` fast path**: single-pass `simd_min` reduction with lowest-index tie-breaking (`0.087 ms` on `1x128256x1`).

---

## Whole-machine concurrent scheduler (`BM_SORT_HETERO`)

`BM_SORT_HETERO` drives the 20-core Metal GPU and all 10 P-cores concurrently over unified `MTLStorageModeShared` buffers with zero copies:

### 1. Batched workloads (`batch >= 2`: batched sort and batched Top-K)

Partitions batch rows `[0, gb)` on the Metal GPU and `[gb, batch)` on all 10 P-cores via `bm_cpu_sort_run_range`. For the first 3 calls, Metal's hardware `GPUStartTime`/`GPUEndTime` timestamps calibrate per-row GPU cost (`c_gpu_ns`) independently of CPU wall time (`c_cpu_ns`), solving `f_tgt = (c_cpu * B - t_launch) / ((c_gpu + c_cpu) * B)`. Subsequent calls switch to `MTLSharedEvent` spin-wait with discrete integer hysteresis (`+/- 1` row only beyond deadband).

- On `64x1048576` FP32 sort: **`12.50 ms` (`5.37 Gkeys/s`, `1.473x` vs Apple `MPSGraph`)**.
- On `32x128256x64` Top-K: **`0.149 ms` (`22.69x` vs Apple, `1.89x` faster than standalone GPU `0.281 ms`)**.
- On `64x131072x64` Top-K: **`0.175 ms` (`56.79x` vs Apple, `192.3 GB/s` = `84.0%` of CPU STREAM)**.

### 2. Large 1D sort (`batch == 1, n >= 4M`: zero-merge MSB-256 partition)

An initial 2-way pivot-partition prototype added an extra `12N` B pass without reducing GPU's 4 passes and lost to standalone GPU (`9.51 ms` vs `8.47 ms` at `32M`). Replacing it with **MSB-256 byte-3 GPU partitioning** unlocks genuine whole-machine 1D speedup:

1. **Pass 0 (GPU, 1 pass)**: `encode_one_radix_pass(..., shift = 24)` stably partitions all `N` keys by their top ordered byte into `het_part_k` (and `het_part_v` for KV/ArgSort) while emitting exact bucket offsets `boff[0..256]`.
2. **Concurrent Pass 1 (GPU + 10-Core CPU, ZERO merge pass!)**: choosing `split_b` closest to `gpu_frac * N` divides the 256 disjoint final output ranges:
   - **GPU** sorts buckets `[0, split_b)` using only **3** passes (`shift = 0, 8, 16`) — small buckets (`<= 4096` keys) run in a single fused `sort_msb24_small` dispatch, and medium buckets fit SLC-hot!
   - **10-Core CPU** concurrently sorts buckets `[split_b, 256)` directly into final output `[boff[split_b], N)` using only **2** passes (`12 + 12` bits) via `bm_cpu_sort_msb24_buckets`!
3. **Skew guard**: if any single top-byte bucket exceeds `85%` of `N` (e.g., all keys in `[1.0, 2.0)`), `split_b` falls back cleanly to `256` (GPU 3-pass) without regressing.

Result on `16M` and `32M` 1D FP32 sort: **`4.53 Gkeys/s`** (`3.707 ms` at `16M` = `1.289x` vs Apple; `7.400 ms` at `32M` = `1.230x` vs Apple, beating standalone GPU `8.645 ms` by `1.17x`!).

---

## Head-to-head results (`--reps 12 --sweeps 5 --cold`)

Every single row verifies **100% of output elements** on both sides against an independent reference (`30/30` rows `pass`; **30/30 wins hot and 30/30 wins cold**).

### 1. `cpu.sort.f32` (`bm_cpu_sort` 10-core NEON vs fastest of `vDSP_vsort` and `qsort`, fresh unsorted input every call)

| Size | Winning Apple base | Base hot (`ms`) | Ours hot (`ms`) | Hot ratio | Sweep ratios | Base cold (`ms`) | Ours cold (`ms`) | Cold ratio | Ours rate |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `65536` | `qsort,vDSP_vsort` | `3.805` | **`0.111`** | **`34.286x`** | `31.990-43.156` | `3.759` | **`0.127`** | **`29.717x`** | `0.59 Gk/s` |
| `1048576` | `vDSP_vsort` | `77.518` | **`0.420`** | **`184.393x`** | `183.089-193.303` | `77.724` | **`0.502`** | **`154.970x`** | `2.49 Gk/s` |
| `4194304` | `vDSP_vsort,qsort` | `341.654` | **`1.573`** | **`217.149x`** | `214.504-224.092` | `340.109` | **`1.600`** | **`212.557x`** | `2.67 Gk/s` |
| `16777216` | `qsort,vDSP_vsort` | `1486.103` | **`6.614`** | **`224.692x`** | `222.160-233.141` | `1484.241` | **`6.669`** | **`222.547x`** | `2.54 Gk/s` |
| `33554432` | `qsort,vDSP_vsort` | `3033.118` | **`13.700`** | **`221.387x`** | `218.085-235.871` | `3035.799` | **`13.890`** | **`218.565x`** | `2.45 Gk/s` |

*(Note: `33554432` pools all 60 hot and 60 cold timed samples across 5 sweeps run in two bounded lock holds of 3 + 2 sweeps.)*

### 2. `gpu.sort.f32` (`bm_gpu_sort` KEYS vs fastest `MPSGraph sortWithTensor` `L1/L0/exL1/exL0` + `.ev`)

| Size | Winning Apple base | Base hot (`ms`) | Ours hot (`ms`) | Hot ratio | Sweep ratios | Base cold (`ms`) | Ours cold (`ms`) | Cold ratio | Ours rate |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `1048576` | `mpsg.exL0.ev,L1.ev,exL1.ev` | `0.483` | **`0.375`** | **`1.288x`** | `1.267-1.292` | `0.479` | **`0.387`** | **`1.236x`** | `2.80 Gk/s` |
| `4194304` | `mpsg.exL0.ev,exL1.ev,L0.ev` | `1.298` | **`1.133`** | **`1.145x`** | `1.129-1.153` | `1.291` | **`1.145`** | **`1.127x`** | `3.70 Gk/s` |
| `16777216` | `mpsg.exL0.ev,exL1.ev,L0.ev` | `4.638` | **`4.284`** | **`1.083x`** | `1.082-1.087` | `4.635` | **`4.301`** | **`1.078x`** | `3.92 Gk/s` |
| `33554432` | `mpsg.exL1.ev,L0.ev,exL0.ev` | `9.071` | **`8.645`** | **`1.049x`** | `1.048-1.054` | `9.072` | **`8.659`** | **`1.048x`** | `3.88 Gk/s` |
| `67108864` | `mpsg.L0,exL0.ev,L0.ev,L1.ev` | `17.950` | **`17.435`** | **`1.030x`** | `1.027-1.046` | `17.952` | **`17.449`** | **`1.029x`** | `3.85 Gk/s` |

### 3. `gpu.argsort.f32` (`bm_gpu_sort` ARGSORT indices-only vs fastest `MPSGraph argSortWithTensor` + `.ev`)

| Size | Winning Apple base | Base hot (`ms`) | Ours hot (`ms`) | Hot ratio | Sweep ratios | Base cold (`ms`) | Ours cold (`ms`) | Cold ratio | Ours rate |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `1048576` | `mpsg.L0.ev,exL1.ev` | `0.841` | **`0.447`** | **`1.883x`** | `1.868-1.898` | `0.834` | **`0.459`** | **`1.818x`** | `2.35 Gk/s` |
| `4194304` | `mpsg.L0,exL0.ev,L1.ev` | `4.392` | **`1.768`** | **`2.484x`** | `2.467-2.534` | `4.355` | **`1.779`** | **`2.448x`** | `2.37 Gk/s` |
| `16777216` | `mpsg.exL1.ev,L1,L1.ev,L0.ev` | `30.904` | **`7.050`** | **`4.384x`** | `4.321-4.405` | `30.909` | **`7.055`** | **`4.381x`** | `2.38 Gk/s` |
| `33554432` | `mpsg.exL0.ev,L1.ev,L0,exL1` | `65.805` | **`14.106`** | **`4.665x`** | `4.618-4.675` | `65.712` | **`14.127`** | **`4.652x`** | `2.38 Gk/s` |

### 4. `gpu.scan.f32` (`bm_gpu_sort` SCAN_INC vs fastest of `MPSGraph cumulativeSum` + `.ev` and `vDSP_vrsum`)

| Size | Winning Apple base | Base hot (`ms`) | Ours hot (`ms`) | Hot ratio | Sweep ratios | Base cold (`ms`) | Ours cold (`ms`) | Cold ratio | Ours ideal `GB/s` (`%` of `229`) |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `1048576` | `mpsg.L1.ev,exL0.ev` | `0.120` | **`0.110`** | **`1.099x`** | `1.059-1.296` | `0.117` | **`0.103`** | **`1.132x`** | `76.5 GB/s` (`33.4%`) |
| `4194304` | `mpsg.exL0.ev,L0.ev,exL1.ev` | `0.289` | **`0.233`** | **`1.243x`** | `1.119-1.298` | `0.286` | **`0.248`** | **`1.155x`** | `144.1 GB/s` (`62.9%`) |
| `16777216` | `mpsg.L1.ev,L0,exL0.ev` | `0.971` | **`0.790`** | **`1.229x`** | `1.205-1.334` | `0.952` | **`0.793`** | **`1.200x`** | `169.8 GB/s` (`74.2%`) |
| `33554432` | `mpsg.L0.ev,exL1.ev` | `1.824` | **`1.502`** | **`1.215x`** | `1.211-1.278` | `1.833` | **`1.521`** | **`1.205x`** | `178.8 GB/s` (`78.1%`) |
| `67108864` | `mpsg.exL0.ev,L0.ev,exL1.ev` | `3.534` | **`2.952`** | **`1.197x`** | `1.194-1.200` | `3.529` | **`2.954`** | **`1.194x`** | **`181.9 GB/s` (`79.4%`)** |

### 5. `gpu.topk.f32` (`bm_gpu_sort` TOPK desc vs fastest passing `MPSGraph topKWithSourceTensor` + `.ev`)

| Shape (`BxNxK`) | Winning Apple base | Base hot (`ms`) | Ours hot (`ms`) | Hot ratio | Sweep ratios | Base cold (`ms`) | Ours cold (`ms`) | Cold ratio | Ours ideal `GB/s` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `1x128256x64` | `mpsg.L1.ev,L0.ev` | `0.307` | **`0.134`** | **`2.296x`** | `2.280-2.345` | `0.299` | **`0.128`** | **`2.344x`** | `3.8 GB/s` |
| `8x128256x64` | `mpsg.L0.ev,exL0.ev,L1.ev` | `0.826` | **`0.203`** | **`4.071x`** | `4.038-4.125` | `0.825` | **`0.220`** | **`3.746x`** | `20.2 GB/s` |
| `32x128256x64` | `mpsg.exL1.ev,L0.ev` | `3.386` | **`0.281`** | **`12.070x`** | `11.952-12.681` | `3.372` | **`0.292`** | **`11.540x`** | `58.6 GB/s` |
| `64x65536x32` | `mpsg.L0.ev,L1.ev` | `3.063` | **`0.246`** | **`12.463x`** | `12.217-12.814` | `3.057` | **`0.259`** | **`11.817x`** | `68.3 GB/s` |
| `1x16777216x64` | `mpsg.L1,exL1,exL1.ev` | `30.948` | **`0.491`** | **`63.008x`** | `62.689-63.766` | `30.920` | **`0.501`** | **`61.696x`** | **`136.6 GB/s`** |
| `16x131072x128` | `mpsg.L0.ev,exL1.ev,L1.ev` | `1.552` | **`0.268`** | **`5.795x`** | `5.747-5.903` | `1.544` | **`0.283`** | **`5.460x`** | `31.4 GB/s` |

### 6. `sort.hetero.f32` (`bm_gpu_sort` `BM_SORT_HETERO` whole-machine vs fastest single-device Apple baseline)

| Shape | Winning Apple base | Base hot (`ms`) | Ours hot (`ms`) | Hot ratio | Sweep ratios | Base cold (`ms`) | Ours cold (`ms`) | Cold ratio | Ours throughput |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `16777216` (1D sort) | `mpsg.exL0,exL1,exL0.ev` | `4.779` | **`3.707`** | **`1.289x`** | `1.250-1.302` | `4.770` | **`3.694`** | **`1.291x`** | **`4.53 Gk/s`** |
| `33554432` (1D sort) | `mpsg.exL0,L1.ev,exL1.ev` | `9.101` | **`7.400`** | **`1.230x`** | `1.227-1.248` | `9.074` | **`7.382`** | **`1.229x`** | **`4.53 Gk/s`** |
| `64x1048576` (batch sort) | `mpsg.L1,exL1,L0.ev` | `18.420` | **`12.504`** | **`1.473x`** | `1.469-1.523` | `18.397` | **`12.533`** | **`1.468x`** | **`5.37 Gk/s`** |
| `32x128256x64` (Top-K) | `mpsg.L1.ev,L0.ev` | `3.372` | **`0.149`** | **`22.691x`** | `20.950-23.471` | `3.353` | **`0.164`** | **`20.447x`** | **`110.6 GB/s`** |
| `64x131072x64` (Top-K) | `mpsg.L1.ev` | `9.916` | **`0.175`** | **`56.792x`** | `55.740-57.901` | `9.900` | **`0.226`** | **`43.764x`** | **`192.3 GB/s` (`84.0%`)** |

---

## Generalization survey (`seed=88`, 20 diverse shapes across all 6 ops and 3 dtypes)

All 20 non-power-of-two shapes across `U32`, `I32`, `F32`, ascending/descending, and `K = 17..256` passed **20/20** exact parity across `BM_SORT_CPU`, `BM_SORT_GPU`, `BM_SORT_HETERO`, and `BM_SORT_AUTO`:

| # | Op | Dtype | Dir | Shape | CPU (`ms`) | GPU (`ms`) | Hetero (`ms`) | Auto (`ms`) | Best rate | Parity |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `KEYS` | `U32` | desc | `1234567` | **`0.445`** | `0.913` | `0.535` | `0.525` | `2.77 Gk/s` | `PASS` |
| 2 | `KEYS` | `I32` | desc | `3333333` | `1.449` | `1.204` | `1.108` | **`1.048`** | `3.18 Gk/s` | `PASS` |
| 3 | `KEYS` | `F32` | desc | `10000007` | `3.596` | `2.564` | `2.425` | **`2.377`** | `4.21 Gk/s` | `PASS` |
| 4 | `KEYS` | `F32` | asc | `19x250003` | **`1.327`** | `2.747` | `1.891` | `2.029` | `3.58 Gk/s` | `PASS` |
| 5 | `KV` | `U32` | desc | `2000003` | `1.072` | `1.211` | **`0.880`** | `0.885` | `2.27 Gk/s` | `PASS` |
| 6 | `KV` | `I32` | desc | `13x131071` | **`1.114`** | `1.434` | `1.121` | `1.437` | `1.53 Gk/s` | `PASS` |
| 7 | `KV` | `F32` | asc | `8000009` | `4.917` | `3.684` | **`3.361`** | `3.685` | `2.38 Gk/s` | `PASS` |
| 8 | `ARGSORT` | `U32` | desc | `1500001` | `0.789` | `0.630` | **`0.625`** | **`0.625`** | `2.40 Gk/s` | `PASS` |
| 9 | `ARGSORT` | `I32` | desc | `7x300007` | `2.349` | `1.122` | **`0.807`** | `0.811` | `2.60 Gk/s` | `PASS` |
| 10 | `ARGSORT` | `F32` | asc | `6500003` | `3.534` | `2.822` | **`2.670`** | `2.837` | `2.43 Gk/s` | `PASS` |
| 11 | `SCAN_INC` | `U32` | - | `5000003` | `0.585` | `0.303` | `0.298` | **`0.284`** | `140.8 GB/s` | `PASS` |
| 12 | `SCAN_INC` | `F32` | - | `12345679` | `0.857` | `0.977` | **`0.617`** | `0.637` | `160.1 GB/s` | `PASS` |
| 13 | `SCAN_EXC` | `I32` | - | `11x400009` | **`0.131`** | `0.422` | `0.177` | `0.192` | **`268.7 GB/s`** | `PASS` |
| 14 | `SCAN_EXC` | `F32` | - | `9999991` | **`0.355`** | `0.555` | `0.552` | `0.549` | **`225.6 GB/s`** | `PASS` |
| 15 | `TOPK` | `F32` | desc | `1x151936x17` | **`0.020`** | `0.268` | `0.268` | `0.269` | `31.0 GB/s` | `PASS` |
| 16 | `TOPK` | `U32` | desc | `9x100003x40` | **`0.025`** | `0.534` | `0.293` | `0.536` | `146.0 GB/s` | `PASS` |
| 17 | `TOPK` | `I32` | desc | `23x65537x200` | **`0.131`** | `0.998` | `0.216` | `0.376` | `46.1 GB/s` | `PASS` |
| 18 | `TOPK` | `F32` | desc | `37x128256x128` | **`0.179`** | `0.516` | `0.226` | `0.235` | `106.2 GB/s` | `PASS` |
| 19 | `TOPK` | `F32` | asc | `1x5555555x256` | **`0.130`** | `0.779` | `0.778` | `0.693` | **`170.4 GB/s`** | `PASS` |
| 20 | `KEYS` | `U32` | desc | `48x524289` | `6.325` | `9.377` | `4.730` | **`4.055`** | **`6.20 Gk/s`** | `PASS` |

---

## Sustained 30-second thermal holds (`IOReport` clocks and power)

### 1. Pure GPU hold: `gpu.sort.f32 33554432` (`BM_SORT_GPU`, `3,470` calls / `116.4B` keys sorted in `30.06 s`)

| Window | Calls | Median (`ms`) | `p95` (`ms`) | Sustained `Gkeys/s` | GPU clock (`MHz`) | GPU power (`W`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0–5s` | `580` | `8.603` | `8.666` | `3.891` | `1574.4` | `22.40` |
| `5–10s` | `580` | `8.613` | `8.686` | `3.892` | `1577.6` | `22.55` |
| `10–15s` | `578` | `8.644` | `8.735` | `3.876` | `1577.6` | `22.65` |
| `15–20s` | `578` | `8.654` | `8.715` | `3.874` | `1577.6` | `22.77` |
| `20–25s` | `577` | `8.663` | `8.731` | `3.869` | `1577.5` | `22.90` |
| `25–30s` | `577` | `8.670` | `8.734` | `3.867` | `1577.5` | `23.03` |
| **30s total** | **`3,470`** | - | - | **`3.873`** (**`99.4%` retention**) | **`1575.8`** | **`22.69`** |

Pure GPU sorting pins M4 Pro at its `1578 MHz` P15 ceiling for the entire 30-second run with virtually zero thermal droop (`0.6%`).

### 2. Whole-machine hold: `sort.hetero.f32 64x1048576` (`BM_SORT_HETERO`, `2,214` calls / `148.6B` keys sorted in `30.07 s`)

| Window | Calls | Median (`ms`) | `p95` (`ms`) | Sustained `Gkeys/s` | GPU clock (`MHz`) | GPU power (`W`) | P-cluster busy (`PCPU`, `PCPU1`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `0–5s` | `393` | `12.680` | `13.144` | `5.264` | `1569.0` | `13.91` | `0.703`, `0.603` (partial stall) |
| `5–10s` | `379` | `13.233` | `13.531` | `5.074` | `1543.7` | `12.11` | `0.929`, `0.931` |
| `10–15s` | `368` | `13.593` | `13.909` | `4.938` | `1515.1` | `11.03` | `0.942`, `0.938` |
| `15–20s` | `361` | `13.872` | `14.206` | `4.839` | `1485.2` | `10.95` | `0.953`, `0.936` |
| `20–25s` | `359` | `13.921` | `14.512` | `4.818` | `1476.7` | `10.92` | `0.980`, `0.963` |
| `25–30s` | `354` | `14.135` | `14.648` | `4.750` | `1456.6` | `10.81` | `0.957`, `0.987` |
| **30s total** | **`2,214`** | - | - | **`4.940`** (**`90.2%` retention**) | **`1506.0`** | **`11.61`** | **`93–99%`** |

With all 10 P-cores and all 20 GPU cores saturated simultaneously, the M4 Pro shared SoC power envelope trims GPU frequency smoothly from `1569 MHz` to `1457 MHz` (`11.61 W` GPU power), still sustaining **`4.940 Gkeys/s`** (`+33%` above Apple `MPSGraph`'s `3.72 Gkeys/s` peak even in the `25–30s` window).

---

## Verification and safety summary

- **Zero Apple compute linkage**: `otool -L build/libbaremetal.dylib` links strictly `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libSystem.B`, and `libobjc`.
- **Zero SVE outside streaming mode**: `tests/check_streaming.sh` reports `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `tests/test_sort`.
- **Sanitizers and concurrency**: `test_sort` and `sort_hw` compile with `0` warnings under `-Wall -Wextra -Werror` and pass cleanly across Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`), and TSan (`-DBM_SANITIZE=thread`, `TSAN_OPTIONS=halt_on_error=1`, `0` races across 4-thread CPU and 4-caller GPU/CPU/HETERO/AUTO shared-handle stress).
- **Fault injection**: all `12/12` `--corrupt ours` and `--corrupt base` probes across the 6 `bm vs` sort cases exit `1` with `check=FAIL`.
