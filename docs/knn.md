# Baremetal Fused Dense Vector Similarity Search (`bm_cpu_knn` and `bm_gpu_knn`)

Zero-materialization exact dense `Top-K` vector similarity search (`KNN`) across Inner Product (`BM_KNN_IP`), Cosine Similarity (`BM_KNN_COSINE`), and Squared Euclidean Distance (`BM_KNN_L2`) in `FP32` (`BM_KNN_F32`) and `FP16` (`BM_KNN_F16`) for multi-threaded ARM64 NEON + dual-SME2 CPU, Metal GPU, and whole-machine concurrent GPU + CPU execution over unified memory, with **strict float32 accumulation (`bound=acc_f32`)**, **`MTLMathModeSafe`**, and **zero Apple compute frameworks linked into `libbaremetal.dylib`**:

- **`bm_cpu_knn` (`src/cpu_knn.c`)**: combines a **`245–249 GB/s`** 10-core normal-mode NEON direct-L2 streaming path for low-latency single/small-batch queries (`M = 1..4`) with a **3-stage lock-free continuous-streaming dual-SME2 `FMOPA` + cluster-local normal-mode NEON Top-K pipeline** (`0` mid-search `smstart`/`smstop` transitions, `<= 3.44 TFLOPS` FP32 L2 and `<= 3.17 TFLOPS` FP16 L2) that never allocates or writes an `[M, N]` score matrix to DRAM.
- **`bm_gpu_knn` (`src/gpu_knn.m`)**: compiles function-constant-specialized Metal compute pipelines (`MTLMathModeSafe`) into a per-device cached `MTLLibrary`, fusing `half8`/`float4` barrier-free `M = 1..4` streaming (`241–247 GB/s` on `1x262144x1536` FP16) and register-lean (`<= 64` regs/thread) named-scalar `simdgroup_matrix` (`16x64` and `64x64`) matrix products directly into `O(log K)` per-row binary-heap Top-K reductions (`<= 7.14 TFLOPS` FP16, `<= 5.59 TFLOPS` FP32 L2), writing only tiny `[M, P, K]` partials (`< 16 MiB` even at `M = 1024, N = 1M`), plus whole-machine **`BM_KNN_HETERO`** splitting `[0, N)` concurrently across the 20-core G16 GPU and dual-SME2 CPU to reach **`10.45–10.64 TFLOPS`** peak (`9.76 TFLOPS` 30-second mean).

All measurements below were collected on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, dual SME2, 20-core G16 GPU, 24 GiB unified memory, macOS 27.2 / build `26B123`).

---

## Hardware ceilings and platform realities

| Resource | Apple M4 Pro (`Mac16,7`) measurement | Architectural impact on fused KNN |
| --- | --- | --- |
| Unified DRAM bandwidth | `273 GB/s` nominal (`~229 GB/s` CPU STREAM, `~249 GB/s` 10-core NEON read, `~247 GB/s` GPU read) | `M = 1` search (`1x262144x1536` FP16 = `805 MB` DB) is strictly DRAM-bandwidth bound (`~3.26 ms` floor). Unfused Apple paths that materialize `[M, N]` FP32 scores pay `2 * 4 * M * N` extra DRAM bytes (`1 GiB` per search at `512x524288`). |
| Dual SME2 engines | `1.98 TFLOPS` per engine (`3.97 TFLOPS` combined continuous `FMOPA` FP32/FP16->FP32) | Keeping both SME2 engines on opposite 5-core P-clusters in one continuous streaming session (`1` `smstart`, `1` `smstop`) while offloading `B`-packing and NEON Top-K scanning to normal-mode threads sustains `3.2–3.44 TFLOPS` end-to-end. |
| P-cluster L1D / L2 caches | `128 KiB` 8-way L1D (`16 KiB/way`), `16 MiB` L2 per 5-core P-cluster | Power-of-two score tile strides (`512` = `2 KiB`, `1024` = `4 KiB`) alias across 32-row ZA drains in L1D. Odd-128 B stride `KNN_S_LD(cols) = (((cols+31)&~31)|32)` eliminates L1D conflict stalls (`+11%` FP16 throughput). |
| 20-core G16 Metal GPU | `~7.2 TFLOPS` FP16->FP32 `simdgroup_matrix`, `~5.6 TFLOPS` FP32 `simdgroup_matrix`, `32 KiB` TG memory (32 banks) | Exceeding `64` registers/thread halves G16 occupancy (`5.50 -> 7.14 TFLOPS` gap). Bank-conflict-free `33u`/`17u` score staging strides and `O(log K)` binary heaps keep the fused epilogue invisible behind `simdgroup_matrix` MACs. |
| Unified memory (`MTLStorageModeShared`) | Zero-copy coherence between G16 GPU and dual-SME2 CPU | `BM_KNN_HETERO` reads the exact same `db_buf` from GPU `[0, split_n)` and CPU `[split_n, N)` simultaneously with zero DB duplication, then merges two `[M, K]` sorted lists in `< 10 us` (`10.45–10.64 TFLOPS` peak). |

---

## Public C11 API and exactness contracts (`include/baremetal/knn.h`)

### Supported types, metrics, and descriptor rules

- **Metrics (`bm_knn_metric`)**:
  - `BM_KNN_IP = 0`: inner product $\text{score}(q, d) = \sum_{t=0}^{D-1} q_t d_t$ (largest-$K$ wins).
  - `BM_KNN_COSINE = 1`: cosine similarity $\text{score}(q, d) = \frac{q \cdot d}{\|q\|_2 \|d\|_2}$ with precomputed inverse DB norms (largest-$K$ wins; any zero-norm query or DB vector produces exact `+0.0f`, never `NaN`).
  - `BM_KNN_L2 = 2`: squared Euclidean distance $\text{dist}(q, d) = \sum_{t=0}^{D-1} (q_t - d_t)^2$ (smallest-$K$ wins; always $\ge +0.0f$, never `-0.0f` or negative).
- **Data types (`bm_knn_dtype`)**: `BM_KNN_F32 = 0` (`float`), `BM_KNN_F16 = 1` (IEEE binary16 stored as `uint16_t` / `half`). All internal dot products, norms, distances, and output scores are strictly **`float32` (`bound=acc_f32`)**.
- **Execution modes (`bm_knn_mode`)**: `BM_KNN_AUTO`, `BM_KNN_GPU`, `BM_KNN_CPU`, `BM_KNN_HETERO`.
- **Descriptor validation (`bm_knn_desc_check`)**: rejects `NULL`, `dim == 0`, `db_count == 0`, `topk == 0`, `topk > BM_KNN_MAX_TOPK` (`128`), `topk > db_count`, invalid enums, and `db_count * dim * elem_bytes` overflows. `bm_cpu_knn_create` rejects `threads > BM_SME_MAX_THREADS` with `BM_ERR_RANGE`.

### Zero-materialization algebra, L2 cancellation guard, and contracts

- **Precomputed DB norms**: `bm_cpu_knn_create` and `bm_gpu_knn_create` compute `db_norms` once at index creation (`||d||_2^2` for `BM_KNN_L2`, `1/||d||_2` or `0` for `BM_KNN_COSINE`). On GPU, `db_norms` lives in an `MTLStorageModePrivate` buffer for maximum L1/L2 efficiency while `db_buf` stays `MTLStorageModeShared` so `BM_KNN_HETERO` and `BM_KNN_CPU` borrow it with zero copy.
- **Exact L2 cancellation guard**:
  - For `M = 1..4` streaming paths (both CPU NEON and GPU `stream_m14`), `BM_KNN_L2` computes $\sum_t (q_t - d_t)^2$ directly in registers with zero cancellation error.
  - For batched GEMM-fused paths (`M >= 5`), the fast pass evaluates $\hat{d}(q, d) = \max(0, \|q\|_2^2 + \|d\|_2^2 - 2 q \cdot d)$ in `float32`, then runs an exact direct-L2 winner refinement over all $M \times K$ candidates (`O(M \cdot K \cdot D)`). Whenever the $K$-th refined distance lies inside the worst-case `float32` cancellation band $8 (D + 16) \cdot 2^{-24} (\|q\|_2^2 + \max_j \|d_j\|_2^2 + 10^{-6})$ (unless already trivially satisfied by exact `0.0f` matches at the lowest indices), an automatic per-query direct-L2 fallback (`l2_direct_fallback` on GPU, `neon_l2_direct` on CPU) re-scans `[db_start, db_start + db_count)` in the same single command buffer / call so near-identical huge-norm vectors never suffer catastrophic cancellation.
- **Deterministic lowest-index tie-breaking**: equal scores always order strictly by ascending global DB index (`idx_a < idx_b`) across `CPU`, `GPU`, `HETERO`, and `AUTO`, and `-0.0f` is canonicalized to `+0.0f`.
- **Offsets, composability, private buffers, and thread safety**:
  - `bm_gpu_knn_encode` accepts arbitrary 4-byte-aligned offsets on `MTLStorageModeShared` and `MTLStorageModePrivate` buffers and uses an ARC-managed `BmKnnScratchPool` recycled via `addCompletedHandler:`, enabling multiple back-to-back `bm_gpu_knn_encode` calls inside one `MTLCommandBuffer` or across concurrent threads without scratch races.
  - `bm_gpu_knn_search` strictly rejects `MTLStorageModePrivate` (or `contents == NULL`) with `BM_ERR_ARG` on all three buffer slots (`q`, `scores`, `indices`) for `BM_KNN_CPU` and `BM_KNN_HETERO`, accepts private buffers on `BM_KNN_GPU`, and routes private buffers to GPU on `BM_KNN_AUTO`.
  - Both `bm_cpu_knn` and `bm_gpu_knn` are thread-safe (verified with 0 races under TSan across 4 CPU threads and 4 concurrent GPU/CPU/HETERO/AUTO callers sharing one handle).

---

## Architecture and microbenchmark shootouts

### CPU NEON + dual-SME2 engine (`src/cpu_knn.c`)

1. **`M = 1..4` normal-mode NEON streaming**: 10 P-core threads (`QOS_CLASS_USER_INTERACTIVE`) partition `N`, unroll 4 DB vectors per query (`neon_l2_1x4` / `neon_dot_1x4`) with strict `float32` `vfmaq_f32` accumulators (`vcvt_f32_f16` for FP16), maintain per-slice `K`-element binary heaps, and merge `10 * K` partials. Measured: **`248.8 GB/s`** (`0.809 ms`) on `1x65536x768x16` FP32 and **`245.1 GB/s`** (`6.570 ms`) on `1x262144x1536x16` FP32 (`1.08–1.12x` faster than `cblas_sgemv` + 10-core NEON).
2. **Why Top-K runs in normal-mode NEON instead of streaming SVE**: diagnostic profiling on `256x131072x768` FP32 measured `29.4 ms` with streaming-mode `svminv_f32` Top-K vs `13.0 ms` (`2.3x` faster) when offloading Top-K to dedicated normal-mode NEON scanner threads (`role 2, 3`) paired on the same 5-core P-cluster as each SME2 engine (`role 0, 1`, paired via `cntvct_el0` ping latency).
3. **3-stage lock-free continuous-streaming pipeline**:
   - **Packers (`role >= 10`)**: dynamic-claiming NEON `B`-packers (`vzip1q`/`vzip2q` 4x4 transpose for FP32; interleaved pair-pack for FP16) fill a 2-slot `B` ring (`<= 1.5 MiB/slot`, 100% P-cluster L2 resident).
   - **Dual SME2 engines (`role 0, 1`)**: enter streaming mode **once** per search (`sme_stream_msplit_piped` / `sme_stream_nsplit_piped`, `0` mid-search `smstart`/`smstop` transitions) and drain ZA tiles into a 2-slot per-engine score ring (`<= 512 KiB/slot`) with alias-breaking stride `KNN_S_LD(cols) = (((cols+31)&~31)|32)`. Breaking 2 KiB / 4 KiB L1D set aliasing raised `256x262144x768` FP16 from `2.85` to **`3.17 TFLOPS`** and `256x131072x768` FP32 to **`3.39–3.44 TFLOPS`**.
   - **Cluster-local NEON scanners (`role 2, 3`)**: scan completed score tiles using 16-wide NEON `vmaxvq_f32` / `vminvq_f32` threshold rejection before pushing surviving candidates into per-query binary heaps.
   - **Cold wakeup note**: after a `100 us` idle sleep (`bm vs --cold`), macOS thread-wakeup skew on the 10-thread lock-free ring can occasionally add a scheduler quantum on medium strip counts (`64x131072x768x16` cold `15.44 ms` vs hot `5.52 ms`), while larger searches (`256x131072x768x16`) amortize wakeup cleanly (`15.21 ms` cold = `1.281x` vs `cblas_sgemm+NEON`).

### Metal GPU engine (`src/gpu_knn.m`)

Four hardware shootouts on M4 Pro locked down the final GPU design:

| Experiment / Axis | Variant A | Variant B (Chosen) | Measured delta on M4 Pro |
| --- | --- | --- | --- |
| Matrix orientation (`256x262144x768` FP16) | `Q * D^T` (`transpose=true` load) | Pre-packed `S^T = D * Q_T` (`pack_qt_norms`) | `+3.0%` to `+3.6%` faster (`Q_T` pack is `< 30 us`) |
| Register budget in `fused_64x64` (`512x262144x768` FP16) | 8 live matrices (`b0..b3`) + `float vals[16]` + `O(K)` scan (`> 64` regs/th) | Function-constant `K_METRIC`/`K_FAST` + 6 live matrices (`b0, b1` double-buffered) + `O(log K)` binary heap + `33u`/`17u` TG strides (`<= 64` regs/th) | `5.50 TFLOPS` -> **`6.98–7.14 TFLOPS`** (`+27%` to `+30%`) |
| `fused_64x64_f32` L2 (`256x131072x768` FP32) | Generic runtime metric branch + unpadded `32`-stride TG scores | Specialized `K_METRIC`/`K_FAST` + bank-conflict-free `33u` stride | `3.96 TFLOPS` -> **`5.53–5.59 TFLOPS`** (`+40%`) |
| `M = 1..4` latency path (`1x262144x1536` FP16) | `16x64` `simdgroup_matrix` | Barrier-free 1-simdgroup-per-partition `half8`/`float4` 4-row unrolled streaming (`stream_m14`) | **`3.26–3.34 ms` (`241–247 GB/s`)** across IP, Cosine, and direct L2 |

Stage-2 merge (`merge_topk_par`) launches one 256-thread threadgroup per query to merge `[P, K]` partials (`P <= 128`) in parallel via bitonic sort (`<= 40 us` total). For `BM_KNN_L2`, `l2_refine_and_check` + guarded `l2_direct_fallback` execute in the exact same `MTLComputeCommandEncoder`.

### Whole-Machine concurrent engine (`BM_KNN_HETERO`)

`bm_gpu_knn_search(..., BM_KNN_HETERO, ...)` partitions the database along `N`:
- Metal GPU encodes `[0, split_n)` on `db_buf` and commits immediately with `MTLSharedEvent` signaling.
- While the GPU runs, dual-SME2 CPU executes `bm_cpu_knn_search_range` directly on the borrowed `db_buf.contents` over `[split_n, N)` (`0` DB copy!).
- After spinning on `MTLSharedEvent`, the host runs an exact `O(M * K)` two-way deterministic merge (`< 10 us`) and updates `hetero_gpu_frac` from actual GPU (`GPUStartTime`/`GPUEndTime`) and CPU durations with `[0.55, 0.88]` clamping, EMA smoothing, and hysteresis.
- Measured peak: **`10.45–10.64 TFLOPS`** on `512x524288x768x16` FP16 (`~1.49x` standalone GPU, **`1.79–1.84x`** Apple's fastest baseline).

---

## Apple baseline audit & macOS 27.2 `MPSGraph` findings

Every `bm vs` benchmark gives Apple its strongest exact public baselines on M4 Pro, verifies 100% of reported `(score, index)` pairs plus up to 16 full-`N` pure-`double` reference queries (`bound=acc_f32`), and trials symmetric `MTLSharedEvent` (`.ev`) spin-waiting on the winning GPU baseline:

1. **macOS 27.2 (`26B123`) raw FP16 `MPSGraph` `matmul + topK` index-packing bug**:
   Direct probe (`M = 16, N = 4096, D = 128`) of `matrixMultiplication` (FP16) fed directly into `topKWithSourceTensor:` without an explicit `Float32` cast:
   - `K = 16`, `Level0`: `0 / 256` out-of-bounds indices (PASS).
   - `K = 16`, `Level1`: **`128 / 256` out-of-bounds** (e.g. `0x01ab01af` — two 16-bit indices packed into one `Int32` element).
   - `K = 32`, `Level0`: `0 / 512` out-of-bounds indices (PASS).
   - `K = 32`, `Level1`: **`512 / 512` out-of-bounds** (e.g. `0x09940d7b` — 100% corrupted packed 16-bit indices).
   Casting `dot` to `MPSDataTypeFloat32` prior to metric calculation and `topKWithSourceTensor:` fixes `L1` and guarantees strict `float32` score precision; `tools/bm/vs_knn.m` applies this cast and uses per-chunk offset-0 `MTLBuffer`s (`<= 32 MiB` score budget, all chunks encoded into one `MPSCommandBuffer`) with explicit `feedTensors`/`targetTensors` mapping so `mpsg.L1`, `mpsg.L0`, `mpsg.exL1`, and `mpsg.exL0` all compete cleanly and accurately.
2. **Hybrid `MPSMatrixMultiplication` + 10-core parallel NEON Top-K (`mps.mm`)**:
   Because `MPSGraph` `topK` scales poorly at `K = 32` (`33.4 ms` on `64x262144x1024x32` vs `6.26 ms` ours = `5.3x` slower) and large `M * N`, `vs_knn.m` also races chunked `MPSMatrixMultiplication` (`FP16->FP32` / `FP32->FP32`, precomputed DB norms, `<= 32 MiB` score buffer) paired with a 10-core parallel NEON threshold-rejecting Top-K epilogue. On most `M >= 64` shapes, `mps.mm.ev` beats `MPSGraph` by `1.1–2.2x` and becomes the winning Apple baseline — and our fused engine still beats it on **30/30** benchmark shapes.
3. **Accelerate `cblas_sgemm` / `cblas_sgemv` + 10-core parallel NEON Top-K (`cblas`)**:
   Raced on `cpu.knn.l2.f32` and on `gpu.knn.l2.f32` `M = 1` (with precomputed DB norms).

---

## Head-to-head `bm vs` benchmarks (`--reps 12 --sweeps 5 --cold`)

Pooled medians across 5 sweeps × 12 reps (60 hot samples + 60 cold samples per side, 100% `check=pass`, `bound=acc_f32`). All 30/30 shapes win in hot mode (30/30 hot and 28/30 cold wins overall).

### 1. `cpu.knn.l2.f32` (CPU NEON + dual-SME2 vs Accelerate `cblas` + 10-core NEON Top-K)

| Shape (`MxNxDxK`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `1x65536x768x16` | `cblas_sgemv+NEON` | `0.904` | `0.809` | **`1.117x`** | `1.114–1.122x` | `0.908` | `0.829` | **`1.095x`** | `248.8 GB/s` |
| `16x65536x768x16` | `cblas_sgemm+NEON` | `2.367` | `2.315` | **`1.022x`** | `0.988–1.044x` | `2.354` | `2.360` | `0.998x` | `0.70 TF` |
| `64x131072x768x16` | `cblas_sgemm+NEON` | `6.823` | `5.524` | **`1.235x`** | `1.227–1.264x` | `6.763` | `15.445` | `0.438x` | `2.33 TF` |
| `256x131072x768x16` | `cblas_sgemm+NEON` | `19.675` | `15.188` | **`1.295x`** | `1.276–1.345x` | `19.492` | `15.210` | **`1.281x`** | `3.39 TF` |
| `1x262144x1536x16` | `cblas_sgemv+NEON` | `7.109` | `6.570` | **`1.082x`** | `1.075–1.088x` | `7.112` | `6.588` | **`1.079x`** | `245.1 GB/s` |

### 2. `gpu.knn.ip.f16` (Metal GPU FP16 Inner Product)

| Shape (`MxNxDxK`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `1x262144x1536x16` | `mpsg.exL0.ev` | `3.501` | `3.324` | **`1.053x`** | `1.051–1.055x` | `3.491` | `3.335` | **`1.047x`** | `242.3 GB/s` |
| `16x262144x1536x16` | `mpsg.exL1.ev` | `15.261` | `4.479` | **`3.407x`** | `3.394–3.442x` | `15.262` | `4.499` | **`3.393x`** | `179.8 GB/s` |
| `64x262144x1024x32` | `mps.mm.ev` | `14.501` | `6.260` | **`2.316x`** | `2.304–2.326x` | `14.472` | `6.267` | **`2.309x`** | `5.49 TF` |
| `256x262144x768x16` | `mpsg.exL1.ev` | `18.076` | `15.372` | **`1.176x`** | `1.119–1.184x` | `18.034` | `15.360` | **`1.174x`** | `6.71 TF` |
| `512x262144x768x16` | `mps.mm.ev` | `34.551` | `29.596` | **`1.167x`** | `1.155–1.208x` | `34.345` | `29.582` | **`1.161x`** | `6.97 TF` |

### 3. `gpu.knn.cosine.f16` (Metal GPU FP16 Cosine Similarity)

| Shape (`MxNxDxK`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `1x262144x1536x16` | `mpsg.exL0.ev` | `3.512` | `3.322` | **`1.057x`** | `1.056–1.059x` | `3.503` | `3.326` | **`1.053x`** | `242.4 GB/s` |
| `16x262144x1536x16` | `mpsg.exL1/L0` | `16.081` | `4.529` | **`3.551x`** | `3.485–3.623x` | `15.643` | `4.530` | **`3.453x`** | `177.9 GB/s` |
| `64x262144x1024x32` | `mps.mm.ev` | `15.770` | `6.865` | **`2.297x`** | `2.081–2.388x` | `16.961` | `7.395` | **`2.294x`** | `5.00 TF` |
| `256x262144x768x16` | `mps.mm(.ev)` | `22.969` | `21.765` | **`1.055x`** | `1.027–1.164x` | `21.893` | `20.495` | **`1.068x`** | `4.74 TF`* |
| `512x262144x768x16` | `mps.mm` | `43.322` | `39.788` | **`1.089x`** | `1.059–1.152x` | `43.375` | `38.350` | **`1.131x`** | `5.18 TF`* |

\*Transient GPU DVFS dip immediately after `gpu.knn.ip.f16` prior to fan ramp (both sides throttled symmetrically; unthrottled `gpu.knn.cosine.f16` runs `15.60 ms` / `6.61 TF` and `30.02 ms` / `6.87 TF`, matching `gpu.knn.l2.f16` below).

### 4. `gpu.knn.l2.f16` (Metal GPU FP16 Squared L2 Distance)

| Shape (`MxNxDxK`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `1x262144x1536x16` | `mpsg.exL1.ev` | `3.513` | `3.345` | **`1.050x`** | `1.049–1.052x` | `3.513` | `3.356` | **`1.047x`** | `240.8 GB/s` |
| `16x262144x1536x16` | `mpsg.exL0/mm` | `16.067` | `4.522` | **`3.553x`** | `3.414–3.570x` | `15.574` | `4.526` | **`3.441x`** | `178.1 GB/s` |
| `64x262144x1024x32` | `mps.mm.ev` | `14.530` | `6.397` | **`2.271x`** | `2.266–2.371x` | `14.512` | `6.402` | **`2.267x`** | `5.37 TF` |
| `256x262144x768x16` | `mps.mm.ev` | `17.734` | `15.594` | **`1.137x`** | `1.104–1.176x` | `18.177` | `15.594` | **`1.166x`** | `6.61 TF` |
| `512x262144x768x16` | `mps.mm(.ev)` | `35.220` | `30.396` | **`1.159x`** | `1.140–1.165x` | `35.218` | `30.929` | **`1.139x`** | `6.78 TF` |

### 5. `gpu.knn.l2.f32` (Metal GPU FP32 Squared L2 Distance)

| Shape (`MxNxDxK`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `1x131072x768x16` | `cblas` | `1.809` | `1.768` | **`1.023x`** | `1.021–1.033x` | `1.804` | `1.777` | **`1.015x`** | `227.8 GB/s` |
| `16x131072x768x16` | `mpsg.exL1.ev` | `5.531` | `2.402` | **`2.303x`** | `2.287–2.316x` | `5.524` | `2.417` | **`2.285x`** | `167.6 GB/s` |
| `64x131072x768x32` | `mps.mm.ev` | `7.087` | `3.437` | **`2.062x`** | `2.057–2.065x` | `7.065` | `3.441` | **`2.053x`** | `3.75 TF` |
| `256x131072x768x16` | `mpsg.L0.ev` | `9.765` | `9.326` | **`1.047x`** | `1.031–1.105x` | `9.809` | `9.390` | **`1.045x`** | `5.53 TF` |
| `256x262144x384x16` | `mps.mm.ev` | `11.643` | `10.130` | **`1.149x`** | `1.139–1.270x` | `12.425` | `10.243` | **`1.213x`** | `5.09 TF` |

### 6. `knn.hetero.f16` (Whole-Machine GPU + dual-SME2 FP16 L2 vs Fastest Single-Device Apple Baseline)

| Shape (`MxNxDxK`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `64x262144x1536x16` | `mpsg.exL0.ev` | `21.651` | `5.858` | **`3.696x`** | `3.657–3.799x` | `21.581` | `5.909` | **`3.652x`** | `8.80 TF` |
| `256x262144x1024x16` | `mps.mm.ev` | `24.438` | `14.939` | **`1.636x`** | `1.607–1.756x` | `25.663` | `15.325` | **`1.675x`** | `9.20 TF` |
| `512x262144x1024x32` | `mps.mm.ev` | `51.513` | `31.861` | **`1.617x`** | `1.646–1.690x` | `49.231` | `30.570` | **`1.610x`** | `8.63–8.99 TF` |
| `256x524288x768x16` | `mps.mm` | `40.775` | `22.893` | **`1.781x`** | `1.764–1.831x` | `39.525` | `22.454` | **`1.760x`** | `9.01 TF` |
| `512x524288x768x16` | `mps.mm` | `82.221` | `45.941` | **`1.790x`** | `1.794–1.847x` | `79.032` | `42.874` | **`1.843x`** | `8.98–9.62 TF` |

---

## 20-shape random survey (`seed=93`)

20 randomized shapes spanning prime/odd `M`, `N`, `D`, all 3 metrics, `FP32` and `FP16`, `K in {1..128}`, and all 3 execution modes (`CPU` vs `cblas+NEON`, `GPU`/`HET` vs `mps.mm.ev`), checked against exact pure-`double` reference (`20/20 PASS`, `16/20` wins, **`1.640x`** geometric mean speedup):

| # | Mode | Dtype | Metric | Shape (`MxNxDxK`) | Base (ms) | Ours (ms) | Ratio | Ours Perf | Check |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | `CPU` | `F32` | `IP` | `48x65537x257x24` | `1.785` | `1.336` | **`1.34x`** | `1.21 TF` | `PASS` |
| 2 | `CPU` | `F32` | `COS` | `96x131072x512x96` | `7.671` | `6.366` | **`1.21x`** | `2.02 TF` | `PASS` |
| 3 | `CPU` | `F32` | `L2` | `96x262144x1536x16` | `34.150` | `25.498` | **`1.34x`** | `3.03 TF` | `PASS` |
| 4 | `CPU` | `F32` | `L2` | `1x262144x1536x16` | `7.242` | `6.546` | **`1.11x`** | `246.0 GB/s` | `PASS` |
| 5 | `CPU` | `F32` | `L2` | `4x131072x1024x5` | `6.549` | `3.275` | **`2.00x`** | `163.9 GB/s` | `PASS` |
| 6 | `GPU` | `F16` | `L2` | `1x262144x1024x96` | `2.436` | `3.266` | `0.75x` | `164.4 GB/s` | `PASS` |
| 7 | `GPU` | `F32` | `IP` | `16x196608x384x12` | `4.707` | `1.752` | **`2.69x`** | `1.38 TF` | `PASS` |
| 8 | `GPU` | `F16` | `L2` | `128x16385x512x5` | `2.027` | `1.941` | **`1.04x`** | `1.11 TF` | `PASS` |
| 9 | `GPU` | `F16` | `IP` | `16x196608x128x5` | `2.412` | `0.621` | **`3.88x`** | `1.30 TF` | `PASS` |
| 10 | `GPU` | `F32` | `L2` | `16x32768x512x16` | `1.262` | `2.081` | `0.61x` | `0.26 TF` | `PASS` |
| 11 | `GPU` | `F16` | `COS` | `384x131072x257x64` | `24.145` | `12.627` | **`1.91x`** | `2.05 TF` | `PASS` |
| 12 | `GPU` | `F16` | `COS` | `128x262144x1024x12` | `23.364` | `10.227` | **`2.28x`** | `6.72 TF` | `PASS` |
| 13 | `GPU` | `F32` | `L2` | `33x16385x1536x96` | `2.307` | `2.558` | `0.90x` | `0.65 TF` | `PASS` |
| 14 | `GPU` | `F16` | `IP` | `64x16385x128x24` | `0.413` | `0.569` | `0.73x` | `0.47 TF` | `PASS` |
| 15 | `GPU` | `F16` | `L2` | `64x32768x384x16` | `1.050` | `0.715` | **`1.47x`** | `2.25 TF` | `PASS` |
| 16 | `HET` | `F16` | `L2` | `64x196608x384x5` | `7.698` | `2.081` | **`3.70x`** | `4.64 TF` | `PASS` |
| 17 | `HET` | `F16` | `L2` | `384x196608x512x48` | `31.657` | `10.755` | **`2.94x`** | `7.19 TF` | `PASS` |
| 18 | `HET` | `F16` | `COS` | `128x131072x768x24` | `11.390` | `3.437` | **`3.31x`** | `7.50 TF` | `PASS` |
| 19 | `HET` | `F16` | `COS` | `256x131072x768x48` | `16.742` | `7.455` | **`2.25x`** | `6.91 TF` | `PASS` |
| 20 | `HET` | `F16` | `L2` | `512x131072x768x64` | `34.752` | `14.036` | **`2.48x`** | `7.34 TF` | `PASS` |

---

## 30-second sustained thermal holds

| Workload | Iterations | Peak | First 5s | 30s Mean | Last 5s | Kept (vs First 5s / Peak) | 5s Buckets (`TFLOPS`) | Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| GPU `256x262144x768x16` FP16 L2 | `1,926` | **`6.64 TF`** | `6.62 TF` | **`6.62 TF`** | **`6.61 TF`** | **`100.0%` / `99.7%`** | `6.62, 6.62, 6.61, 6.61, 6.62, 6.61` | `PASS` |
| Whole-Machine `512x524288x768x16` FP16 L2 (`HETERO`) | `711` | **`10.45 TF`** | `10.11 TF` | **`9.76 TF`** | **`9.48 TF`** | **`93.8%` / `90.7%`** | `10.11, 10.03, 9.83, 9.67, 9.44, 9.48` | `PASS` |

---

## Verification and reproduction

```sh
# Strict C11 header check
clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only -Iinclude include/baremetal/knn.h

# Verify libbaremetal.dylib is 100% Apple-compute-free and streaming-safe
otool -L build/libbaremetal.dylib
sh tests/check_streaming.sh build/libbaremetal.dylib build/bm build/tests/test_knn

# Correctness, adversarial traps, guard canaries, Apple parity, and TSan stress
ctest --test-dir build -R '^(test_knn|knn_hw|sme_streaming_only)$' --output-on-failure --no-tests=error --timeout 180

# Head-to-head benchmarks and fault-injection probes
./build/bm vs cpu.knn.l2.f32 gpu.knn.ip.f16 gpu.knn.cosine.f16 gpu.knn.l2.f16 gpu.knn.l2.f32 knn.hetero.f16 --reps 12 --sweeps 5 --cold
./build/bm vs gpu.knn.l2.f16 --quick --corrupt ours   # exits 1
./build/bm vs gpu.knn.l2.f16 --quick --corrupt base   # exits 1
```
