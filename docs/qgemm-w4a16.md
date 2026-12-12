# Whole-Machine Baremetal Quantized W4A16 LLM GEMM & GEMV

Blockwise 4-bit weight-quantized matrix multiplication ($C = A W^T$, `float16` activations `A[M, K]`, group-quantized `uint4` weights `W_q[N, K]`, `float16` per-group scales `scales[N, K / gs]`, optional `uint4` per-group zero-points `zeros[N, K / gs]`, `float16` output `C[M, N]`, strict `float32` accumulation) across the full Apple M4 Pro:

- **Standalone Metal GPU (`src/gpu_qgemm.m`)**: fused register bit-unpacking and per-group affine dequantization directly into `simdgroup` decode reductions (`M = 1..4`) and `simdgroup_matrix<half, 8, 8> -> float32` prefill GEMM (`M >= 5`), with zero dequantized FP16 weight matrix ever materialized in DRAM.
- **Standalone CPU NEON + SME2 (`src/sme_qgemm.c`)**: 10-core NEON `magic_zip` streaming for decode (`M = 1..4`) and parallel NEON on-the-fly 4-bit-to-FP16 B-panel dequantization feeding M4 Pro's two SME2 widening `FMOPA` (`svmopa_za32_f16_m`) engines for prefill (`M >= 5`).
- **Whole-machine heterogeneous engine (`src/qgemm_hetero.m`)**: dynamically splits `M` rows across the 20-core Metal GPU and both CPU SME2 engines simultaneously over unified `MTLStorageModeShared` memory, sharing one packed `W_q` / `scales` / `zeros` weight buffer with zero copies.

`libbaremetal.dylib` links **zero** Apple compute frameworks (`Accelerate`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, and `BNNS` are completely absent from `otool -L`). All measurements below were taken on Apple M4 Pro (`Mac16,7`, 20-core GPU, 10 performance cores across two 16 MiB L2 clusters, 2 P-cluster SME2 engines at `3.916 TFLOPS` FP16->FP32 ceiling, ~229 GB/s CPU / ~256 GB/s GPU memory bandwidth, macOS 27.2).

---

## 1. Canonical W4A16 packing specification and live `MPSGraph` verification

Before writing any kernel, we probed Apple's `MPSGraph dequantizeTensor:scaleTensor:zeroPointTensor:dataType:` (`MPSGraphQuantizationOps.h`, macOS 15.0+) live on macOS 27.2 to verify the exact bit-level contract:

1. **Weight tensor `W_q[N, K]` (`MPSDataTypeUInt4`)**:
   - Row-major over `N` output rows, contiguous along `K` (`K % group_size == 0`, `group_size ∈ {32, 64, 128}`).
   - Byte `W_q[n * (K / 2) + (k / 2)]` packs even `k` in the **low nibble** (`b & 0x0F`) and odd `k` in the **high nibble** (`(b >> 4) & 0x0F`).
   - Total size: `bm_qgemm_w_bytes(N, K) = N * (K / 2)` bytes (4x smaller than FP16).
2. **Scale tensor `scales_f16[N, NG]` (`MPSDataTypeFloat16`, `NG = K / group_size`)**:
   - Row-major `uint16_t` IEEE-754 binary16 values, `N * NG` elements (`2 * N * NG` bytes).
3. **Zero-point tensor `zeros_u4` (NULL or `[N, NG]` `MPSDataTypeUInt4`)**:
   - When `zeros_u4 == NULL`, symmetric quantization (`zp = 0`) is used.
   - When `zeros_u4 != NULL`, affine quantization is used. Live probing on `[4, 3]` (`NG = 3`, odd) confirmed that `MPSGraph` **linearly bit-packs across rows with no per-row padding**: element `(n, g)` sits at linear nibble index `zi = n * NG + g`, byte `zeros_u4[zi >> 1]`, low nibble if `(zi & 1) == 0`, high nibble if `(zi & 1) == 1`. Total size: `bm_qgemm_zeros_bytes(N, K, gs) = (N * NG + 1) / 2` bytes.
4. **Exact dequantization formula**:
   - Live bit-for-bit verification across all 256 `(q, zp)` combinations confirmed `MPSGraph` evaluates `w = scale * (half)(q - zp)` in binary16 (`256/256` exact binary16 matches). Distributing the scale as `scale * (half)q - scale * (half)zp` differed on `18/256` entries because of intermediate binary16 conversion.
5. **Strict `float32` accumulation (`bound=acc_f32`)**:
   - Every GPU and CPU kernel computes exact binary16 weights `w = scale * (half)(q - zp)` before multiplying by `A[m, k]`, accumulates every dot product strictly in `float32`, and converts to `float16` only on final store to `C`.
   - Verification checks every output against an exact `double` reference of `W_deq` with tolerance `K * 2^-24 * sum(|a * w|) + 2^-11 * |ref|`. Factoring `scale` out of a group dot product in `float32` would violate `bound=acc_f32` under cancellation, so exact binary16 dequantization prior to multiply is enforced everywhere.

---

## 2. Step 0 hardware shootout on M4 Pro

### Apple `MPSGraph` baseline candidates
On macOS 27.2, `bm vs` races all four official `MPSGraph` formulations on every shape and selects Apple's fastest passing path:
- `mpsgraph.L1`: `dequantizeTensor(W_q) -> transpose -> A @ W^T`, `MPSGraphOptimizationLevel1`
- `mpsgraph.L0`: `dequantizeTensor(W_q) -> transpose -> A @ W^T`, `MPSGraphOptimizationLevel0`
- `mpsgraph.tr.L1`: `dequantizeTensor(W_q) -> (W @ A^T)^T`, `MPSGraphOptimizationLevel1`
- `mpsgraph.tr.L0`: `dequantizeTensor(W_q) -> (W @ A^T)^T`, `MPSGraphOptimizationLevel0`

### Metal GPU kernel shootout (P15 steady state, `group_size = 64`)
- **Decode GEMV (`M = 1..4`)**:
  - `qgemv_m1_4r` (4 rows/simdgroup, 4 simdgroups/threadgroup, vectorized `uint4` loads of 32 packed 4-bit weights per thread, 32-bit masked nibble extraction, `simd_sum`): `40.7 us` (`222.7 GB/s` DRAM; `25.9–28.0 us` = `323–337 GB/s` SLC-warm) on `1x4096x4096`, `125.7 us` (`252.2 GB/s`) on `1x14336x4096`, and `118.8 us` (`266.8 GB/s`) on `1x4096x14336`.
  - `qgemv_mbatch` (`M = 2..4`, reads `W_q` once across all `M` tokens): `51.7 us` on `2x4096x4096` and `80.1 us` on `4x4096x4096`.
- **Small-batch MMA (`M = 5..8`)**:
  - `qgemm_8x32x32` (64 threads, 2 simdgroups, `simdgroup_matrix<half, 8, 8> -> float`): `88.0 us` (`3.05 TFLOPS` pure GPU) on `8x4096x4096`, decisively faster than batched GEMV (`142 us`) and Apple GPU (`299 us` pure GPU / `466 us` wall).
- **Prefill tiled GEMM (`M >= 9`)**:
  - Compared `64x64x16` (2-stage double-buffered, 10.5 KiB threadgroup memory, `swizzle = 4`, 2x unrolled inner loop, hoisted `(scale, zp)` per group, 6-matrix-register slim multiply) against `64x64x32` (`6.6–6.8 TFLOPS`), `64x64x64` (`6.6–6.7 TFLOPS`), transposed `Bs[BN][BK+8]` with `simdgroup_load(..., transpose=true)` (`-1.3%` to `-2.5%`), and post-multiply unpacking (`5.98–6.44 TFLOPS`).
  - Winning `qgemm_64x64x16` sustains **`7.33–7.43 TFLOPS`** on `2048x4096x4096`, `4096x4096x4096`, and `4096x14336x4096`, with `qgemm_32x32x16` handling thin/small prefill shapes (`M <= 32` or small `M * N`).
  - **Shader precision note**: `MTLCompileOptions.mathMode = MTLMathModeSafe` is required so the compiler never distributes `scale` across the `0x6400 | q` binary16 bit-unpack addition `(h + -(1024 + zp)) * scale`, preserving bit-for-bit `MPSGraph` dequantization parity at `7.33+ TFLOPS`.

### CPU NEON + SME2 shootout
- **Decode (`M = 1..4`)**: 10-core NEON `magic_zip` (`vzip1q_u8(nibbles, 0x64)` + `vaddq_f16(-(1024 + zp))` + `vmulq_f16(scale)` + widening `vfmlalq_{low,high}_f16`) beat `vqtbl1q_u8` LUT unpacking cleanly, achieving `85.2 us` (`106.4 GB/s`) on `1x4096x4096` and `295.8 us` (`107.1 GB/s`) on `1x14336x4096` with zero streaming-mode entry overhead.
- **Prefill (`M >= 5`)**: Reuses a lock-free 2-slot ring buffer feeding M4 Pro's two P-cluster SME2 widening `FMOPA` (`svmopa_za32_f16_m`, `3.916 TFLOPS` hardware ceiling) engines while parallel NEON `magic_zip` helper cores pack and dequantize `W_q` panels on the fly (up to 8 helpers for thin `M <= 64`, 4 helpers for `M > 64`). On `2048x4096x4096`, CPU SME2 alone sustains **`3.842 TFLOPS`** (**98.1%** of the raw FP16 SME2 ceiling), hiding 4-bit dequantization almost completely behind `FMOPA`.

---

## 3. Architecture and safety contracts

- **Public API (`include/baremetal/qgemm.h`)**:
  - Size helpers (`bm_qgemm_w_bytes`, `bm_qgemm_scales_count`, `bm_qgemm_zeros_bytes`), reference quantizer/dequantizer (`bm_qgemm_quantize_w4a16`, `bm_qgemm_dequantize_w4a16`), standalone CPU (`bm_sme_qgemm_w4a16`), standalone Metal GPU (`bm_gpu_qgemm_*`), and whole-machine engine (`bm_qgemm_hetero_*`).
  - Metal declarations are guarded under `#ifdef __OBJC__` so plain C11 callers including `<baremetal/baremetal.h>` compile cleanly.
- **Explicit `MTLStorageModePrivate` rejection**:
  - `bm_qgemm_hetero_run` rejects any `MTLStorageModePrivate` buffer (or `contents == NULL`) with `BM_ERR_ARG` on every operand (`A`, `W_q`, `scales`, `zeros`, `C`), including `< 16 KiB` buffers and CPU-only (`gpu_rows == 0`) or GPU-only (`gpu_rows == M`) splits.
- **Adaptive row balancer (`src/qgemm_hetero.m`)**:
  - Splits `M` rows into GPU `[0, g)` and CPU SME2 `[g, M)` aligned to `64` rows (`32` for `M < 256`).
  - Tracks EMA GPU rate, CPU rate, Metal launch latency, and join wake latency; snaps quickly (`1.35x` rate-change threshold) across GPU P-state ramps; uses GPU-only on decode (`M <= 8`) and small-tile shapes where splitting adds overhead, and CPU-only when CPU alone beats Metal submit+run latency (e.g. tiny `K`).
- **Streaming-mode and concurrency hygiene**:
  - `tests/check_streaming.sh` verifies `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and all test binaries including `test_qgemm`.
  - ThreadSanitizer (`TSAN_OPTIONS=halt_on_error=1 ./build-tsan/tests/test_qgemm`) passes with `0` data races under 6-thread concurrent stress.

---

## 4. Head-to-head results vs Apple `MPSGraph` (`--reps 12 --sweeps 5 --cold`)

All three cases run with `group_size = 64` affine `uint4` zero-points, strict `bound=acc_f32` verification (`256` sampled entries including all 4 corners + negative corruption self-check, plus full `1,048,576`-element exact 3-split probe on `1024^3` / `2048x4096x4096` for `gemm.hetero.w4a16`). Every shape below passed `check=pass`.

> **Note on `MPSGraph` `gpu_ns`:** For large outputs (`4096x4096x4096`, `4096x14336x4096`, `4097x4097x4096`), `MPSCommandBuffer` internally splits execution across multiple command buffers, so the root command buffer's `GPUEndTime - GPUStartTime` reports `~0 us`. Wall time (`base_ns` vs `ours_ns`) is therefore the primary metric throughout.

### 4.1 Standalone Metal GPU (`gpu.w4a16`) — 11 / 11 wins

| Shape (`MxNxK`) | Fastest Apple base | Base hot | Ours hot | Hot ratio | Ours perf (wall / GPU) | Base cold | Ours cold | Cold ratio |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `1x4096x4096` | `mpsgraph.L0/L1` | 0.437 ms | **0.100 ms** | **4.389x** | 91.0 GB/s (323 GB/s SLC GPU) | 0.451 ms | **0.119 ms** | **3.790x** |
| `1x14336x4096` | `mpsgraph.L1/L0/tr.L0` | 1.332 ms | **0.200 ms** | **6.647x** | 158.3 GB/s (~252 GB/s P15 GPU) | 1.329 ms | **0.219 ms** | **6.060x** |
| `1x4096x14336` | `mpsgraph.tr.L1/L0` | 1.334 ms | **0.208 ms** | **6.419x** | 152.6 GB/s (~267 GB/s P15 GPU) | 1.327 ms | **0.225 ms** | **5.896x** |
| `8x4096x4096` | `mpsgraph.L1/L0` | 0.466 ms | **0.166 ms** | **2.802x** | 1.61 TF (2.98 TF GPU, 90 us) | 0.465 ms | **0.186 ms** | **2.498x** |
| `128x4096x4096` | `mpsgraph.L0/L1` | 1.106 ms | **0.776 ms** | **1.424x** | 5.53 TF (6.18 TF GPU) | 1.110 ms | **0.791 ms** | **1.403x** |
| `512x4096x4096` | `mpsgraph.L1/L0` | 2.836 ms | **2.510 ms** | **1.130x** | 6.84 TF (7.09 TF GPU) | 2.807 ms | **2.517 ms** | **1.116x** |
| `2048x4096x4096` | `mpsgraph.L1/L0` | 9.898 ms | **9.545 ms** | **1.037x** | 7.20 TF (7.27 TF GPU) | 9.871 ms | **9.549 ms** | **1.034x** |
| `4096x4096x4096` | `mpsgraph.L0` | 20.211 ms | **18.861 ms** | **1.072x** | 7.29 TF (7.33 TF GPU) | 20.185 ms | **18.861 ms** | **1.070x** |
| `2048x14336x4096` | `mpsgraph.L1/L0` | 33.873 ms | **32.927 ms** | **1.029x** | 7.31 TF (7.33 TF GPU) | 33.835 ms | **32.896 ms** | **1.029x** |
| `4096x14336x4096` | `mpsgraph.L1/L0` | 66.617 ms | **65.669 ms** | **1.014x** | 7.33 TF (7.35 TF GPU) | 66.593 ms | **65.638 ms** | **1.015x** |
| `4097x4097x4096` | `mpsgraph.L1/L0` | 19.539 ms | **19.521 ms** | **1.001x** | 7.05 TF (7.08 TF GPU) | 19.529 ms | **19.513 ms** | **1.001x** |

### 4.2 Standalone CPU NEON + SME2 (`sme.w4a16`)

| Shape (`MxNxK`) | Fastest Apple GPU base | Base hot | Ours hot | Hot ratio | Ours perf | Base cold | Ours cold | Cold ratio |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `1x4096x4096` | `mpsgraph.L1/L0` | 0.455 ms | **0.085 ms** | **5.333x** | 106.4 GB/s (beats GPU wall!) | 0.452 ms | **0.112 ms** | **4.019x** |
| `1x14336x4096` | `mpsgraph.L0/tr.L0` | 1.307 ms | **0.296 ms** | **4.418x** | 107.1 GB/s | 1.300 ms | **0.316 ms** | **4.115x** |
| `1x4096x14336` | `mpsgraph.L0/L1/tr.L0` | 1.312 ms | **0.297 ms** | **4.417x** | 106.7 GB/s | 1.303 ms | **0.329 ms** | **3.956x** |
| `8x4096x4096` | `mpsgraph.L1/L0` | 0.475 ms | **0.420 ms** | **1.131x** | 0.64 TF (8 helpers + 2 SME2) | 0.470 ms | **0.437 ms** | **1.075x** |
| `128x4096x4096` | `mpsgraph.L0/L1/tr` | 1.133 ms | 1.190 ms | 0.952x | 3.61 TF (92.2% SME2 ceiling) | 1.097 ms | 1.200 ms | 0.914x |
| `512x4096x4096` | `mpsgraph.L0/L1` | 2.841 ms | 4.502 ms | 0.631x | 3.82 TF (97.4% SME2 ceiling) | 2.810 ms | 4.501 ms | 0.624x |
| `2048x4096x4096` | `mpsgraph.L0/L1` | 9.906 ms | 17.886 ms | 0.554x | **3.84 TF (98.1% SME2 ceiling)** | 9.872 ms | 17.891 ms | 0.552x |
| `4096x4096x4096` | `mpsgraph.L1/L0` | 20.203 ms | 35.842 ms | 0.564x | 3.83 TF (97.9% SME2 ceiling) | 20.178 ms | 35.859 ms | 0.563x |
| `2048x14336x4096` | `mpsgraph.L0/L1` | 33.837 ms | 63.502 ms | 0.533x | 3.79 TF (96.7% SME2 ceiling) | 33.815 ms | 63.503 ms | 0.532x |
| `4096x14336x4096` | `mpsgraph.L0/L1` | 66.580 ms | 128.624 ms | 0.518x | 3.74 TF (95.5% SME2 ceiling) | 66.564 ms | 128.810 ms | 0.517x |
| `4097x4097x4096` | `mpsgraph.L0/L1` | 19.542 ms | 36.490 ms | 0.536x | 3.77 TF (96.2% SME2 ceiling) | 19.533 ms | 36.510 ms | 0.535x |

On `M = 1..8` decode, 10-core CPU NEON/SME2 beats Apple's 20-core Metal GPU `MPSGraph` by `1.13x–5.33x`. At `1x4096x4096`, CPU NEON (`85.2 us`) even beats our own standalone GPU wall time (`99.6 us`) because it avoids Metal command-buffer submission overhead. On large prefill shapes (`M >= 512`), the 20-core GPU has ~1.9x more raw matrix throughput than the two CPU SME2 engines (`7.33 TF` vs `3.84 TF`), which is why running both simultaneously unlocks `~11 TFLOPS`.

### 4.3 Whole-Machine Baremetal (`gemm.hetero.w4a16`) — 12 / 12 wins

| Shape (`MxNxK`) | Fastest Apple base | Base hot | Ours hot | Hot ratio | Ours perf (wall) | Base cold | Ours cold | Cold ratio |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `1x4096x4096` | `mpsgraph.L1/L0` | 0.458 ms | **0.102 ms** | **4.495x** | 88.9 GB/s | 0.449 ms | **0.119 ms** | **3.765x** |
| `1x14336x4096` | `mpsgraph.L1/L0/tr` | 1.315 ms | **0.202 ms** | **6.506x** | 157.0 GB/s | 1.308 ms | **0.219 ms** | **5.975x** |
| `1x4096x14336` | `mpsgraph.L1/tr` | 1.315 ms | **0.208 ms** | **6.310x** | 152.2 GB/s | 1.313 ms | **0.227 ms** | **5.786x** |
| `8x4096x4096` | `mpsgraph.L1/L0` | 0.472 ms | **0.166 ms** | **2.848x** | 1.62 TF | 0.472 ms | **0.191 ms** | **2.475x** |
| `128x4096x4096` | `mpsgraph.L1/L0` | 1.097 ms | **0.835 ms** | **1.313x** | 5.14 TF* | 1.099 ms | **0.844 ms** | **1.303x** |
| `512x4096x4096` | `mpsgraph.L1/L0` | 2.842 ms | **1.820 ms** | **1.562x** | **9.44 TF** | 2.810 ms | **1.771 ms** | **1.587x** |
| `1024x1024x1024` | `mpsgraph.L1/L0` | 0.516 ms | **0.342 ms** | **1.508x** | **6.28 TF** (`diff=0` 3-split) | 0.507 ms | **0.392 ms** | **1.294x** |
| `2048x4096x4096` | `mpsgraph.L0/L1` | 9.900 ms | **6.442 ms** | **1.537x** | **10.67 TF** (`diff=0` 3-split) | 9.876 ms | **6.445 ms** | **1.532x** |
| `4096x4096x4096` | `mpsgraph.L1/L0` | 20.202 ms | **12.572 ms** | **1.607x** | **10.93 TF** | 20.188 ms | **12.586 ms** | **1.604x** |
| `2048x14336x4096` | `mpsgraph.L0/L1` | 33.854 ms | **22.017 ms** | **1.538x** | **10.93 TF** | 33.838 ms | **22.053 ms** | **1.534x** |
| `4096x14336x4096` | `mpsgraph.L0/L1` | 66.597 ms | **43.834 ms** | **1.519x** | **10.98 TF** | 66.590 ms | **43.798 ms** | **1.520x** |
| `4097x4097x4096` | `mpsgraph.L0/L1` | 19.547 ms | **12.825 ms** | **1.524x** | **10.72 TF** | 19.530 ms | **12.794 ms** | **1.526x** |

\* *Honest trade-off at `128x4096x4096`*: whole-machine beats Apple by `1.313x` (`0.835 ms`), while standalone GPU reaches `0.776 ms` (`1.424x`) because splitting only 128 rows forces CPU helpers to unpack the full `4096x4096` weight matrix for just 32–64 rows. From `M = 256` upward, whole-machine dominates both standalone GPU and Apple decisively (`+48%` to `+61%`).

---

## 5. Simultaneous whole-machine efficiency and 60-second thermal hold

Measured directly via `bm_qgemm_hetero_run` (`gpu_rows = M` for GPU solo, `gpu_rows = 0` for CPU solo, `BM_QGEMM_HETERO_BALANCE` for simultaneous execution, median of 15 calls after warmup):

| Shape (`gs = 64`) | GPU solo | CPU solo | Algebraic sum | Both simultaneous | Split (`GPU/CPU`) | `both / gpu` | `both / (gpu + cpu)` |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `4096x4096x4096` | 18.952 ms (7.252 TF) | 35.898 ms (3.829 TF) | 11.080 TF | **12.566 ms (10.937 TF)** | `2688 / 1408` (65.6% GPU) | **1.5082x** | **98.7%** |
| `4096x14336x4096`* | 66.635 ms (7.219 TF) | 130.331 ms (3.691 TF) | 10.910 TF | **44.722 ms (10.756 TF)** | `2688 / 1408` (65.6% GPU) | **1.4900x** | **98.6%** |

\* Measured immediately after the 60-second continuous burn below (cool `bm vs` measured `43.834 ms` = `10.98 TF`). At `4096x4096x4096`, `gpu_ns = 12.369 ms` and `cpu_ns = 12.418 ms` — finishing within `49 us` (`0.4%`) of each other!

### 60-second sustained thermal hold (`4096x4096x4096`, `gs = 64`, `4,674` continuous calls)

| Window | Calls | Median wall | Throughput | Split (`GPU/CPU`) |
| --- | ---: | ---: | ---: | :---: |
| `0–10 s` | 796 | 12.568 ms | **10.936 TFLOPS** | `2688 / 1408` |
| `10–20 s` | 795 | 12.570 ms | **10.934 TFLOPS** | `2688 / 1408` |
| `20–30 s` | 795 | 12.573 ms | **10.931 TFLOPS** | `2688 / 1408` |
| `30–40 s` | 771 | 12.961 ms | **10.604 TFLOPS** | `2688 / 1408` |
| `40–50 s` | 757 | 13.212 ms | **10.403 TFLOPS** | `2688 / 1408` |
| `50–60 s` | 760 | 13.146 ms | **10.455 TFLOPS** | `2688 / 1408` |

Thermal sag plateaus at `-4.4%` after 30 seconds (`10.45 TFLOPS` sustained, still `1.54x` faster than cool `MPSGraph`), with zero balancer drift or oscillation.

---

## 6. Seeded 20-shape random survey (`random.Random(67)`)

20 deterministic random shapes drawn from `random.Random(67)` across decode (`M ∈ [1, 8]`), medium prefill (`M ∈ [16, 512]`), and large prefill (`M ∈ [513, 4096]`), arbitrary ragged `N ∈ [64, 8192]`, `K` multiples of 64 (and `gs`) in `[128, 8192]`, and `group_size ∈ {32, 64, 128}` (`--reps 8` via `BM_QGEMM_GROUP_SIZE`):

| # | Bucket | Shape (`MxNxK`) | `gs` | `gpu.w4a16` ratio (ours vs base) | `gemm.hetero.w4a16` ratio (ours vs base) | Check |
| ---: | --- | --- | ---: | ---: | ---: | :---: |
| 1 | decode | `2x1015x8064` | 64 | **3.490x** (101.3 us vs 353.4 us `tr.L0`) | **3.029x** (100.7 us vs 304.9 us `tr.L0`) | pass |
| 2 | decode | `8x3466x7808` | 64 | **2.852x** (266.1 us vs 759.0 us `L0`) | **2.969x** (266.7 us vs 791.7 us `tr.L1`) | pass |
| 3 | decode | `7x4059x4608` | 128 | **2.835x** (182.4 us vs 517.0 us `L0`) | **2.818x** (177.8 us vs 501.1 us `L0`) | pass |
| 4 | decode | `4x5338x5568` | 32 | **4.002x** (201.1 us vs 805.0 us `L0`) | **4.078x** (201.2 us vs 820.6 us `tr.L1`) | pass |
| 5 | decode | `3x2423x1408` | 32 | **2.373x** (121.1 us vs 287.5 us `L0`) | **2.602x** (98.1 us vs 255.2 us `tr.L1`) | pass |
| 6 | decode | `8x1547x5696` | 32 | **1.691x** (188.7 us vs 319.1 us `L0`) | **1.435x** (263.7 us vs 378.5 us `tr.L1`) | pass |
| 7 | med prefill | `64x4087x2112` | 64 | **1.973x** (295.9 us vs 583.7 us `tr.L0`) | **1.309x** (345.5 us vs 452.1 us `L1`) | pass |
| 8 | med prefill | `221x6191x256` | 128 | **2.108x** (211.9 us vs 446.8 us `L0`) | **1.264x** (248.9 us vs 314.6 us `L0`) | pass |
| 9 | med prefill | `219x5388x2688` | 128 | **1.127x** (1189.6 us vs 1341.2 us `L1`) | **1.431x** (925.8 us vs 1325.2 us `L0`) | pass |
| 10 | med prefill | `94x8039x4352` | 64 | **1.258x** (1404.4 us vs 1766.6 us `L1`) | **1.732x** (1006.7 us vs 1743.3 us `L0`) | pass |
| 11 | med prefill | `19x5811x6336` | 64 | **1.960x** (559.1 us vs 1095.6 us `tr.L0`) | **1.844x** (563.5 us vs 1039.3 us `tr.L0`) | pass |
| 12 | med prefill | `391x6687x5440` | 32 | **1.029x** (4720.6 us vs 4858.8 us `tr.L0`) | **1.340x** (3640.4 us vs 4877.9 us `tr.L0`) | pass |
| 13 | med prefill | `358x8147x6400` | 128 | **1.119x** (5700.8 us vs 6378.3 us `L0`) | **1.615x** (3955.0 us vs 6385.2 us `L0`) | pass |
| 14 | large prefill | `3843x398x1408` | 64 | **1.156x** (798.9 us vs 923.3 us `L0`) | **1.571x** (573.6 us vs 901.2 us `L1`) | pass |
| 15 | large prefill | `2295x4658x4992` | 32 | **1.010x** (15160.8 us vs 15317.8 us `L1`) | **1.484x** (10314.3 us vs 15305.6 us `L0`) | pass |
| 16 | large prefill | `4019x3686x2048` | 64 | **1.023x** (8555.0 us vs 8753.2 us `L1`) | **1.533x** (5715.1 us vs 8761.8 us `L0`) | pass |
| 17 | large prefill | `619x1183x128` | 128 | **2.450x** (131.5 us vs 322.1 us `L0`) | **4.690x** (75.0 us vs 351.9 us `L0`) | pass |
| 18 | large prefill | `4086x1408x3968` | 128 | **1.046x** (6378.7 us vs 6670.0 us `L0`) | **1.529x** (4357.6 us vs 6663.3 us `L1`) | pass |
| 19 | large prefill | `3525x5572x704` | 64 | **1.017x** (4105.9 us vs 4176.3 us `L1`) | **1.496x** (2786.9 us vs 4170.5 us `L1`) | pass |
| 20 | large prefill | `2135x7612x2240` | 32 | **1.004x** (10485.1 us vs 10531.0 us `L0`) | **1.526x** (6922.4 us vs 10564.1 us `L0`) | pass |

- **`gpu.w4a16` summary**: **20 / 20 wins**, `min = 1.004x`, `median = 1.474x`, **`geomean = 1.636x`**, `max = 4.002x`.
- **`gemm.hetero.w4a16` summary**: **20 / 20 wins**, **`min = 1.264x`**, **`median = 1.552x`**, **`geomean = 1.898x`**, **`max = 4.690x`**.
