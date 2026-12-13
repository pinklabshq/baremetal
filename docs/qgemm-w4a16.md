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

### Metal GPU kernel shootout (P15-pinned batched-CB GPU timestamps, `group_size = 64`, `has_zeros = 1`)

Every candidate below was verified bit-exact (`max_err == 0.0` on exact integer weights and `bound=acc_f32` on fractional weights across `group_size ∈ {32, 64, 128}` and `has_zeros ∈ {0, 1}`) under `MTLMathModeSafe` with strict `float32` accumulation and 64-bit (`ulong`) byte offsets, measured across both hot L2/SLC and rotating `>= 160 MiB` cold-DRAM working sets:

#### 1. Single-token decode (`M = 1`)

| Shape (`1xNxK`) | Old `qgemv_m1_4r` hot / cold | **Winner `qgemv_m1_2r` hot / cold (cold GB/s)** | Rejected variants (cold us) |
| --- | ---: | --- | --- |
| `1x256x4096` | `6.38 / 7.91 us` | **`3.95 / 5.12 us` (`112.0 GB/s`, `tg=64`, 1.55x)** | `4r_4sg` (`7.81`), `h8r_2sg` (`8.78`), `gstep_2r_2sg` (`5.17`), `h2r_2sg_u2` (`5.74`) |
| `1x2048x2048` | `10.98 / 12.41 us` (`4r`) | **`7.98 / 10.62 us` (`213.7 GB/s`, `tg=64`, 1.17x)** | `2r_4sg` (`11.14`) |
| `1x16384x2048` | `64.45 / 73.99 us` (`4r`) | **`60.99 / 70.96 us` (`255.4 GB/s`, `tg=64`, 1.04x)** | `2r_4sg` (`72.01`) |
| `1x2048x8192` | `32.19 / 46.38 us` (`4r`) | **`28.51 / 38.25 us` (`237.0 GB/s`, `tg=128`, 1.21x)** | `2r_2sg` (`39.29`) |
| `1x4096x4096` | `23.27 / 39.32 us` | **`26.25 / 35.90 us` (`252.4 GB/s`, `tg=128`, 1.10x)** | `4r_4sg` (`39.98`), `h8r_2sg` (`42.14`), `gstep_2r_4sg` (`39.88`), `1r_4sg` (`40.29`) |
| `1x14336x4096` | `126.19 / 124.55 us` | **`122.56 / 122.75 us` (`258.2 GB/s`, `tg=128`, 1.015x)** | `4r_4sg` (`126.52`), `h8r_2sg` (`129.51`), `gstep_2r_4sg` (`124.63`), `h2r_2sg_u2` (`125.34`) |
| `1x28672x4096` | `244.37 / 243.68 us` | **`239.35 / 239.73 us` (`264.4 GB/s`, `tg=128`, 1.016x)** | `4r_4sg` (`244.55`), `h8r_2sg` (`251.82`), `gstep_2r_4sg` (`242.08`) |
| `1x128256x2048` | `532.93 / 529.23 us` | **`532.80 / 533.26 us` (`266.0 GB/s`, `tg=64`, tie)** | `2r_4sg` (`538.41`), `h8r_2sg` (`555.62`), `gstep_2r_2sg` (`536.06`) |
| `1x128256x4096` | `1075.56 / 1068.50 us` | **`1057.59 / 1056.98 us` (`268.2 GB/s`, `tg=128`, 1.011x)** | `4r_4sg` (`1066.84`), `h8r_2sg` (`1082.97`), `gstep_2r_4sg` (`1063.29`), `h2r_2sg_u2` (`1169.55`) |

- **Why `qgemv_m1_2r` wins**: hoisting per-row pointers (`w0/w1`, `s0/s1`, `z0/z1`), packing activations in `half4` (`8` values/iter via `uint4` contiguous 512 B warp-coalesced loads), and cutting rows/simdgroup from 4 to 2 doubles grid parallelism across small/medium projections (`+10%–55%`) while cutting live register pressure and lifting `1x128256x4096` to **`268.2 GB/s`** (**98.2%** of M4 Pro hardware DRAM peak). Selecting `tg=64` for `K < 4096 || N <= 512` and `tg=128` otherwise (via `[[simdgroups_per_threadgroup]]`) captures both short-`K` 1B/3B shapes (`1x128256x2048` at `266 GB/s`) and `K >= 4096` 8B shapes cleanly.
- **Why rejected `M = 1` variants lost**: group-stepped `gstep` broke 512 B warp coalescing into strided loads (`39.88 vs 35.90 us` on `4096^2`) and idled half the simdgroup when `K/gs < 32`; `4+4` 8-row streaming (`h8r_2sg`) raised register pressure and reduced active warps (`42.14 us` on `4096^2`, `555.6 us` on `128256x2048`).

#### 2. Batched decode (`M = 2..4`, `M = 5..8`, `M = 9..16`) & small-grid prefill (`M = 17..32`)

| Tier / Shape | Old kernel hot / cold | **Winner hot / cold (cold metric)** | Speedup vs old | Rejected variants (cold us) |
| --- | ---: | --- | ---: | --- |
| **`M = 2..4`** (`qgemv_mbatch_2r`: 2 rows/sg, `uint4`, single weight unpack across named `a00..a13`) | | | | |
| `2x4096x4096` | `47.35 / 49.97 us` | **`38.22 / 45.81 us` (`198.2 GB/s`)** | **1.09x** | `1sg_16x64_cm` MMA (`72.39`), `1sg_8x32x32` MMA (`113.05`) |
| `3x4096x4096` | `60.02 / 62.73 us` | **`46.75 / 49.83 us` (`182.5 GB/s`)** | **1.26x** | `1r_2sg_u4` (`54.00`), redundant-unpack `2r_2sg` (`63.62`) |
| `4x4096x4096` | `69.28 / 74.22 us` | **`56.11 / 58.63 us` (`155.4 GB/s`)** | **1.27x** | `1r_2sg_u4` (`67.46`), `1sg_16x64_cm` MMA (`73.41`), `4r_2sg` (`83.10`) |
| `4x14336x4096` | `229.63 / 229.90 us` | **`165.63 / 164.51 us` (`193.3 GB/s`)** | **1.40x** | `1r_4sg_u4` (`192.23`), `1sg_16x64_cm` (`205.23`), `1sg_8x32x32` (`219.64`) |
| `4x128256x2048` | `1037.87 / 1038.19 us` | **`709.07 / 709.15 us` (`201.1 GB/s`)** | **1.46x** | `1r_4sg_u4` (`824.50`), `1sg_16x64_cm` (`726.67`), `1sg_8x32x32` (`738.18`) |
| **`M = 5..8`** (`qgemm_8x32x64`: 2 sg, `8x32x64` 1-stage row-major `bs`, `uint4` loads, 4.48 KiB smem) | | | | |
| `5x4096x4096` | `90.56 / 100.66 us` | **`74.32 / 79.38 us` (`2.11 TF`)** | **1.27x** | `1sg_32x32_cm` (`119.94`), `2sg_32x64_cm` (`84.08`), `4sg_64x64_cm` (`91.17`) |
| `7x4097x4096` | `90.24 / 108.58 us` | **`72.99 / 78.05 us` (`3.01 TF`)** | **1.39x** | `1sg_32x32_cm` (`127.32`), `2sg_32x64_cm` (`85.28`), `2sg_64x32_cm` (`155.57`) |
| `8x4096x4096` | `92.58 / 101.16 us` | **`74.84 / 80.24 us` (`3.35 TF`)** | **1.26x** | `1sg_32x32_cm` (`118.86`), `1sg_32x32_cm2` (`141.36`), `1sg_32x64_cm` (`139.93`) |
| `8x14336x4096` | `282.33 / 285.31 us` | **`212.85 / 214.47 us` (`4.38 TF`)** | **1.33x** | `1sg_32x32_cm` (`227.02`), `2sg_32x64_cm` (`226.96`), `1sg_16x64_cm` (`246.33`) |
| `8x128256x2048` | `912.67 / 916.04 us` | **`759.19 / 758.21 us` (`5.54 TF`)** | **1.21x** | `2sg_32x64_cm` (`809.37`), `4sg_64x64_cm` (`839.74`), `1sg_32x64_cm` (`1083.95`) |
| `8x128256x4096` | `2029.54 / 2035.63 us` | **`1536.83 / 1533.67 us` (`5.48 TF`)** | **1.33x** | `1sg_32x32_cm` (`1571.68`), `2sg_32x64_cm` (`1615.25`), `1sg_32x32_cm2` (`2755.00`) |
| **`M = 9..16`** (`qgemm_16x32x64` 2-sg for `N < 32768`; `qgemm_16x32x32_1sg` 1-sg for `N >= 32768`) | | | | |
| `9x4096x4096` | `223.87 / 226.80 us` | **`124.79 / 128.27 us` (`2.35 TF`)** | **1.77x** | `1sg_32x32_cm` (`177.17`), `2sg_32x64_cm` (`132.65`), `2sg_64x32_cm` (`175.47`) |
| `16x4096x4096` | `224.71 / 227.05 us` | **`126.12 / 131.38 us` (`4.09 TF`)** | **1.73x** | `1sg_32x32_rm` (`174.03`), `1sg_16x64_cm` (`149.63`), `2sg_32x64_cm` (`135.25`) |
| `16x14336x4096` | `660.82 / 660.61 us` | **`364.58 / 363.60 us` (`5.17 TF`)** | **1.82x** | `1sg_32x32_rm` (`380.27`), `2sg_32x64_cm` (`387.38`), `1sg_16x64_cm` (`452.51`) |
| `16x128256x2048` | `2724.83 / 2725.75 us` | **`1200.85 / 1200.42 us` (`7.00 TF`)** | **2.27x** | `1sg_32x32_cm` (`1219.90`), `2sg_32x64_rm` (`1335.50`), `2sg_64x32_cm` (`1279.75`) |
| **`M = 17..32` & small-grid** (`qgemm_32x32x32`: 4 sg, `32x32x32` 1-stage row-major `bs`, `uint2`, 4.86 KiB smem) | | | | |
| `24x4096x4096` | `224.61 / 227.21 us` | **`203.34 / 205.97 us` (`3.91 TF`)** | **1.10x** | `32x32_cm1` (`219.60`), `32x32_cm2` (`225.39`), `32x64_rm1` (`234.84`) |
| `32x4096x4096` | `224.94 / 227.67 us` | **`203.38 / 207.07 us` (`5.19 TF`)** | **1.10x** | `32x32_cm1` (`220.18`), `32x32_cm2` (`225.75`), `32x32_k64_rm1` (`216.55`) |
| `32x14336x4096` | `666.65 / 667.08 us` | **`622.95 / 624.52 us` (`6.02 TF`)** | **1.07x** | `32x32_cm2` (`650.09`), `32x32_cm1` (`660.75`), `32x32_k64_rm1` (`625.83`) |
| `128x1024x2048` | `115.04 / 115.90 us` | **`104.46 / 104.98 us` (`5.11 TF`)** | **1.10x** | `32x32_cm1` (`111.45`), `32x32_cm2` (`114.32`), `32x64_rm1` (`117.24`) |
| `128x2048x2048` | `197.34 / 198.21 us` | **`182.48 / 183.55 us` (`5.85 TF`)** | **1.08x** | `32x32_cm1` (`192.73`), `32x32_cm2` (`194.06`), `32x64_rm1` (`190.82`) |

#### 3. Large prefill probe (`qgemm_64x64x32` single-stage row-major, 9.73 KiB smem — 14 / 14 strict wins)

| Shape (`MxNxK`, `gs/hz`) | Old `qgemm_64x64x16` (2-stage) | `64x64x32` col-major (rejected) | **Winner `qgemm_64x64x32` (1-stage rm)** | Gain vs old |
| --- | ---: | ---: | ---: | ---: |
| `512x4096x4096` (`64/1`) | `2.42 ms` (`7.09 TF`) | `2.42 ms` (`7.11 TF`) | **`2.37 ms` (`7.24 TF`)** | **+2.1%** |
| `2048x4096x4096` (`64/1`) | `9.44 ms` (`7.28 TF`) | `9.36 ms` (`7.34 TF`) | **`9.20 ms` (`7.47 TF`)** | **+2.6%** |
| `4096x4096x4096` (`64/1`) | `18.74 ms` (`7.33 TF`) | `18.57 ms` (`7.40 TF`) | **`18.25 ms` (`7.53 TF`)** | **+2.7%** |
| `4096x14336x4096` (`64/1`) | `65.45 ms` (`7.35 TF`) | `64.78 ms` (`7.43 TF`) | **`63.65 ms` (`7.56 TF`)** | **+2.8%** |
| `4097x4097x4096` (`64/1`) | `19.40 ms` (`7.09 TF`) | `19.22 ms` (`7.16 TF`) | **`18.88 ms` (`7.28 TF`)** | **+2.8%** |
| `512x4096x128` (`64/1`) | `0.09 ms` (`5.89 TF`) | — | **`0.09 ms` (`6.27 TF`)** | **+6.5%** |
| `4096x4096x4096` (`32/1`) | `19.11 ms` (`7.19 TF`) | — | **`18.38 ms` (`7.48 TF`)** | **+4.0%** |
| `4096x4096x4096` (`128/0`) | `18.60 ms` (`7.39 TF`) | — | **`18.20 ms` (`7.55 TF`)** | **+2.2%** |

- **Two decisive Apple G16 GPU findings across all MMA tiers**:
  1. **Row-major `bs` beats col-major `bs` + `simdgroup_load(..., transpose=true)` by `2%–5%`** across every tile size (`8x32x64`, `16x32x64`, `16x32x32_1sg`, `32x32x32`, `64x64x32`). Keeping `bs` row-major (`[BK][BN+8]`) allows non-transposed `simdgroup_load` directly into MMA operands.
  2. **Single-stage `BK = 32` / `BK = 64` beats 2-stage double-buffered `BK = 16` / `BK = 32`** by halving `K`-loop barrier/overhead count, widening global weight loads (`uint2`/`uint4` = 16–32 contiguous weights per thread), hoisting `(s2, b2)` once per group, and keeping threadgroup memory compact (`3.84–9.73 KiB`) for high occupancy.
  3. **Shader precision note**: `MTLCompileOptions.mathMode = MTLMathModeSafe` is required so the compiler never distributes `scale` across `(as_type<half2>(...) + b2) * s2`, preserving bit-exact `MPSGraph` dequantization parity at up to **`7.56 TFLOPS`** standalone GPU.

#### Final GPU dispatch table (`src/gpu_qgemm.m`)

| Condition | Kernel | Threads / TG | Tile (`BM x BN x BK`) | Smem |
| --- | --- | ---: | --- | ---: |
| `M == 1` | `qgemv_m1_2r` | `64` (`K < 4096 \|\| N <= 512`), else `128` | `1 x 4/8 x 1024` (`uint4`) | `0 B` |
| `M <= 4` | `qgemv_mbatch_2r` | `64` (`N <= 4096`), else `128` | `M x 4/8 x 1024` (`uint4`) | `0 B` |
| `M <= 8` | `qgemm_8x32x64` | `64` (`2` sg) | `8 x 32 x 64` 1-stage rm | `4.48 KiB` |
| `M <= 16 && N >= 32768` | `qgemm_16x32x32_1sg` | `32` (`1` sg, `simdgroup_barrier`) | `16 x 32 x 32` 1-stage rm | `3.84 KiB` |
| `M <= 16` | `qgemm_16x32x64` | `64` (`2` sg) | `16 x 32 x 64` 1-stage rm | `5.50 KiB` |
| `M <= 32 \|\| N <= 64 \|\| blocks64 < 40` | `qgemm_32x32x32` | `128` (`4` sg) | `32 x 32 x 32` 1-stage rm | `4.86 KiB` |
| Otherwise | `qgemm_64x64x32` | `128` (`4` sg) | `64 x 64 x 32` 1-stage rm | `9.73 KiB` |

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
  - Lazy Metal pipeline compilation (`build_pipeline_set` in `src/gpu_qgemm.m`) uses a C11 `_Atomic int` acquire/release fast path guarding a per-handle `pthread_mutex_t` cold path, eliminating data races when multiple threads call `bm_gpu_qgemm_encode` concurrently on a shared handle without a prior `bm_gpu_qgemm_prepare`, with zero mutex overhead on the hot path.
  - `tests/test_qgemm.m` verifies exact (`tol = 0.0`) and `acc_f32` parity across all dispatch tiers and edge boundaries (`M = 1..65`, odd `N` from `1` to `4097`, `K = 32..2048`, `gs = 32/64/128`, `has_zeros = 0/1`), strict canceling `float32` `K = 4096` accumulation across every tier, `128,256`-vocab LM-head `MPSGraph` parity (`1x128256x2048`, `8x128256x2048`, `16x32769x128`), and 6-thread barrier-synchronized concurrent shared-handle `bm_gpu_qgemm_encode` without prior `prepare`.
  - `tests/check_streaming.sh` verifies `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and all test binaries including `test_qgemm`.
  - ThreadSanitizer (`TSAN_OPTIONS=halt_on_error=1`) passes both `test_qgemm` and `qgemm_hw` with `0` data races.

---

## 4. Head-to-head results vs Apple `MPSGraph` (`--reps 12 --sweeps 5 --cold`)

All three cases run with `group_size = 64` affine `uint4` zero-points, strict `bound=acc_f32` verification (`256` sampled entries including all 4 corners + negative corruption self-check, plus full `1,048,576`-element exact 3-split probe on `1024^3` / `2048x4096x4096` for `gemm.hetero.w4a16`). Every shape below passed `check=pass`.

> **Note on `MPSGraph` `gpu_ns`:** For large outputs (`4096x4096x4096`, `4096x14336x4096`, `4097x4097x4096`), `MPSCommandBuffer` internally splits execution across multiple command buffers, so the root command buffer's `GPUEndTime - GPUStartTime` reports `~0 us`. Wall time (`base_ns` vs `ours_ns`) is therefore the primary metric throughout.

### 4.1 Standalone Metal GPU (`gpu.w4a16`) — 12 / 12 wins

| Shape (`MxNxK`) | Fastest Apple base | Base hot | Ours hot | Hot ratio | Interleaved A/B vs prev | Base cold | Ours cold | Cold ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1x4096x4096` | `mpsgraph.tr.L0/L1/L0` | 0.449 ms | **0.104 ms** | **4.337x** | **1.051x** (`98.1 -> 93.4 us`) | 0.446 ms | **0.120 ms** | **3.728x** |
| `1x14336x4096` | `mpsgraph.tr.L1/L0/tr.L0` | 1.314 ms | **0.197 ms** | **6.688x** | **1.024x** (`200.1 -> 195.4 us`) | 1.311 ms | **0.212 ms** | **6.170x** |
| `8x4096x4096` | `mpsgraph.L1/L0` | 0.464 ms | **0.147 ms** | **3.158x** | **1.126x** (`163.9 -> 145.6 us`) | 0.472 ms | **0.167 ms** | **2.823x** |
| `8x14336x4096` | `mpsgraph.L1/tr.L1/tr.L0` | 1.341 ms | **0.288 ms** | **4.661x** | **1.179x** (`341.8 -> 289.8 us`) | 1.329 ms | **0.307 ms** | **4.331x** |
| `16x4096x4096` | `mpsgraph.tr.L0/L0/L1` | 0.536 ms | **0.200 ms** | **2.672x** | **1.463x** (`297.9 -> 203.6 us`) | 0.532 ms | **0.220 ms** | **2.415x** |
| `32x4096x4096` | `mpsgraph.tr.L1/tr.L0/L0/L1` | 0.592 ms | **0.291 ms** | **2.034x** | **1.086x** (`300.7 -> 277.0 us`) | 0.664 ms | **0.346 ms** | **1.920x** |
| `512x4096x4096` | `mpsgraph.L1/L0` | 2.827 ms | **2.457 ms** | **1.151x** | **1.020x** (`2.504 -> 2.455 ms`) | 2.802 ms | **2.465 ms** | **1.137x** |
| `4096x4096x4096` | `mpsgraph.L0/L1` | 20.216 ms | **18.359 ms** | **1.101x** | **1.028x** (`18.870 -> 18.355 ms`) | 20.184 ms | **18.345 ms** | **1.100x** |
| `4097x4097x4096` | `mpsgraph.L0` | 19.547 ms | **18.991 ms** | **1.029x** | **1.029x** (`19.534 -> 18.985 ms`) | 19.534 ms | **18.979 ms** | **1.029x** |
| `1x128256x2048` | `mpsgraph.L1/tr.L0/L0` | 5.530 ms | **0.629 ms** | **8.789x** | `1.000x` (`617.7 -> 617.6 us`, 97.5% DRAM) | 5.494 ms | **0.630 ms** | **8.714x** |
| `8x128256x2048` | `mpsgraph.L0/tr.L1/tr.L0` | 5.570 ms | **0.852 ms** | **6.536x** | **1.170x** (`991.6 -> 847.2 us`) | 5.538 ms | **0.860 ms** | **6.439x** |
| `16x128256x2048` | `mpsgraph.tr.L1/tr.L0` | 10.095 ms | **1.286 ms** | **7.850x** | **2.191x** (`2.816 -> 1.285 ms`) | 10.109 ms | **1.297 ms** | **7.796x** |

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

### 4.3 Whole-Machine Baremetal (`gemm.hetero.w4a16`) — 11 / 11 wins

| Shape (`MxNxK`) | Fastest Apple base | Base hot | Ours hot | Hot ratio | Ours perf (wall) | Base cold | Ours cold | Cold ratio |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `1x4096x4096` | `mpsgraph.L0/L1` | 0.448 ms | **0.104 ms** | **4.328x** | 87.5 GB/s | 0.449 ms | **0.117 ms** | **3.835x** |
| `1x14336x4096` | `mpsgraph.L0/L1/tr.L1` | 1.306 ms | **0.197 ms** | **6.638x** | 161.1 GB/s | 1.303 ms | **0.214 ms** | **6.079x** |
| `8x4096x4096` | `mpsgraph.L0/L1` | 0.462 ms | **0.148 ms** | **3.122x** | 1.81 TF | 0.472 ms | **0.168 ms** | **2.811x** |
| `8x14336x4096` | `mpsgraph.tr.L0/L0/tr.L1` | 1.327 ms | **0.291 ms** | **4.564x** | 3.23 TF | 1.320 ms | **0.307 ms** | **4.298x** |
| `16x4096x4096` | `mpsgraph.L1/L0` | 0.536 ms | **0.201 ms** | **2.672x** | 2.67 TF | 0.520 ms | **0.221 ms** | **2.352x** |
| `32x4096x4096` | `mpsgraph.tr.L0/tr.L1` | 0.578 ms | **0.279 ms** | **2.071x** | 3.85 TF | 0.583 ms | **0.298 ms** | **1.956x** |
| `512x4096x4096` | `mpsgraph.L0/L1` | 2.827 ms | **1.777 ms** | **1.591x** | **9.67 TF** | 2.808 ms | **1.776 ms** | **1.581x** |
| `4096x4096x4096` | `mpsgraph.L0` | 20.210 ms | **12.450 ms** | **1.623x** | **11.04 TF** | 20.235 ms | **12.465 ms** | **1.623x** |
| `4097x4097x4096` | `mpsgraph.L0/L1` | 19.541 ms | **12.725 ms** | **1.536x** | **10.80 TF** | 19.532 ms | **12.717 ms** | **1.536x** |
| `1x128256x2048` | `mpsgraph.tr.L0/L1/L0` | 5.382 ms | **0.612 ms** | **8.790x** | 231.7 GB/s (GPU `555 us`) | 5.369 ms | **0.628 ms** | **8.545x** |
| `8x128256x2048` | `mpsgraph.L0/tr.L1/L1` | 5.491 ms | **0.841 ms** | **6.529x** | **4.99 TF** (wall) | 5.452 ms | **0.856 ms** | **6.372x** |

*Whole-machine prefill now crosses **`11.04 TFLOPS`** on `4096x4096x4096` (**`1.623x`** vs Apple `MPSGraph`) and **`10.80 TFLOPS`** on ragged `4097x4097x4096` (**`1.536x`**), while GPU-routed decode reaches **`8.790x`** on `1x128256x2048` and **`6.529x`** on `8x128256x2048`.*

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
