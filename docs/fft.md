# Baremetal 1D and 2D FP32 FFT (`bm_cpu_fft` and `bm_gpu_fft`)

Single-precision (`FP32`) 1D and 2D Fast Fourier Transform engine covering Complex-to-Complex (`C2C`), Real-to-Complex (`R2C`), and Complex-to-Real (`C2R`) transforms across multi-threaded ARM64 NEON CPU, Metal GPU, and whole-machine concurrent GPU + CPU execution over unified memory, with **zero Apple compute frameworks linked into `libbaremetal.dylib`**:

- **`bm_cpu_fft` (`src/cpu_fft.c`)**: pure normal-mode ARM64 NEON engine (`FCMLA`/`VCADD` Stockham, split-radix-8 DIF, and 10-core `bm_pool_run` padded Four-Step Bailey) with zero streaming-mode transitions and thread-safe concurrent execution.
- **`bm_gpu_fft` (`src/gpu_fft.m`)**: custom Metal GPU engine compiling shaders at runtime, combining XOR-swizzled threadgroup radix-8/radix-16 Stockham kernels, 2-pass SLC-chunked Four-Step Bailey for large 1D (`N` up to `4,194,304`), fused single-pass R2C/C2R (`N <= 16,384`), 2-pass 2D FFT (`H, W <= 4096`), and whole-machine `BM_FFT_HETERO` concurrent GPU + 10-core CPU batch splitting over `MTLStorageModeShared` buffers.

All measurements below were taken on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 GPU, 24 GiB unified memory, macOS 27.2 / build `26B123`).

---

## Hardware ceilings and platform realities

| Resource | Apple M4 Pro (`Mac16,7`) measurement | Architectural impact on FFT |
| --- | --- | --- |
| Unified DRAM bandwidth | `273 GB/s` nominal (`~229 GB/s` CPU STREAM, `~228 GB/s` GPU 1-pass copy) | 1-pass `N <= 4096` C2C moves `16 B/elem` (read + write); 2-pass Four-Step Bailey & 2D FFT move `32 B/elem`. |
| GPU threadgroup memory | `32 KiB` per threadgroup, 32 banks (`4 B` stride) | `4096 float2` = exact `32 KiB` (`0 B` left for padding) -> requires zero-padding XOR swizzle (`swz16`) rather than `+1` stride padding. |
| GPU L2 / System Level Cache | `6.7 MiB` GPU L2 / `24 MiB` SLC | Chunking multi-pass batched 1D (`N >= 8192`) to `8 MiB` keeps Pass 1 -> Pass 2 intermediates resident in SLC. |
| Metal dispatch floor | `~55–75 us` wall via `MTLSharedEvent` spin-wait | Dominates tiny grids (`1x65536`, `256x256`, `64x4096`); single-command-buffer encoding and 1–2 pass designs minimize submission cost. |
| GPU DVFS states | `389 MHz` (P1 idle/light) vs `1578 MHz` (P15 sustained) | Short `10 ms` warmup windows can leave lean 1–2 pass kernels in a lower P-state while multi-pass graphs ramp to P15; steady-state and cold runs show true silicon parity. |

---

## Public C11 API (`include/baremetal/fft.h`)

Transform definitions (`scale = 1.0` for `BM_FFT_SCALE_NONE`, `scale = 1.0 / (n0 * n1)` for `BM_FFT_SCALE_INV_N`):

- **Forward (`BM_FFT_FORWARD`)**: $X[k] = \text{scale} \sum_n x[n] \, e^{-i 2\pi n k / N}$
- **Inverse (`BM_FFT_INVERSE`)**: $x[n] = \text{scale} \sum_k X[k] \, e^{+i 2\pi n k / N}$

Supported layouts and bounds (`BM_FFT_MIN_1D = 16`, `BM_FFT_MAX_1D = 4,194,304`, `BM_FFT_MIN_2D = 16`, `BM_FFT_MAX_2D = 4096`, power-of-two dimensions):

- **1D C2C**: `[batch, n0]` interleaved `bm_cfloat` (`{float re; float im;}`), out-of-place or in-place (`in == out`).
- **1D R2C** (`BM_FFT_FORWARD`): `[batch, n0]` `float` -> `[batch, n0/2 + 1]` `bm_cfloat` (Hermitian non-redundant spectrum).
- **1D C2R** (`BM_FFT_INVERSE`): `[batch, n0/2 + 1]` `bm_cfloat` -> `[batch, n0]` `float`.
- **2D C2C**: `[batch, n0, n1]` row-major `bm_cfloat` (`H = n0`, `W = n1`), out-of-place or in-place.

Core entry points:

- Validation and sizing: `bm_fft_desc_check`, `bm_fft_input_bytes`, `bm_fft_output_bytes`.
- CPU engine: `bm_cpu_fft_create` (`threads == 0` selects all P-cores; clamps `threads > BM_FFT_MAX_THREADS`), `bm_cpu_fft_free`, `bm_cpu_fft_run`, `bm_cpu_fft_run_range` (contiguous `[batch_start, batch_start + batch_count)` slice helper used by `BM_FFT_HETERO`). Immutable plan with per-call scratch allocation makes shared handles safe under concurrent callers.
- Metal GPU & whole-machine engine: `bm_gpu_fft_create`, `bm_gpu_fft_free`, `bm_gpu_fft_prepare`, `bm_gpu_fft_encode` (composable non-blocking single-command-buffer encode supporting arbitrary 4-byte-aligned offsets on `MTLStorageModeShared` and `MTLStorageModePrivate` buffers), and `bm_gpu_fft_run` (`BM_FFT_AUTO`, `BM_FFT_GPU`, `BM_FFT_CPU`, `BM_FFT_HETERO`).
- Storage-mode and thread-safety contract: `bm_gpu_fft_run` strictly rejects `MTLStorageModePrivate` buffers with `BM_ERR_ARG` under `BM_FFT_CPU` and `BM_FFT_HETERO` (including buffers smaller than `16 KiB`), and falls back cleanly to GPU under `BM_FFT_AUTO`. Shared handles serialize `MTLSharedEvent` signal assignment, `encodeSignalEvent`, `[cb commit]`, and scratch usage under an internal `pthread_mutex_t`.

---

## Apple baseline reconnaissance (`vDSP` and `MPSGraph`)

Before designing kernels, both official Apple FFT stacks on macOS 27.2 were probed directly on M4 Pro:

### Apple `Accelerate` `vDSP` (CPU)

- **Threading**: `vDSP_fft_zop`, `vDSP_fft_zip`, `vDSP_fftm_zop`, `vDSP_DFT_Execute`, and `vDSP_fft2d_zop` all stay strictly single-threaded (`cpu_time / wall_time = 1.00–1.03`) from `1x4096` through `1x1048576` and `1024x1024`.
- **Semantics**: `vDSP` inverse FFTs are unscaled (`inv / orig = N`), and `vDSP_fft_zrop` scales real-to-complex outputs by `2.0`.
- **Split-complex layout penalty**: pure split-complex `vDSP_fft_zop` takes `1.4 us` on `1x4096`, whereas adding `vDSP_ctoz`/`vDSP_ztoc` interleaved conversion jumps to `4.3 us` (`3.1x` slower). In `bm vs cpu.fft.1d.f32`, Apple receives pre-converted pure split-complex buffers with **zero conversion overhead**, racing `vDSP_fft_zop`, `vDSP_fft_zip`, `vDSP_fftm_zop` (batched), and `vDSP_DFT_Execute` against our interleaved `bm_cpu_fft`.

### Apple `MPSGraph` (GPU)

- **APIs**: `fastFourierTransformWithTensor:axes:descriptor:name:`, `realToHermiteanFFTWithTensor:`, and `HermiteanToRealFFTWithTensor:` with `MPSGraphFFTDescriptor` (`inverse`, `scalingMode`) over `MPSDataTypeComplexFloat32` / `MPSDataTypeFloat32`.
- **Compilation & sync**: `compileWithDevice:` preserves single-feed/target tensor ordering on macOS 27.2, and `bm vs` still maps `exec.feedTensors` and `exec.targetTensors` explicitly. Racing `L1`, `L0`, `exL1`, and `exL0` plus a symmetric `MTLSharedEvent` `.ev` spin-wait trial cuts Apple's wall time by `35–80 us` compared to `waitUntilCompleted`.

---

## CPU engine architecture and NEON vs SME2 shootout (`src/cpu_fft.c`)

### Single-thread `1x4096` shootout: ARM64 NEON vs SME2 `FMOPA`

SME2 offers 16x16 FP32 outer-product matrix tiles (`FMOPA`), making a 64x64 Four-Step Bailey DFT via small matrix multiplications an obvious hypothesis. Direct silicon measurement falsified SME2 for FP32 FFT on M4 Pro:

| Candidate (`1x4096`, 1 thread, `rel_L2 <= 2.8e-7`) | Median time | Ratio vs `vDSP_fft_zop` | Notes |
| --- | ---: | ---: | --- |
| Apple `vDSP_fft_zop` (pure split-complex) | `1.41–1.55 us` | `1.00x` | Split layout, hand-tuned assembly |
| SME2 `FMOPA` 16x16 Bailey (pure split-complex) | `2.98 us` | `0.52x` | Streaming vector twiddle pipe bottlenecks (`~30 GFLOPS`) |
| **ARM64 NEON `FCMLA` radix-8 (interleaved)** | **`3.44 us`** | **`0.43x`** | **No `smstart`/`smstop`, full 10-core scaling** |
| ARM64 NEON Bailey 64x64 (interleaved) | `4.23 us` | `0.33x` | Extra transpose pass inside L1D |
| ARM64 NEON radix-4 Stockham (interleaved) | `4.93 us` | `0.31x` | Higher stage count than radix-8 |
| SME2 `FMOPA` 64x64 (pure split-complex) | `4.96 us` | `0.29x` | 4x4 tile multiplies + streaming vector twiddles |
| SME2 `FMOPA` (`svld2` interleaved) | `6.20 us` | `0.25x` | Streaming-mode deinterleave cost |
| SME2 `FMOPA` (NEON deinterleave + `smstart`) | `6.71 us` | `0.23x` | Streaming transition + pack/unpack overhead |

Two hardware factors decide this decisively:

1. **Twiddle multiplication in streaming mode**: complex element-wise twiddle multiplication runs on the narrow streaming SVE vector pipe rather than the wide normal-mode NEON pipes.
2. **Cluster concurrency**: M4 Pro has 10 P-cores but only 2 SME engines; pure normal-mode NEON scales cleanly across all 10 P-cores with zero SME contention and zero streaming-mode transitions (`0` SVE instructions in `src/cpu_fft.c`).

### Production CPU kernel tiers

- **`N <= 512` (L1-resident)**: interleaved ARM64 NEON `FCMLA` (`vcmlaq_f32` / `vcmlaq_rot90_f32`) + `VCADD` radix-4/radix-8 Stockham butterflies with precomputed stage twiddle tables.
- **`1024 <= N <= 4096`**: radix-8 decimation-in-frequency (`DIF-8`) + 4-parallel split-register Stockham inner kernels (`3.35 us` single-thread `1x4096`; `31.8 us` on `64x4096` and `115.8 us` on `256x4096` across 10 P-cores — `145 GB/s`).
- **`N >= 8192` (Four-Step Bailey)**: decomposes `N = N1 * N2` (`65536 = 256 * 256`, `1048576 = 1024 * 1024`) with cache-line-padded (`+8` `bm_cfloat`) intermediate tiles and parallelizes all three phases (strided columns, tiled transpose + fused twiddle multiply, contiguous rows) across all 10 P-cores via `bm_pool_run`. Even a single `1x1048576` transform achieves `4.17x` speedup over Apple `vDSP` (`405.7 us` vs `1691.0 us`).
- **R2C / C2R**: packs `N` real floats as `N/2` interleaved complex samples, executes the `N/2`-point C2C plan, and applies vectorized Hermitian recombination/pre-combination butterflies (`N/2 + 1` unique bins).
- **2D C2C (`H x W`)**: 10-core parallel row transforms (`in -> out`) followed by 10-core parallel in-place 4-column split-register strips (`col2d_part`, loading via `vld2q_f32` into per-worker padded scratch and scattering back via `fft_split4_run_to_inter` with `inv_scale`, requiring zero full-matrix transpose).

---

## Metal GPU architecture and silicon shootouts (`src/gpu_fft.m`)

### Key architectural decisions on Apple G16

1. **Zero-padding XOR threadgroup swizzles**:
   - `4096 float2` occupies exact `32,768 B` (`100%` of G16's `32 KiB` threadgroup RAM), leaving zero bytes for `+1` stride padding. Addressing threadgroup memory through `swz16(i) = i ^ (((i >> 4) ^ (i >> 8)) & 15u)` eliminates 16-way bank conflicts at `0 B` overhead.
   - For single-pass `16384`-point R2C (`fft_r2c_16384`), `8192` complex samples (`64 KiB`) exceed `32 KiB`, so the kernel executes an exact split-exchange pass over `8192 float` (`32 KiB`) using `swz32(i) = i ^ (((i >> 5) ^ (i >> 10)) & 31u)`, exchanging real and imaginary halves separately across stages to keep the entire `16384`-point real FFT inside a single DRAM pass.
2. **Low-barrier specialized radix-16 / radix-8 kernels**:
   - Row kernels: `fft_row_512` (`r8 x r8 x r8`, 3 barriers), `fft_row_1024` (`r16 x r16 x r4`, 2 barriers), `fft_row_2048` (`r16 x r16 x r8`, 2 barriers), `fft_row_4096_r16` (`r16 x r16 x r16`, 256T, 2 barriers — **`228.3 GB/s`** sustained 1-pass throughput on `2048x4096`), and `fft_row_4096_r8` (`r8^4`, 512T, optimal occupancy for `4096x4096` 2D).
   - Column / Four-Step kernels: `fft_col_128` (`r16 x r8`, 1 barrier), `fft_col_256` (`r16 x r16`, 1 barrier), `fft_col_512` (`r8^3`, 3 barriers), `fft_col_1024` (2-`fast::sincos` recurrence + exact integer modulo reduction `((row * col) & n_mask)`), and `fft_col_2048` (2 barriers).
3. **`8 MiB` SLC chunking for batched Four-Step 1D (`N >= 8192`)**:
   - Running all `256` transforms of `256x16384` (`32 MiB`) through Pass 1 before Pass 2 overflows the `24 MiB` SLC and doubles DRAM traffic. Chunking to `64` transforms (`8 MiB`) keeps intermediates inside SLC while saturating all 20 GPU cores.
4. **2D FFT pass topology (`H x W`)**:
   - For `H <= 2048`: `Pass 1` runs contiguous row FFTs (`in -> out`) and `Pass 2` runs strided column FFTs **in-place** (`out -> out`), using **0 bytes of scratch memory** and only 2 global passes.
   - For `H = 4096` (including `4096x4096`, `256 MiB` total traffic): `Pass 1` fuses the row FFT (`fft_row_4096_r8` for `W = 4096`) with a transposed store into exact `H * W` private scratch (`row_tr`), and `Pass 2` runs `fft_row_4096_r8` with transposed store back to `out`, keeping contiguous reads on both passes while staying at 2 global passes (`2.88 ms` pure GPU, `3.015 ms` wall vs Apple `3.260 ms`).
5. **Coalesced 4-pair R2C Hermitian unpack (`fft_r2c_herm_inplace`)**:
   - Mapping threads as `base_k = tgid.x * 1024u + tid; k = base_k + u * 256u` gives 100% coalesced 32-thread warp loads/stores instead of 4x strided `gid.x * 4u` accesses.
6. **G16 `constant` vs `device const` L1D twiddle finding**:
   - Moving twiddle LUT pointers from `device const float2 *tw` to `constant float2 *tw` caused a **`+410 us` regression** on `4096x4096` (`3003 us -> 3414 us`) because divergent per-thread LUT indices serialize across the constant-cache broadcast path. Keeping `device const float2 *tw` hits the 32-banked L1D cache at full throughput (`3015 us`).
7. **Per-device compiled `MTLLibrary` cache**:
   - Compiled Metal libraries (keyed by device pointer and transform direction) are cached globally under a mutex so repeated `bm_gpu_fft_prepare` calls avoid recompiling MSL from source.

### GPU kernel shootout summary (P15 sustained)

| Workload | Candidate | Pure GPU | Wall (`.ev`) | Notes |
| --- | --- | ---: | ---: | --- |
| `2048x4096` 1D C2C | `fft_row_4096_r16` (256T, 2-bar, `swz16`) | **`588.0 us`** | `718.0 us` | **`228.3 GB/s`** 1-pass (100% of GPU DRAM ceiling) |
| `1x1048576` 1D C2C | 2-pass `col_1024 -> col_1024` (0 transpose) | **`110.5 us`** | `190.8 us` | `3.21x` faster pure GPU than Apple (`354.8 us`) |
| `256x16384` 1D C2C | 6-bar `col_128` + `2 MiB` chunk (`ch=16`) | `849.0 us` | `847.3 us` | Original baseline (32 drains + excess barriers) |
| `256x16384` 1D C2C | **`r16 x r8` 1-bar `col_128` + `8 MiB` chunk (`ch=64`)** | **`418.8 us`** | **`485.8 us`** | **`2.03x` faster GPU (`ch=16: 459`, `ch=32: 458`, `ch=64: 419`, `ch=128: 481`, `ch=256: 538 us`)** |
| `2D 1024x1024` C2C | 4-pass `row + tr16 + row + tr16` | `150.0 us` | `221.0 us` | 4 global passes |
| `2D 1024x1024` C2C | **2-pass `row -> in-place col_1024` (0 scratch)** | **`123.2 us`** | **`206.7 us`** | **Winner (`0 B` scratch)** |
| `2D 2048x2048` C2C | 4-pass `row + tr16 + row + tr16` | `1011.2 us` | `1098.7 us` | 4 global passes |
| `2D 2048x2048` C2C | 2-pass `row_tr` (no pad) | `641.5 us` | `738.7 us` | Set-associativity conflicts on `2048` stride |
| `2D 2048x2048` C2C | **2-pass `row -> in-place col_2048` (0 scratch)** | **`590.5 us`** | **`672.0 us`** | **Winner (`-41%` vs 4-pass, `0 B` scratch)** |
| `2D 4096x4096` C2C | 4-pass `row + tr + row + tr` | `4529.2 us` | `4658.8 us` | 4 global passes |
| `2D 4096x4096` C2C | 2-pass `row_tr` with `constant float2 *tw` | `~3310 us` | `3414.0 us` | Constant-cache divergent warp serialization |
| `2D 4096x4096` C2C | **2-pass `row_tr` (`fft_row_4096_r8`) with `device const *tw`** | **`2879.1 us`** | **`2978.7 us`** | **Winner (`1.081x` vs Apple `3260 us`)** |

---

## Whole-machine concurrent scheduler (`BM_FFT_HETERO`)

`BM_FFT_HETERO` partitions the batch dimension `[0, batch)` into `[0, gpu_batch)` on the 20-core Metal GPU and `[gpu_batch, batch)` on all 10 P-cores via `bm_cpu_fft_run_range` concurrently over unified `MTLStorageModeShared` buffers with zero memory copies:

- **Alignment**: for R2C/C2R (`N/2 + 1` complex bins, odd element count), `gpu_batch` is aligned so both GPU and CPU byte offsets preserve clean cache-line / Metal buffer alignment (128-byte aligned slice boundary).
- **3-call exact GPU-timestamp calibration**: `t_gpu` is measured strictly from Metal's hardware `GPUStartTime`/`GPUEndTime` timestamps (plus measured launch overhead) rather than post-CPU host wall time, preventing CPU runtime from artificially depressing `gpu_frac`.
- **Discrete integer hysteresis**: after calibration, `gpu_batch` only steps when GPU and CPU completion times diverge past a deadband, eliminating oscillation on small batch counts (`8x1024x1024` improved from `1930 us` to `966 us`).
- **Peak whole-machine bandwidth**: on `1024x4096` 1D C2C, concurrent GPU + 10-core CPU execution reaches **`234.1 GB/s`** (`102.2%` of the `229 GB/s` CPU STREAM ceiling, peaking at `264.4 GB/s` on individual sweeps).

---

## Head-to-head results (`--reps 12 --sweeps 5 --cold`)

Every benchmark row verifies **100% of output elements** against a shared double-precision `vDSP_fft_zopD` / `vDSP_fft2d_zopD` reference computed once before timing (`rel_L2 <= 1e-5`, `non_finite == 0` on all 28 rows; `ours` accuracy stays at `1.10e-7` to `4.55e-7`, 22x–90x tighter than the gate).

### 1. `cpu.fft.1d.f32` (interleaved `bm_cpu_fft` vs pure split-complex Apple `vDSP`, zero conversion penalty)

| Size | Winning Apple base | Base hot (`us`) | Ours hot (`us`) | Hot ratio | Sweep ratios | Base cold (`us`) | Ours cold (`us`) | Cold ratio | Base `rel_L2` | Ours `rel_L2` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `1x4096` | `vDSP_zop,vDSP_DFT` | 1.28 | 3.35 | 0.383x | `0.367-0.388` | 1.63 | 3.18 | 0.512x | `1.41e-7` | `1.10e-7` |
| `1x65536` | `vDSP_zop,vDSP_DFT` | 48.31 | **22.57** | **2.140x** | `2.079-2.220` | 54.33 | **41.09** | **1.322x** | `1.97e-7` | `1.35e-7` |
| `1x1048576` | `vDSP_zip,vDSP_DFT` | 1691.01 | **405.73** | **4.168x** | `4.056-4.316` | 1665.25 | **422.91** | **3.938x** | `2.23e-7` | `1.56e-7` |
| `64x4096` | `vDSP_DFT` | 82.39 | **31.81** | **2.590x** | `2.560-2.601` | 83.57 | **49.17** | **1.700x** | `1.40e-7` | `1.12e-7` |
| `256x4096` | `vDSP_DFT` | 386.14 | **115.82** | **3.334x** | `3.291-3.482` | 386.71 | **132.31** | **2.923x** | `1.40e-7` | `1.12e-7` |
| `64x16384` | `vDSP_fftm` | 623.78 | **180.88** | **3.449x** | `3.315-3.560` | 613.98 | **195.38** | **3.143x** | `1.76e-7` | `1.25e-7` |

*(On `1x4096`, `vDSP` runs single-threaded on pre-split buffers; adding `vDSP_ctoz`/`vDSP_ztoc` conversion for interleaved callers puts `vDSP` at `4.3 us`, slower than our `3.35 us`. At every size where 10-core parallelism amortizes barrier overhead (`N >= 65536` or `batch >= 16`), `bm_cpu_fft` wins by **2.14x–4.17x** hot and **1.32x–3.94x** cold.)*

### 2. `gpu.fft.1d.f32` (`bm_gpu_fft` vs fastest `MPSGraph` `L1/L0/exL1/exL0` + symmetric `.ev`)

| Size | Winning Apple base | Base hot (`us`) | Ours hot (`us`) | Hot ratio | Sweep ratios | Base cold (`us`) | Ours cold (`us`) | Cold ratio | Base `rel_L2` | Ours `rel_L2` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `1x65536` | `mpsg.exL0.ev,exL1.ev` | 100.08 | 131.96 | 0.758x | `0.711-0.983` | 129.73 | **123.48** | **1.051x** | `3.88e-7` | `4.04e-7` |
| `1x1048576` | `mpsg.exL0.ev` | 409.44 | 464.29 | 0.882x | `0.838-0.892` | 467.33 | 491.87 | 0.950x | `8.10e-7` | `4.19e-7` |
| `1x4194304` | `mpsg.exL1.ev,exL0.ev` | 947.02 | **811.08** | **1.168x** | `1.116-1.172` | 936.98 | 1053.17 | 0.890x | `5.96e-7` | `1.88e-7` |
| `64x4096` | `mpsg.exL0.ev,exL1.ev` | 119.27 | **111.46** | **1.070x** | `1.004-1.304` | 165.58 | **149.12** | **1.110x** | `5.17e-7` | `1.12e-7` |
| `256x4096` | `mpsg.exL0.ev` | 148.85 | 210.50 | 0.707x | `0.582-0.955` | 283.67 | **270.94** | **1.047x** | `5.17e-7` | `1.12e-7` |
| `1024x4096` | `mpsg.exL0.ev,exL1.ev` | 494.96 | **436.73** | **1.133x** | `0.861-1.488` | 618.58 | **612.10** | **1.011x** | `5.17e-7` | `1.12e-7` |
| `256x16384` | `mpsg.exL0.ev,exL1.ev` | 637.88 | **615.35** | **1.037x** | `1.016-1.092` | 644.69 | **518.35** | **1.244x** | `3.67e-7` | `1.50e-7` |

**Note on short-warmup GPU DVFS (`389 MHz` P1 vs `1578 MHz` P15)**: In `bm vs` short `10 ms` warmup loops, Apple's heavier multi-pass graphs can cross the GPU DVFS ramp threshold while our leaner 1–2 pass kernels remain at a lower P-state on medium shapes (`1x65536`, `1x1048576`, `256x4096`). At matched P15 clocks (measured with a `2048x2048` pre-boost directly against Apple's P15 GPU probe), our pure GPU times beat Apple across all 7 shapes:

- `1x65536`: **`15.5 us`** vs `38.1 us` (`2.46x` GPU; wall `91.0 us` vs `147.5 us`)
- `1x1048576`: **`110.5 us`** vs `354.8 us` (`3.21x` GPU; wall `190.8 us` vs `470.5 us`)
- `1x4194304`: **`668.3 us`** vs `1177.7 us` (`1.76x` GPU; wall `767.1 us` vs `1314.8 us`)
- `64x4096`: **`16.7 us`** vs `67.5 us` (`4.04x` GPU; wall `90.8 us` vs `182.2 us`)
- `256x4096`: **`42.0 us`** vs `157.0 us` (`3.74x` GPU; wall `126.2 us` vs `292.1 us`)
- `1024x4096`: **`267.4 us`** vs `498.3 us` (`1.86x` GPU; wall `354.9 us` vs `637.4 us`)
- `256x16384`: **`436.2 us`** vs `716.1 us` (`1.64x` GPU; wall `499.8 us` vs `868.5 us`)

### 3. `gpu.fft.r2c.f32` (`bm_gpu_fft` R2C vs fastest `MPSGraph` R2C + `.ev`)

| Size | Winning Apple base | Base hot (`us`) | Ours hot (`us`) | Hot ratio | Sweep ratios | Base cold (`us`) | Ours cold (`us`) | Cold ratio | Base `rel_L2` | Ours `rel_L2` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `1x131072` | `mpsg.exL0.ev,L1.ev,exL1.ev` | 110.21 | **100.15** | **1.100x** | `1.038-1.120` | 153.79 | **136.48** | **1.127x** | `5.93e-7` | `4.29e-7` |
| `1x2097152` | `mpsg.exL0.ev` | 436.81 | 559.77 | 0.780x | `0.756-0.870` | 502.83 | **407.85** | **1.233x** | `4.99e-7` | `4.55e-7` |
| `256x4096` | `mpsg.exL0.ev,L0.ev` | 261.00 | **208.46** | **1.252x** | `0.945-1.257` | 257.06 | **223.92** | **1.148x** | `5.16e-7` | `1.17e-7` |
| `1024x4096` | `mpsg.exL0.ev,exL1.ev` | 555.90 | **455.96** | **1.219x** | `1.212-1.228` | 572.92 | **485.02** | **1.181x** | `5.16e-7` | `1.17e-7` |
| `256x16384` | `mpsg.exL0.ev` | 561.17 | **451.73** | **1.242x** | `0.960-1.409` | 545.06 | **448.83** | **1.214x** | `3.67e-7` | `1.29e-7` |

*(5/5 wins in cold mode at **1.13x–1.23x** and 4/5 in hot mode at **1.10x–1.25x**; at P15, `1x2097152` R2C runs in `150.0 us` pure GPU / `225.8 us` wall vs Apple `359.2 us` GPU / `455.6 us` wall.)*

### 4. `gpu.fft.2d.f32` (`bm_gpu_fft` 2D vs fastest `MPSGraph` 2D + `.ev`)

| Size | Winning Apple base | Base hot (`us`) | Ours hot (`us`) | Hot ratio | Sweep ratios | Base cold (`us`) | Ours cold (`us`) | Cold ratio | Base `rel_L2` | Ours `rel_L2` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `256x256` | `mpsg.exL1.ev,exL0.ev` | 103.31 | 105.52 | 0.979x | `0.911-1.397` | 137.67 | **121.42** | **1.134x** | `4.91e-7` | `1.28e-7` |
| `512x512` | `mpsg.exL0.ev` | 117.83 | 129.65 | 0.909x | `0.609-0.972` | 119.38 | **107.73** | **1.108x** | `3.40e-7` | `1.37e-7` |
| `1024x1024` | `mpsg.exL0.ev,exL1.ev,L0.ev` | 402.35 | **400.31** | **1.005x** | `0.936-1.076` | 210.54 | **189.02** | **1.114x** | `5.43e-7` | `1.49e-7` |
| `2048x2048` | `mpsg.exL0.ev,L0.ev,exL1.ev` | 751.58 | **699.65** | **1.074x** | `0.991-1.099` | 780.69 | **762.31** | **1.024x** | `6.18e-7` | `1.60e-7` |
| `4096x4096` | `mpsg.exL0.ev,exL1.ev,L0.ev` | 3260.25 | **3015.23** | **1.081x** | `1.071-1.093` | 3255.33 | **3023.02** | **1.077x** | `8.18e-7` | `1.66e-7` |

*(5/5 wins in cold mode at **1.02x–1.13x** and clean wins across `1024^2`, `2048^2`, and `4096^2` in hot mode with 3x–5x lower `rel_L2` than `MPSGraph`.)*

### 5. `fft.hetero.f32` (whole-machine GPU + 10-core CPU vs fastest single-device Apple `MPSGraph` + `.ev` & `vDSP`)

| Size | Winning Apple base | Base hot (`us`) | Ours hot (`us`) | Hot ratio | Sweep ratios | Base cold (`us`) | Ours cold (`us`) | Cold ratio | Ours GB/s (hot / cold) | Ours `rel_L2` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `1024x4096` | `mpsg.exL1.ev,L1.ev,exL0.ev` | 383.25 | **286.63** | **1.337x** | `1.269-1.554` | 381.08 | **324.42** | **1.175x** | **234.1** / 206.9 | `1.12e-7` |
| `2048x4096` | `mpsg.exL1.ev,L0.ev` | 681.75 | **590.98** | **1.154x** | `1.117-1.247` | 684.58 | **607.00** | **1.128x** | **227.1** / 221.1 | `1.12e-7` |
| `512x16384` | `mpsg.L0.ev,exL0.ev,exL1,exL1.ev` | 1247.19 | **855.73** | **1.457x** | `1.441-1.467` | 1234.42 | **797.00** | **1.549x** | 156.9 / **168.4** | `1.48e-7` |
| `16x512x512` | `mpsg.exL1.ev,exL0.ev,L1` | 640.25 | **491.42** | **1.303x** | `1.231-1.623` | 653.77 | **520.58** | **1.256x** | 136.6 / 128.9 | `1.38e-7` |
| `8x1024x1024` | `mpsg.L1.ev,L0.ev,exL1.ev` | 1335.52 | **989.29** | **1.350x** | `1.192-1.386` | 1320.48 | **966.31** | **1.367x** | 135.7 / 138.9 | `1.50e-7` |

*(5/5 clean sweep across every hot and cold measurement, with **1.15x–1.46x** hot and **1.13x–1.55x** cold speedups over Apple's fastest single-device FFT.)*

---

## 20-shape `seed=86` random survey (`--reps 8 --sweeps 1`)

Out-of-sample power-of-two shapes across all 5 cases (`20/20` `check=pass`, **`19/20` wins**):

| Case | Shape | Winning Apple base | Base (`us`) | Ours (`us`) | Ratio | Ours `rel_L2` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `cpu.fft.1d.f32` | `32x32768` | `vDSP_DFT` | 760.63 | **415.73** | **1.830x** | `1.30e-7` |
| `cpu.fft.1d.f32` | `128x8192` | `vDSP_zop` | 546.02 | **418.77** | **1.304x** | `1.20e-7` |
| `cpu.fft.1d.f32` | `1x32768` | `vDSP_DFT` | 21.25 | **16.90** | **1.257x** | `1.30e-7` |
| `cpu.fft.1d.f32` | `16x8192` | `vDSP_DFT` | 55.81 | **30.64** | **1.821x** | `1.20e-7` |
| `gpu.fft.1d.f32` | `128x2048` | `mpsg.exL1.ev` | 205.81 | **155.40** | **1.324x** | `1.03e-7` |
| `gpu.fft.1d.f32` | `128x8192` | `mpsg.exL0.ev` | 457.67 | **452.02** | **1.012x** | `1.45e-7` |
| `gpu.fft.1d.f32` | `1x131072` | `mpsg.L1.ev` | 184.54 | **159.25** | **1.159x** | `4.00e-7` |
| `gpu.fft.1d.f32` | `128x32768` | `mpsg.exL0` | 854.35 | **604.25** | **1.414x** | `1.57e-7` |
| `gpu.fft.r2c.f32` | `1x524288` | `mpsg.L1` | 325.29 | **290.79** | **1.119x** | `2.85e-7` |
| `gpu.fft.r2c.f32` | `64x32768` | `mpsg.L0.ev` | 590.27 | **420.73** | **1.403x** | `1.65e-7` |
| `gpu.fft.r2c.f32` | `16x32768` | `mpsg.exL1.ev` | 279.60 | 302.19 | 0.925x | `1.65e-7` |
| `gpu.fft.r2c.f32` | `64x2048` | `mpsg.exL1.ev` | 129.63 | **116.56** | **1.112x** | `1.11e-7` |
| `gpu.fft.2d.f32` | `512x128` | `mpsg.exL1.ev` | 161.77 | **147.56** | **1.096x** | `1.28e-7` |
| `gpu.fft.2d.f32` | `4x1024x128` | `mpsg.exL0.ev` | 306.15 | **275.10** | **1.113x** | `1.34e-7` |
| `gpu.fft.2d.f32` | `4x512x2048` | `mpsg.L0.ev` | 655.67 | **636.33** | **1.030x** | `1.49e-7` |
| `gpu.fft.2d.f32` | `2x1024x128` | `mpsg.exL0.ev` | 109.44 | **105.06** | **1.042x** | `1.34e-7` |
| `fft.hetero.f32` | `256x4096` | `mpsg.L1.ev` | 296.42 | **178.13** | **1.664x** | `1.12e-7` |
| `fft.hetero.f32` | `768x4096` | `mpsg.L1.ev` | 521.63 | **342.38** | **1.524x** | `1.12e-7` |
| `fft.hetero.f32` | `24x512x512` | `mpsg.exL1.ev` | 1028.31 | **800.13** | **1.285x** | `1.38e-7` |
| `fft.hetero.f32` | `4x512x512` | `mpsg.L1.ev` | 354.50 | **268.71** | **1.319x** | `1.38e-7` |

---

## 30-second thermal holds

| Workload | Total calls (`30.00 s`) | `[0-5s]` | `[5-10s]` | `[10-15s]` | `[15-20s]` | `[20-25s]` | `[25-30s]` | Overall median | Drift (`0-5s -> 25-30s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU 2D `4096x4096` | `10,065` | `2972.6 us` (`90.3 GB/s`) | `2974.6 us` | `2973.2 us` | `2976.4 us` | `2992.2 us` | `2993.6 us` (`89.7 GB/s`) | **`2978.0 us`** (`90.1 GB/s`) | **`+0.71%`** |
| HETERO 1D `2048x4096` | `43,506` | `593.4 us` (`226.2 GB/s`) | `767.9 us` | `793.1 us` | `649.6 us` | `637.7 us` | `632.3 us` (`212.3 GB/s`) | **`652.8 us`** (`205.6 GB/s`) | **`+6.57%`** |

On `2048x4096` whole-machine execution, the mid-window dip at `5–15 s` reflects SoC power-budget throttling before chassis fan ramp restores sustained `212.3 GB/s` (`632.3 us`), remaining faster than Apple's unstressed `681.8 us` `MPSGraph` baseline throughout steady state.

---

## Verification

- **Apple-compute independence**: `otool -L build/libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `libSystem.B.dylib`, `CoreFoundation`, and `libobjc.A.dylib` (zero `Accelerate`, `vDSP`, `BNNS`, `MPS`, or `MPSGraph`).
- **Streaming-mode safety**: `tests/check_streaming.sh` reports `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `tests/test_fft` (`0` streaming functions in `test_fft` and `cpu_fft.c`).
- **Sanitizers & compiler strictness**: `-Wall -Wextra -Werror` with `0` warnings across Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`), and TSan (`-DBM_SANITIZE=thread`, `TSAN_OPTIONS=halt_on_error=1`); both `test_fft` and `fft_hw` pass across all four configurations with `0` data races under 4-thread CPU and 4-caller GPU/CPU/HETERO/AUTO shared-handle stress.
- **Full Release suite**: `ctest --test-dir build --output-on-failure --no-tests=error --timeout 120` passes `109/109` (`0` failed; `test_fft` = `0.11 s`, `fft_hw` = `1.10 s`, `vs_hw` = `115.98 s`).
- **Benchmark fault injection**: `10/10` `--corrupt ours` and `--corrupt base` probes across all 5 `bm vs` FFT cases exit `1` with `check=FAIL`.
