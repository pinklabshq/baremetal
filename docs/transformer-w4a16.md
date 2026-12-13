# Baremetal Quantized W4A16 Llama-3 Transformer Layer (Metal GPU + CPU SME2)

Apple-compute-free end-to-end quantized pre-norm Transformer layer (`include/baremetal/transformer.h`, `src/transformer_w4a16.m`) for Apple Silicon M4 Pro composing three baremetal engines in `libbaremetal.dylib`:

1. **`W4A16` quantized GEMM/GEMV (`include/baremetal/qgemm.h`)**: single-dispatch GPU dequant-and-matmul (`bm_gpu_qgemm_encode`) for decode and low-batch prefill, and whole-machine GPU + 10-core CPU SME2 (`bm_qgemm_hetero_run`, `10.94–10.98 TFLOPS`) for long-context prefill.
2. **Causal GQA FlashAttention & Split-KV FlashDecoding (`include/baremetal/sdpa.h`)**: non-blocking single-command-buffer `bm_sdpa_encode_strided` (`7.11 TFLOPS` prefill, `235+ GB/s` Split-KV decode) striding directly across `[1, Hkv, max_seq_len, D]` persistent KV caches with bottom-right causal alignment (`j <= i + (seq_kv - seq_q)`) and zero partial-KV copy.
3. **Fused Transformer ML Ops (`include/baremetal/mlops.h`)**: Metal GPU `bm_gpu_rmsnorm_encode`, `bm_gpu_res_rmsnorm_encode`, `bm_gpu_swiglu_encode` (`240–270 GB/s`) and 10-core ARM64 NEON `bm_cpu_rmsnorm`, `bm_cpu_res_rmsnorm`, `bm_cpu_swiglu` for zero-Metal-sync interleaving during hybrid prefill.

`libbaremetal.dylib` links **zero** Apple compute frameworks (`otool -L` contains only `Foundation`, `Metal`, `IOKit`, and system C/ObjC libraries — no `Accelerate`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, or `BNNS`). All reductions (`RMSNorm`, `RoPE` trig, `SDPA` dot/softmax/value accumulation, `SwiGLU`, `W4A16` projections, and residual additions) accumulate strictly in **`float32`**, with IEEE-754 **FP16** activations, norm weights, and KV cache, and exact macOS 27.2 `MPSDataTypeUInt4` weights (`group_size` in `{32, 64, 128}`, optional linearly bit-packed `zeros_u4`, `(half)(scale * (half)(q - zp))`).

All measurements were collected on Apple M4 Pro (`Mac16,7`, 20-core G16 GPU, 10 performance cores across two 16 MiB L2 clusters, ~247 GB/s GPU / ~229 GB/s CPU memory bandwidth, macOS 27.2).

---

## 1. Architecture and fusion pipeline

Given input `x[seq_q, H]` (FP16), persistent KV cache `k_cache[Hkv, max_seq_len, D]`, `v_cache[Hkv, max_seq_len, D]` (FP16), and `pos_offset` (`seq_kv = pos_offset + seq_q <= max_seq_len`):

1. **Input RMSNorm**: `h1 = RMSNorm(x, norm_attn_w, eps)` (`[seq_q, H]`).
2. **Fused `QKV` W4A16 projection**: `[W_q; W_k; W_v]` packed row-wise into one matrix `W_qkv[H + 2*Hkv*D, H]` (`6144 x 4096` for Llama-3 8B), reading `h1` once to produce `qkv[seq_q, N_qkv]`.
3. **Fused QKV Split + Transpose + `Q+K` RoPE + KV-Cache Append** (single custom `half8` Metal kernel): reads `qkv` once, rotates `Q` directly into `[Hq, seq_q, D]` using cached `[max_seq_len, D/2]` float32 `cos`/`sin` tables (supporting both `BM_ROPE_HALF_SPLIT` and `BM_ROPE_INTERLEAVED`), rotates `K` into `k_cache[h, pos_offset + s, d]`, and copies `V` into `v_cache[h, pos_offset + s, d]`. Because attention reads `k_cache`/`v_cache` directly with head stride `max_seq_len`, no temporary KV-view buffer or prefix-copy pass is needed at any partial context occupancy (`seq_kv < max_seq_len`).
4. **Zero-Copy Strided Attention (`bm_sdpa_encode_strided`)**: `attn[Hq, seq_q, D] = SDPA(Q, k_cache, v_cache, kv_stride = max_seq_len, scale = 1/sqrt(D), causal = (seq_q > 1))`, attending over `[0, seq_kv)` directly in place.
5. **Attention Transpose + `O` W4A16 projection**: zero-dispatch no-op when `seq_q == 1` (`[Hq, 1, D]` is already `[1, H]`); vectorized `half8` `[Hq, seq_q, D] -> [seq_q, H]` transpose for `seq_q > 1`, followed by `o_out = W4A16(attn_flat, W_o)`.
6. **Fused Residual + Post-Attention RMSNorm**: `res_mid = x + o_out`, `h2 = RMSNorm(res_mid, norm_ffn_w, eps)` in one pass.
7. **Fused `Gate+Up` W4A16 projection + Fused `SwiGLU`**: `[W_gate; W_up]` packed row-wise into `W_gate_up[2*I, H]` (`28672 x 4096` for Llama-3 8B). For `seq_q == 1`, `gate` and `up` occupy two contiguous halves so `bm_gpu_swiglu_encode` runs directly at byte offsets `0` and `2*I`; for `seq_q > 1`, a fused `half8` strided `swiglu_2d` kernel computes `(g / (1 + exp2(-g * log2(e)))) * u` in float32 in one pass.
8. **`Down` W4A16 projection + Final Residual Add**: `down_out = W4A16(ffn_mid, W_down)` followed by vectorized `half8` float32-accumulated `out = res_mid + down_out`.

### Execution modes (`bm_transformer_mode`)

- **`BM_TRANSFORMER_GPU` (single-CB GPU fusion)**: encodes the entire layer into **one `MTLCommandBuffer`** via `bm_transformer_w4a16_encode` with zero intermediate host waits, zero per-call allocations, and zero runtime shader compilation. Consecutive custom compute kernels share encoders (`[QKV + qkv_rope_kv]`, `[attn_transpose + O]`, `[Gate+Up + swiglu_2d + Down + res_add]` for `M > 1`, and `[Down + res_add]` for `M == 1`). Multiple layers can be chained back-to-back into a single `MTLCommandBuffer`.
- **`BM_TRANSFORMER_HETERO` (whole-machine GPU + CPU SME2)**: runs the four heavy `W4A16` projections via `bm_qgemm_hetero_run` (splitting output rows adaptively across the 20-core GPU and 10 CPU SME2 cores). Because `MTLStorageModeShared` buffers are coherent across GPU and CPU, `RMSNorm`, `Residual + RMSNorm`, and final `Residual Add` run directly on 10-core CPU NEON (`bm_cpu_rmsnorm`, `bm_cpu_res_rmsnorm`, parallel NEON `res_add`) with **zero extra Metal command-buffer submissions**. Only the attention block (`qkv_rope_kv -> bm_sdpa_encode -> attn_transpose`) and large `SwiGLU` (`seq_q * I >= 262,144`) dispatch on Metal GPU (`715 us` GPU vs `~3 ms` CPU at `2048 x 14336`).
- **`BM_TRANSFORMER_AUTO`**: selects `BM_TRANSFORMER_HETERO` when `seq_q >= 384`, `W4A16 FLOPs >= 10 GFLOP`, and all buffers are `MTLStorageModeShared`; otherwise selects `BM_TRANSFORMER_GPU`.

### Public API and validation (`include/baremetal/transformer.h`)

- `bm_transformer_w4a16_desc_check`: enforces `H == Hq * D`, `Hq % Hkv == 0`, `D in {64, 128}`, `group_size in {32, 64, 128}`, `H % group_size == 0`, `I % group_size == 0`, `max_seq_len > 0`, finite `eps >= 0`, finite `rope_theta > 0`, valid `rope_layout`, and `has_zeros in {0, 1}`.
- `bm_transformer_w4a16_concat_weights`: host helper packing `[W_a; W_b]` with bit-exact linear nibble repacking for `zeros_u4` (handling odd `n_a * (k / group_size)` nibble boundaries without per-row padding), rejecting buffer overlaps and 64-bit overflows.
- `bm_transformer_w4a16_create` / `prepare` / `encode` / `run` / `free`: strict validation rejects NULL handles, `seq_q == 0`, `pos_offset + seq_q > max_seq_len`, missing or unexpected `zeros` buffers, undersized `MTLBuffer`s across all 18 buffers, and any `MTLStorageModePrivate` buffer in `BM_TRANSFORMER_HETERO` mode (including `< 16 KiB` buffers).

---

## 2. Apple `MPSGraph` audit and M4 Pro architecture shootout

### 2.1 Apple `MPSGraph` end-to-end baseline findings

To give Apple's stack its strongest official baseline on every shape, we built complete single-graph `MPSGraph` implementations encoding all eight stages (including FP32-accumulated `RMSNorm`, `dequantizeTensor(UInt4) + transpose + matmul`, half-split `RoPE`, KV-cache history concatenation, macOS 27.2 `MPSGraphSDPADescriptor` causal GQA SDPA, `SiLU * up`, and residual additions, outputting `out[M, H]`, `k_new`, and `v_new`) and raced every valid formulation:

- **Separate vs fused weights (`sep` vs `fus`)**: both 7-projection (`Wq, Wk, Wv, Wo, Wgate, Wup, Wdown`) and 4-projection fused (`W_qkv, Wo, W_gate_up, Wdown`) graphs were timed at `MPSGraphOptimizationLevel1` and `MPSGraphOptimizationLevel0`. On decode `1x1024..1x8192`, `sep` and `fus` land within 1–2% (`4.50–4.92 ms`), while on prefill `128..1024`, fused weights save `~250 us` (`11.21 vs 11.48 ms` at `128x128`; `66.62 vs 66.81 ms` at `1024x1024`).
- **`MPSGraphExecutable` (`compileWithDevice:`)**: pre-compiling the winning graph formulation via `compileWithDevice:` consistently shaved `50–100 us` off `MPSGraph` runtime dispatch and won Apple's trial on almost every decode and prefill shape. **Important macOS 27.2 detail**: `compileWithDevice:` can reorder `exec.targetTensors` relative to the input `targetTensors` array (reversing `[yout, kr, v4]` to `[v4, kr, yout]` on the 26–28-feed layer graph); `resultsArray` must be ordered by mapping `exec.targetTensors` just like `exec.feedTensors`.
- **KV-cache decode update (`concatTensors` vs `sliceUpdateDataTensor`)**: for `pos_offset > 0`, concatenating `[k_hist, k_new]` along axis 2 beat `sliceUpdateDataTensor` (`4.58 ms` vs `4.94 ms` at `1x1024`; `4.12–4.44 ms` compiled) while keeping identical semantics.
- **Causal SDPA alignment**: on macOS 27.2, `MPSGraphSDPADescriptor.isCausal = YES` uses bottom-right KV-cache alignment matching `bm_sdpa` (`max_diff = 3.05e-5` on `8x1024`).
- **Symmetric completion wait**: both `vs_transformer.m` and our standalone survey race `MTLSharedEvent` `.ev` spin-wait against `waitUntilCompleted` on Apple's winning candidate as well as ours. Adding `.ev` cut Apple's decode wall time by `~80–110 us` (`4.54 -> 4.44 ms` at `1x1024`), ensuring zero wait-mechanism asymmetry.

### 2.2 Single-CB GPU per-stage breakdown and CPU M=1 floor

Per-stage GPU timestamp breakdown of `BM_TRANSFORMER_GPU` on Llama-3 8B (`H=4096, I=14336, Hq=32, Hkv=8, D=128, gs=64`, weights = `112.14 MiB`):

| Stage | Decode `1x4096` GPU (us) | Share | Prefill `2048x2048` GPU (us) | Share |
| --- | ---: | ---: | ---: | ---: |
| Input `RMSNorm` | 3.3 | 0.6% | 111 | 0.1% |
| Fused `QKV` W4A16 (`6144 x 4096`) | 36.2 | 7.1% | 14,111 | 11.0% |
| Fused `qkv_rope_kv` (split+RoPE+KV) | 3.6 | 0.7% | 205 | 0.2% |
| Causal GQA `bm_sdpa_encode` | 53.6 | 10.5% | 5,256 | 4.1% |
| `attn_transpose` | 0.0 (no-op) | 0.0% | 107 | 0.1% |
| `O` W4A16 (`4096 x 4096`) | 25.9 | 5.1% | 9,448 | 7.4% |
| Fused `Residual + RMSNorm` | 3.6 | 0.7% | 263 | 0.2% |
| Fused `Gate+Up` W4A16 (`28672 x 4096`) | 246.3 | 48.1% | 65,528 | 51.1% |
| Fused `SwiGLU` | 4.0 | 0.8% | 715 | 0.6% |
| `Down` W4A16 (`4096 x 14336`) | 133.9 | 26.1% | 32,949 | 25.7% |
| Final `Residual Add` | 2.2 | 0.4% | 181 | 0.1% |
| **Sum of stage kernels** | **512.5** | **100.0%** | **128,874** | **100.0%** |
| **Single-CB total GPU / wall** | **578.0 / 648.5** | **232.5 GB/s GPU** | **128,865 / 129,085** | **7.19 TFLOPS** |

Key observations:
- **Why single-CB GPU crushes pure CPU on `M = 1` decode**: on an isolated `1x4096x4096` matmul, 10-core CPU SME2 (`85 us`) slightly edges a standalone Metal dispatch (`100 us`) only because a standalone Metal submission pays a ~65–70 us host launch floor. Inside one fused command buffer, that launch floor is paid **once for the entire 11-stage layer**: our single-CB GPU decode finishes `1x4096` in **`648.5 us` wall (`578.0 us` GPU = `232.5 GB/s`, 94% of M4 Pro's 247 GB/s DRAM ceiling)**, whereas pure CPU NEON+SME2 takes **`1,211.5 us` even before counting SDPA** (roughly `2x` slower!).
- **Why whole-machine hybrid wins big on prefill**: at `2048x2048`, **95.2%** of pure GPU time sits in the four `W4A16` GEMMs (`122.0 ms`). Offloading ~28–32% of each `W4A16` matrix's output rows onto M4 Pro's 10 CPU SME2 cores in parallel with the 20-core GPU drops layer time from **`129.09 ms` (pure GPU)** to **`90.82–91.09 ms` (whole-machine hybrid, `10.19–10.21 TFLOPS` end-to-end)** — a **`1.42x`** whole-machine boost over our own tuned single-CB GPU engine!

### 2.3 `BM_TRANSFORMER_GPU` vs `BM_TRANSFORMER_HETERO` vs `BM_TRANSFORMER_AUTO` crossover

Warmed steady-state medians (50 ms GPU clock warm-up, 11 samples) on Llama-3 8B (`H=4096, I=14336, Hq=32, Hkv=8, D=128, gs=64`):

| `M` | `ctx` | `GPU` wall (us) | `GPU` hw (us) | `HETERO` wall (us) | `AUTO` wall (us) | `GPU / HETERO` | `AUTO` mode | `AUTO` TFLOPS | `AUTO` GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 1 | 4096 | **640.4** | 574.3 | 1,037.0 | 641.7 | 0.618x | `GPU` | 0.78 | **209.4** |
| 8 | 4096 | **1,357.2** | 1,284.8 | 1,934.6 | 1,350.2 | 0.702x | `GPU` | 2.78 | 99.6 |
| 32 | 4096 | **3,709.6** | 3,533.5 | 4,225.8 | 3,725.1 | 0.878x | `GPU` | 4.04 | 36.2 |
| 128 | 128 | **8,573.7** | 8,392.1 | 9,308.5 | 8,582.1 | 0.921x | `GPU` | 6.52 | 14.0 |
| 192 | 192 | 12,389.1 | 12,190.7 | 10,253.9* | 12,385.4 | 1.208x* | `GPU` | 6.79 | 9.8 |
| 256 | 256 | 16,176.5 | 15,978.3 | 14,073.1* | 16,174.8 | 1.149x* | `GPU` | 6.94 | 7.6 |
| 384 | 384 | 24,179.0 | 23,966.8 | **17,188.8** | **17,209.1** | **1.407x** | `HETERO` | **9.80** | 7.3 |
| 512 | 512 | 31,892.8 | 31,679.5 | **24,692.3** | **24,739.4** | **1.292x** | `HETERO` | **9.11** | 5.2 |
| 1024 | 1024 | 63,853.0 | 63,615.0 | **46,018.6** | **46,003.8** | **1.388x** | `HETERO` | **9.90** | 3.0 |
| 2048 | 2048 | 129,085.1 | 128,864.7 | **90,845.0** | **90,824.5** | **1.421x** | `HETERO` | **10.21** | 1.8 |

*\*At `M = 192` and `M = 256`, `bm_qgemm_hetero`'s initial 30% CPU split allocates ~64 rows to CPU across the 58.7 MiB `W_gate_up` weight panels, taking `19.9–22.5 ms` on the first several calls before adaptive split tuning converges down to `10.25–14.07 ms`. Setting the `BM_TRANSFORMER_AUTO` switch at `seq_q >= 384` (and `w4_flops >= 10 GFLOP`) eliminates any cold-start regression on medium chunks while capturing the full `1.29x–1.42x` hybrid speedup immediately from call 1 on `M >= 384`. Callers running repeated `M = 192–256` batches can opt into `BM_TRANSFORMER_HETERO` explicitly.*

---

## 3. Head-to-head `bm vs` benchmarks (`--reps 12 --sweeps 5 --cold`)

Both cases evaluate the full Llama-3 8B layer (`H=4096, I=14336, Hq=32, Hkv=8, D=128, gs=64`, affine `uint4` zero-points, `112.14 MiB` weights per layer). Every run checks sampled tokens (`all H = 4096` output elements plus newly appended `K` and `V` cache slices) on both sides against a single shared double-precision CPU reference (`0` failures across all 9 shapes; observed `max_err = 1.12e-3..2.47e-3` vs `5e-3 + 5e-3*|ref|`). All four `--corrupt ours` / `--corrupt base` probes exit `1`.

### 3.1 `transformer.w4a16.decode` (Single-CB GPU vs fastest Apple `MPSGraph`)

| Size (`MxC`) | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Ours GPU (us) | Ours wall / GPU GB/s | Apple 32L tok/s | Ours 32L tok/s |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `1x1024` | `mps.exec.ev,mps.sep.l1.ev` | 4,433.6 | **578.6** | **7.663x** | 7.630–7.814 | **7.462x** | 508.5 | 210.5 / **239.7** | 7.05 | **54.01** |
| `1x4096` | `mps.exec.ev,mps.sep.l1` | 4,565.7 | **629.4** | **7.254x** | 7.226–7.541 | **7.085x** | 557.8 | 213.5 / **241.0** | 6.84 | **49.65** |
| `1x8192` | `mps.sep.l1.ev,mps.exec` | 4,821.0 | **696.6** | **6.920x** | 6.746–7.008 | **6.804x** | 621.2 | 217.1 / **243.4** | 6.48 | **44.86** |
| `8x1024` | `mps.exec/exec.ev/sep.l0.ev` | 4,653.9 | **981.0** | **4.744x** | 4.686–4.779 | **4.648x** | 908.3 | 124.2 / 134.1 | 53.72 | **254.84** |
| `8x4096` | `mps.exec.ev/fus.l1.ev/fus.l0.ev` | 4,830.2 | **1,201.0** | **4.022x** | 3.994–4.093 | **3.960x** | 1,133.5 | 112.0 / 118.6 | 51.76 | **208.16** |

Apple's single-graph `MPSGraph` `dequantizeTensor(UInt4) + matmul` decode path stalls at `26–32 GB/s` (`~4.4–4.8 ms` per layer even with `MPSGraphExecutable` + `.ev` spin-wait), whereas our fused single-CB W4A16 + Split-KV FlashDecoding + ML Ops layer sustains **`210–217 GB/s` caller-observed (`240–243 GB/s` pure GPU)**, delivering **`6.92x–7.66x`** on single-token decode (`+2.1%–2.9%` interleaved A/B gain from `qgemv_m1_2r`) and **`4.02x–4.74x`** on batch-8 decode (`+12.2%–15.0%` interleaved A/B gain from `qgemm_8x32x64`, breaking the **sub-millisecond** barrier at `981 us` for a full 8B batch-8 layer).

### 3.1b Zero-copy strided KV-cache benefit at partial occupancy (`max_seq_len = 8192`)

Real autoregressive generation runs inside a fixed-capacity KV cache (`seq_kv < max_seq_len`). Reading `k_cache`/`v_cache` directly via `bm_sdpa_encode_strided(..., max_seq_len, ...)` removes the per-layer prefix copy completely, keeping latency strictly monotonic with active `seq_kv` on full 32-layer Llama-3.1 8B W4A16 (`128,256`-vocab LM head + argmax):

| Active `seq_kv` (`max = 8192`) | Full 32L 8B Wall (ms) | Full 32L 8B GPU (ms) | Full 32L 8B tok/s (wall / GPU) | Interleaved A/B vs prev |
| --- | ---: | ---: | --- | ---: |
| `256` | **17.15** | 16.82 | **58.3 / 59.5** | **1.033x** (`17.72 -> 17.15 ms`) |
| `1024` | **17.74** | 17.42 | **56.4 / 57.4** | **1.029x** (`18.25 -> 17.74 ms`) |
| `4096` | **19.29** | 18.98 | **51.9 / 52.7** | **1.027x** (`19.80 -> 19.29 ms`) |
| `8x1024` (`lo = 1`) | **30.60** | 30.29 | **261.4 / 264.1** | **1.158x** (`35.45 -> 30.60 ms`) |

### 3.2 `transformer.w4a16.prefill` (Whole-Machine GPU+SME2 vs fastest Apple `MPSGraph`)

| Size (`MxC`) | Winning Apple base | Base wall (ms) | Ours wall (ms) | Hot ratio | Sweep range | Cold ratio | Ours mode | Base TFLOPS | Ours TFLOPS | Apple 32L tok/s | Ours 32L tok/s |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `128x128` | `mps.fus.l0.ev,mps.exec.ev` | 11.034 | **8.455** | **1.305x** | 1.304–1.308 | **1.311x** | `GPU` | 5.07 | **6.62** | 362.5 | **473.1** |
| `512x512` | `mps.fus.l0/l1/exec.ev` | 34.692 | **24.500** | **1.416x** | 1.409–1.424 | **1.412x** | `HETERO` | 6.50 | **9.20** | 461.2 | **653.1** |
| `1024x1024` | `mps.exec/fus.l0.ev` | 66.511 | **45.989** | **1.446x** | 1.445–1.450 | **1.446x** | `HETERO` | 6.85 | **9.90** | 481.1 | **695.8** |
| `2048x2048` | `mps.sep.l0/exec/sep.l1.ev` | 132.098 | **91.087** | **1.450x** | 1.449–1.458 | **1.450x** | `HETERO` | 7.02 | **10.19** | 484.5 | **702.6** |

At `2048x2048`, our whole-machine engine sustains **`10.19 TFLOPS` end-to-end** across the entire Transformer layer (including causal GQA FlashAttention, RoPE, RMSNorm, SwiGLU, and residual adds) — **`1.450x`** faster than Apple's fastest compiled `MPSGraph` (`7.02 TFLOPS`) with sub-1% variance across all 5 sweeps (`1.449–1.458x`).

---

## 4. Multi-model open-weight LLM layer survey

Standalone warmed benchmark (50 ms GPU warm-up, 11 samples, `group_size = 64`, affine `uint4` zero-points) comparing `bm_transformer_w4a16_run(BM_TRANSFORMER_AUTO)` against Apple's fastest fused `MPSGraph` (`L1`, `L0`, `MPSGraphExecutable`, all with symmetric `.ev` spin-wait) across four open-weight LLM layer geometries:

- **Llama-3.2 1B** (`16L`): `H=2048, I=8192, Hq=32, Hkv=8, D=64, theta=500000`
- **Llama-3.2 3B** (`28L`): `H=3072, I=8192, Hq=24, Hkv=8, D=128, theta=500000`
- **Llama-3.1 8B** (`32L`): `H=4096, I=14336, Hq=32, Hkv=8, D=128, theta=500000`
- **Qwen2.5-7B-style** (`28L`): `H=3584, I=18944, Hq=28, Hkv=4, D=128, eps=1e-6, theta=1000000`

### 4.1 Decode `1x4096` (Single-token generation at 4K context)

| Model | Layers | Weights/layer | Apple best | Apple (us) | Ours (us) | Speedup | Ours GB/s | Apple tok/s | Ours tok/s | Direct `max_diff` |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2 1B | 16 | 31.3 MiB | `mps.exec.ev` | 1,458.9 | **305.6** | **4.77x** | 134.8 | 42.8 | **204.5** | `9.77e-4` |
| Llama-3.2 3B | 28 | 51.8 MiB | `mps.exec.ev` | 2,247.6 | **380.0** | **5.91x** | 187.0 | 15.9 | **94.0** | `9.77e-4` |
| Llama-3.1 8B | 32 | 112.1 MiB | `mps.exec.ev` | 4,620.3 | **636.7** | **7.26x** | 211.1 | 6.8 | **49.1** | `9.77e-4` |
| Qwen2.5-7B | 28 | 119.8 MiB | `mps.exec.ev` | 4,837.5 | **670.6** | **7.21x** | 199.9 | 7.4 | **53.3** | `9.77e-4` |

### 4.2 Prefill `1024x1024` (Whole-machine GPU+SME2 hybrid)

| Model | Layers | Weights/layer | Apple best | Apple (ms) | Ours (ms) | Speedup | Ours TFLOPS | Apple tok/s | Ours tok/s | Direct `max_diff` |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2 1B | 16 | 31.3 MiB | `mps.exec.ev` | 19.26 | **14.08** | **1.37x** | 9.15 | 3,322.8 | **4,546.1** | `9.77e-4` |
| Llama-3.2 3B | 28 | 51.8 MiB | `mps.exec.ev` | 31.39 | **22.52** | **1.39x** | 9.44 | 1,165.2 | **1,623.9** | `9.77e-4` |
| Llama-3.1 8B | 32 | 112.1 MiB | `mps.exec.ev` | 66.48 | **45.97** | **1.45x** | 9.90 | 481.3 | **696.1** | `1.95e-3` |
| Qwen2.5-7B | 28 | 119.8 MiB | `mps.exec.ev` | 73.52 | **48.86** | **1.50x** | 9.92 | 497.4 | **748.4** | `1.95e-3` |

---

## 5. Verification, numerical accuracy, and scope notes

- **Test coverage (`tests/test_transformer.m`)**:
  - `test_transformer`: descriptor validation, odd/even `zeros_u4` bit-exact nibble repacking across all 16 nibble values (`0..15`), 3-way `W_qkv` concatenation, overlap/NULL/overflow rejection.
  - `transformer_hw`: 6-configuration double-precision reference matrix (`D = 64/128`, GQA/MHA, `group_size = 32/64/128`, affine & symmetric, half-split & interleaved RoPE, zero-copy full-cache & strided partial-cache with `NaN`-poisoned unused KV slots `[seq_kv, max_seq_len)` verified untouched, in-place `out == x`), multi-step autoregressive equivalence (full 16-token prefill vs 10-token prefill + 6 single-token decode steps vs 10-token prefill + 6-token chunked prefill), GPU-vs-Hetero parity (`M = 1, 33, 128`, symmetric & affine, CPU & GPU SwiGLU paths), 2-layer stacked single-CB `bm_transformer_w4a16_encode` chaining, direct `MPSGraph` end-to-end decode & causal prefill parity, and strict undersized + `MTLStorageModePrivate` rejection across all 18 buffers (including `< 16 KiB` private buffers).
- **Numerical accuracy**: across eight chained FP16 activation boundaries, observed max absolute error against the independent `double`-precision CPU reference is `1.12e-3..2.47e-3`, and direct parity against Apple `MPSGraph` is `9.77e-4..1.95e-3` across all four LLM geometries.
- **Projected full-model throughput note**: projected `tok/s = M / (L * t_layer)` sums `L` identical quantized Transformer layers and does not include token embedding lookup, final RMSNorm, vocabulary LM-head projection, or token sampling. Stacking all `L` layers into a single `MTLCommandBuffer` via `bm_transformer_w4a16_encode` amortizes the ~65 us host launch floor across all `L` layers rather than per layer, pushing achievable 32-layer decode latency closer to the `578 us/layer` pure GPU time (`~54 tok/s` at 4K context for Llama-3 8B).

---

## 6. Paged & quantized (`Int8`/`Q4`) KV-cache and continuous-batching layer path

`include/baremetal/transformer.h` and `src/transformer_w4a16.m` extend `bm_transformer_w4a16` with a 100% ABI-compatible paged & quantized KV-cache path wired directly to `bm_sdpa_paged_encode` (`BM_SDPA_KV_NATIVE`, `BM_SDPA_KV_I8`, `BM_SDPA_KV_Q4`), supporting heterogeneous continuous batching (`batch >= 1`, `seq_q in [1, 16]`, total active tokens `M = batch * seq_q`, `block_size in {16, 32}`) in a single `MTLCommandBuffer` with zero host waits.

### 6.1 Public API additions (`include/baremetal/transformer.h`)

- `bm_transformer_w4a16_paged_kv_desc`: specifies `batch`, `seq_q` (`1..16`), `max_seq_kv <= layer.max_seq_len`, `block_size` (`16` or `32`), `num_blocks`, `max_blocks_per_seq >= ceil(max_seq_kv / block_size)`, `kv_format` (`BM_SDPA_KV_NATIVE`, `BM_SDPA_KV_I8`, `BM_SDPA_KV_Q4`), `kv_group_size` (`0` for `NATIVE`; `32`, `64`, or `head_dim` for `I8`/`Q4`), and `kv_has_zeros` (`0` or `1`).
- `bm_transformer_w4a16_paged_kv_buffers`: holds bridged `id<MTLBuffer>` handles for one layer's paged pools (`k_cache`, `v_cache`, optional `k_scales`/`v_scales`, optional `k_zeros`/`v_zeros`) and shared batch metadata (`block_tables[batch, max_blocks_per_seq]`, post-append `seq_lens[batch]`, optional explicit RoPE `pos_offsets[batch]`). When `pos_offsets == NULL`, query `qi in [0, seq_q)` of sequence `b` uses KV slot and RoPE position `seq_lens[b] - seq_q + qi`; when `pos_offsets != NULL`, KV slot remains `seq_lens[b] - seq_q + qi` while RoPE rotates with `pos_offsets[b] + qi` (clamped safely to `< max_seq_len`).
- `bm_transformer_w4a16_paged_kv_desc_check`: validates descriptor invariants, checks `batch * seq_q` overflow (`BM_ERR_RANGE`), and optionally fills `bm_sdpa_paged_plan` with exact minimum per-layer pool and metadata byte lengths.
- `bm_transformer_w4a16_paged_prepare` / `paged_encode` / `paged_run`: pre-allocates scratch buffers and pre-compiles all paged Metal pipelines, encodes the full layer into a caller-provided `MTLCommandBuffer`, or executes and waits (with optional `gpu_ns_out`). An internal `pthread_mutex_t` serializes shared-handle state across concurrent callers mixing contiguous and paged requests (`0` TSan data races).

### 6.2 Fused `MTLMathModeSafe` RoPE + paged/quantized KV append kernels

In **one compute dispatch per layer** (zero separate copy or quantization passes), three `MTLMathModeSafe` Metal kernels read the fused `[M = batch * seq_q, H + 2 * Hkv * D]` FP16 `QKV` output:

1. **`tr_qkv_rope_paged_native`**: rotates `Q` into `[batch, Hq, seq_q, D]` FP16, rotates `K` in strict `float32` -> binary16, resolves physical page `pb = block_tables[b * max_blocks_per_seq + kv_pos / block_size]` and slot `off = kv_pos % block_size`, and writes `K` and `V` directly into `[num_blocks, Hkv, block_size, D]` FP16. Out-of-range `seq_lens` (`0`, `< seq_q`, `> max_seq_kv`) and out-of-range `block_tables` entries (`>= num_blocks`) are clamped/skipped safely without out-of-bounds access.
2. **`tr_qkv_rope_paged_i8`**: computes rotated `K` (converted to binary16) and `V`, derives per-group `float32` min/max, FP16 scale, and optional `uint8` zero-point identically to `bm_sdpa_quantize_kv_i8`, and writes `int8` (symmetric) or `uint8` (affine) directly into the paged pool (`0` bit mismatches vs `bm_sdpa_quantize_kv_i8` and `MPSGraph dequantizeTensor`).
3. **`tr_qkv_rope_paged_q4` (race-free atomic 32-bit CAS for `ng == 1` `zeros_u4`)**: packs `uint4` elements (`low nibble = even d`, `high nibble = odd d`) and FP16 scales with bit-exact parity to `bm_sdpa_quantize_kv_q4`. For affine `zeros_u4`, `k_zeros`/`v_zeros` are linearly bit-packed across `(block, head_kv, slot, group)`. Because `block_size in {16, 32}`, `zero_bytes` is always a multiple of 8 bytes (exact `uint32_t` words). When `ng = head_dim / kv_group_size == 1` (`kv_group_size == head_dim`, e.g., `D = 64, gs = 64` on Llama-3.2 1B or `D = 128, gs = 128`), adjacent slots `(2k, 2k + 1)` share one byte in `zeros_u4`. `tr_qkv_rope_paged_q4` binds `k_zeros`/`v_zeros` as `device atomic_uint *` and updates the owning `(ng * 4)`-bit slice with a 32-bit `atomic_compare_exchange_weak_explicit` loop, preserving pre-existing sibling nibbles across consecutive decode steps AND remaining 100% race-free across concurrent `seq_q > 1` writes in the same dispatch.
4. **Zero-cost attention output transpose for `seq_q == 1`**: for any `batch >= 1` with `seq_q == 1`, `[batch, Hq, 1, D]` is byte-identical to `[batch, H]`, so `tr_attn_transpose_batched` is skipped completely; for `seq_q > 1`, `tr_attn_transpose_batched` maps `[batch, Hq, seq_q, D] -> [batch * seq_q, H]` in one vectorized `half4` pass.

### 6.3 Paged layer verification (`tests/test_transformer.m`)

- **Non-HW (`test_transformer`)**: validates `bm_transformer_w4a16_paged_kv_desc_check` across valid `NATIVE`/`I8`/`Q4` descriptors, exact `bm_sdpa_paged_plan` byte counts, invalid parameters, and `batch * seq_q` overflow (`BM_ERR_RANGE`).
- **HW (`transformer_hw`)**:
  - Contiguous-vs-paged `NATIVE` parity (`max_err <= 1e-3`) across `batch in {1, 4}`, `seq_q in {1, 4}`, `block_size in {16, 32}`, `D in {64, 128}`, half-split & interleaved RoPE, in-place `out == x`, shuffled page tables, and explicit `pos_offsets`.
  - Bit-exact (`memcmp == 0`, `0` bit mismatches) `I8` (sym & affine) and `Q4` (sym & affine) KV writes vs `bm_sdpa_quantize_kv_{i8,q4}` and Apple `MPSGraph dequantizeTensor` across `ng in {1, 2, 4}`, including dedicated `ng == 1` sibling-nibble preservation checks for odd-slot appends, even-slot appends, page-boundary sequential steps, and concurrent `batch = 4, seq_q = 4` dispatches.
  - Heterogeneous `batch = 8` (`seq_lens = {1, 17, 32, 33, 64, 100, 255, 512}`, `block_size = 32`, shuffled page tables) across `NATIVE`/`I8`/`Q4` with `NaN`-poisoned unreferenced pages, trailing slots, and scales verified 100% untouched, plus `seq_lens == 0`, `seq_lens < seq_q`, `seq_lens > max_seq_kv`, and OOB `block_tables` safety checks.
  - 65-step autoregressive decode (`pos = 0..64`) across `NATIVE`, `I8` sym/affine, and `Q4` affine vs CPU `double` reference.
  - Full buffer validation (NULL/undersized/unexpected scales or zeros, private buffer acceptance) and 4-pthread concurrent shared-handle stress mixing paged and contiguous calls (`0` races under TSan).

### 6.4 Contiguous non-regression verification (`transformer.w4a16.decode`)

Interleaved A/B/B/A runs against `origin/main` (`ff3c5b6`, `--reps 10 --sweeps 1`):

| Case | Size | `origin/main` mean (us) | Branch mean (us) | Delta |
| --- | --- | ---: | ---: | ---: |
| `transformer.w4a16.decode` | `1x4096` | 633.3 | **629.3** | `-0.6%` (no regression) |
| `transformer.w4a16.decode` | `8x1024` | 991.8 | **986.5** | `-0.5%` (no regression) |
