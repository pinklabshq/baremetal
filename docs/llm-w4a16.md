# Complete Multi-Layer Baremetal Quantized W4A16 LLM Engine (Metal GPU + CPU SME2)

Apple-compute-free end-to-end multi-layer quantized LLM inference engine (`include/baremetal/llm.h`, `src/llm_w4a16.m`) for Apple Silicon M4 Pro. Composing `bm_transformer_w4a16`, `bm_gpu_qgemm`, `bm_qgemm_hetero`, and `bm_gpu_mlops` inside `libbaremetal.dylib`, `bm_llm_w4a16` executes the entire autoregressive model pipeline from input token IDs to output logits and sampled next-token IDs:

1. **Token Embedding Lookup (`llm_embed_f16` / `llm_embed_w4a16`)**: gathers `[seq_q, H]` FP16 hidden states directly from either an FP16 `[V, H]` table or a `W4A16` quantized `[V, H]` table (supporting exact tied weights with a `W4A16` LM head via `(as_type<half2>(...) + b2) * s2` bit-exact nibble unpacking).
2. **Single-Command-Buffer `L`-Layer Transformer Stacking (`bm_transformer_w4a16_encode`)**: chains all `L` pre-norm Llama-3 Transformer layers back-to-back into **one `MTLCommandBuffer`** while sharing **a single `bm_transformer_w4a16` scratch executor** across all `L` layers (`(L - 1)x` activation scratch memory saved — `~100–300 MiB` instead of `L * 100–300 MiB` during prefill). Hidden states ping-pong between two `[seq_q, H]` FP16 buffers (`sc_h[0]` and `sc_h[1]`), while per-layer weights and persistent FP16 KV caches (`k[l]`, `v[l]`) are bound per layer.
3. **Final `RMSNorm` (`bm_gpu_rmsnorm_encode`)**: when `logits_last_only == 1` (the default for prompt prefill and single-token decode), normalizes **only row `seq_q - 1`** in-place via byte offset `(seq_q - 1) * H * 2` with zero slice copy, avoiding `(seq_q - 1) * V` wasted LM-head projections. When `logits_last_only == 0`, normalizes all `seq_q` rows.
4. **128k-Vocab `W4A16` or FP16 LM Head (`bm_gpu_qgemm_encode` / `llm_f16_gemv_m1` / `llm_f16_gemm_nt`)**: projects `[rows, H]` against `[V, H]` into FP16 `logits[rows, V]` with strict `float32` accumulation across `H`. Supports affine (`lm_head_has_zeros = 1`), symmetric (`lm_head_has_zeros = 0`), and optional FP16 (`lm_head_is_fp16 = 1`) LM heads, plus whole-machine GPU + CPU SME2 (`bm_qgemm_hetero_run`) when `logits_last_only == 0` and `seq_q >= 64`.
5. **Fused 2-Stage Deterministic GPU Argmax & Strict Float32 Sampler**:
   - `llm_argmax_stage1` + `llm_argmax_stage2`: deterministic tie-breaking (lowest token index wins) GPU argmax appended inside the **same single `MTLCommandBuffer`** (`1` dispatch for `V <= 1024`, `2` dispatches for larger vocabularies such as `V = 128,256`), reading back only **4 bytes (`uint32_t`)** on greedy decode.
   - `bm_llm_sample_f16`: pure C11 strict `float32` greedy argmax and deterministic `splitmix64`-seeded temperature + min-heap `top_k` + `top_p` nucleus sampler, rejecting invalid parameters and non-finite logits (`BM_ERR_NONFINITE`).
   - `bm_llm_w4a16_generate`: complete prompt prefill + autoregressive decode loop with zero per-token allocations or shader compilations.

`libbaremetal.dylib` links **zero** Apple compute frameworks (`otool -L` lists only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` — no `Accelerate`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, or `BNNS`). All reductions, norms, RoPE rotations, SDPA scores/softmax/values, SwiGLU, GEMM/GEMV accumulations, argmax comparisons, and sampling probabilities run strictly in **`float32`**.

All measurements were collected on Apple M4 Pro (`Mac16,7`, 20-core G16 GPU, 10 performance cores across two 16 MiB L2 clusters, ~247 GB/s GPU / ~229 GB/s CPU memory bandwidth, 24 GiB unified memory, macOS 27.2).

---

## 1. Architecture, execution modes, and safety invariants

### Execution modes (`bm_llm_mode`)

- **`BM_LLM_GPU` (single-CB N-layer stacking)**: encodes embedding lookup, all `L` Transformer layers, final `RMSNorm`, LM head projection, and optional 2-stage GPU argmax into **one `MTLCommandBuffer`** (`bm_llm_w4a16_forward_encode`) with zero intermediate host waits. Completion uses `MTLSharedEvent` spin-wait (`<= 2 ms`) before sleeping, minimizing host wakeup jitter.
- **`BM_LLM_HETERO` (whole-machine GPU + CPU SME2)**: runs all `L` Transformer layers through `bm_transformer_w4a16_run(..., BM_TRANSFORMER_HETERO, ...)` over unified `MTLStorageModeShared` buffers. Because all `L` layers share identical projection shapes and reuse the same `layer_exec`, the four `bm_qgemm_hetero` engines keep their warmed adaptive GPU/CPU split across layers `0..L-1`, sustaining `8.35–9.40 TFLOPS` end-to-end across full 1B, 3B, and 8B prompt prefills.
- **`BM_LLM_AUTO`**: selects `BM_LLM_HETERO` when `seq_q >= 384`, total `W4A16` FLOPs across all `L` layers `>= 10 GFLOP`, and every bound buffer is `MTLStorageModeShared`; otherwise selects `BM_LLM_GPU`.

### Public API and strict validation (`include/baremetal/llm.h`)

- `bm_llm_w4a16_desc_check`: validates `1 <= num_layers <= BM_LLM_MAX_LAYERS`, `vocab_size > 0`, nested `bm_transformer_w4a16_desc_check`, boolean option flags (`embed_is_w4a16`, `lm_head_has_zeros`, `lm_head_is_fp16`), `!(lm_head_is_fp16 && lm_head_has_zeros)`, and 64-bit byte-size overflow checks.
- **CPU token bounds validation before GPU dispatch**: `bm_llm_w4a16_forward` and `bm_llm_w4a16_generate` verify every `tokens[i] < vocab_size` on the CPU before copying to the GPU (returning `BM_ERR_RANGE` with outputs untouched). Both GPU embedding kernels also clamp out-of-range IDs to zero as defense-in-depth for callers invoking `bm_llm_w4a16_forward_encode` directly.
- **Atomic full-model buffer validation**: checks embedding, all `L` layers' weights and KV caches, final norm, LM head, logits, and argmax buffers for non-NULL handles and minimum byte lengths before any dispatch.
- **Explicit `MTLStorageModePrivate` rejection**: in `BM_LLM_HETERO` mode, rejects any buffer where `storageMode == MTLStorageModePrivate || contents == NULL` across every weight, KV cache, token, logits, and argmax slot (including small `< 16 KiB` norm and argmax buffers) with `BM_ERR_ARG`.

---

## 2. Single-CB stacking ablation and stage breakdown

### 2.1 `1-CB` stacked vs `L-CB` per-layer submission (1B / 3B / 8B)

Every number below is a **complete end-to-end token step** including token embedding lookup, all `L` Transformer layers with persistent FP16 KV caches (`max_seq_len == ctx`), final `RMSNorm`, the full **`128,256`-vocab `W4A16` LM head**, and fused GPU argmax (`50+ ms` warmed GPU clock, median of 11 runs):

| Model | Geometry (`L, H, I, Hq/Hkv, D`) | Weights (`layers + LM`) | Shape (`MxC`) | `1-CB` wall (ms) | `1-CB` GPU (ms) | **`1-CB` tok/s** | `1-CB` wall / GPU GB/s | `L-CB` wall (ms) | `L-CB` tok/s | Saved (ms) | **Stacking gain** |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **Llama-3.2 1B** | `16, 2048, 8192, 32/8, 64` (tied) | `500.4 + 135.0` (`635.4 MiB`) | `1x1024` | **3.816** | 3.746 | **262.0** | 183.4 / 186.8 | 5.438 | 183.9 | 1.621 | **1.425x** |
| **Llama-3.2 1B** | `16, 2048, 8192, 32/8, 64` (tied) | `500.4 + 135.0` (`635.4 MiB`) | `1x4096` | **4.317** | 4.206 | **231.6** | 185.4 / 190.3 | 5.939 | 168.4 | 1.622 | **1.376x** |
| **Llama-3.2 3B** | `28, 3072, 8192, 24/8, 128` (tied) | `1449.3 + 202.6` (`1651.9 MiB`) | `1x1024` | **8.780** | 8.535 | **113.9** | 210.6 / 216.7 | 11.091 | 90.2 | 2.310 | **1.263x** |
| **Llama-3.2 3B** | `28, 3072, 8192, 24/8, 128` (tied) | `1449.3 + 202.6` (`1651.9 MiB`) | `1x4096` | **10.271** | 9.993 | **97.4** | 214.4 / 220.3 | 12.469 | 80.2 | 2.198 | **1.214x** |
| **Llama-3.1 8B** | `32, 4096, 14336, 32/8, 128` (untied) | `3588.5 + 270.1` (`4128.6 MiB`) | `1x1024` | **18.312** | 18.016 | **54.6** | 228.3 / 232.0 | 20.775 | 48.1 | 2.463 | **1.134x** |
| **Llama-3.1 8B** | `32, 4096, 14336, 32/8, 128` (untied) | `3588.5 + 270.1` (`4128.6 MiB`) | `1x4096` | **19.831** | 19.531 | **50.4** | 231.1 / **234.6** | 22.348 | 44.7 | 2.517 | **1.127x** |

Eliminating `L + 1` inter-layer command-buffer commits and host wakeups (`~70–85 us` per Metal submit+wait) reclaims **`1.62 ms`** on 16-layer 1B (**`+42.5%`** decode throughput at `1x1024`), **`2.20–2.31 ms`** on 28-layer 3B (**`+21–26%`**), and **`2.46–2.52 ms`** on 32-layer 8B (**`+13%`**, lifting full-model 8B decode with 4K KV cache and 128k LM head over **`50 tok/s`** at **`95.0%`** of M4 Pro's 247 GB/s GPU DRAM ceiling).

*Note on partial KV occupancy*: when `pos_offset + seq_q < max_seq_len`, `bm_transformer_w4a16` materializes a contiguous `[Hkv, seq_kv, D]` active view per layer (`~0.5–0.8 ms` total across 16 layers on 1B, `~2.2–2.6 ms` across 32 layers on 8B); when `max_seq_len == seq_kv`, KV buffers are already contiguous with zero copy.

### 2.2 Per-stage GPU breakdown (`1x4096` decode) and 128k LM head impact

Isolated GPU timestamps (`us`) at `1x4096` compared against the fused `1-CB` total:

| Model | Standalone 1-layer (us) | `L x` standalone (us) | Final `RMSNorm` (us) | Standalone `128k W4A16` LM head (us / GB/s) | Fused `1-CB` no argmax (us) | Fused `1-CB` + GPU argmax (us) | LM head share |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| **Llama-3.2 1B** (`16L`) | 236.9 | 3,790.0 | 3.3 | **535.4** (`264.5 GB/s`) | 4,228.5 | **4,205.6** | 12.7% |
| **Llama-3.2 3B** (`28L`) | 333.8 | 9,345.0 | 3.6 | **828.2** (`256.5 GB/s`) | 10,039.7 | **9,992.8** | 8.3% |
| **Llama-3.1 8B** (`32L`) | 581.3 | 18,602.7 | 3.6 | **1,085.3** (`260.9 GB/s`) | 19,537.5 | **19,530.7** | 5.6% |

Key findings from the breakdown:
- **GPU vs CPU 128k LM head**: on 1B (`1 x 128256 x 2048` W4A16, `135.0 MiB`), our GPU kernel runs in **`535–577 us` (`245–265 GB/s`, SLC-assisted)** versus **`2,192 us` (`64.6 GB/s`)** on 10-core CPU SME2/NEON (`~4x` slower). Keeping the LM head inside the single GPU command buffer is strictly superior for `M = 1` decode.
- **Zero-cost fused GPU argmax**: scanning `128,256` FP16 logits (`256 KiB` resident in GPU L2/SLC immediately after the LM head writes it) adds `< 10 us` — within run-to-run variance of `full_1CB_no_arg` — while shrinking host readback from `256 KiB` to `4` bytes.
- **Eliminated inter-CB GPU drain**: the fused `1-CB` GPU duration is `~110–160 us` **shorter** than the sum of standalone layer + LM-head GPU timestamps because consecutive layers and the LM head execute back-to-back without per-CB command-processor drain.
- **Tied `W4A16` vs tied `FP16` LM head on Llama-3.2 1B (`1x4096`)**: quantizing the tied `[128256, 2048]` table from FP16 (`501.0 MiB`, `1001.4 MiB` total model) to `W4A16` (`135.0 MiB`, `635.4 MiB` total model) cuts 1B decode from **`5.807 ms` (`172.2 tok/s`)** down to **`4.317 ms` (`231.6 tok/s`)** — **`1.345x` faster** and **`366.0 MiB` smaller**.

### 2.3 Full 16-layer Llama-3.2 1B prefill `GPU` vs `HETERO` crossover

Warmed steady-state end-to-end 16-layer Llama-3.2 1B prefill (`embed + 16 layers + norm_final + last-token 128k LM head + argmax`):

| Prompt length (`M`) | `BM_LLM_GPU` (ms) | `BM_LLM_HETERO` (ms) | `GPU / HETERO` | `BM_LLM_AUTO` mode | Best TFLOPS | Best tok/s |
| ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `64` | **23.32** | 36.16 | 0.645x | `GPU` | 5.45 | 2,744 |
| `128` | **42.11** | 57.00 | 0.739x | `GPU` | 6.01 | 3,040 |
| `192` | **57.82** | 61.82 | 0.935x | `GPU` | 6.55 | 3,321 |
| `256` | **77.13** | 79.24 | 0.973x | `GPU` | 6.53 | 3,319 |
| `512` | 146.81 | **121.43** | **1.209x** | `HETERO` | **8.35** | **4,216** |
| `1024` | 295.61 | **226.72** | **1.304x** | `HETERO` | **9.10** | **4,517** |

The crossover occurs cleanly between `M = 256` (`0.973x`) and `M = 512` (`1.209x`), confirming the `BM_LLM_HETERO_MIN_SEQ = 384` dispatch threshold.

---

## 3. Apple 16-layer `MPSGraph` audit

To ensure Apple's official framework gets its absolute best formulation on full 16-layer Llama-3.2 1B, `tools/bm/vs_llm.m` builds and races **five** distinct 16-layer `MPSGraph` configurations plus symmetric `MTLSharedEvent` `.ev` spin-wait (`<best>.ev`) on every sweep:

1. **macOS 27.2 `MPSDataTypeUInt4` gather limitation & bit-exact workaround**: `mps.gather` on macOS 27.2 rejects `MPSDataTypeUInt4` tensors (`operand #0 must be tensor of mps native type values`). Our Apple baseline gathers the active `M` token rows as `UInt8` (`[V, H/2]` packed nibbles and `[V, ng/2]` packed zero-points) plus `Float16` (`[V, ng]` scales), then unpacks low/high nibbles (`bitwiseAND`, `bitwiseRightShift`, `stack`, `reshape`, `(q - z) * s`) on **only those `M` rows** (`~95 us` for `M = 1`, `~265 us` for `M = 1024`, verified bit-identical `memcmp == 0` against `bm_qgemm_dequantize_w4a16`).
2. **Monolithic 16-layer graph (`full.l1`, `full.l0`, `full.exec`)**: encodes the entire 16-layer model (embedding + 16 quantized layers + final RMSNorm + last-token slice + 128k `W4A16` LM head + `argMax`) in one `MPSGraph`, racing `OptimizationLevel1`, `OptimizationLevel0`, and pre-compiled `MPSGraphExecutable` (`~17 ms` compile time on macOS 27.2, mapping both `exec.feedTensors` and `exec.targetTensors`).
3. **Single-CB stacked 16-layer `MPSGraphExecutable`s (`stk.l1`, `stk.l0`)**: compiles one shared embedding executable, one reusable single-layer Transformer executable (invoked 16 times across ping-pong activation `MPSGraphTensorData` buffers), and one head+argmax executable — all encoded into **one single `MPSCommandBuffer`** so Apple also gets zero-host-sync single-CB 16-layer stacking.
4. **Why racing both matters**: monolithic `full.exec.ev` won decode (`1x512..8x1024`) and short/medium prefill (`128x128`, `512x512`), whereas single-CB stacked `stk.l0.ev` / `stk.l1.ev` beat `full.exec` by `~1.3–1.6 ms` on `1024x1024` prefill (`310.7 ms` vs `312.3 ms`). Symmetric `.ev` spin-wait shaved `~0.5–0.8 ms` off Apple's `waitUntilCompleted` path on every shape.

---

## 4. Head-to-head `bm vs` benchmarks (Full 16-layer Llama-3.2 1B)

Both benchmarks run the complete 16-layer Llama-3.2 1B model (`L=16, H=2048, I=8192, Hq=32, Hkv=8, D=64, V=128256, gs=64`, affine `uint4` zeros, tied `W4A16` embedding & LM head, `635.4 MiB` weights). Every run checks all `128,256` output logits AND the exact `argmax` token ID on both sides against a single shared `double`-precision CPU reference (`0` failures across all 7 shapes; `4/4` `--corrupt ours` and `--corrupt base` probes exit `1`).

### 4.1 `llm.w4a16.decode` (`--reps 12 --sweeps 5 --cold`)

| Size (`MxC`) | Winning Apple base | Base wall (ms) | Ours wall (ms) | **Hot ratio** | Sweep range | **Cold ratio** | Ours GPU (ms) | Ours GB/s (hot/cold) | Apple tok/s | **Ours tok/s (hot/cold)** | `max_err` / `argmax` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| `1x512` | `full.exec.ev` | 23.705 | **3.530** | **6.715x** | 6.680–6.806 | **6.800x** | 3.38 | 193.5 / 195.9 | 42.2 | **283.3 / 286.7** | `7.22e-3` / `6218` exact |
| `1x1024` | `full.exec.ev,full.l0.ev` | 24.150 | **3.702** | **6.523x** | 6.499–6.614 | **6.572x** | 3.60 | 189.2 / 190.8 | 41.4 | **270.1 / 272.4** | `6.66e-3` / `55592` exact |
| `1x4096` | `full.exec.ev,stk.l1,stk.l0.ev` | 25.906 | **4.203** | **6.164x** | 6.142–6.410 | **6.202x** | 4.08 | 190.5 / 191.7 | 38.6 | **238.0 / 239.5** | `7.03e-3` / `81127` exact |
| `8x1024` | `full.exec.ev` | 25.497 | **7.552** | **3.376x** | 3.321–3.592 | **3.366x** | 7.31 | 92.7 / 93.0 | 313.8 | **1,059.4 / 1,062.9** | `1.12e-2` / `111817` exact |

Apple's 16-layer `MPSGraph` `UInt4` decode stalls at `28–31 GB/s` (`23.7–25.9 ms` per token, `38.6–42.2 tok/s`), while our single-CB stacked baremetal engine with `qgemv_m1_2r` and `qgemm_8x32x64` sustains **`189–196 GB/s` caller-observed** across all 16 layers + 128k LM head + argmax, delivering **`6.16x–6.72x` hot (`6.20x–6.80x` cold)** on single-token decode (`238–287 tok/s`, `+2.5%–4.2%` interleaved A/B) and **`3.38x`** on batch-8 decode (**`1,059–1,063 tok/s`**, **`+15.2%`** interleaved A/B gain).

### 4.2 `llm.w4a16.prefill` (`--reps 12 --sweeps 5 --cold` on `128x128`; `--reps 6 --sweeps 5 --cold` on `512..1024`)

| Size (`MxC`) | Winning Apple base | Base wall (ms) | Ours wall (ms) | **Hot ratio** | Sweep range | **Cold ratio** | Ours mode | Apple tok/s | **Ours tok/s (hot/cold)** | `max_err` / `argmax` |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | --- |
| `128x128` | `full.exec.ev` | 56.830 | **41.861** | **1.358x** | 1.355–1.360 | **1.360x** | `GPU` | 2,252 | **3,058 / 3,061** | `1.49e-2` / `115395` exact |
| `512x512` | `full.exec.ev,full.l1` | 164.419 | **120.821** | **1.361x** | 1.022–1.367* | **1.355x** | `HETERO` | 3,114 | **4,238 / 4,220** | `8.32e-3` / `44964` exact |
| `1024x1024` | `stk.l0.ev,stk.l1.ev` | 310.704 | **226.249** | **1.373x** | 1.361–1.377 | **1.376x** | `HETERO` | 3,296 | **4,526 / 4,535** | `8.01e-3` / `14950` exact |

*\*On `512x512` hot sweep 3, a transient background OS load spike (`load = 7.08`) occurred during adaptive split warm-up, shifting rows onto the GPU for that sweep (`1.022x`); the other four hot sweeps (`1.359–1.367x`) and all five cold sweeps (`1.336–1.366x`) clustered tightly around the `1.361x` pooled median.*

---

## 5. Full-model real end-to-end throughput (1B / 3B / 8B)

Complete end-to-end throughput (embedding + all `L` layers + persistent `max_seq_len = 8192` strided KV cache + final `RMSNorm` + `128,256`-vocab `W4A16` LM head + 2-stage GPU argmax) across the three Llama-3 model sizes on M4 Pro (interleaved A/B vs previous kernels, 100% identical argmax tokens across all 3 models and shapes):

### 5.1 Autoregressive decode (`BM_LLM_GPU`, single-CB stacked, `max_seq_len = 8192`)

| Model | Total weights | `1x256` ms / **tok/s** | `1x1024` ms / **tok/s** | `1x4096` ms / **tok/s** | `8x1024` (`lo=1`) ms / **tok/s** | `8x1024` (`lo=0`, `8x128k` logits) | `generate(256->32)` step / **tok/s** |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| **Llama-3.2 1B** (`16L`, tied) | `635.4 MiB` | `3.449 ms` / **289.9** (`1.041x`) | `3.733 ms` / **267.9** (`1.021x`) | `4.279 ms` / **233.7** (`1.028x`) | `7.708 ms` / **1,037.9** (`1.150x`) | `7.949 ms` / **1,006.4** (`1.166x`) | `3.577 ms` / **279.6** (`1.028x`) |
| **Llama-3.2 3B** (`28L`, tied) | `1,651.9 MiB` | `8.249 ms` / **121.2** (`1.019x`) | `8.748 ms` / **114.3** (`1.010x`) | `10.172 ms` / **98.3** (`1.017x`) | `16.163 ms` / **495.0** (`1.156x`) | `16.475 ms` / **485.6** (`1.166x`) | `8.270 ms` / **120.9** (`1.013x`) |
| **Llama-3.1 8B** (`32L`, untied) | `4,128.6 MiB` | `17.151 ms` / **58.3** (`1.033x`) | `17.740 ms` / **56.4** (`1.029x`) | `19.285 ms` / **51.9** (`1.027x`) | `30.602 ms` / **261.4** (`1.158x`) | `31.067 ms` / **257.5** (`1.163x`) | `17.165 ms` / **58.3** (`1.032x`) |

*Real sequential `bm_llm_w4a16_generate(prompt=256 -> 32 tokens, max_seq_len=8192)` also sped up prompt prefill cleanly across all three models (`1B`: `77.11 -> 75.88 ms`, `3B`: `213.34 -> 209.30 ms`, `8B`: `511.70 -> 501.76 ms`, `+1.6%–2.0%`), while 8B `1x4096` GPU time (`18.977 ms`) now sustains `241.3 GB/s` DRAM bandwidth end-to-end.*

### 5.2 Prompt prefill (`BM_LLM_GPU` vs whole-machine `BM_LLM_HETERO`)

| Model | Shape | `GPU` wall (ms) | `GPU` TF / tok/s | **`HETERO` wall (ms)** | **`HETERO` TF / tok/s** | **Hybrid boost** |
| --- | --- | ---: | --- | ---: | --- | ---: |
| **Llama-3.2 1B** (`16L`) | `512x512` | 146.81 | `6.91 TF` / `3,488` | **121.43** | **`8.35 TF` / `4,216`** | **1.209x** |
| **Llama-3.2 1B** (`16L`) | `1024x1024` | 295.61 | `6.98 TF` / `3,464` | **226.72** | **`9.10 TF` / `4,517`** | **1.304x** |
| **Llama-3.2 3B** (`28L`) | `512x512` | 420.60 | `6.97 TF` / `1,217` | **329.16** | **`8.91 TF` / `1,556`** | **1.278x** |
| **Llama-3.2 3B** (`28L`) | `1024x1024` | 843.25 | `7.06 TF` / `1,214` | **633.39** | **`9.40 TF` / `1,617`** | **1.331x** |
| **Llama-3.1 8B** (`32L`) | `512x512` | 1,016.92 | `7.10 TF` / `503.5` | **829.23** | **`8.70 TF` / `617.4`** | **1.226x** |
| **Llama-3.1 8B** (`32L`) | `1024x1024` | 2,105.67 | `6.92 TF` / `486.3` | **1,575.68** | **`9.25 TF` / `649.9`** | **1.336x** |
| **Llama-3.1 8B** (`32L`) | `2048x2048` | 4,125.37 | `7.20 TF` / `496.4` | **3,204.41** | **`9.26 TF` / `639.1`** | **1.287x** |

---

## 6. 60-second sustained generation thermal hold (Full 32-layer Llama-3.1 8B)

Continuous autoregressive single-token generation on the full 32-layer Llama-3.1 8B model (`4,128.6 MiB` weights + `512.0 MiB` 4K FP16 KV cache = **`4.58 GB` active traffic per token**, feeding each generated token directly into the next step with 4-byte GPU argmax readback):

| Window (s) | Tokens | Throughput (tok/s) | Caller-observed BW (GB/s) | GPU mean clock (MHz) | GPU power (W) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0.0–5.0` | 252 | 50.34 | 230.7 | 1,574 | 22.3 |
| `5.0–10.0` | 253 | 50.47 | 231.3 | 1,577 | 22.4 |
| `10.0–15.0` | 252 | 50.38 | 230.9 | 1,577 | 22.5 |
| `15.0–20.0` | 253 | 50.47 | 231.3 | 1,578 | 22.6 |
| `20.0–25.1` | 253 | 50.42 | 231.1 | 1,577 | 22.7 |
| `25.1–30.1` | 253 | 50.44 | 231.2 | 1,577 | 22.7 |
| `30.1–35.1` | 252 | 50.40 | 231.0 | 1,577 | 22.8 |
| `35.1–40.1` | 253 | 50.46 | 231.3 | 1,577 | 23.0 |
| `40.1–45.1` | 253 | 50.46 | 231.2 | 1,578 | 23.0 |
| `45.1–50.1` | 252 | 50.38 | 230.9 | 1,577 | 23.1 |
| `50.1–55.1` | 253 | 50.42 | 231.1 | 1,577 | 23.2 |
| **Total (`60.01 s`)** | **3,024** | **50.39 avg** (`50.42` steady) | **230.9 GB/s** | **1,576 MHz** | **22.8 W** |

- **Sustained retention (`kept`)**: **`1.002`** (`50.42 / 50.34 tok/s`) — zero thermal throttling across 60 full seconds of 4K-context 8B generation.
- **Energy efficiency**: **`2.21 tok/s/W`** (`0.45 J/token` GPU energy) while holding `1,576–1,578 MHz` and `230.9 GB/s` continuously.

---

## 7. Verification

- **`tests/test_llm.m`** (`test_llm` and `llm_hw`): validates descriptor checks, strict float32 `bm_llm_sample_f16` (greedy, deterministic seeded `top_k`/`top_p`, non-finite rejection), multi-layer `double`-precision CPU reference parity across tied `W4A16` affine, untied FP16 embed + symmetric `W4A16` head, `W4A16` embed + FP16 head, and ragged vocabularies (`V = 1, 137, 257, 1001, 4099`) including cross-block equal-max argmax tie-breaking, bit-exact `memcmp == 0` equivalence across `1-CB` shared executor vs `1-CB` `L` executors vs `L-CB` separate commits, autoregressive prompt+decode and `bm_llm_w4a16_generate`, `BM_LLM_GPU` vs `BM_LLM_HETERO` parity (`seq_q = 1, 17, 72`), 3-layer Apple `MPSGraph` parity, out-of-range token ID rejection on CPU before GPU dispatch, undersized buffers, and `MTLStorageModePrivate` rejection across every buffer slot in `BM_LLM_HETERO`.
- **Static and sanitizer gates**: zero Apple compute frameworks in `otool -L libbaremetal.dylib`, zero SVE instructions outside streaming mode (`tests/check_streaming.sh` including `test_llm`), clean Release, Debug, and ASan+UBSan (`-DBM_SANITIZE=address,undefined`) builds with `-Wall -Wextra -Werror`, and all four `bm vs --corrupt` probes verified to fail with exit code `1`.

---

## 8. Paged & quantized (`Int8`/`Q4`) KV-cache & continuous-batching engine

`include/baremetal/llm.h` and `src/llm_w4a16.m` extend `bm_llm_w4a16` with 100% ABI-compatible multi-layer paged KV-cache (`BM_SDPA_KV_NATIVE`, `BM_SDPA_KV_I8`, `BM_SDPA_KV_Q4`) and heterogeneous continuous-batching decode (`batch = 1..16`, `seq_q = 1..16`, single `MTLCommandBuffer` across all `L` layers + final RMSNorm + 128k LM head + batched 2-stage deterministic GPU argmax).

### 8.1 Public API additions (`include/baremetal/llm.h`)

- `bm_llm_w4a16_paged_kv_cache`: per-layer `k_cache`/`v_cache` (plus `k_scales`/`v_scales` for `I8`/`Q4` and `k_zeros`/`v_zeros` when `kv_has_zeros == 1`) paired with batch-shared `block_tables[batch, max_blocks_per_seq]`, post-append `seq_lens[batch]`, and optional explicit RoPE `pos_offsets[batch]`.
- `bm_llm_w4a16_paged_prepare`: pre-allocates ping-pong activation buffers (`M = batch * seq_q`), private batched scratch logits (`[batch, vocab_size]`), multi-row GPU argmax scratch (`argmax_rows_cap`), and pre-compiles every paged layer, gather, and argmax pipeline so hot decode steps perform zero allocations and zero shader compilations.
- `bm_llm_w4a16_paged_forward_encode` / `bm_llm_w4a16_paged_forward`:
  - Accepts `[batch * seq_q]` `uint32_t` tokens in row-major `[batch, seq_q]` order (CPU range-checked `< vocab_size` before GPU dispatch, returning `BM_ERR_RANGE` on out-of-range IDs; GPU-clamped when `tokens_buf` is private).
  - Stacks all `L` layers through the shared `bm_transformer_w4a16` executor via `bm_transformer_w4a16_paged_encode` into **one `MTLCommandBuffer`**.
  - Let `lm_rows = logits_last_only ? batch : (batch * seq_q)`. When `logits_last_only == 1 && seq_q > 1 && batch > 1`, `llm_gather_last_f16` compacts token `qi = seq_q - 1` of every sequence `b in [0, batch)` into `[batch, H]` prior to final `RMSNorm` and LM head so the 128k projection runs at `M = batch` instead of `batch * seq_q`.
  - When `logits_buf == NULL && argmax_buf != NULL && (logits_last_only == 1 || seq_q == 1)`, projects into private internal `[batch, vocab_size]` scratch and runs batched 2-stage deterministic GPU argmax (`llm_argmax_batch_stage1` + `llm_argmax_batch_stage2`, `grid.y = lm_rows`, lowest index wins ties), reading back only **`4 * batch` bytes** per decode step.
  - Thread-safe across concurrent callers sharing one `bm_llm_w4a16*` handle via an internal `pthread_mutex_t`, supporting clean interleaving between contiguous and paged calls on the same handle (`0` TSan races).

### 8.2 Head-to-head `bm vs` benchmarks (Full 16-layer Llama-3.2 1B, `--reps 10 --sweeps 5 --cold`)

All four benchmarks run the complete 16-layer Llama-3.2 1B model (`L=16, H=2048, I=8192, Hq=32, Hkv=8, D=64, V=128256, gs=64`, tied `W4A16` embed & LM head, `block_size = 32`, shuffled physical pages), racing 6 official 16-layer Apple `MPSGraph` formulations (`full.l1`, `full.l0`, `full.exec`, `stk.l1`, `stk.l0`, plus `stk.gnd` or `stk.dqg`) with symmetric `.ev` spin-wait. Every run verifies all `batch * 128,256` logits AND all `batch` exact `argmax` tokens against the shared double-precision CPU reference (`0` failures across all 16 shapes; `8/8` `--corrupt ours` and `--corrupt base` probes exit `1`).

#### `llm.w4a16.paged.decode` (FP16 paged KV, `block_size = 32`)

| Size (`BxC`) | Winning Apple base | Base wall (ms) | Ours wall (ms) | **Hot ratio** | Sweep range | **Cold ratio** | Ours tok/s | Ours GB/s (`of_229`) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `1x1024` | `full.exec.ev,full.l0.ev` | 25.649 | **3.699** | **6.934x** | 6.838–7.010 | **6.968x** | **270.3** | 189.2 (`82.6%`) |
| `1x4096` | `stk.gnd.ev` | 28.695 | **4.096** | **7.006x** | 6.994–7.084 | **7.103x** | **244.2** | 195.6 (`85.4%`) |
| `1x16384` | `stk.gnd.ev` | 43.427 | **5.679** | **7.646x** | 7.493–7.712 | **7.714x** | **176.1** | 211.8 (`92.5%`) |
| `1x32768` | `stk.gnd.ev` | 63.236 | **7.790** | **8.117x** | 8.013–8.432 | **8.171x** | **128.4** | **223.5 (`97.6%`)** |

#### `llm.w4a16.kv8.decode` (`Int8` symmetric paged KV, `gs = 64`)

| Size (`BxC`) | Winning Apple base | Base wall (ms) | Ours wall (ms) | **Hot ratio** | Sweep range | **Cold ratio** | Ours tok/s | Ours GB/s (`of_229`) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `1x1024` | `full.exec.ev` | 29.303 | **3.636** | **8.058x** | 8.030–8.126 | **8.172x** | **275.0** | 188.0 (`82.1%`) |
| `1x4096` | `full.exec.ev,stk.l0.ev,stk.dqg.ev` | 43.826 | **3.919** | **11.183x** | 11.050–11.261 | **11.151x** | **255.2** | 187.8 (`82.0%`) |
| `1x16384` | `stk.l1/l0.ev,full.l1/exec.ev` | 110.344 | **5.225** | **21.117x** | 20.965–21.184 | **21.200x** | **191.4** | 180.5 (`78.8%`) |
| `1x32768` | `full.l1/exec.ev,stk.l0/l1.ev` | 201.151 | **6.604** | **30.459x** | 30.262–30.607 | **30.717x** | **151.4** | 184.8 (`80.7%`) |

#### `llm.w4a16.kv4.decode` (`Q4` affine paged KV, `gs = 64`, `has_zeros = 1`)

| Size (`BxC`) | Winning Apple base | Base wall (ms) | Ours wall (ms) | **Hot ratio** | Sweep range | **Cold ratio** | Ours tok/s | Ours GB/s (`of_229`) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `1x1024` | `full.exec,full.exec.ev` | 25.363 | **3.630** | **6.988x** | 6.873–7.185 | **6.995x** | **275.5** | 186.2 (`81.3%`) |
| `1x4096` | `full.exec.ev,full.l1` | 28.627 | **3.939** | **7.268x** | 7.247–7.503 | **7.382x** | **253.9** | 178.4 (`77.9%`) |
| `1x16384` | `full.exec.ev` | 47.488 | **5.222** | **9.094x** | 9.075–9.347 | **9.270x** | **191.5** | 155.3 (`67.8%`) |
| `1x32768` | `full.l0,full.exec.ev,stk.l1.ev` | 74.967 | **6.587** | **11.382x** | 11.111–11.701 | **11.486x** | **151.8** | 145.2 (`63.4%`) |

#### `llm.w4a16.batch.decode` (Heterogeneous continuous batching, `Q4` affine KV, staggered `C/4..C`)

| Size (`BxC`) | Winning Apple base | Base wall (ms) | Ours wall (ms) | **Hot ratio** | Sweep range | **Cold ratio** | Apple sys tok/s | **Ours sys tok/s** |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `4x4096` | `full.exec.ev,stk.l0/l1.ev` | 42.846 | **6.212** | **6.898x** | 6.872–6.962 | **6.942x** | 93.4 | **644.0** |
| `8x4096` | `stk.l0/l1.ev,full.exec` | 64.339 | **8.603** | **7.479x** | 7.377–7.782 | **7.537x** | 124.3 | **929.9** |
| `16x4096` | `stk.l1/l0.ev,full.exec.ev` | 114.736 | **13.428** | **8.545x** | 8.496–8.657 | **8.544x** | 139.4 | **1,191.6** |
| `8x8192` | `stk.l0.ev,stk.l1.ev` | 103.633 | **10.219** | **10.141x** | 10.104–10.187 | **10.177x** | 77.2 | **782.8** |

### 8.3 Real 32-layer Llama-3.1 8B long-context (up to 128K) & continuous-batching study

Measured on full 32-layer Llama-3.1 8B (`H=4096, I=14336, Hq=32, Hkv=8, D=128, V=128256, gs=64`, untied `W4A16` embedding & 128k `W4A16` LM head, `3.768 GiB` active weights, `logits_buf == NULL` with `4 * B`-byte GPU argmax readback, non-compressible random memory fill):

#### Contiguous FP16 vs Paged FP16 (`block_size = 32`, shuffled pages) — zero paging overhead

| Context (`1xC`) | Contiguous FP16 wall (ms / tok/s) | Paged FP16 wall (ms / tok/s) | Paged GPU (ms) | Effective DRAM BW | KV Footprint | Overhead |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `1x4096` | `19.00 ms` / `52.6` | **`18.94 ms` / `52.8`** | 18.99 | **242.0 GB/s** | `0.50 GiB` | `-0.3%` |
| `1x16384` | `25.38 ms` / `39.4` | **`25.46 ms` / `39.3`** | 25.14 | **243.3 GB/s** | `2.00 GiB` | `+0.3%` |
| `1x32768` | `33.68 ms` / `29.7` | **`33.65 ms` / `29.7`** | 33.28 | **247.8 GB/s** | `4.00 GiB` | `-0.1%` |

#### `Int8` symmetric & `Q4` affine paged KV (`gs = 64`) up to 128K (`131,072` tokens)

| Context (`1xC`) | `Int8` wall (ms) / **tok/s** | `Int8` GPU (ms) / eff GB/s | `Int8` KV | `Q4` wall (ms) / **tok/s** | `Q4` GPU (ms) / eff GB/s | **`Q4` KV** (vs FP16) |
| --- | --- | --- | ---: | --- | --- | --- |
| `1x4096` | `18.96` / **52.7** | `18.64` / `228.0` | `0.26 GiB` | `19.01` / **52.6** | `18.71` / `220.4` | `0.13 GiB` (`3.71x`) |
| `1x16384` | `23.32` / **42.9** | `22.98` / `220.9` | `1.03 GiB` | `23.10` / **43.3** | `22.77` / `200.2` | `0.54 GiB` (`3.71x`) |
| `1x32768` | `28.63` / **34.9** | `28.33` / `218.7` | `2.06 GiB` | `28.11` / **35.6** | `27.76` / `185.1` | `1.08 GiB` (`3.71x`) |
| `1x65536` | `38.40` / **26.0** | `38.07` / `220.7` | `4.12 GiB` | `37.00` / **27.0** | `36.67` / `171.9` | `2.16 GiB` (`3.71x`) |
| **`1x131072`** | `57.82` / **17.3** | `57.48` / **`223.2`** | `8.25 GiB` | **`54.50` / `18.3`** | `54.15` / `159.2` | **`4.31 GiB`** (vs `16.0 GiB`) |

#### Continuous batching on 32-layer Llama-3.1 8B (`Q4` affine paged KV, `gs = 64`)

| Batch × Max Context | Mode | Wall (ms) | GPU (ms) | **System tok/s** | Per-seq tok/s | Active KV |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `4x4096` | Staggered `C/4..C` | 27.79 | 27.47 | **143.9** | 36.0 | `0.34 GiB` |
| `8x4096` | Staggered `C/4..C` | 36.55 | 36.22 | **218.9** | 27.4 | `0.67 GiB` |
| `16x4096` | Staggered `C/4..C` | 60.69 | 60.29 | **263.6** | 16.5 | `1.34 GiB` |
| `8x16384` | Staggered `C/4..C` | 54.53 | 54.19 | **146.7** | 18.3 | `2.69 GiB` |
| `4x4096` | Uniform full `C` | 29.01 | 28.70 | **137.9** | 34.5 | `0.54 GiB` |
| `8x4096` | Uniform full `C` | 39.34 | 39.01 | **203.4** | 25.4 | `1.08 GiB` |
| `16x4096` | Uniform full `C` | 66.61 | 66.26 | **240.2** | 15.0 | `2.16 GiB` |
| `8x16384` | Uniform full `C` | 66.32 | 65.95 | **120.6** | 15.1 | `4.31 GiB` |

#### 30-second sustained thermal hold (`32L Llama-3.1 8B`, `Q4` paged KV at `1x32768`)

- **1,068 consecutive decode steps** in 30.0 s (`35.58 tok/s` average, `first_5s = 35.56 tok/s`, `last_5s = 35.58 tok/s`, **`kept = 1.0005` (`100.1%`)**) — zero throttling.

### 8.4 Contiguous non-regression verification & paged test coverage

Interleaved A/B/B/A runs against `origin/main` (`ff3c5b6`, `--reps 10 --sweeps 1`):

| Case | Size | `origin/main` mean (ms) | Branch mean (ms) | Delta |
| --- | --- | ---: | ---: | ---: |
| `llm.w4a16.decode` | `1x512` | 3.622 | **3.488** | `-3.7%` (no regression) |
| `llm.w4a16.decode` | `1x1024` | 3.703 | **3.648** | `-1.5%` (no regression) |
| `llm.w4a16.decode` | `8x1024` | 7.597 | **7.521** | `-1.0%` (no regression) |

- **Paged LLM verification (`tests/test_llm.m`)**: multi-layer paged `NATIVE`/`I8`/`Q4` matrix (`batch in {1, 4, 8}`, `seq_q in {1, 4}`, `logits_last_only in {0, 1}`, `logits_buf == NULL`, `pos_offsets`, `V in {137, 2051, 4099}` cross-block multi-row argmax tie-breaking, FP16 & W4A16 heads), direct 3-layer `batch = 4` heterogeneous `seq_lens = {5, 19, 32, 47}` Apple `MPSGraph` parity across `NATIVE`/`I8`/`Q4`, 8-step continuous-batching generation across 4 staggered sequences `{17, 65, 129, 256}` matching single-stream execution bit-for-bit plus interleaved contiguous/paged handle reuse, strict per-layer buffer/OOB-token validation, and 4-pthread concurrent shared-handle TSan stress (`0` races).
