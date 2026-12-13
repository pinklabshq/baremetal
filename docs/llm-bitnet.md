# Complete Multi-Layer Baremetal BitNet b1.58 Ternary LLM Engine (Metal GPU + CPU SME2)

Apple-compute-free end-to-end multi-layer BitNet b1.58 ternary LLM inference engine (`include/baremetal/llm_bitnet.h`, `src/llm_bitnet.m`) for Apple Silicon M4 Pro. Composing `bm_transformer_bitnet`, `bm_gpu_qgemm`, `bm_qgemm_hetero`, `bm_sme_qgemm_w4a16`, and `bm_gpu_mlops` inside `libbaremetal.dylib`, `bm_llm_bitnet` executes the entire autoregressive ternary LLM pipeline from input token IDs to output logits and sampled next-token IDs for both **`W1.58A8`** (`int8` activations) and **`W1.58A4`** (`int4` activations):

1. **Token Embedding Lookup (`llm_bn_embed_f16` / `llm_bn_embed_w4a16` / CPU NEON)**: gathers `[seq_q, H]` FP16 hidden states directly from either an FP16 `[V, H]` table or a quantized `W4A16` `[V, H]` table (supporting exact tied weights with a `W4A16` LM head via bit-exact nibble unpacking).
2. **Single-Command-Buffer `L`-Layer BitNet b1.58 Stacking (`bm_transformer_bitnet_encode`)**: chains all `L` ternary Transformer layers (with optional BitNet SubLN before `O` and `Down` projections) back-to-back into **one `MTLCommandBuffer`** while sharing **a single `bm_transformer_bitnet` scratch executor** across all `L` layers (`(L - 1)x` activation scratch saved — `~100–300 MiB` total instead of `L * 100–300 MiB`). Hidden states ping-pong between two `[seq_q, H]` FP16 buffers (`sc_h[0]` and `sc_h[1]`), while per-layer 2-bit bitplane weights (`pos`/`neg`), norms, SubLN weights, and persistent FP16 KV caches (`k[l]`, `v[l]`) bind per layer.
3. **Final `RMSNorm` (`bm_gpu_rmsnorm_encode` / CPU NEON)**: when `logits_last_only == 1` (default for prompt prefill and single-token decode), normalizes **only row `seq_q - 1`** via byte offset `(seq_q - 1) * H * 2` with zero slice copy, avoiding `(seq_q - 1) * V` wasted LM-head projections.
4. **128k-Vocab `W4A16` or FP16 LM Head (`bm_gpu_qgemm_encode` / `llm_bn_f16_gemv_m1` / `llm_bn_f16_gemm_nt` / `bm_sme_qgemm_w4a16` / `bm_qgemm_hetero`)**: projects `[rows, H]` against `[V, H]` into FP16 `logits[rows, V]` with strict `float32` accumulation across `H`. Supports affine (`lm_head_has_zeros = 1`), symmetric (`lm_head_has_zeros = 0`), and FP16 (`lm_head_is_fp16 = 1`) LM heads.
5. **Fused 2-Stage Deterministic GPU Argmax & Strict Float32 Sampler**:
   - `llm_bn_argmax_stage1` + `llm_bn_argmax_stage2`: deterministic tie-breaking (lowest token index wins) GPU argmax appended inside the **same single `MTLCommandBuffer`**, reading back only **4 bytes (`uint32_t`)** on greedy decode.
   - Reuses `bm_llm_sample_f16` (pure C11 strict `float32` greedy argmax and deterministic `splitmix64`-seeded temperature + `top_k` + `top_p` nucleus sampler) and provides `bm_llm_bitnet_generate` for complete prompt prefill + autoregressive decode loops with zero per-token allocations or shader compilations.

`libbaremetal.dylib` links **zero** Apple compute frameworks (`otool -L` lists only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` — no `Accelerate`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, or `BNNS`). All reductions, norms, activation quantization scales, RoPE rotations, SDPA scores/softmax/values, SwiGLU, `int32` ternary dot products, LM-head accumulations, argmax comparisons, and sampling probabilities accumulate strictly in **`float32`** (or exact `int32` before `float32` scaling).

All measurements were collected on Apple M4 Pro (`Mac16,7`, 20-core G16 GPU, 10 performance cores across two 16 MiB L2 clusters, ~273 GB/s GPU / ~229 GB/s CPU memory bandwidth, macOS 27.2).

---

## 1. Architecture, execution modes, and safety invariants

### Execution modes (`bm_llm_mode`)

- **`BM_LLM_GPU` (single-CB `L`-layer stacking)**: encodes embedding lookup, all `L` BitNet layers, final `RMSNorm`, LM head projection, and optional 2-stage GPU argmax into **one `MTLCommandBuffer`** (`bm_llm_bitnet_forward_encode`) with zero intermediate host waits. Completion uses `MTLSharedEvent` spin-wait (`<= 2 ms`) before sleeping.
- **`BM_LLM_HETERO` (pure-CPU `M = 1` or whole-machine GPU + CPU SME2 prefill)**: runs CPU embedding lookup directly into `sc_h[0]`, all `L` BitNet layers through `bm_transformer_bitnet_run(..., BM_TRANSFORMER_HETERO, ...)` over unified `MTLStorageModeShared` buffers, CPU NEON final `RMSNorm`, and the fastest LM head (`bm_sme_qgemm_w4a16` for small `M = 1` vocabularies `V * H <= 8M`, GPU `bm_gpu_qgemm` for large `M = 1` vocabularies such as `128,256`, and `bm_qgemm_hetero` when `logits_last_only == 0 && seq_q >= 64`). When `seq_q == 1` and `V * H <= 8M`, the entire `L`-layer forward pass runs **zero-Metal pure-CPU** (`gpu_ns == 0.0`).
- **`BM_LLM_AUTO`**: tuned empirically from the M4 Pro crossovers below:
  - **`seq_q == 1` decode**: routes `W1.58A4` to zero-Metal pure-CPU (`BM_LLM_HETERO`) when the entire `L`-layer working set fits in P-core L2/SLC (`total_weights <= 32 MiB`, `total_kv <= 16 MiB`, and `V * H <= 8M` so no Metal submission is needed). Larger multi-layer models (1B / 3B / 8B, `367 MiB – 1.94 GiB` active) stream cold from DRAM and route to **`1-CB` stacked GPU** (`~2.0x` faster via 273 GB/s GPU DRAM bandwidth).
  - **`seq_q > 1` prefill**: routes to whole-machine GPU + CPU SME2 (`BM_LLM_HETERO`) when all buffers are `MTLStorageModeShared` and:
    - `W1.58A4`: `bm_sme_bi32_present() && seq_q >= 32 && layer_flops >= 2.0 GFLOP` (4-tile SME2 `BMOPA` + Metal GPU).
    - `W1.58A8`: `bm_sme_i8_present() && seq_q >= 128 && layer_flops >= 20.0 GFLOP` (SME2 `SMOPA` + Metal GPU; keeps 1B `128x128` at `15.6 GFLOP` on `1-CB` GPU while routing 1B `256+` and 3B/8B `128+` to whole-machine hybrid).
  - Automatically falls back to `BM_LLM_GPU` if any bound buffer uses `MTLStorageModePrivate`.

### Public API and strict validation (`include/baremetal/llm_bitnet.h`)

- `bm_llm_bitnet_desc_check`: validates `1 <= num_layers <= BM_LLM_MAX_LAYERS`, `1 <= vocab_size <= INT32_MAX`, nested `bm_transformer_bitnet_desc_check`, boolean option flags (`embed_is_w4a16`, `lm_head_has_zeros`, `lm_head_is_fp16`), `!(lm_head_is_fp16 && lm_head_has_zeros)`, `lm_head_group_size` validity whenever W4A16 is used, and 64-bit byte-size overflow checks.
- **CPU token bounds validation before GPU dispatch**: `bm_llm_bitnet_forward`, `bm_llm_bitnet_generate`, and `bm_llm_bitnet_forward_encode` (for shared token buffers) verify every `tokens[i] < vocab_size` on the CPU before any dispatch (returning `BM_ERR_RANGE` with outputs untouched). Both GPU embedding kernels also clamp out-of-range IDs to zero as defense-in-depth.
- **Atomic full-model buffer validation & thread safety**: validates every top-level, layer, SubLN, KV cache, logits, and argmax buffer before dispatch; explicitly checks `storageMode == MTLStorageModePrivate || contents == NULL` across every slot in `BM_LLM_HETERO`; serializes all mutable handle state and `signal_val` on an internal `pthread_mutex_t` for zero-race shared-handle concurrency.

---

## 2. Empirical crossovers, stacking ablation, and stage breakdown

### 2.1 128k-vocab `W4A16` LM head shootout (`M = 1`, `gs = 64`, affine zeros)

Single-token projection `[1, H] x [V, H]^T` on 10-core CPU NEON (`bm_sme_qgemm_w4a16_f16`) vs standalone Metal GPU (`bm_gpu_qgemm_run`):

| Vocab `V` | Hidden `H` | Table size | CPU NEON (us) | GPU wall (us) | GPU kernel (us / GB/s) | Winner |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| `1,024` | `2,048` | `1.08 MiB` | **29.0** | 106.6 | 30.1 (`37.5 GB/s`) | **CPU 3.68x** |
| `8,192` | `2,048` | `8.62 MiB` | 218.7 | **193.7** | 112.0 (`80.7 GB/s`) | **GPU 1.13x** |
| `32,000` | `2,048` | `33.69 MiB` | 623.7 | **424.3** | 328.4 (`107.6 GB/s`) | **GPU 1.47x** |
| `128,256` | `2,048` | `135.04 MiB` | 2,390.6 | **597.5** | **505.5** (`280.1 GB/s`) | **GPU 4.00x** |
| `128,256` | `3,072` | `202.55 MiB` | 3,476.0 | **883.8** | **792.6** (`267.9 GB/s`) | **GPU 3.93x** |
| `128,256` | `4,096` | `270.07 MiB` | 4,562.2 | **1,136.1** | **1,045.2** (`270.9 GB/s`) | **GPU 4.02x** |

The CPU/GPU crossover falls at **`V * H ~= 8M` elements**: small vocabularies (`<= 8M` elements) avoid Metal launch latency and win up to `3.68x` on CPU, while 32k–128k LM heads saturate GPU memory bandwidth (`268–280 GB/s`) and beat CPU NEON by **`4.0x`**.

### 2.2 `M = 1` `W1.58A4` small-to-large crossover (`1-CB` GPU vs zero-Metal pure-CPU)

Warmed end-to-end single-token decode across model scales (separate GPU and CPU warmup loops):

| Model | `L` | `H` | `V` | Total active weights | `1-CB` GPU wall (GPU ms) | `BM_LLM_HETERO` CPU (ms) | Winner (`GPU / HET`) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `tiny-4L-H512` | 4 | 512 | 4,096 | `4.1 MiB` | 0.595 (`0.424`) | **0.140** | **CPU 4.24x** |
| `small-6L-H768` | 6 | 768 | 4,096 | `10.6 MiB` | 0.695 (`0.504`) | **0.287** | **CPU 2.42x** |
| `med-8L-H1024` | 8 | 1024 | 4,096 | `31.2 MiB` | 0.833 (`0.632`) | **0.654** | **CPU 1.27x** |
| `med-12L-H1024` | 12 | 1024 | 32,000 | `60.3 MiB` | **1.095** (`0.857`) | 1.119 | **1-CB GPU 1.02x** |
| `1B-1L-H2048` | 1 | 2048 | 4,096 | `18.8 MiB` | **0.335** (`0.192`) | 0.483 | **1-CB GPU 1.44x** |
| `1B-4L-H2048` | 4 | 2048 | 4,096 | `62.3 MiB` | **0.723** (`0.550`) | 1.292 | **1-CB GPU 1.79x** |
| `1B-16L-V4k` | 16 | 2048 | 4,096 | `236.3 MiB` | **2.375** (`2.110`) | 5.107 | **1-CB GPU 2.15x** |
| `1B-16L-V128k` | 16 | 2048 | 128,256 | `367.0 MiB` | **2.864** (`2.595`) | 5.717 | **1-CB GPU 2.00x** |

On single-layer benchmarks, one layer (`14–55 MiB`) fits inside P-core L2/SLC and pays a full Metal submit per layer, letting pure-CPU win. Across a complete `L`-layer production LLM (`367 MiB – 1.94 GiB`), total weights exceed CPU caches by `10x–60x` while `1-CB` stacking amortizes Metal submit overhead across all `L` layers (`~6–15 us/layer`) and streams at GPU DRAM bandwidth (`200–273 GB/s`), giving **`1-CB` GPU a `2.0x` advantage** on 1B/3B/8B while pure-CPU keeps up to **`4.24x`** advantage on compact L2-resident models (`<= 32 MiB`).

### 2.3 `1-CB` stacked vs `L-CB` per-layer submission & per-stage GPU breakdown (`1x1024`)

Complete end-to-end single-token decode (`tokens -> embed -> L SubLN BitNet layers -> final RMSNorm -> 128,256-vocab W4A16 LM head -> 2-stage GPU argmax`, tight KV `max_seq_len == seq_kv`):

| Model (`L, H, I`) | Weights (`layers + LM`) | `1-CB` wall (ms) | `1-CB` GPU (ms) | **`1-CB` tok/s** | `L-CB` wall (ms) | **Stacking gain** | `1L` GPU (`x L` ms) | `128k` LM GPU (ms) | Argmax delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **Llama-3.2 1B** (`16, 2048, 8192`) | `232.0 + 135.0` (`367.0 MiB`) | **2.865–2.901** | 2.608–2.630 | **344.7–349.1** | 4.250 | **1.46x** | 0.139 (`2.225`) | 0.536 | `0.016 ms` |
| **Llama-3.2 3B** (`28, 3072, 8192`) | `672.0 + 202.6` (`874.6 MiB`) | **5.875–5.891** | 5.532–5.543 | **169.8–170.2** | 8.273 | **1.41x** | 0.178 (`4.978`) | 0.828 | `< 0.01 ms` |
| **Llama-3.1 8B** (`32, 4096, 14336`) | `1664.0 + 270.1` (`1934.1 MiB`) | **10.873–10.994** | 10.519–10.630 | **91.0–92.0** | 13.651 | **1.24x** | 0.306 (`9.780`) | 1.080 | `0.010 ms` |

Key findings:
- **Stacking gain**: folding `L + 2` separate Metal command buffers into one `MTLCommandBuffer` reclaims **`1.35 ms`** on 1B (`1.46x`), **`2.40 ms`** on 3B (`1.41x`), and **`2.66 ms`** on 8B (`1.24x`).
- **Tied `W4A16` vs tied `FP16` LM head (1B `1x4096`)**: quantizing the tied `[128256, 2048]` table from FP16 (`501.0 MiB`) to `W4A16` (`135.0 MiB`) accelerates full 1B decode from `5.118 ms` (`195.4 tok/s`) to **`3.386 ms` (`295.4 tok/s`, `1.51x` faster)** and cuts total model footprint from `733 MiB` to **`367 MiB`**.
- **Fused 2-stage GPU argmax**: scanning `128,256` FP16 logits resident in GPU L2/SLC immediately after the LM head adds `<= 16 us` (`0.09%–0.55%` of total step time) while returning only 4 bytes to the host.
- **Zero-copy strided KV caches at partial occupancy (`seq_kv < max_seq_len`)**: `bm_transformer_bitnet` passes `kv_stride = max_seq_len` directly into `bm_sdpa_encode_strided`, completely eliminating per-layer KV prefix copies across all `L` layers during autoregressive generation. Inside a fixed `max_seq_len = 8192` KV cache (`128,256`-vocab `W4A16` LM head + 2-stage GPU argmax), single-token latency scales strictly with active `seq_kv`:
  - **Llama-3.2 1B (16L)**: `seq_kv = 256` -> **`2.71–2.76 ms` (`362–369 tok/s`, GPU `2.43 ms` = `411 tok/s`)**; `seq_kv = 1024` -> **`2.85–2.99 ms` (`334–351 tok/s`, `1.25x` faster vs prefix copy)**; `seq_kv = 4096` -> **`3.37–3.56 ms` (`281–297 tok/s`, `1.84x` faster)**.
  - **Llama-3.2 3B (28L)**: `seq_kv = 256` -> **`5.38–5.69 ms` (`176–186 tok/s`, `1.14x`)**; `seq_kv = 1024` -> **`5.83–6.16 ms` (`162–172 tok/s`, `1.42x`)**; `seq_kv = 4096` -> **`7.40–7.69 ms` (`130–135 tok/s`, `2.28x` faster)**.
  - **Llama-3.1 8B (32L)**: `seq_kv = 256` -> **`10.43 ms` (`95.8–95.9 tok/s` wall, GPU `10.10 ms` = `99.0 tok/s`)** in `W1.58A4` and **`10.63 ms` (`94.1 tok/s` wall, GPU `10.43 ms` = `95.9 tok/s`)** in `W1.58A8`; `seq_kv = 1024` -> **`10.95 ms` (`91.3 tok/s`, `A4`) / `11.24 ms` (`89.0 tok/s`, `A8`)**; `seq_kv = 4096` -> **`12.56 ms` (`79.6 tok/s`, `A4`) / `12.57 ms` (`79.5 tok/s`, `A8`)**; `seq_kv = 8192` -> **`14.52 ms` (`68.9 tok/s`)**. On `M = 1`, the `270.1 MiB` `128k` `W4A16` LM head already runs at `1.057 ms` (`268.2 GB/s`, `98.2%` of M4 Pro hardware DRAM peak), saving `~11–30 us` vs `qgemv_m1_4r` and keeping `W1.58A4` `seq_kv = 256` GPU time at `10.10 ms` (`99.0 tok/s`); on full-sequence batched logits (`8x1024`, `logits_last_only = 0`, where the LM head runs `8 x 128256 x 4096`), `qgemm_8x32x64` cuts LM-head GPU time from `2.036 ms` to **`1.534 ms` (`1.33x`)**, saving `0.25–0.51 ms` end-to-end (`34.21 -> 33.70 ms` in `A8`, `30.49 -> 30.25 ms` in `A4`).

### 2.4 Full 16-layer Llama-3.2 1B prefill `GPU` vs `HETERO` crossover

End-to-end 16-layer Llama-3.2 1B prefill (`embed + 16 SubLN layers + final RMSNorm + last-token 128k LM head + argmax`):

| Prompt (`M`) | `W1.58A8` GPU (ms) | `W1.58A8` HETERO (ms) | `A8` boost | `W1.58A4` GPU (ms) | `W1.58A4` HETERO (ms) | `A4` boost | `A4` tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `32` | **14.66** | 21.84 | 0.671x | 14.65 | **13.77** | **1.064x** | 2,324 |
| `64` | **23.34** | 32.10 | 0.727x | 23.33 | **20.20** | **1.155x** | 3,168 |
| `128` | **41.69** | 51.88 | 0.804x | 41.67 | **30.04** | **1.387x** | 4,262 |
| `256` | 77.49 | **63.31** | **1.224x** | 77.45 | **51.10** | **1.516x** | 5,010 |
| `512` | 148.65 | **103.11** | **1.442x** | 148.62 | **89.28** | **1.665x** | 5,735 |
| `1024` | 299.13 | **191.63** | **1.561x** | 299.13 | **159.49** | **1.876x** | **6,421** |

4-tile SME2 `BMOPA` (`W1.58A4`) crosses over to whole-machine hybrid at **`M = 32`** (`1.064x`) and reaches **`1.88x` (`6,421 tok/s`)** at `M = 1024`, while SME2 `SMOPA` (`W1.58A8`) crosses over between `M = 128` (`15.6 GFLOP/layer`, GPU wins) and `M = 256` (`31.1 GFLOP/layer`, HETERO wins `1.22x` up to `1.56x`).

---

## 3. Apple 16-layer `MPSGraph` BitNet b1.58 audit

To give Apple's official framework its strongest formulation on full 16-layer Llama-3.2 1B BitNet b1.58, `tools/bm/vs_llm_bitnet.m` builds and races **five** complete 16-layer `MPSGraph` models using **pre-transposed FP16 ternary weights** (`[K, N]`, which outperform `UInt4` dequant by `~2.2x` in `MPSGraph` on M4 Pro) plus symmetric `MTLSharedEvent` `.ev` spin-wait (`<best>.ev`) on every sweep:

1. **Bit-exact `UInt8` `W4A16` embedding gather**: because macOS 27.2 `mps.gather` rejects `MPSDataTypeUInt4`, Apple's baseline gathers only the active `M` token rows as `UInt8` (`[V, H/2]` and `[V, ng/2]`) + `Float16` (`[V, ng]`) and unpacks nibbles on those `M` rows bit-identically to `bm_qgemm_dequantize_w4a16`.
2. **Monolithic 16-layer graph (`full.l1`, `full.l0`, `full.exec`)**: encodes the complete 16-layer BitNet model (W4A16 embed + 16 SubLN layers with exact per-token absmax `rint`/`clamp` activation quantization + final RMSNorm + 128k `W4A16` LM head + `argMax`), racing `OptimizationLevel1`, `OptimizationLevel0`, and pre-compiled `MPSGraphExecutable` with explicit mapping of both `exec.feedTensors` and `exec.targetTensors`.
3. **Single-CB stacked 16-layer `MPSGraphExecutable`s (`stk.l1`, `stk.l0`)**: compiles one embedding executable, one reusable single-layer BitNet executable (encoded 16 times across ping-pong activation buffers), and one LM-head+argmax executable into **one single `MPSCommandBuffer`**.
4. **Why racing all 5 matters**: `stk.l0.ev` and `stk.l1.ev` won short/medium decode (`1x512`, `1x1024`) and `128x128` prefill, while `full.exec.ev` / `full.l1` won `1x4096` decode and `512x512`–`1024x1024` prefill.

---

## 4. Head-to-head `bm vs` benchmarks (Full 16-layer Llama-3.2 1B BitNet b1.58)

All four cases run the complete 16-layer Llama-3.2 1B BitNet b1.58 model (`L=16, H=2048, I=8192, Hq=32, Hkv=8, D=64, V=128256, gs=64, SubLN=1`, tied affine `W4A16` embed & LM head, `367.0 MiB` active weights). Every run verifies all `128,256` output logits (`max_err`, `mae`) **and** exact `argmax` token ID on both sides against one shared `double`-precision CPU reference (`0` failures across all 14 rows; all `8/8` `--corrupt ours` / `--corrupt base` probes exit `1`).

### 4.1 Decode: `llm.bitnet.decode` (`W1.58A8`) & `llm.bitnet.a4.decode` (`W1.58A4`) (`--reps 12 --sweeps 5 --cold`)

| Case | Size (`MxC`) | Winning Apple base | Base (ms) | Ours (ms) | **Hot ratio** | 5-sweep range | **Cold ratio** | Apple tok/s | **Ours tok/s (hot/cold)** | `max_err` / `mae` / `argmax` |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| `llm.bitnet.decode` | `1x512` | `stk.l1.ev,stk.l0.ev` | 14.990 | **2.795** | **5.362x** | 5.316–5.448 | **5.419x** | 66.7 | **357.7 / 361.5** | `1.38e-2` / `2.12e-3` / `19175` exact |
| `llm.bitnet.decode` | `1x1024` | `stk.l1.ev,full.exec.ev,stk.l0.ev` | 15.355 | **2.927** | **5.246x** | 5.177–5.356 | **5.276x** | 65.1 | **341.7 / 342.8** | `1.30e-2` / `2.20e-3` / `92648` exact |
| `llm.bitnet.decode` | `1x4096` | `full.exec.ev,stk.l0.ev` | 16.519 | **3.455** | **4.781x** | 4.763–4.811 | **4.789x** | 60.5 | **289.4 / 289.8** | `1.18e-2` / `2.08e-3` / `123646` exact |
| `llm.bitnet.decode` | `8x1024` | `stk.l1.ev,full.exec.ev,stk.l0.ev` | 16.950 | **7.541** | **2.248x** | 2.239–2.322 | **2.271x** | 472.0 | **1,060.9 / 1,071.3** | `1.18e-2` / `1.92e-3` / `83019` exact |
| `llm.bitnet.a4.decode` | `1x512` | `stk.l1.ev,stk.l0.ev` | 14.982 | **2.697** | **5.556x** | 5.460–5.765 | **5.659x** | 66.7 | **370.8 / 377.0** | `7.61e-2` / `1.25e-2` / `18384` exact |
| `llm.bitnet.a4.decode` | `1x1024` | `stk.l0.ev,stk.l1.ev` | 15.451 | **2.857** | **5.408x** | 5.353–5.454 | **5.475x** | 64.7 | **350.0 / 353.3** | `6.75e-2` / `1.20e-2` / `123961` exact |
| `llm.bitnet.a4.decode` | `1x4096` | `stk.l1.ev,stk.l0.ev` | 16.541 | **3.385** | **4.887x** | 4.857–5.361 | **4.933x** | 60.5 | **295.4 / 297.9** | `7.62e-2` / `1.26e-2` / `73807` exact |
| `llm.bitnet.a4.decode` | `8x1024` | `stk.l0.ev,full.exec.ev` | 17.058 | **6.650** | **2.565x** | 2.533–2.728 | **2.593x** | 469.0 | **1,203.0 / 1,216.8** | `8.73e-2` / `1.43e-2` / `112602` exact |

*In interleaved A/B on `llm.bitnet.decode` / `llm.bitnet.a4.decode`, `qgemv_m1_2r` improves all `1x*` decode steps by `+0.4%–1.2%` (`2.705 -> 2.672 ms` at `A4 1x512`, `2.942 -> 2.909 ms` at `A8 1x1024`) while `8x1024` (`logits_last_only = 1`, which runs `M = 1` on the LM head) stays flat (`1.000x`, `6.642 -> 6.644 ms`). When callers request all `M` token logits (`logits_last_only = 0`), the standalone `8 x 128,256 x 2,048` LM head jumps `1.170x` (`991.6 -> 847.2 us`) and `16 x 128,256 x 2,048` jumps `2.191x` (`2.816 -> 1.285 ms`, `7.85x` vs Apple).*

Apple's 16-layer `MPSGraph` FP16-ternary model must read `1.82 GiB` of unpacked FP16 weights per token (8x larger than 2-bit bitplanes) plus the `135 MiB` LM head (`~15.1–16.6 ms` per token, `60–66 tok/s`). Our `1-CB` stacked 2-bit ternary engine reads only `367 MiB + KV`, sustaining **`289–374 tok/s`** (`4.79x–5.66x` faster than Apple) on single-token decode and **`1,058–1,071 tok/s`** (`2.27x–2.30x`, `W1.58A8`) / **`1,197–1,213 tok/s`** (`2.57x–2.61x`, `W1.58A4`) on batch-8 decode.

### 4.2 Prefill: `llm.bitnet.prefill` (`W1.58A8`) & `llm.bitnet.a4.prefill` (`W1.58A4`) (`--reps 6 --sweeps 5 --cold`)

| Case | Size (`MxC`) | Winning Apple base | Base (ms) | Ours (ms) | **Hot ratio** | 5-sweep range | **Cold ratio** | Ours mode | Apple tok/s | **Ours tok/s (hot/cold)** | `max_err` / `mae` / `argmax` |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- | --- |
| `llm.bitnet.prefill` | `128x128` | `stk.l0.ev,stk.l1.ev,full.exec.ev` | 45.712 | **41.715** | **1.096x** | 1.095–1.097 | **1.096x** | `GPU` | 2,800 | **3,068 / 3,069** | `4.90e-2` / `8.81e-3` / `53527` exact |
| `llm.bitnet.prefill` | `512x512` | `full.exec.ev` | 153.953 | **103.459** | **1.488x** | 1.421–1.493 | **1.485x** | `HETERO` | 3,326 | **4,949 / 4,934** | `4.30e-2` / `7.31e-3` / `122629` exact |
| `llm.bitnet.prefill` | `1024x1024` | `full.exec.ev,full.l1` | 303.949 | **191.142** | **1.590x** | 1.399–1.595 | **1.575x** | `HETERO` | 3,369 | **5,357 / 5,301** | `3.63e-2` / `6.25e-3` / `16310` exact |
| `llm.bitnet.a4.prefill` | `128x128` | `stk.l1.ev,stk.l0.ev` | 45.710 | **30.738** | **1.487x** | 1.259–1.498 | **1.496x** | `HETERO` | 2,800 | **4,164 / 4,185** | `8.69e-1` / `1.44e-1` / `127080` exact |
| `llm.bitnet.a4.prefill` | `512x512` | `stk.l1,full.exec,full.exec.ev` | 153.931 | **89.276** | **1.724x** | 1.720–1.753 | **1.724x** | `HETERO` | 3,326 | **5,735 / 5,738** | `7.40e-1` / `1.28e-1` / `72767` exact |
| `llm.bitnet.a4.prefill` | `1024x1024` | `stk.l1,full.l1,full.exec.ev` | 304.037 | **159.813** | **1.902x** | 1.899–1.907 | **1.905x** | `HETERO` | 3,368 | **6,407 / 6,423** | `7.17e-1` / `1.25e-1` / `85000` exact |

---

## 5. Full-model end-to-end throughput: BitNet b1.58 vs `W4A16` (1B / 3B / 8B)

Direct apples-to-apples comparison on the same Apple M4 Pro (tight KV caches `max_seq_len == seq_kv`, full `128,256`-vocab `W4A16` LM head + 2-stage GPU argmax):

### 5.1 Autoregressive decode (`1-CB` stacked GPU)

| Model | `W4A16` weights | **BitNet weights** | Shape | `W4A16` (ms / tok/s) | **`W1.58A8` (ms / tok/s)** | **`W1.58A4` (ms / tok/s)** | **BitNet vs W4A16** | BitNet BW |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| **Llama-3.2 1B** (`16L`) | `635.3 MiB` | **`367.0 MiB`** (`1.73x` smaller) | `1x1024` | `3.671 ms` / `272.4` | **`2.901 ms` / `344.7`** | **`2.865 ms` / `349.1`** | **1.28x** | `146.1 GB/s` |
| **Llama-3.2 1B** (`16L`) | `635.3 MiB` | **`367.0 MiB`** | `1x4096` | `4.125 ms` / `242.4` | **`3.386 ms` / `295.4`** | **`3.402 ms` / `293.9`** | **1.22x** | `153.3 GB/s` |
| **Llama-3.2 3B** (`28L`) | `1,651.6 MiB` | **`874.6 MiB`** (`1.89x` smaller) | `1x1024` | `8.382 ms` / `119.3` | **`5.875 ms` / `170.2`** | **`5.891 ms` / `169.8`** | **1.43x** | `176.1 GB/s` |
| **Llama-3.2 3B** (`28L`) | `1,651.6 MiB` | **`874.6 MiB`** | `1x4096` | `9.857 ms` / `101.5` | **`7.363 ms` / `135.8`** | **`7.449 ms` / `134.2`** | **1.34x** | `188.4 GB/s` |
| **Llama-3.1 8B** (`32L`) | `3,858.1 MiB` | **`1,934.1 MiB`** (`2.00x` smaller) | `1x1024` | `17.736 ms` / `56.4` | **`10.994 ms` / `91.0`** | **`10.873 ms` / `92.0`** | **1.63x** | `198.9 GB/s` |
| **Llama-3.1 8B** (`32L`) | `3,858.1 MiB` | **`1,934.1 MiB`** | `1x4096` | `19.267 ms` / `51.9` | **`12.432 ms` / `80.4`** | **`12.541 ms` / `79.7`** | **1.55x** | `206.3 GB/s` |
| **Llama-3.1 8B** (`32L`) | `3,858.1 MiB` | **`1,934.1 MiB`** | `1x8192` | — | **`14.587 ms` / `68.6`** | **`14.578 ms` / `68.6`** | — | **`212.8 GB/s`** |

### 5.2 Prompt prefill (`1024x1024`, whole-machine GPU + CPU SME2 `BM_LLM_HETERO`)

| Model | `W1.58A8` GPU (ms) | **`W1.58A8` HETERO (ms / tok/s)** | `A8` boost | **`W1.58A4` HETERO (ms / tok/s)** | **`A4` boost** |
| --- | ---: | --- | ---: | --- | ---: |
| **Llama-3.2 1B** (`16L`) | 299.1 | **`191.6 ms` / `5,344 tok/s`** | **1.561x** | **`159.5 ms` / `6,421 tok/s`** | **1.876x** |
| **Llama-3.2 3B** (`28L`) | 849.0 | **`508.7 ms` / `2,013 tok/s`** | **1.669x** | **`431.2 ms` / `2,375 tok/s`** | **1.969x** |
| **Llama-3.1 8B** (`32L`) | 2,044.2 | **`1,159.5 ms` / `883 tok/s`** | **1.763x** | **`940.8 ms` / `1,088 tok/s`** | **2.174x** |

---

## 6. 60-second sustained autoregressive generation thermal hold (Full 32-layer Llama-3.1 8B BitNet b1.58)

Continuous autoregressive single-token generation on the full 32-layer Llama-3.1 8B BitNet b1.58 model (`1,664.0 MiB` 2-bit ternary layers + `270.1 MiB` 128k `W4A16` LM head + `512.0 MiB` 4K FP16 KV cache = **`2.39 GiB` active DRAM traffic per token**, feeding each generated `argmax` token directly into the next step):

| Window (s) | Tokens | Throughput (tok/s) | Caller-observed DRAM BW (GB/s) |
| --- | ---: | ---: | ---: |
| `0.0–5.0` | 399 | **79.7** | 204.3 |
| `5.0–10.0` | 397 | 79.3 | 203.3 |
| `10.0–15.0` | 397 | 79.4 | 203.6 |
| `15.0–20.0` | 398 | 79.6 | 204.1 |
| `20.0–25.0` | 399 | 79.6 | 204.2 |
| `25.0–30.0` | 399 | 79.7 | 204.3 |
| `30.0–35.0` | 399 | 79.7 | 204.3 |
| `35.0–40.0` | 399 | 79.6 | 204.3 |
| `40.0–45.0` | 398 | 79.5 | 204.0 |
| `45.0–50.0` | 398 | 79.6 | 204.1 |
| `50.0–55.0` | 398 | 79.5 | 203.8 |
| **Total (`60.01 s`)** | **`4,774`** | **Initial `79.7` / Steady `79.5` (`99.8%` kept, mean `79.6 tok/s`)** | **`204.1 GB/s` (`12.25 TB` read)** |

Full end-to-end `bm_llm_bitnet_generate(8B, 64-tok prompt -> 64 generated tokens)` also ran cleanly (`status=ok`, prefill `144.1 ms` / `444 tok/s`, decode 63 steps `675.2 ms` / `93.3 tok/s`). In a 20-second real sequential-KV generation run inside a `max_seq_len = 4096` cache (`pos = 256 -> ~2050`, writing each step's KV pair and running the full 128k LM head + argmax via zero-copy strided FlashDecoding), 32-layer Llama-3.1 8B sustained **`87.7 tok/s`** (`1,754` tokens, `91.3 -> 85.5 tok/s` tracking KV growth) in `W1.58A8` and **`89.8 tok/s`** (`1,796` tokens, `91.5 -> 90.3 tok/s`) in `W1.58A4` with zero thermal throttling.

---

## 7. Verification

- **`test_llm_bitnet` (non-hardware)**: exhaustive `bm_llm_bitnet_desc_check` validation across layer counts (`1..BM_LLM_MAX_LAYERS`), vocabulary bounds, boolean flags, `lm_head_group_size` rules, nested BitNet layer descriptors, and 64-bit byte-size overflow checks.
- **`llm_bitnet_hw` (hardware)**:
  1. Multi-layer `double`-precision CPU reference matrix covering `W1.58A8` & `W1.58A4`, `SubLN=1` & `SubLN=0`, tied/untied affine/symmetric `W4A16` & `FP16` embed/LM head, `logits_last_only=0/1`, `D=64/128`, half-split & interleaved RoPE, ragged vocabularies (`V = 1, 137, 193, 257, 1001, 4099`), and cross-block equal-max argmax tie-breaking.
  2. Exact bit-for-bit (`memcmp == 0`) equivalence of `1-CB` shared `layer_exec` vs `L` separate `bm_transformer_bitnet` executors vs `L-CB` per-layer submission across logits and all `L` KV caches for both `W1.58A8` and `W1.58A4`.
  3. Autoregressive prompt + single-token decode equivalence and `bm_llm_bitnet_generate` (greedy + seeded stochastic `top_k`/`top_p` + boundary `max_new_tokens == 1` and exact `max_seq_len`).
  4. `BM_LLM_GPU` vs `BM_LLM_HETERO` parity across `seq_q = 1` (zero-Metal pure-CPU, `gpu_ns == 0.0`), `seq_q = 17` (NULL `w_sum` auto-computation), `seq_q = 72` (`logits_last_only = 0` hetero LM head), and FP16 LM head.
  5. Direct 3-layer Apple `MPSGraph` BitNet b1.58 parity for both `W1.58A8` and `W1.58A4` (decode and prefill).
  6. Exhaustive 24-slot NULL / undersized / `MTLStorageModePrivate` rejection in `BM_LLM_HETERO`, private-buffer acceptance in `BM_LLM_GPU` & `BM_LLM_AUTO` fallback, and out-of-range token ID rejection (`BM_ERR_RANGE`).
  7. 6-caller concurrent independent-handle and shared-handle stress passing ThreadSanitizer (`TSAN_OPTIONS=halt_on_error=1`) with zero data races.
- **Static & build hygiene**: `-Wall -Wextra -Werror` zero warnings across Release, Debug, ASan+UBSan, and TSan; `otool -L libbaremetal.dylib` 100% Apple-compute-free; `tests/check_streaming.sh` zero SVE instructions outside streaming mode (including `test_llm_bitnet`).

---

## 8. Paged & Quantized (`Int8`/`Q4`) KV-Cache & Continuous-Batching Multi-Layer BitNet b1.58 Engine

`include/baremetal/llm_bitnet.h` and `src/llm_bitnet.m` add a 100% ABI-compatible paged, quantized (`Int8`/`Q4`) KV-cache and continuous-batching path for `bm_llm_bitnet` supporting both **`W1.58A8`** and **`W1.58A4`** and both **`has_sub_norm == 0`** and **`has_sub_norm == 1`**. Stacking 2-bit ternary weights (`2.00x` smaller than `W4A16`) with `Q4` affine paged KV caches (`3.71x` smaller than FP16 KV) fits a complete **32-layer Llama-3.1 8B BitNet b1.58 model at full 128K context (`131,072` tokens)** into just **`6.20 GiB`** of unified memory (`1.89 GiB` weights + `4.31 GiB` Q4 KV) at **`21.6–21.7 tok/s`** on Apple M4 Pro.

### 8.1 Public API & single-CB continuous-batching pipeline (`include/baremetal/llm_bitnet.h`)

- `bm_llm_bitnet_paged_kv_cache`: carries per-layer `k_cache[L]`/`v_cache[L]`, optional `k_scales[L]`/`v_scales[L]` (for `I8`/`Q4`), optional `k_zeros[L]`/`v_zeros[L]` (for affine `has_zeros = 1`), plus shared batch metadata (`block_tables`, `seq_lens`, optional `pos_offsets`).
- `bm_llm_bitnet_paged_prepare`: pre-compiles all paged Metal pipelines (embedding, paged BitNet layers, `llm_bn_gather_last_f16`, final RMSNorm, W4A16/FP16 LM head, 2-stage batched deterministic GPU argmax) and pre-allocates activation scratch for `M = batch * seq_q`, `argmax_rows_cap`, and private `[batch, V]` batch logits scratch.
- `bm_llm_bitnet_paged_forward_encode` / `bm_llm_bitnet_paged_forward`: encodes the entire `L`-layer continuous-batching step into **one `MTLCommandBuffer`**:
  1. CPU `< vocab_size` validation across all `M = batch * seq_q` token IDs (`BM_ERR_RANGE` before any GPU dispatch; GPU embedding kernels also clamp OOB IDs).
  2. Batched FP16 or `W4A16` token embedding `[M, H]`.
  3. All `L` paged BitNet layers via `bm_transformer_bitnet_paged_encode` sharing **one `layer_exec`** with ping-pong `[M, H]` hidden buffers.
  4. When `logits_last_only == 1 && seq_q > 1`, `llm_bn_gather_last_f16` compacts `[batch, seq_q, H]` to `[batch, H]` (rows `b * seq_q + (seq_q - 1)`); when `seq_q == 1`, zero gather is needed (`lm_rows = batch`).
  5. Final `RMSNorm` + `128,256`-vocab `W4A16`/FP16 LM head across `[lm_rows, H] -> [lm_rows, V]`. When `logits_buf == NULL`, logits stay inside the engine's private `[lm_rows, V]` scratch and only **`4 * lm_rows` bytes** of deterministic `uint32_t` argmax token IDs (`grid.y = lm_rows`, lowest index wins on ties) are read back to the host.
  6. Full `pthread_mutex_t` serialization makes shared handles race-free across concurrent callers mixing contiguous and paged requests (`0` TSan races).

### 8.2 Head-to-head `bm vs` benchmarks (Full 16-layer Llama-3.2 1B BitNet b1.58 `W1.58A4`, `SubLN=1`, `V=128,256`)

Four new `bm vs` cases (`tools/bm/vs_llm_bitnet.m`, `tools/bm/cmd_vs.c`) run the full 16-layer Llama-3.2 1B BitNet b1.58 model (`L=16, H=2048, I=8192, Hq=32, Hkv=8, D=64, V=128256, gs=64, SubLN=1`, tied affine `W4A16` embed/LM head, `367.0 MiB` active weights, `--reps 10 --sweeps 5 --cold`), racing all **6 official 16-layer Apple `MPSGraph` formulations** (`full.l1`, `full.l0`, `full.exec`, `stk.l1`, `stk.l0`, plus `stk.gnd` (`gatherND` page gather) for FP16/Q4 or `stk.dqg` (`dequantize -> gather`) for Int8) and symmetric `MTLSharedEvent` `.ev` spin-wait (`<best>.ev`). Every sweep verifies **all `batch * 128,256` logits** (`max_err`, `mae`) and **exact `argmax`** on both sides against one shared `double`-precision CPU reference (`0` failures across all 16 rows; all `8/8` `--corrupt ours` and `--corrupt base` probes exit `1`).

| Case | Size (`BxC`) | Winning Apple base | Base (ms) | **Ours (ms)** | **Hot ratio** | 5-sweep range | **Cold ratio** | Apple tok/s | **Ours tok/s (hot/cold)** | `max_err` / `mae` / `argmax` |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| `llm.bitnet.paged.decode` | `1x1024` | `stk.gnd.ev` | 16.466 | **2.823** | **5.833x** | 5.769–5.864 | **5.895x** | 60.7 | **354.2 / 357.7** | `6.09e-2` / `9.81e-3` / `20168` exact |
| `llm.bitnet.paged.decode` | `1x4096` | `full.l1,stk.gnd.ev` | 19.920 | **3.240** | **6.149x** | 6.120–7.049 | **6.188x** | 50.2 | **308.7 / 309.9** | `7.07e-2` / `1.29e-2` / `89435` exact |
| `llm.bitnet.paged.decode` | `1x16384` | `stk.gnd.ev` | 34.184 | **4.856** | **7.040x** | 7.004–7.341 | **7.119x** | 29.3 | **205.9 / 208.2** | `9.83e-2` / `1.52e-2` / `19832` exact |
| `llm.bitnet.paged.decode` | `1x32768` | `stk.gnd.ev` | 53.839 | **6.911** | **7.790x** | 7.766–8.197 | **7.828x** | 18.6 | **144.7 / 145.3** | `9.94e-2` / `1.50e-2` / `66108` exact |
| `llm.bitnet.kv8.decode` | `1x1024` | `stk.l1.ev,stk.dqg.ev,full.exec.ev` | 20.224 | **2.823** | **7.164x** | 7.123–7.255 | **7.281x** | 49.4 | **354.2 / 357.6** | `8.42e-2` / `1.33e-2` / `70572` exact |
| `llm.bitnet.kv8.decode` | `1x4096` | `full.l1.ev,full.exec.ev` | 34.995 | **3.095** | **11.307x** | 11.269–11.352 | **11.448x** | 28.6 | **323.1 / 327.0** | `8.03e-2` / `1.32e-2` / `101696` exact |
| `llm.bitnet.kv8.decode` | `1x16384` | `stk.l0.ev,stk.dqg,full.exec.ev` | 100.207 | **4.387** | **22.841x** | 22.670–24.667 | **22.862x** | 10.0 | **227.9 / 229.1** | `8.14e-2` / `1.36e-2` / `20616` exact |
| `llm.bitnet.kv8.decode` | `1x32768` | `full.l0.ev,full.l1.ev,full.exec.ev` | 189.388 | **5.879** | **32.212x** | 31.604–32.532 | **32.745x** | 5.3 | **170.1 / 172.9** | `1.10e-1` / `1.63e-2` / `80012` exact |
| `llm.bitnet.kv4.decode` | `1x1024` | `stk.l0.ev,stk.l1.ev` | 16.512 | **2.853** | **5.787x** | 5.733–5.810 | **6.077x** | 60.6 | **350.5 / 362.7** | `7.53e-2` / `1.29e-2` / `94190` exact |
| `llm.bitnet.kv4.decode` | `1x4096` | `full.exec.ev,full.l1,stk.l0.ev` | 20.395 | **3.114** | **6.549x** | 6.512–6.822 | **6.649x** | 49.0 | **321.1 / 325.8** | `8.15e-2` / `1.41e-2` / `35468` exact |
| `llm.bitnet.kv4.decode` | `1x16384` | `stk.l1.ev,full.exec.ev,stk.l0.ev` | 38.749 | **4.401** | **8.804x** | 8.749–8.924 | **8.896x** | 25.8 | **227.2 / 230.2** | `8.21e-2` / `1.37e-2` / `59247` exact |
| `llm.bitnet.kv4.decode` | `1x32768` | `full.exec.ev` | 65.378 | **5.791** | **11.289x** | 11.217–11.336 | **11.388x** | 15.3 | **172.7 / 174.1** | `9.33e-2` / `1.54e-2` / `1229` exact |
| `llm.bitnet.batch.decode` | `4x4096` | `stk.l1.ev,full.exec.ev` | 36.769 | **5.413** | **6.793x** | 6.689–6.847 | **6.846x** | 108.8 | **739.0 / 746.8** | `8.52e-2` / `1.24e-2` / `93727` exact |
| `llm.bitnet.batch.decode` | `8x4096` | `full.exec.ev,stk.l1.ev,stk.l0.ev` | 59.521 | **7.709** | **7.721x** | 7.698–7.817 | **7.728x** | 134.4 | **1,037.7 / 1,037.9** | `8.83e-2` / `1.33e-2` / `93271` exact |
| `llm.bitnet.batch.decode` | `16x4096` | `stk.l1.ev,stk.l0.ev,full.l1.ev` | 112.786 | **13.093** | **8.614x** | 8.552–8.672 | **8.606x** | 141.9 | **1,222.0 / 1,219.6** | `9.80e-2` / `1.35e-2` / `41251` exact |
| `llm.bitnet.batch.decode` | `8x8192` | `full.exec.ev,stk.l0.ev,full.l1.ev` | 103.783 | **9.357** | **11.092x** | 11.032–11.127 | **11.111x** | 77.1 | **855.0 / 855.6** | `8.61e-2` / `1.31e-2` / `120489` exact |

Key observations:
- **Fused quantized paged FlashDecoding vs `MPSGraph` dequantize-then-gather**: on `1x32768`, `MPSGraph` must materialize dequantized FP16 KV pages in DRAM across all 16 layers (`53.8 ms` FP16, `65.4 ms` Q4, `189.4 ms` Int8), whereas our fused single-CB BitNet + quantized paged FlashDecoding engine reads `Q4` and `Int8` pages on the fly in registers, reaching **`172.7–174.1 tok/s`** (`11.29x–11.39x` on `Q4`) and **`170.1–172.9 tok/s`** (`32.21x–32.75x` on `Int8`).
- **Continuous batching (`llm.bitnet.batch.decode`)**: staggered `C/4..C` sequences execute in one single-CB dispatch without padding shorter sequences to `C`, reaching **`1,222.0 system tok/s`** (`8.61x` over Apple) at `16x4096` and **`855.0 system tok/s`** (`11.09x` over Apple) at `8x8192`.

### 8.3 Full 32-layer Llama-3.1 8B BitNet b1.58 (`W1.58A4` & `W1.58A8`) long-context (128K), continuous-batching & 30s thermal hold study

Full 32-layer Llama-3.1 8B BitNet b1.58 (`L=32, H=4096, I=14336, Hq=32, Hkv=8, D=128, V=128256, SubLN=1`, tied affine `W4A16` embed/LM head `gs=64`, **`1,935.7 MiB` (`1.890 GiB`) total weights**, `block_size = 32`, shuffled physical pages, `logits_buf == NULL` 4B/seq readback; `logits_buf != NULL` is within `<= 0.13 ms`):

#### Contiguous FP16 vs Paged FP16 (`~0%` paging overhead)

| Mode | Context (`1xC`) | Contiguous FP16 (ms / tok/s) | **Paged FP16 (ms / tok/s)** | Paged GPU (ms) | Eff. DRAM BW | KV Pool | **Paging delta** |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `W1.58A4` | `1x4096` | `12.73 ms` / `78.6` | **`12.65 ms` / `79.1`** | 12.22 | `210.0 GB/s` | `0.50 GiB` | **`-0.64%`** |
| `W1.58A8` | `1x4096` | `12.73 ms` / `78.6` | **`12.83 ms` / `77.9`** | 12.42 | `206.6 GB/s` | `0.50 GiB` | `+0.83%` |
| `W1.58A4` | `1x16384` | `18.75 ms` / `53.3` | **`18.73 ms` / `53.4`** | 18.34 | `227.8 GB/s` | `2.00 GiB` | **`-0.08%`** |
| `W1.58A8` | `1x16384` | `18.94 ms` / `52.8` | **`18.96 ms` / `52.7`** | 18.56 | `225.0 GB/s` | `2.00 GiB` | `+0.12%` |
| `W1.58A4` | `1x32768` | `26.98 ms` / `37.1` | **`26.95 ms` / `37.1`** | 26.55 | **`238.2 GB/s`** | `4.00 GiB` | **`-0.14%`** |
| `W1.58A8` | `1x32768` | `27.28 ms` / `36.7` | **`27.20 ms` / `36.8`** | 26.80 | `236.0 GB/s` | `4.00 GiB` | **`-0.29%`** |

#### `Int8` symmetric & `Q4` affine paged KV (`gs = 64`) up to 128K (`131,072` tokens)

| Mode | Context (`1xC`) | `Int8` wall (ms) / **tok/s** | `Int8` GPU (ms) / GB/s | `Int8` KV (Total) | `Q4` wall (ms) / **tok/s** | `Q4` GPU (ms) / GB/s | **`Q4` KV (Total)** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `W1.58A4` | `1x4096` | `12.42` / **80.5** | `11.92` / `193.5` | `0.26` (`2.15 GiB`) | `12.33` / **81.1** | `11.89` / `182.9` | `0.13` (`2.03 GiB`) |
| `W1.58A4` | `1x16384` | `16.64` / **60.1** | `16.24` / `193.2` | `1.03` (`2.92 GiB`) | `16.08` / **62.2** | `15.69` / `166.3` | `0.54` (`2.43 GiB`) |
| `W1.58A4` | `1x32768` | `21.84` / **45.8** | `21.42` / `198.1` | `2.06` (`3.95 GiB`) | `20.92` / **47.8** | `20.51` / `155.4` | `1.08` (`2.97 GiB`) |
| `W1.58A4` | `1x65536` | `31.40` / **31.8** | `30.91` / `209.0` | `4.12` (`6.02 GiB`) | `29.41` / **34.0** | `29.00` / `149.8` | `2.16` (`4.05 GiB`) |
| **`W1.58A4`** | **`1x131072`** | `50.36` / **19.9** | `49.95` / **`218.0`** | `8.25` (`10.14 GiB`) | **`46.35` / `21.6`** | `45.96` / `144.9` | **`4.31` (`6.20 GiB`)** |
| `W1.58A8` | `1x4096` | `12.36` / **80.9** | `11.96` / `192.8` | `0.26` (`2.15 GiB`) | `12.35` / **81.0** | `11.95` / `182.0` | `0.13` (`2.03 GiB`) |
| `W1.58A8` | `1x16384` | `16.84` / **59.4** | `16.45` / `190.7` | `1.03` (`2.92 GiB`) | `16.36` / **61.1** | `15.95` / `163.5` | `0.54` (`2.43 GiB`) |
| `W1.58A8` | `1x32768` | `22.14` / **45.2** | `21.74` / `195.3` | `2.06` (`3.95 GiB`) | `20.84` / **48.0** | `20.42` / `156.1` | `1.08` (`2.97 GiB`) |
| `W1.58A8` | `1x65536` | `31.64` / **31.6** | `31.25` / `206.7` | `4.12` (`6.02 GiB`) | `29.38` / **34.0** | `28.92` / `150.2` | `2.16` (`4.05 GiB`) |
| **`W1.58A8`** | **`1x131072`** | `50.72` / **19.7** | `50.30` / **`216.5`** | `8.25` (`10.14 GiB`) | **`46.04` / `21.7`** | `45.68` / `145.8` | **`4.31` (`6.20 GiB`)** |

*Compared against 32-layer Llama-3.1 8B `W4A16` with identical `Q4` paged KV (`54.50 ms` / `18.3 tok/s` / `8.08 GiB` total at 128K), BitNet b1.58 reaches **`21.6–21.7 tok/s` (`+18.0%–18.6%` faster)** in **`6.20 GiB` total memory (`1.88 GiB` smaller)** at 128K, **`47.8–48.0 tok/s` (`1.35x` faster)** at 32K, and **`81.0–81.1 tok/s` (`1.54x` faster)** at 4K.*

#### Continuous batching on 32-layer Llama-3.1 8B BitNet b1.58 (`Q4` affine paged KV, `gs = 64`)

| Mode | Batch x Max Context | Schedule | Wall (ms) | GPU (ms) | **System tok/s** | Per-seq tok/s | Active KV |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `W1.58A4` | `4x4096` | Staggered `C/4..C` | 21.68 | 21.27 | **184.5** | 46.1 | `0.34 GiB` |
| `W1.58A4` | `8x4096` | Staggered `C/4..C` | 34.88 | 34.48 | **229.3** | 28.7 | `0.67 GiB` |
| `W1.58A4` | `16x4096` | Staggered `C/4..C` | 58.62 | 58.20 | **273.0** | 17.1 | `1.35 GiB` |
| `W1.58A4` | `8x16384` | Staggered `C/4..C` | 51.82 | 51.41 | **154.4** | 19.3 | `2.70 GiB` |
| `W1.58A4` | `4x4096` | Uniform full `C` | 22.92 | 22.52 | **174.5** | 43.6 | `0.54 GiB` |
| `W1.58A4` | `8x4096` | Uniform full `C` | 37.52 | 37.12 | **213.2** | 26.7 | `1.08 GiB` |
| `W1.58A4` | `16x4096` | Uniform full `C` | 64.29 | 63.88 | **248.9** | 15.6 | `2.16 GiB` |
| `W1.58A4` | `8x16384` | Uniform full `C` | 63.09 | 62.69 | **126.8** | 15.9 | `4.31 GiB` |
| `W1.58A8` | `4x4096` | Staggered `C/4..C` | 28.29 | 27.87 | **141.4** | 35.3 | `0.34 GiB` |
| `W1.58A8` | `8x4096` | Staggered `C/4..C` | 38.58 | 38.18 | **207.3** | 25.9 | `0.67 GiB` |
| `W1.58A8` | `16x4096` | Staggered `C/4..C` | 58.69 | 58.26 | **272.6** | 17.0 | `1.35 GiB` |
| `W1.58A8` | `8x16384` | Staggered `C/4..C` | 55.61 | 55.19 | **143.9** | 18.0 | `2.70 GiB` |
| `W1.58A8` | `4x4096` | Uniform full `C` | 29.61 | 29.21 | **135.1** | 33.8 | `0.54 GiB` |
| `W1.58A8` | `8x4096` | Uniform full `C` | 41.14 | 40.73 | **194.5** | 24.3 | `1.08 GiB` |
| `W1.58A8` | `16x4096` | Uniform full `C` | 64.34 | 63.92 | **248.7** | 15.5 | `2.16 GiB` |
| `W1.58A8` | `8x16384` | Uniform full `C` | 66.85 | 66.44 | **119.7** | 15.0 | `4.31 GiB` |

#### 30-second sustained thermal hold (`32L Llama-3.1 8B BitNet W1.58A4`, `Q4` paged KV at `1x32768`)

- **1,440 consecutive decode steps** in `30.06 s` (**`47.90 tok/s` average**, `first_5s = 47.97 tok/s`, `last_5s = 47.85 tok/s`, **`kept = 0.9975` (`99.75%`, `-0.25%` drift)**) — zero thermal throttling across all six 5-second windows (`47.97`, `47.92`, `47.88`, `47.91`, `47.84`, `47.85 tok/s`).

### 8.4 Contiguous non-regression verification & paged test coverage

Interleaved A/B/B/A runs against `origin/main` (`f700024`, `--reps 10 --sweeps 1`):

| Case | Size | `origin/main` mean (ms) | Branch mean (ms) | Delta |
| --- | --- | ---: | ---: | ---: |
| `llm.bitnet.a4.decode` | `1x512` | 2.606 | **2.602** | `-0.18%` (no regression) |
| `llm.bitnet.a4.decode` | `1x1024` | 2.859 | **2.855** | `-0.14%` (no regression) |
| `llm.bitnet.a4.decode` | `8x1024` | 6.653 | **6.643** | `-0.16%` (no regression) |

- **Paged LLM verification (`tests/test_llm_bitnet.m`)**: multi-layer paged `NATIVE`/`I8`/`Q4` matrix across both `W1.58A8` & `W1.58A4` and `SubLN = 0/1` (`batch in {1, 4, 8}`, `seq_q in {1, 4}`, `logits_last_only in {0, 1}`, `logits_buf == NULL`, `pos_offsets`, `V in {137, 2051, 4099}` cross-block multi-row argmax tie-breaking, FP16 & W4A16 heads), direct 3-layer `batch = 4` heterogeneous `seq_lens = {5, 19, 32, 47}` Apple `MPSGraph` parity across all 6 `(A8/A4) x (NATIVE/I8/Q4)` configurations, 8-step continuous-batching generation across 4 staggered sequences `{17, 65, 129, 256}` matching single-stream execution across page boundaries plus interleaved contiguous/paged handle reuse, strict per-layer buffer & CPU OOB-token (`BM_ERR_RANGE`) validation, and 4-pthread concurrent shared-handle TSan stress (`0` races under `TSAN_OPTIONS=halt_on_error=1`).
