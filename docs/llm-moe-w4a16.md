# Baremetal Sparse MoE Quantized `W4A16` LLM Engine (Qwen3-30B-A3B & Mixtral-8x7B)

Complete end-to-end, Apple-compute-free multi-layer quantized sparse Mixture-of-Experts (`W4A16`) LLM inference engine (`include/baremetal/llm_moe.h`, `src/llm_moe_w4a16.m`) for Apple Silicon M4 Pro, natively supporting both fine-grained decoupled-query MoE models (**Qwen3-30B-A3B**: `L=48, H=2048, q_dim=Hq*D=4096 != H, Hq=32, Hkv=4, D=128, QK-RMSNorm=1, E=128, top_k=8, I=768, V=151,936`) and coarse-grained MoE models (**Mixtral-8x7B**: `L=32, H=4096, q_dim=4096, Hq=32, Hkv=8, D=128, QK-RMSNorm=0, E=8, top_k=2, I=14336, V=32,000`).

`libbaremetal.dylib` links **zero** Apple compute frameworks (`otool -L` contains only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libSystem.B.dylib`, and `libobjc.A.dylib` — no `Accelerate`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, or `BNNS`). All reductions (RMSNorm, per-head QK-RMSNorm, RoPE, `W4A16` projections, FlashAttention / PagedAttention, sparse MoE routing / SwiGLU / weighted combine, LM head, and argmax) accumulate strictly in **`float32`** (`bound=acc_f32`), compiled under `MTLMathModeSafe`.

All measurements were collected on Apple M4 Pro (`Mac16,7`, 20-core G16 GPU at `1578 MHz` P15, 10 performance cores across two 16 MiB L2 clusters with dual SME2 engines, `273 GB/s` theoretical / `~247 GB/s` practical GPU / `~229 GB/s` CPU unified memory bandwidth, 24 GiB RAM, `17.76 GiB` `recommendedMaxWorkingSetSize`, macOS 27.2).

---

## 1. Architecture and execution pipeline

Given host or device token IDs `tokens[seq_q]` (or `[batch * seq_q]` for continuous-batching paged decode):

1. **Embedding lookup (`llm_moe_embed_f16` / `llm_moe_embed_w4a16`)**:
   - Supports both FP16 `[V, H]` and on-the-fly dequantized `W4A16` `[V, H]` tables (including tied embedding and LM head sharing the same `MTLBuffer` handles), with bit-exact `(half)(scale * (half)(q - zp))` nibble unpacking.
2. **Stacked sparse MoE Transformer layers (`l = 0..L-1`) sharing one attention scratch set and ping-pong hidden buffers `sc_h[0..1]`**:
   - **Pre-attention RMSNorm**: for layer `0`, `bm_gpu_rmsnorm_encode`; for layers `l >= 1`, fused with layer `l - 1`'s final residual add via `bm_gpu_res_rmsnorm_encode` (eliminating `L` compute encoders and `L` dispatches per forward pass).
   - **Decoupled `W_qkv` `W4A16` projection**: `[q_dim + 2 * kv_dim, H]` where `q_dim = heads_q * head_dim` is fully independent of `hidden_dim` (authentically supporting Qwen3-30B-A3B's `q_dim = 4096 != H = 2048` and `W_o [2048, 4096]`).
   - **Single-dispatch fused QK-RMSNorm + RoPE + KV-cache append (`llm_moe_qkv_strided`, `llm_moe_qkv_paged_{native,i8,q4}`)**:
     - Dispatches one 32-thread simdgroup per `(token, head)` over `head_dim in {64, 128}`.
     - Applies optional per-head `float32` QK-RMSNorm (`q_norm_w[D]`, `k_norm_w[D]` when `has_qk_norm != 0`) and `float32` RoPE (`BM_ROPE_HALF_SPLIT` or `BM_ROPE_INTERLEAVED`) in registers using `simd_sum` with zero threadgroup memory for Q and native KV.
     - For paged `BM_SDPA_KV_I8` and `BM_SDPA_KV_Q4` (both symmetric and affine across `group_size in {32, 64, head_dim}`), quantizes post-RoPE K and V directly into paged physical blocks inside the same kernel with **zero bit mismatches** against `bm_sdpa_quantize_kv_{i8,q4}` (including the `0x0001u` smallest positive FP16 subnormal scale clamp and constant/zero group branches).
     - When `kv_format == BM_SDPA_KV_Q4 && kv_has_zeros == 1 && kv_group_size == head_dim` (`ng == 1`), adjacent token slots share nibbles within the same byte of `zeros_u4`. `llm_moe_qkv_paged_q4` updates the target nibble via a lock-free 32-bit `atomic_compare_exchange_weak_explicit` loop on `device atomic_uint *`, guaranteeing race-free preservation of all sibling nibbles even under concurrent multi-token (`seq_q > 1`) and multi-head appends.
     - Sequence slots with `seq_lens[b] == 0` skip KV writes cleanly and never touch unreferenced blocks.
   - **Causal GQA FlashAttention / Split-KV FlashDecoding / PagedAttention**: encodes `bm_sdpa_encode_strided` (contiguous FP16) or `bm_sdpa_paged_encode` (paged `NATIVE`/`I8`/`Q4`).
   - **Zero-cost attention transpose skip**: whenever `seq_q == 1` (for any `batch >= 1`), `[batch, heads_q, 1, head_dim]` is already contiguous `[batch, q_dim]` in memory, skipping `llm_moe_attn_transpose` completely.
   - **`W_o` projection `[H, q_dim]` + fused Residual + Post-Attention RMSNorm (`bm_gpu_res_rmsnorm_encode`)**.
   - **Fused sparse `W4A16` MoE FFN (`bm_moe_w4a16_encode`)**: encodes directly into the same `MTLCommandBuffer` with zero host sync. Identical `bm_moe_w4a16_weights` structs across layers automatically deduplicate to one shared internal `bm_moe_w4a16` executor.
3. **Final RMSNorm + Vocabulary LM Head (`W4A16` or `FP16` `[V, H]`) + 2-stage deterministic 2D batched GPU argmax (`llm_moe_argmax_stage{1,2}`)**:
   - In `BM_LLM_MOE_GPU` mode, stages 1 through 3 execute inside **one single `MTLCommandBuffer`** with zero intermediate CPU waits.
   - When `logits_buf == NULL` and `argmax_token_out != NULL` (greedy decode), the final LM head writes into an internal scratch buffer and the CPU reads back only `4 * batch` bytes from `sc_argmax`.
   - `bm_llm_moe_w4a16_generate` runs prompt prefill followed by autoregressive token generation using either fused GPU argmax (`sample == NULL || sample->temperature == 0`) or strict `float32` `bm_llm_sample_f16` (temperature, top-k, nucleus top-p).
4. **Whole-machine hybrid execution (`BM_LLM_MOE_HETERO` / `BM_LLM_MOE_AUTO`)**:
   - Strictly rejects `MTLStorageModePrivate` on every weight, KV-cache, and I/O buffer (`BM_ERR_ARG`).
   - Composes `bm_qgemm_hetero_run` (`W_qkv`, `W_o`, and multi-row LM head), `bm_sdpa_encode_strided`, `bm_moe_w4a16_run(..., BM_MOE_HETERO, ...)`, and multi-threaded CPU NEON norms/residuals on `bm_sme_pool`.
   - `BM_LLM_MOE_AUTO` keeps decode and fine-grained MoE prefill (`Qwen3-30B-A3B`) on single-command-buffer `BM_LLM_MOE_GPU`, and promotes coarse-grained prefill (`Mixtral-8x7B`, `seq_q >= 128` where `bm_moe_w4a16_plan.recommend_hetero == 1`) to whole-machine `BM_LLM_MOE_HETERO` when all buffers are shared.

### Public API and thread safety

`include/baremetal/llm_moe.h` exposes both standalone single-layer (`bm_moe_layer_w4a16_*` strided and paged) and complete multi-layer (`bm_llm_moe_w4a16_*` strided, `generate`, and continuous-batching paged `NATIVE`/`I8`/`Q4`) interfaces with plain C11 opaque `void *` Metal handles. Every operation on a handle is serialized internally by a `pthread_mutex_t` held across scratch preparation, command-buffer encoding, and completion wait.

---

## 2. Head-to-head shootout vs Apple `MPSGraph` (`bm vs`)

Each case races Apple's fastest passing exact `MPSGraph` formulations (`mps.act.l1`, `mps.act.l0`, `mps.act.ex`, plus single-CB all-expert `mps.full.ex` on Mixtral `E=8`, using Accelerate `cblas_sgemm` router + NEON combine and explicit `exec.feedTensors`/`exec.targetTensors` mapping) plus symmetric `MTLSharedEvent` spin-wait (`.ev`) on independent weight and KV copies. Every output element and final argmax token ID is verified against an exact pure-`double` CPU reference (`bound=acc_f32`).

### 2.1 Single-layer authentic MoE Transformer decode (`--reps 12 --sweeps 5 --cold`)

| Case | Size | Winning Apple base | Base hot (ms) | Ours hot (ms) | Hot ratio | Sweep range | Cold ratio | Ours BW (GB/s) | Check |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `transformer.moe.qwen3.decode` | `1x1024` | `mps.act.ex.ev` | 1.886 | **0.355** | **5.315×** | 5.358–5.901× | **5.522×** | 93.4 | pass |
| `transformer.moe.qwen3.decode` | `1x4096` | `mps.act.ex.ev` | 1.937 | **0.376** | **5.153×** | 4.843–5.205× | **5.109×** | 104.9 | pass |
| `transformer.moe.qwen3.decode` | `8x1024` | `mps.act.l0.ev` | 6.345 | **0.995** | **6.379×** | 6.296–6.592× | **6.293×** | 153.5 | pass |
| `transformer.moe.mixtral.decode` | `1x1024` | `mps.act.l0.ev` / `ex.ev` | 8.135 | **1.005** | **8.094×** | 8.074–8.659× | **8.126×** | **215.7** | pass |
| `transformer.moe.mixtral.decode` | `1x4096` | `mps.act.ex.ev` | 8.354 | **1.057** | **7.903×** | 7.632–8.310× | **7.801×** | **217.1** | pass |
| `transformer.moe.mixtral.decode` | `8x1024` | `mps.act.ex.ev` / `l0.ev` | 25.723 | **3.492** | **7.367×** | 7.402–7.857× | **7.473×** | 198.0 | pass |

*Notes:* On `transformer.moe.mixtral.decode`, single-CB `mps.full.ex` (computing all `E=8` experts in one graph) measured `~29 ms` at `1x64` (`~3.6×` slower than `mps.act.ex.ev`), confirming active-expert `MPSGraphExecutable` as Apple's fastest exact path. Our single-CB Mixtral layer sustains **`215.7–217.1 GB/s`** (`94.2–94.8%` of the 229 GB/s reference ceiling).

### 2.2 Multi-layer Qwen3-30B-A3B MoE LLM (`L=8` distinct layers + `151,936`-vocab `W4A16` LM head + GPU argmax, `--reps 10 --sweeps 5 --cold`)

Distinct weight working set: `~2.79 GiB` per side (`5.58 GiB` across both independent copies), running end-to-end from token IDs through W4A16 embedding, 8 distinct Qwen3-30B-A3B layers (`q_dim=4096 != H=2048`, QK-RMSNorm, `E=128, top_k=8, I=768`), final RMSNorm, `151,936`-vocab W4A16 LM head, and exact GPU argmax.

| Case | Size | Winning Apple base | Base hot (ms) | Ours hot (ms) | Hot ratio | Sweep range | Cold ratio | Base CPU (ms) | Ours CPU (ms) | Ours BW (GB/s) | Argmax |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `llm.moe.qwen3.decode` | `1x512` | `mps.act.ex.ev` | 18.925 | **2.214** | **8.546×** | 8.295–8.528× | **8.406×** | 16.58 | **2.19** | **191.9** | exact |
| `llm.moe.qwen3.decode` | `1x1024` | `mps.act.ex.ev` | 18.638 | **2.255** | **8.267×** | 8.133–10.027× | **8.276×** | 17.96 | **2.19** | **192.1** | exact |
| `llm.moe.qwen3.decode` | `1x4096` | `mps.act.ex.ev` | 19.157 | **2.478** | **7.729×** | 7.552–7.760× | **7.798×** | 16.97 | **2.18** | **195.1** | exact |
| `llm.moe.qwen3.decode` | `8x1024` | `mps.act.l0.ev` | 53.333 | **7.966** | **6.695×** | 6.490–6.984× | **7.110×** | 48.99 | **2.26** | **164.9** | exact |
| `llm.moe.qwen3.prefill` | `64x64` | `mps.act.l0.ev` | 112.199 | **21.466** | **5.227×** | 5.182–5.245× | **5.254×** | 104.69 | **2.25** | 131.0 | exact |
| `llm.moe.qwen3.prefill` | `256x256` | `mps.act.ex.ev` | 241.110 | **49.611** | **4.860×** | 4.686–4.909× | **4.876×** | 89.60 | **2.31** | 57.7 | exact |
| `llm.moe.qwen3.prefill` | `512x512` | `mps.act.ex.ev` | 297.833 | **83.748** | **3.556×** | 3.505–3.579× | **3.553×** | 100.22 | **2.28** | 34.2 | exact |

*Why the gap is architectural:* Because macOS 27.2 `MPSGraph` lacks dynamic sparse `UInt4` expert indexing (`gatherWithUpdatesTensor` rejects `MPSDataTypeUInt4`), Apple's fastest exact path incurs two host-synchronized command buffers per layer (attention + active-expert MoE) plus CPU routing/combine (`17` CBs and `17–105 ms` CPU time for `8` layers), whereas `bm_llm_moe_w4a16` executes the entire 8-layer model plus `151,936`-vocab LM head and GPU argmax inside **1 single command buffer** with `~2.2 ms` total CPU time (`44×` lower CPU overhead at `512x512` prefill).

---

## 3. Full-depth 48-layer Qwen3-30B-A3B and 32-layer Mixtral-8x7B performance on M4 Pro

### 3.1 Transparent weight-bank methodology

On a 24 GiB M4 Pro (`recommendedMaxWorkingSetSize = 17.76 GiB`), full 48 distinct Qwen3-30B-A3B layers (`~15.7 GiB`) or 32 distinct Mixtral-8x7B layers (`~24.5 GiB`) sit at or above the GPU working-set budget. To measure true full-depth end-to-end execution with guaranteed cold DRAM reads on every layer and zero swap distortion:

- **Full 48-layer Qwen3-30B-A3B**: rotates **`16` distinct layer weight sets** (`5.17 GiB` distinct weights including the tied `151,936`-vocab W4A16 LM head — **`220×` larger than M4 Pro's 24 MiB system-level cache**) across all **48 executed layers** with **48 distinct per-layer KV caches** (`1.544 GiB` active weights read per single-token forward pass, excluding KV).
- **Full 32-layer Mixtral-8x7B**: rotates **`8` distinct layer weight sets** (`5.89 GiB` distinct weights including the tied `32,000`-vocab W4A16 LM head — **`252×` larger than the 24 MiB SLC**) across all **32 executed layers** with **32 distinct per-layer KV caches** (`6.402 GiB` active weights read per single-token forward pass, excluding KV).

### 3.2 Full 48-layer Qwen3-30B-A3B end-to-end single-CB decode

| Mode & KV format | Shape | Wall (ms) | GPU (ms) | Throughput (tok/s) | Eff. BW (GB/s) | 48L KV footprint |
|---|---|---:|---:|---:|---:|---:|
| Strided FP16 (argmax-only) | `1x512` | **9.93** | 9.33 | **100.75** | 172.1 | 48.0 MiB active |
| Strided FP16 (argmax-only) | `1x1024` | **10.28** | 9.83 | **97.30** | 171.1 | 96.0 MiB active |
| Strided FP16 (with full 152k logits) | `1x1024` | **10.08** | — | **99.19** | 174.5 | 96.0 MiB active |
| Strided FP16 (argmax-only) | `1x4096` | **11.56** | 11.12 | **86.47** | **178.2** | 384.0 MiB |
| Strided FP16 chunked decode | `8x1024` | **43.53** | 42.97 | **183.79** | 162.8 | 96.0 MiB active |
| Paged `NATIVE` FP16 | `1x4096` | 12.03 | 11.57 | 83.10 | — | 384.0 MiB |
| Paged `I8` affine (`gs=64`) | `1x4096` | 11.72 | 11.25 | 85.34 | — | 201.0 MiB (**1.91×** smaller) |
| Paged `Q4` affine (`gs=64`) | `1x4096` | **11.65** | 11.19 | **85.80** | — | 103.5 MiB (**3.71×** smaller) |
| Paged `Q4` affine (`gs=128, ng=1` atomic) | `1x4096` | 11.67 | 11.20 | 85.69 | — | **99.8 MiB** (**3.85×** smaller) |
| **Paged `Q4` affine (`gs=64`, 32k context)** | **`1x32768`** | **19.28** | 18.80 | **51.85** | — | **828.0 MiB** (vs 3,072 MiB FP16) |
| Continuous batch paged FP16 (`B=8`) | `8x1024` | 44.90 | 44.36 | **178.18** | — | 768.0 MiB |
| Continuous batch paged `Q4` (`B=8, gs=64`) | `8x1024` | 45.65 | 45.10 | **175.23** | — | **207.0 MiB** (**3.71×** smaller) |

### 3.3 `1-CB` vs `48-CB` single-command-buffer stacking ablation (48L Qwen3-30B-A3B `1x1024`)

| Execution strategy | Median latency (ms) | Throughput (tok/s) | Speedup | Saved |
|---|---:|---:|---:|---:|
| `48-CB` (48 separate `bm_moe_layer_w4a16_run` CBs, layers only) | 13.47 | 74.22 | 1.000× | — |
| **`1-CB`** (`bm_llm_moe_w4a16_forward`, incl. embed + cross-layer fused `res_rmsnorm` + 151,936 LM head + GPU argmax) | **10.22** | **97.84** | **1.318×** | **3.25 ms** (`67.8 µs/layer`) |

Even while additionally executing the embedding lookup, final RMSNorm, `151,936`-vocab `W4A16` LM head, and 2-stage GPU argmax, single-command-buffer stacking with cross-layer fused `res_rmsnorm` beats 48 per-layer command buffers by **`1.318×` (`+31.8%`)**.

### 3.4 30-second sustained thermal hold (48L Qwen3-30B-A3B `1x1024`)

Measured continuously over `30.19 s` (`2,934` autoregressive decode steps) with `bm_clocks_begin` / `bm_clocks_end` IOReport telemetry across six consecutive 5-second windows:

| Window | Tokens | Throughput (tok/s) | Median (ms) | p95 (ms) | GPU mean clock | GPU mean power |
|---|---:|---:|---:|---:|---:|---:|
| `0–5 s` | 494 | 98.70 | 10.14 | 10.36 | 1574 MHz | 19.69 W |
| `5–10 s` | 492 | 98.40 | 10.12 | 11.37 | 1566 MHz | 18.08 W |
| `10–15 s` | 463 | 92.48 | 10.51 | 11.83 | 1553 MHz | 16.39 W |
| `15–20 s` | 495 | 98.97 | 10.13 | 10.41 | 1577 MHz | 19.77 W |
| `20–25 s` | 495 | 98.87 | 10.13 | 10.18 | 1577 MHz | 19.77 W |
| `25–30 s` | 495 | 98.86 | 10.14 | 10.31 | 1577 MHz | 19.80 W |
| **30 s total** | **2,934** | **97.18** | **10.14** | — | **1571 MHz** | **~18.9 W (~5.1 tok/J)** |

Sustained retention `kept (window 6 / window 1) = 1.002` — zero thermal throttling across 30 seconds at full P15 GPU clock (`1577 MHz`).

### 3.5 Full 32-layer Mixtral-8x7B single-CB decode & `HETERO` prefill crossover

| Shape | Wall (ms) | GPU (ms) | Throughput (tok/s) | Eff. DRAM BW (GB/s) | Share of 247 GB/s GPU stream |
|---|---:|---:|---:|---:|---:|
| `1x1024` | **29.41** | 29.04 | **34.00** | **238.3** | **96.5%** |
| `1x4096` | **30.91** | 30.53 | **32.35** | **239.8** | **97.1%** |
| `8x1024` | **103.92** | 103.45 | **76.98** | **219.5** | 88.9% |

**Whole-machine `BM_LLM_MOE_HETERO` (Metal GPU + CPU SME2) vs `BM_LLM_MOE_GPU` on 1-layer Mixtral-8x7B prefill:**

| Prefill `M` | `BM_LLM_MOE_GPU` (ms) | `BM_LLM_MOE_HETERO` (ms) | `HETERO / GPU` speedup | `BM_LLM_MOE_AUTO` selection |
|---:|---:|---:|---:|---|
| 64 | 11.52 | 11.06 | 1.042× | `GPU` |
| 128 | 17.37 | 15.57 | **1.115×** | `HETERO` |
| 256 | 30.54 | 26.54 | **1.151×** | `HETERO` |
| 512 | 59.09 | 44.49 | **1.328×** | `HETERO` |

---

## 4. Verification summary

- **Library hygiene**: `otool -L build/libbaremetal.dylib` links zero Apple compute frameworks; `tests/check_streaming.sh` (`sme_streaming_only`) confirms `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `test_llm_moe`.
- **Sanitizers & multi-config builds**: zero compiler warnings under `-Wall -Wextra -Werror` across **Release**, **Debug**, **ASan+UBSan**, and **TSan** (`TSAN_OPTIONS=halt_on_error=1`); `test_llm_moe` and `llm_moe_hw` pass across all four configurations (including 3× Release stress and 4-caller shared-handle concurrent strided + paged `Q4` TSan stress with `0` data races).
- **Correctness coverage (`tests/test_llm_moe.m`)**:
  - Descriptor, paged-KV, overflow, and NULL validation for Qwen3-30B-A3B, Mixtral-8x7B, and boundary vocabularies (`V = 1, 137, 32000, 128256, 151936`).
  - Double-precision CPU reference parity across decoupled `q_dim != H` with per-head QK-RMSNorm (`D=64, 128`, `HALF_SPLIT` and `INTERLEAVED`, `gs=32, 64, 128`, symmetric and affine), Mixtral `TOPK_SOFTMAX`, multi-layer tied/untied W4A16 & FP16 embeddings/LM head, aliased layer MoE weights, `logits_buf == NULL` GPU argmax-only path, greedy and seeded sampled `bm_llm_moe_w4a16_generate`, and `GPU`/`HETERO`/`AUTO` parity.
  - Bit-exact (`0` byte mismatches) paged KV quantization parity against `bm_sdpa_quantize_kv_{i8,q4}` across `NATIVE`, `I8`, and `Q4`, including all-zero, constant, and subnormal-scale (`0x0001u`) groups, `ng == 1` atomic 32-bit word sibling-nibble preservation under concurrent `seq_q = 4` appends, `seq_lens[b] == 0` padded slots, and `NaN`-poisoned unreferenced pages.
  - Full 2-layer Qwen3 end-to-end `MPSGraph` parity check and strict `MTLStorageModePrivate` rejection in `BM_LLM_MOE_HETERO`.
- **Benchmark corruption probes**: all `8/8` `--corrupt ours` and `--corrupt base` probes across all 4 `bm vs` cases exit with return code `1`.
