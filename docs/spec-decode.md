# Baremetal Speculative Decoding Engine (`Llama-3.2 1B` / `160M` Draft + `Llama-3.1 8B` Target)

Apple-compute-free, mathematically lossless speculative decoding engine (`include/baremetal/spec_decode.h`, `src/spec_decode.m`) built on top of `bm_llm_w4a16` (`include/baremetal/llm.h`) for Apple Silicon M4 Pro. Composing two independent quantized `W4A16` models—a fast draft model and a full target model sharing `vocab_size` across arbitrary heterogeneous depths, hidden widths, head counts, head dimensions, intermediate sizes, group sizes, and RoPE settings—`bm_spec_decode_w4a16` delivers:

- **100% mathematically lossless output**: bit-for-bit token-for-token greedy equivalence against standalone `bm_llm_w4a16_generate` across both strided FP16 and paged/quantized (`NATIVE` FP16 / `I8` / `Q4`) KV caches, plus strict `float32` Leviathan/Chen stochastic rejection sampling matching the exact filtered target distribution (`temperature`, `top_k`, `top_p`).
- **Single-`MTLCommandBuffer` (`1-CB`) GPU-chained greedy execution**: encodes all `gamma` draft passes, GPU-side token chaining and paged `seq_lens` updates, batched `(gamma + 1)`-token target verification, 2-stage deterministic batched argmax, and greedy accept/rollback verification inside **one single `MTLCommandBuffer`**, reading back only **84 bytes** (`spec_gpu_result`) instead of `(gamma + 1) * 256 KiB` target logits.
- **Zero-copy KV rollback & fused `seq_q = 2` draft KV sync**: partial acceptance rolls back stale KV positions purely by updating logical `pos` / `seq_lens` with zero bytes copied; full acceptance syncs the lagging draft KV entry via a fused `seq_q = 2` draft pass at step 0 of the next cycle with zero extra weight reads.
- **`5.73x–6.97x` faster execution than Apple `MPSGraph`** across strided FP16 (`llm.spec.w4a16.decode`) and paged `Q4` affine (`llm.spec.w4a16.paged`) KV caches on `bm vs`.
- **Up to `131.4 tok/s` (`2.33x`) with full 16-layer `Llama-3.2 1B` + 32-layer `Llama-3.1 8B`** and **`131.7–203.2 tok/s` (`2.34x–3.60x`) with 4-layer `160M` + 32-layer `Llama-3.1 8B`** on 100% distinct, unbanked full-depth weights in 24 GiB unified memory.

`libbaremetal.dylib` links **zero** Apple compute frameworks (`otool -L` lists only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem`). All reductions, norms, RoPE rotations, SDPA scores/softmax/values, SwiGLU activations, GEMM/GEMV accumulations, argmax comparisons, and rejection-sampling probabilities run strictly in **`float32`** with `MTLMathModeSafe`.

All measurements were collected on Apple M4 Pro (`Mac16,7`, 20-core G16 GPU, 10 performance cores across two 16 MiB L2 clusters, ~247 GB/s GPU / ~229 GB/s CPU memory bandwidth, 24 GiB unified memory, macOS 27.2).

---

## 1. Architecture and lossless mathematical contract

### 1.1 Speculative cycle and zero-copy KV rollback

At the start of each speculative step, both draft and target KV caches contain exact keys and values for positions `[0 .. pos - 1]`, and `cur_token` is the latest accepted token at position `pos` (not yet written into either KV cache). Effective speculation depth is clamped automatically when nearing `max_new_tokens` or `min(draft.max_seq_len, target.max_seq_len)`:

```text
eff_gamma = min(cur_gamma, remaining - 1, min_max_seq - pos - 1)   (when remaining > 1)
eff_gamma = 0                                                      (when remaining == 1)
```

1. **Draft phase (`eff_gamma` passes, `1 <= eff_gamma <= BM_SPEC_MAX_GAMMA = 16`)**:
   - If the previous step accepted all draft tokens (`draft_needs_sync == 1`, holding `draft_sync_token` for `pos - 1`), draft pass `g = 0` executes a **fused `seq_q = 2` pass** on `[draft_sync_token, cur_token]` at `pos_offset = pos - 1` (`logits_last_only = 1`). This writes both `pos - 1` and `pos` into the draft KV cache and predicts `d_1` while reading draft weights **only once**.
   - Otherwise, pass `g = 0` executes `seq_q = 1` on `[cur_token]` at `pos_offset = pos`.
   - Passes `g = 1 .. eff_gamma - 1` feed `d_g` at `pos + g` to produce `d_{g+1}`, leaving exact draft KV entries at `[0 .. pos + eff_gamma - 1]`.
2. **Batched target verification (`seq_q = eff_gamma + 1`, `logits_last_only = 0`)**:
   - Feeds `V = [cur_token, d_1, ..., d_{eff_gamma}]` at `pos_offset = pos` in a single batched target forward pass, writing target KV at `[pos .. pos + eff_gamma]` and producing `eff_gamma + 1` FP16 logit rows `L_0 .. L_{eff_gamma}`.
   - In paged KV mode (`bm_sdpa_paged_plan` supports `1 <= seq_q <= 16`), when `eff_gamma == 16` (`n_verify == 17`), target verification splits causally into `16 + 1` inside the **same single `MTLCommandBuffer`** (`spec_split17_prep` + blit copy of row 16 to `dst_logits`), keeping `BM_SPEC_MAX_GAMMA == 16` exact for both strided and paged KV caches.
3. **Verification and zero-copy KV rollback**:
   - **Greedy (`sample == NULL || sample->temperature == 0.0f`)**: computes deterministic lowest-index tie-breaking argmax `t_i = argmax(L_i)` for `i = 0 .. eff_gamma`. On the first mismatch `k < eff_gamma` (`t_k != d_{k+1}`), emits `[d_1 .. d_k, t_k]`, sets `next_pos = pos + k + 1`, `cur_token = t_k`, `draft_needs_sync = 0`. Both draft and target KV already hold exact entries at `[0 .. pos + k]`; stale slots `[pos + k + 1 ..]` are overwritten naturally on the next cycle with zero bytes copied. On full acceptance (`k == eff_gamma`), emits `[d_1 .. d_{eff_gamma}, t_{eff_gamma}]`, sets `next_pos = pos + eff_gamma + 1`, `cur_token = t_{eff_gamma}`, `draft_needs_sync = 1`, `draft_sync_token = d_{eff_gamma}`.
   - **Stochastic (`sample != NULL && sample->temperature > 0.0f`)**: exact Leviathan et al. (2023) / Chen et al. (2023) rejection sampling in strict `float32` (`bm_spec_verify_f16`). Filters both draft logits `q_i` and target logits `p_i` through identical `temperature`, `top_k`, and `top_p` nucleus selection (returning `BM_ERR_NONFINITE` on any non-finite logit). Accepts `x = d_{i+1}` when `q_i(x) > 0 && u * q_i(x) <= p_i(x)` for `u ~ Uniform(0, 1)` from deterministic `splitmix64`. On first rejection at `i`, forms residual `r(v) = max(0.0f, p_i(v) - q_i(v))`, normalizes by `Z = sum_v r(v)` (falling back to `p_i` only when `Z == 0.0f`), samples replacement from `r / Z`, and stops. On full acceptance, samples bonus token from `p_{eff_gamma}`.
4. **Adaptive `gamma` controller (`desc.adaptive_gamma != 0`)**: monotonic, deterministic, zero-overhead controller bounded to `[1, desc.max_gamma]`—increments `cur_gamma` by 1 on full acceptance (`n_accepted == eff_gamma`) and decrements by 1 on zero acceptance (`n_accepted == 0`). When `desc.adaptive_gamma == 0`, `cur_gamma` stays fixed at `desc.initial_gamma`.

### 1.2 `1-CB` GPU-chained greedy pipeline and public C11 API

For greedy execution (`gpu_chain == 1`, default), `src/spec_decode.m` encodes the entire speculative cycle into **one single `MTLCommandBuffer`**:

- `spec_init_step`: initializes private `sc_draft_tok`, `sc_verify_tok[0]`, and paged `sc_draft_sl` / `sc_target_sl` on GPU.
- `gamma` invocations of `bm_llm_w4a16_forward_encode` / `bm_llm_w4a16_paged_forward_encode` interleaved with 1-thread `spec_draft_advance` glue dispatches that forward `sc_draft_argmax[0]` directly into `sc_draft_tok[0]` and `sc_verify_tok[g + 1]` and advance `sc_draft_sl[0]` on GPU.
- One batched target forward pass writing into internal `MTLResourceStorageModePrivate` scratch `sc_target_logits_priv` when `target_logits_buf == NULL` (or directly into caller `target_logits_buf` when full logits are requested).
- Fused 2-stage batched GPU argmax (`spec_argmax_s1` + `spec_argmax_s2`) followed by `spec_greedy_verify`, which writes the compact 84-byte `spec_gpu_result` (`n_accepted`, `n_emitted`, `draft_needs_sync`, `draft_sync_tok`, `emitted_tokens[17]`) and updates caller paged `seq_lens` directly on GPU.

Every public symbol in `include/baremetal/spec_decode.h` compiles as strict C11 with zero Objective-C leaks, and every mutating or execution call on `bm_spec_decode_w4a16` is serialized safely via an internal `pthread_mutex_t` (verified race-free under TSan with 4 concurrent callers sharing one handle).

---

## 2. `1-CB` GPU-chained vs `(gamma + 1)`-CB host-chained ablation

Using the runtime toggle `bm_spec_decode_w4a16_set_gpu_chain(spec, 1 / 0)` on the exact same handle and KV buffers, we ran strictly interleaved `AB / BA` comparisons (9 pairs per configuration, steady `1574–1577 MHz` GPU clock) isolating the overhead of eliminating `gamma` intermediate Metal command-buffer submissions, host wakeups, and paged `seq_lens` host bounces (both paths keep the fused GPU argmax and verify on the final command buffer):

### 2.1 Pair A: Full 16-layer `Llama-3.2 1B` Draft + Full 32-layer `Llama-3.1 8B` Target

| KV Mode & Context | `gamma` | `1-CB` wall (ms) | `1-CB` GPU (ms) | `(gamma+1)`-CB wall (ms) | `(gamma+1)`-CB GPU (ms) | Saved (ms) | Speedup | GPU MHz | `alpha = 0.85` tok/s (`1-CB` vs multi) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Strided FP16 (`1024`) | `2` | **27.349** | 26.981 | 27.507 | 27.051 | +0.158 | **1.006x** | 1,575 | **94.1** vs 93.5 |
| Strided FP16 (`1024`) | `4` | **44.782** | 44.231 | 45.023 | 44.351 | +0.241 | **1.005x** | 1,576 | **82.8** vs 82.4 |
| Strided FP16 (`1024`) | `6` | **52.766** | 52.100 | 52.972 | 52.127 | +0.206 | **1.004x** | 1,576 | **85.8** vs 85.5 |
| Strided FP16 (`1024`) | `8` | **80.168** | 79.547 | 80.649 | 79.583 | +0.481 | **1.006x** | 1,577 | **63.9** vs 63.5 |
| Paged Q4 (`4096`) | `2` | **29.867** | 29.454 | 30.097 | 29.349 | +0.231 | **1.008x** | 1,575 | **86.1** vs 85.5 |
| Paged Q4 (`4096`) | `4` | **48.448** | 47.857 | 48.958 | 47.794 | +0.510 | **1.011x** | 1,576 | **76.5** vs 75.8 |
| Paged Q4 (`4096`) | `6` | **58.406** | 57.718 | 59.035 | 57.717 | +0.629 | **1.011x** | 1,577 | **77.6** vs 76.7 |
| Paged Q4 (`4096`) | `8` | **85.089** | 84.155 | 85.964 | 84.031 | +0.875 | **1.010x** | 1,577 | **60.2** vs 59.6 |

### 2.2 Pair B: Full 4-layer Tiny `Llama-3 160M` Draft + Full 32-layer `Llama-3.1 8B` Target

| KV Mode & Context | `gamma` | `1-CB` wall (ms) | `1-CB` GPU (ms) | `(gamma+1)`-CB wall (ms) | `(gamma+1)`-CB GPU (ms) | Saved (ms) | Speedup | GPU MHz | `alpha = 0.85` tok/s (`1-CB` vs multi) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Strided FP16 (`1024`) | `2` | **21.286** | 20.984 | 21.448 | 21.006 | +0.161 | **1.008x** | 1,574 | **120.9** vs 119.9 |
| Strided FP16 (`1024`) | `4` | **32.472** | 32.171 | 32.887 | 32.149 | +0.415 | **1.013x** | 1,576 | **114.2** vs 112.8 |
| Strided FP16 (`1024`) | `6` | **34.375** | 34.056 | 34.945 | 34.075 | +0.570 | **1.017x** | 1,576 | **131.8** vs 129.6 |
| Strided FP16 (`1024`) | `8` | **55.773** | 55.450 | 56.490 | 55.448 | +0.717 | **1.013x** | 1,577 | **91.8** vs 90.7 |
| Paged Q4 (`4096`) | `2` | **23.577** | 23.235 | 23.768 | 23.264 | +0.191 | **1.008x** | 1,575 | **109.1** vs 108.2 |
| Paged Q4 (`4096`) | `4` | **35.940** | 35.617 | 36.344 | 35.629 | +0.404 | **1.011x** | 1,576 | **103.2** vs 102.0 |
| Paged Q4 (`4096`) | `6` | **39.304** | 38.946 | 39.857 | 38.971 | +0.553 | **1.014x** | 1,576 | **115.2** vs 113.6 |
| Paged Q4 (`4096`) | `8` | **59.642** | 59.203 | 60.334 | 59.261 | +0.692 | **1.012x** | 1,577 | **85.9** vs 84.9 |

`1-CB` wins monotonically across **16/16** configurations, saving `~90–110 us` per eliminated command-buffer boundary (`0.16–0.88 ms/step`, up to `+1.7%` end-to-end on the fast `160M` draft) while reducing host CPU time per speculative step to a single submission and a single 84-byte readback.

---

## 3. Head-to-head `bm vs` benchmarks against Apple `MPSGraph`

Both `bm vs` cases (`tools/bm/vs_spec_decode.m`) use an authentic `4:1` target-to-draft weight ratio with independent weight and KV copies per side (`~2.8 GiB` combined working set):
- **Draft**: 4-layer `Llama-3.2 1B`-width (`H=2048, Hq=32, Hkv=8, D=64, I=8192, V=128256`, tied affine `W4A16`, `gs=64`).
- **Target**: 8-layer `Llama-3.1 8B`-width (`H=4096, Hq=32, Hkv=8, D=128, I=14336, V=128256`, tied affine `W4A16`, `gs=64`).

Apple's baseline builds a single unrolled `MPSGraph` executing all `gamma` draft passes (chaining `argMax` token outputs directly on GPU), the batched `(gamma + 1)`-token target verification pass, and target `argMax`, racing `OptimizationLevel1`, `OptimizationLevel0`, pre-compiled `MPSGraphExecutable` (with explicit `feedTensors` / `targetTensors` mapping), and symmetric `MTLSharedEvent` `.ev` spin-wait on both sides. Every run checks all `(gamma + 1) * 128,256` target logits (`641,280` to `897,792` FP16 elements) AND all emitted token IDs + `n_accepted` against a pure-`double` CPU reference (`bound=acc_f32`). All `4/4` `--corrupt ours` and `--corrupt base` probes exit `1`.

### 3.1 `llm.spec.w4a16.decode` (Strided FP16 KV, `--reps 10 --sweeps 5 --cold`)

| Size (`GxC`) | Winning Apple base | Base wall (ms) | Ours wall (ms) | **Hot ratio** | Sweep range | Cold base (ms) | Cold ours (ms) | **Cold ratio** | Base / Ours CPU (ms) | Base / Ours of 229 GB/s | `max_err` / tokens |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | --- |
| `4x1024` | `mps.spec.l0,l1,ex` | 93.751 | **14.049** | **6.673x** | 6.592–6.685 | 93.620 | **14.012** | **6.682x** | 32.60 / **2.28** | 11.1% / **74.1%** | `9.91e-3` / `4/4` exact |
| `4x4096` | `mps.spec.l1,l0,ex` | 97.688 | **15.649** | **6.243x** | 6.205–6.281 | 97.336 | **15.604** | **6.238x** | 34.17 / **2.31** | 11.6% / **72.1%** | `1.14e-2` / `4/4` exact |
| `6x1024` | `mps.spec.ex.ev,l0` | 105.488 | **16.916** | **6.236x** | 6.226–6.252 | 105.238 | **16.845** | **6.247x** | 95.77 / **2.36** | 12.2% / **76.0%** | `1.07e-2` / `6/6` exact |
| `6x4096` | `mps.spec.l1,l0,ex,ev` | 109.858 | **19.159** | **5.734x** | 5.722–5.777 | 110.242 | **19.114** | **5.768x** | 52.67 / **2.35** | 12.7% / **72.9%** | `3.45e-2` / `6/6` exact |

### 3.2 `llm.spec.w4a16.paged` (Paged `Q4` Affine KV, `BS=16, gs=64`, `--reps 10 --sweeps 5 --cold`)

| Size (`GxC`) | Winning Apple base | Base wall (ms) | Ours wall (ms) | **Hot ratio** | Sweep range | Cold base (ms) | Cold ours (ms) | **Cold ratio** | Base / Ours CPU (ms) | Base / Ours of 229 GB/s | `max_err` / tokens |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | --- |
| `4x1024` | `mps.spec.q4.ex,l0,l1` | 97.735 | **14.128** | **6.918x** | 6.762–7.824 | 98.116 | **14.086** | **6.966x** | 38.32 / **2.32** | 10.4% / **72.2%** | `5.99e-2` / `4/4` exact |
| `4x4096` | `mps.spec.q4.ex,l1` | 104.736 | **15.144** | **6.916x** | 6.722–7.601 | 103.723 | **15.090** | **6.874x** | 42.10 / **1.94** | 10.0% / **68.9%** | `5.52e-2` / `4/4` exact |
| `6x4096` | `mps.spec.q4.ex,l1,l0` | 115.393 | **18.412** | **6.267x** | 6.166–6.363 | 114.370 | **18.360** | **6.229x** | 42.81 / **1.98** | 11.2% / **70.0%** | `3.47e-2` / `6/6` exact |

Note that at `4096` context, our paged `Q4` speculative engine (`15.14 ms` for `4x4096`, `18.41 ms` for `6x4096`) runs **faster than strided FP16** (`15.65 ms` and `19.16 ms`) because 4-bit quantized KV blocks reduce KV cache traffic by `~3.7x`, whereas Apple's `MPSGraph` paged Q4 dequantization widens the gap to **`6.23x–6.97x`** (`9.45x` on `2x64` quick check).

---

## 4. Real full-depth 24 GiB M4 Pro measurements

All measurements in this section allocate **100% distinct, unbanked full-depth models** with zero weight aliasing between layers or between draft and target. Every sweep ran at steady peak M4 Pro GPU frequency (`1,574–1,577 MHz` verified via `bm_clocks_begin`/`bm_clocks_end`).

### 4.1 Standalone 32-layer `Llama-3.1 8B` baselines and batched verification tile boundaries

Target model: 32-layer untied affine `W4A16` `Llama-3.1 8B` (`H=4096, I=14336, Hq=32, Hkv=8, D=128, V=128256, gs=64`; `4,128.6 MiB` resident, `3,858.6 MiB` active read per pass).

| Configuration | Standalone 8B wall (ms) | Standalone 8B GPU (ms) | **Standalone 8B tok/s** | Standalone 16L 1B draft (ms / tok/s) | Standalone 4L 160M draft (ms / tok/s) |
| --- | ---: | ---: | ---: | --- | --- |
| Strided FP16 (`seq_kv = 1024`) | 17.736 | 17.397 | **56.38** | `3.877 ms` / `258.0` | `0.679 ms` / `1,473.1` |
| Strided FP16 (`seq_kv = 4096`) | 19.243 | 18.942 | **51.97** | `4.294 ms` / `232.9` | `0.808 ms` / `1,237.2` |
| Paged Q4 (`seq_kv = 4096`) | 19.023 | 18.683 | **52.57** | `4.025 ms` / `248.4` | `0.755 ms` / `1,323.8` |
| Paged Q4 (`seq_kv = 32768`) | 28.342 | 28.010 | **35.28** | `6.655 ms` / `150.3` | `1.149 ms` / `870.4` |

**Batched 32-layer 8B target verification scaling (`strided_fp16_1024`, `logits_last_only = 0`)**:

| `seq_q` (`gamma + 1`) | Target verify wall (ms) | Target verify GPU (ms) | Cost vs `seq_q = 1` | Underlying `bm_gpu_qgemm` kernel regime |
| ---: | ---: | ---: | ---: | --- |
| `1` (decode) | 17.736 | 17.397 | `1.00x` | `qgemv_m1_2r` (1 weight read, DRAM-bound) |
| `3` (`gamma = 2`) | **20.095** | 19.804 | **1.13x** | `qgemv` (`M <= 4`, near-free batching) |
| `4` (`gamma = 3`) | **24.165** | 23.876 | **1.36x** | `qgemv` (`M <= 4` upper edge) |
| `5` (`gamma = 4`) | **30.228** | 29.912 | **1.70x** | `qgemm_8x32x64` (1 simdgroup M-tile `M in [5..8]`) |
| `7` (`gamma = 6`) | **30.867** | 30.542 | **1.74x** | `qgemm_8x32x64` (same 1 M-tile: `+0.64 ms` for +2 tokens!) |
| `9` (`gamma = 8`) | 50.998 | 50.702 | `2.88x` | `qgemm_8x32x64` (2 M-tiles: crosses `M = 8` boundary) |

This tile-boundary profile explains why **`gamma = 2..3`** (low/moderate `alpha`, staying in the `M <= 4` GEMV regime) and **`gamma = 6`** (high `alpha`, filling the 8-row `qgemm_8x32x64` tile for only `+0.64 ms` over `gamma = 4`) are the hardware-optimal speculation depths on M4 Pro, while `gamma = 8` (`seq_q = 9`) pays a second M-tile penalty.

### 4.2 Controlled acceptance rate (`alpha`) methodology and empirical validation

Because our `1-CB` engine executes the exact same GPU compute and weight/KV memory traffic during every speculative step regardless of how many tokens are rejected (zero-copy KV rollback), step latency depends only on whether the prior step ended in a full accept (`draft_needs_sync = 1`, `seq_q = 2` on draft pass 0, measured directly as `T_sync`) or partial accept (`draft_needs_sync = 0`, measured directly as `T_nosync`). Notice `T_sync - T_nosync` is only `0.05–0.13 ms` on `160M` and `0.36–1.18 ms` on `1B`.

Under the standard i.i.d. per-token acceptance model (Leviathan et al., 2023) with acceptance rate `alpha`, a step has full-accept probability `p_full = alpha^gamma`, expected emitted tokens `E[tok/step] = (1 - alpha^(gamma + 1)) / (1 - alpha)` (or `gamma + 1` when `alpha = 1`), and expected step duration `E[T_step] = (1 - p_full) * T_nosync + p_full * T_sync`, yielding exact throughput `tok/s = E[tok/step] / E[T_step]`.

**Empirical end-to-end `bm_spec_decode_w4a16_generate` validation (`16L 1B + 32L 8B`, prompt `64 -> 64` new tokens, `gamma = 4`, `ctx = 1024`)**:
- **Independent untied 8B (`alpha = 0.000`)**: `63` steps, `242` draft tokens, `0` accepted, `63` decoded + 1 prefill token = 64 tokens, **`0/64` mismatches** vs standalone `bm_llm_w4a16_generate`, `23.88 tok/s` (matching `1000 / 44.7 = 22.4 tok/s` at 1K context with shorter active KV length `64..128`).
- **Residual-aligned untied 8B (`alpha = 1.000`, separate untied `lm_head` buffer aligned to `embed` while 100% distinct from 1B)**: `13` steps, `50` draft tokens, `50` accepted, `13` bonus tokens (exercising real `draft_needs_sync = 1` fused `seq_q = 2` KV sync on every step), **`0/64` mismatches** vs standalone `bm_llm_w4a16_generate`, **`114.17 tok/s` (`1.92x` over standalone 8B `59.42 tok/s`)**.

### 4.3 Pair A: Full 16-layer `Llama-3.2 1B` Draft (`635.4 MiB`) + Full 32-layer `Llama-3.1 8B` Target (`4,128.6 MiB`, `4.65 GiB` total)

#### Strided FP16 (`seq_kv = 1024`, standalone 8B = `56.38 tok/s`)

| `gamma` | `T_nosync` (ms) | `T_sync` (ms) | GPU (ms) | `alpha = 0.0` tok/s (x) | `alpha = 0.5` tok/s (x) | `alpha = 0.7` tok/s (x) | **`alpha = 0.85` tok/s (x)** | **`alpha = 1.0` tok/s (x)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2` | 27.341 | 27.923 | 27.005 | 36.6 (0.65x) | 63.7 (1.13x) | **79.3 (1.41x)** | **92.7 (1.64x)** | 107.4 (1.91x) |
| `3` | 35.087 | 35.667 | 34.651 | 28.5 (0.51x) | 53.3 (0.95x) | 71.8 (1.27x) | 89.9 (1.59x) | 112.1 (1.99x) |
| `4` | 44.725 | 45.298 | 44.192 | 22.4 (0.40x) | 43.3 (0.77x) | 61.8 (1.10x) | 82.4 (1.46x) | 110.4 (1.96x) |
| `6` | 52.688 | 53.286 | 52.091 | 19.0 (0.34x) | 37.7 (0.67x) | 58.0 (1.03x) | 85.6 (1.52x) | **131.4 (2.33x)** |
| `8` | 80.306 | 80.824 | 79.491 | 12.5 (0.22x) | 24.9 (0.44x) | 39.8 (0.71x) | 63.7 (1.13x) | 111.4 (1.97x) |

#### Strided FP16 (`seq_kv = 4096`, standalone 8B = `51.97 tok/s`)

| `gamma` | `T_nosync` (ms) | `T_sync` (ms) | GPU (ms) | `alpha = 0.0` tok/s (x) | `alpha = 0.5` tok/s (x) | `alpha = 0.7` tok/s (x) | **`alpha = 0.85` tok/s (x)** | **`alpha = 1.0` tok/s (x)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2` | 30.979 | 32.068 | 30.597 | 32.3 (0.62x) | 56.0 (1.08x) | **69.5 (1.34x)** | **81.0 (1.56x)** | 93.6 (1.80x) |
| `3` | 40.096 | 41.177 | 39.606 | 24.9 (0.48x) | 46.6 (0.90x) | 62.6 (1.20x) | 78.2 (1.50x) | 97.1 (1.87x) |
| `4` | 51.058 | 52.235 | 50.428 | 19.6 (0.38x) | 37.9 (0.73x) | 54.0 (1.04x) | 71.8 (1.38x) | 95.7 (1.84x) |
| `6` | 61.795 | 62.837 | 61.073 | 16.2 (0.31x) | 32.1 (0.62x) | 49.4 (0.95x) | 72.8 (1.40x) | **111.4 (2.14x)** |
| `8` | 95.718 | 96.829 | 94.951 | 10.4 (0.20x) | 20.9 (0.40x) | 33.4 (0.64x) | 53.3 (1.03x) | 92.9 (1.79x) |

#### Paged `Q4` Affine (`seq_kv = 4096`, standalone 8B = `52.57 tok/s`)

| `gamma` | `T_nosync` (ms) | `T_sync` (ms) | GPU (ms) | `alpha = 0.0` tok/s (x) | `alpha = 0.5` tok/s (x) | `alpha = 0.7` tok/s (x) | **`alpha = 0.85` tok/s (x)** | **`alpha = 1.0` tok/s (x)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2` | 29.976 | 30.510 | 29.534 | 33.4 (0.63x) | 58.1 (1.11x) | **72.4 (1.38x)** | **84.7 (1.61x)** | 98.3 (1.87x) |
| `3` | 37.710 | 38.289 | 37.258 | 26.5 (0.50x) | 49.6 (0.94x) | 66.8 (1.27x) | 83.7 (1.59x) | 104.5 (1.99x) |
| `4` | 48.730 | 49.206 | 48.129 | 20.5 (0.39x) | 39.7 (0.76x) | 56.8 (1.08x) | 75.7 (1.44x) | 101.6 (1.93x) |
| `6` | 58.446 | 58.900 | 57.506 | 17.1 (0.33x) | 33.9 (0.65x) | 52.3 (0.99x) | 77.3 (1.47x) | **118.8 (2.26x)** |
| `8` | 85.126 | 85.748 | 84.291 | 11.7 (0.22x) | 23.4 (0.45x) | 37.6 (0.71x) | 60.1 (1.14x) | 105.0 (2.00x) |

#### Paged `Q4` Affine (`seq_kv = 32768`, standalone 8B = `35.28 tok/s`)

| `gamma` | `T_nosync` (ms) | `T_sync` (ms) | GPU (ms) | `alpha = 0.0` tok/s (x) | `alpha = 0.5` tok/s (x) | `alpha = 0.7` tok/s (x) | **`alpha = 0.85` tok/s (x)** | **`alpha = 1.0` tok/s (x)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2` | 52.055 | 52.621 | 51.557 | 19.2 (0.54x) | 33.5 (0.95x) | **41.8 (1.19x)** | 49.0 (1.39x) | 57.0 (1.62x) |
| `3` | 62.980 | 62.896 | 62.402 | 15.9 (0.45x) | 29.8 (0.84x) | 40.2 (1.14x) | **50.6 (1.44x)** | 63.6 (1.80x) |
| `4` | 83.200 | 83.735 | 82.541 | 12.0 (0.34x) | 23.3 (0.66x) | 33.3 (0.94x) | 44.4 (1.26x) | 59.7 (1.69x) |
| `6` | 105.064 | 105.421 | 104.176 | 9.5 (0.27x) | 18.9 (0.54x) | 29.1 (0.82x) | 43.1 (1.22x) | **66.4 (1.88x)** |
| `8` | 144.562 | 145.146 | 143.582 | 6.9 (0.20x) | 13.8 (0.39x) | 22.1 (0.63x) | 35.4 (1.00x) | 62.0 (1.76x) |

### 4.4 Pair B: Full 4-layer Tiny `Llama-3 160M` Draft (`90.7 MiB`) + Full 32-layer `Llama-3.1 8B` Target (`4,128.6 MiB`, `4.12 GiB` total)

Draft geometry: `L=4, H=1024, I=2816, Hq=16, Hkv=4, D=64, V=128256, gs=64`, tied affine `W4A16` (`176.4M` params, `90.7 MiB` weights, `0.68–1.15 ms/token` standalone).

#### Strided FP16 (`seq_kv = 1024`, standalone 8B = `56.38 tok/s`)

| `gamma` | `T_nosync` (ms) | `T_sync` (ms) | GPU (ms) | `alpha = 0.0` tok/s (x) | `alpha = 0.5` tok/s (x) | `alpha = 0.7` tok/s (x) | **`alpha = 0.85` tok/s (x)** | **`alpha = 1.0` tok/s (x)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2` | 21.273 | 21.358 | 20.951 | 47.0 (0.83x) | **82.2 (1.46x)** | **102.7 (1.82x)** | 120.6 (2.14x) | 140.5 (2.49x) |
| `3` | 25.745 | 25.877 | 25.446 | 38.8 (0.69x) | 72.8 (1.29x) | 98.2 (1.74x) | 123.4 (2.19x) | 154.6 (2.74x) |
| `4` | 32.502 | 32.589 | 32.215 | 30.8 (0.55x) | 59.6 (1.06x) | 85.3 (1.51x) | 113.9 (2.02x) | 153.4 (2.72x) |
| `6` | 34.371 | 34.447 | 34.052 | 29.1 (0.52x) | 57.7 (1.02x) | 89.0 (1.58x) | **131.7 (2.34x)** | **203.2 (3.60x)** |
| `8` | 55.684 | 55.807 | 55.311 | 18.0 (0.32x) | 35.8 (0.64x) | 57.4 (1.02x) | 91.9 (1.63x) | 161.3 (2.86x) |

#### Strided FP16 (`seq_kv = 4096`, standalone 8B = `51.97 tok/s`)

| `gamma` | `T_nosync` (ms) | `T_sync` (ms) | GPU (ms) | `alpha = 0.0` tok/s (x) | `alpha = 0.5` tok/s (x) | `alpha = 0.7` tok/s (x) | **`alpha = 0.85` tok/s (x)** | **`alpha = 1.0` tok/s (x)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2` | 24.093 | 24.185 | 23.760 | 41.5 (0.80x) | **72.6 (1.40x)** | **90.7 (1.75x)** | 106.5 (2.05x) | 124.0 (2.39x) |
| `3` | 29.690 | 29.808 | 29.396 | 33.7 (0.65x) | 63.1 (1.21x) | 85.2 (1.64x) | 107.1 (2.06x) | 134.2 (2.58x) |
| `4` | 37.312 | 37.413 | 36.997 | 26.8 (0.52x) | 51.9 (1.00x) | 74.3 (1.43x) | 99.3 (1.91x) | 133.6 (2.57x) |
| `6` | 41.090 | 41.219 | 40.730 | 24.3 (0.47x) | 48.3 (0.93x) | 74.4 (1.43x) | **110.1 (2.12x)** | **169.8 (3.27x)** |
| `8` | 68.204 | 68.226 | 67.779 | 14.7 (0.28x) | 29.3 (0.56x) | 46.9 (0.90x) | 75.1 (1.45x) | 131.9 (2.54x) |

#### Paged `Q4` Affine (`seq_kv = 4096`, standalone 8B = `52.57 tok/s`)

| `gamma` | `T_nosync` (ms) | `T_sync` (ms) | GPU (ms) | `alpha = 0.0` tok/s (x) | `alpha = 0.5` tok/s (x) | `alpha = 0.7` tok/s (x) | **`alpha = 0.85` tok/s (x)** | **`alpha = 1.0` tok/s (x)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2` | 23.596 | 23.667 | 23.254 | 42.4 (0.81x) | **74.1 (1.41x)** | **92.7 (1.76x)** | 108.8 (2.07x) | 126.8 (2.41x) |
| `3` | 28.163 | 28.233 | 27.825 | 35.5 (0.68x) | 66.6 (1.27x) | 89.9 (1.71x) | 113.0 (2.15x) | 141.7 (2.70x) |
| `4` | 35.985 | 36.032 | 35.615 | 27.8 (0.53x) | 53.8 (1.02x) | 77.0 (1.47x) | 103.0 (1.96x) | 138.8 (2.64x) |
| `6` | 39.322 | 39.404 | 38.909 | 25.4 (0.48x) | 50.5 (0.96x) | 77.8 (1.48x) | **115.1 (2.19x)** | **177.6 (3.38x)** |
| `8` | 59.482 | 59.604 | 59.113 | 16.8 (0.32x) | 33.6 (0.64x) | 53.8 (1.02x) | 86.1 (1.64x) | 151.0 (2.87x) |

#### Paged `Q4` Affine (`seq_kv = 32768`, standalone 8B = `35.28 tok/s`)

| `gamma` | `T_nosync` (ms) | `T_sync` (ms) | GPU (ms) | `alpha = 0.0` tok/s (x) | `alpha = 0.5` tok/s (x) | `alpha = 0.7` tok/s (x) | **`alpha = 0.85` tok/s (x)** | **`alpha = 1.0` tok/s (x)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2` | 41.084 | 41.173 | 40.720 | 24.3 (0.69x) | **42.6 (1.21x)** | 53.2 (1.51x) | 62.5 (1.77x) | 72.9 (2.07x) |
| `3` | 46.233 | 46.316 | 45.870 | 21.6 (0.61x) | 40.5 (1.15x) | **54.8 (1.55x)** | **68.8 (1.95x)** | 86.4 (2.45x) |
| `4` | 61.365 | 61.456 | 60.955 | 16.3 (0.46x) | 31.6 (0.89x) | 45.2 (1.28x) | 60.4 (1.71x) | 81.4 (2.31x) |
| `6` | 72.128 | 72.172 | 71.650 | 13.9 (0.39x) | 27.5 (0.78x) | 42.4 (1.20x) | 62.8 (1.78x) | **97.0 (2.75x)** |
| `8` | 100.875 | 100.961 | 100.401 | 9.9 (0.28x) | 19.8 (0.56x) | 31.7 (0.90x) | 50.8 (1.44x) | 89.1 (2.53x) |

---

## 5. 30-second sustained thermal hold (Full 16L `1B` + Full 32L `8B`)

Continuous `1-CB` speculative execution on full 16-layer `Llama-3.2 1B` (`635.4 MiB`) + full 32-layer `Llama-3.1 8B` (`4,128.6 MiB` resident, `3,858.6 MiB` active) at `gamma = 4`, `seq_kv = 1024` (`6.980 GB` active memory traffic per step), instrumented across six consecutive 5-second windows via `bm_clocks_begin` / `bm_clocks_end`:

| Window (s) | Elapsed (s) | Steps | Median step (ms) | Steps/s | Caller BW (GB/s) | GPU mean clock (MHz) | GPU power (W) | tok/s (`alpha = 0.70`) | tok/s (`alpha = 0.85`) | Live tok/s (`alpha = 1.0`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` (`0–5`) | 5.03 | 111 | 45.388 | 22.06 | 154.0 | 1,577 | 27.81 | 61.2 | 81.8 | 110.3 |
| `2` (`5–10`) | 5.02 | 111 | 45.340 | 22.11 | 154.3 | 1,577 | 27.93 | 61.3 | 82.0 | 110.5 |
| `3` (`10–15`) | 5.03 | 110 | 45.446 | 21.85 | 152.5 | 1,557 | 26.80 | 60.6 | 81.0 | 109.2 |
| `4` (`15–20`) | 5.00 | 101 | 49.387 | 20.19 | 140.9 | 1,369 | 18.70 | 56.0 | 74.9 | 100.9 |
| `5` (`20–25`) | 5.03 | 98 | 50.710 | 19.49 | 136.1 | 1,311 | 16.66 | 54.1 | 72.3 | 97.5 |
| `6` (`25–30`) | 5.03 | 97 | 51.638 | 19.28 | 134.6 | 1,285 | 15.63 | 53.5 | 71.5 | 96.4 |
| **Total (`30.15 s`)** | **30.15** | **628** | — | **20.83** | **145.4 GB/s** | **1,446 MHz** | **22.26 W** | **57.8 avg** | **77.3 avg** | **104.2 avg** |

- **Sustained retention (`kept = window_6 / window_1`)**: **`0.8739`** (`19.28 / 22.06 steps/s`). Unlike memory-bound `M = 1` autoregressive 8B decode (`~22.8 W`), batched `seq_q = 5` `qgemm_8x32x64` target verification peaks at `27.9 W` during windows 1–3 before settling cleanly into the MacBook Pro M4 Pro steady thermal envelope (`1,285–1,369 MHz`, `15.6–18.7 W`) while still sustaining **`71.5–96.4 tok/s`** (`1.27x–1.71x` standalone 8B).
- **Energy per token**: **`3.47 tok/s/W` (`0.29 J/tok`)** at `alpha = 0.85` and **`4.68 tok/s/W` (`0.21 J/tok`)** at `alpha = 1.0`, cutting GPU energy per emitted 8B token by **`36%–53%`** versus standalone autoregressive 8B (`2.21 tok/s/W`, `0.45 J/tok`).

---

## 6. Verification and build hygiene

- **Non-HW validation (`test_spec_decode`)**: exhaustive descriptor/parameter rejection, greedy `0%`/partial/`100%` accept + lowest-index tie-breaking + NaN skipping, strict `float32` stochastic rejection sampling (`p == q` 100% acceptance across 1,000 draws; disjoint support 0% acceptance; 40,000-trial TV distance `< 0.015` and chi-square check on `V = 16` with `temperature`, `top_k`, and `top_p`), adaptive `gamma` transitions, and `BM_ERR_NONFINITE` checks.
- **Hardware validation (`spec_decode_hw`)**: bit-exact greedy equivalence to standalone `bm_llm_w4a16_generate` across `100%` accept (multi-step `seq_q = 2` sync), partial/`0%` accept (`adaptive_gamma = 0` and `1`), heterogeneous architectures (`head_dim = 64` vs `128`, `group_size = 32` vs `64`), boundary lengths (`max_new_tokens = 1`, non-multiples, exact `max_seq_len` ceiling), paged `NATIVE`/`I8`/`Q4` (including `ng == 1` atomic `zeros_u4`, shuffled `block_tables`, `NaN`-poisoned unreferenced/rolled-back pages, and `eff_gamma = 16` `16 + 1` split), stochastic end-to-end reproducibility, `1-CB` vs multi-CB & full-logit CPU `double` reference parity (`bound=acc_f32`), and 4-caller shared-handle concurrent strided + paged `Q4` stress (`0` data races under TSan with `TSAN_OPTIONS=halt_on_error=1`).
- **Build & link invariants**: zero warnings under `-Wall -Wextra -Werror` across Release, Debug, ASan+UBSan, and TSan; `otool -L build/libbaremetal.dylib` links zero Apple compute frameworks; `sme_streaming_only` (`tests/check_streaming.sh`) passes cleanly on `test_spec_decode`.
