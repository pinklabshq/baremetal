# Baremetal BitNet b1.58 Ternary Transformer Layer (`W1.58A8` & `W1.58A4`, Metal GPU + CPU SME2)

Apple-compute-free end-to-end BitNet b1.58 ternary pre-norm Transformer layer (`include/baremetal/transformer_bitnet.h`, `src/transformer_bitnet.m`) for Apple Silicon M4 Pro composing `baremetal`'s whole-machine BitNet ternary engine (`include/baremetal/bitnet.h`), causal GQA FlashAttention / Split-KV FlashDecoding (`include/baremetal/sdpa.h`), and fused online per-token symmetric absmax quantization kernels (`RMSNorm + Quant`, `AttnTranspose + SubLN + Quant`, `Residual + RMSNorm + Quant`, `SwiGLU + SubLN + Quant`).

`libbaremetal.dylib` links **zero** Apple compute frameworks (`otool -L` contains only `Foundation`, `Metal`, `IOKit`, and system C/ObjC libraries — no `Accelerate`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, `BNNS`, `vDSP`, or `vecLib`). All reductions, normalizations, quantization scales, RoPE rotations, softmax statistics, SwiGLU nonlinearities, ternary integer projections (`int32` scaled in `float32`), and residual additions accumulate strictly in **`float32`**, with IEEE-754 **FP16** hidden states, normalization weights, and KV caches, and 2-bit bit-plane ternary weights (`w_pos`, `w_neg` with `W = w_pos - w_neg in {-1, 0, +1}`).

All measurements were collected on Apple M4 Pro (`Mac16,7`, 20-core G16 GPU, 10 performance cores across two 16 MiB L2 clusters, ~247 GB/s GPU / ~229 GB/s CPU memory bandwidth, macOS 27.2).

---

## 1. Exact Mathematical Contract and Layer Pipeline

### 1.1 Per-token symmetric absmax quantization

For each token row `v[r, 0..L-1]` in `float32` and activation mode `act_mode`:

- **`BM_BITNET_A8`**: `qmax = 127.0f`, symmetric range `[-127, +127]`.
- **`BM_BITNET_A4`**: `qmax = 7.0f`, symmetric range `[-7, +7]` (strictly inside the `[-8, +7]` signed 4-bit range consumed by 4-tile-in-ZA SME2 `BMOPA/BMOPS` and NEON fused `pop4` kernels).

For each row `r`:
1. `amax = max_{0 <= c < L} |v[r, c]|` in `float32`.
2. If `amax == 0.0f`: `scale[r] = 0.0f` and `q[r, c] = 0` for all `c` (exact zero row, zero NaNs/Infs).
3. Otherwise: `scale[r] = amax / qmax`, `inv_scale = qmax / amax`, and `q[r, c] = (int8_t)clamp(rint(v[r, c] * inv_scale), -qmax, qmax)` using IEEE nearest-even conversion (`rint` in Metal `MTLMathModeSafe`, `vcvtnq_s32_f32` in ARM64 NEON, and `rintf` for scalar tails).

### 1.2 Eleven-stage BitNet b1.58 layer fusion

Given input `x[seq_q, H]` (FP16), persistent KV cache `k_cache, v_cache [Hkv, max_seq_len, D]` (FP16), `pos_offset` (`seq_kv = pos_offset + seq_q <= max_seq_len`), and optional BitNet b1.58 SubLN weights `attn_sub_norm_w[H]` and `ffn_sub_norm_w[I]` (`has_sub_norm in {0, 1}`):

1. **Fused Input RMSNorm + Absmax Quantization**: `(a1_q, s1) = Quant(RMSNorm(x, norm_attn_w, eps), act_mode)` in one single-pass kernel (threadgroup register cache for `H <= 8192`).
2. **Fused `QKV` Ternary Projection**: `qkv_f32 = BitNet(a1_q, s1, W_qkv_pos, W_qkv_neg, qkv_wsum, qkv_scale)` (`[seq_q, H + 2*Hkv*D]` float32).
3. **Fused Float32 `QKV` Split + RoPE + KV-Cache Append**: reads `qkv_f32` once, applies `BM_ROPE_HALF_SPLIT` or `BM_ROPE_INTERLEAVED` using precomputed float32 `cos`/`sin` tables, emits `Q[Hq, seq_q, D]` (FP16), and appends rotated `K` and `V` directly at `[pos_offset, pos_offset + seq_q)`. Because attention strides directly across `max_seq_len`, no temporary KV-view buffer or prefix-copy pass is ever needed at partial occupancy (`seq_kv < max_seq_len`).
4. **Zero-Copy Strided Causal GQA Attention**: `attn[Hq, seq_q, D] = SDPA(Q, k_cache, v_cache, kv_stride = max_seq_len, 1/sqrt(D), causal = (seq_q > 1))` via `bm_sdpa_encode_strided` (GPU / prefill) or 10-core register-blocked split-KV NEON online-softmax GQA SDPA (CPU `M <= 8` decode).
5. **Fused Attention Transpose + Optional SubLN + Absmax Quantization**: `(a_o_q, s_o) = Quant(OptSubLN(transpose(attn), attn_sub_norm_w, eps), act_mode)` in one kernel.
6. **`O` Ternary Projection**: `o_f32 = BitNet(a_o_q, s_o, W_o_pos, W_o_neg, o_wsum, o_scale)` (`[seq_q, H]` float32).
7. **Fused Residual + Post-Attention RMSNorm + Absmax Quantization**: `res_mid = x + o_f32` (FP16) and `(a2_q, s2) = Quant(RMSNorm(res_mid, norm_ffn_w, eps), act_mode)` in one kernel.
8. **Fused `Gate+Up` Ternary Projection**: `gu_f32 = BitNet(a2_q, s2, W_gu_pos, W_gu_neg, gu_wsum, gu_scale)` (`[seq_q, 2*I]` float32).
9. **Fused `SwiGLU` + Optional SubLN + Absmax Quantization**: `(a_d_q, s_d) = Quant(OptSubLN(SiLU(gate) * up, ffn_sub_norm_w, eps), act_mode)` in one kernel (single-pass 2-vector scalar-register variant covers `8192 < I <= 16384`, including Llama-3 8B `I = 14336`, with zero stack spill; streaming scalar fallback handles arbitrary ragged `I`).
10. **`Down` Ternary Projection**: `down_f32 = BitNet(a_d_q, s_d, W_down_pos, W_down_neg, down_wsum, down_scale)` (`[seq_q, H]` float32).
11. **Final Residual Add**: `out[seq_q, H] = (half)(res_mid + down_f32)` (supports in-place `out == x`).

### 1.3 Execution modes (`bm_transformer_mode`)

- **`BM_TRANSFORMER_GPU` (`bm_transformer_bitnet_encode`)**: encodes all 11 stages into **one `MTLCommandBuffer`** with zero intermediate host waits, zero per-call allocations or shader compilation, and composable multi-layer stacking into a single command buffer. Accepts both `MTLStorageModeShared` and `MTLStorageModePrivate` buffers.
- **`BM_TRANSFORMER_HETERO`**:
  - **Prefill (`seq_q > 8`)**: executes all four ternary projections across both the 20-core GPU and 10 CPU SME2 cores (`SMOPA` for `W1.58A8`, 4-tile-in-ZA `BMOPA` for `W1.58A4`) using four independent `bm_bitnet_hetero` handles (one per projection so each preserves its own converged GPU/CPU split). Coherent `MTLStorageModeShared` memory lets `RMSNorm+Quant`, `Residual+RMSNorm+Quant`, and final `Residual Add` run on 10-core CPU NEON with zero Metal synchronization; attention (`qkv_rope_kv -> bm_sdpa_encode -> attn_transpose_quant`) runs in one fused GPU CB, and large `SwiGLU+SubLN+Quant` (`seq_q * I >= 262,144`) runs in one GPU CB.
  - **Single-token decode (`seq_q == 1`)**: runs all four projections directly on 10-core CPU NEON (`bm_sme_bitnet_w158a4_f32` fused `pop4` at ~165–170 GB/s), fused CPU NEON norm+quant/SwiGLU stages, and 10-core register-blocked split-KV online-softmax GQA SDPA with **zero Metal command-buffer submissions**.
  - Strictly rejects `MTLStorageModePrivate` buffers across all operands (including small norm buffers) with `BM_ERR_ARG`.
- **`BM_TRANSFORMER_AUTO`**:
  - Routes `W1.58A4` single-token decode (`seq_q == 1`) to zero-Metal pure-CPU NEON when active KV cache `<= 20 MiB` and layer weights `<= 80 MiB` (covering `1x1024` and `1x4096` on Llama-3 8B / Qwen2.5-7B and up to `8192+` on 1B/3B models), and to single-CB GPU for larger KV caches (`1x8192+`) and batch-8 decode.
  - Routes `W1.58A8` decode and `M < 256` prefill to single-CB GPU, and `W1.58A8` prefill `M >= 256` (`flops >= 2e9`) to whole-machine `HETERO`.
  - Routes `W1.58A4` prefill `M >= 64` (`flops >= 1e9`) to whole-machine `HETERO`.
  - Automatically falls back to `BM_TRANSFORMER_GPU` if any operand buffer uses `MTLStorageModePrivate`.

---

## 2. Apple `MPSGraph` Baseline Audit and Architecture Shootout

### 2.1 Honest single-graph Apple `MPSGraph` baselines

To give Apple's compute stack its strongest official baseline on every shape, `tools/bm/vs_transformer_bitnet.m` builds complete single-graph `MPSGraph` implementations of the **exact same BitNet b1.58 layer** (FP32 RMSNorm, per-token symmetric absmax quantization `clip(rint(v * qmax / amax), -qmax, qmax)`, RoPE, KV-cache history concatenation, macOS 27.2 `MPSGraphSDPADescriptor` causal GQA SDPA, SubLN, SwiGLU, and residual adds) and races all six official formulations plus symmetric `MTLSharedEvent` `.ev` spin-wait:

1. **`mps.f16.{l1, l0, exec}`**: pre-transposed FP16 ternary weights `{-1, 0, +1}` with `MPSGraphOptimizationLevel1`, `Level0`, and compiled `MPSGraphExecutable` (explicitly mapping both `exec.feedTensors` and `exec.targetTensors` to guard against macOS 27.2 output reordering).
2. **`mps.u4.{l1, l0, exec}`**: `MPSDataTypeUInt4` packed ternary weights (`0 -> -1, 1 -> 0, 2 -> +1`, `scale = 1.0`, `zeroPoint = 1`) via `dequantizeTensor:scaleTensor:zeroPointTensor:dataType:` with `L1`, `L0`, and `MPSGraphExecutable`.
3. **Symmetric `.ev` completion**: trials `MTLSharedEvent` spin-wait against `waitUntilCompleted` on Apple's fastest candidate (`<cand>.ev`) and on our GPU path.

Observed Apple behavior on Llama-3 8B:
- `mps.f16.{exec,l0,l1}.ev` consistently beat `mps.u4.*` across every shape (`2.04–2.69 ms` vs `4.64–5.08 ms` on decode; `63.1 ms` vs `69.0 ms` at `1024x1024`; `128.5 ms` vs `137.3 ms` at `2048x2048`).
- Adding symmetric `.ev` spin-wait cut Apple's decode latency by `~120–200 us` (`2.20 -> 2.04 ms` at `1x1024`), ensuring zero wait-mechanism asymmetry.

### 2.2 Single-CB GPU per-stage timestamp breakdown (Llama-3 8B, `SubLN=1`, peak P15)

| Stage | Decode `1x4096` GPU (us) | Share | Prefill `2048x2048` GPU (us) | Share |
| --- | ---: | ---: | ---: | ---: |
| Fused `QKV` BitNet (`6144 x 4096`, `6.00 MiB`) | 35.0 | 10.0% | 14,120.9 | 10.9% |
| Causal GQA `bm_sdpa_encode` (`16.0 MiB` KV) | 73.8 | 21.1% | 5,253.3 | 4.1% |
| `O` BitNet (`4096 x 4096`, `4.00 MiB`) | 25.7 | 7.3% | 9,453.4 | 7.3% |
| Fused `Gate+Up` BitNet (`28672 x 4096`, `28.00 MiB`) | 124.2 | 35.5% | 65,551.6 | 50.7% |
| `Down` BitNet (`4096 x 14336`, `14.00 MiB`) | 70.4 | 20.1% | 32,799.6 | 25.3% |
| All 6 fused glue kernels combined (RMSNorm/SubLN/RoPE/SwiGLU/Quant/ResAdd) | 20.6 | 5.9% | 2,213.0 | 1.7% |
| **Single-CB total GPU** | **349.6** | **100.0%** | **129,391.8** | **100.0%** |

All six fused normalization, RoPE, SwiGLU, online quantization, and residual kernels together consume just **`20.6 us` (`5.9%`)** at `1x4096` decode and **`2.21 ms` (`1.7%`)** at `2048x2048` prefill.

### 2.3 Single-CB `GPU` vs whole-machine `HETERO` crossover (Llama-3 8B, `SubLN=1`)

Warmed steady-state medians on Llama-3 8B (`H=4096, I=14336, Hq=32, Hkv=8, D=128`, `52.00 MiB` ternary weights/layer):

| Shape (`MxC`) | `W1.58A8` GPU (us) | `W1.58A8` HETERO (us) | `A8` GPU/HET | `W1.58A4` GPU (us) | `W1.58A4` HETERO (us) | `A4` GPU/HET | `AUTO` (`A8` / `A4`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1x1024` | **423.6** | 600.2 | 0.71x | 505.0 | **368.9** | **1.37x** | `GPU` / `HETERO` (CPU) |
| `1x4096` | **463.8** | 681.7 | 0.68x | 552.1 | **447.9** | **1.23x** | `GPU` / `HETERO` (CPU) |
| `1x8192` | **529.7** | 793.4 | 0.67x | **500.7** | 580.3 | 0.86x | `GPU` / `GPU` |
| `8x1024` | **1,497.1** | 3,401.6 | 0.44x | **1,474.8** | 2,511.0 | 0.59x | `GPU` / `GPU` |
| `32x32` | **2,869.5** | 8,978.4 | 0.32x | **2,832.3** | 3,224.0 | 0.88x | `GPU` / `GPU` |
| `64x64` | **4,846.3** | 5,694.4 | 0.85x | 4,670.2 | **3,402.2** | **1.37x** | `GPU` / `HETERO` |
| `128x128` | **8,553.6** | 9,841.9 | 0.87x | 8,491.4 | **4,638.1** | **1.83x** | `GPU` / `HETERO` |
| `256x256` | 16,304.9 | **12,671.1** | **1.29x** | 16,128.8 | **8,346.9** | **1.93x** | `HETERO` / `HETERO` |
| `512x512` | 31,988.6 | **17,661.4** | **1.81x** | 32,012.7 | **14,498.9** | **2.21x** | `HETERO` / `HETERO` |
| `1024x1024` | 64,052.8 | **34,887.7** | **1.84x** | 64,052.6 | **28,892.5** | **2.22x** | `HETERO` / `HETERO` |
| `2048x2048` | 129,601.0 | **71,292.4** | **1.82x** | 129,547.0 | **57,595.7** | **2.25x** | `HETERO` / `HETERO` |

Key architectural findings:
- **Zero-Metal pure-CPU NEON beats single-CB GPU on `W1.58A4` `M=1` decode**: because `bm_sme_bitnet_w158a4_f32` runs fused NEON `pop4` at `~168 GB/s` with zero Metal submission latency and our register-blocked 10-core NEON GQA SDPA sustains `~152 GB/s`, `W1.58A4` `1x1024` finishes in **`369.1 us`** (`84.7 tok/s`, `1.37x` faster than GPU) and `1x4096` finishes in **`447.9 us`** (`69.8 tok/s`, `1.23x` faster than GPU). Above `20 MiB` active KV (`1x8192`), single-CB GPU's `227 GB/s` Split-KV FlashDecoding takes the lead (`533.1 us` vs `580.3 us`).
- **4-tile BMOPA SME2 shifts the `W1.58A4` prefill crossover down to `M = 64`**: whole-machine `HETERO` beats single-CB GPU by `1.37x` at `64x64`, `1.83x` at `128x128`, and **`2.25x` at `2048x2048`** (`16.38 TOPS` end-to-end).

---

## 3. Head-to-Head `bm vs` Benchmarks (`--reps 12 --sweeps 5 --cold`)

All four cases evaluate the full Llama-3 8B BitNet b1.58 layer (`H=4096, I=14336, Hq=32, Hkv=8, D=128`, `has_sub_norm=1`, `52.00 MiB` ternary weights/layer). Every run verifies sampled tokens (all `H = 4096` output values plus appended `K` and `V` cache slices) on both sides against one shared pure-double CPU reference (`0` failures across every sweep and shape; observed output `MAE = 0.0031–0.0043` on `W1.58A8` and `0.025–0.053` on `W1.58A4`). All `8/8` `--corrupt ours` / `--corrupt base` probes exit `1`.

### 3.1 `transformer.bitnet.decode` (`W1.58A8`)

| Size (`MxC`) | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Ours GB/s (`%` of 229) | Apple 32L tok/s | Ours 32L tok/s |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| `1x1024` | `mps.f16.{exec,l1}.ev` | 2,068.9 | **388.9** | **5.320x** | 5.033–5.369 | **5.112x** | 151.2 (**66.0%**) | 15.1 | **80.4** |
| `1x4096` | `mps.f16.{l1,l1.ev,exec.ev}` | 2,215.4 | **452.0** | **4.901x** | 4.675–5.151 | **4.868x** | 157.9 (**68.9%**) | 14.1 | **69.1** |
| `1x8192` | `mps.f16.{exec,l1}.ev` | 2,420.4 | **505.3** | **4.790x** | 4.137–4.847 | **4.680x** | 174.5 (**76.2%**) | 12.9 | **61.8** |
| `8x1024` | `mps.f16.{l1,exec}.ev` | 2,479.1 | **1,104.0** | **2.246x** | 2.221–2.260 | **2.245x** | 53.4 (23.3%) | 100.8 | **226.5** |
| `8x4096` | `mps.f16.{l0,exec,l1}.ev` | 2,689.4 | **1,313.3** | **2.048x** | 2.016–2.076 | **2.021x** | 54.4 (23.8%) | 93.0 | **190.4** |

### 3.2 `transformer.bitnet.a4.decode` (`W1.58A4`)

| Size (`MxC`) | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Ours path | Ours GB/s (`%` of 229) | Apple 32L tok/s | Ours 32L tok/s |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- | ---: | ---: |
| `1x1024` | `mps.f16.{exec,l0}.ev` | 2,075.6 | **369.6** | **5.616x** | 5.565–5.661 | **5.190x** | CPU NEON | 159.1 (**69.5%**) | 15.1 | **84.6** |
| `1x4096` | `mps.f16.{exec,l1}.ev` | 2,235.9 | **449.5** | **4.974x** | 4.918–4.993 | **4.528x** | CPU NEON | 158.8 (**69.3%**) | 14.0 | **69.5** |
| `1x8192` | `mps.f16.{exec,l1}.ev` | 2,421.7 | **508.6** | **4.762x** | 4.580–4.919 | **4.726x** | GPU CB | 173.3 (**75.7%**) | 12.9 | **61.4** |
| `8x1024` | `mps.f16.{exec,l1}.ev` | 2,473.2 | **969.9** | **2.550x** | 2.498–2.583 | **2.508x** | GPU CB | 60.7 (26.5%) | 101.1 | **257.8** |
| `8x4096` | `mps.f16.{exec,l0}.ev` | 2,687.7 | **1,208.4** | **2.224x** | 2.212–2.252 | **2.212x** | GPU CB | 59.1 (25.8%) | 93.0 | **206.9** |

With SWAR popcount `M = 1` GPU decode and 1-simdgroup col-major `BK = 32` batched MMA (`bitnet_gemm_8x32x32`) plus `M <= 8` SWAR popcount on skinny/deep-K shapes (`bitnet_dec_mb_pop_8r`), `W1.58A8` `1x1024` drops to **`388.9 us`** (`5.320x`), `8x1024` jumps to **`1,104.0 us`** (`2.246x`, **`226.5 tok/s`** projected across 32L), and `W1.58A4` `8x1024` reaches **`969.9 us`** (`2.550x`, **`257.8 tok/s`** projected across 32L — overtaking `W4A16`'s `1,137.4 us`).

### 3.2b Zero-copy strided KV-cache benefit at partial occupancy (`max_seq_len = 8192`)

Eliminating the per-layer KV prefix copy via `bm_sdpa_encode_strided(..., max_seq_len, ...)` removes up to **`10.93 ms` per token** during real 32-layer Llama-3.1 8B BitNet generation inside an 8K KV cache (`128,256`-vocab `W4A16` LM head + 2-stage GPU argmax):

| Active `seq_kv` (`max = 8192`) | 1L GPU (us) | Full 32L 8B Wall (ms) | Full 32L 8B tok/s | Gain vs prefix-copy baseline |
| --- | ---: | ---: | ---: | ---: |
| `256` | 283.6 | **10.35** | **96.6** (`99.8` GPU) | **1.07x** (`-0.77 ms`) |
| `1024` | 300.0 | **10.88** | **91.9** | **1.28x** (`-3.09 ms`) |
| `4096` | 349.9 | **12.43** | **80.5** | **1.88x** (`-10.93 ms`) |
| `8192` | 413.7 | **14.52** | **68.9** | **1.01x** (full cache) |

### 3.3 `transformer.bitnet.prefill` (`W1.58A8`)

| Size (`MxC`) | Winning Apple base | Base wall (ms) | Ours wall (ms) | Hot ratio | Sweep range | Cold ratio | Ours mode | Base TOPS | Ours TOPS | Apple 32L tok/s | Ours 32L tok/s |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `128x128` | `mps.f16.{exec,l0}.ev` | 8.317 | 8.554 | 0.972x | 0.968–0.982 | 0.974x | `GPU` | 6.75 | 6.56 | 480.9 | 467.6 |
| `512x512` | `mps.f16.{exec,l0}.ev` | 31.501 | **17.661** | **1.784x** | 1.782–1.785 | **1.784x** | `HETERO` | 7.22 | **12.88** | 507.9 | **905.9** |
| `1024x1024` | `mps.f16.{exec,l0}.ev` | 63.145 | **34.888** | **1.810x** | 1.779–1.811 | **1.809x** | `HETERO` | 7.29 | **13.19** | 506.8 | **917.2** |
| `2048x2048` | `mps.f16.{exec,l1}.ev` | 128.500 | **71.292** | **1.802x** | 1.799–1.810 | **1.792x** | `HETERO` | 7.34 | **13.23** | 498.1 | **897.7** |

### 3.4 `transformer.bitnet.a4.prefill` (`W1.58A4`)

| Size (`MxC`) | Winning Apple base | Base wall (ms) | Ours wall (ms) | Hot ratio | Sweep range | Cold ratio | Ours mode | Base TOPS | Ours TOPS | Apple 32L tok/s | Ours 32L tok/s |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `128x128` | `mps.f16.exec.ev` | 8.316 | **4.638** | **1.793x** | 1.783–1.816 | **1.781x** | `HETERO` | 6.75 | **12.10** | 481.0 | **862.4** |
| `512x512` | `mps.f16.{exec,l0,l1}.ev` | 31.530 | **14.499** | **2.175x** | 2.173–2.269 | **2.169x** | `HETERO` | 7.22 | **15.69** | 507.5 | **1,103.5** |
| `1024x1024` | `mps.f16.{exec,l0,l1}.ev` | 63.172 | **28.893** | **2.186x** | 2.186–2.388 | **2.171x** | `HETERO` | 7.29 | **15.93** | 506.6 | **1,107.6** |
| `2048x2048` | `mps.f16.exec.ev,mps.f16.l1` | 128.764 | **57.596** | **2.236x** | 2.230–2.453 | **2.246x** | `HETERO` | 7.33 | **16.38** | 497.0 | **1,111.2** |

### 3.5 End-to-end comparison: `W1.58A8` vs `W1.58A4` vs `W4A16` (Llama-3 8B on M4 Pro)

| Metric (Llama-3 8B layer) | `W4A16` (`gs=64`, `112.1 MiB/L`) | `W1.58A8` (`52.0 MiB/L`) | `W1.58A4` (`52.0 MiB/L`) | `W1.58A4` vs `W4A16` |
| --- | ---: | ---: | ---: | ---: |
| Weight memory (32 layers) | 3.50 GiB | **1.63 GiB** | **1.63 GiB** | **2.16x smaller** |
| Decode `1x1024` (32L tok/s) | 599.2 us (52.2 tok/s) | **388.9 us (80.4 tok/s)** | **369.6 us (84.6 tok/s)** | **1.62x faster** |
| Decode `1x4096` (32L tok/s) | 648.5 us (48.2 tok/s) | **452.0 us (69.1 tok/s)** | **449.5 us (69.5 tok/s)** | **1.44x faster** |
| Decode `1x8192` (32L tok/s) | 715.0 us (43.7 tok/s) | **505.3 us (61.8 tok/s)** | **508.6 us (61.4 tok/s)** | **1.41x faster** |
| Decode `8x1024` (32L tok/s) | 1,137.4 us (219.8 tok/s) | **1,104.0 us (226.5 tok/s)** | **969.9 us (257.8 tok/s)** | **1.17x faster** |
| Decode `8x4096` (32L tok/s) | 1,360.2 us (183.8 tok/s) | **1,313.3 us (190.4 tok/s)** | **1,208.4 us (206.9 tok/s)** | **1.13x faster** |
| Prefill `128x128` (TOPS) | 8.58 ms (6.52 TFLOPS) | 8.55 ms (6.56 TOPS) | **4.64 ms (12.10 TOPS)** | **1.85x faster** |
| Prefill `512x512` (TOPS) | 24.53 ms (9.19 TFLOPS) | **17.66 ms (12.88 TOPS)** | **14.50 ms (15.69 TOPS)** | **1.69x faster** |
| Prefill `1024x1024` (TOPS) | 45.99 ms (9.90 TFLOPS) | **34.89 ms (13.19 TOPS)** | **28.89 ms (15.93 TOPS)** | **1.59x faster** |
| Prefill `2048x2048` (TOPS / 32L tok/s) | 91.09 ms (10.19 / 702.6) | **71.29 ms (13.23 / 897.7)** | **57.60 ms (16.38 / 1,111.2)** | **1.58x faster** |

---

## 4. Multi-Model Open-Weight BitNet b1.58 Layer Survey

Standalone warmed benchmark comparing `bm_transformer_bitnet_run(BM_TRANSFORMER_AUTO)` against Apple's fastest single-graph `MPSGraph` (`f16.{l1,l0}` with symmetric `.ev` spin-wait) across four open-weight LLM layer geometries (`has_sub_norm = 1`), verifying direct output parity (`MAE` between `ours` and `MPSGraph`) on all 16 configurations:

- **Llama-3.2 1B** (`16L`): `H=2048, I=8192, Hq=32, Hkv=8, D=64, theta=500000` (`14.5 MiB/L`)
- **Llama-3.2 3B** (`28L`): `H=3072, I=8192, Hq=24, Hkv=8, D=128, theta=500000` (`24.0 MiB/L`)
- **Llama-3.1 8B** (`32L`): `H=4096, I=14336, Hq=32, Hkv=8, D=128, theta=500000` (`52.0 MiB/L`)
- **Qwen2.5-7B** (`28L`): `H=3584, I=18944, Hq=28, Hkv=4, D=128, theta=1000000` (`55.6 MiB/L`)

### 4.1 Decode `1x4096` (4K context, single-token generation)

| Model | Mode | Weights/L | Apple best (us) | Ours (us) | Speedup | Projected tok/s | Direct `MPSGraph` `MAE` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2 1B (16L) | `W1.58A8` | 14.5 MiB | 944.0 | **305.1** | **3.09x** | **204.8** | `3.56e-3` |
| Llama-3.2 1B (16L) | `W1.58A4` | 14.5 MiB | 1,004.9 | **163.8** | **6.14x** | **381.7** | `3.72e-3` |
| Llama-3.2 3B (28L) | `W1.58A8` | 24.0 MiB | 1,291.8 | **336.8** | **3.84x** | **106.0** | `3.80e-3` |
| Llama-3.2 3B (28L) | `W1.58A4` | 24.0 MiB | 1,370.2 | **256.1** | **5.35x** | **139.4** | `3.14e-3` |
| Llama-3.1 8B (32L) | `W1.58A8` | 52.0 MiB | 2,233.5 | **449.5** | **4.97x** | **69.5** | `3.48e-3` |
| Llama-3.1 8B (32L) | `W1.58A4` | 52.0 MiB | 2,275.6 | **449.2** | **5.07x** | **69.6** | `4.51e-2` |
| Qwen2.5-7B (28L) | `W1.58A8` | 55.6 MiB | 2,380.7 | **484.7** | **4.91x** | **73.7** | `4.17e-3` |
| Qwen2.5-7B (28L) | `W1.58A4` | 55.6 MiB | 2,399.5 | **465.2** | **5.16x** | **76.8** | `5.11e-2` |

### 4.2 Prefill `1024x1024` (whole-machine GPU + CPU SME2 hybrid)

| Model | Mode | Weights/L | Apple best (ms) | Ours (ms) | Speedup | Ours TOPS | Projected tok/s | Direct `MPSGraph` `MAE` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2 1B (16L) | `W1.58A8` | 14.5 MiB | 18.78 | **11.77** | **1.60x** | **10.95** | **5,439** | `4.08e-3` |
| Llama-3.2 1B (16L) | `W1.58A4` | 14.5 MiB | 18.77 | **9.72** | **1.93x** | **13.26** | **6,587** | `4.51e-2` |
| Llama-3.2 3B (28L) | `W1.58A8` | 24.0 MiB | 30.17 | **18.16** | **1.66x** | **11.71** | **2,014** | `3.85e-3` |
| Llama-3.2 3B (28L) | `W1.58A4` | 24.0 MiB | 30.23 | **15.11** | **2.00x** | **14.07** | **2,421** | `4.52e-2` |
| Llama-3.1 8B (32L) | `W1.58A8` | 52.0 MiB | 63.10 | **35.15** | **1.80x** | **12.95** | **910** | `3.63e-3` |
| Llama-3.1 8B (32L) | `W1.58A4` | 52.0 MiB | 63.11 | **29.98** | **2.11x** | **15.19** | **1,068** | `4.19e-2` |
| Qwen2.5-7B (28L) | `W1.58A8` | 55.6 MiB | 71.08 | **37.69** | **1.89x** | **12.86** | **970** | `4.48e-3` |
| Qwen2.5-7B (28L) | `W1.58A4` | 55.6 MiB | 71.06 | **30.52** | **2.33x** | **15.89** | **1,198** | `4.76e-2` |

---

## 5. Verification, Numerical Accuracy, and Safety Notes

- **Test coverage (`tests/test_transformer_bitnet.m`)**:
  - `test_transformer_bitnet` (non-hw): descriptor validation (`desc_check`), `concat_weights` row concatenation with tail-bit masking on non-multiple-of-32 `K`, `w_sum` concatenation, and overlap/NULL/overflow rejection.
  - `transformer_bitnet_hw`:
    - Tie-free exact-quantization and all-zero row edge cases (`amax == 0 -> scale == 0`, exact `0.0f` outputs with zero NaNs/Infs; bit-tight Stage 1–3 KV parity `< 5e-4` between GPU and HETERO).
    - 10-configuration matrix vs independent pure-double CPU reference covering `W1.58A8` & `W1.58A4`, `has_sub_norm = 0 & 1`, `D in {64, 128}`, GQA & MHA, `BM_ROPE_HALF_SPLIT` & `BM_ROPE_INTERLEAVED`, in-place `out == x`, ragged `I = 513` scalar streaming tail, and `I = 10240` 2-vector single-pass `swiglu_quant`.
    - Multi-step autoregressive equivalence (`W1.58A8` and `W1.58A4`): full causal prefill vs prefix + 1-by-1 decode vs chunked prefill, plus strided partial-occupancy KV-cache tests with `NaN`-poisoned trailing slots `[seq_kv, max_seq_len)` verified untouched after decode and chunked prefill across both `BM_TRANSFORMER_GPU` and `BM_TRANSFORMER_HETERO`.
    - `BM_TRANSFORMER_GPU` vs `BM_TRANSFORMER_HETERO` parity across `M in {1, 8, 33, 128}` (`SubLN = 0 & 1`, both `w_sum != NULL` and auto-computed `w_sum == NULL`).
    - Two-layer stacked single-CB `bm_transformer_bitnet_encode` (both decode and prefill).
    - Direct end-to-end `MPSGraph` parity (`W1.58A8` & `W1.58A4`, decode & prefill, with and without SubLN).
    - Exhaustive NULL, undersized-buffer, and `MTLStorageModePrivate` rejection sweep across every operand buffer (including `< 16 KiB` norm weights), plus `BM_TRANSFORMER_AUTO` clean GPU fallback on private buffers.
    - 6-caller concurrent thread-safety stress across both independent and shared `bm_transformer_bitnet` handles.
- **Sanitizers & hygiene**: zero warnings under `-Wall -Wextra -Werror` across Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`), and TSan (`-fsanitize=thread` on C & ObjC); `tests/check_streaming.sh` confirms zero SVE instructions outside SME streaming functions; `otool -L libbaremetal.dylib` confirms zero Apple compute framework links.

---

## 6. Paged & Quantized (`Int8`/`Q4`) KV-Cache and Continuous-Batching BitNet Layer Path

`include/baremetal/transformer_bitnet.h` and `src/transformer_bitnet.m` extend `bm_transformer_bitnet` with a 100% ABI-compatible paged & quantized KV-cache path wired directly to `bm_sdpa_paged_encode` (`BM_SDPA_KV_NATIVE`, `BM_SDPA_KV_I8`, `BM_SDPA_KV_Q4`), supporting heterogeneous continuous batching (`batch >= 1`, `seq_q in [1, 16]`, total active tokens `M = batch * seq_q`, `block_size in {16, 32}`) for both **`BM_BITNET_A8`** and **`BM_BITNET_A4`** and both **`has_sub_norm == 0`** and **`has_sub_norm == 1`** in a single `MTLCommandBuffer` with zero host waits.

### 6.1 Public API additions (`include/baremetal/transformer_bitnet.h`)

- `bm_transformer_bitnet_paged_kv_desc`: specifies `batch`, `seq_q` (`1..16`), `max_seq_kv <= layer.max_seq_len`, `block_size` (`16` or `32`), `num_blocks`, `max_blocks_per_seq >= ceil(max_seq_kv / block_size)`, `kv_format` (`BM_SDPA_KV_NATIVE`, `BM_SDPA_KV_I8`, `BM_SDPA_KV_Q4`), `kv_group_size` (`0` for `NATIVE`; `32`, `64`, or `head_dim` for `I8`/`Q4`), and `kv_has_zeros` (`0` or `1`).
- `bm_transformer_bitnet_paged_kv_buffers`: holds bridged `id<MTLBuffer>` handles for one layer's paged KV pools (`k_cache`, `v_cache`, optional `k_scales`/`v_scales`, optional `k_zeros`/`v_zeros`) and shared batch metadata (`block_tables[batch, max_blocks_per_seq]`, post-append `seq_lens[batch]`, optional explicit RoPE `pos_offsets[batch]`). When `pos_offsets == NULL`, query `qi in [0, seq_q)` of sequence `b` uses KV slot and RoPE position `seq_lens[b] - seq_q + qi`; when `pos_offsets != NULL`, KV slot remains `seq_lens[b] - seq_q + qi` while RoPE rotates with `pos_offsets[b] + qi` (clamped safely to `< max_seq_len`).
- `bm_transformer_bitnet_paged_kv_desc_check`: validates descriptor invariants, checks `batch * seq_q` overflow (`BM_ERR_RANGE`), and optionally fills `bm_sdpa_paged_plan` with exact minimum per-layer pool and metadata byte lengths.
- `bm_transformer_bitnet_paged_prepare` / `paged_encode` / `paged_run`: pre-allocates scratch buffers and pre-compiles all paged Metal pipelines, encodes all 11 BitNet layer stages into a caller-provided `MTLCommandBuffer`, or executes and waits (with optional `gpu_ns_out`). The internal `pthread_mutex_t` serializes shared-handle state across concurrent callers mixing contiguous and paged requests (`0` TSan data races).

### 6.2 Fused `MTLMathModeSafe` BitNet RoPE + paged/quantized KV append kernels

In **one compute dispatch per layer** (zero separate copy or quantization passes), three `MTLMathModeSafe` Metal kernels consume BitNet's `float32` ternary `QKV` output `[M = batch * seq_q, H + 2 * Hkv * D]` directly:

1. **`bn_qkv_rope_paged_native`**: rotates `Q` into `[batch, Hq, seq_q, D]` FP16, rotates `K` in strict `float32` -> binary16, resolves physical page `pb = block_tables[b * max_blocks_per_seq + kv_pos / block_size]` and slot `off = kv_pos % block_size`, and writes `K` and `V` directly into `[num_blocks, Hkv, block_size, D]` FP16. Out-of-range `seq_lens` (`0`, `< seq_q`, `> max_seq_kv`) and out-of-range `block_tables` entries (`>= num_blocks`) are clamped/skipped safely without out-of-bounds memory access.
2. **`bn_qkv_rope_paged_i8`**: computes rotated `K` (converted to binary16) and `V`, derives per-group `float32` min/max, FP16 scale, and optional `uint8` zero-point identically to `bm_sdpa_quantize_kv_i8`, and writes `int8` (symmetric) or `uint8` (affine) directly into the paged pool (`0` bit mismatches vs `bm_sdpa_quantize_kv_i8` and Apple `MPSGraph dequantizeTensor`).
3. **`bn_qkv_rope_paged_q4` (race-free 32-bit atomic CAS on `zeros_u4`)**: packs `uint4` elements (`low nibble = even d`, `high nibble = odd d`) and FP16 scales with bit-exact parity to `bm_sdpa_quantize_kv_q4`. For affine `zeros_u4`, `k_zeros`/`v_zeros` are linearly bit-packed across `(block, head_kv, slot, group)`. Because `block_size in {16, 32}`, `zero_bytes` is always a multiple of 8 bytes (exact `uint32_t` words). When `ng = head_dim / kv_group_size == 1` (`kv_group_size == head_dim`, e.g., `D = 64, gs = 64` on Llama-3.2 1B or `D = 128, gs = 128`), adjacent slots `(2k, 2k + 1)` share one byte in `zeros_u4`; `bn_qkv_rope_paged_q4` binds `k_zeros`/`v_zeros` as `device atomic_uint *` and updates the owning `(ng * 4)`-bit slice with a 32-bit `atomic_compare_exchange_weak_explicit` loop, preserving pre-existing sibling nibbles across consecutive odd/even decode steps AND remaining 100% race-free across concurrent `batch > 1, seq_q > 1` writes in the same dispatch.
4. **Zero-cost attention output transpose for `seq_q == 1` (`batch >= 1`)**: when `seq_q == 1`, `[batch, Hq, 1, D]` is byte-identical to `[batch, H]`. When `has_sub_norm == 1` and `seq_q == 1`, the layer reuses `tr_bn_rmsnorm_quant_{1vec,stream}` directly over `[batch, H]` with zero transpose; for `seq_q > 1` (or `has_sub_norm == 0`), `bn_attn_transpose_quant_batched_{1vec,stream}` fuses `[batch, Hq, seq_q, D] -> [batch * seq_q, H]`, optional SubLN, and `A8`/`A4` absmax quantization into one dispatch.

### 6.3 Paged layer verification (`tests/test_transformer_bitnet.m`)

- **Non-HW (`test_transformer_bitnet`)**: validates `bm_transformer_bitnet_paged_kv_desc_check` across valid `NATIVE`/`I8`/`Q4` descriptors, exact `bm_sdpa_paged_plan` byte lengths, invalid parameters, and `batch * seq_q` overflow (`BM_ERR_RANGE`).
- **HW (`transformer_bitnet_hw`)**:
  - Contiguous-vs-paged `NATIVE` parity across both `BM_BITNET_A8` & `BM_BITNET_A4`, `has_sub_norm = 0/1`, `batch in {1, 4}`, `seq_q in {1, 4}`, `block_size in {16, 32}`, `D in {64, 128}`, half-split & interleaved RoPE, in-place `out == x`, shuffled page tables, and explicit `pos_offsets`.
  - Bit-exact (`memcmp == 0`, `0` bit mismatches) `I8` (symmetric & affine) and `Q4` (symmetric & affine) KV writes vs `bm_sdpa_quantize_kv_{i8,q4}` and Apple `MPSGraph dequantizeTensor` across `ng in {1, 2, 4}`, including dedicated `ng == 1` sibling-nibble preservation checks across 18 consecutive odd/even decode steps and concurrent `batch = 4, seq_q = 4` dispatches.
  - Heterogeneous `batch = 8` (`seq_lens = {1, 17, 32, 33, 64, 100, 255, 512}`, `block_size = 32`, shuffled page tables) across `NATIVE`/`I8` with `NaN`-poisoned unreferenced pages, trailing slots, and scales verified 100% untouched, plus `seq_lens == 0`, `seq_lens < seq_q`, `seq_lens > max_seq_kv`, and OOB `block_tables` safety checks across `NATIVE`/`I8`/`Q4`.
  - Strict buffer validation (NULL/undersized/unexpected scales or zeros, `MTLStorageModePrivate` acceptance) and 4-pthread concurrent shared-handle stress mixing paged and contiguous calls (`0` races under TSan with `TSAN_OPTIONS=halt_on_error=1`).

### 6.4 Contiguous non-regression verification (`transformer.bitnet.decode`)

Interleaved A/B/A/B/A/B runs against `origin/main` (`f700024`, `--reps 15 --sweeps 1`):

| Case | Size | `origin/main` mean (us) | Branch mean (us) | GPU mean (us) | Delta |
| --- | --- | ---: | ---: | ---: | ---: |
| `transformer.bitnet.decode` | `1x4096` | 465.1 | **452.0** | `363.3` vs `363.4` | `-2.8%` (no regression) |
