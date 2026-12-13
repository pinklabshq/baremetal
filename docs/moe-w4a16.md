# Baremetal Fused Mixture-of-Experts (`MoE`) Quantized `W4A16` Engine (Metal GPU + CPU SME2)

Apple-compute-free, whole-machine quantized Mixture-of-Experts (`MoE`) SwiGLU FFN engine (`include/baremetal/moe.h`, `src/moe_w4a16.m`) for Apple Silicon M4 Pro supporting both fine-grained (`Qwen3-30B-A3B`: `E=128, top_k=8, H=2048, I=768`; `DeepSeek`: `E=64, top_k=6`) and coarse-grained (`Mixtral-8x7B`: `E=8, top_k=2, H=4096, I=14336`) MoE architectures.

`libbaremetal.dylib` links **zero** Apple compute frameworks (`otool -L` contains only `Foundation`, `Metal`, `IOKit`, and system C/ObjC libraries — no `Accelerate`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, or `BNNS`). All reductions (router dot products, softmax/top-k normalization, `W4A16` Gate/Up/Down projections, `SwiGLU`, and weighted expert combine) accumulate strictly in **`float32`** (`bound=acc_f32`), with IEEE-754 **FP16** activations and bit-exact macOS 27.2 `MPSDataTypeUInt4` dequantization `(half)(scale * (half)(q - zp))` compiled under `MTLMathModeSafe`.

All measurements were collected on Apple M4 Pro (`Mac16,7`, 20-core G16 GPU at `1578 MHz` P15, 10 performance cores across two 16 MiB L2 clusters with dual SME2 engines, `273 GB/s` theoretical / `~254 GB/s` practical GPU / `~229 GB/s` CPU unified memory bandwidth, 24 GiB RAM, macOS 27.2).

---

## 1. Architecture and execution pipeline

Given input activations `x[M, H]` (FP16), router weights `w_router[E, H]` (FP16), and `E` contiguous per-expert `W4A16` weight slices `w_gate[E, I, H/2]`, `w_up[E, I, H/2]`, `w_down[E, H, I/2]` with per-group FP16 scales (`group_size` in `{32, 64, 128}`) and optional linearly bit-packed 4-bit zero-points (`has_zeros` in `{0, 1}`):

1. **Exact `float32` Router + Top-K Softmax**:
   - Computes `logits[m, e] = sum_j (float)x[m, j] * (float)w_router[e, j]` in `float32`.
   - Supports both standard MoE routing conventions via `bm_moe_router_mode`:
     - `BM_MOE_ROUTER_SOFTMAX_TOPK`: full-`E` `float32` softmax over all experts, select `top_k`, and optionally renormalize `w_s /= sum(w)` when `renorm != 0` (`Qwen3-30B-A3B`, `DeepSeek`).
     - `BM_MOE_ROUTER_TOPK_SOFTMAX`: select `top_k` raw logits first, then apply `float32` softmax over the selected `top_k` values (`Mixtral-8x7B`).
   - Deterministic smallest-expert-index tie-breaking via parallel `simd_max` + `simd_min` reductions with dedicated `g_mx`/`g_sm` threadgroup broadcast scalars (zero private-array stack spills and zero threadgroup-memory WAR hazards across all `E <= 256`).
   - For single-token decode with `E >= 16` (`Qwen3-30B-A3B`), splits logits across `(E + 3) / 4` threadgroups (`moe_router_logits_m1`) followed by a single-TG `moe_router_topk_only` reduction.

2. **Decode Path (`M == 1`, zero token-gather copy, zero inactive-expert dispatch)**:
   - **Fused `Gate + Up + SwiGLU` (`moe_dec_gu_1r`)**: dispatches strictly `(ceil(I / rpt), top_k)` threadgroups reading `x` once into registers per chunk, accumulating `gate` and `up` in `float32`, and writing only `half(silu_f32(gate) * up)` to `mid[top_k, I]`.
   - **Atomic-Free `Down + Weighted Combine`**:
     - Coarse-grained (`top_k < 4` or `I > 2048`, e.g., `Mixtral-8x7B`): `moe_dec_dn_fused_2r` loops over all `top_k` active experts inside each threadgroup, accumulating `out_f32 += w_s * dot(mid[s], W_down[eid[s], h])` in registers and writing `out[0, h]` once with zero atomics and zero `[top_k, H]` intermediate DRAM buffer.
     - Fine-grained (`top_k >= 4` and `I <= 2048`, e.g., `Qwen3-30B-A3B`): `moe_dec_dn_sep_u16` dispatches `(ceil(H / 4), top_k)` threadgroups using `uint2` (`16`-element) chunks for high G16 wave occupancy, followed by vectorized `half8` `moe_combine_direct`.

3. **Prefill Path (`M >= 2`, zero-host-sync GPU counting-sort + 5-bucket indirect dispatch)**:
   - **`moe_sort_multibucket`**: single-threadgroup GPU counting-sort builds `sorted_tok[M * top_k]`, `inv_pos[M * top_k]`, `tiles[]`, and all `11` indirect dispatch descriptors in one pass with zero CPU synchronization.
   - **5-bucket tail-splitting**: splits each expert's token count `c` hierarchically across five specialized kernels so partial tails never spawn wasted large MMA tiles:
     - **Bucket 4 (`c >= 48`, `I >= 256 && H >= 256`)**: `64x64x32` single-stage row-major `bs` `simdgroup_matrix<half, 8, 8> -> float32` (`moe_grp_gemm_64x64`, branch-free interior fast path) + `moe_swiglu_tiles64` restricted to Bucket 4 rows.
     - **Bucket 3 (`20 <= rem <= 47`)**: fused `32x32x32` `Gate+Up+SwiGLU` (`moe_grp_gu_32x32`) and `32x32x32` Down (`moe_grp_dn_32x32`).
     - **Bucket 2 (`9 <= rem <= 19`)**: fused `16x32x64` `Gate+Up+SwiGLU` (`moe_grp_gu_16x32`) and `16x32x64` Down (`moe_grp_dn_16x32`).
     - **Bucket 1 (`5 <= rem <= 8`)**: fused `8x32x64` `Gate+Up+SwiGLU` (`moe_grp_gu_8x32`) and `8x32x64` Down (`moe_grp_dn_8x32`).
     - **Bucket 0 (`1 <= rem <= 4`)**: fused `1..4`-token grouped GEMV (`moe_grp_gu_mbatch` / `moe_grp_dn_mbatch`).
   - **Zero `x` gather copy on GPU**: every MMA thread resolves `tok = sorted_tok[e_start + m_off + r]` once before its `K` loop and streams `x[tok, k]` directly from input memory.
   - **Atomic-free combine (`moe_combine_sorted`)**: vectorized `half8` `float32` weighted gather via `inv_pos[m * top_k + s]`, guaranteeing deterministic summation order across `s = 0..top_k-1`.

4. **Whole-Machine Hybrid Execution (`BM_MOE_HETERO` / `BM_MOE_AUTO`)**:
   - Explicitly validates that all 10 weight buffers plus `x_f16` and `out_f16` use CPU-visible shared storage (rejecting `MTLStorageModePrivate` with `BM_ERR_ARG`).
   - Routes and sorts tokens on CPU (using `bm_sme_sgemm` when `M * E * H >= 32M`, multi-core NEON otherwise), then partitions active expert token-rows across the **20-core Metal GPU** (1 command buffer using the same 5-bucket kernels) and **dual CPU SME2 `FMOPA` engines** (`bm_sme_qgemm_w4a16` + NEON `bm_cpu_swiglu`) writing strictly disjoint rows of unified `sc_dn`.
   - All CPU parallel stages (router, FP16-to-FP32 conversion, SwiGLU, and final weighted combine) execute on the single `bm_sme_pool` worker set, eliminating cross-pool thread oversubscription against `bm_sme_qgemm_w4a16`.
   - Adaptive throughput tracking resets automatically whenever `num_tokens` changes, skips cold call 0 page-fault latency, and snaps coarse-expert GPU split boundaries to multiples of `64` rows for full `64x64` GPU tile occupancy.
   - **`BM_MOE_AUTO` policy**: selects `BM_MOE_HETERO` when all buffers are shared, SME2 FP16 is present, `active_flops >= 30 GFLOP`, `avg_tok >= 12`, and per-expert `avg_expert_flops = 6 * avg_tok * H * I >= 3.0 GFLOP` (selecting `HETERO` on `Mixtral-8x7B` `M >= 64` and pure `GPU` on fine-grained `Qwen3-30B-A3B` where per-expert GEMMs are `37x` smaller).

### Weight layout invariant and safety

Because `H >= 64` and `I >= 64` are exact multiples of `group_size` in `{32, 64, 128}`, `N * (K / group_size)` is always even for every expert matrix. Consequently, each expert's linearly bit-packed `zeros_u4` slice occupies an exact integer byte count (`E * bm_qgemm_zeros_bytes(N, K, gs) == bm_qgemm_zeros_bytes(E * N, K, gs)`), requiring zero padding between experts.

Every `bm_moe_w4a16` handle holds an internal `pthread_mutex_t` serializing pipeline compilation, scratch buffer growth, command encoding, and `MTLSharedEvent` signal+commit; `BM_MOE_GPU` releases the lock before waiting on its local `(event, cb, sig)` tuple, while `BM_MOE_HETERO` drains any prior in-flight GPU work before touching shared scratch on CPU (0 ThreadSanitizer races under 4-caller concurrent stress).

---

## 2. Step 0 shootout: Apple `MPSGraph` audit and Metal kernel exploration

### 2.1 Apple macOS 27.2 `MPSGraph` MoE baseline audit

On macOS 27.2, `MPSGraph`'s `gather` rejects `MPSDataTypeUInt4` directly. Naively dequantizing all `E` experts in one full graph wastes `E / top_k` memory traffic (`4x` on `Mixtral`, `16x` on `Qwen3`). We audited and raced both formulations with explicit `exec.feedTensors`/`exec.targetTensors` mapping and symmetric `MTLSharedEvent` `.ev` spin-wait:

- **Per-active-expert single-CB `MPSGraph` (`mps.act.{l1,l0,ex}` + `.ev`)**: Accelerate `cblas_sgemm` strict-`float32` router + token grouping, followed by one `MTLCommandBuffer` invoking a single-expert `MPSGraph` (at `Level1`, `Level0`, or compiled dynamic `[-1, H]` `MPSGraphExecutable`) only on experts with `cnt[e] > 0` using pre-sliced per-expert `MTLBuffer`s, then vectorized NEON `float32` combine.
- **Single-graph full-`E` compiled `MPSGraphExecutable` (`mps.full.ex` + `.ev`)**: complete router + all `E=8` experts + weighted combine in one GPU executable (raced on `Mixtral-8x7B`).

Key findings from the baseline audit:

| Workload | `mps.act.l1` | `mps.act.l0` | `mps.act.ex` | `mps.full.ex` | Fastest Apple |
| --- | ---: | ---: | ---: | ---: | --- |
| `Qwen3-30B-A3B` `M=1` | `1.43 ms` | `1.53 ms` | `1.26 ms` | infeasible (`E=128`) | `mps.act.ex.ev` (`1.13 ms`) |
| `Qwen3-30B-A3B` `M=256` | `96.7 ms` | `46.3 ms` | `28.8 ms` | infeasible (`E=128`) | `mps.act.ex.ev` (`28.5 ms`) |
| `Qwen3-30B-A3B` `M=512` | `185.6 ms` | `84.4 ms` | `34.2 ms` | infeasible (`E=128`) | `mps.act.ex.ev` (`34.3 ms`) |
| `Qwen3-30B-A3B` `M=1024` | `289.4 ms` | `133.4 ms` | `41.1 ms` | infeasible (`E=128`) | `mps.act.ex.ev` (`40.8 ms`) |
| `Mixtral-8x7B` `M=1` | `7.36 ms` | `7.19 ms` | `7.10 ms` | `27.84 ms` | `mps.act.ex.ev` (`7.18 ms`) |
| `Mixtral-8x7B` `M=8` | `27.83 ms` | `27.77 ms` | `27.78 ms` | `28.71 ms` | `mps.act.l0` (`28.08 ms`) |
| `Mixtral-8x7B` `M=64` | `34.29 ms` | `34.30 ms` | `34.15 ms` | `47.04 ms` | `mps.act.l1/ex.ev` (`34.41 ms`) |
| `Mixtral-8x7B` `M=512` | `75.71 ms` | `75.77 ms` | `75.52 ms` | `218.88 ms` | `mps.act.ex.ev` (`75.62 ms`) |

Pre-sliced active-expert dynamic `MPSGraphExecutable` beats single-graph `mps.full.ex` by **`3.88x`** on `Mixtral M=1` and **`2.89x`** on `Mixtral M=512`, and beats `mps.act.l1` by up to **`7.08x`** on `Qwen3 M=1024`. Every `bm vs` run races all applicable candidates and pits baremetal against Apple's fastest verified formulation.

### 2.2 Metal GPU and hybrid kernel design shootout

- **Spill-free router**: replacing private `float vals[256]; bool used[256];` arrays (which spilled to G16 thread-local stack, stalling `Qwen3 M=1` at `429 us` / `48 GB/s`) with threadgroup memory, parallel `simd_max`/`simd_sum`/`simd_min` reductions, dedicated `g_mx`/`g_sm` broadcast scalars, and multi-TG `M=1` logits reduced `Qwen3 M=1` GPU time to **`92–99 us`** (`211–227 GB/s` DRAM).
- **Fused decode `Gate+Up+SwiGLU` + atomic-free `Down`**: `moe_dec_gu_1r` (`tg=128`) reached `290.5 GB/s` (`46.7 us` on `Qwen3 M=1`); fused `moe_dec_dn_fused_2r` reached **`253.7 GB/s`** (`748.9 us/layer`, `92.9%` of 273 GB/s DRAM) on `Mixtral-8x7B M=1`, while high-wave `moe_dec_dn_sep_u16` (`42.5 us`) outperformed fused Down on fine-grained `Qwen3 M=1` (`I=768, top_k=8`).
- **5-bucket tail-splitting**: splitting `ecnt[e] = 129` into `64 + 64 + 1` (`mbatch`) instead of three `64x64` tiles lifted `Mixtral M=512` pure GPU throughput from `6.22 TFLOPS` (`58.0 ms`) to **`6.86 TFLOPS` (`52.59 ms`)** (+10.3%).
- **Unified `bm_sme_pool` CPU dispatch**: moving `HETERO` router, SwiGLU, and combine off the secondary `linalg_pool` onto `bm_sme_pool_run` eliminated 20-thread oversubscription on 10 performance cores, cutting `Mixtral M=512` `HETERO` latency from `44.5 ms` (`8.12 TF`) to **`37.71 ms` (`9.57 TFLOPS`, `both/sum = 0.938`, `±0.1%` call-to-call stability)**.

---

## 3. Head-to-head `bm vs` results (`--reps 12 --sweeps 5 --cold`)

Both sides use independent copies of all inputs, weights, and outputs, verified against one shared pure-`double` CPU reference (`bound=acc_f32`). All `8/8` `--corrupt ours` and `--corrupt base` probes detect injected NaNs with `check=FAIL` and exit `1`.

### 3.1 `moe.w4a16.qwen3.decode` (`E=128, top_k=8, H=2048, I=768, gs=64, affine, SOFTMAX_TOPK+renorm`)

| `M` | Fastest Apple (`base`) | Apple hot | Baremetal hot | Hot speedup (`sweep range`) | Cold speedup | Baremetal `GB/s` | Max err (`ours` / `base`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `1` | `mps.act.l1.ev` / `ex.ev` | `1,131.9 us` | `210.1 us` | **`5.387x`** (`5.247–6.452x`) | `5.535x` | `99.3 GB/s` | `6.50e-6` / `7.22e-6` |
| `4` | `mps.act.l0.ev` / `l1.ev` | `3,075.3 us` | `510.3 us` | **`6.026x`** (`5.965–6.569x`) | `6.086x` | `130.7 GB/s` | `5.49e-6` / `6.74e-6` |
| `8` | `mps.act.l1.ev` / `l0.ev` | `5,497.3 us` | `742.7 us` | **`7.402x`** (`7.295–7.531x`) | `7.382x` | `172.0 GB/s` | `7.05e-6` / `6.57e-6` |
| `16` | `mps.act.l0` / `l1.ev` | `8,309.1 us` | `1,084.6 us` | **`7.661x`** (`7.576–7.902x`) | `7.381x` | `181.2 GB/s` | `6.11e-6` / `5.81e-6` |

*(Isolated single-CB `Qwen3 M=1` wall time includes Metal submit/event overhead and lower isolated GPU duty cycle; composable 48-layer single-CB P15 decode measures **`99.0 us/layer` (`210.9 GB/s`)**, see Section 5.)*

### 3.2 `moe.w4a16.qwen3.prefill` (`E=128, top_k=8, H=2048, I=768, gs=64, affine, SOFTMAX_TOPK+renorm`)

| `M` | Fastest Apple (`base`) | Apple hot | Baremetal hot | Hot speedup (`sweep range`) | Cold speedup | Baremetal `TFLOPS` | Max err (`ours` / `base`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `64` | `mps.act.l0.ev` / `l1.ev` | `13.310 ms` | `2.249 ms` | **`5.918x`** (`5.875–6.044x`) | `5.993x` | `2.16 TF` | `6.36e-6` / `6.19e-6` |
| `256` | `mps.act.ex.ev` | `28.498 ms` | `4.689 ms` | **`6.078x`** (`6.040–6.116x`) | `6.116x` | `4.15 TF` | `1.02e-5` / `9.15e-6` |
| `512` | `mps.act.ex.ev` | `34.342 ms` | `7.497 ms` | **`4.581x`** (`4.565–4.595x`) | `4.600x` | `5.20 TF` | `7.35e-6` / `7.11e-6` |
| `1024` | `mps.act.ex` / `ex.ev` | `40.967 ms` | `12.780 ms` | **`3.206x`** (`3.188–3.228x`) | `3.200x` | `6.09 TF` | `7.41e-6` / `7.26e-6` |

*(Versus `mps.act.l1` at `M=512` (`185.6 ms`) and `M=1024` (`289.4 ms`), baremetal is **`24.8x`** and **`22.6x`** faster respectively.)*

### 3.3 `moe.w4a16.mixtral.decode` (`E=8, top_k=2, H=4096, I=14336, gs=64, affine, TOPK_SOFTMAX`)

| `M` | Fastest Apple (`base`) | Apple hot | Baremetal hot | Hot speedup (`sweep range`) | Cold speedup | Baremetal `GB/s` | Max err (`ours` / `base`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `1` | `mps.act.ex.ev` / `l1` / `l0` | `7,180.2 us` | `830.9 us` | **`8.642x`** (`8.571–8.785x`) | `8.492x` | **`228.7 GB/s`** | `7.86e-5` / `1.27e-4` |
| `4` | `mps.act.l1` / `l1.ev` / `ex.ev` | `17,589.5 us` | `1,929.9 us` | **`9.114x`** (`9.099–9.273x`) | `9.049x` | **`246.2 GB/s`** | `1.29e-4` / `1.23e-4` |
| `8` | `mps.act.l0` / `l1` / `ex` | `28,077.1 us` | `3,153.0 us` | **`8.905x`** (`8.773–9.015x`) | `9.026x` | **`241.0 GB/s`** | `1.47e-4` / `1.48e-4` |

### 3.4 `moe.w4a16.mixtral.prefill` (`E=8, top_k=2, H=4096, I=14336, gs=64, affine, TOPK_SOFTMAX`)

| `M` | Fastest Apple (`base`) | Apple hot | Baremetal hot | Hot speedup (`sweep range`) | Cold speedup | Baremetal `TFLOPS` | Max err (`ours` / `base`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `64` | `mps.act.l1/l0/ex` (`.ev`) | `34.413 ms` | `9.548 ms` | **`3.604x`** (`3.590–3.641x`) | `3.602x` | `4.72 TF` | `1.98e-4` / `1.98e-4` |
| `256` | `mps.act.l0.ev` / `l1` / `ex.ev` | `51.821 ms` | `20.728 ms` | **`2.500x`** (`2.183–2.540x`) | `2.503x` | **`8.70 TF`** | `1.53e-4` / `1.23e-4` |
| `512` | `mps.act.ex.ev` / `l1.ev` | `75.620 ms` | `39.404 ms` | **`1.919x`** (`1.726–1.958x`) | `1.921x` | **`9.16 TF`** | `1.37e-4` / `1.39e-4` |

*(Versus single-graph `mps.full.ex` at `M=256` (`119.3 ms`) and `M=512` (`218.9 ms`), baremetal `HETERO` is **`5.76x`** and **`5.55x`** faster respectively.)*

### 3.5 Untouched control (`gpu.w4a16`, `16x4096x4096`, `--reps 12 --sweeps 3`)

| Case | Size | Base | Base hot | Ours hot | Ratio (`sweep range`) | GPU time | Check |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `gpu.w4a16` | `16x4096x4096` | `mpsgraph.L0` | `551.6 us` | `201.5 us` | `2.738x` (`2.717–2.753x`) | `125.2 us` | `pass` |

---

## 4. Whole-machine GPU vs CPU SME2 vs `HETERO` synergy

Measured independently per `(model, M)` after warm calibration (`9`-sample medians):

| Model | `M` | `BM_MOE_GPU` | CPU SME2 only | `BM_MOE_HETERO` | `BM_MOE_AUTO` | `both/sum` | `HETERO / GPU` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Mixtral-8x7B` | `64` | `9.98 ms` (`4.52 TF`) | `91.17 ms` (`0.49 TF`) | **`9.44 ms` (`4.78 TF`)** | `9.46 ms` (`4.77 TF`) | **`0.953`** | **`1.057x`** |
| `Mixtral-8x7B` | `256` | `27.82 ms` (`6.49 TF`) | `67.77 ms` (`2.66 TF`) | **`21.48 ms` (`8.40 TF`)** | `21.45 ms` (`8.41 TF`) | **`0.918`** | **`1.295x`** |
| `Mixtral-8x7B` | `512` | `52.59 ms` (`6.86 TF`) | `108.25 ms` (`3.33 TF`) | **`37.71 ms` (`9.57 TF`)** | `37.70 ms` (`9.57 TF`) | **`0.938`** | **`1.394x`** |
| `Qwen3-30B-A3B` | `256` | **`4.57 ms` (`4.26 TF`)** | `23.54 ms` (`0.83 TF`) | `7.33 ms` (`2.66 TF`) | `4.57 ms` (`4.26 TF`) | `0.522` | `0.623x` |
| `Qwen3-30B-A3B` | `512` | **`7.46 ms` (`5.21 TF`)** | `24.27 ms` (`1.60 TF`) | `17.50 ms` (`2.22 TF`) | `7.47 ms` (`5.21 TF`) | `0.326` | `0.427x` |
| `Qwen3-30B-A3B` | `1024` | **`12.76 ms` (`6.10 TF`)** | `37.58 ms` (`2.07 TF`) | `13.68 ms` (`5.69 TF`) | `12.78 ms` (`6.09 TF`) | `0.696` | `0.933x` |

On coarse-grained `Mixtral-8x7B` (`58.7M` weights per expert projection), simultaneous 20-core Metal GPU + dual CPU SME2 achieves **`0.918–0.953`** of the ideal additive throughput (`both/sum`), reaching **`9.57 TFLOPS`** (`1.394x` standalone GPU) at `M=512`. On fine-grained `Qwen3-30B-A3B` (`1.57M` weights per expert projection, `37x` smaller per SME launch), serial host routing plus many small SME calls outweigh the CPU contribution, so `BM_MOE_AUTO` correctly selects pure `BM_MOE_GPU` (`4.26 / 5.21 / 6.10 TFLOPS`).

---

## 5. Full-model single-CB decode budget and 30-second sustained thermal hold

### 5.1 Full-model composable single-CB decode (`bm_moe_w4a16_encode`, `M=1`)

Encoding all layers of an MoE LLM into one `MTLCommandBuffer` per token (amortizing submit latency across the full layer stack):

| Model | Layers | Active FFN DRAM / tok | Per-layer GPU | Full-stack GPU (`tok/s`) | Full-stack wall (`tok/s`) | Achieved DRAM BW (% of 273 GB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen3-30B-A3B`** | `48` | `1.002 GB` | `99.0 us` | `4.752 ms` (**`210.4 tok/s`**) | `5.010 ms` (**`199.6 tok/s`**) | `210.9 GB/s` (`77.3%`) |
| **`Mixtral-8x7B`** | `32` | `6.080 GB` | `748.9 us` | `23.965 ms` (**`41.7 tok/s`**) | `24.187 ms` (**`41.3 tok/s`**) | **`253.7 GB/s` (`92.9%`)** |

*(MoE FFN budget only; adding GQA attention, norms, and LM head adds ~`1.5–2.5 ms/tok` on `Qwen3-30B-A3B` and ~`3.5–4.5 ms/tok` on `Mixtral-8x7B`, projecting ~`135–155 tok/s` end-to-end on `Qwen3-30B-A3B` and ~`35–36 tok/s` on `Mixtral-8x7B`.)*

### 5.2 30-second sustained `Qwen3-30B-A3B` 48-layer decode thermal hold

Continuous 48-layer single-CB `M=1` decode over `30.00 s` (`5,893` tokens generated), instrumented via `bm_clocks_begin`/`bm_clocks_end`:

| Window | Tokens | Throughput | Sustained DRAM BW |
| --- | ---: | ---: | ---: |
| `0–5 s` (`start`) | `979` | `195.7 tok/s` | `196.2 GB/s` |
| `5–10 s` | `979` | `195.9 tok/s` | `196.4 GB/s` |
| `10–15 s` (`mid`) | `981` | `196.3 tok/s` | `196.8 GB/s` |
| `15–20 s` | `985` | `197.1 tok/s` | `197.5 GB/s` |
| `20–25 s` | `984` | `196.8 tok/s` | `197.2 GB/s` |
| `25–30 s` (`end`) | `985` | `197.1 tok/s` | `197.6 GB/s` |
| **Total (`30.00 s`)** | **`5,893`** | **`196.4 tok/s`** | **`kept = 1.007 (100.7%)`**, GPU **`1577.2 MHz`**, **`21.96 W`** |

Zero thermal throttling: throughput stayed flat at `195.7 -> 196.3 -> 197.1 tok/s` (`kept = 100.7%`) with the GPU pinned at `1577.2 MHz` (`99.95%` of `1578 MHz` P15 peak) at `21.96 W`.

---

## 6. Verification summary

- **Validation and hardware tests (`tests/test_moe.m`)**:
  - `test_moe` (non-hw): descriptor/plan validation, exact byte-size invariants, 64-bit overflow rejection (`BM_ERR_RANGE`), NULL guards.
  - `moe_hw`: both router modes (`SOFTMAX_TOPK` with `renorm in {0,1}` and `TOPK_SOFTMAX`), adversarial equal-logit ties (`E=8` and `E=24`), all 6 `group_size in {32,64,128}` x `has_zeros in {0,1}` (including non-64-multiple `96`), all 15 token regimes `M in {1,2,3,4,5,8,9,16,17,32,33,64,65,128,257}` across small/`Mixtral`/`Qwen3` configs, skewed `0%`/`100%` routing, `out == x` aliasing, `H=2048, I=2048` strict-`float32` canceling-sum test (`+8192 - 8192 + 1`), composable 2-block single-CB `bm_moe_w4a16_encode`, undersized buffer rejection on all 10 weight slots + I/O, `MTLStorageModePrivate` acceptance in `BM_MOE_GPU` and rejection in `BM_MOE_HETERO` across all 12 slots, direct `MPSGraph` parity on `Mixtral`-style and `Qwen3`-style configs, multi-simdgroup `E=128, H=2048, M=256` router determinism, and 4-caller shared-handle concurrent stress.
- **Sanitizers & hygiene**: zero warnings under `-Wall -Wextra -Werror` across Release, Debug, ASan+UBSan, and TSan (`0` data races), `otool -L libbaremetal.dylib` free of Apple compute frameworks, and `tests/check_streaming.sh` reporting `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `test_moe`.
