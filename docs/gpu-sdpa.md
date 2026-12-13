# Fused Metal Scaled Dot-Product Attention (`bm_sdpa`)

`libbaremetal` provides a self-contained, Apple-compute-free Metal engine for scaled dot-product attention (`include/baremetal/sdpa.h`, `src/gpu_sdpa.m`) supporting `FP32`, `FP16`, and `BF16` with strict `float32` accumulation across `Q * K^T`, online softmax statistics, and `P * V`. The library links only `Foundation`, `Metal`, and `IOKit` (verified by `otool -L libbaremetal.dylib`, zero `Accelerate`, `MPS`, `MPSGraph`, or `BNNS` dependencies).

## Public API and Semantics

Contiguous row-major 4D buffers:

- `Q`, `O`: `[batch, heads_q, seq_q, head_dim]`
- `K`, `V`: `[batch, heads_kv, seq_kv, head_dim]` (contiguous) or `[batch, heads_kv, kv_stride, head_dim]` (strided KV cache, reading active prefix `[0, seq_kv)` per head)

Key contracts (`bm_sdpa_desc`, `bm_sdpa_plan_make`, and strided entry points `bm_sdpa_plan_make_strided`, `bm_sdpa_encode_strided`, `bm_sdpa_run_strided`):

- Supported `head_dim`: `64` and `128`.
- Supported dtypes: `BM_SDPA_F32`, `BM_SDPA_F16`, `BM_SDPA_BF16`.
- Grouped-Query Attention (GQA): any positive integer ratio `heads_q / heads_kv` (`heads_q % heads_kv == 0`).
- Zero-copy strided KV caches: passing `kv_stride = 0` uses contiguous `seq_kv`; passing `kv_stride >= seq_kv` (up to `INT32_MAX`, with overflow-checked `plan.kv_bytes`) strides `K` and `V` head offsets directly across `kv_stride` (`[batch, heads_kv, max_seq_len, head_dim]`) while keeping all bounds and causal checks on `seq_kv`. `bm_sdpa_desc` and `bm_sdpa_plan` struct layouts are unchanged, and `kv_stride` only enters head base-pointer setup outside the inner attention loops (zero extra inner-loop instructions).
- Causal alignment (`causal != 0`): bottom-right KV-cache alignment where query position `i` attends to key indices `j <= i + (seq_kv - seq_q)` (requires `seq_kv >= seq_q`). For square prefill (`seq_q == seq_kv`) this reduces to `j <= i`; for single-token decode (`seq_q == 1`) query `0` attends to all `0 .. seq_kv - 1`.
- Zero allocation and zero compilation on timed calls: `bm_sdpa_prepare` pre-compiles and caches Metal compute pipelines and private split-KV scratch storage inside `bm_sdpa_engine`.
- Strict argument validation: `BM_ERR_ARG` on `NULL` handles, zero dimensions, non-divisible GQA head counts, unsupported `head_dim` or `dtype`, non-finite or non-positive `scale`, `causal && seq_q > seq_kv`, invalid `kv_stride` (`0 < kv_stride < seq_kv` or `kv_stride > INT32_MAX`), byte-size multiplication overflow, or undersized `MTLBuffer` lengths.

## Apple macOS 27.2 `MPSGraph` Baseline Characterization

Probing Apple's `MPSGraph scaledDotProductAttention` on Apple M4 Pro (20-core G16 GPU, 273 GB/s DRAM, macOS 27.2) established the baseline raced by `bm vs`:

1. **100% GPU execution**: `GPUEndTime - GPUStartTime` accounts for 94–99% of wall latency on prefill shapes; no ANE offload occurs.
2. **`MPSGraphSDPADescriptor` (`@available(macOS 27.0, *)`)**: Setting `isCausal = YES` halves causal execution time compared to an explicit additive `maskTensor` (`20.2 ms` vs `39.5 ms` at `32x4096x128`) and uses bottom-right KV-cache alignment when `seq_q < seq_kv`.
3. **Native 4D GQA vs 5D / broadcast**: macOS 27.2 accepts 4D GQA tensors directly (`[B, Hq, Nq, D]` with `[B, Hkv, Nkv, D]`), alongside 5D reshaped (`[B, Hkv, G, N, D]`) and explicit broadcast forms. Performance across `MPSGraphOptimizationLevel1`, `Level0`, compiled `MPSGraphExecutable`, 4D/5D/broadcast, and `MTLSharedEvent` spin-wait (`mps.ev`) varies by shape, so `bm vs` trials all valid official candidates and selects the fastest per `(case, size)` before alternating timed blocks.

## Kernel Architecture and Hardware Shootout (M4 Pro G16)

### 1. Transpose-Free Prefill FlashAttention (`sdpa_prefill_st`, FP16 / BF16)

Initial tile shootouts on M4 Pro G16 (`32x4096x128`, non-causal FP16) isolated four architectural levers:

| Design Iteration | Key Change | GPU Time (`32x4096x128`) | Throughput |
|---|---|---:|---:|
| Baseline 2D grid, direct loads | 2D `(q_blocks, hq)` grid (L2 thrash across 32 heads) | 64.96 ms | 4.23 TFLOPS |
| 1D head-major grid | Keep each head's KV working set hot in L2 | 43.84 ms | 6.27 TFLOPS |
| Split fast/tail loop + `#pragma unroll` | Eliminate branch inside hot loop preventing matrix unroll | 41.21 ms | 6.67 TFLOPS |
| Lazy-`m` online softmax + FMA `exp2` | Skip `O_acc` rescale unless `tmax > m_old + 6 / scale_log2` | 40.25 ms | 6.83 TFLOPS |
| `nsg=8`, `Br=64`, `Bc=32`, separate `smem_k/v` | `<= 64` 32-bit regs/thread occupancy sweet spot | 39.93 ms | 6.88 TFLOPS |
| **`S^T = K * Q^T` (transpose-free hot loop)** | **Load `Q^T` once; zero `transpose=true` in inner `K/V` loop** | **38.64 ms** | **7.11 TFLOPS** |
| Apple `MPSGraph` fastest (`mps.ev`) | macOS 27.2 `MPSGraph` GPU baseline | 39.27 ms | 7.00 TFLOPS |

Four-phase hardware profiling of the `39.93 ms` kernel broke down the hot loop as: `P * V` `17.22 ms` (`7.98 TF`), `Q * K^T` `19.24 ms` (`7.14 TF`), `smem` loads + barriers `2.30 ms`, and softmax `1.35 ms`. The entire `+2.0 ms` gap between `Q * K^T` and `P * V` came from `simdgroup_load(..., transpose=true)` on `smem_k`. Transposing `Q` once into registers before the `k0` loop (`S^T = K * Q^T`) removes every `transpose=true` load from the hot loop, saves `1.3–1.5 ms`, and raises sustained FP16/BF16 throughput to **7.11 TFLOPS** (`38.64 ms`).

Important G16 constraints observed during tuning:

- **64-register occupancy cliff**: Keeping live registers at or below 64 per thread is critical; adding just 8 live temporary floats across the rescale branch pushed register count over the boundary and dropped `32x4096x128` GQA from `19.83 ms` to `21.29 ms`. Rescaling `o_acc` via an 8x8 diagonal matrix in `my_s` before writing `my_p` keeps register pressure flat without extra threadgroup memory.
- **Grid scheduling**: Non-causal uses 1D head-major order (`grid_mode = 0`); causal dispatches longest query blocks first (`qb` reversed), using `qb`-major (`grid_mode = 1`) for short sequences (`seq_q <= 512`) and 4-head tiles (`grid_mode = 2`) for larger sequences to balance L2 locality against wave-tail skew.
- **`head_dim = 64`**: Uses `nsg = 4, tm = 1` (`Br = 32`, `grid_mode = 1`) for short causal (`seq_q <= 512`, `99.8 us` GPU vs Apple `102.8 us`) and `nsg = 4, tm = 2` (`Br = 64`) for larger and non-causal shapes (`6.75–6.98 TFLOPS`).

### 2. D-Split Register-Q Prefill (`sdpa_prefill_f32`, FP32)

For `BM_SDPA_F32`, splitting `head_dim` across `FA_SGD` simdgroups (`FA_SGM = 2, FA_SGD = 4, FA_TM = 2, Br = 32, Bc = 32` for `D = 128`; `FA_SGD = 2` for `D = 64`) keeps `Q` and `O_acc` in registers (`TD_SG = 4` tiles per simdgroup) while placing score reduction, `P`, and diagonal rescale matrices in completely disjoint threadgroup buffers (`24.2 KiB` at `D = 128`, `15.0 KiB` at `D = 64`). This sustains **5.13–5.32 TFLOPS** through `N = 4096`, where Apple's `MPSGraph` FP32 drops to `4.05–4.13 TFLOPS`.

### 3. Split-KV FlashDecoding (`sdpa_decode_part` + `sdpa_decode_combine`)

For `seq_q == 1` (and small `seq_q <= 8` with `seq_kv >= 256` and `batch * heads_q <= 64`), prefill would launch too few threadgroups to saturate 20 GPU cores. `bm_sdpa` switches automatically to two-pass split-KV FlashDecoding:

- `sdpa_decode_part` splits `seq_kv` across up to `64` partitions (targeting ~256 threadgroups) and tiles up to `G_TILE = 4` GQA query heads per threadgroup so each `K`/`V` vector fetch serves 4 query heads simultaneously, reducing KV memory traffic by 4x on 4:1 GQA.
- `sdpa_decode_combine` merges per-split `(part_o, part_m, part_l)` deterministically in log-sum-exp space from a single cached private scratch buffer with 256-byte aligned sub-ranges.
- Achieves **258–299 GB/s** pure GPU throughput on 4:1 GQA FP16/BF16 decode (`Nkv = 4096..16384`).

## Head-to-Head Benchmarks (`bm vs --reps 12 --sweeps 5 --cold`)

All measurements below were run on Apple M4 Pro (20-core GPU, macOS 27.2) with `bm vs --reps 12 --sweeps 5 --cold`. Every case passed exact double-precision CPU verification (`bad=0`, `check=pass`). `ratio = base_ns / ours_ns` (`> 1.0` means `bm_sdpa` is faster).

### Default Suite (`gpu.sdpa.*`)

| Case | Size (`HxNxD`) | Apple Fastest | Base Wall | Ours Wall | **Hot Ratio** | Sweep Range | Cold Ratio | Base GPU | Ours GPU | **GPU Ratio** |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `gpu.sdpa.f16` | `16x512x64` | `mps.ev` | 455.0 us | 406.1 us | **1.120x** | `0.983–1.159` | 0.968x | 450.0 us* | 877.9 us* | 0.513x* |
| `gpu.sdpa.f16` | `32x1024x128` | `mps.ev` | 2,734.0 us | 2,587.9 us | **1.056x** | `1.052–1.063` | **1.051x** | 2,627.7 us | 2,503.5 us | **1.050x** |
| `gpu.sdpa.f16` | `32x2048x128` | `mps.ev` | 10,045.2 us | 9,927.2 us | **1.012x** | `1.009–1.013` | **1.011x** | 9,921.7 us | 9,833.2 us | **1.009x** |
| `gpu.sdpa.f16` | `32x4096x128` | `mps.ev` | 39,406.5 us | 38,769.9 us | **1.016x** | `1.016–1.017` | **1.016x** | 39,275.2 us | 38,651.4 us | **1.016x** |
| `gpu.sdpa.f16` | `32x2049x128` | `mps.ev` | 10,392.4 us | 10,297.5 us | **1.009x** | `1.008–1.011` | **1.009x** | 10,282.8 us | 10,203.2 us | **1.008x** |
| `gpu.sdpa.causal.f16` | `16x512x64` | `mps.ev` | 216.5 us | 175.3 us | **1.235x** | `1.143–1.240` | **1.096x** | 102.8 us | 99.8 us | **1.030x** |
| `gpu.sdpa.causal.f16` | `32x1024x128` | `mps.ev` | 1,517.9 us | 1,565.5 us | 0.970x | `0.965–0.975` | 0.952x | 1,393.5 us | 1,463.1 us | 0.952x |
| `gpu.sdpa.causal.f16` | `32x2048x128` | `mps.ev` | 5,339.9 us | 5,427.4 us | 0.984x | `0.973–0.989` | 0.983x | 5,211.7 us | 5,305.7 us | 0.982x |
| `gpu.sdpa.causal.f16` | `32x4096x128` | `mps.ev` | 20,347.3 us | 20,083.9 us | **1.013x** | `1.012–1.014` | **1.014x** | 20,212.8 us | 19,970.3 us | **1.012x** |
| `gpu.sdpa.causal.f16` | `32x2049x128` | `mps.ev` | 5,517.1 us | 5,708.0 us | 0.967x | `0.963–0.970` | 0.963x | 5,390.5 us | 5,627.7 us | 0.958x |
| `gpu.sdpa.gqa.f16` | `32x1024x128` | `mps.ev` | 1,501.8 us | 1,548.8 us | 0.970x | `0.936–0.979` | 0.960x | 1,386.0 us | 1,459.5 us | 0.950x |
| `gpu.sdpa.gqa.f16` | `32x2048x128` | `mps.ev` | 5,307.1 us | 5,380.9 us | 0.986x | `0.980–0.994` | 0.982x | 5,189.8 us | 5,267.8 us | 0.985x |
| `gpu.sdpa.gqa.f16` | `32x4096x128` | `mps.ev` | 20,242.0 us | 19,918.1 us | **1.016x** | `1.015–1.018` | **1.017x** | 20,107.1 us | 19,808.8 us | **1.015x** |
| `gpu.sdpa.decode.f16` | `32x1024x128` | `mps.ev` | 112.9 us | 101.6 us | **1.112x** | `1.051–1.167` | **1.153x** | 26.8 us | 27.4 us | 0.976x |
| `gpu.sdpa.decode.f16` | `32x4096x128` | `mps.ev` | 154.2 us | 138.4 us | **1.114x** | `1.052–1.134` | **1.125x** | 69.0 us | 67.0 us | **1.030x** |
| `gpu.sdpa.decode.f16` | `32x8192x128` | `mps.ev` | 323.1 us | 241.5 us | **1.338x** | `0.916–1.388` | **1.221x** | 151.1 us | 147.0 us | **1.028x** |
| `gpu.sdpa.decode.f16` | `32x16384x128` | `mps.ev` | 525.1 us | 365.3 us | **1.437x** | `1.362–1.460` | **1.414x** | 378.2 us | 276.1 us | **1.370x** |

\* Note on `16x512x64` GPU timestamps: the short 15 ms pre-trial captured `ours_gpu` while the GPU was still ramping from idle P-state; at steady high clock (isolated 25 ms warmup), `16x512x64` non-causal GPU time is `192.3 us` (`5.59 TFLOPS`), and settled alternating `bm vs` blocks win `1.120x` hot wall time.

### Additional `D = 64` and `D = 128` Shapes (`--reps 12 --sweeps 5 --cold`)

| Case | Size (`HxNxD`) | Base Wall | Ours Wall | **Hot Ratio** | Cold Ratio | Base GPU | Ours GPU | **GPU Ratio** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gpu.sdpa.f16` | `16x256x64` | 370.9 us | 366.4 us | **1.012x** | 0.953x | 55.4 us | 62.5 us | 0.887x |
| `gpu.sdpa.f16` | `16x1000x64` | 767.9 us | 750.7 us | **1.023x** | **1.022x** | 1,005.6 us | 796.1 us | **1.263x** |
| `gpu.sdpa.f16` | `16x2048x64` | 2,751.5 us | 2,625.7 us | **1.048x** | **1.039x** | 2,631.0 us | 2,540.3 us | **1.036x** |
| `gpu.sdpa.f16` | `32x256x128` | 294.9 us | 265.0 us | **1.113x** | **1.029x** | 179.6 us | 186.7 us | 0.962x |
| `gpu.sdpa.f16` | `32x512x128` | 799.6 us | 731.2 us | **1.094x** | **1.050x** | 675.1 us | 646.0 us | **1.045x** |
| `gpu.sdpa.f16` | `32x1000x128` | 2,742.3 us | 2,604.8 us | **1.053x** | **1.044x** | 2,618.4 us | 2,514.9 us | **1.041x** |
| `gpu.sdpa.causal.f16` | `16x256x64` | 129.4 us | 114.3 us | **1.133x** | **1.178x** | 45.3 us | 35.9 us | **1.261x** |
| `gpu.sdpa.causal.f16` | `16x1000x64` | 467.8 us | 491.5 us | 0.952x | 0.914x | 350.9 us | 398.4 us | 0.881x |
| `gpu.sdpa.causal.f16` | `16x2048x64` | 1,495.9 us | 1,525.8 us | 0.980x | 0.966x | 1,374.4 us | 1,433.2 us | 0.959x |
| `gpu.sdpa.causal.f16` | `32x256x128` | 249.8 us | 212.0 us | **1.178x** | **1.060x** | 132.3 us | 130.4 us | **1.015x** |
| `gpu.sdpa.causal.f16` | `32x512x128` | 507.4 us | 471.7 us | **1.076x** | **1.025x** | 383.6 us | 384.9 us | 0.997x |
| `gpu.sdpa.causal.f16` | `32x1000x128` | 1,484.0 us | 1,554.2 us | 0.955x | 0.938x | 1,359.5 us | 1,465.2 us | 0.928x |
| `gpu.sdpa.decode.f16` | `32x512x128` | 150.5 us | 149.8 us | **1.005x** | **1.060x** | 37.8 us | 29.1 us | **1.301x** |
| `gpu.sdpa.decode.f16` | `32x4096x64` | 496.9 us | 344.0 us | **1.444x** | **1.384x** | 126.9 us | 69.0 us | **1.839x** |

### Honest Analysis of Wins and Losses

- **Non-causal prefill (`gpu.sdpa.f16`)**: `11 / 11` hot wins (`1.009x–1.120x`) across every tested `N = 256..4096` on both `D = 64` and `D = 128`, reaching **7.11 TFLOPS** vs Apple's `7.00 TFLOPS`.
- **Split-KV decode (`gpu.sdpa.decode.f16`)**: `6 / 6` hot and cold wins (`1.005x–1.444x` wall, up to `1.839x` GPU at `32x4096x64` and `1.370x` GPU at `32x16384x128`).
- **Causal & GQA prefill**: Wins at short sequences (`N <= 512`: `1.076x–1.235x`) and long sequences (`N = 4096`: `1.013x` causal, `1.016x` GQA at `6.93 TFLOPS`), while trailing by `1.4%–4.8%` at intermediate `N = 1000..2049`. Because our `Br = 64` tile spans two `Bc = 32` diagonal key blocks, the upper half of the second diagonal block does masked work for `sg_id = 0..3`, and `N = 2049` adds one extra `Br = 64` block per head; at `N = 4096`, the `S^T = K * Q^T` interior speedup outweighs the fixed diagonal fraction.

## 20-Shape Seeded Random Survey (`random.Random(66)`, FP16)

Twenty shapes drawn from `random.Random(66)` (`Hq in {4,8,16,32}`, GQA ratios `{1,2,4}`, `D in {64,128}`, causal/non-causal, `N in [64, 4096]` for 15 prefill shapes plus 5 decode shapes `Nq = 1, Nkv in [256, 16384]`), racing `bm_sdpa` against Apple's fastest `MPSGraph` candidate (`l1`, `l0`, `ex`, `5d`, `bc`, plus `.ev` spin-wait):

| # | Shape (`mode Hq/Hkv x N x D`) | Apple Fastest | Base Wall | Ours Wall | **Wall Ratio** | Base GPU | Ours GPU | **GPU Ratio** | Ours / Base TF | Max Diff |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | `nc 4/2x3287x128` | `ex.ev` | 3,633.6 us | 3,496.3 us | **1.039x** | 3,524.8 us | 3,413.9 us | **1.032x** | 6.48 / 6.28 | `3.1e-05` |
| 2 | `nc 32/16x3112x128` | `l1.ev` | 23,292.2 us | 22,877.2 us | **1.018x** | 23,169.3 us | 22,772.6 us | **1.017x** | 6.97 / 6.85 | `3.1e-05` |
| 3 | `nc 32/32x3820x128` | `l0.ev` | 35,054.7 us | 34,029.6 us | **1.030x** | 34,849.7 us | 33,899.5 us | **1.028x** | 7.05 / 6.86 | `3.1e-05` |
| 4 | `nc 4/1x1732x128` | `ex.ev` | 1,144.0 us | 1,112.0 us | **1.029x** | 1,027.5 us | 1,024.2 us | **1.003x** | 6.00 / 5.98 | `6.1e-05` |
| 5 | `nc 32/8x3516x64` | `ex.ev` | 14,891.4 us | 14,606.0 us | **1.020x** | 14,766.6 us | 14,502.7 us | **1.018x** | 6.98 / 6.86 | `3.1e-05` |
| 6 | `nc 32/32x3670x128` | `ex.ev` | 32,036.5 us | 31,571.4 us | **1.015x** | 31,905.6 us | 31,446.5 us | **1.015x** | 7.02 / 6.92 | `3.1e-05` |
| 7 | `ca 4/1x4066x64` | `bc.ev` | 1,537.2 us | 1,406.3 us | **1.093x** | 1,410.6 us | 1,309.6 us | **1.077x** | 6.46 / 6.00 | `4.9e-04` |
| 8 | `ca 8/2x3954x128` | `5d.ev` | 5,254.6 us | 4,812.2 us | **1.092x** | 5,106.0 us | 4,716.9 us | **1.082x** | 6.79 / 6.27 | `4.9e-04` |
| 9 | `nc 16/16x880x128` | `l0.ev` | 1,126.3 us | 1,104.5 us | **1.020x** | 1,021.0 us | 1,036.7 us | 0.985x | 6.12 / 6.21 | `6.1e-05` |
| 10 | `ca 16/4x381x128` | `ex.ev` | 274.0 us | 212.1 us | **1.292x** | 149.1 us | 130.2 us | **1.145x** | 4.57 / 3.99 | `4.9e-04` |
| 11 | `ca 16/16x134x128` | `ex.ev` | 153.8 us | 144.2 us | **1.067x** | 40.5 us | 43.8 us | 0.925x | 1.68 / 1.82 | `4.9e-04` |
| 12 | `ca 4/2x295x128` | `5d.ev` | 170.5 us | 120.4 us | **1.416x** | 63.6 us | 55.0 us | **1.156x** | 1.62 / 1.40 | `4.9e-04` |
| 13 | `ca 32/8x1357x64` | `l0.ev` | 1,351.9 us | 1,426.5 us | 0.948x | 1,232.4 us | 1,352.9 us | 0.911x | 5.58 / 6.12 | `4.9e-04` |
| 14 | `nc 32/16x817x128` | `bc.ev` | 1,870.8 us | 1,753.6 us | **1.067x** | 1,745.8 us | 1,668.2 us | **1.047x** | 6.56 / 6.26 | `6.1e-05` |
| 15 | `nc 4/2x1222x128` | `ex.ev` | 650.2 us | 609.9 us | **1.066x** | 533.8 us | 504.8 us | **1.057x** | 6.06 / 5.73 | `6.1e-05` |
| 16 | `dec 32/16x5818x128` | `5d.ev` | 322.2 us | 274.1 us | **1.176x** | 199.4 us | 196.8 us | **1.013x** | 0.48 / 0.48 | `1.5e-05` |
| 17 | `dec 4/1x12372x64` | `bc.ev` | 188.1 us | 137.6 us | **1.367x** | 62.3 us | 60.4 us | **1.031x** | 0.21 / 0.20 | `1.9e-06` |
| 18 | `dec 16/8x5881x64` | `ex.ev` | 190.8 us | 138.0 us | **1.382x** | 82.2 us | 69.2 us | **1.189x** | 0.35 / 0.29 | `3.8e-06` |
| 19 | `dec 4/2x536x64` | `ex.ev` | 110.9 us | 95.0 us | **1.167x** | 21.1 us | 17.1 us | **1.234x** | 0.03 / 0.03 | `1.9e-06` |
| 20 | `dec 32/32x13042x64` | `ex.ev` | 537.2 us | 503.8 us | **1.066x** | 424.2 us | 425.3 us | 0.998x | 0.25 / 0.25 | `1.9e-06` |

- **Wall-time summary**: **19 / 20 wins (95%)**, geomean **1.111x**, median **1.067x**, min `0.948x` (`#13 ca 32/8x1357x64`), max **1.416x** (`#12 ca 4/2x295x128`).
- **Pure GPU summary**: **16 / 20 wins (80%)**, geomean **1.045x**, median **1.030x**, min `0.911x`, max **1.234x**.

## BF16 and FP32 Head-to-Head (`32x2048x128` and `32x4096x128`)

| Dtype & Shape | Apple Fastest | Base Wall | Ours Wall | **Wall Ratio** | Base GPU | Ours GPU | **GPU Ratio** | Ours / Base TF | Max Diff |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `BF16 nc 32x2048x128` | `ex.ev` | 10,039.6 us | 9,929.5 us | **1.011x** | 9,909.1 us | 9,835.9 us | **1.007x** | 6.99 / 6.93 | `2.4e-04` |
| `BF16 ca 32x2048x128` | `ex.ev` | 5,327.1 us | 5,405.0 us | 0.986x | 5,220.5 us | 5,291.6 us | 0.987x | 6.49 / 6.58 | `3.9e-03` |
| `BF16 nc 32x4096x128` | `ex.ev` | 39,345.3 us | 38,786.0 us | **1.014x** | 39,212.7 us | 38,656.8 us | **1.014x** | 7.11 / 7.01 | `2.4e-04` |
| `BF16 ca 32x4096x128` | `l0.ev` | 20,353.3 us | 20,088.0 us | **1.013x** | 20,245.1 us | 19,981.6 us | **1.013x** | 6.88 / 6.79 | `3.9e-03` |
| `FP32 nc 32x2048x128` | `l0.ev` | 13,137.7 us | 13,235.1 us | 0.993x | 12,948.5 us | 13,122.4 us | 0.987x | 5.24 / 5.31 | `2.0e-07` |
| `FP32 ca 32x2048x128` | `l1.ev` | 7,970.4 us | 7,137.6 us | **1.117x** | 7,780.7 us | 7,035.6 us | **1.106x** | 4.88 / 4.42 | `2.1e-07` |
| `FP32 nc 32x4096x128` | `l0` | 68,075.5 us | 51,808.2 us | **1.314x** | 67,836.9 us | 51,716.9 us | **1.312x** | 5.32 / 4.05 | `2.1e-07` |
| `FP32 ca 32x4096x128` | `l1` | 33,838.0 us | 26,946.6 us | **1.256x** | 33,265.9 us | 26,805.8 us | **1.241x** | 5.13 / 4.13 | `2.1e-07` |

## Verification

- `test_sdpa`: non-hardware descriptor validation, strided `kv_stride` validation (`0`, `seq_kv`, `> seq_kv`, `< seq_kv`, overflow), and prefill/split-KV planner invariants.
- `sdpa_hw`: double-precision CPU reference parity across `FP32`, `FP16`, and `BF16`, `D = 64` and `128`, ragged sequence lengths `1..2049`, KV-cache prefix alignment (`seq_q < seq_kv`), strided KV caches with `NaN`-poisoned trailing slots `[seq_kv, kv_stride)` across prefill and split-KV decode (proving zero reads past `seq_kv` and untouched sentinels), GQA ratios `1..8`, `batch = 1..3`, large-logit (`-30` to `+40`) online-softmax rescaling stress, all-zero and all-negative inputs, causal row-0 identity check, undersized `MTLBuffer` rejection, and direct `MPSGraph` cross-checks.
- `bm vs --corrupt ours` and `--corrupt base`: inject a `NaN` into element `0` of the targeted output buffer before verification and exit `1` on all four `gpu.sdpa.*` cases.
