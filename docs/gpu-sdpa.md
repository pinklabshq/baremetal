# Fused Metal Scaled Dot-Product Attention (`bm_sdpa`)

`libbaremetal` provides a self-contained, Apple-compute-free Metal engine for scaled dot-product attention (`include/baremetal/sdpa.h`, `src/gpu_sdpa.m`) supporting contiguous prefill, causal/GQA prefill, split-KV FlashDecoding, vLLM-style PagedAttention (`bm_sdpa_paged_*`), and fused register/matrix-dequantized `Int8` and `Q4` paged KV-cache FlashDecoding up to 128K context. All `Q * K^T` dot products, online softmax statistics, `P * V` accumulations, and split-KV log-sum-exp combines accumulate strictly in `float32`. The library links only `Foundation`, `Metal`, and `IOKit` (verified by `otool -L libbaremetal.dylib`, zero `Accelerate`, `MPS`, `MPSGraph`, or `BNNS` dependencies).

## Public API and Semantics

### Contiguous and Strided Attention (`bm_sdpa_*`)

Contiguous row-major 4D buffers:

- `Q`, `O`: `[batch, heads_q, seq_q, head_dim]`
- `K`, `V`: `[batch, heads_kv, seq_kv, head_dim]` (contiguous) or `[batch, heads_kv, kv_stride, head_dim]` (strided KV cache, reading active prefix `[0, seq_kv)` per head)

Key contracts (`bm_sdpa_desc`, `bm_sdpa_plan_make`, and strided entry points `bm_sdpa_plan_make_strided`, `bm_sdpa_encode_strided`, `bm_sdpa_run_strided`):

- Supported `head_dim`: `64` and `128`.
- Supported dtypes: `BM_SDPA_F32`, `BM_SDPA_F16`, `BM_SDPA_BF16`.
- Grouped-Query Attention (GQA): any positive integer ratio `heads_q / heads_kv` (`heads_q % heads_kv == 0`).
- Zero-copy strided KV caches: passing `kv_stride = 0` uses contiguous `seq_kv`; passing `kv_stride >= seq_kv` (up to `INT32_MAX`, with overflow-checked `plan.kv_bytes`) strides `K` and `V` head offsets directly across `kv_stride` (`[batch, heads_kv, max_seq_len, head_dim]`) while keeping all bounds and causal checks on `seq_kv`.
- Causal alignment (`causal != 0`): bottom-right KV-cache alignment where query position `i` attends to key indices `j <= i + (seq_kv - seq_q)` (requires `seq_kv >= seq_q`). For square prefill (`seq_q == seq_kv`) this reduces to `j <= i`; for single-token decode (`seq_q == 1`) query `0` attends to all `0 .. seq_kv - 1`.
- Zero allocation and zero compilation on timed calls: `bm_sdpa_prepare` pre-compiles and caches Metal compute pipelines and private split-KV scratch storage inside `bm_sdpa_engine`.
- Strict argument validation: `BM_ERR_ARG` on `NULL` handles, zero dimensions, non-divisible GQA head counts, unsupported `head_dim` or `dtype`, non-finite or non-positive `scale`, `causal && seq_q > seq_kv`, invalid `kv_stride`, byte-size multiplication overflow, or undersized `MTLBuffer` lengths.

### PagedAttention and Quantized KV-Cache FlashDecoding (`bm_sdpa_paged_*`)

Zero-copy split-KV FlashDecoding directly over physical KV pages without any gather or dequantization copy (`bm_sdpa_paged_desc`, `bm_sdpa_paged_plan`, `bm_sdpa_paged_buffers`, `bm_sdpa_paged_plan_make`, `bm_sdpa_paged_prepare`, `bm_sdpa_paged_encode`, `bm_sdpa_paged_run`):

- `Q`, `O`: `[batch, heads_q, seq_q, head_dim]` with `seq_q` in `1..16` (single-token decode and speculative/tree decode).
- `block_tables`: `uint32_t [batch, max_blocks_per_seq]` mapping each logical block index to a physical block index in `[0, num_blocks)`. `block_size` is `16` or `32`; `max_blocks_per_seq >= ceil(max_seq_kv / block_size)`.
- `seq_lens`: `uint32_t [batch]` giving independent active context lengths per sequence for heterogeneous continuous batching.
- Three KV page formats (`bm_sdpa_kv_format`), all compiled under `MTLMathModeSafe` with strict `float32` accumulation:
  - **`BM_SDPA_KV_NATIVE`** (`FP32`, `FP16`, `BF16`): `[num_blocks, heads_kv, block_size, head_dim]` matching `desc.dtype` (`group_size == 0`, `has_zeros == 0`).
  - **`BM_SDPA_KV_I8`** (`FP16`, `BF16` Q/O; `group_size` in `{32, 64, head_dim}`):
    - `has_zeros == 0` (symmetric signed `int8_t`): `k_cache`/`v_cache` `[num_blocks, heads_kv, block_size, head_dim]` + `FP16` `k_scales`/`v_scales` `[num_blocks, heads_kv, block_size, ng]`, `k_zeros`/`v_zeros` may be `NULL`. Dequantization: `(half)(scale * (half)(int8_t)q)` — bit-exact to Apple `MPSGraph dequantizeTensor:scaleTensor:dataType:` (`MPSDataTypeInt8 -> Float16`).
    - `has_zeros != 0` (affine `uint8_t`): same data/scale shapes + `uint8_t` `k_zeros`/`v_zeros` `[num_blocks, heads_kv, block_size, ng]`. Dequantization: `(half)(scale * (half)((int)q - (int)zp))` — bit-exact to Apple `MPSGraph dequantizeTensor:scaleTensor:zeroPointTensor:dataType:` (`MPSDataTypeUInt8 -> Float16`).
  - **`BM_SDPA_KV_Q4`** (`FP16`, `BF16` Q/O; `group_size` in `{32, 64, head_dim}`):
    - Packed `uint4` (`low nibble = even element`, `high nibble = odd element`): `k_cache`/`v_cache` `[num_blocks, heads_kv, block_size, head_dim / 2]` + `FP16` `k_scales`/`v_scales` `[num_blocks, heads_kv, block_size, ng]`.
    - When `has_zeros != 0`, `k_zeros`/`v_zeros` pack `uint4` zero-points linearly (`ceil(num_blocks * heads_kv * block_size * ng / 2)` bytes); when `has_zeros == 0`, `zp = 0` and `k_zeros`/`v_zeros` may be `NULL`. Dequantization: `(half)(scale * (half)(q - zp))` — bit-exact to Apple `MPSGraph dequantizeTensor` (`MPSDataTypeUInt4 -> Float16`).
- Host helpers: `bm_sdpa_quantize_kv_i8`, `bm_sdpa_dequantize_kv_i8`, `bm_sdpa_quantize_kv_q4`, `bm_sdpa_dequantize_kv_q4` pack and unpack IEEE binary16 paged KV caches with exact `MPSGraph` parity.
- **GPU bounds & poison safety**: every kernel clamps `sl = min(seq_lens[b], max_seq_kv)`, skips out-of-range physical page entries (`pb >= num_blocks`), produces exact zeros for `seq_lens[b] == 0` or causal rows with no visible keys (`seq_lens[b] < seq_q`), and never reads unreferenced physical pages or trailing slots `[seq_len, block_end)`.
- **Thread safety**: `bm_sdpa_engine` serializes pipeline cache lookups, scratch growth, command buffer encoding, and shared-event signal sequencing under an internal `pthread_mutex_t` while executing GPU waits outside the lock, allowing concurrent callers to share one engine handle with zero data races.

## Apple macOS 27.2 `MPSGraph` Baseline Characterization

Probing Apple's `MPSGraph` on Apple M4 Pro (20-core G16 GPU, 273 GB/s DRAM, macOS 27.2) established the baselines raced by `bm vs`:

1. **Contiguous SDPA**: `100%` GPU execution; `MPSGraphSDPADescriptor` (`@available(macOS 27.0, *)`) with `isCausal = YES` halves causal execution time vs an explicit additive mask (`20.3 ms` vs `39.5 ms` at `32x4096x128`) and uses bottom-right KV-cache alignment. `bm vs` trials `Level1`, `Level0`, compiled `MPSGraphExecutable`, 4D/5D/broadcast GQA, and `MTLSharedEvent` spin-wait (`.ev`) per shape.
2. **Paged & Quantized KV-Cache Attention**: `MPSGraph` has no native paged or fused quantized KV SDPA primitive, so exact Apple baselines must compose `gather` / `gatherND` (and `dequantizeTensor` for `I8`/`Q4`) with `scaledDotProductAttention`:
   - `MPSGraph dequantizeTensor` on macOS 27.2 matches `(half)(scale * (half)(q - zp))` bit-for-bit across `Int8`, `UInt8`, and `UInt4` (`0` mismatches across all 6 modes).
   - `gatherND` (`gnd`) outperforms 2D flattened `gather` (`g2d`) at long contexts (`S >= 16384`, `19.4 ms` vs `27.3 ms` at 128K FP16), while `g2d` can win at short `S <= 4096`.
   - For `UInt8`, `dequantizeTensor -> gatherND` (`dqnd`) beats `gather -> dequantizeTensor` (`gdq`) by `3.4x–4.6x` at long contexts (`36.1 ms` vs `122.8 ms` at 128K).
   - For `UInt4`, `mps.gather` rejects `MPSDataTypeUInt4` directly, and `dequantizeTensor(UInt4) -> gather` (`dq4`) beats `gather(UInt8) + nibble unpack` by `7x–8x` (`26.4 ms` at 128K).
   - `bm vs` races all valid exact Apple formulations (`g2d`/`gnd`/`dqg`/`dqnd`/`gdq`/`dq4`/`dq4nd` across `L1`, `L0`, compiled `MPSGraphExecutable` with explicit `feedTensors` and `targetTensors` mapping, plus symmetric `.ev` spin-wait) and picks the fastest per `(case, size)`.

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
| Apple `MPSGraph` fastest (`mps.ex.ev`) | macOS 27.2 `MPSGraph` GPU baseline | 39.27 ms | 7.00 TFLOPS |

Causal prefill optimization (`#define FA_CAUSAL_SKIP 1` + `FA_GRID_MODE == 3`):

- Because `Br = 64` spans two `Bc = 32` diagonal key blocks, simdgroups `0..3` previously executed masked diagonal blocks where all keys exceeded their causal limit, and trailing partial blocks (`N = 1000`, `2049`) executed dead simdgroups (`sg_q0 >= seq_q`).
- Gating Loop 1 compute on `sg_q0 < p.nq` and Loop 2 compute on `sg_q0 < p.nq && (!p.causal || (int)k0 <= (int)(min(sg_q0 + WM, p.nq) - 1) + causal_shift)` while keeping all threadgroup loads and barriers uniform eliminates dead diagonal MMA work without crossing G16's 64-register occupancy cliff (leaving non-causal `FA_CAUSAL_SKIP == 0` byte-identical).
- Causal grid scheduling uses `grid_mode = 1` (`qb`-major, longest blocks first) for `seq_q <= 1536` (and GQA `seq_q <= 2048`) and 8-head tiles (`grid_mode = 3`) for larger sequences; `D = 64` causal uses `Br = 32` (`nsg = 4, tm = 1`) for `seq_q <= 1536`. This flipped all intermediate `N = 1000..2049` causal and GQA shapes from trailing Apple by `1.4%–4.8%` into decisive wins (`1.020x–1.149x`).

### 2. D-Split Register-Q Prefill (`sdpa_prefill_f32`, FP32)

For `BM_SDPA_F32`, splitting `head_dim` across `FA_SGD` simdgroups (`FA_SGM = 2, FA_SGD = 4, FA_TM = 2, Br = 32, Bc = 32` for `D = 128`; `FA_SGD = 2` for `D = 64`) sustains **5.13–5.32 TFLOPS** through `N = 4096`, where Apple's `MPSGraph` FP32 drops to `4.05–4.13 TFLOPS`.

### 3. Split-KV FlashDecoding (`sdpa_decode_part` + `sdpa_decode_combine`)

For contiguous `seq_q == 1` (and small `seq_q <= 8` with `seq_kv >= 256` and `batch * heads_q <= 64`), two-pass split-KV FlashDecoding tiles up to `G_TILE = 4` GQA heads per threadgroup and splits `seq_kv` across up to `64` partitions, sustaining **258–299 GB/s** pure GPU throughput on 4:1 GQA FP16/BF16 decode.

### 4. PagedAttention and Simdgroup-Matrix Quantized KV FlashDecoding (`sdpa_paged_*`)

Three specialized partial kernels share a deterministic `float32` log-sum-exp combine pass (`sdpa_paged_combine`):

- **`sdpa_paged_native_part` (`FP32` / `FP16` / `BF16`)**: Indirect page-table lookup outside the inner token loop, `G_TILE` up to `4`, 32 threads/token at `D = 128` and 16 threads/token (2 tokens/simdgroup) at `D = 64`, reusing a single `<= 4 KiB` threadgroup reduction buffer across GQA heads. Sustains **252–260 GB/s** pure GPU bandwidth at 128K context (`92–95%` of M4 Pro DRAM peak) across shuffled physical pages.
- **`sdpa_paged_quant_mma_part` (`BM_SDPA_KV_I8` & `BM_SDPA_KV_Q4`, `FP16` Q/O)**: Each simdgroup independently owns physical pages (zero `threadgroup_barrier` inside the main KV loop), reads 16 tokens per chunk via coalesced 16-byte `uint4` loads, dequantizes into per-simdgroup threadgroup memory using exact `MTLMathModeSafe` half arithmetic (`0x64006400u` IEEE binary16 magic-bias nibble unpack for `Q4`), packs up to `8` query rows (`g_tile * q_pack <= 8`, fusing both GQA heads and speculative decode tokens `seq_q = 1..16` into one `Q^T` register tile), and runs `simdgroup_matrix` `float32` `S^T = K * Q^T` and `O += P * V` with `16x` fewer softmax updates than token-at-a-time scalar decode. This beats scalar quantized FlashDecoding by `+24–30%`, delivering **`1.32–1.36 ms`** (`I8`, **`1.62x–1.67x`** faster than FP16) and **`1.17–1.22 ms`** (`Q4`, **`1.81x–1.88x`** faster than FP16) at 128K context.
- **`sdpa_paged_quant_bf16_part` (`BM_SDPA_KV_I8` & `BM_SDPA_KV_Q4`, `BF16` Q/O)**: Preserves full `float32` dynamic range for `bfloat` queries while dequantizing `K`/`V` bit-exact in `half` under `MTLMathModeSafe` and accumulating strictly in `float32`.

## Head-to-Head Benchmarks (`bm vs --reps 12 --sweeps 5 --cold`)

All measurements below were run on Apple M4 Pro (20-core GPU, macOS 27.2) with `bm vs --reps 12 --sweeps 5 --cold`. Every case passed exact double-precision CPU verification (`bad=0`, `check=pass`). `ratio = base_ns / ours_ns` (`> 1.0` means `bm_sdpa` is faster).

### Contiguous Suite (`gpu.sdpa.*`) — 17 / 17 Hot & Cold Wins

| Case | Size (`HxNxD`) | Apple Fastest | Base Wall | Ours Wall | **Hot Ratio** | Sweep Range | Cold Ratio | Base GPU | Ours GPU | **GPU Ratio** |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `gpu.sdpa.f16` | `16x512x64` | `mps.ex.ev` | 444.9 us | 401.2 us | **1.109x** | `0.656–1.136` | **1.141x** | 693.6 us | 483.7 us | **1.434x** |
| `gpu.sdpa.f16` | `32x1024x128` | `mps.ex.ev` | 2,751.5 us | 2,594.8 us | **1.060x** | `1.032–1.060` | **1.052x** | 2,628.1 us | 2,504.3 us | **1.049x** |
| `gpu.sdpa.f16` | `32x2048x128` | `mps.ex.ev` | 10,048.7 us | 9,949.5 us | **1.010x** | `1.009–1.015` | **1.015x** | 9,924.8 us | 9,834.0 us | **1.009x** |
| `gpu.sdpa.f16` | `32x4096x128` | `mps.ex.ev` | 39,412.4 us | 38,775.8 us | **1.016x** | `1.016–1.050` | **1.017x** | 39,276.3 us | 38,652.6 us | **1.016x** |
| `gpu.sdpa.f16` | `32x2049x128` | `mps.l1.ev` | 10,407.3 us | 10,312.2 us | **1.009x** | `1.007–1.031` | **1.009x** | 10,292.0 us | 10,205.0 us | **1.009x** |
| `gpu.sdpa.causal.f16` | `16x512x64` | `mps.d.ex.ev` | 215.9 us | 176.7 us | **1.222x** | `1.081–1.306` | **1.089x** | 102.8 us | 99.7 us | **1.031x** |
| `gpu.sdpa.causal.f16` | `32x1024x128` | `mps.d.l0.ev` | 1,514.5 us | 1,437.5 us | **1.054x** | `1.030–1.058` | **1.040x** | 1,392.5 us | 1,346.3 us | **1.034x** |
| `gpu.sdpa.causal.f16` | `32x2048x128` | `mps.d.l0.ev` | 5,352.3 us | 5,248.3 us | **1.020x** | `1.018–1.027` | **1.016x** | 5,219.1 us | 5,146.2 us | **1.014x** |
| `gpu.sdpa.causal.f16` | `32x4096x128` | `mps.d.l1.ev` | 20,447.4 us | 19,901.6 us | **1.027x** | `1.022–1.041` | **1.025x** | 20,230.4 us | 19,784.9 us | **1.023x** |
| `gpu.sdpa.causal.f16` | `32x2049x128` | `mps.d.ex.ev` | 5,542.8 us | 5,344.8 us | **1.037x** | `1.034–1.045` | **1.036x** | 5,396.3 us | 5,227.2 us | **1.032x** |
| `gpu.sdpa.gqa.f16` | `32x1024x128` | `mps.d.l1.ev` | 1,511.5 us | 1,413.1 us | **1.070x** | `1.042–1.105` | **1.063x** | 1,387.6 us | 1,311.1 us | **1.058x** |
| `gpu.sdpa.gqa.f16` | `32x2048x128` | `mps.d.l1.ev` | 5,324.5 us | 5,108.1 us | **1.042x** | `1.035–1.049` | **1.040x** | 5,177.7 us | 5,007.7 us | **1.034x** |
| `gpu.sdpa.gqa.f16` | `32x4096x128` | `mps.bc.ev` | 20,300.7 us | 19,676.1 us | **1.032x** | `1.030–1.045` | **1.031x** | 20,122.4 us | 19,543.8 us | **1.030x** |
| `gpu.sdpa.decode.f16` | `32x1024x128` | `mps.5d.ev` | 119.3 us | 102.5 us | **1.164x** | `1.069–1.257` | **1.156x** | 23.2 us | 23.9 us | 0.969x |
| `gpu.sdpa.decode.f16` | `32x4096x128` | `mps.ex.ev` | 159.2 us | 139.4 us | **1.142x** | `1.099–1.248` | **1.174x** | 68.4 us | 67.4 us | **1.015x** |
| `gpu.sdpa.decode.f16` | `32x8192x128` | `mps.5d.ev` | 568.9 us | 297.3 us | **1.913x** | `1.116–2.040` | **1.208x** | 150.0 us | 147.0 us | **1.020x** |
| `gpu.sdpa.decode.f16` | `32x16384x128` | `mps.ex.ev` | 536.1 us | 377.0 us | **1.422x** | `1.199–1.704` | **1.409x** | 379.0 us | 276.9 us | **1.369x** |

### Causal Prefill Interleaved A/B (`--reps 12 --sweeps 3`)

| Size (`HxNxD`) | Prior Ours Wall | Prior vs Apple | New Ours Wall | New vs Apple | **Causal Speedup** |
|---|---:|---:|---:|---:|---:|
| `16x1000x64` | 512.8 us | 0.922x | **439.5 us** | **1.149x** | **+16.7%** |
| `16x2048x64` | 1,512.6 us | 0.987x | **1,370.4 us** | **1.073x** | **+10.4%** |
| `32x1000x128` | 1,556.9 us | 0.955x | **1,383.5 us** | **1.070x** | **+12.5%** |
| `32x1024x128` | 1,557.9 us | 0.972x | **1,431.4 us** | **1.042x** | **+8.8%** |
| `32x2048x128` | 5,430.3 us | 0.982x | **5,242.8 us** | **1.016x** | **+3.6%** |
| `32x2049x128` | 5,721.2 us | 0.965x | **5,309.8 us** | **1.037x** | **+7.7%** |
| `32x4096x128` | 20,077.2 us | 1.013x | **19,898.1 us** | **1.022x** | **+0.9%** |

### PagedAttention and Quantized KV-Cache Suite (`gpu.sdpa.paged.*`, `kv8`, `kv4`) — 18 / 18 Hot & Cold Wins

| Case | Size | Apple Fastest | Base Wall | Ours Wall | **Hot Ratio** | Sweep Range | Cold Ratio | Base GPU | Ours GPU | **GPU Ratio** |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `gpu.sdpa.paged.f16` | `32x4096x128` | `gnd.ex.ev` | 542.0 us | 160.3 us | **3.380x** | `3.151–4.708` | **3.589x** | 386.0 us | 69.4 us | **5.564x** |
| `gpu.sdpa.paged.f16` | `32x16384x128` | `gnd.l0.ev` | 1,852.5 us | 355.0 us | **5.218x** | `4.968–5.254` | **5.128x** | 919.7 us | 278.2 us | **3.305x** |
| `gpu.sdpa.paged.f16` | `32x32768x128` | `gnd.l0.ev` | 3,973.3 us | 609.9 us | **6.514x** | `6.486–6.750` | **6.375x** | 2,260.2 us | 529.1 us | **4.272x** |
| `gpu.sdpa.paged.f16` | `32x65536x128` | `gnd.ex.ev` | 9,218.3 us | 1,121.2 us | **8.222x** | `8.175–8.262` | **8.171x** | 5,931.1 us | 1,038.3 us | **5.712x** |
| `gpu.sdpa.paged.f16` | `32x131072x128` | `gnd.ex.ev` | 19,415.2 us | 2,149.8 us | **9.031x** | `8.855–9.243` | **8.972x** | 13,026.0 us | 2,064.1 us | **6.311x** |
| `gpu.sdpa.kv8.f16` | `32x4096x128` | `dqnd.ex.ev` | 1,068.9 us | 141.1 us | **7.575x** | `7.019–8.378` | **8.470x** | 937.5 us | 65.1 us | **14.404x** |
| `gpu.sdpa.kv8.f16` | `32x16384x128` | `dqnd.ex.ev` | 3,983.8 us | 295.5 us | **13.482x** | `13.423–13.614` | **12.828x** | 926.0 us | 217.6 us | **4.255x** |
| `gpu.sdpa.kv8.f16` | `32x32768x128` | `dqnd.ex.ev` | 8,311.5 us | 469.2 us | **17.715x** | `17.454–18.381` | **17.181x** | 2,308.4 us | 389.9 us | **5.921x** |
| `gpu.sdpa.kv8.f16` | `32x65536x128` | `dqnd.l1.ev` | 17,708.1 us | 794.2 us | **22.296x** | `20.940–22.351` | **22.071x** | 6,108.9 us | 714.1 us | **8.554x** |
| `gpu.sdpa.kv8.f16` | `32x131072x128` | `dqnd.ex.ev` | 36,083.2 us | 1,433.7 us | **25.167x** | `23.246–25.224` | **24.990x** | 13,040.1 us | 1,349.6 us | **9.662x** |
| `gpu.sdpa.kv4.f16` | `32x4096x128` | `dq4.l0.ev` | 836.6 us | 176.2 us | **4.748x** | `4.444–4.977` | **5.175x** | 489.9 us | 63.6 us | **7.699x** |
| `gpu.sdpa.kv4.f16` | `32x16384x128` | `dq4.l0.ev` | 2,610.9 us | 275.2 us | **9.488x** | `9.339–10.278` | **9.042x** | 1,192.0 us | 195.5 us | **6.097x** |
| `gpu.sdpa.kv4.f16` | `32x32768x128` | `dq4.l1.ev` | 5,706.2 us | 438.3 us | **13.020x** | `12.509–13.468` | **12.676x** | 2,884.1 us | 358.9 us | **8.036x** |
| `gpu.sdpa.kv4.f16` | `32x65536x128` | `dq4.ex` | 12,851.3 us | 732.3 us | **17.550x** | `17.297–18.332` | **17.142x** | 7,244.2 us | 650.9 us | **11.129x** |
| `gpu.sdpa.kv4.f16` | `32x131072x128` | `dq4.ex` | 26,409.7 us | 1,298.9 us | **20.332x** | `20.078–20.684` | **20.045x** | 15,315.6 us | 1,220.4 us | **12.550x** |
| `gpu.sdpa.paged.batch.f16` | `8x4096x128` | `gnd.l0.ev` | 3,431.5 us | 406.8 us | **8.436x** | `7.355–8.547` | **8.086x** | 1,735.9 us | 325.0 us | **5.341x** |
| `gpu.sdpa.paged.batch.f16` | `16x4096x128` | `gnd.ex.ev` | 6,625.0 us | 671.0 us | **9.873x** | `9.055–9.955` | **9.671x** | 3,353.8 us | 592.4 us | **5.662x** |
| `gpu.sdpa.paged.batch.f16` | `8x8192x128` | `gnd.l1.ev` | 6,682.5 us | 715.0 us | **9.346x** | `8.279–9.515` | **9.180x** | 3,407.4 us | 630.8 us | **5.402x** |

### Standalone 128K Context Timing (`32x131072x128`, GQA `32:8`, Shuffled Pages)

| Format | Block Size | Wall (us) | GPU (us) | Eff. DRAM GB/s | vs Native FP16 | Max Err (vs double) |
|---|---:|---:|---:|---:|---:|---:|
| `BM_SDPA_KV_NATIVE` (`FP16`) | 16 | 2,336.6 | 2,211.5 | 242.8 | 1.00x | `1.60e-06` |
| `BM_SDPA_KV_NATIVE` (`FP16`) | 32 | 2,174.5 | 2,126.4 | **252.5** | 1.04x | `1.48e-06` |
| `BM_SDPA_KV_I8` sym (`gs=64`) | 16 | 1,415.0 | 1,325.2 | 208.9 | **1.67x** | `2.42e-06` |
| `BM_SDPA_KV_I8` aff (`gs=64`) | 16 | 1,451.2 | 1,365.3 | 205.8 | **1.62x** | `2.07e-06` |
| `BM_SDPA_KV_I8` aff (`gs=64`) | 32 | 1,416.4 | 1,322.3 | 212.5 | **1.67x** | `2.70e-06` |
| `BM_SDPA_KV_Q4` sym (`gs=64`) | 16 | 1,291.3 | 1,206.3 | 118.2 | **1.83x** | `2.70e-04` |
| `BM_SDPA_KV_Q4` aff (`gs=64`) | 16 | 1,297.6 | 1,220.3 | 118.6 | **1.81x** | `1.52e-05` |
| `BM_SDPA_KV_Q4` aff (`gs=64`) | 32 | 1,269.5 | 1,174.0 | 123.3 | **1.88x** | `1.51e-05` |

## 20-Shape Seeded Random Paged & Quantized Survey (`random.Random(79)`, FP16)

Twenty shapes drawn from `random.Random(79)` spanning `NATIVE` / `I8` / `Q4`, heterogeneous batches `B in {1, 2, 4, 8}`, speculative causal decode `Nq in {1, 4, 8}`, GQA ratios `{1, 2, 4, 8}`, `D in {64, 128}`, `block_size in {16, 32}`, `group_size in {32, 64, D}`, `has_zeros in {0, 1}`, and ragged `max_seq_kv in [873, 27297]`:

| # | Config (`fmt B Hq/Hkv x Nq/S x D bs gs z`) | Apple Base | Base Wall | Ours Wall | **Wall Ratio** | Base GPU | Ours GPU | **GPU Ratio** | Max Err |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `NAT B4 16/8x1/6440x64 bs16` | `gnd.ex.ev` | 1,516.0 us | 222.4 us | **6.82x** | 1,381.1 us | 149.4 us | **9.25x** | `1.07e-05` |
| 2 | `Q4 B4 8/8x1/2154x128 bs16 g32 z1` | `g2d.ex.ev` | 1,282.0 us | 168.3 us | **7.62x** | 1,071.9 us | 91.1 us | **11.76x** | `2.93e-05` |
| 3 | `Q4 B2 8/1x8/7210x128 bs32 g32 z1` | `g2d.ex.ev` | 1,142.8 us | 376.7 us | **3.03x** | 386.7 us | 300.9 us | **1.28x** | `2.73e-05` |
| 4 | `NAT B2 16/16x1/7906x128 bs32` | `gnd.ex.ev` | 3,292.2 us | 472.8 us | **6.96x** | 1,614.1 us | 396.4 us | **4.07x** | `7.41e-06` |
| 5 | `NAT B4 8/8x1/3805x64 bs16` | `gnd.ex.ev` | 936.0 us | 167.5 us | **5.59x** | 803.0 us | 88.1 us | **9.11x** | `1.46e-05` |
| 6 | `I8 B2 8/2x1/1032x128 bs32 g32 z1` | `gnd.ex.ev` | 875.7 us | 210.2 us | **4.17x** | 744.6 us | 131.2 us | **5.67x** | `1.88e-05` |
| 7 | `NAT B1 16/8x1/17900x128 bs32` | `gnd.ex.ev` | 1,934.7 us | 373.5 us | **5.18x** | 924.1 us | 297.6 us | **3.10x** | `3.79e-06` |
| 8 | `Q4 B1 32/32x4/4529x128 bs16 g128 z0` | `g2d.ex.ev` | 2,801.4 us | 308.5 us | **9.08x** | 1,247.5 us | 221.4 us | **5.64x** | `2.61e-04` |
| 9 | `NAT B1 16/2x1/12557x128 bs16` | `gnd.ex.ev` | 489.5 us | 153.0 us | **3.20x** | 342.1 us | 86.0 us | **3.98x** | `6.05e-06` |
| 10 | `NAT B8 32/16x1/873x64 bs32` | `gnd.ex.ev` | 951.5 us | 147.2 us | **6.47x** | 802.8 us | 64.6 us | **12.42x** | `6.09e-05` |
| 11 | `Q4 B1 16/8x1/27297x128 bs16 g128 z1` | `g2d.ex.ev` | 4,378.8 us | 379.4 us | **11.54x** | 2,133.8 us | 299.7 us | **7.12x** | `1.64e-05` |
| 12 | `Q4 B1 8/4x1/15319x128 bs32 g128 z0` | `g2d.ex.ev` | 1,157.0 us | 192.2 us | **6.02x** | 469.8 us | 113.2 us | **4.15x** | `2.60e-04` |
| 13 | `NAT B2 16/8x1/5343x64 bs16` | `gnd.ex.ev` | 753.5 us | 142.2 us | **5.30x** | 580.8 us | 62.3 us | **9.33x** | `6.57e-06` |
| 14 | `I8 B4 8/8x1/6066x64 bs32 g64 z1` | `gnd.ex.ev` | 2,949.3 us | 188.1 us | **15.68x** | 2,819.5 us | 109.9 us | **25.66x** | `8.34e-06` |
| 15 | `I8 B4 32/8x1/2983x128 bs32 g32 z1` | `gnd.ex.ev` | 2,928.0 us | 221.2 us | **13.24x** | 2,795.6 us | 139.7 us | **20.00x** | `1.48e-05` |
| 16 | `Q4 B2 32/16x8/1340x64 bs16 g64 z1` | `g2d.ex.ev` | 716.3 us | 187.2 us | **3.83x** | 413.5 us | 108.0 us | **3.83x** | `2.97e-05` |
| 17 | `Q4 B1 32/4x4/24102x128 bs16 g64 z0` | `g2d.ex.ev` | 3,084.2 us | 552.3 us | **5.58x** | 2,214.2 us | 472.9 us | **4.68x** | `2.71e-04` |
| 18 | `Q4 B4 32/4x1/5584x128 bs32 g32 z0` | `g2d.ex.ev` | 1,686.3 us | 233.0 us | **7.24x** | 868.8 us | 112.0 us | **7.76x** | `2.98e-04` |
| 19 | `NAT B4 8/2x1/2854x64 bs16` | `gnd.ex.ev` | 1,031.9 us | 226.5 us | **4.56x** | 875.9 us | 78.0 us | **11.23x** | `1.26e-05` |
| 20 | `Q4 B4 32/32x1/2147x128 bs32 g32 z1` | `g2d.ex.ev` | 4,774.1 us | 325.0 us | **14.69x** | 2,380.3 us | 245.6 us | **9.69x** | `3.43e-05` |

- **Wall-time summary**: **20 / 20 wins (100%)**, geomean **6.53x**, median **6.24x**, min **3.03x**, max **15.68x**.
- **Pure GPU summary**: **20 / 20 wins (100%)**, geomean **6.87x**, median **7.44x**, min **1.28x**, max **25.66x**.

## BF16 and FP32 Contiguous Head-to-Head (`32x2048x128` and `32x4096x128`)

| Dtype & Shape | Apple Fastest | Base Wall | Ours Wall | **Wall Ratio** | Base GPU | Ours GPU | **GPU Ratio** | Ours / Base TF | Max Diff |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `BF16 nc 32x2048x128` | `ex.ev` | 10,039.6 us | 9,929.5 us | **1.011x** | 9,909.1 us | 9,835.9 us | **1.007x** | 6.99 / 6.93 | `2.4e-04` |
| `BF16 nc 32x4096x128` | `ex.ev` | 39,345.3 us | 38,786.0 us | **1.014x** | 39,212.7 us | 38,656.8 us | **1.014x** | 7.11 / 7.01 | `2.4e-04` |
| `BF16 ca 32x4096x128` | `l0.ev` | 20,353.3 us | 20,088.0 us | **1.013x** | 20,245.1 us | 19,981.6 us | **1.013x** | 6.88 / 6.79 | `3.9e-03` |
| `FP32 nc 32x2048x128` | `l0.ev` | 13,137.7 us | 13,235.1 us | 0.993x | 12,948.5 us | 13,122.4 us | 0.987x | 5.24 / 5.31 | `2.0e-07` |
| `FP32 ca 32x2048x128` | `l1.ev` | 7,970.4 us | 7,137.6 us | **1.117x** | 7,780.7 us | 7,035.6 us | **1.106x** | 4.88 / 4.42 | `2.1e-07` |
| `FP32 nc 32x4096x128` | `l0` | 68,075.5 us | 51,808.2 us | **1.314x** | 67,836.9 us | 51,716.9 us | **1.312x** | 5.32 / 4.05 | `2.1e-07` |
| `FP32 ca 32x4096x128` | `l1` | 33,838.0 us | 26,946.6 us | **1.256x** | 33,265.9 us | 26,805.8 us | **1.241x** | 5.13 / 4.13 | `2.1e-07` |

## Verification

- `test_sdpa`: non-hardware descriptor validation for contiguous, strided, and paged attention (`bm_sdpa_plan_make*`, `bm_sdpa_paged_plan_make`, 64-bit overflow and `INT32_MAX` rejection, `block_size`/`group_size`/`kv_format` contracts), plus host `bm_sdpa_quantize_kv_{i8,q4}` / `bm_sdpa_dequantize_kv_{i8,q4}` pack-unpack checks including edge cases (all-zero, constant, subnormal, NaN rejection).
- `sdpa_hw`:
  - Double-precision CPU reference parity across `FP32`, `FP16`, and `BF16`, `D = 64` and `128`, ragged sequence lengths `1..2049`, strided KV caches with `NaN`-poisoned trailing slots `[seq_kv, kv_stride)`, GQA ratios `1..8`, large-logit online-softmax rescaling stress, and direct `MPSGraph` cross-checks.
  - Full PagedAttention matrix across `BM_SDPA_KV_NATIVE` (`FP32`/`FP16`/`BF16`), `BM_SDPA_KV_I8` (`FP16`/`BF16`, `gs=32/64/D`, `has_zeros=0/1`), and `BM_SDPA_KV_Q4` (`FP16`/`BF16`, `gs=32/64/D`, `has_zeros=0/1`) with `block_size = 16/32`, shuffled non-contiguous page tables, speculative causal decode (`seq_q = 4, 8`), heterogeneous continuous batching (`batch = 8`, `seq_lens = {1, 15, 16, 17, 63, 129, 513, 2049}`), `NaN`-poisoned unreferenced pages and trailing slots `[seq_len, block_end)` (including poisoned scales), edge cases (`seq_lens == 0`, `seq_lens < seq_q`, `seq_lens > max_seq_kv`, out-of-range `block_table` entries), exact 0-bit-mismatch `MPSGraph dequantizeTensor` + attention parity, buffer-length boundary rejection on all 10 paged buffer slots, and 6-caller concurrent stress on shared and independent `bm_sdpa_engine *` handles verified race-free under ThreadSanitizer.
- `bm vs --corrupt ours` and `--corrupt base`: inject a `NaN` into element `0` of the targeted output buffer before verification and exit `1` on all eight `gpu.sdpa.*` cases.
