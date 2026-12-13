# BitNet b1.58 Ternary GEMM and GEMV (`W1.58A8` and `W1.58A4`)

`baremetal` provides a 100% Apple-compute-free, bit-for-bit exact BitNet b1.58 ternary (`w in {-1, 0, +1}`, 2 bits per weight) matrix multiplication engine across Apple M4 Pro's CPU SME2 + NEON, 20-core Metal GPU, and whole-machine (GPU + CPU SME2 running simultaneously over unified memory).

Every engine computes the exact same mathematical product:

$$C_{\mathrm{i32}}[i, j] = \sum_{p=0}^{K-1} A[i, p] \cdot W[j, p], \qquad C_{\mathrm{f32}}[i, j] = \mathrm{float}(C_{\mathrm{i32}}[i, j]) \cdot \big((\mathrm{row\_scales} \;?\; \mathrm{row\_scales}[i] : 1.0) \cdot w_{\mathrm{scale}}\big)$$

with bit-for-bit identical `int32` accumulation across CPU NEON, CPU SME2 `SMOPA`, CPU SME2 4-tile-in-ZA `BMOPA`/`BMOPS`, Metal GPU (including `K > 131,072` chunk-flush), and whole-machine row splits.

## 1. Two-Bit Ternary Weight Format (`include/baremetal/bitnet.h`)

Weight matrix $W$ has shape $N \times K$ (row $j \in [0, N)$ is output neuron $j$), packed into two row-major bit-plane arrays with `k_words = (K + 31) / 32` `uint32_t` words per row (`ldw >= k_words`):

- `w_pos[j * ldw + w]`: bit `(p & 31)` is `1` iff $W[j, p] = +1$.
- `w_neg[j * ldw + w]`: bit `(p & 31)` is `1` iff $W[j, p] = -1$.
- Invariant: `(w_pos & w_neg) == 0` on every active position $p < K$.
- Tail safety: `bm_bitnet_pack_ternary` zeroes unused high bits ($p \ge K$) in word `k_words - 1`, and every CPU and GPU kernel defensively masks the final word by `last_mask = (1u << (K & 31)) - 1` (or `0xffffffffu` when $K$ is a multiple of 32), so dirty caller tail bits cannot alter results.
- Optional per-row weight sum `w_sum[N]` (`int32_t`, used by `W1.58A4`):
  $$S_W(j) = \sum_{p=0}^{K-1} W[j, p] = \mathrm{popcount}(w^+_j) - \mathrm{popcount}(w^-_j)$$
  When `w_sum == NULL`, `bm_sme_bitnet_w158a4_*` computes $S_W$ automatically.

Storage footprint is 2 bits/weight (`4.0 MiB` for `4096x4096`, `14.0 MiB` for `14336x4096`): half of `W4A16`, a quarter of `Int8`, and one-eighth of `FP16`.

## 2. Four-Tile-in-ZA SME2 `BMOPA`/`BMOPS` Algebra (`W1.58A4`)

Apple M4 Pro exposes `FEAT_SME_BI32I32` (`BMOPA` / `BMOPS`), which computes 1-bit XNOR outer products at `123.0 TOPS` (`61.5 TOPS` per SME2 engine, 32 k-steps per instruction on a `16x16` `za*.s` accumulator). For any activation bit $a_b \in \{0, 1\}$ and disjoint ternary planes $(w^+, w^-) \in \{(0, 0), (1, 0), (0, 1)\}$ representing $w = w^+ - w^- \in \{-1, 0, +1\}$:

$$\mathrm{XNOR}(a_b, w^+) - \mathrm{XNOR}(a_b, w^-) = (2 a_b - 1) \cdot w$$

Check all three weight values directly:

- $w = +1 \;(w^+=1, w^-=0)$: $\mathrm{XNOR}(a_b, 1) - \mathrm{XNOR}(a_b, 0) = a_b - (1 - a_b) = +(2a_b - 1)$.
- $w = -1 \;(w^+=0, w^-=1)$: $\mathrm{XNOR}(a_b, 0) - \mathrm{XNOR}(a_b, 1) = (1 - a_b) - a_b = -(2a_b - 1)$.
- $w = 0 \;(w^+=0, w^-=0)$: $\mathrm{XNOR}(a_b, 0) - \mathrm{XNOR}(a_b, 0) = 0$ identically for both $a_b = 0$ and $a_b = 1$.

Because $w = 0$ contributes identically zero regardless of $a_b$, zero-masked tail bits in $(w^+, w^-)$ require no masking on $a_b$.

Now represent a signed 4-bit two's-complement activation $a \in [-8, +7]$ by its 4 bit-planes $a = a_0 + 2 a_1 + 4 a_2 - 8 a_3$. Let $D_b(i, j) = \sum_{p=0}^{K-1} (\mathrm{XNOR}(a_{b,p}, w^+_p) - \mathrm{XNOR}(a_{b,p}, w^-_p))$ accumulated directly in tile `za<b>` (`za0..za3`) via `BMOPA(za<b>, a_b, w^+)` and `BMOPS(za<b>, a_b, w^-)`. Taking the weighted linear combination of the four tiles:

$$D_0 + 2 D_1 + 4 D_2 - 8 D_3 = \sum_{p=0}^{K-1} \big(2(a_0 + 2a_1 + 4a_2 - 8a_3) - (1 + 2 + 4 - 8)\big) w_p = 2 \sum_{p=0}^{K-1} a_p w_p + S_W(j)$$

Therefore:

$$\sum_{p=0}^{K-1} a_p w_p = \frac{D_0 + 2 D_1 + 4 D_2 - 8 D_3 - S_W(j)}{2}$$

Every numerator is guaranteed even, so an exact arithmetic right shift by 1 (`svasr_n_s32_x(..., 1)`) recovers the exact `int32` inner product. For multi-pass `K` ($K > 65{,}536$), raw $D_0 + 2 D_1 + 4 D_2 - 8 D_3$ is accumulated across passes into `c_acc` and $- S_W(j)$ followed by `>> 1` executes once on the final pass (exact up to $K \le 1.26 \times 10^8$).

### Hardware Ceiling and Pipeline Architecture

Holding all four bit-plane accumulators simultaneously in `za0..za3` for one `16x16` output tile issues 4 independent `BMOPA` + 4 independent `BMOPS` instructions per 32 k-steps:

- **Zero ZA hazard stalls**: the 4 independent tiles completely hide the 4-cycle ZA pipeline latency.
- **Single weight read**: each packed `(w^+, w^-)` word is loaded once (`svld1_u32_x2`) and reused across all 4 activation planes.
- **Theoretical M4 Pro ceiling**: `123.0 TOPS / 8 = 15.375 TOPS` (`7.69 TOPS` per SME2 engine) — nearly `2x` M4 Pro's `8.02 TOPS` `SMOPA` int8 ceiling.
- **Lock-free macro-block-outer pipeline (`src/sme_bitnet.c`)**: idle P-cores run normal-mode NEON bit-slicers (`pack_a4_block_neon` and `pack_w2_strip_neon`) in parallel with the two SME2 engines. When packed weights fit within `16 MiB` (`w_all_cached`), each engine claims a 256-row macro-block (`512 KiB`–`2 MiB`, L2-resident) and sweeps all L1D-resident weight strips (`<= 128 KiB` each) inside a single `__arm_locally_streaming __arm_new("za")` call, draining raw `int32` tiles through a `4 KiB` stack staging buffer into hoisted float32 streaming stores (`svstnt1_f32_x2`).

## 3. Hardware Shootouts (M4 Pro, 10P + 4E, 20-Core G16 GPU)

### 3.1 CPU SME2 Micro-Benchmarks and NEON Packers

| Kernel / Micro-Benchmark | Shape | Threads | Time | Measured Rate | Notes |
|---|---:|---:|---:|---:|---|
| Bare 4-tile `BMOPA`/`BMOPS` (`W1.58A4`) | `2048x2048x4096` | 1 | `5.225 ms` | `6.58 TOPS` | Single SME2 engine |
| Bare 4-tile `BMOPA`/`BMOPS` (`W1.58A4`) | `2048x2048x4096` | 2 | `2.621 ms` | `13.11 TOPS` | Both SME2 engines |
| Bare 4-tile `BMOPA`/`BMOPS` (`W1.58A4`) | `2048x2048x16384` | 1 | `18.657 ms` | `7.37 TOPS` | Single SME2 engine |
| Bare 4-tile `BMOPA`/`BMOPS` (`W1.58A4`) | `2048x2048x16384` | 2 | `9.037 ms` | `15.21 TOPS` | `98.9%` of `15.375 TOPS` ceiling |
| 8-plane `BMOPA` (`W1.58A8`) vs 4-plane (`W1.58A4`) | `1024x1024x16384` | 2 | `6.07 / 2.89 ms` | `5.66 / 11.89 TOPS` | `SMOPA` (`8.02T` ceiling) wins `W1.58A8` |
| NEON `pack_a4_neon` (`int8 -> 4 planes`) | `4096x4096` | 1 / 4 / 8 | `1.077 / 0.279 / 0.143 ms` | `23.4 / 90.2 / 176.0 GB/s` | Total read+write throughput |
| NEON `unpack_w_smopa` (`2-bit -> int8`) | `4096x4096` | 1 / 4 / 8 | `0.543 / 0.141 / 0.078 ms` | `30.9 / 118.7 / 216.0 GB/s` | Unpacked output throughput |

### 3.2 Decode (`M = 1`), Batched Decode (`M = 2..16`), and Prefill Kernel Shootouts

| Engine & Variant | Shape | Time | Rate | Notes |
|---|---:|---:|---:|---|
| CPU 10-core NEON fused `pop4` (`W1.58A4`) | `1x4096x4096` | `25.0 us` | `167.7 GB/s` | Shipped `W1.58A4` CPU decode (`M <= 4`) |
| CPU 10-core NEON `sdot` (`W1.58A8`) | `1x4096x4096` | `41.6 us` | `100.7 GB/s` | Shipped `W1.58A8` CPU decode (`M <= 8`) |
| CPU 10-core NEON fused `pop8` (`W1.58A8`) | `1x4096x4096` | `49.1 us` | `85.4 GB/s` | Slower than `sdot` |
| CPU 10-core NEON fused `pop4` (`W1.58A4`) | `1x14336x4096` | `90.3 us` | `162.5 GB/s` | Zero launch overhead |
| CPU 10-core NEON `sdot` (`W1.58A8`) | `1x14336x4096` | `143.8 us` | `102.1 GB/s` | Zero launch overhead |
| Metal GPU `bitnet_dec_m1_pop` (6-bank cold DRAM, `A8` / `A4`) | `1x28672x4096` | `117.9 / 117.8 us` | `250.1 / 250.3 GB/s` | 8r/sg, 2 sg/tg, 1-ptr + 4+4 row stream, SWAR bit-transpose + `popcount` |
| Metal GPU `bitnet_dec_m1_pop` (6-bank cold DRAM, `A8` / `A4`) | `1x4096x14336` | `63.3 / 62.2 us` | `232.5 / 236.5 GB/s` | Dynamic `simd_all` 4-plane A4 skip; `+9.0%–10.9%` vs `half2` FMA |
| Metal GPU `bitnet_dec_mb_pop_4r` (4 KiB smem SWAR popcount) | `4x4096x4096` | `54.8 us` | `2.45 TOPS` | `1.57x` faster than `8x32x32` MMA (`2.66x` at `M = 2`) |
| Metal GPU `bitnet_gemm_8x32x32` (1-sg col-major `BK=32` MMA) | `8x14336x4096` | `189.0 us` | `4.97 TOPS` | 32t/tg, `simdgroup_barrier`, 1 thread per B row (zero duplicate reads) |
| Metal GPU `bitnet_gemm_8x32x32` (1-sg col-major `BK=32` MMA) | `8x28672x4096` | `331.7 us` | `5.66 TOPS` | `3.2 KiB` 1-buf smem; `+22%` over 2-sg `8x32x32` |
| Metal GPU `bitnet_gemm_16x32x32` (1-sg col-major `BK=32` MMA) | `16x28672x4096` | `577.4 us` | `6.51 TOPS` | `3.8 KiB` 1-buf smem; `+73%` over legacy `8x32x16` (`3.77 TOPS`) |
| Metal GPU `bitnet_gemm_32x32x32` (2-buf `BK=32` LUT MMA) | `128x4096x4096` | `670.2 us` | `6.41 TOPS` | `+10.5%` over `32x32x16` (`5.80 TOPS`); halves `w_pos`/`w_neg` reads & barriers |
| Metal GPU `bitnet_gemm_64x64x16` (2-buf LUT MMA, prefill) | `4096x4096x4096` | `18.74 ms` | `7.34 TOPS` | Branch-free interior, `MTLMathModeSafe` (`64x64x32` regressed smem pressure) |

**Metal GPU Kernel Dispatch Architecture (`src/gpu_bitnet.m`):**
- **`M == 1` (`bitnet_dec_m1_pop`)**: 64 threads (2 simdgroups, 8 output rows per simdgroup) load 32 `int8` activations per thread (`int4` / `uint4`), perform a 4-stage SWAR `8x8` bit-transpose into 8 bit-planes `ap[0..7]` with uniform-per-block dynamic `simd_all` 4-plane detection (skipping planes `4..7` whenever every activation in the 32-thread block lies in `[-8, +7]`, giving `W1.58A4` exact bit-identical speedups automatically without a separate API flag), and accumulate exact modular `uint` weighted `popcount(w & ap[b])` differences using a single base pointer per simdgroup plus 4+4 row streaming to minimize register pressure on cold DRAM.
- **`M = 2..4` and skinny/deep-K `M = 5..8` (`bitnet_dec_mb_pop_4r` / `bitnet_dec_mb_pop_8r`)**: 128 threads (4 simdgroups, `BM = 4` tokens, 4 or 8 output rows per simdgroup) collaboratively bit-transpose 32 k-words per token into a `4 KiB` threadgroup tile (`smem_ap[4][8][32]`) with per-token `a4` flags, then stream `(w_pos, w_neg)` once across all 4 tokens (`bitnet_dec_mb_pop_8r` covers `N <= 3072 || K >= 2 * N` for `M = 5..8` and large `N >= 8192` for `M = 2..4`, where popcount's zero-unpack inner loop outperforms MMA).
- **Wide `M = 5..16` (`bitnet_gemm_8x32x32` & `bitnet_gemm_16x32x32`)**: 1-simdgroup (`32`-thread) `BK = 32` LUT `simdgroup_matrix` kernels synchronized via lightweight `simdgroup_barrier` over a single `3.2 KiB` / `3.8 KiB` threadgroup buffer with col-major `B` (`transpose = false`, avoiding the 6–7% `transpose = true` load penalty on Apple G16). Each of the 32 threads owns one output row `n` and reads each 32-bit `(w_pos, w_neg)` word exactly once (zero duplicate weight reads, halving K-loop iterations vs legacy `BK = 16`). `bitnet_gemm_16x32x32` activates for `M = 9..16, N >= 8192` (`5.81–6.51 TOPS`).
- **Medium/Large Prefill (`bitnet_gemm_32x32x32` & `bitnet_gemm_64x64x16`)**: `bitnet_gemm_32x32x32` (`BK = 32`, 2-buffered, 4-row band swizzle, `BIT4_LUT`) handles `M = 17..128` (`+10–11%` pure GPU over `32x32x16`), while `bitnet_gemm_64x64x16` handles large `M > 128` (`7.28–7.34 TOPS`).

**Exact GPU Accumulation and Chunk-Flush (`src/gpu_bitnet.m`):**
For signed `int8` activations (`|a| <= 128`) and ternary weights (`|w| <= 1`), the popcount decode kernels (`bitnet_dec_m1_pop`, `bitnet_dec_mb_pop_4r`, `bitnet_dec_mb_pop_8r`) accumulate directly in exact modular `uint32` arithmetic with no `2^24` float mantissa boundary at any $K$. For the `simdgroup_matrix<half, 8, 8> -> float` kernels (`8x32x32`, `16x32x32`, `32x32x32`, `64x64x16`), every partial sum up to $K \le 131{,}072$ satisfies $|s| \le 128 \times 131{,}072 = 16{,}777{,}216 = 2^{24}$, which is 100% exact in IEEE-754 `float32` (`MTLMathModeSafe`). Thus every LLM shape with $K \le 131{,}072$ runs with `BITNET_NOCHUNK=1` and zero flush overhead. When $K > 131{,}072$, the runtime switches to `BITNET_NOCHUNK=0` (Strategy B), flushing `simdgroup_matrix` accumulators through threadgroup memory into exact `uint32` wrap-around accumulators every `131,072` k-steps (`4,096` iterations at `BK = 32`, `8,192` iterations at `BK = 16`), verified bit-exact against scalar `int64` across all seven GPU kernels at $K = 131{,}105$ (ragged) and $K = 131{,}112$ (aligned fast path) with adversarial `a = -128, w = -1` (sum `16,781,440 > 2^24`).

**GPU DVFS Note on Single-CB Decode:**
When timed synchronously one command buffer at a time (`bm vs`), `< 35 us` dispatches leave an inter-CB CPU/GPU gap that keeps macOS DVFS at P0 (`338 MHz`, `4.67x` slower than P15 `1578 MHz`). This affects both our Metal kernels and Apple's `MPS`/`MPSGraph` symmetrically, while CPU 10-core NEON pays zero launch latency and runs at full clock immediately (`25.9 us` for `W1.58A4`, `43.4 us` for `W1.58A8` on `1x4096x4096`).

**Apple Baseline Parity Note (macOS 27.2):**
All five `bm vs` cases trial nine exact `float32`-output Apple baselines per shape with symmetric `MTLSharedEvent` `.ev` spin-wait (`<= 15 ms` trial warmup): `cblas` (`Accelerate cblas_sgemm`), `mps.f16` / `mps.f16.ev` (`MPSMatrixMultiplication FP16 -> Float32`), `mps.i8` / `mps.i8.ev` (`MPSMatrixMultiplication Int8 -> Float32`), and `mpsg.l1` / `mpsg.l1.ev` / `mpsg.l0` / `mpsg.l0.ev` (`MPSGraph dequantizeTensor(UInt4 -> Float32) + matmul`). Note that on macOS 27.2, `MPSGraph` `dequantizeTensor(UInt4, dataType:MPSDataTypeFloat32)` silently returns `0.0` when passed a `Float16` `scaleTensor`; passing a `Float32` `scaleTensor` produces bit-for-bit exact output.

## 4. Head-to-Head `bm vs` Results Against Apple

All 44 default shapes across the five cases passed `check=pass` with `0` exact mismatches, including full `4,194,304`-element exact 3-split checks (`auto`, `640`, `777`) at `2048x2048x2048`.

### 4.1 `gpu.bitnet` (Standalone Metal GPU `W1.58A8`, `--sweeps 5 --cold`)

| Shape | Fastest Apple Base | Base Time | Ours Time | Hot Ratio | Sweep Range | Cold Ratio | Ours Rate |
|---|---|---:|---:|---:|---|---:|---:|
| `1x4096x4096` | `mps.f16.ev` | `230.4 us` | `166.1 us` | **`1.387x`** | `1.376–1.398` | **`2.140x`** | `25.3 GB/s` hot / `38.7 GB/s` cold |
| `1x14336x4096` | `mps.f16.ev` | `545.0 us` | `132.5 us` | **`4.115x`** | `4.085–4.189` | **`3.796x`** | `111.3 GB/s` (wall) |
| `1x4096x14336` | `mps.f16.ev` | `547.3 us` | `137.2 us` | **`3.990x`** | `3.182–3.995` | **`3.694x`** | `107.2 GB/s` (wall) |
| `8x4096x4096` | `mps.f16.ev` | `391.6 us` | `315.5 us` | **`1.241x`** | `1.098–1.244` | **`1.276x`** | `98.7 us` GPU (`2.72 TOPS`) |
| `128x4096x4096` | `mps.f16.ev` | `0.843 ms` | `0.775 ms` | **`1.087x`** | `1.085–1.090` | **`1.057x`** | `5.54 TOPS` |
| `512x4096x4096` | `mps.f16.ev` | `2.571 ms` | `2.516 ms` | **`1.022x`** | `1.013–1.024` | **`1.015x`** | `6.83 TOPS` |
| `2048x4096x4096` | `mps.f16.ev` | `9.656 ms` | `9.552 ms` | **`1.011x`** | `1.009–1.011` | **`1.009x`** | `7.20 TOPS` |
| `4096x4096x4096` | `mps.f16.ev` | `19.867 ms` | `18.891 ms` | **`1.052x`** | `1.051–1.052` | **`1.052x`** | `7.28 TOPS` |
| `4097x4097x4096` | `mps.f16.ev` | `19.285 ms` | `19.557 ms` | `0.986x` | `0.986–0.987` | `0.986x` | `7.03 TOPS` |

Against `MPSGraph` `UInt4` (`mpsg.l1.ev` / `mpsg.l0.ev`), `gpu.bitnet` is `16.9x–17.6x` faster on `1x14336x4096` / `1x4096x14336` decode (`132.5–137.2 us` vs `2,323–2,336 us`) and `1.22x` faster on `4096^3` prefill (`18.89 ms` vs `23.06 ms`). On `8x4096x4096`, the 1-simdgroup `BK = 32` kernel flips a prior `0.93x` trailing wall time into a **`1.241x` hot / `1.276x` cold** win over Apple's `MPSMatrixMultiplication`.

### 4.2 `sme.bitnet` (`W1.58A8`) and `sme.bitnet.a4` (`W1.58A4`, Standalone CPU SME2 + NEON)

| Shape | Apple `mps.f16.ev` | `sme.bitnet` (`W1.58A8`) | Ratio vs Apple | `sme.bitnet.a4` (`W1.58A4`) | Ratio vs Apple | `A4 / A8` Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `1x4096x4096` | `259.7 us` | `43.4 us` (`97.1 GB/s`) | **`5.98x`** | `25.9 us` (`162.9 GB/s`) | **`10.10x`** | **`1.68x`** |
| `1x14336x4096` | `570.3 us` | `150.1 us` (`98.2 GB/s`) | **`3.80x`** | `86.9 us` (`169.6 GB/s`) | **`6.65x`** | **`1.73x`** |
| `128x4096x4096` | `0.843 ms` | `0.736 ms` (`5.83T`) | **`1.15x`** | `0.388 ms` (`11.07T`) | **`2.17x`** | **`1.90x`** |
| `512x4096x4096` | `2.569 ms` | `2.511 ms` (`6.84T`) | **`1.02x`** | `1.418 ms` (`12.12T`) | **`1.81x`** | **`1.77x`** |
| `2048x4096x4096` | `9.674 ms` | `9.544 ms` (`7.20T`) | **`1.01x`** | `5.461 ms` (`12.58T`) | **`1.77x`** | **`1.75x`** |
| `4096x4096x4096` | `19.865 ms` | `18.923 ms` (`7.26T`) | **`1.05x`** | `10.826 ms` (`12.70T`) | **`1.84x`** | **`1.75x`** |
| `4097x4097x4096` | `19.297 ms` | `19.148 ms` (`7.18T`) | **`1.01x`** | `10.969 ms` (`12.54T`) | **`1.76x`** | **`1.75x`** |
| `4096x4096x16384` | `76.372 ms` | — | — | `37.718 ms` (`14.58T`) | **`2.02x`** | — |

On `4096x4096x16384`, CPU SME2 alone achieves **`14.58 TOPS`** (`94.8%` of the `15.375 TOPS` silicon ceiling including live activation bit-slicing, weight packing, float32 scaling, and 64 MiB output stores) — `2.02x` faster than Apple's 20-core Metal GPU.

### 4.3 Whole-Machine `gemm.hetero.bitnet` (`W1.58A8`) and `gemm.hetero.bitnet.a4` (`W1.58A4`)

| Shape | Apple Fastest | `gemm.hetero.bitnet` (`W1.58A8`) | Ratio | `gemm.hetero.bitnet.a4` (`W1.58A4`) | Ratio |
|---|---:|---:|---:|---:|---:|
| `1x4096x4096` | `261.1–287.8 us` | `43.6 us` (`96.6 GB/s`) | **`6.60x`** | `26.0 us` (`161.8 GB/s`) | **`10.03x`** |
| `1x14336x4096` | `577.0–578.2 us` | `150.3 us` (`98.1 GB/s`) | **`3.84x`** | `87.1 us` (`169.2 GB/s`) | **`6.64x`** |
| `8x4096x4096` | `608.2–619.9 us` | `173.0 us` (`25.2 GB/s`) | **`3.58x`** | `140.0 us` (`31.1 GB/s`) | **`4.34x`** |
| `128x4096x4096` | `0.846–0.854 ms` | `0.810 ms` (`5.31T`) | **`1.06x`** | `0.334 ms` (`12.87T`) | **`2.54x`** |
| `512x4096x4096` | `2.569–2.597 ms` | `1.390 ms` (`12.36T`) | **`1.87x`** | `1.117 ms` (`15.38T`) | **`2.30x`** |
| `2048x2048x2048` (*) | `2.599–2.634 ms` | `1.386 ms` (`12.40T`) | **`1.90x`** | `1.154 ms` (`14.90T`) | **`2.25x`** |
| `2048x4096x4096` | `9.657–9.675 ms` | `4.978 ms` (`13.80T`) | **`1.94x`** | `4.071 ms` (`16.88T`) | **`2.37x`** |
| `4096x4096x4096` | `19.872–19.874 ms` | `9.661 ms` (`14.23T`) | **`2.06x`** | `7.091 ms` (`19.38T`) | **`2.80x`** |
| `2048x14336x4096` | `33.159–33.164 ms` | `16.708 ms` (`14.40T`) | **`1.98x`** | `13.590 ms` (`17.70T`) | **`2.44x`** |
| `4096x14336x4096` | `66.064 ms` | `33.170 ms` (`14.50T`) | **`1.99x`** | `24.909 ms` (`19.31T`) | **`2.65x`** |
| `4096x4096x16384` (long-K) | `76.373 ms` | — | — | `26.219 ms` (`20.97T`) | **`2.91x`** |

(*) `2048x2048x2048` verifies all `4,194,304` elements bit-for-bit across 3 splits (`auto`, `640`, `777`): `exact_mismatches=0` on both `W1.58A8` and `W1.58A4`.

## 5. Whole-Machine Interference (`both/sum`) and 60-Second Thermal Holds

### 5.1 Additive Efficiency (`both / (gpu + cpu)`)

| Mode | Shape | GPU Alone | CPU Alone | Sum | Both Simultaneously | `both / sum` | Auto Split (`gpu_rows / M`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `W1.58A8` | `4096x4096x4096` | `7.25 TOPS` (`18.95 ms`) | `7.24 TOPS` (`18.97 ms`) | `14.50 TOPS` | **`14.25 TOPS`** (`9.65 ms`) | **`0.9826`** | `2048 / 4096` (`50.0%`) |
| `W1.58A4` | `4096x4096x4096` | `7.25 TOPS` (`18.96 ms`) | `12.68 TOPS` (`10.84 ms`) | `19.93 TOPS` | **`19.45 TOPS`** (`7.07 ms`) | **`0.9758`** | `1472 / 4096` (`35.9%`) |
| `W1.58A8` | `4096x14336x4096` | `7.32 TOPS` (`65.74 ms`) | `7.27 TOPS` (`66.18 ms`) | `14.59 TOPS` | **`14.46 TOPS`** (`33.26 ms`) | **`0.9916`** | `2048 / 4096` (`50.0%`) |
| `W1.58A4` | `4096x14336x4096` | `7.32 TOPS` (`65.75 ms`) | `12.50 TOPS` (`38.49 ms`) | `19.81 TOPS` | **`19.28 TOPS`** (`24.96 ms`) | **`0.9729`** | `1536 / 4096` (`37.5%`) |

Because 2-bit ternary weights occupy only `4–14 MiB` (staying resident in L2/SLC), running the 20-core Metal GPU and both CPU SME2 engines simultaneously achieves `97.3%–99.2%` of the sum of their solo throughputs.

### 5.2 60-Second Sustained Thermal Holds (12 x 5 s Buckets Each)

| Mode | Shape | Calls in 60 s | Mean TOPS | First 5 s | Last 5 s | Min / Med / Max | Drift | Final Split |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `W1.58A8` | `4096x4096x4096` | `6,219` | **`14.24T`** | `14.24T` | `14.25T` | `14.24 / 14.24 / 14.25T` | `+0.02%` | `2048` |
| `W1.58A4` | `4096x4096x4096` | `8,469` | **`19.40T`** | `19.40T` | `19.40T` | `19.37 / 19.40 / 19.41T` | `-0.00%` | `1472` |
| `W1.58A8` | `4096x14336x4096` | `1,812` | **`14.52T`** | `14.53T` | `14.52T` | `14.49 / 14.53 / 14.55T` | `-0.04%` | `2048` |
| `W1.58A4` | `4096x14336x4096` | `2,410` | **`19.32T`** | `19.32T` | `19.31T` | `19.30 / 19.32 / 19.33T` | `-0.02%` | `1536` |

## 6. 20-Shape Random Survey (`Python random.Random(71)`)

Twenty shapes sampled across Llama-3 8B/70B, Qwen-2.5 7B/14B/32B, Mistral 7B, and ragged non-power-of-two dimensions (including non-multiple-of-32 `K = 2645, 1573, 655, 2731`), run with `bm vs --reps 11`:

| # | Shape | Apple Base | `W1.58A8` Time / TOPS | `W1.58A8` Ratio | `W1.58A4` Time / TOPS | `W1.58A4` Ratio | Check |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | `1x18944x3584` | `mps.f16.ev` | `0.170 ms` (`100.5 GB/s`) | **`3.88x`** | `0.101 ms` (`169.1 GB/s`) | **`6.56x`** | pass |
| 2 | `1x13824x5120` | `mps.f16.ev` | `0.179 ms` (`98.9 GB/s`) | **`3.79x`** | `0.104 ms` (`169.9 GB/s`) | **`6.49x`** | pass |
| 3 | `4x8192x8192` | `mps.i8.ev`/`f16.ev` | `0.464 ms` (`36.5 GB/s`) | **`1.34x`** | `0.509 ms` (`33.3 GB/s`) | **`1.27x`** | pass |
| 4 | `8x4096x4096` | `mps.f16.ev` | `0.179 ms` (`1.50T`) | **`3.44x`** | `0.128 ms` (`2.10T`) | **`4.84x`** | pass |
| 5 | `128x3584x3584` | `mps.f16.ev` | `0.584 ms` (`5.63T`) | **`1.06x`** | `0.295 ms` (`11.15T`) | **`3.10x`** | pass |
| 6 | `256x4096x14336` | `mps.f16.ev` | `2.881 ms` (`10.43T`) | **`1.55x`** | `1.840 ms` (`16.34T`) | **`2.46x`** | pass |
| 7 | `192x1024x4096` | `mpsg.l1.ev` | `0.293 ms` (`5.50T`) | **`2.35x`** | `0.152 ms` (`10.58T`) | **`4.42x`** | pass |
| 8 | `64x13824x5120` | `mps.f16.ev` | `2.369 ms` (`3.82T`) | `0.69x` | `0.987 ms` (`9.18T`) | **`1.70x`** | pass |
| 9 | `192x8192x8192` | `mps.f16.ev` | `3.264 ms` (`7.89T`) | **`1.21x`** | `1.515 ms` (`17.01T`) | **`2.60x`** | pass |
| 10 | `64x13824x5120` | `mps.f16.ev` | `2.372 ms` (`3.82T`) | `0.68x` | `0.987 ms` (`9.18T`) | **`1.66x`** | pass |
| 11 | `4096x11008x4096` | `mps.f16`/`f16.ev` | `25.474 ms` (`14.50T`) | **`2.00x`** | `19.207 ms` (`19.23T`) | **`2.64x`** | pass |
| 12 | `3072x18944x3584` | `mps.f16.ev` | `29.079 ms` (`14.35T`) | **`1.97x`** | `22.219 ms` (`18.77T`) | **`2.58x`** | pass |
| 13 | `2048x14336x4096` | `mps.f16.ev` | `16.705 ms` (`14.40T`) | **`1.98x`** | `13.611 ms` (`17.67T`) | **`2.44x`** | pass |
| 14 | `1536x6144x4096` | `mps.f16.ev` | `5.506 ms` (`14.04T`) | **`1.97x`** | `4.234 ms` (`18.26T`) | **`2.56x`** | pass |
| 15 | `2048x4096x4096` | `mps.f16.ev` | `4.959 ms` (`13.86T`) | **`1.95x`** | `4.130 ms` (`16.64T`) | **`2.33x`** | pass |
| 16 | `1024x8192x8192` | `mps.f16.ev` | `9.798 ms` (`14.03T`) | **`1.95x`** | `7.808 ms` (`17.60T`) | **`2.45x`** | pass |
| 17 | `1608x5568x2645` | `mps.f16.ev` | `3.728 ms` (`12.70T`) | **`1.82x`** | `2.727 ms` (`17.37T`) | **`2.49x`** | pass |
| 18 | `794x1475x1573` | `mps.f16.ev` | `0.452 ms` (`8.15T`) | **`1.60x`** | `0.425 ms` (`8.67T`) | **`2.40x`** | pass |
| 19 | `1807x3909x655` | `mps.f16.ev` | `0.947 ms` (`9.77T`) | **`1.60x`** | `0.882 ms` (`10.49T`) | **`1.74x`** | pass |
| 20 | `102x2302x2731` | `cblas` | `0.304 ms` (`4.21T`) | **`2.17x`** | `0.145 ms` (`8.87T`) | **`4.64x`** | pass |

- **`gemm.hetero.bitnet` (`W1.58A8`)**: `20/20` exact pass, **`1.77x` geometric mean** (`min 0.68x`, `max 3.88x`, `18/20` wins). The sole dip (`64x13824x5120`) occurs because `M = 64` with `70.8M` weights gives only `32` rows to CPU `SMOPA`, which must unpack `70.8 MiB` of `int8` weights for a single 32-row block.
- **`gemm.hetero.bitnet.a4` (`W1.58A4`)**: `20/20` exact pass, **`2.78x` geometric mean** (`min 1.27x`, `max 6.56x`, **`20/20` wins**). On that exact same `64x13824x5120` shape, 4-tile `BMOPA` operates directly on 2-bit weights with no `int8` expansion, jumping from `3.82 TOPS` (`0.69x`) to `9.18 TOPS` (`1.70x`).

## 7. Public API and Safety Contract

All entry points are declared in [`include/baremetal/bitnet.h`](../include/baremetal/bitnet.h) (re-exported by `<baremetal/baremetal.h>`) using plain `void *` Metal handles for C11 and Objective-C callers:

- **Packing helpers**: `bm_bitnet_k_words`, `bm_bitnet_pack_ternary`, `bm_bitnet_unpack_ternary`, `bm_bitnet_pack_a4_planes`.
- **CPU SME2 + NEON**: `bm_sme_bitnet_default_threads`, `bm_sme_bitnet_w158a8_i32`, `bm_sme_bitnet_w158a8_f32`, `bm_sme_bitnet_w158a4_i32`, `bm_sme_bitnet_w158a4_f32`.
- **Metal GPU**: `bm_gpu_bitnet_create`, `bm_gpu_bitnet_free`, `bm_gpu_bitnet_prepare`, `bm_gpu_bitnet_encode`, `bm_gpu_bitnet_run`.
- **Whole-Machine Hetero**: `bm_bitnet_hetero_create`, `bm_bitnet_hetero_free`, `bm_bitnet_hetero_prepare`, `bm_bitnet_hetero_last_split`, `bm_bitnet_hetero_set_split`, `bm_bitnet_hetero_run`.

**Unified Memory Validation:** `bm_bitnet_hetero_run` enforces `MTLStorageModeShared` (`storageMode != MTLStorageModePrivate` and `contents != NULL`) plus overflow-safe byte-range and alignment checks on every operand (`a`, `w_pos`, `w_neg`, `row_scales` if non-NULL, and `c`) across every split, including CPU-only (`m_gpu == 0`), GPU-only (`m_gpu == m`), and sub-16 KiB buffers, returning `BM_ERR_ARG` immediately on any violation.
