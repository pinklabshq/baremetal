# Fused ML Training and Optimization Operators (`train`)

Whole-machine baremetal ML training and optimization operators for Apple Silicon (measured on Apple M4 Pro `Mac16,7`: 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming references, macOS 27.2 `26B123`).

All operators execute with **zero Apple compute framework dependencies** (`libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` — zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `BLAS`, `LAPACK`, or `vImage`), compile shaders under `MTLMathModeSafe`, and enforce **strict `float32` accumulation** (`bound=acc_f32`) across reductions, online softmax statistics, inner products, and nonlinearities.

---

## 1. Architecture & Public API

The public C11 header (`include/baremetal/train.h`, verified standalone with `-std=c11 -Wall -Wextra -Werror -pedantic`) exposes four operator families across direct 10-core normal-mode NEON CPU (`src/cpu_train.c`), composable single-command-buffer Metal GPU encoders (`bm_gpu_train_*_encode`), and blocking `BM_TRAIN_AUTO` / `BM_TRAIN_GPU` / `BM_TRAIN_CPU` / `BM_TRAIN_HETERO` entry points (`src/gpu_train.m`):

1. **Fused Online Cross-Entropy Loss + `dLogits`** (`bm_*_train_xent`): computes exact per-token loss, scalar mean/sum summary, and backward `dLogits` directly from `logits[N, V]` (`FP16`/`FP32`) with zero `O(N * V)` softmax probability materialization, supporting `ignore_index`, `label_smoothing`, `grad_scale`, and race-free in-place `dlogits == logits`.
2. **Fused Single-Pass Decoupled `AdamW` & Global L2 Grad-Norm Clipping** (`bm_*_train_adamw`, `bm_*_train_adamw_multi`, `bm_*_train_grad_norm`): single-pass `28 B/param` FP32 and mixed-precision (`FP32` master + `FP16` grad / optional `FP16` model copy) optimizer, batched multi-tensor pointer-table dispatch (`up to 1024` tensors in one dispatch via MSL 3.1 device pointers + `useResource:`), and composable on-device `clip_scale` chaining (`bm_gpu_train_grad_norm_encode` -> `bm_gpu_train_adamw*_encode` in one command buffer with zero host wait).
3. **`O(N)`-Memory FlashAttention-2 Forward-with-LSE & Atomic-Free Backward** (`bm_*_train_sdpa_fwd_lse`, `bm_*_train_sdpa_bwd`): exact natural-log `LSE` forward plus 3-pass atomic-free backward (`D_vec`, KV-outer `dK/dV`, Q-outer `dQ`) for `FP16`/`FP32`, `D in {64, 128}`, causal/non-causal, and arbitrary integer GQA (`heads_q % heads_kv == 0`).
4. **Fused RMSNorm Backward & SwiGLU Backward** (`bm_*_train_rmsnorm_bwd`, `bm_*_train_swiglu_bwd`): persistent row-block `dX + dWeight` and vectorized `dGate + dUp` backward passes completing the Transformer training step.

### Concurrency, Scratch Recycling, & Buffer Policy
- **Zero completion handlers (`0` `addCompletedHandler` blocks):** Composable `bm_gpu_train_*_encode` routines recycle temporary GPU buffers through a mutex-protected `BmTrainScratchPool` using per-slot `MTLSharedEvent` values (`cand.doneEvent.signaledValue >= cand.doneSig`), keeping all concurrent callers ThreadSanitizer-clean (`0` data races).
- **Strict `MTLStorageModePrivate` enforcement:** Blocking calls in `BM_TRAIN_CPU` and `BM_TRAIN_HETERO` reject private buffers (`BM_ERR_ARG`) on every active buffer slot; `BM_TRAIN_GPU`, `BM_TRAIN_AUTO` (automatic GPU fallback), and all `*_encode` APIs accept private buffers with 4-byte-aligned byte offsets.
- **Explicit named-scalar `simdgroup_matrix` only:** Zero `simdgroup_matrix` array indexing in MSL (avoiding the G16 register spill cliff), zero `transpose=true` loads inside hot inner loops, and strict `threadgroup_barrier` placement between shared-memory reads and subsequent writes.

---

## 2. Kernel Design & Hardware Shootouts

### 2.1 Online Cross-Entropy (`gpu.train.xent.f16`): Single-Kernel 2-Sweep vs 2-Pass Split-V

A naive `MPSGraph` cross-entropy + backward graph materializes FP32 probabilities and one-hot labels (`O(N * V)` DRAM traffic), capping Apple's fastest `MPSGraph` formulation at `~37 GB/s` on `V = 128,256`. Our single-kernel 2-sweep `xent_f16_vec8` reads `logits` in 16-byte `vec<half, 8>` vectors (`Sweep 1`: online `(max, sum_exp)` in `float32` + Thread 0 pre-reads `logits[r, y]` before the sweep barrier for race-free in-place safety; `Sweep 2`: streams `dLogits` directly to DRAM = `2 reads + 1 write = 6 * N * V` actual DRAM bytes vs `4 * N * V` ideal).

We compared single-kernel 2-sweep (`sp=1, tg=512`, zero scratch) against 2-pass split-V (`sp in {2, 4, 8}, tg=256`):

| Shape (`N x V`) | `sp=1, tg=512` GPU | `sp=2, tg=256` GPU | `sp=4, tg=256` GPU | `sp=8, tg=256` GPU | Actual DRAM BW (`sp=1`) |
|---|---:|---:|---:|---:|---:|
| `64x128256` | `163.9 us` (`200.4 GB/s`) | `161.6 us` (`203.2 GB/s`) | `157.5 us` (`208.4 GB/s`) | `162.0 us` (`202.7 GB/s`) | `300.6 GB/s` (L2+DRAM) |
| `256x128256` | `804.9 us` (`163.2 GB/s`) | `798.5 us` (`164.5 GB/s`) | `795.2 us` (`165.2 GB/s`) | `791.1 us` (`166.0 GB/s`) | `244.8 GB/s` |
| `512x128256` | `1617.3 us` (`162.4 GB/s`) | `1624.3 us` (`161.7 GB/s`) | `1616.7 us` (`162.5 GB/s`) | `1610.2 us` (`163.1 GB/s`) | `243.6 GB/s` |
| `1024x32000` | `786.2 us` (`166.7 GB/s`) | `786.2 us` (`166.7 GB/s`) | `780.6 us` (`167.9 GB/s`) | `996.1 us` (`131.6 GB/s`) | `250.1 GB/s` |

Single-kernel 2-sweep (`sp=1, tg=512`) already saturates **100% of M4 Pro LPDDR5X DRAM bandwidth (`244–250 GB/s` actual)** on production batches while requiring **zero scratch memory** and **zero second dispatch**, avoiding the extra `MTLSharedEvent` signaling cost on small batches.

---

### 2.2 Single-Pass `AdamW` & Unified-Memory `BM_TRAIN_HETERO` Bandwidth Roofline

Decoupled FP32 `AdamW` has an ideal memory footprint of `28 B/param` (`read p, g, m, v` + `write p, m, v`). `MPSGraph` executes separate elementwise passes, stalling at `~119 GB/s` (`52%` of roofline). Our single-pass coalesced GPU kernel (`adamw_f32`) hits **`245–250 GB/s`** (`107%–109%` of the `229 GB/s` streaming reference).

On M4 Pro unified memory, splitting parameters across the 20-core GPU and 10-core NEON CPU (`BM_TRAIN_HETERO`) raises effective throughput **above pure GPU** when the CPU's slice stays within the CPU L2 + System Level Cache (SLC) working set (`~2.2M` params ~= `62 MB` total R/W traffic = `~15 MB` per array), avoiding LPDDR5X channel contention:

| `N` Params | Pure GPU | `f=0.70` | `f=0.75` | `f=0.80` | `f=0.85` | `f=0.90` | `f=0.95` | Chosen L2/SLC Adaptive |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8,388,608` | `1.02 ms` (`231 GB/s`) | `0.85 ms` (`276`) | **`0.83 ms` (`283`)** | `0.84 ms` (`278`) | `0.91 ms` (`260`) | `0.94 ms` (`250`) | `1.01 ms` (`233`) | **`0.82 ms` (`285 GB/s`)** |
| `16,777,216` | `1.95 ms` (`241 GB/s`) | `1.92 ms` (`244`) | `1.87 ms` (`251`) | `1.81 ms` (`260`) | **`1.78 ms` (`264`)** | **`1.78 ms` (`264`)** | `1.89 ms` (`248`) | **`1.78 ms` (`264 GB/s`)** |
| `33,554,432` | `3.86 ms` (`244 GB/s`) | `3.83 ms` (`245`) | `3.83 ms` (`246`) | `3.82 ms` (`246`) | `3.77 ms` (`249`) | **`3.68 ms` (`255`)** | `3.69 ms` (`255`) | **`3.66 ms` (`257 GB/s`)** |
| `67,108,864` | `7.51 ms` (`250 GB/s`) | `7.56 ms` (`248`) | `7.54 ms` (`249`) | `7.55 ms` (`249`) | `7.53 ms` (`250`) | `7.52 ms` (`250`) | **`7.38 ms` (`255`)** | **`7.40 ms` (`254 GB/s`)** |

Enforcing the unified-memory L2/SLC CPU-budget floor (`gpu_frac >= 1.0 - 2.4e6 / N`, capped at `0.95`) beats **both pure GPU and Apple** across every single size from `8M` to `64M` (`254–266 GB/s` end-to-end in `bm vs`, **`111%–116%` of the `229 GB/s` streaming reference**).

---

### 2.3 Atomic-Free FlashAttention-2 Backward (`gpu.train.sdpa_bwd.f16`) Shootout

**Apple `MPSGraph` finding on macOS 27.2:** Calling `gradientForPrimaryTensor:withTensors:` on `MPSGraph`'s native `scaledDotProductAttentionWithQueryTensor:` aborts with an internal C++ assertion (`MPSGraphAutomaticDifferentiation.mm:53: Couldn't get gradient Tensor for tensor of op : q`). Our benchmark therefore races **three complete `MPSGraph` candidate families** (each across `L1`, `L0`, `exL1`, `exL0`, plus symmetric `MTLSharedEvent` `.ev` spin-wait):
- `mpsg.auto`: `MPSGraph` automatic differentiation over decomposed FP32 `matmul -> scale+mask -> softMax -> matmul`
- `mpsg.man16`: explicit manual backward equations taking precomputed `(O, LSE)` with FP16 `matrixMultiplication` and FP32 softmax/`dS`
- `mpsg.man32`: explicit manual backward equations taking precomputed `(O, LSE)` with pure FP32 `matrixMultiplication`

All `MPSGraph` formulations materialize `O(H * N^2)` intermediate matrices (`S`, `P`, `dP`, `dS`), whereas our 3-pass atomic-free FlashAttention-2 backward (`D_vec` -> KV-outer `dK, dV` -> Q-outer `dQ`) uses strictly `O(B * Hq * Nq)` scratch (`64 KB` for `8x2048x128` vs `> 256 MB` for `MPSGraph`).

**Tile & Precision Shootout (`5 * H * N^2 * D` ideal causal FLOPs; `7 * H * N^2 * D` actual atomic-free FLOPs):**
Moving all 5 FP16 GEMMs to `half x half -> float` `simdgroup_matrix` MMA (still accumulating strictly in `float32`, applying exact power-of-2 exponent scaling `DS_SCALE = 16.0f` before storing `half(dS)` to eliminate underflow at long sequence lengths), eliminating duplicate `float` threadgroup tiles (shrinking SMEM from `31.7 KB` -> `12.8 KB` for `2x` core occupancy), adopting causal-balanced grid ordering (`kb`/`raw_qb` outer, head inner), and specializing `2x2` tiles per simdgroup (`16` rows/sg) for `dkdv (D=64)` and `dq (D=64, 128)` produced a **1.35x–1.72x** speedup while maintaining `<= 1–2` FP16 ULPs vs full FP32 `P/dS` and passing the alternating `+64/-64` FP16 large-cancellation trap:

| Shape (`H x N x D`) | Initial (f32 P/dS) GPU | v2 `nsg=4 step=16` GPU | v2 `nsg=4 step=32` GPU | v2 `nsg=8 step=16` GPU | Final (`dkdv_2x/1x + dq_2x`) GPU |
|---|---:|---:|---:|---:|---:|
| `8x512x128` | `1.12 ms` (`1.20 TF`) | `0.817 ms` (`1.64 TF`) | `1.056 ms` (`1.27 TF`) | `1.135 ms` (`1.18 TF`) | **`0.55 ms` warm (`2.4 TF`)** |
| `8x1024x128` | `2.218 ms` (`2.42 TF`) | `1.547 ms` (`3.47 TF`) | `2.175 ms` (`2.47 TF`) | `1.751 ms` (`3.07 TF`) | **`1.543 ms` (`3.48 TF` ideal / `4.87 TF` actual)** |
| `8x2048x128` | `7.665 ms` (`2.80 TF`) | `5.630 ms` (`3.81 TF`) | `7.957 ms` (`2.70 TF`) | `5.772 ms` (`3.72 TF`) | **`5.332 ms` (`4.03 TF` ideal / `5.64 TF` actual)** |
| `4x4096x64` | `6.052 ms` (`3.55 TF`) | `4.822 ms` (`4.45 TF`) | `5.401 ms` (`3.98 TF`) | `4.922 ms` (`4.36 TF`) | **`4.518 ms` (`4.75 TF` ideal / `6.65 TF` actual)** |

---

### 2.4 Fused RMSNorm Backward & SwiGLU Backward Shootouts

- **RMSNorm Backward (`gpu.train.rmsnorm_bwd.f16`):** Moving from 1 `vec<half, 8>` per thread (`tg=512/1024`) to **`rmsnorm_bwd_4vec_f16`** (`4 x vec<half, 8> = 32` halfs/thread, `tg=128` for `D=4096` and `tg=256` for `D=8192`, `n_parts=80`) paired with **`rmsnorm_bwd_dw_reduce_f4`** on padded `part_dw` stride (`((dim + 15) & ~15) + 16`, breaking 16 KB power-of-2 L1/L2 set-aliasing) raised GPU bandwidth dramatically:
  - `1024x4096`: `272.3 us` (`92.5 GB/s`) -> **`74.7 us` (`337.1 GB/s`, L2/SLC resident!)** — `1024x4096` end-to-end `bm vs` jumped from `0.93x` -> **`1.76x`**!
  - `4096x4096`: `1002.6 us` (`100.4 GB/s`) -> **`420.5 us` (`239.4 GB/s`)**!
  - `4096x8192`: `1706.4 us` (`118.0 GB/s`) -> **`880.8 us` (`228.6 GB/s`)**!
  - `8192x4096`: `854.2 us` (`235.7 GB/s`) -> **`849.2 us` (`237.1 GB/s`)**!
- **SwiGLU Backward (`gpu.train.swiglu_bwd.f16`):** Upgrading from 8-byte `half4` to 16-byte coalesced **`swiglu_bwd_f16_vec8`** (`vec<half, 8>`) pushed pure GPU bandwidth to **`238.9–252.5 GB/s`** (`5.77x–6.15x` over `MPSGraph`).

---

## 3. Official Head-to-Head `bm vs` Results (`--reps 12 --sweeps 5 --cold`)

Every entry below was measured with `bm vs --reps 12 --sweeps 5 --cold` (5 alternating sweeps × 12 reps, both hot and cold modes, symmetric `MTLSharedEvent` `.ev` spin-wait eligible on both sides, zero copies or allocations inside timing, and 100%-element pure-double verification `bound=acc_f32` on both sides). All **`12/12`** `--corrupt ours` and `--corrupt base` checks returned `rc=1`.

| Case | Size | Apple Fastest Passing | Base Hot | Ours Hot | **Hot Ratio** | Sweep Range | **Cold Ratio** | Ours BW / Rate | Check |
|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `gpu.train.xent.f16` | `64x128256` | `mpsg.auto.exL0.ev` | `947.4 us` | `239.7 us` | **`3.95x`** | `3.87–4.04` | **`3.74x`** | `137 GB/s` (`205` actual) | pass |
| `gpu.train.xent.f16` | `256x128256` | `mpsg.man.L1.ev` | `3576.7 us` | `885.7 us` | **`4.04x`** | `3.98–4.04` | **`3.96x`** | `148 GB/s` (`223` actual) | pass |
| `gpu.train.xent.f16` | `512x128256` | `mpsg.man.L1.ev` | `7126.8 us` | `1739.2 us` | **`4.10x`** | `4.07–4.12` | **`4.08x`** | `151 GB/s` (`227` actual) | pass |
| `gpu.train.xent.f16` | `1024x32000` | `mpsg.man.exL0.ev` | `3586.6 us` | `800.2 us` | **`4.48x`** | `4.45–4.51` | **`4.43x`** | `164 GB/s` (`246` actual) | pass |
| `gpu.train.adamw.f32` | `1048576` | `vdsp.10c` | `177.6 us` | `140.5 us` | **`1.26x`** | `0.93–1.51` | **`1.15x`** | `209 GB/s` (91.3% roof) | pass |
| `gpu.train.adamw.f32` | `8388608` | `mpsg.exL0.ev` | `2004.8 us` | `1039.5 us` | **`1.93x`** | `1.89–2.02` | **`1.92x`** | `226 GB/s` (98.7% roof) | pass |
| `gpu.train.adamw.f32` | `33554432` | `mpsg.L1.ev` | `8017.9 us` | `3849.2 us` | **`2.08x`** | `2.06–2.10` | **`2.09x`** | `244 GB/s` (106.6% roof) | pass |
| `gpu.train.adamw.f32` | `67108864` | `mpsg.L0` / `.ev` | `15942.9 us` | `7538.3 us` | **`2.12x`** | `2.11–2.15` | **`2.11x`** | `249 GB/s` (108.8% roof) | pass |
| `train.hetero.adamw.f32` | `8388608` | `mpsg.exL1.ev` | `2023.8 us` | `894.4 us` | **`2.26x`** | `2.21–2.44` | **`2.26x`** | **`263 GB/s` (114.7% roof)** | pass |
| `train.hetero.adamw.f32` | `16777216` | `mpsg.L1.ev` | `3948.0 us` | `1788.2 us` | **`2.21x`** | `2.18–2.24` | **`2.23x`** | **`263 GB/s` (114.7% roof)** | pass |
| `train.hetero.adamw.f32` | `33554432` | `mpsg.exL1.ev` | `7971.7 us` | `3660.4 us` | **`2.18x`** | `2.16–2.19` | **`2.20x`** | **`257 GB/s` (112.1% roof)** | pass |
| `train.hetero.adamw.f32` | `67108864` | `mpsg.exL0.ev` | `15913.6 us` | `7403.1 us` | **`2.15x`** | `2.12–2.17` | **`2.16x`** | **`254 GB/s` (110.8% roof)** | pass |
| `gpu.train.sdpa_bwd.f16` | `8x512x128` | `mpsg.man16.exL1.ev` | `648.7 us` | `605.6 us` | **`1.07x`** | `1.04–1.10` | **`1.03x`** | `2.22 TF` (`3.10 TF` act) | pass |
| `gpu.train.sdpa_bwd.f16` | `8x1024x128` | `mpsg.man16.exL0.ev` | `2039.8 us` | `1620.4 us` | **`1.26x`** | `1.24–1.27` | **`1.25x`** | `3.31 TF` (`4.64 TF` act) | pass |
| `gpu.train.sdpa_bwd.f16` | `8x2048x128` | `mpsg.man16.exL1.ev` | `7473.3 us` | `5438.4 us` | **`1.37x`** | `1.37–1.38` | **`1.37x`** | `3.95 TF` (`5.53 TF` act) | pass |
| `gpu.train.sdpa_bwd.f16` | `4x4096x64` | `mpsg.man32.L0.ev` | `9523.5 us` | `4643.6 us` | **`2.05x`** | `2.04–2.12` | **`2.05x`** | **`4.62 TF` (`6.47 TF` act)** | pass |
| `gpu.train.rmsnorm_bwd.f16` | `1024x4096` | `mpsg.man.L1.ev` | `324.6 us` | `184.6 us` | **`1.76x`** | `1.74–1.97` | **`1.72x`** | `136 GB/s` (59.6% roof) | pass |
| `gpu.train.rmsnorm_bwd.f16` | `4096x4096` | `mpsg.man.L1.ev` | `1240.5 us` | `518.5 us` | **`2.39x`** | `2.38–2.41` | **`2.29x`** | `194 GB/s` (84.8% roof) | pass |
| `gpu.train.rmsnorm_bwd.f16` | `4096x8192` | `mpsg.man.exL1.ev` | `2385.0 us` | `982.5 us` | **`2.43x`** | `2.42–2.46` | **`2.38x`** | `205 GB/s` (89.5% roof) | pass |
| `gpu.train.rmsnorm_bwd.f16` | `8192x4096` | `mpsg.man.exL0.ev` | `2371.7 us` | `947.5 us` | **`2.50x`** | `2.49–2.51` | **`2.45x`** | `213 GB/s` (92.8% roof) | pass |
| `gpu.train.swiglu_bwd.f16` | `1024x14336` | `mpsg.man.exL0.ev` | `3999.3 us` | `692.6 us` | **`5.77x`** | `5.71–5.80` | **`5.67x`** | `212 GB/s` (92.6% roof) | pass |
| `gpu.train.swiglu_bwd.f16` | `2048x14336` | `mpsg.auto.exL0.ev` | `8014.6 us` | `1332.1 us` | **`6.02x`** | `6.00–6.04` | **`5.96x`** | `220 GB/s` (96.2% roof) | pass |
| `gpu.train.swiglu_bwd.f16` | `4096x14336` | `mpsg.auto.exL0` | `15596.6 us` | `2615.5 us` | **`5.96x`** | `5.82–6.28` | **`5.87x`** | `224 GB/s` (98.0% roof) | pass |
| `gpu.train.swiglu_bwd.f16` | `4096x8192` | `mpsg.man.exL1` | `9288.6 us` | `1511.0 us` | **`6.15x`** | `6.05–6.20` | **`6.09x`** | `222 GB/s` (97.0% roof) | pass |

**Summary:** `24/24` hot wins and `24/24` cold wins (`1.07x–6.15x` hot, `1.03x–6.09x` cold), with `train.hetero.adamw.f32` beating both pure GPU and Apple on every size (`254–263 GB/s`).

---

## 4. 20-Shape `seed=98` Randomized Survey

To guard against overfitting to power-of-2 shapes, we generated 20 deterministic shapes with `random.Random(98)` spanning all 6 cases — including odd, prime, and ragged dimensions — and ran `bm vs --reps 5 --sweeps 1` on each:

| # | Case | Shape | Apple Winner | Base (us) | Ours (us) | **Ratio** | Ours GB/s | Check |
|---:|---|---|---|---:|---:|---:|---:|:---:|
| 1 | `gpu.train.xent.f16` | `230x37640` | `mpsg.man.exL1.ev` | `1033.0` | `223.3` | **`4.63x`** | `155.1` | pass |
| 2 | `gpu.train.xent.f16` | `262x94040` | `mpsg.auto.exL1.ev` | `2711.9` | `656.9` | **`4.13x`** | `150.0` | pass |
| 3 | `gpu.train.xent.f16` | `332x16237` | `mpsg.man.exL1.ev` | `712.3` | `224.2` | **`3.18x`** | `96.2` | pass |
| 4 | `gpu.train.xent.f16` | `251x117944` | `mpsg.auto.exL1.ev` | `3301.9` | `800.7` | **`4.12x`** | `147.9` | pass |
| 5 | `gpu.train.adamw.f32` | `1769809` | `vdsp.10c` | `367.0` | `254.5` | **`1.44x`** | `194.7` | pass |
| 6 | `gpu.train.adamw.f32` | `2001232` | `vdsp.10c` | `459.4` | `281.8` | **`1.63x`** | `198.8` | pass |
| 7 | `gpu.train.adamw.f32` | `27223144` | `mpsg.exL1.ev` | `6363.0` | `3104.6` | **`2.05x`** | `245.5` | pass |
| 8 | `train.hetero.adamw.f32` | `26442424` | `mpsg.L1.ev` | `6174.7` | `2826.3` | **`2.18x`** | `262.0` | pass |
| 9 | `train.hetero.adamw.f32` | `28430215` | `mpsg.exL0.ev` | `6631.5` | `3060.6` | **`2.17x`** | `260.1` | pass |
| 10 | `train.hetero.adamw.f32` | `9099023` | `mpsg.exL1.ev` | `2144.0` | `901.5` | **`2.38x`** | **`282.6`** | pass |
| 11 | `gpu.train.sdpa_bwd.f16` | `8x1364x64` | `mpsg.man16.exL1.ev` | `2450.4` | `1225.3` | **`2.00x`** | `9.2` | pass |
| 12 | `gpu.train.sdpa_bwd.f16` | `4x622x128` | `mpsg.man16.exL0.ev` | `694.9` | `710.9` | `0.98x` | `7.2` | pass |
| 13 | `gpu.train.sdpa_bwd.f16` | `4x1025x128` | `mpsg.man16.exL0.ev` | `1174.6` | `1064.8` | **`1.10x`** | `7.9` | pass |
| 14 | `gpu.train.sdpa_bwd.f16` | `4x2048x64` | `mpsg.man16.exL0.ev` | `2619.2` | `1402.0` | **`1.87x`** | `6.0` | pass |
| 15 | `gpu.train.rmsnorm_bwd.f16` | `4935x1447` | `mpsg.man.L0.ev` | `726.8` | `657.9` | **`1.10x`** | `65.1` | pass |
| 16 | `gpu.train.rmsnorm_bwd.f16` | `3677x4096` | `mpsg.man.exL0` | `1247.0` | `486.4` | **`2.56x`** | `185.8` | pass |
| 17 | `gpu.train.rmsnorm_bwd.f16` | `1972x3891` | `mpsg.man.exL1.ev` | `830.9` | `634.6` | **`1.31x`** | `72.6` | pass |
| 18 | `gpu.train.swiglu_bwd.f16` | `1273x6144` | `mpsg.auto.exL0.ev` | `2098.2` | `400.6` | **`5.24x`** | `195.2` | pass |
| 19 | `gpu.train.swiglu_bwd.f16` | `3440x8129` | `mpsg.man.exL0.ev` | `8716.2` | `1249.7` | **`6.97x`** | `223.8` | pass |
| 20 | `gpu.train.swiglu_bwd.f16` | `2735x8192` | `mpsg.man.exL1.ev` | `6049.3` | `1020.8` | **`5.93x`** | `219.5` | pass |

`20/20` passed 100%-element pure-double checks (`bad=0, nf=0`), winning `19/20` shapes (`0.98x–6.97x`, with the single `0.98x` virtual tie at small `4x622x128` where `MPSGraph`'s `3 MB` `O(N^2)` buffers fit inside L2 cache).

---

## 5. Sustained 30-Second Thermal Holds

Back-to-back 30-second continuous loops measuring early (`t in [1s, 6s]`) vs late (`t in [25s, 30s]`) median latency and sustained retention (`kept = early_ms / late_ms`):

| Workload | Calls | Elapsed | Early Median | Late Median | Sustained Median | `kept` |
|---|---:|---:|---:|---:|---:|---:|
| `gpu.train.xent.f16 512x128256` | `17,233` | `30.0 s` | `1.736 ms` (`151.34 GB/s`) | `1.744 ms` (`150.62 GB/s`) | `1.738 ms` (`151.11 GB/s` / `226.7 GB/s` DRAM) | **`0.9952`** |
| `train.hetero.adamw.f32 67108864` | `3,997` | `30.0 s` | `7.490 ms` (`250.88 GB/s`) | `7.500 ms` (`250.55 GB/s`) | `7.494 ms` (`250.75 GB/s`, 109.5% roof) | **`0.9987`** |
| `gpu.train.sdpa_bwd.f16 8x2048x128` | `5,509` | `30.0 s` | `5.446 ms` (`3.94 TFLOPS`) | `5.447 ms` (`3.94 TFLOPS`) | `5.447 ms` (`3.94 TFLOPS` / `5.52` actual) | **`1.0000`** |

Zero measurable thermal throttling across 90 seconds of continuous GPU and whole-machine GPU+CPU saturation.
