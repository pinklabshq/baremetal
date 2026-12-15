# Whole-Machine Baremetal N-D Tensor Algebra, Zero-Copy Permute, Batched Strided GEMM & Einsum (`tensor`)

Pure C11, Objective-C, and Metal N-D tensor algebra engine for Apple M4 Pro (`Mac16,7`: 10 P-cores + 4 E-cores with Dual-SME2, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU and `247 GB/s` GPU streaming references, macOS 27.2 `26B123`). `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` — zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `BLAS`, or `LAPACK` symbols.

Public C11 header: `include/baremetal/tensor.h` (passes `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` without Objective-C or Metal headers). Implementations: `src/cpu_tensor.c` (`-mcpu=apple-m4`, `0` SVE outside streaming mode) and `src/gpu_tensor.m` (`MTLMathModeSafe`). Tests: `tests/test_tensor.m`. Benchmarks: `tools/bm/vs_tensor.m`.

## Architecture

### 1. General 1D..8D Strided Permute & Transpose (`bm_{cpu,gpu}_tensor_permute_{f32,f16,f64}`, + `_encode`)

Permutes arbitrary `1D..8D` tensors with explicit or tightly packed input/output strides (`NHWC <-> NCHW`, `[B, H, T, D] <-> [B, T, H, D]`, scientific 4D/5D transposes) after automatic contiguous-axis collapse: adjacent axes whose permuted input and output strides remain contiguous fuse into fewer effective dimensions before dispatch, turning identity permutations into streaming copies and inner-contiguous 4D transposes into coalesced vector moves.

- **CPU (`src/cpu_tensor.c`):** 10-core persistent pool executing cache-blocked NEON `4×4` (`vtrn`/`vzip` for `f32`/`f64`) and `8×8` (`f16`) tile transposes plus streaming row-block copies for contiguous inner extents, hitting `634 GB/s` in L2 on cache-resident 4D FP64 transposes.
- **Metal GPU (`src/gpu_tensor.m`, `MTLMathModeSafe`):**
  - `perm_copy_1d_{f32,f16,f64}` for collapsed 1D streaming copies.
  - `perm_bhtd_{f32,f16,f64}` for inner-contiguous `[outer..., T, H, D]` transposes: orients `(T, H)` so `is_t <= is_h`, maps simdgroups across `(h, d4)`, and unrolls 4 contiguous `float4`/`half4`/`uint2` loads and stores along `t`, reaching **`204.5 GB/s`** (`82.8%` of GPU STREAM, `1.22×` faster than 10-core GCD and `1.25–2.14×` faster than `MPSGraph`).
  - `perm_mat2d_{f32,f16,f64}` bank-conflict-free `32×32` threadgroup-shared padded transpose (`+1` stride = `33` elements/row) for strided 2D/batched swaps where the innermost axis changes.
  - `perm_gen_{f32,f16,f64}` general `1D..8D` strided fallback for arbitrary non-collapsible axis orders.
- **Whole-machine `BM_TENSOR_HETERO`:** Strict 128-byte cache-line-disjoint outer-dimension slab split across the 20-core Metal GPU and 10 P-cores, verifying a non-interleaved outermost output axis (`orig_out0_outermost`) and 128B-aligned slab boundaries (`cacheline_step_u64` + aligned `[min_g, max_g]` clamps) with shape-key-aware `cal_wait` (`tr->key != key || tr->calls < 4u`).

### 2. Batched & Broadcast Strided GEMM (`bm_{cpu,gpu}_tensor_bmm_{f32,f16,f64}`, + `_encode`)

Computes `C[b] = alpha * op(A[b]) * op(B[b]) + beta * C[b]` for `b = 0 .. batch - 1` with independent `lda`, `ldb`, `ldc`, and `stride_a`, `stride_b`, `stride_c` (where `stride_a == 0` or `stride_b == 0` broadcasts across batches without duplicating memory). Accumulates strictly in FP32 for `f32`/`f16` (`bound=acc_f32`) and FP64 for `f64` (`bound=acc_f64`).

- **CPU (`src/cpu_tensor.c`, Dual-SME2):**
  - Dynamic work-stealing across 10 P-cores: whole-batch tasks when `batch >= 2 * pcores`, cooperative row-slab tasks (`m_tiles > 1`) when `batch` is small so both SME2 clusters stay fully utilized with zero straggler tail.
  - Streaming SME2 microkernels (`sme_f32_row_strips` `32×32` `FMOPA.S`, `sme_f16_row_strips_acc` `32×32` widening `F16->F32` `FMOPA`, `sme_f64_row_strips` 8-tile `16×32` `FMOPA.D`) read non-transposed `B` panels directly when `ldb < 512` or `rows <= 128` (zero `pack_b` traffic), batch up to `256 KiB` of packed `A` strips (`m_blocks <= 16`) per streaming entry to cut `smstart`/`smstop` transitions by `4–8×`, and pack FP64 `A` in 8-column bursts to avoid power-of-2 L1D set conflicts.
  - Sustains **`941 GFLOP/s` FP64** (`1.138×` faster than 10-core `Accelerate cblas_dgemm`/`vDSP_mmulD`) with `max_err = 0.0`.
- **Metal GPU (`src/gpu_tensor.m`, `MTLMathModeSafe`):**
  - Single-dispatch 3D-grid `(tiles_swizzled, batch)` kernels using explicit named-scalar `simdgroup_float8x8` / `simdgroup_half8x8` accumulators (zero indexed `simdgroup_matrix` arrays), tile-swizzled L2 locality, and two-stage threadgroup double-buffering (`18.5 KiB` for `64×64×16`, `9.7 KiB` for `32×32×16`).
  - Dedicated zero-branch fast paths (`bmm_64x64_fast_f32`, `bmm_32x32_fast_f32`) for aligned `NN` `alpha=1, beta=0` shapes overlap 16-byte aligned `float4` device prefetches in registers with ping-pong `b0/b1` `simdgroup_multiply_accumulate` and direct `simdgroup_store` to `C`, sustaining **`5.05 TFLOP/s`** single-device GPU on `32x512x512x512`.
- **Whole-machine `BM_TENSOR_HETERO`:** Disjoint 128B-aligned batch-slab (or `batch == 1` row-slab) partition across 20-core Metal GPU + 10-core Dual-SME2 CPU, reaching **`7.43 TFLOP/s`** (`32x1024x1024x1024`) and **`7.09 TFLOP/s`** (`64x512x512x512`), beating Apple's fastest single-device `MPSGraph`/`MPSMatrixMultiplication`/`Accelerate` baselines by **`1.10–1.60×` hot** and **`1.07–1.89×` cold** on 3/4 shapes (and `0.997×` parity on `256x256^3`).

### 3. Fused Multi-Index Tensor Contraction / Einsum (`bm_{cpu,gpu}_tensor_contract_{f32,f64}`, + `_encode`)

Structured axis-label descriptor (`ndim_a`, `ndim_b`, `ndim_c`, `shape_a`, `shape_b`, `axes_a`, `axes_b`, `axes_c`, optional `batch_axes`/`contract_axes`) supporting canonical ML and scientific contractions (`bij,bjk->bik`, `bhqd,bhkd->bhqk`, `ijkl,klmn->ijmn`, `bijk,bjl->bilk`, scalar inner products `ndim_c == 0`).

- **Zero-copy stride folding:** Classifies each axis into `(batch, free_a, free_b, contract)` and checks whether `A`, `B`, and `C` already match canonical `[B, M, K]`, `[B, K, N]`, `[B, M, N]` (with optional `trans_a` / `trans_b`, swapped `C = op(B) * op(A)`, or semi-batch folding via `b_div` for patterns like `bijk,bjl->bilk`). When contiguous, executes directly via a single batched strided GEMM with zero temporary buffers.
- **General fallback:** Permutes only non-canonical inputs/outputs into scratch (CPU bounded pool or GPU per-slot `MTLSharedEvent` pool), contracts via BMM, and folds `beta * C` when `beta != 0`.

### 4. Fused Mode-`n` TTM & Single-Pass 3D MTTKRP (`bm_{cpu,gpu}_tensor_{ttm,mttkrp}_f32`, + `_encode`)

- **TTM (`Y = X x_mode U`):** Contracts an N-D tensor `X [outer, K_mode, inner]` with `U [R, K_mode]` without explicitly unfolding or transposing `X` in DRAM:
  - Mode `0` (`outer == 1`) and mode `ndim - 1` (`inner == 1`) lower directly to a single dense GEMM.
  - Interior modes pre-pack `U` once into `r_blocks` SME2 strips on CPU (single `smstart`/`smstop` across all `R` rows with direct-B reads of each `X[o]` slice) and dispatch broadcast-`A` (`stride_a == 0`) single-grid BMM on GPU.
  - Under `BM_TENSOR_HETERO`, beats 10-core `Accelerate cblas_sgemm` on **4/4 shapes hot (`1.09–1.49×`)** and **4/4 shapes cold (`1.01–1.14×`)** (and `4–15×` faster than `MPSGraph` / `MPS`).
- **3D MTTKRP (`M[i, r] = sum_{j,k} X[i, j, k] * B[j, r] * C[k, r]` across modes `0, 1, 2`):**
  - Eliminates the `O(I * J * K * R)` explicit Khatri-Rao product in DRAM by fusing the inner contraction (`T = X[i] * C`) in `simdgroup_float8x8` tiles with an immediate threadgroup Hadamard reduction against `B` in one pass.
  - Supports automatic `j_splits` parallelism (`mttkrp_reduce_f32`) when `I * ceil(R / br)` underfills the 20 GPU cores, plus compact `64×32` (`14.8 KiB` TG, 64 threads) and `64×64` (`18.5 KiB` TG, 128 threads) zero-branch fast paths.
  - Sustains **`2.34–2.65 TFLOP/s`** (`1.36–1.79×` faster than 10-core `Accelerate`, `2.32–2.84×` faster than `MPSGraph`) on DRAM-scale mode-0 tensors and **`2.02–4.54×`** on modes 1 and 2.

### 5. Safety & Resource Hygiene

- **Composable `_encode` APIs:** All 8 `bm_gpu_tensor_*_encode` functions accept element-aligned byte offsets on both `MTLStorageModeShared` and `MTLStorageModePrivate` buffers and chain cleanly inside a single caller `MTLCommandBuffer` with zero host waits. Temporary GPU scratch uses a per-slot `MTLSharedEvent` ring pool (`doneEvent` / `doneSig`) with **zero `[cb addCompletedHandler:...]`**, verified `0` TSan races under 4 concurrent CPU threads + 4 concurrent GPU/HETERO callers. Every spin-wait checks `cb.status == MTLCommandBufferStatusError`.
- **Private-buffer matrix:** `MTLStorageModePrivate` is rejected with `BM_ERR_ARG` on every active buffer slot under `BM_TENSOR_CPU` and `BM_TENSOR_HETERO`, and supported natively under `BM_TENSOR_GPU`, `BM_TENSOR_AUTO` (routes GPU-native ops to GPU), and every `_encode` API.
- **Bounds & cleanup:** CPU global scratch pool is capped at `32 MiB` with `__attribute__((destructor))` cleanup; GPU pipeline init rolls back via `clear_tensor_cache()` on partial failure; every fixed-stride kernel verifies `pso.maxTotalThreadsPerThreadgroup >= want` (returning `BM_ERR_UNSUPPORTED` before opening an encoder); reused scratch buffers allocate `max(grid_a, grid_b)` bytes; no handle-shared dummy buffer is ever written.

## Head-to-Head `bm vs` Benchmarks (M4 Pro, `--cold`)

Every case pre-allocates all inputs, outputs, and Apple/GCD scratch strictly outside timing, races Apple's fastest verified public routines (`MPSMatrixMultiplication`, `MPSGraph` `L1/L0/exL1/exL0 + .ev` symmetric `MTLSharedEvent` spin-wait, and `1T`/`10c`/`B-way` `Accelerate` `cblas_sgemm`/`cblas_dgemm`/`vDSP`/`GCD`), verifies **100% of output elements** on both sides against a pure-`double` CPU reference (`check=pass`), and fails (`rc=1`) on **`12/12`** `--corrupt ours|base` probes.

| Case | Size | Fastest Apple Base (Hot) | Base Hot | Ours Hot | Hot Ratio | Cold Ratio | Ours Rate | CPU Time (Base / Ours) | Accuracy (`ours`) |
|---|---|---|---|---|---|---|---|---|---|
| `gpu.tensor.permute.f32` | `64x32x64x128` | `gcd.10c.t` | `802.5 us` | `657.3 us` | **`1.221×`** | `0.944×` | `204.2 GB/s` | `6.85 / 0.71 ms` (`9.6×` less) | `mism=0` (`exact`) |
| `gpu.tensor.permute.f32` | `32x16x128x128` | `gcd.10c` | `224.3 us` | `381.4 us` | `0.588×` | `0.558×` | `176.0 GB/s` | `1.82 / 0.44 ms` (`4.2×` less) | `mism=0` (`exact`; `2.06×` vs `MPSGraph`) |
| `gpu.tensor.permute.f32` | `16x64x128x64` | `gcd.10c` | `237.5 us` | `379.7 us` | `0.625×` | `0.496×` | `176.7 GB/s` | `1.93 / 0.43 ms` (`4.4×` less) | `mism=0` (`exact`; `1.92×` vs `MPSGraph`) |
| `gpu.tensor.permute.f32` | `64x16x256x64` | `gcd.10c` | `554.5 us` | `656.4 us` | `0.845×` | `0.824×` | `204.5 GB/s` | `5.23 / 0.71 ms` (`7.3×` less) | `mism=0` (`exact`; `1.25×` vs `MPSGraph`) |
| `gpu.tensor.bmm.f32` | `64x256x256x256` | `cblas.bway` | `613.3 us` | `548.9 us` | **`1.117×`** | `0.981×` | `3.91 TF/s` | `6.99 / 0.64 ms` (`10.9×` less) | `max=7.89e-8` (`1.30×` vs `MPSGraph`) |
| `gpu.tensor.bmm.f32` | `128x128x128x128` | `cblas.bway` | `202.3 us` | `585.8 us` | `0.345×` | `0.334×` | `0.92 TF/s` | `1.77 / 0.66 ms` (`2.7×` less) | `max=6.59e-8` (L2-hot CPU + GPU DVFS) |
| `gpu.tensor.bmm.f32` | `32x512x512x512` | `mpsg.L1` | `1.519 ms` | `1.700 ms` | `0.894×` | `0.891×` | `5.05 TF/s` | `0.13 / 1.76 ms` | `max=8.74e-8` (`1.26×` vs `mps.bmm`) |
| `gpu.tensor.bmm.f32` | `256x64x64x64` | `cblas.10c` | `97.0 us` | `267.5 us` | `0.363×` | `0.377×` | `0.50 TF/s` | `0.46 / 0.30 ms` (`1.5×` less) | `max=7.37e-8` (L2-hot CPU + GPU DVFS) |
| `tensor.hetero.bmm.f32` | `64x512x512x512` | `mpsg.exL0.ev` | `2.771 ms` | `2.424 ms` | **`1.143×`** | **`1.113×`** | **`7.09 TF/s`** | `2.85 / 22.43 ms` | `max=8.08e-8` (`acc_f32`) |
| `tensor.hetero.bmm.f32` | `128x256x256x256` | `mpsg.exL1` | `1.208 ms` | `752.6 us` | **`1.605×`** | **`1.890×`** | **`5.71 TF/s`** | `0.14 / 7.10 ms` | `max=9.95e-8` (`acc_f32`) |
| `tensor.hetero.bmm.f32` | `256x256x256x256` | `mpsg.exL0` | `1.643 ms` | `1.648 ms` | `0.997×` | `0.995×` | **`5.21 TF/s`** | `0.15 / 15.73 ms` | `max=8.99e-8` (`1.63×` vs `cblas.bway`) |
| `tensor.hetero.bmm.f32` | `32x1024x1024x1024` | `mpsg.exL0.ev` | `10.139 ms` | `9.247 ms` | **`1.096×`** | **`1.068×`** | **`7.43 TF/s`** | `10.22 / 82.67 ms` | `max=9.48e-8` (`acc_f32`) |
| `cpu.tensor.bmm.f64` | `32x256x256x256` | `cblas.bway` | `1.150 ms` | `1.166 ms` | `0.986×` | `0.991×` | `921 GF/s` | `13.41 / 11.20 ms` (`16%` less) | `max=0` (`acc_f64`) |
| `cpu.tensor.bmm.f64` | `64x128x128x128` | `cblas.10c` | `342.3 us` | `344.0 us` | `0.995×` | `0.992×` | `780 GF/s` | `2.35 / 3.51 ms` | `max=0` (`acc_f64`) |
| `cpu.tensor.bmm.f64` | `16x512x512x512` | `cblas.10c` | `5.193 ms` | `4.565 ms` | **`1.138×`** | **`1.063×`** | **`941 GF/s`** | `36.55 / 43.12 ms` | `max=0` (`acc_f64`) |
| `cpu.tensor.bmm.f64` | `128x128x128x128` | `cblas.bway` | `623.2 us` | `659.2 us` | `0.945×` | `0.932×` | `815 GF/s` | `7.20 / 7.34 ms` | `max=0` (`acc_f64`) |
| `gpu.tensor.mttkrp.f32` | `128x128x128x64` | `accel.10c` | `120.5 us` | `333.3 us` | `0.362×` | `0.343×` | `0.81 TF/s` | `0.96 / 0.38 ms` (`2.5×` less) | `max=3.24e-6` (`1.44×` vs `MPSGraph`) |
| `gpu.tensor.mttkrp.f32` | `256x128x128x64` | `accel.10c` | `239.6 us` | `528.8 us` | `0.453×` | `0.386×` | `1.01 TF/s` | `1.80 / 0.54 ms` (`3.3×` less) | `max=3.45e-6` (`1.44×` vs `MPSGraph`) |
| `gpu.tensor.mttkrp.f32` | `256x256x128x64` | `accel.10c` | `552.5 us` | `405.5 us` | **`1.362×`** | `0.557×` | **`2.65 TF/s`** | `3.81 / 0.50 ms` (`7.6×` less) | `max=5.68e-6` (`2.32×` vs `MPSGraph`) |
| `gpu.tensor.mttkrp.f32` | `256x256x256x32` | `accel.10c` | `821.7 us` | `458.4 us` | **`1.793×`** | `0.817×` | **`2.34 TF/s`** | `6.33 / 0.54 ms` (`11.7×` less) | `max=1.15e-5` (`2.84×` vs `MPSGraph`) |
| `tensor.hetero.ttm.f32` | `64x128x128x64` | `cblas.10c` | `67.0 us` | `44.9 us` | **`1.493×`** | **`1.136×`** | `2.99 TF/s` | `0.37 / 0.21 ms` (`1.8×` less) | `max=7.50e-8` (`6.0×` vs `MPSGraph`) |
| `tensor.hetero.ttm.f32` | `128x128x128x64` | `cblas.10c` | `108.7 us` | `85.2 us` | **`1.276×`** | **`1.113×`** | `3.15 TF/s` | `0.78 / 0.36 ms` (`2.1×` less) | `max=6.93e-8` (`4.8×` vs `MPSGraph`) |
| `tensor.hetero.ttm.f32` | `128x256x128x64` | `cblas.10c` | `189.4 us` | `164.8 us` | **`1.150×`** | **`1.048×`** | `3.26 TF/s` | `1.49 / 1.02 ms` (`1.5×` less) | `max=6.54e-8` (`2.5×` vs `MPSGraph`) |
| `tensor.hetero.ttm.f32` | `64x256x256x64` | `cblas.10c` | `180.6 us` | `165.1 us` | **`1.094×`** | **`1.011×`** | `3.26 TF/s` | `1.49 / 1.22 ms` (`1.2×` less) | `max=6.37e-8` (`1.6×` vs `MPSGraph`) |

### Performance Analysis & Honest Tradeoffs

1. **Whole-machine `BM_TENSOR_HETERO` wins across DRAM- and compute-bound regimes:**
   - `tensor.hetero.ttm.f32` wins **4/4 hot (`1.094–1.493×`)** and **4/4 cold (`1.011–1.136×`)** against 10-core `Accelerate cblas_sgemm` (`1.6–6.0×` against `MPSGraph` and `9–42×` against `MPSMatrixMultiplication`) while using `1.2–2.1×` less CPU time.
   - `tensor.hetero.bmm.f32` peaks at **`7.43 TFLOP/s`** (`32x1024^3`) and **`7.09 TFLOP/s`** (`64x512^3`), beating Apple's fastest single-device `MPSGraph`/`MPS` baseline by **`1.096–1.605×` hot** and **`1.068–1.890×` cold** on 3/4 shapes and matching `mpsg.exL0` within `0.3%` (`0.997×`) on `256x256^3` (where `256x256^3` sits at the transition between memory-bandwidth-limited `64×64` tiles and CPU/GPU DRAM contention).
2. **Where CPU L2 residency and GPU DVFS favor CPU over GPU-only:**
   - On M4 Pro, the two P-clusters hold `32 MiB` of aggregate L2 cache (`16 MiB`/cluster). On `32 MiB` permutes (`32x16x128x128`, `16x64x128x64`), 10-core `gcd.10c` reads and writes out of L2 at `282–299 GB/s` (`> 229 GB/s` DRAM STREAM), whereas Metal GPU always streams through unified memory (`176 GB/s`) plus command-buffer commit latency; our GPU permute still beats **every `MPSGraph` variant by `1.25–2.14×`** across all 4 shapes and beats `gcd.10c.t` (`1.221×`, `204.2 GB/s`) once the working set hits `128 MiB` (`64x32x64x128`).
   - Similarly, on small batched GEMMs (`128x128^3` = `8 MiB` output, `256x64^3` = `4 MiB` output) and small MTTKRPs (`128x128x128x64` = `8 MiB`, `256x128x128x64` = `16 MiB`), L2-resident 10-core `Accelerate` finishes in `97–240 us` with zero GPU commit cost. In `bm vs` alternating blocks, macOS GPU DVFS also downclocks between CPU turns on sub-`500 us` GPU bursts (notice `gpu.tensor.mttkrp.f32 256^3x32` runs `458 us` in alternating `bm vs`, `994 us` under 100 us cold sleep, and `423 us` / `2.54 TFLOP/s` during a steady 30-second hold). Callers wanting automatic device selection should use `BM_TENSOR_AUTO` or `BM_TENSOR_HETERO`.
3. **Dual-SME2 FP64 BMM:**
   - Batching packed `A` strips into multi-block streaming calls (`m_blocks <= 16`) plus direct-B reads and 8-column `pack_a_f64` drives `16x512x512x512` to **`941 GFLOP/s` (`1.138×` hot, `1.063×` cold)** and matches `Accelerate cblas_dgemm` within `0.5–1.4%` on `64x128^3` and `32x256^3` (using `16%` less total CPU time on `32x256^3`). On `128x128^3` (`0.945×`), 128 small matrices experience slight per-task Dual-SME2 streaming entry arbitration across 5 P-cores per cluster.

## 20-Shape Deterministic Random Survey (`seed = 109`)

Twenty shapes generated deterministically with SplitMix64 (`seed = 109`) covering aligned and odd ragged dimensions, non-trivial 4D/5D permutations, broadcast `stride_a = 0` + `trans_b` + `alpha/beta` BMM, FP16/FP32/FP64 dtypes, zero-copy & general einsum contractions, 3D/4D TTM across modes `1, 2`, and 3D MTTKRP across modes `0, 1, 2` against 10-core `Accelerate`/`GCD` baselines (`20/20 PASS`):

| # | Family | Mode | Dtype | Shape / Contraction | Ours Perf | Base (`us`) | Ours (`us`) | Ratio | Max Error | Check |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `permute` | `GPU` | `f32` | `33x15x61x79 [0,2,1,3]` | `58.2 GB/s` | `112.8` | `328.1` | `0.34×` | `0.0e+00` | PASS |
| 2 | `permute` | `HETERO` | `f32` | `31x25x38x41 [0,3,1,2]` | `32.0 GB/s` | `300.4` | `301.6` | `1.00×` | `0.0e+00` | PASS |
| 3 | `permute` | `GPU` | `f16` | `4x13x18x19x25 [0,3,1,4,2]` | `5.8 GB/s` | `203.3` | `308.5` | `0.66×` | `0.0e+00` | PASS |
| 4 | `permute` | `CPU` | `f64` | `12x19x48x48 [2,0,3,1]` | **`634.3 GB/s`** | `143.6` | `13.3` | **`10.84×`** | `0.0e+00` | PASS |
| 5 | `bmm` | `GPU` | `f32` | `39x256x288x224` | `2.50 TF/s` | `388.5` | `515.3` | `0.75×` | `0.0e+00` | PASS |
| 6 | `bmm` | `HETERO` | `f32` | `54x384x384x384` | **`6.35 TF/s`** | `1768.5` | `963.2` | **`1.84×`** | `0.0e+00` | PASS |
| 7 | `bmm` | `GPU` | `f32` | `38x149x161x144 bcast+tb` | `754.7 GF/s` | `227.5` | `347.9` | `0.65×` | `4.8e-07` | PASS |
| 8 | `bmm` | `GPU` | `f16` | `36x208x192x272` | `1.43 TF/s` | `244.5` | `545.4` | `0.45×` | `7.8e-03` | PASS |
| 9 | `bmm` | `CPU` | `f64` | `18x234x211x258` | **`802.7 GF/s`** | `582.7` | `571.3` | **`1.02×`** | `0.0e+00` | PASS |
| 10 | `einsum` | `GPU` | `f32` | `bhqd,bhkd->bhqk 6x8x256x64` | `758.7 GF/s` | `157.1` | `530.7` | `0.30×` | `0.0e+00` | PASS |
| 11 | `einsum` | `HETERO` | `f32` | `bij,bjk->bik 35x320x320x320` | **`3.97 TF/s`** | `639.8` | `578.0` | **`1.11×`** | `0.0e+00` | PASS |
| 12 | `einsum` | `GPU` | `f32` | `ijkl,klmn->ijmn 384x256*384` | `417.8 GF/s` | `40.9` | `180.7` | `0.23×` | `0.0e+00` | PASS |
| 13 | `einsum` | `CPU` | `f64` | `bijk,bjl->bilk 9x19x23x29x17` | `51.0 GF/s` | `37.6` | `76.0` | `0.50×` | `0.0e+00` | PASS |
| 14 | `ttm` | `HETERO` | `f32` | `83x144x144 m=1 R=64` | **`3.15 TF/s`** | `107.7` | `69.9` | **`1.54×`** | `0.0e+00` | PASS |
| 15 | `ttm` | `GPU` | `f32` | `52x139x109 m=2 R=72` | `295.7 GF/s` | `115.4` | `383.7` | `0.30×` | `0.0e+00` | PASS |
| 16 | `ttm` | `HETERO` | `f32` | `8x16x97x109 m=2 R=50` | **`2.15 TF/s`** | `104.0` | `62.8` | **`1.66×`** | `0.0e+00` | PASS |
| 17 | `mttkrp` | `GPU` | `f32` | `256x192x192 R=32 m=0` | `1.01 TF/s` | `374.3` | `600.6` | `0.62×` | `9.1e-06` | PASS |
| 18 | `mttkrp` | `HETERO` | `f32` | `164x156x133 R=42 m=0` | **`1.50 TF/s`** | `194.2` | `190.6` | **`1.02×`** | `4.9e-06` | PASS |
| 19 | `mttkrp` | `GPU` | `f32` | `160x163x141 R=48 m=1` | `229.3 GF/s` | `6992.8` | `1539.2` | **`4.54×`** | `2.4e-06` | PASS |
| 20 | `mttkrp` | `GPU` | `f32` | `159x189x190 R=48 m=2` | `173.3 GF/s` | `6401.4` | `3163.0` | **`2.02×`** | `4.8e-06` | PASS |

## 30-Second Sustained Thermal Holds

Continuous 30.0-second execution after a 1.0-second warm-up across whole-machine, GPU-only, and Dual-SME2 CPU workloads, binned in 5-second intervals with post-hold pure-`double` verification:

| Workload | Iterations (30s) | Start (0–5s) | End (25–30s) | 30s Mean | Kept (`end/start`) | 5-Second Buckets | Check |
|---|---:|---:|---:|---:|---:|---|---|
| `tensor.hetero.bmm.f32` (`64x512x512x512`) | `12,233` | `7.08 TF/s` | `6.94 TF/s` | **`7.00 TF/s`** | **`0.980`** | `[7.08, 7.04, 7.03, 6.99, 6.95, 6.94]` | PASS |
| `gpu.tensor.permute.f32` (`64x32x64x128`) | `45,119` | `201.80 GB/s` | `201.79 GB/s` | **`201.86 GB/s`** | **`1.000`** | `[201.80, 202.00, 201.93, 201.91, 201.72, 201.79]` | PASS |
| `cpu.tensor.bmm.f64` (`16x512x512x512`) | `6,508` | `931.66 GF/s` | `933.66 GF/s` | **`931.67 GF/s`** | **`1.002`** | `[931.66, 931.35, 931.60, 932.19, 929.57, 933.66]` | PASS |
| `gpu.tensor.mttkrp.f32` (`256x256x256x32`) | `70,919` | `2.55 TF/s` | `2.53 TF/s` | **`2.54 TF/s`** | **`0.994`** | `[2.55, 2.54, 2.54, 2.54, 2.53, 2.53]` | PASS |

All four sustained holds retain **`98.0%–100.2%`** of initial throughput across 30 seconds with zero correctness drift (`check=PASS`).

## Verification

- **Build configurations (`0` warnings, `-Wall -Wextra -Werror`):** Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`, `halt_on_error=1`), and TSan (`-DBM_SANITIZE=thread`, `halt_on_error=1`, `0` data races under 4-thread CPU + 4-caller GPU/HETERO stress).
- **Strict C11 header:** `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only -Iinclude include/baremetal/tensor.h` and `include/baremetal/baremetal.h` pass cleanly without Objective-C or Metal headers.
- **Streaming-mode safety (`tests/check_streaming.sh`):** `0` SVE instructions outside streaming mode across `build/libbaremetal.dylib` (120 streaming functions), `build/bm` (6 streaming functions), and `build/tests/test_tensor` (0 streaming functions).
- **Apple-compute-free `libbaremetal.dylib` (`otool -L`):** Zero links to `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `BLAS`, or `LAPACK`.
- **Correctness & isolation (`tests/test_tensor.m`):** 1D..8D permute bijections & stride-collapse checks, FP32/FP16/FP64 BMM with `stride=0` broadcast & odd ragged dimensions, einsum/TTM/MTTKRP all modes against pure-`double` references, extreme `0.01`/`0.99` hetero splits on odd ragged batches/outer dims, `0xA5` offset guard canaries placed immediately at `off + documented_bytes` on every public `_encode` API chained inside a single `MTLCommandBuffer`, full every-slot `MTLStorageModePrivate` rejection/acceptance matrix, Apple `MPSGraph`/`Accelerate` parity, and `12/12` `--corrupt ours|base` verification.
