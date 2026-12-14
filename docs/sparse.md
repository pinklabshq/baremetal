# Baremetal Sparse Linear Algebra (`CSR` & `BSR` on Metal GPU + CPU SME2/NEON)

Whole-machine, 100% Apple-compute-free sparse linear algebra for Apple Silicon
(measured on Apple M4 Pro, `Mac16,7`, 10 P-cores + 4 E-cores + dual SME2 +
20-core Metal GPU, macOS 27.2 `26B123`).

- **Public API:** [include/baremetal/sparse.h](../include/baremetal/sparse.h)
  (strict C11, zero Objective-C or Metal headers)
- **CPU Engine:** [src/cpu_sparse.c](../src/cpu_sparse.c) (10-core work-stealing
  NEON CSR `SpMV`/`SpMM` + dual-engine single-entry streaming SME2 `FMOPA` BSR
  `SpMM` with lock-free double-buffered async NEON `B`-packing)
- **GPU & Whole-Machine Engine:** [src/gpu_sparse.m](../src/gpu_sparse.m)
  (Metal GPU 3-bucket `CSR-Adaptive` + sub-simdgroup `CSR-Light` `SpMV`,
  coalesced `N`-tiled CSR `SpMM`, 24 code-generated named-scalar
  `simdgroup_matrix` BSR `SpMM` kernels, and exact NNZ-balanced
  `BM_SPARSE_HETERO` Metal GPU + CPU SME2 execution)
- **Tests:** [tests/test_sparse.m](../tests/test_sparse.m) (`test_sparse` +
  `sparse_hw`)
- **Benchmarks:** [tools/bm/vs_sparse.m](../tools/bm/vs_sparse.m) (`6` cases in
  `bm vs`)

`libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`,
`libobjc`, and `libSystem` — zero `Accelerate`, `MPS`, `MPSGraph`, `vDSP`,
`BLAS`, `LAPACK`, or `BNNS`. All `FP16` sparse paths accumulate strictly in
`float32` (`bound=acc_f32`), and `tests/check_streaming.sh` verifies `0` SVE
instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and
`tests/test_sparse`.

---

## 1. Formats, Modes, and API Guarantees

`bm_sparse_desc` supports two sparse storage layouts, three element types, and
four execution modes for `C = alpha * A * B + beta * C` (`n == 1` is `SpMV`):

| Dimension | Supported Values | Notes |
|---|---|---|
| `format` | `BM_SPARSE_CSR` (`block_size = 1`), `BM_SPARSE_BSR` (`block_size = 8, 16, 32`) | Each `BSR` block is stored row-major `[bs, bs]` densely in `values[blk * bs * bs]`. |
| `dtype` | `BM_SPARSE_F64` (CPU/`AUTO`), `BM_SPARSE_F32`, `BM_SPARSE_F16` (`acc_f32`) | `FP64` on `BM_SPARSE_GPU` or `BM_SPARSE_HETERO` returns `BM_ERR_UNSUPPORTED`. |
| `mode` | `BM_SPARSE_AUTO`, `BM_SPARSE_GPU`, `BM_SPARSE_CPU`, `BM_SPARSE_HETERO` | `MTLStorageModePrivate` buffers are accepted on `GPU`/`AUTO` and rejected (`BM_ERR_ARG`) on `CPU`/`HETERO`. |
| `nnz` | `>= 0` (including `nnz == 0` empty matrices and empty rows) | `beta == 0` never reads `C` (ignores `NaN` in `C`); duplicate or unsorted column indices in a row are handled cleanly. |
| Offsets & slicing | `bm_gpu_sparse_encode` supports 4-byte-aligned `b_off` / `c_off`; `bm_cpu_sparse_run_rows` slices `[row_start, row_start + row_count)` | Zero writes outside the target slice (verified with `0xA5` guard canaries). |

---

## 2. M4 Pro Hardware Ceilings & Design Physics

| Resource | Measured Ceiling | Role in Sparse BLAS |
|---|---|---|
| Unified Memory DRAM (`bm mem`, 10 P-cores) | `229 GB/s` | Governs large `CSR SpMV` (`12 B/nnz` FP64, `8 B/nnz` FP32; ~`0.17–0.25 FLOP/B`) |
| 20-core G16 Metal GPU DRAM / SLC | `230–257 GB/s` DRAM, `349 GB/s` SLC | `CSR SpMV` (`Private` matrix buffers via blit at `create`) |
| 20-core G16 GPU `simdgroup_matrix` FP16->FP32 | `~7.35 TFLOPS` effective sparse (`BSR 32x32`) | Explicit named scalar accumulators (`sum0_0..sum1_3`); zero spills |
| Dual SME2 `FMOPA` Engines (P0 + P1 clusters) | `~2.9–3.6 TFLOPS` effective sparse (`BSR 32x32`) | Single-entry streaming mode (`bm_sme_pool_run`) + L2-resident packed `B` |
| Whole-Machine `BM_SPARSE_HETERO` (GPU + SME2) | **`10.01 TFLOPS`** effective sparse (`BSR 32x32 FP16`) | Exact NNZ binary search on `row_ptr[]`, calibrated via `GPUStartTime`/`GPUEndTime` |
| Metal single-CB submit + `MTLSharedEvent` spin | `~75–85 us` host-to-GPU-to-host floor | Explains small-`SpMV` crossover where 10-core CPU NEON beats single-CB GPU |

---

## 3. Apple Sparse Baseline Findings & Kernel Shootouts

### 3.1 Apple `Accelerate` Sparse APIs (`<Accelerate/Accelerate.h>`)

Apple ships two distinct sparse linear algebra interfaces inside `Accelerate`,
and neither dominates across every shape — our `bm vs` harness races both
alongside dense `cblas_sgemm`, `MPSMatrixMultiplication`, and `MPSGraph`
(`L1`/`L0`/`executable` + symmetric `MTLSharedEvent` `.ev` spin-wait):

1. **`Sparse/BLAS/BLAS.h`** (`sparse_matrix_create_{float,double}`,
   `sparse_matrix_block_create_{float,double}`, `sparse_insert_row_*`,
   `sparse_insert_block_*`, `sparse_commit`,
   `sparse_matrix_vector_product_dense_*`, `sparse_matrix_product_dense_*`):
   - Multi-threaded across ~10–12 threads on M4 Pro; supports `CblasRowMajor`
     natively (zero layout penalty).
   - Accumulates `y += alpha * A * x` (`beta = 1` only; requires `memset(0)` for
     `beta = 0`).
   - On `32x32` native BSR `SpMM` (`4096x4096x4096`, 85% block-sparse), Apple's
     block-sparse `BLAS.h` achieves only `148–224 GFLOPS` (`136–144 ms`, 12
     threads — does not utilize SME2/AMX), making dense `cblas_sgemm`
     (`41.6–43.0 ms`) `3.3x` faster than Apple's own CPU block-sparse routine!
2. **`Sparse/Solve.h`** (`SparseMultiply` with `attributes.transpose = true` on
   CSC = zero-copy CSR, overwrites `y` without `memset`):
   - Trades wins with `BLAS.h` on `SpMV` (winning `16384x16384x32` and
     `65536x65536x32` on uniform matrices), but is single-threaded (`1.2–1.3
     GFLOPS`) on BSR `SpMM`.
3. **Dense GPU `MPSMatrixMultiplication` & `MPSGraph` (`L1`, `L0`, `exec`, `.ev`):**
   - On `CSR SpMM` (95% sparse) and `BSR 32x32 FP16 SpMM` (85% block-sparse),
     20-core GPU dense `MPS`/`MPSGraph` (`L0.ev` / `mps.mm.ev`) beats CPU
     `Accelerate Sparse BLAS` by `2x–8x`, so beating dense `MPS`/`MPSGraph` is
     the true bar for GPU and whole-machine sparse `SpMM`.

### 3.2 Key Architectural Shootouts & Ablations

1. **GPU CSR `SpMV` (Scalar vs Vector vs Merge-Path vs 3-Bucket `CSR-Adaptive` + `sub8`/`sub16`):**
   - *CSR-Scalar* (1 thread/row): `36–130 GB/s`, collapsing to `4.2 GB/s` on
     power-law hub matrices.
   - *Merge-Path* (serial per-thread IPT=8): `38 GB/s` due to uncoalesced
     per-thread `val`/`ci` accesses and global binary search — rejected.
   - *CSR-Vector* (32 threads/row): `243–300 GB/s` on banded/uniform matrices,
     but collapses to `34.9 GB/s` on power-law hubs.
   - **Winner (`src/gpu_sparse.m`):** Pre-indexed 3-bucket `CSR-Adaptive`
     (short `<= 8` scalar, medium `9..1024` sub-simdgroup `sub16` / `vec32`,
     long `> 1024` split into `2048`-nnz threadgroup chunks + deterministic
     segmented reduction with zero float atomics) combined with a direct
     indirection-free fast path (`sub8` for `avg_deg <= 20`, `sub16` for
     `<= 96`, `vec32` for `> 96`) and `MTLResourceStorageModePrivate` matrix
     buffers uploaded via a single blit at plan creation. `sub16` + `Private`
     improved `131072x131072x64` from `533 us` to `408–428 us` (`+30%`), and
     sustained `231.6 GB/s` (`127.9 us` GPU) on adversarial power-law
     `65536x65536x64` (`16` full-width `65536`-nnz hub rows + `128` `4096`-nnz
     medium hubs).
2. **CPU CSR `SpMV` (Static `bm_sme_pool_run` vs Work-Stealing `bm_pool_run`):**
   - Static 10-way partitioning on `bm_sme_pool_run` suffered `1.8x–2.2x` tail
     slowdowns whenever OS scheduling placed one helper onto an E-core or woke
     one worker late under `--cold`.
   - **Winner (`src/cpu_sparse.c`):** 40-chunk work-stealing via `bm_pool_run`
     (`QOS_CLASS_USER_INTERACTIVE` helpers, lock-free atomic wake, home-first
     contiguous chunks + back-stealing) with chunk-indexed boundary-row slots
     (`seg[2*c]`, `seg[2*c+1]`) merged left-to-right for bit-identical
     determinism. Eliminated straggler variance and achieved `6/6` hot wins and
     `6/6` cold wins on `cpu.spmv.f64`.
3. **GPU CSR `SpMM` (`BN = 32 / 64 / 128 / 256`):**
   - `simd_shuffle` broadcast of `(col, val)` across coalesced `float2`/`float4`
     `B` loads scaled from `214 GFLOPS` (`BN=32`) to `412 GFLOPS` (`BN=64`) to
     `760–788 GFLOPS` (`BN=128/256`). Adding 4x inner-loop unrolling to
     `spmm_bn64_f32` gained `+5%` on `16384x64x16384` (`4.13 ms -> 3.93 ms`).
4. **GPU BSR `SpMM` (1-Stage vs 2-Stage Named-Scalar `simdgroup_matrix`):**
   - All 24 kernels (`bs in {8, 16, 32}` x `BN in {32, 64}` x `{F32, F16}` x
     `{aligned, general}`) emit explicit named scalar
     `simdgroup_matrix<float, 8, 8>` accumulators (`sum0_0..sum1_3`) with zero
     indexed register arrays.
   - Single-stage threadgroup staging (`7–8 KiB` smem, higher occupancy) beat
     2-stage double buffering (`14.4 KiB` smem) across every tested `N =
     256..4096` (`6.83–7.35 TFLOPS`).
5. **CPU SME2 BSR `SpMM` (Unpacked `B` vs L2-Resident Packed `B` Async Ring):**
   - Reading unpacked `B` directly from SME2 hit severe 4/16 KiB L1D set
     aliasing at `N = 1024/4096` (`0.47–0.54 TFLOPS`).
   - Pre-packing `A` blocks at `create` + L2-resident (`<= 4 MiB`/slot) 2-slot
     double-buffered async NEON `B`-packing jumped `6.05x` to `2.84–2.96 TFLOPS`.
   - Switching `B`-packing loop order to `k`-outer / `jb`-inner (eliminating the
     16 KiB stride when `N = 4096`) and keeping `<= 4` NEON packers alongside
     the `2` SME2 engines (avoiding DRAM/power contention observed with `8`
     packers!) cut `4096x4096x4096` `sparse.hetero.bsr.f16` from `2.90 ms`
     (`6.30x`) to **`2.23 ms` (`8.20x`)** and `8192x4096x8192` to **`8.24 ms`
     (`8.69x`, `10.01 TFLOPS`)**.

---

## 4. Head-to-Head Benchmarks (`bm vs`, `--reps 12 --sweeps 5 --cold`)

All 6 cases verify 100% of output elements against an exact 53-bit IEEE-754
double reference on both sides, race Apple's fastest passing official baseline
per sweep, and use symmetric `MTLSharedEvent` `.ev` spin-wait on GPU paths.

### 4.1 `cpu.spmv.f64` — 10-Core NEON CSR `FP64` `SpMV` vs Apple `Accelerate Sparse BLAS`

(`65536x65536x64` is an adversarial power-law hub matrix with 16 full-width
`65536`-nnz hub rows + 128 `4096`-nnz medium hubs + short/empty tail rows.)

| Size (`MxKxdeg`) | Winning Apple Base | Base Hot (us) | Ours Hot (us) | Hot Ratio | Sweep Range | Base Cold (us) | Ours Cold (us) | Cold Ratio | Ours BW (GB/s) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `4096x4096x16` | `acc.solve.d` / `acc.spmv.d` | 22.13 | **4.35** | **5.09x** | `4.00–5.30x` | 20.42 | **14.67** | **1.39x** | 199.7 |
| `16384x16384x32` | `acc.spmv.d` / `acc.solve.d` | 93.65 | **42.17** | **2.22x** | `2.00–3.22x` | 94.73 | **53.73** | **1.76x** | 156.9 |
| `65536x65536x32` | `acc.spmv.d` | 190.96 | **148.31** | **1.29x** | `1.25–1.61x` | 193.75 | **162.98** | **1.19x** | 178.6 |
| `131072x131072x32` | `acc.spmv.d` | 367.79 | **322.96** | **1.14x** | `0.96–1.18x` | 352.19 | **337.88** | **1.04x** | 164.0 |
| `32768x32768x64` | `acc.spmv.d` | 164.10 | **110.54** | **1.49x** | `1.45–1.68x` | 166.27 | **130.44** | **1.28x** | **233.6** |
| `65536x65536x64` (power-law) | `acc.solve.d` / `acc.spmv.d` | 268.10 | **224.33** | **1.20x** | `1.14–1.28x` | 277.23 | **249.54** | **1.11x** | **198.5** |

### 4.2 `gpu.spmv.f32` — Metal GPU `CSR-Adaptive` `FP32` `SpMV` vs Apple `Accelerate Sparse BLAS`

| Size (`MxKxdeg`) | Winning Apple Base | Base Hot (us) | Ours Hot (us) | Hot Ratio | Sweep Range | Cold Ratio | Boosted GPU Kernel (us / GB/s) |
|---|---|---:|---:|---:|---|---:|---|
| `16384x16384x32` | `acc.spmv.f` / `acc.solve.f` | 84.33 | 121.90 | 0.69x | `0.66–0.72x` | 0.88x | `12.6 us` (`348.8 GB/s`) |
| `65536x65536x32` | `acc.spmv.f` | 166.04 | 346.81 | 0.48x | `0.46–0.52x` | 0.47x | `68.3 us` (`257.1 GB/s`) |
| `131072x131072x64` | `acc.spmv.f` / `acc.solve.f` | 578.23 | **428.31** | **1.35x** | `1.15–1.73x` | 0.96x | `341.2 us` (`201.3 GB/s`) |
| `262144x262144x32` | `acc.spmv.f` | 629.17 | **516.40** | **1.22x** | `1.02–1.36x` | 0.98x | `406.5 us` (`172.8 GB/s`) |
| `65536x65536x64` (power-law) | `acc.spmv.f` | 228.71 | 446.79 | 0.51x | `0.43–0.90x` | 0.42x | `127.9 us` (**`231.6 GB/s`**) |

> **Honest Crossover & GPU DVFS Note:** `bm vs` alternates blocks against CPU
> `Accelerate Sparse BLAS` (`50–250 ms` of 0% GPU activity), causing macOS to
> drop the GPU to its `338 MHz` idle P-state before each GPU block. On large
> problems (`131072x131072x64` and `262144x262144x32`), kernel duration
> (`340–406 us`) exceeds `80%` duty cycle, so DVFS ramps automatically to `P15`
> (`1578 MHz`) and `bm_gpu_sparse` beats Apple by **`1.22x–1.35x`** end-to-end
> (and sustains `201.3 GB/s` across the 30s thermal hold below). On smaller
> single-shot synchronous `SpMV` (`16k`, `64k`, `64k` power-law), the `~75 us`
> Metal command-buffer doorbell floor plus idle-P-state warmup prevent a single
> unbatched GPU dispatch from beating 10-core CPU execution — even though the
> boosted GPU kernel itself executes at `232–349 GB/s` (`12.6–127.9 us`).
> Applications issuing single small `SpMV` calls should use `BM_SPARSE_AUTO` or
> `BM_SPARSE_CPU`, while iterative GPU solvers (CG/GMRES/PageRank) chaining
> dispatches via `bm_gpu_sparse_encode` pay zero inter-step doorbell or P-state
> penalty.

### 4.3 `gpu.spmm.csr.f32` — Metal GPU CSR `FP32` `SpMM` (95% Sparse) vs Apple `Accelerate` & `MPS`/`MPSGraph`

| Size (`MxNxK`, 95% sparse) | Winning Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Cold Ratio | Ours Eff. GFLOPS |
|---|---|---:|---:|---:|---|---:|---:|
| `4096x128x4096` | `mpsg.ex.ev` | 0.838 | **0.395** | **2.12x** | `2.03–2.20x` | **2.12x** | 542 |
| `4096x256x4096` | `mpsg.ex.ev` / `mps.mm.ev` | 1.451 | **0.639** | **2.27x** | `2.17–2.31x` | **2.23x** | **670** |
| `8192x128x8192` | `mpsg.ex.ev` | 2.785 | **1.347** | **2.07x** | `2.05–2.08x` | **2.05x** | 637 |
| `16384x64x16384` | `mpsg.ex.ev` / `mpsg.l0.ev` | 5.891 | **3.935** | **1.50x** | `1.48–1.61x` | **1.49x** | 437 |
| `16384x128x16384` | `mps.mm.ev` / `mpsg.l1.ev` | 10.607 | **7.341** | **1.45x** | `1.44–1.45x` | **1.45x** | 468 |

(Note: Apple `Accelerate Sparse BLAS` `acc.spmm.f` was also raced on every shape
and measured `1.49 ms` to `22.76 ms` — `2.0x–3.8x` slower than our Metal GPU
CSR `SpMM`.)

### 4.4 `gpu.spmm.bsr.f16` — Metal GPU `32x32` BSR `FP16` (`acc_f32`, 85% Sparse) vs Apple `MPS`/`MPSGraph` & `Accelerate`

| Size (`MxNxK`, 85% block-sparse) | Winning Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Cold Ratio | Ours Eff. TFLOPS |
|---|---|---:|---:|---:|---|---:|---:|
| `2048x2048x2048` | `mpsg.l0.ev` | 2.569 | **0.526** | **4.89x** | `4.56–5.39x` | **5.01x** | 5.10 |
| `4096x4096x4096` | `mpsg.l0.ev` | 18.748 | **3.145** | **5.96x** | `5.91–6.63x` | **5.96x** | **6.49** |
| `4096x1024x4096` | `mpsg.l0.ev` | 4.715 | **0.819** | **5.76x** | `5.76–5.99x` | **5.70x** | 6.23 |
| `4096x256x4096` | `mpsg.l0.ev` | 1.324 | **0.279** | **4.75x** | `4.58–5.02x` | **4.76x** | 4.57 |
| `8192x512x8192` | `mpsg.l0.ev` | 9.357 | **1.549** | **6.04x** | `6.00–6.09x` | **6.04x** | **6.65** |

(Note: Apple `Accelerate` native `32x32` BSR `acc.bsr.f32` measured `6.9–166 ms`
— `25x–43x` slower than our GPU BSR `SpMM`.)

### 4.5 `cpu.spmm.bsr.f32` — Dual-SME2 `32x32` BSR `FP32` (85% Sparse) vs Apple `Accelerate` BSR & `cblas_sgemm`

| Size (`MxNxK`, 85% block-sparse) | Winning Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Cold Ratio | vs `acc.bsr.f32` | Ours Eff. TFLOPS |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `1024x1024x1024` | `cblas_sgemm` | 0.682 | **0.170** | **4.01x** | `3.76–4.68x` | **3.88x** | ~10.4x | 1.98 |
| `2048x2048x2048` | `cblas_sgemm` | 5.051 | **1.110** | **4.55x** | `4.50–5.05x` | **4.50x** | ~11.2x | 2.42 |
| `4096x4096x4096` | `cblas_sgemm` | 43.050 | **7.205** | **5.98x** | `5.97–6.21x` | **5.72x** | **~20.0x** | **2.83** |
| `4096x1024x4096` | `cblas_sgemm` | 10.425 | **1.883** | **5.54x** | `4.79–5.70x` | **5.53x** | ~12.8x | 2.71 |
| `4096x256x4096` | `cblas_sgemm` | 2.885 | **0.433** | **6.67x** | `3.48–7.16x` | **7.00x** | ~15.9x | **2.94** |

### 4.6 `sparse.hetero.bsr.f16` — Whole-Machine GPU + CPU SME2 `32x32` BSR `FP16` (`acc_f32`, 85% Sparse)

| Size (`MxNxK`, 85% block-sparse) | Winning Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Cold Ratio | Ours Eff. TFLOPS |
|---|---|---:|---:|---:|---|---:|---:|
| `2048x2048x2048` | `mpsg.l0.ev` / `mps.mm.ev` | 2.478 | **0.425** | **5.83x** | `1.80–6.25x` | **5.99x** | 6.32 |
| `4096x4096x4096` | `mpsg.l0.ev` / `mps.mm.ev` | 18.248 | **2.227** | **8.20x** | `6.38–8.50x` | **7.39x** | **9.16** |
| `4096x2048x4096` | `mpsg.l0.ev` / `mps.mm.ev` | 9.166 | **1.193** | **7.69x** | `7.64–9.18x` | **7.70x** | 8.55 |
| `8192x2048x8192` | `mpsg.l0.ev` / `mps.mm.ev` | 35.968 | **4.248** | **8.47x** | `1.02–8.77x` | **8.38x** | **9.71** |
| `8192x4096x8192` | `mpsg.l0.ev` / `mps.mm.ev` | 71.573 | **8.239** | **8.69x** | `7.46–8.86x` | **7.67x** | **10.01** |

At `4096x4096x4096`, `BM_SPARSE_HETERO` (`2.227 ms`) is **`1.41x` faster than
standalone GPU (`3.145 ms`)** and **`8.20x` faster than Apple's fastest GPU
dense `MPSGraph` (`18.248 ms`)**, scaling to **`10.01 TFLOPS`** (`8.69x` Apple,
`73x` faster than Apple `Accelerate` BSR) at `8192x4096x8192`.

---

## 5. 20-Shape `seed=90` Verification & Parity Survey (`20/20 PASS`)

Every shape below was generated deterministically from `seed=90` across `CSR`
and `BSR` (`8x8`, `16x16`, `32x32`), `FP64`/`FP32`/`FP16` (strict
`bound=acc_f32`), `50%–99%` sparsity, uniform random, FEM banded + long-range,
and power-law hub topologies, and verified 100% elementwise against an exact
double-precision reference across every supported execution mode (`CPU`, `AUTO`
for `FP64`; `CPU`, `GPU`, `HETERO`, `AUTO` for `FP32`/`FP16`, plus confirming
`BM_ERR_UNSUPPORTED` on `FP64` `GPU`/`HETERO`):

| # | Shape Label | Format | Dtype | `MxNxK` | Sparsity | Topology | `nnz` / Blks | Modes Verified | Worst Err Ratio | CPU (us) | GPU (us) | HETERO (us) |
|---:|---|---|---|---|---:|---|---:|---|---:|---:|---:|---:|
| 1 | `csr_spmv_f64_u_99` | CSR | F64 | `8192x1x8192` | 99.0% | uniform | 671,744 | `2/2 PASS` | 0.000 | 44.0 | — | — |
| 2 | `csr_spmv_f64_fem_98` | CSR | F64 | `16384x1x16384` | 98.0% | FEM | 5,373,952 | `2/2 PASS` | 0.000 | 244.8 | — | — |
| 3 | `csr_spmv_f64_pl_95` | CSR | F64 | `8192x1x8192` | 98.0% | power-law | 1,335,783 | `2/2 PASS` | 0.000 | 54.1 | — | — |
| 4 | `csr_spmv_f64_u_50` | CSR | F64 | `1024x1x1024` | 50.0% | uniform | 524,288 | `2/2 PASS` | 0.000 | 21.3 | — | — |
| 5 | `csr_spmv_f32_fem_99` | CSR | F32 | `32768x1x32768` | 99.0% | FEM | 10,747,904 | `4/4 PASS` | 0.001 | 389.1 | 442.5 | **345.6** |
| 6 | `csr_spmv_f32_pl_96` | CSR | F32 | `16384x1x16384` | 98.5% | power-law | 4,158,024 | `4/4 PASS` | 0.002 | 124.8 | 280.4 | 187.1 |
| 7 | `csr_spmv_f16_fem_98` | CSR | F16 | `16384x1x16384` | 98.0% | FEM | 5,373,952 | `4/4 PASS` | 0.825 | 117.9 | 240.1 | 169.1 |
| 8 | `csr_spmm_f32_u_95` | CSR | F32 | `2048x128x2048` | 95.0% | uniform | 208,896 | `4/4 PASS` | 0.000 | 171.0 | 431.3 | 237.2 |
| 9 | `csr_spmm_f32_pl_97` | CSR | F32 | `2048x64x2048` | 98.5% | power-law | 64,024 | `4/4 PASS` | 0.000 | 28.3 | 685.5 | 670.1 |
| 10 | `csr_spmm_f16_u_92` | CSR | F16 | `1024x97x1024` | 92.0% | uniform | 83,968 | `4/4 PASS` | 0.968 | 44.9 | 529.9 | 293.7 |
| 11 | `bsr8_f64_u_80` | BSR8 | F64 | `256x48x256` | 81.2% | uniform | 192 | `2/2 PASS` | 0.000 | 7.2 | — | — |
| 12 | `bsr8_f32_fem_90` | BSR8 | F32 | `1024x128x1024` | 89.8% | FEM | 1,664 | `4/4 PASS` | 0.000 | 23.5 | 118.4 | 130.0 |
| 13 | `bsr8_f16_u_75` | BSR8 | F16 | `1024x160x1024` | 75.0% | uniform | 4,096 | `4/4 PASS` | 0.877 | 196.5 | 456.7 | 380.2 |
| 14 | `bsr16_f64_fem_85` | BSR16 | F64 | `512x64x512` | 84.4% | FEM | 160 | `2/2 PASS` | 0.000 | 11.3 | — | — |
| 15 | `bsr16_f32_u_90` | BSR16 | F32 | `1024x256x1024` | 90.6% | uniform | 384 | `4/4 PASS` | 0.000 | 27.8 | 124.1 | 131.0 |
| 16 | `bsr16_f16_pl_85` | BSR16 | F16 | `1024x129x1024` | 90.6% | power-law | 384 | `4/4 PASS` | 0.986 | 164.1 | 923.2 | 1102.0 |
| 17 | `bsr32_f64_u_85` | BSR32 | F64 | `1024x128x1024` | 84.4% | uniform | 160 | `2/2 PASS` | 0.000 | 132.0 | — | — |
| 18 | `bsr32_f32_u_50` | BSR32 | F32 | `1024x256x1024` | 50.0% | uniform | 512 | `4/4 PASS` | 0.003 | 100.8 | 253.8 | 186.5 |
| 19 | `bsr32_f16_u_85` | BSR32 | F16 | `2048x512x2048` | 84.4% | uniform | 640 | `4/4 PASS` | 0.838 | 252.5 | 423.2 | 283.3 |
| 20 | `bsr32_f16_fem_95` | BSR32 | F16 | `2048x1024x2048` | 95.3% | FEM | 192 | `4/4 PASS` | 0.964 | 357.8 | 257.4 | **256.2** |

Result: **`20/20 PASS`**. Note row 5 (`32768x32768` FEM CSR `SpMV`, `86 MB`):
`BM_SPARSE_HETERO` (`345.6 us`, `249 GB/s` end-to-end) beats both standalone
CPU (`389.1 us`) and standalone GPU (`442.5 us`).

---

## 6. 30-Second IOReport Thermal Holds

Measured via `bm_clocks_begin` / `bm_clocks_end` (kernel IOReport counters, no
root required) in six consecutive 5-second windows following a 1-second ramp.

### 6.1 Hold 1: `gpu.spmv.f32` (`131072x131072x64`, 68.68 MB, `BM_SPARSE_GPU`)

| Window | Calls | Wall (us) | Wall BW (GB/s) | GPU Kernel (us) | GPU BW (GB/s) | GPU Clock (MHz) | GPU Power (W) | Top P-State |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `0–5s` | 11,901 | 420.1 | 163.5 | 346.8 | 198.1 | 1573.1 | 12.20 | `P15` (100%) |
| `5–10s` | 11,901 | 420.1 | 163.5 | 341.5 | 201.1 | 1577.5 | 12.30 | `P15` (100%) |
| `10–15s` | 11,904 | 420.1 | 163.5 | 342.0 | 200.8 | 1577.6 | 12.32 | `P15` (100%) |
| `15–20s` | 11,803 | 423.7 | 162.1 | 341.2 | 201.3 | 1577.6 | 12.28 | `P15` (100%) |
| `20–25s` | 11,768 | 424.9 | 161.6 | 341.2 | 201.3 | 1577.6 | 12.31 | `P15` (100%) |
| `25–30s` | 11,714 | 426.8 | 160.9 | 341.2 | 201.3 | 1577.5 | 12.29 | `P15` (100%) |
| **Total 30s** | **70,991** | **+1.60% drift** | **162.5 avg** | **342.3 avg** | **200.7 avg** | **1575.7** | **12.27 W** | **`P15` (100%)** |

Post-hold accuracy check: `max_err=0.00e+00 PASS`.

### 6.2 Hold 2: `sparse.hetero.bsr.f16` (`4096x4096x4096`, `32x32` BSR, 85.2% Sparse, `BM_SPARSE_HETERO`)

| Window | Calls | Wall (ms) | Eff. Sparse TFLOPS | GPU Slice (ms) | GPU Clock (MHz) | GPU Power (W) | Top P-State | CPU Busy (`E / P0 / P1`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `0–5s` | 1,820 | 2.75 | 7.42 | 2.53 | 1213.7 | 15.82 | `P4` (28%) | `0.19 / 0.92 / 0.98` |
| `5–10s` | 1,676 | 2.98 | 6.84 | 2.76 | 1113.2 | 11.72 | `P6` (52%) | `0.21 / 0.92 / 1.00` |
| `10–15s` | 1,718 | 2.91 | 7.01 | 2.68 | 1186.7 | 13.15 | `P8` (88%) | `0.18 / 0.93 / 1.00` |
| `15–20s` | 1,753 | 2.85 | 7.15 | 2.56 | 1268.6 | 14.82 | `P10` (67%) | `0.22 / 0.98 / 1.00` |
| `20–25s` | 1,741 | 2.87 | 7.10 | 2.56 | 1307.2 | 15.99 | `P10` (84%) | `0.41 / 0.98 / 1.00` |
| `25–30s` | 1,742 | 2.87 | 7.11 | 2.58 | 1335.7 | 16.92 | `P10` (64%) | `0.20 / 0.96 / 1.00` |
| **Total 30s** | **10,450** | **+4.42% drift** | **7.11 sustained** | **2.61 avg** | **1236.3** | **14.72 W** | **`P10` (38%)** | **`0.23 / 0.95 / 1.00`** |

Post-hold strict `acc_f32` check across both GPU and CPU row slices:
`bad=0 max_rat=0.500 (bound=acc_f32) PASS`. Under simultaneous full dual-SME2
(`P0=0.95, P1=1.00`) + 20-core GPU load, SoC power sharing settles cleanly at
`P10` (`~1307–1336 MHz`, `15–17 W` GPU) while sustaining `7.11 TFLOPS` (`6.4x`
faster than Apple's `18.25 ms` peak).

---

## 7. Verification & Safety Gates

- **Strict numerical bounds:** Pure-double checks on `FP64` (`max(1e-12, nnz *
  2^-52 * sum|a*b| + 2^-52 * |beta*c0|)`), `FP32`, and `FP16` (`bound=acc_f32`:
  `k_eff * 2^-24 * sum|a*b| + 2^-11 * |ref|`), plus explicit adversarial
  canceling-sum tests (`+4 * 256 + 0.125 - 4 * 256 = 0.125`) that fail under
  16-bit accumulation and pass across `CPU`, `GPU`, and `HETERO`.
- **Adversarial coverage:** Empty matrices (`nnz == 0`), empty rows, `1x1`,
  prime dimensions, `alpha == 0`, `beta == 0` with `NaN`-filled `C`, duplicate
  and unsorted column indices, `16,384`-nnz power-law hub rows, invalid
  structure rejection, `0xA5` guard canaries on `bm_cpu_sparse_run_rows` and
  `bm_gpu_sparse_encode` at `4 / 16 / 64` B offsets, and strict
  `MTLStorageModePrivate` rejection on every slot for `CPU`/`HETERO`.
- **Integrity & sanitizers:** `12/12` `--corrupt ours|base` probes exit `1`,
  `0` warnings across Release / Debug / ASan+UBSan / TSan builds, `0` data
  races under TSan 4-thread CPU + 4-caller shared-handle GPU concurrency
  stress, and `0` SVE instructions outside streaming mode.
