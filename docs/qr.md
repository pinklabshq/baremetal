# Orthogonal Factorizations & Linear Least Squares (`QR`: `GEQRF`, `ORMQR`, `GELS`, & `TSQR`)

`libbaremetal` provides 100% Apple-compute-free, strictly backward-stable orthogonal factorizations and linear least-squares solvers in row-major layout across `FP64` (CPU SME2 `FMOPA.D` + 10-core NEON) and `FP32` (CPU SME2 `FMOPA` + NEON, pure 20-core Metal GPU, and zero-copy Unified-Memory whole-machine `BM_QR_HETERO`):

- **Blocked Compact-WY Householder QR (`GEQRF`):** `bm_cpu_qr_dgeqrf`, `bm_cpu_qr_sgeqrf`, and `bm_gpu_qr_sgeqrf` factor any dense `M x N` matrix (`M = N`, tall `M > N`, or wide `M < N`) as `A = Q R`, writing upper-triangular/upper-trapezoidal `R` into the upper triangle of `A`, scaled Householder reflector tails into the strict lower triangle of `A` (with implicit `1` on the diagonal), and reflector weights into `tau[0..min(M, N) - 1]`.
- **Blocked Orthogonal Application (`ORMQR`):** `bm_cpu_qr_dormqr`, `bm_cpu_qr_sormqr`, and `bm_gpu_qr_sormqr` apply `Q` (`BM_QR_NO_TRANS`) or `Q^T` (`BM_QR_TRANS`) from the left in-place to any `M x NRHS` matrix `C` via blocked Compact-WY Level-3 updates (`C <- C - V * T * (V^T * C)` or `C <- C - V * T^T * (V^T * C)`).
- **Linear Least Squares (`GELS`):** `bm_cpu_qr_dgels`, `bm_cpu_qr_sgels`, `bm_gpu_qr_sgels`, `bm_cpu_qr_tsqr_gels_f64`, and `bm_cpu_qr_tsqr_gels_f32` solve `min_X ||A X - B||_F` for overdetermined (`M >= N`) systems via fused orthogonal Householder QR + `ORMQR(Q^T, B)` + backward-stable upper-triangular `TRSM` — never normal equations `A^T A`, preserving full `kappa(A)` numerical stability on ill-conditioned matrices (`kappa = 10^6` in FP64, `10^3` in FP32) and returning `BM_ERR_RANGE` on exact zero diagonal entries of `R`.
- **Communication-Avoiding Tall-Skinny QR (`TSQR`):** `bm_cpu_qr_tsqr_f64`, `bm_cpu_qr_tsqr_f32`, and `bm_gpu_qr_tsqr_f32` compute the exact `N x N` upper-triangular factor `R` (with `R^T R = A^T A` to machine precision and strict zeros below the diagonal) via parallel leaf factorizations followed by a communication-avoiding binary / `k`-way triangular-pentagonal (`TPQRT`) reduction tree, eliminating panel barriers and saturating all 10 P-cores or 20 GPU cores in a single DRAM pass over `A`.

The public header [`include/baremetal/qr.h`](../include/baremetal/qr.h) is strict C11 with zero Objective-C or Metal header dependencies (`void *` handles for Metal device, queue, and buffers) and compiles cleanly under `clang -std=c11 -Wall -Wextra -Werror -pedantic`. `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libSystem`, and `libobjc` — zero `Accelerate`, `MetalPerformanceShaders`, `MPSGraph`, `vDSP`, `BLAS`, `LAPACK`, or `BNNS`.

---

## Mathematical Formulation

### Compact-WY Blocked Householder Updates

A sequence of `jb` elementary Householder reflectors `H_i = I - tau_i v_i v_i^T` (`i = 0..jb-1`) with lower-trapezoidal `V = [v_0, ..., v_{jb-1}]` (implicit `1` on the diagonal, `0` above) accumulates into an upper-triangular `jb x jb` factor `T` via `LARFT`:

```
Q_block = H_0 H_1 ... H_{jb-1} = I - V T V^T
T[0..i-1, i] = -tau_i * T[0..i-1, 0..i-1] * (V[:, 0..i-1]^T * v_i),   T[i, i] = tau_i
```

Applying `Q_block^T` to a trailing matrix `C` (`rows x rem_c`) becomes three Level-3 BLAS operations (`>95%` of total FLOPs for `N >= 1024`):

1. `W = V^T * C` (`jb x rem_c`, exploiting the zero upper triangle and implicit `1` diagonal of `V`)
2. `Z = T^T * W` (`jb x rem_c`, small triangular multiply)
3. `C <- C - V * Z` (`rows x rem_c`, large Level-3 GEMM)

Applying `Q_block` (`BM_QR_NO_TRANS`) uses `T` instead of `T^T` in step 2 and traverses blocks in reverse order. Every Householder reflector `LARFG` computes `beta = -copysign(hypot(alpha, ||x||_2), alpha)` with LAPACK-grade `safmin = DBL_MIN / DBL_EPSILON` rescaling so extreme magnitudes (`1e140`, `1e-140`) never overflow or underflow.

### Communication-Avoiding `TSQR` (`M >> N`)

Partition `A` (`M x N`) across `P` disjoint row strips `A = [A_0; A_1; ...; A_{P-1}]`:

1. **Parallel Leaves:** Each leaf factors `A_p = Q_p R_p` locally in L1/L2 (CPU) or threadgroup/SLC memory (GPU) with zero inter-strip communication, yielding `P` tiny `N x N` upper-triangular factors `R_p` (and `Q_p^T B_p` for `TSQR_GELS`).
2. **Triangular-Pentagonal Reduction Tree:** Internal tree nodes stack `k` child upper-triangular blocks (`k = 2` on CPU; `k = 1 + floor(512 / N)` on GPU, e.g. `17`-way at `N=32`, `9`-way at `N=64`, `5`-way at `N=128`, `3`-way at `N=256`) and apply blocked `TPQRT` (exploiting the triangular zero structure of child `R` blocks) to merge them into one upper-triangular `N x N` `R` in `ceil(log_k P)` stages. Because every step applies an exact orthogonal transformation, the resulting `R` satisfies `||R^T R - A^T A||_F / (||A||_F^2 * eps * max(M, N)) << 1` without ever forming the squared-condition normal matrix `A^T A`.

---

## Hardware Ceilings (Apple M4 Pro, `Mac16,7`, macOS 27.2)

| Resource | Configuration | Measured / Theoretical Ceiling |
|---|---|---|
| CPU SME2 `FP64` (`FMOPA.D`) | 2 × 5-core P-clusters (2 SME2 engines) | **1,003 GFLOPS** (`502 GF` per cluster) |
| CPU SME2 `FP32` (`FMOPA`) | 2 × 5-core P-clusters (2 SME2 engines) | **3.92 TFLOPS** (`1.96 TF` per cluster) |
| Metal GPU `FP32` (`simdgroup_matrix`) | 20-core G16 (`1578 MHz` peak) | **7.85 TFLOPS** peak (`6.82 TF` `64×64×16` GEMM) |
| Combined Whole-Machine `FP32` | Metal G16 + Dual CPU SME2 | **~11.8 TFLOPS** peak (`6.82 + 3.92 = 10.74 TF` GEMM) |
| Unified Memory Bandwidth | 10 P-cores / 20 GPU cores | **273 GB/s** nominal (**229 GB/s** CPU / **247 GB/s** GPU STREAM) |

---

## Architecture

### 1. CPU SME2 + 10-Core NEON Engine (`src/cpu_qr.c`)

- **Custom Strided Dual-Cluster SME2 Trailing Microkernels:** Rather than packing `V` into a separate copy and calling generic GEMM twice, `src/cpu_qr.c` provides dedicated `__arm_locally_streaming` strided `2×4 ZA64` (`FP64`) and `2×2 ZA32` (`FP32`) microkernels (`qr_gemm_f64`/`f32`) with on-the-fly 1-diagonal lower-trapezoidal `V` masking during pack. Workers dynamically claim tiles via `atomic_fetch_add` inside a single streaming entry across `pcores / 2 + 1 = 6` threads, guaranteeing simultaneous occupancy of both 5-core P-clusters (and both SME2 engines).
- **Recursive Divide-and-Conquer Panel QR (`panel_qr_rec_f64`/`f32`):** Standard unblocked `DGEQR2` stalls on Level-2 BLAS memory traffic (`191.8 ms` panel time at `4096×4096`). Transposing each `rows × nb` panel into non-power-of-two column-major scratch (`stride = align16(rows) + 8` in FP64, `+ 16` in FP32 to avoid L1D set aliasing) and recursing down to `jb <= 8` leaves converts interior panel updates into Level-3 BLAS. Crucially, interior panel GEMMs use **10-core L1-tiled zero-packing NEON** (`panel_gemm_nt_add` + `panel_gemm_nn_sub`) rather than SME2, avoiding 45 pool barriers and repeated SME2 packs per panel (cutting `4096×1024` from `53.9 ms` to `29.6 ms`). A single shared `wt_buf` allocated once outside recursion keeps recursive stack frames `< 128 B`, preventing secondary-thread stack overflow under concurrent callers.
- **Empirically Tuned Block Sizes:** `choose_qr_nb_f64`/`f32` selects `nb = 32` (`<= 128`), `64` (`<= 2048` or skinny `n <= 1024`), `96` (`<= 3072`), and `128` (`> 3072`).
- **Fused `GELS` & 10-Core Blocked `TPQRT` `TSQR`:** `bm_cpu_qr_dgels`/`sgels` applies each panel's Compact-WY `T` directly to `B` during the `GEQRF` loop (avoiding a second pass over `V` and `T` reconstruction) and routes tall-skinny problems (`m >= 2048`, `n <= 256`, `nrhs <= 256`, `m >= 4 * n`) automatically to `bm_cpu_qr_tsqr_gels_f64`/`f32`. `TSQR` partitions `[0, m)` across all 10 P-cores into L2-resident strips using `4×4`/`4×8`/`4×16` NEON blocked `TPQRT`, followed by a parallel binary reduction tree.
- **Streaming Safety:** Compiled with `-mcpu=apple-m4`, passing `tests/check_streaming.sh` with **0 SVE instructions outside streaming mode** across `libbaremetal.dylib`, `bm`, and `test_qr`.

### 2. Pure Metal GPU `FP32` Engine (`src/gpu_qr.m`, `BM_QR_GPU`)

- **Spill-Free Named-Scalar `simdgroup_matrix` GEMM & `V`-Masked Kernels:** All Metal compute kernels (`qr_g64_nn`, `qr_g64_tn`, `qr_g32_nn`, `qr_g32x64_tn`, `qr_g32x64_nn`) use explicit named scalar `simdgroup_matrix<float, 8, 8>` accumulators (never indexed `acc[][]` arrays), double-buffered threadgroup memory, `MTLMathModeSafe`, per-device cached PSOs, and on-the-fly 1-diagonal lower-trapezoidal `V` masking with split-K for tall skinny contractions.
- **Pure-GPU `GEQRF` / `ORMQR` / `GELS`:** Runs 100% on GPU (including `MTLStorageModePrivate` buffers) using coalesced `16×16` shared-memory panel pack/unpack (`qr_panel_pack`/`qr_panel_unpack`), contiguous `packed_float4` recursive GPU panel QR (`jb <= 16` -> `32` -> `64`), in-place `qr_larft_finish` (`16.6 KiB` threadgroup memory), `64×64` trailing updates, and recursive GPU `TRSM` (`qr_trsm_upper32`/`64`).
- **Three-Tier Communication-Avoiding GPU `TSQR`:**
  1. *Small (`m < 2048 && n <= 64`):* 256-thread, 8-simdgroup parallel-column streaming `qr_tsqr_leaf64` (`30.7 KiB` threadgroup memory).
  2. *Main (`m >= 2048 && n <= 256`):* SLC-resident (`<= 24 MiB`) `mb = 512, jb = 16` zero-spill `packed_float4` register-resident `qr_tsqr_tp_panel32` (`2.8 KiB` smem, `4+` threadgroups/core) + `16×32` `qr_tsqr_tp_z32` (`7 KiB`) + `64×32` `qr_tsqr_tp_upd32` (`16 KiB`), merged via a **`k`-way (`1 + floor(512 / N)`: `17`-way at `N=32`, `9`-way at `N=64`, `5`-way at `N=128`, `3`-way at `N=256`) reduction tree** (`<= 2–3` total tree levels).
  3. *Wide (`n > 256`):* Copies `A` into a dedicated private buffer disjoint from `eng->g_buf`, runs `sgeqrf_pure_gpu`, and extracts upper-triangular `R`.

### 3. Whole-Machine Zero-Copy Lookahead Engine (`BM_QR_HETERO`)

On Apple Silicon Unified Memory (`MTLStorageModeShared`), `sgeqrf_hetero` coordinates CPU P-cores + dual SME2 engines and the 20-core Metal GPU on disjoint column ranges of the **same `MTLBuffer`** with zero host-device copies (cleanly rejecting `MTLStorageModePrivate` with `BM_ERR_ARG` across every active buffer slot):

1. **Panel Selection & Cache-Line Isolation:** Selects `nb = 64` (`n <= 2048` or `m > 6144`) or `96` (`3072..6144`). When `lda` is a multiple of 32 floats (128-byte cache-line boundary), CPU and GPU write directly in-place to disjoint column slices with zero false sharing; for odd/unaligned `lda`, a private aligned scratch avoids cache-line tearing between CPU and GPU.
2. **Lookahead Overlap:** For each panel `k`, the CPU immediately applies `V_k, T_k` to only the *next* panel's `nb` columns (`k + nb`) and begins recursive panel QR + `LARFT` for panel `k + 1`, while the 20-core Metal GPU concurrently executes the bulk trailing update (`W = V_k^T A_{22}`, `Z = T_k^T W`, `A_{22} <- A_{22} - V_k Z`) across the remaining columns (`k + 2*nb .. n - 1`), aided by CPU SME2 on its assigned column split (`auto_gpu_frac`, overridable via `bm_gpu_qr_set_split`).
3. **CPU Tail Cutoff:** Once the trailing submatrix shrinks below the GPU dispatch crossover, the final blocks complete directly on CPU SME2 with zero Metal command-buffer overhead.

---

## Step 0 Design Shootouts (M4 Pro)

### 1. CPU `FP64` `GEQRF` Block-Size (`nb`) & Recursive vs Unblocked Panel Shootout

| Shape | `nb` | Panel Mode | Total (ms) | Effective GF | Transpose (ms) | Panel (ms) | Trailing WY (ms) |
|---|---:|---|---:|---:|---:|---:|---:|
| `2048×2048` | `32` | Recursive | `38.06` | `300.9 GF` | `1.25` | `8.00` | `28.82` |
| `2048×2048` | `48` | Recursive | `35.64` | `321.4 GF` | `1.32` | `10.44` | `23.87` |
| **`2048×2048`** | **`64`** | **Recursive** | **`32.92`** | **`347.9 GF`** | **`0.82`** | **`11.40`** | **`20.70`** |
| `2048×2048` | `96` | Recursive | `37.61` | `304.5 GF` | `1.24` | `16.24` | `20.13` |
| `2048×2048` | `128` | Recursive | `39.77` | `288.0 GF` | `1.60` | `19.96` | `18.20` |
| `2048×2048` | `64` | Unblocked leaf | `45.77` | `250.3 GF` | `1.54` | `23.89` | `20.34` |
| `2048×2048` | `128` | Unblocked leaf | `66.23` | `172.9 GF` | `1.26` | `48.13` | `16.84` |
| `4096×4096` | `32` | Recursive | `273.55` | `335.0 GF` | `4.03` | `30.35` | `239.17` |
| `4096×4096` | `48` | Recursive | `231.92` | `395.1 GF` | `3.56` | `37.61` | `190.76` |
| `4096×4096` | `64` | Recursive | `204.54` | `448.0 GF` | `2.96` | `38.15` | `163.42` |
| `4096×4096` | `96` | Recursive | `201.01` | `455.8 GF` | `3.87` | `50.33` | `146.81` |
| **`4096×4096`** | **`128`** | **Recursive** | **`199.86`** | **`458.5 GF`** | **`4.30`** | **`58.86`** | **`136.70`** |
| `4096×4096` | `160` | Recursive | `202.45` | `452.6 GF` | `3.99` | `70.91` | `127.55` |
| `4096×4096` | `128` | Unblocked leaf | `331.25` | `276.6 GF` | `4.65` | `191.83` | `134.77` |
| **`4096×1024`** | **`64`** | **Recursive** | **`32.38`** | **`243.2 GF`** | **`0.81`** | **`17.41`** | **`14.16`** |
| `4096×1024` | `128` | Recursive | `38.81` | `202.9 GF` | `1.20` | `25.14` | `12.47` |

Recursive Level-3 panel factorization cuts `4096×4096` panel time by **`3.26×`** (`191.83 ms -> 58.86 ms`), delivering a **`1.66×`** total speedup over unblocked `DGEQR2` (`331.25 ms -> 199.86 ms`).

### 2. CPU `FP64` `TSQR` 10-Core Binary-Tree vs Single-Leaf & Standard `GEQRF` Shootout

| Shape (`M×N`) | Standard `bm_cpu_qr_dgeqrf` | `TSQR` 1-Thread (Flat Leaf) | `TSQR` 10-Core Binary Tree | Parallel Scaling | vs Standard `GEQRF` |
|---|---:|---:|---:|---:|---:|
| `65536×64` | `11.46 ms` (`46.8 GF`) | `19.07 ms` (`28.1 GF`) | **`2.19 ms` (`244.7 GF`)** | **`8.69×`** | **`5.22×`** |
| `131072×128` | `62.84 ms` (`68.3 GF`) | `114.10 ms` (`37.6 GF`) | **`13.14 ms` (`326.8 GF`)** | **`8.69×`** | **`4.78×`** |
| `262144×64` | `52.65 ms` (`40.8 GF`) | `76.19 ms` (`28.2 GF`) | **`8.29 ms` (`259.2 GF`)** | **`9.20×`** | **`6.35×`** |
| `524288×32` | `39.73 ms` (`27.0 GF`) | `54.16 ms` (`19.8 GF`) | **`5.74 ms` (`186.9 GF`)** | **`9.43×`** | **`6.92×`** |

### 3. Whole-Machine Lookahead Split Ratio (`bm_gpu_qr_set_split`) Shootout (`FP32`)

Measured during initial lookahead profiling (prior to final GPU kernel & `nb=96` tuning, which further reduced `4096²` to `35.8–46.4 ms` and `6144²` to `102.7 ms`):

| Forced GPU Share (`gpu_frac`) | `2048×2048` (ms / TF) | `4096×4096` (ms / TF) | `6144×6144` (ms / TF) | `8192×4096` (ms / TF) |
|---|---:|---:|---:|---:|
| CPU SME2 only (`0.00` GPU) | `20.33 ms` (`0.56 TF`) | `98.58 ms` (`0.93 TF`) | `268.40 ms` (`1.15 TF`) | `257.50 ms` (`0.89 TF`) |
| `0.50` | `15.77 ms` (`0.73 TF`) | `86.58 ms` (`1.06 TF`) | `207.51 ms` (`1.49 TF`) | `232.94 ms` (`0.98 TF`) |
| `0.65` | `15.21 ms` (`0.75 TF`) | `74.36 ms` (`1.23 TF`) | `187.51 ms` (`1.65 TF`) | `201.17 ms` (`1.14 TF`) |
| `0.75` | `15.02 ms` (`0.76 TF`) | `72.56 ms` (`1.26 TF`) | `157.98 ms` (`1.96 TF`) | `171.72 ms` (`1.33 TF`) |
| `0.85` | **`14.88 ms` (`0.77 TF`)** | `64.05 ms` (`1.43 TF`) | `142.07 ms` (`2.18 TF`) | `157.27 ms` (`1.46 TF`) |
| **`1.00` (GPU trailing + CPU lookahead panel)** | `15.28 ms` (`0.75 TF`) | **`57.97 ms` (`1.58 TF`)** | **`123.41 ms` (`2.51 TF`)** | `151.23 ms` (`1.51 TF`) |
| Auto (`gpu_frac = 0.0`, adaptive) | `15.22 ms` (`0.75 TF`) | `60.85 ms` (`1.51 TF`) | `133.75 ms` (`2.31 TF`) | **`149.48 ms` (`1.53 TF`)** |

Because the 20-core G16 GPU executes `64×64` trailing GEMMs at `>5×` the rate of CPU panel factorization while CPU P-cores stay fully busy overlapping the next panel's recursive QR + `LARFT` + lookahead update, biasing `gpu_frac` high (`0.85–1.00`) eliminates CPU/GPU memory-bus contention and maximizes lookahead overlap.

---

## Empirical Apple Library Findings (macOS 27.2, M4 Pro)

1. **Zero Public Metal GPU QR / Least-Squares Ops in macOS 27.2 SDK:**
   - Inspection of the macOS 27.2 SDK headers confirms neither `MetalPerformanceShaders` (`MPSMatrix`) nor `MPSGraph` exposes any public QR or least-squares operation. Only a private symbol `MPSNDArrayDecompositionQR` exists in `MPSNDArray.tbd` with no public header declaration. All public Apple QR baselines therefore live in `Accelerate` (`$NEWLAPACK` and legacy LAPACK).
2. **`dgeqrt$` / `sgeqrt$` (`nb = 128`) Beats `dgeqrf$` / `sgeqrf$` by `1.3×–1.54×`:**
   - On large matrices (`>= 2048²`), Apple's Compact-WY `dgeqrt$NEWLAPACK` and `sgeqrt$NEWLAPACK` substantially outperform `dgeqrf$`/`sgeqrf$`:
     - `FP64 4096×4096`: `dgeqrt$` = `333.6 ms` vs `dgeqrf$` = `508.5 ms` (**`1.52×`** faster).
     - `FP32 4096×4096`: `sgeqrt$` = `175.0 ms` vs `sgeqrf$` = `226.3 ms` (**`1.29×`** faster).
     - `FP32 6144×6144`: `sgeqrt$` = `577.7 ms` vs `sgeqrf$` = `711.5 ms` (**`1.23×`** faster).
   - `bm vs` trials `dgeqrf$NEWLAPACK`, `dgeqrt$NEWLAPACK`, `dlatsqr$NEWLAPACK` (on TSQR), and legacy `dgeqrf_` (and FP32 equivalents) and always races against the single fastest passing public Apple call.
3. **`dlatsqr$` / `slatsqr$` Wins Tall-Skinny for Apple, While `dgeqr$` / `sgeqr$` Collapses `2×–10×`:**
   - On tall-skinny shapes (`131072×128`, `262144×64`, `524288×64`), `dlatsqr$NEWLAPACK` / `slatsqr$NEWLAPACK` (`mb = 8192, nb = 32`) beats `dgeqrf$`/`sgeqrf$` by `1.1–1.5×`.
   - Conversely, LAPACK 3.7 generic `dgeqr$NEWLAPACK` / `sgeqr$NEWLAPACK` falls back to slow reference code in Accelerate (`3,192 ms` at `4096²` FP64 vs `333.6 ms` for `dgeqrt$` — **`9.6×` slower**; `5,687 ms` at `6144²` FP32 vs `577.7 ms` — **`9.8×` slower**), and `dgelst$` is `2.3–5.3×` slower than `dgels$`.
4. **`dgels$NEWLAPACK` vs Legacy `dgels_`:**
   - At `4096×2048×128`, `dgels$NEWLAPACK` runs in `180.7 ms` while legacy `dgels_` takes `535.7 ms` (**`2.96×`** slower). On smaller shapes (`1024×512×64`, `65536×64×32`), legacy `dgels_` slightly edges `$NEWLAPACK` (`33.5 ms` vs `39.1 ms`); `bm vs` automatically selects whichever is faster at every size.
5. **Zero Layout Tax & Symmetric In-Place Restoration:**
   - Apple runs strictly on pre-transposed column-major buffers prepared *outside* timing. For in-place routines (`GEQRF`, `GELS`), both sides restore fresh copies of their own disjoint input buffers before each timed call (outside `bm_cpu_now_ns()`), matching `tools/bm/vs_lapack.m`.

---

## Official Head-to-Head Benchmarks (`bm vs --reps 12 --sweeps 5 --cold`)

All 6 cases (`31` total shapes) passed strict 100%-element pure-double backward-stability verification on both sides across every size, sweep, and hot/cold mode, and all **`12/12`** `--corrupt ours` / `--corrupt base` probes exited with status `1`.

### 1. `cpu.geqrf.f64` (`bm_cpu_qr_dgeqrf` vs Accelerate `$NEWLAPACK` `dgeqrt_`/`dgeqrf_` & legacy `dgeqrf_`)

| Size (`M×N`) | Fastest Apple Base | Apple Hot (ms) | Baremetal Hot (ms) | Hot Ratio | Sweep Range | Cold Ratio | Baremetal GF | Check |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| `512×512` | `dgeqrt$NEWLAPACK`, `dgeqrf_` | `1.875` | `2.308` (`1.960` cold) | `0.813×` | `0.642–0.944×` | `0.992×` | `77.5 GF` | pass |
| **`1024×1024`** | **`dgeqrt$NEWLAPACK`** | **`9.789`** | **`8.304`** | **`1.179×`** | `0.884–1.352×` | **`1.175×`** | **`172.4 GF`** | pass |
| **`2048×2048`** | **`dgeqrt$NEWLAPACK`** | **`54.952`** | **`34.218`** | **`1.606×`** | `0.947–1.631×` | **`1.619×`** | **`334.7 GF`** | pass |
| **`3072×3072`** | **`dgeqrt$NEWLAPACK`** | **`207.694`** | **`98.597`** | **`2.106×`** | **`2.013–2.179×`** | **`2.020×`** | **`392.0 GF`** | pass |
| **`4096×4096`** | **`dgeqrt$NEWLAPACK`** | **`333.603`** | **`203.383`** | **`1.640×`** | **`1.245–1.646×`** | **`1.644×`** | **`450.5 GF`** | pass |
| **`4096×1024`** | **`dgeqrt$NEWLAPACK`** | **`43.429`** | **`29.593`** | **`1.468×`** | **`1.144–1.491×`** | **`1.422×`** | **`266.1 GF`** | pass |

*(Against Apple's standard `dgeqrf$NEWLAPACK`, baremetal reaches **`2.48×`** at `4096×4096` (`203.4 ms` vs `504.5 ms`) and **`3.04×`** at `3072×3072` (`98.6 ms` vs `300.0 ms`).)*

### 2. `cpu.tsqr.f64` (`bm_cpu_qr_tsqr_f64` vs Accelerate `$NEWLAPACK` `dlatsqr_`/`dgeqrf_`/`dgeqrt_` & legacy `dgeqrf_`)

| Size (`M×N`) | Fastest Apple Base | Apple Hot (ms) | Baremetal Hot (ms) | Hot Ratio | Sweep Range | Cold Ratio | Baremetal GF (1-Pass GB/s) | Check |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`65536×64`** | `dgeqrf_` | `10.394` | **`2.197`** | **`4.730×`** | **`4.668–5.061×`** | **`4.735×`** | **`244.2 GF` (`15.28 GB/s`)** | pass |
| **`131072×64`** | `dlatsqr$NEWLAPACK` | `21.868` | **`4.255`** | **`5.139×`** | **`5.126–5.655×`** | **`5.151×`** | **`252.3 GF` (`15.78 GB/s`)** | pass |
| **`131072×128`** | `dlatsqr$NEWLAPACK` | `59.310` | **`13.527`** | **`4.385×`** | **`3.617–4.409×`** | **`4.310×`** | **`317.4 GF` (`9.93 GB/s`)** | pass |
| **`262144×64`** | `dlatsqr$NEWLAPACK` | `44.084` | **`8.362`** | **`5.272×`** | **`5.258–5.651×`** | **`5.276×`** | **`256.8 GF` (`16.06 GB/s`)** | pass |
| **`524288×32`** | `dgeqrf$` / `dlatsqr$` | `36.081` | **`5.747`** | **`6.278×`** | **`6.081–6.702×`** | **`6.265×`** | **`186.8 GF` (`23.36 GB/s`)** | pass |

*(At `524288×32`, baremetal `TSQR` is **`6.28×`** faster while consuming **less total CPU time** than Apple: `58.2 ms` vs `64.6 ms`.)*

### 3. `cpu.gels.f64` (`bm_cpu_qr_dgels` vs Accelerate `$NEWLAPACK` & legacy `dgels_`)

| Size (`M×N×NRHS`) | Fastest Apple Base | Apple Hot (ms) | Baremetal Hot (ms) | Hot Ratio | Sweep Range | Cold Ratio | Baremetal GF | Check |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`1024×512×64`** | `dgels_` | `5.115` | **`3.775`** | **`1.355×`** | **`1.350–1.363×`** | **`1.375×`** | **`149.6 GF`** | pass |
| **`2048×1024×128`** | `dgels$NEWLAPACK`, `dgels_` | `32.505` | **`15.652`** | **`2.077×`** | **`2.053–2.104×`** | **`2.058×`** | **`288.7 GF`** | pass |
| **`4096×2048×128`** | `dgels$NEWLAPACK` | `180.675` | **`96.706`** | **`1.868×`** | **`1.857–1.880×`** | **`1.867×`** | **`334.9 GF`** | pass |
| **`4096×1024×256`** | `dgels$NEWLAPACK` | `71.287` | **`42.368`** | **`1.683×`** | **`1.613–1.704×`** | **`1.690×`** | **`280.9 GF`** | pass |
| **`65536×64×32`** | `dgels_` | `33.475` | **`3.629`** | **`9.225×`** | **`9.183–9.383×`** | **`9.354×`** | **`295.8 GF`** | pass |

*(At `65536×64×32`, automatic TSQR dispatch delivers **`9.23×`** hot / **`9.35×`** cold speedup with **`3.1×` tighter** normal-equation orthogonality residual than Apple: `1.09e-6` vs `3.33e-6`.)*

### 4. `gpu.geqrf.f32` (`bm_gpu_qr_sgeqrf` `BM_QR_GPU` vs Accelerate `$NEWLAPACK` `sgeqrt_`/`sgeqrf_` & legacy `sgeqrf_`)

| Size (`M×N`) | Fastest Apple Base | Apple Hot (ms) | Baremetal GPU (ms) | Hot Ratio | Sweep Range | Cold Ratio | Baremetal Perf | Check |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| `1024×1024` | `sgeqrf_` | `5.758` | `12.629` | `0.456×` | `0.450–0.474×` | `0.452×` | `113.4 GF` | pass |
| **`2048×2048`** | **`sgeqrt$NEWLAPACK`** | **`31.999`** | **`28.985`** | **`1.104×`** | **`1.043–1.121×`** | **`1.050×`** | **`395.1 GF`** | pass |
| **`3072×3072`** | **`sgeqrt$NEWLAPACK`** | **`73.492`** | **`51.394`** | **`1.430×`** | **`1.324–1.662×`** | **`1.448×`** | **`752.1 GF`** | pass |
| **`4096×4096`** | **`sgeqrt$NEWLAPACK`** | **`174.992`** | **`84.422`** | **`2.073×`** | **`2.060–2.600×`** | **`2.066×`** | **`1.09 TF`** | pass |
| **`6144×6144`** | **`sgeqrt$NEWLAPACK`** | **`588.448`** | **`189.644`** | **`3.103×`** | **`2.951–3.220×`** | **`3.103×`** | **`1.63 TF`** | pass |

*(At `6144×6144`, pure Metal GPU `GEQRF` runs **`3.10×`** faster than `sgeqrt$NEWLAPACK` and **`3.96×`** faster than `sgeqrf$NEWLAPACK`, burns **`4.51×` less CPU time** (`192.2 ms` vs `867.3 ms`), and achieves **`1.39×` tighter** reconstruction error (`0.0018` vs `0.0025`).)*

### 5. `gpu.tsqr.f32` (`bm_gpu_qr_tsqr_f32` `BM_QR_GPU` vs Accelerate `$NEWLAPACK` `slatsqr_`/`sgeqrf_`/`sgeqrt_` & legacy `sgeqrf_`)

| Size (`M×N`) | Fastest Apple Base | Apple Hot (ms) | Baremetal GPU (ms) | Hot Ratio | Sweep Range | Cold Ratio | Baremetal GF (1-Pass GB/s) | Check |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`65536×64`** | `sgeqrf_`, `sgeqrf$` | `7.060` | **`3.579`** | **`1.973×`** | **`1.898–2.327×`** | **`2.000×`** | **`150.0 GF` (`4.69 GB/s`)** | pass |
| **`131072×64`** | `sgeqrf_`, `sgeqrf$` | `16.597` | **`6.470`** | **`2.565×`** | **`2.537–2.879×`** | **`2.670×`** | **`165.9 GF` (`5.19 GB/s`)** | pass |
| **`131072×128`** | `sgeqrf_`, `slatsqr$` | `43.158` | **`16.363`** | **`2.638×`** | **`2.415–2.762×`** | **`2.666×`** | **`262.4 GF` (`4.11 GB/s`)** | pass |
| **`262144×64`** | `slatsqr$NEWLAPACK` | `38.147` | **`12.151`** | **`3.139×`** | **`2.947–3.319×`** | **`3.121×`** | **`176.7 GF` (`5.52 GB/s`)** | pass |
| **`524288×64`** | `slatsqr$NEWLAPACK` | `74.150` | **`22.899`** | **`3.238×`** | **`3.075–3.910×`** | **`3.156×`** | **`187.5 GF` (`5.86 GB/s`)** | pass |

*(At `524288×64`, pure GPU `TSQR` is **`3.24×`** faster than `slatsqr$NEWLAPACK` while using **`3.41×` less CPU time** (`23.0 ms` vs `78.5 ms`).)*

### 6. `qr.hetero.f32` (`bm_gpu_qr_sgeqrf` `BM_QR_HETERO` vs Fastest Single-Device Accelerate `$NEWLAPACK`)

| Size (`M×N`) | Fastest Apple Base | Apple Hot (ms) | Baremetal Hetero (ms) | Hot Ratio | Sweep Range | Cold Ratio | Baremetal Perf | Check |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`2048×2048`** | `sgeqrt$NEWLAPACK` | `30.196` | **`15.108`** | **`1.999×`** | **`1.942–2.238×`** | **`1.959×`** | **`758.1 GF`** | pass |
| **`3072×3072`** | `sgeqrt$NEWLAPACK` | `67.863` | **`29.630`** | **`2.290×`** | **`2.196–2.335×`** | **`2.269×`** | **`1.30 TF`** | pass |
| **`4096×4096`** | `sgeqrt$NEWLAPACK` | `175.176` | **`46.384`** (`35.80` sust.) | **`3.777×`** | **`3.733–3.811×`** | **`3.742×`** | **`1.98 TF`** (`2.56 TF` sust.) | pass |
| **`6144×6144`** | `sgeqrt$NEWLAPACK` | `577.693` | **`102.672`** | **`5.627×`** | **`5.526–5.774×`** | **`5.642×`** | **`3.01 TF`** | pass |
| **`8192×4096`** | `sgeqrt$NEWLAPACK` | `354.899` | **`94.972`** | **`3.737×`** | **`3.696–3.761×`** | **`3.727×`** | **`2.41 TF`** | pass |

*(At `6144×6144`, whole-machine lookahead QR reaches **`3.01 TFLOPS`** effective — **`5.63×`** faster than `sgeqrt$NEWLAPACK` and **`6.72×`** faster than `sgeqrf$NEWLAPACK` — while consuming **less total CPU time** (`691.5 ms` vs `854.1 ms`) and achieving **`1.25×` tighter** reconstruction residual (`0.0020` vs `0.0025`).)*

---

## 20-Shape Random Survey (`seed=92`)

Deterministic log-uniform survey (`random.Random(92)`) across all 6 cases with half of all shapes deliberately odd/prime, every single shape passing strict 100%-element backward-stability verification (`20/20 pass`):

| # | Case | Shape | Fastest Apple Base | Apple (ms) | Baremetal (ms) | Ratio | Perf |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | `cpu.geqrf.f64` | `741×409` | `dgeqrf_` | `1.652` | `2.029` | `0.81×` | `99.7 GF` |
| 2 | `cpu.tsqr.f64` | `90774×102` | `dlatsqr$NEWLAPACK` | `28.352` | `6.621` | **`4.28×`** | `285.2 GF` |
| 3 | `cpu.gels.f64` | `3013×701×119` | `dgels$NEWLAPACK` | `29.185` | `15.100` | **`1.93×`** | `243.6 GF` |
| 4 | `gpu.geqrf.f32` | `2290×1919` | `sgeqrf_` | `19.873` | `29.189` | `0.68×` | `416.4 GF` |
| 5 | `gpu.tsqr.f32` | `345687×61` | `slatsqr$NEWLAPACK` | `39.868` | `15.415` | **`2.59×`** | `166.9 GF` |
| 6 | `qr.hetero.f32` | `3069×2638` | `sgeqrt$NEWLAPACK` | `46.813` | `27.777` | **`1.69×`** | `1.10 TF` |
| 7 | `cpu.geqrf.f64` | `1295×1295` | `dgeqrt$NEWLAPACK` | `13.016` | `12.980` | **`1.00×`** | `223.1 GF` |
| 8 | `cpu.tsqr.f64` | `26467×63` | `dgeqrf_` | `3.138` | `1.021` | **`3.07×`** | `205.7 GF` |
| 9 | `cpu.gels.f64` | `1555×189×45` | `dgels$NEWLAPACK` | `2.680` | `1.775` | **`1.51×`** | `89.0 GF` |
| 10 | `gpu.geqrf.f32` | `2925×2925` | `sgeqrt$NEWLAPACK` | `47.570` | `49.201` | `0.97×` | `678.2 GF` |
| 11 | `gpu.tsqr.f32` | `145365×77` | `sgeqrf_` | `20.542` | `9.955` | **`2.06×`** | `173.1 GF` |
| 12 | `qr.hetero.f32` | `4360×4360` | `sgeqrt$NEWLAPACK` | `197.014` | `60.881` | **`3.24×`** | `1.82 TF` |
| 13 | `cpu.geqrf.f64` | `305×195` | `dgeqrf_` | `0.338` | `0.502` | `0.67×` | `36.4 GF` |
| 14 | `cpu.tsqr.f64` | `229728×80` | `dlatsqr$NEWLAPACK` | `44.412` | `10.346` | **`4.29×`** | `284.2 GF` |
| 15 | `cpu.gels.f64` | `767×177×29` | `dgels$NEWLAPACK` | `1.287` | `1.032` | **`1.25×`** | `57.4 GF` |
| 16 | `gpu.geqrf.f32` | `2416×774` | `sgeqrf_` | `6.008` | `12.357` | `0.49×` | `209.2 GF` |
| 17 | `gpu.tsqr.f32` | `121103×33` | `sgeqrf_` | `3.863` | `3.613` | **`1.07×`** | `73.0 GF` |
| 18 | `qr.hetero.f32` | `2105×2105` | `sgeqrf_` | `20.192` | `22.495` | `0.90×` | `552.9 GF` |
| 19 | `cpu.geqrf.f64` | `2509×2509` | `dgeqrt$NEWLAPACK` | `85.484` | `61.441` | **`1.39×`** | `342.8 GF` |
| 20 | `cpu.tsqr.f64` | `217184×61` | `dlatsqr$NEWLAPACK` | `35.571` | `6.481` | **`5.49×`** | `249.4 GF` |

**Summary (`seed=92`, 20 shapes):** **`20/20` passing**, **`wins = 14/20 (70.0%)`**, **`geomean = 1.565×`**.

**Honest Crossover Analysis:** Every single `cpu.tsqr.f64` (`4/4`, `3.07×–5.49×`), `gpu.tsqr.f32` (`3/3`, `1.07×–2.59×`), and `cpu.gels.f64` (`3/3`, `1.25×–1.93×`) shape wins across arbitrary odd/prime dimensions. The 6 sub-`1.0×` shapes are small CPU matrices (`305×195`, `741×409`, where Accelerate runs single-core AMX with zero pool synchronization), forced pure-GPU `GEQRF` on narrow/medium matrices (`2416×774`, `2290×1919`, `2925×2925` where GPU panel dispatch latency is not yet amortized), and odd-stride `qr.hetero.f32 2105×2105` (`0.90×`, where non-32-aligned `lda` uses private aligned scratch to prevent CPU/GPU 128-byte cache-line tearing). Callers using `BM_QR_AUTO` automatically route small or skinny `FP32` problems to CPU SME2.

---

## 30-Second Sustained Thermal Holds (`IOReport` Telemetry)

| Workload | Calls | Mean (ms) | Sustained Perf | First 5s | Last 5s | Drift | 5s Buckets | `IOReport` Telemetry |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `gpu.tsqr.f32` (`524288×64`) | `1,316` | `22.80` | **188.3 GF** (`5.89 GB/s`) | `188.0 GF` | `188.2 GF` | **`+0.10%`** | `188.0, 188.4, 188.4, 188.5, 188.5, 188.2` | `gpu_mhz=1577.4`, `gpu_w=20.23W`, `PCPU=0.549`, `PCPU1=0.441` |
| `qr.hetero.f32` (`4096×4096`) | `816` | `35.80` | **2.56 TF** | `2.58 TF` | `2.59 TF` | **`+0.14%`** | `2.58, 2.50, 2.59, 2.52, 2.57, 2.59` | `gpu_mhz=1503.7`, `gpu_w=15.45W`, `PCPU=0.856`, `PCPU1=0.872` |
| `cpu.geqrf.f64` (`2048×2048`) | `1,004` | `29.41` | **389.5 GF** | `389.5 GF` | `388.9 GF` | **`-0.14%`** | `389.5, 389.4, 389.3, 389.8, 390.0, 388.9` | `gpu_mhz=0.5`, `gpu_w=0.00W`, `PCPU=0.909`, `PCPU1=0.892` |

All three 30-second holds sustained flat throughput with zero thermal throttling (`|drift| <= 0.14%`, `cpu_stalled=none`). Under sustained execution, `qr.hetero.f32 4096×4096` holds the G16 GPU at `1503.7 MHz` (`15.45 W`) alongside both P-clusters (`0.856`/`0.872` active), surging from `46.38 ms` (`1.98 TF`) in alternating `bm vs` turns (where Apple's CPU-only baseline lets GPU DVFS idle down between turns) to **`35.80 ms` (`2.56 TFLOPS` sustained — `4.89×` faster than `sgeqrt$NEWLAPACK` and `6.32×` faster than `sgeqrf$NEWLAPACK`)**.

---

## Numerical Stability & Verification (`tests/test_qr.m`)

Every routine is verified against exact pure-double backward-stability bounds (`eps = 2^-52` FP64, `2^-23` FP32):

- **`GEQRF` + `ORMQR`:** Reconstruction `||A - Q R||_F / (||A||_F * eps * max(M, N)) <= 10.0`, orthogonality `||Q^T Q - I||_F / (eps * max(M, N)) <= 10.0`, and forward-backward `||Q (Q^T C) - C||_F / (||C||_F * eps * max(M, N)) <= 10.0` across square, tall (`M > N`), wide (`M < N`), prime/odd (`1×1`, `1×17`, `17×1`, `31×19`, `65×65`, `129×97`, `513×257`), and padded-stride (`lda > N` with `0xA5` canary bytes) matrices.
- **Adversarial & Ill-Conditioned Matrices:** All-zero matrices, repeated-column rank-deficient matrices, Wilkinson and Hilbert matrices, extreme scaling (`1e140`, `1e-140` in FP64), and ill-conditioned `GELS` / `TSQR_GELS` (`kappa = 10^6` FP64, `10^3` FP32).
- **`GELS` & `TSQR_GELS`:** Non-zero residual normal-equation orthogonality `||A^T (B - A X)||_F / (||A||_F ||B - A X||_F * eps * max(M, N)) <= 20.0`, exact parity with Apple `$NEWLAPACK` `dgels_`/`sgels_`, and clean `BM_ERR_RANGE` rejection on exact singular `R`.
- **`TSQR`:** Strict upper-triangularity (every entry below diagonal `== 0.0`), `||R^T R - A^T A||_F / (||A||_F^2 * eps * max(M, N)) <= 20.0`, sign-normalized `|R_ii|` parity against `$NEWLAPACK` `dgeqrf_`/`sgeqrf_`, and full coverage of all three GPU `TSQR` tiers (`n <= 64`, `n = 128`, `n = 300 > 256`).
- **Private Buffers & Concurrency:** `MTLStorageModePrivate` cleanly rejected with `BM_ERR_ARG` on `BM_QR_CPU` and `BM_QR_HETERO` across every active buffer slot and accepted (with blit-out numerical check) on `BM_QR_GPU` and `BM_QR_AUTO`; 4-thread CPU + 4-caller shared-handle GPU & HETERO ThreadSanitizer stress (`0` data races).
