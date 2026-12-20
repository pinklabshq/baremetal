# Baremetal Direct Sparse Solver (`dss`)

Direct solvers for sparse linear systems on Apple Silicon: fill-reducing ordering and symbolic analysis, supernodal multifrontal Cholesky, symmetric indefinite LDL^T with Bunch-Kaufman pivots, unsymmetric LU with threshold partial pivoting, and supernodal triangular solves with many right-hand sides. Every numeric stage runs on the 10 performance cores (`src/cpu_dss.c`: pure normal-mode NEON, with Dual-SME2 `bm_sme_sgemm` for large front updates), on the 20-core Metal GPU (`src/gpu_dss.m`: runtime-compiled MSL with `MTLMathModeSafe`), or on both at once through unified memory (`BM_DSS_HETERO`). `libbaremetal.dylib` links no Apple compute framework: `otool -L` and `nm -u` find zero `Accelerate`, `SparseSolvers`, `cblas_`, `vDSP`, `vForce`, `LAPACK`, `BNNS`, `MPS` or `MPSGraph` symbols.

## Hardware & Measurement Baseline

- **Machine:** Apple M4 Pro (`Mac16,7`), 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory
- **Software:** macOS 27.2 (`26B123`), Apple clang 21, CMake 4.0.3, Command Line Tools only (MSL compiled at runtime with `MTLMathModeSafe`)
- **Build:** Release, `-Wall -Wextra -Werror` with zero warnings, `info = NULL` inside every timed loop, zero `addCompletedHandler` callbacks, per-slot `MTLSharedEvent` scratch pool
- **Runs:** every timed run held the machine-wide benchmark lock; the 1-minute load average from background processes was 1.9 to 7.1 during the `bm vs` runs

## Architecture Overview

| Stage | Public API | CPU (`src/cpu_dss.c`) | GPU (`src/gpu_dss.m`) | `BM_DSS_HETERO` |
|---|---|---|---|---|
| **1. Ordering & symbolic analysis** | `bm_dss_analyze_f32`, `bm_dss_symbolic_get_*` | AMD (quotient graph, approximate degrees, element absorption), nested dissection by multilevel spectral bisection with AMD on leaves of at most 160 vertices, RCM, natural or caller order; elimination tree, postorder, column counts, relaxed supernodes, front row lists and the exact pattern of L | runs once on the CPU; the GPU plan (level schedule, front offsets, extend-add maps) is built from it and cached per symbolic analysis | same plan, plus the subtree split |
| **2. Cholesky** `P A P^T = L L^T` | `bm_{cpu,gpu}_dss_chol_factor_f32` (+ `_encode`) | multifrontal over the supernode tree: a dependency-counting worker pool takes ready fronts; 32-column pivot panels in NEON; trailing updates as 16x4 NEON GEMM microkernels, or `bm_sme_sgemm` once an update reaches 2 MFLOP; fronts of 1024 rows or more are shared by all workers | level by level, one threadgroup per front per matrix: `dss_scatter` assembles A, `dss_extadd` adds the children's update matrices, `dss_panel` factors each 32-column panel (direct `/ pivot` division), `dss_update` applies the Schur complement with `simdgroup_float8x8` MMA | the fastest of CPU alone, a split and GPU alone, timed online; a split gives the CPU whole subtrees (one matrix, joined by one `MTLSharedEvent` wait) or whole matrices (a batch) |
| **3. LDL^T** | `bm_{cpu,gpu}_dss_ldlt_factor_f32` (+ `_encode`) | Bunch-Kaufman 1x1 and 2x2 pivots chosen inside each pivot panel; structural zero diagonals are paired with a neighbour during ordering so a 2x2 pivot can cover them; determinant sign and inertia | same pivot rule inside `dss_panel`, 2x2 pairs kept as a bitmask in threadgroup memory | as Cholesky |
| **4. LU** `P_r P A P^T = L U` | `bm_{cpu,gpu}_dss_lu_factor_f32` (+ `_encode`) | threshold partial pivoting among the fully summed rows of each panel (`pivot_tau`, default `1.0`), on the pattern of `A + A^T` | same pivot rule inside `dss_panel`; `dss_update` applies `L21 U12` | as Cholesky |
| **5. Solves & triangular solves** | `bm_{cpu,gpu}_dss_{chol,ldlt,lu}_solve_f32`, `bm_{cpu,gpu}_dss_trsv_f32` (+ `_encode`) | supernodal forward and backward sweeps over the tree; four or more right-hand sides are interleaved so each row's values sit side by side, and every update becomes a register-blocked NEON GEMM; optional refinement with a compensated (TwoSum) residual | level-set sweeps (`dss_fwd`, `dss_bwd`), one threadgroup per supernode and 8 right-hand sides, staged through threadgroup memory, simdgroup-cooperative dot products for the transposed sweeps | one matrix: the fastest of CPU alone, a column split and GPU alone, timed online; batches: matrices split by calibrated rates |

### Key Implementation Details

- **Interleaved multi-column sweeps (`src/cpu_dss.c`).** With `nrhs >= 4` the solve gathers the right-hand sides into `y[i * K + k]`, so a supernode's off-diagonal update is a `K x ns` by `ns x m` product. That product runs through a register-blocked NEON kernel that reads the factor in place, and the diagonal block is solved four rows at a time in registers. Every element is one fused-multiply-add chain whose order does not depend on `K` or the thread split. As a result the forward sweep matches the one-column path bit for bit, and results do not depend on the thread count (`test_multi_rhs_solves`). Zero entries are skipped per row with `vbslq` selects, so a zero column stays exactly zero.
- **Front scheduling on the CPU.** Leaves start at once; a front becomes ready when its last child finishes. Large fronts (1024 rows or more) are split by rows and columns across every worker, so the root separators of 3D problems do not serialize on one core. Dense updates at or above 2 MFLOP go to `bm_sme_sgemm` (Dual-SME2, streaming mode only inside that call; `sme_streaming_only` confirms zero SVE/SME instructions elsewhere).
- **GPU kernels.** All shaders compile at runtime with `MTLMathModeSafe`. Pivot divisions are written as `x / pivot`, never `x * (1.0f / pivot)`: G16 flushes the reciprocal of a large pivot to zero. Factorization dispatches the fronts of one tree level together, so a level's fronts run side by side and each level waits only for the one below it. Solves keep eight right-hand sides per threadgroup with staged loads and instruction-level parallelism across them. 2x2 LDL^T pivots are tracked as one bit per column, so threadgroup memory stays small.
- **Single-command-buffer `_encode` API.** All seven `_encode` entry points validate descriptors, buffer lengths, 4-byte offsets (`off4 = 4u` on every slot), aliasing and pipeline limits before they open an encoder. Scratch buffers recycle through an `MTLSharedEvent` pool with zero `addCompletedHandler` callbacks. A factor, a refined solve and all three triangular solves chain inside one `MTLCommandBuffer` (`test_single_cb_encode_canaries`).
- **HETERO placement.** Factorizations (one matrix or a batch) and one-matrix solves time three configurations: CPU alone, a split, and GPU alone. They cycle through all three for the first six calls, then keep the fastest and re-time the other two every 64 calls. A timed choice works where a rate model does not, because the GPU's time hardly follows its share: each tree level has a fixed cost, so on survey shape 19 the GPU takes `0.91 ms` for 21 matrices and `1.09 ms` for 32. A one-matrix factor split gives the CPU whole subtrees sized by flop counts, and only the fronts on the paths from those subtrees to the root wait for the CPU. The share of a batch split, and the split of a batched solve, come from calibrated CPU and GPU rates (EMA, 3 calibration calls, a 0.08 to 0.96 GPU share, hysteresis 0.015). A batched solve also stays off the GPU when the GPU's share alone would take longer than the whole call on the CPU. `bm_gpu_dss_set_split` fixes the share.
- **Statuses and buffers.** `BM_ERR_NONFINITE` outranks `BM_ERR_RANGE` across a batch on CPU, GPU, HETERO and `_encode`, with and without `info`. `BM_DSS_CPU` and `BM_DSS_HETERO` reject `MTLStorageModePrivate` buffers with `BM_ERR_ARG`; `BM_DSS_GPU` and `BM_DSS_AUTO` accept them. A call whose factor and working memory would pass 6 GiB returns `BM_ERR_RANGE` before it allocates.

## Verification

`tests/test_dss.m` runs as `test_dss` (CPU, no GPU) and `dss_hw` (GPU, HETERO and AUTO). Every reference below is computed in `double`.

1. **Ordering and symbolic analysis (`test_symbolic`).** On a 12x12 9-point grid under AMD, ND, RCM and natural order: `perm` is a bijection with `iperm` its inverse; every elimination-tree parent is larger than its child or `-1`; the column counts sum to `nnz_l`; the exact pattern of L equals the fill of a dense symbolic elimination of `P A P^T`; the supernodes partition the columns in postorder with consistent levels; `factor_floats` is a multiple of 32. A caller ordering is kept as given, and ND and AMD both produce less fill than natural order.
2. **Factorizations against dense references (`test_reference_factorizations`).** Nine matrices, each run with 1 and 10 threads:
   - SPD: a 2D grid (14x14) under all four orderings and a 3D grid (7x7x7) under ND.
   - Symmetric indefinite: a 16x16 Helmholtz operator with shift 0.7, and a 14x14 saddle point with 40 constraint rows (zero diagonal block).
   - Unsymmetric: two convection-diffusion operators, under ND and AMD.

   For a batch `{A, 2A}`, `log|det|` and its sign match dense LU in `double`, and the second matrix's value is larger by exactly `n log 2`. The LDL^T inertia matches the closed-form Helmholtz spectrum and the saddle point's `(196, 40, 0)`. Three right-hand sides per matrix solve with backward error `|b - A x| / (|A|_F |x| + |b|)` below `1e-5`; with two refinement steps it drops below `1e-6`. Every triangular solve composes to the full solve to within `1e-5`.
3. **Many right-hand sides (`test_multi_rhs_solves`).** A 9x9x9 SPD grid, a saddle point, a Helmholtz operator with shift 2.9, and a convection-diffusion LU are each solved with K = 4, 7, 16 and 37. Each K runs with 1 thread, 3 threads and every performance core, and all three results are byte-identical. The interleaved forward sweep matches the one-column sweep bit for bit, every column stays within backward error `1e-5`, and zero columns stay exactly zero.
4. **Float extremes (`test_extremes`).** A grid scaled to `1e-35` and to `1e35` factors and solves with finite summaries and backward error below `1e-5`.
5. **Statuses (`test_error_priority`, `test_gpu_error_priority`).**
   - Across a batch, a NaN in one matrix gives `BM_ERR_NONFINITE` even when another matrix is indefinite, with 1 and 10 threads, with and without `info`.
   - An infinite shift gives `BM_ERR_NONFINITE`, and a shift that makes A indefinite gives `BM_ERR_RANGE`.
   - A singular path Laplacian under LDL^T gives `BM_ERR_RANGE`. With `BM_DSS_FLAG_ALLOW_SINGULAR` it factors with inertia `(n-1, 0, 1)` and `log|det| = -inf`.
   - An LU matrix with a zero column gives `BM_ERR_RANGE` on CPU, GPU, AUTO and HETERO. On the CPU, adding a NaN to the other matrix of the batch turns it into `BM_ERR_NONFINITE`.
   - `_encode` writes the same statuses into its summary buffer.
6. **Engine parity and buffers (`dss_hw`).**
   - GPU, AUTO, HETERO and fixed HETERO splits match the CPU on factor, determinant, inertia, refined and plain solves, and all three triangular solves.
   - CPU and HETERO reject a private buffer in every slot with `BM_ERR_ARG`; GPU and AUTO run it.
   - One command buffer holds a factor, a refined solve and the `L`, `L^T` and `U` triangular solves, every buffer at a 4-byte offset between `0xA5` guard bytes that stay intact.
   - HETERO runs fixed splits of 0.01 and 0.99 by batch, by subtrees and by right-hand sides, then 66 calibrated calls through a recalibration, each solve checked against the CPU.
   - A 4-thread CPU test and a 4-caller GPU/HETERO/`_encode` test share one handle (`0` TSan reports).

## Head-to-Head `bm vs` Benchmarks (Hot & Cold)

Every case races all of the Apple candidates below and reports the fastest that passes its own accuracy check, chosen again for each size and for hot and cold runs. The candidates are Accelerate `SparseFactor` + `SparseSolve` (or `SparseSolve` on the `SparseSubfactorL` of the factor, for `trsv`):

- **Factorization types.** Cholesky; LDL^T as Apple's default (`ldlt`), `TPP`, `SBK` and unpivoted (`ldltU`); LU as Apple's default (`lu`), `TPP`, `SPP` and unpivoted (`luU`); and QR.
- **Orderings.** Apple's default, AMD, METIS, mtMETIS, and ours passed in as a user ordering (`/ours`).
- **Drivers.** A single call, and a zero-malloc 10-thread GCD driver over the batch or the right-hand-side columns (`gcd/`).
- **`batch_chol` extras.** Dense LAPACK `spotrf` per matrix over GCD (`gcd/spotrf`), and `MPSGraph` Cholesky solves (`exL1`, `exL0`, `L1`, `L0`) where the dense batch fits.

All runs used `bm vs <case> --cold --reps 3`. All 48 hot and cold checks pass, and all 12 `--corrupt ours|base` runs exit `1`.

**Result: we win 8 of 24 hot shapes and 8 of 24 cold shapes.**

| Case | Result |
|---|---|
| `chol_solve` | wins at all four sizes (`1.32x` to `2.05x`) |
| `ldlt_factor` | wins at the three larger sizes (`1.09x` to `2.49x`) |
| `lu_factor` | wins at `32768x1` |
| `chol_factor`, `lu_factor` (other sizes), `batch_chol`, `trsv_levelset` | lose; reasons under each table |

### 1. `dss.hetero.chol_factor.f32` (SPD supernodal Cholesky, 3D random-coefficient diffusion)

| Size | Fastest Apple base (hot) | Hot base (ms) | Hot ours (ms) | **Hot ratio** | Cold base (ms) | Cold ours (ms) | **Cold ratio** | Ours accuracy | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `4096x1` | `chol/ours` | 0.683 | 0.928 | 0.736x | 0.661 | 0.981 | 0.674x | backward error `2.85e-09`; ND order | pass |
| `16384x1` | `chol/ours` | 3.059 | 4.141 | 0.739x | 2.862 | 4.383 | 0.653x | backward error `1.23e-09`; ND order | pass |
| `32768x1` | `chol/ours` | 7.912 | 8.747 | 0.905x | 8.172 | 9.057 | 0.902x | backward error `9.33e-10`; ND order | pass |
| `65536x1` | `chol/ours` | 20.078 | 24.981 | 0.804x | 19.955 | 24.780 | 0.805x | backward error `6.95e-10`; ND order | pass |

Apple's Cholesky stays ahead at every size (`0.65x` to `0.91x`). Its fastest run at every size uses our nested-dissection order. With its own orderings, its best trial at `65536x1` is mtMETIS at `23.1 ms` (hot) and its default order takes `33.1 ms`, against our `25.0 ms`. In the survey the GPU speeds up only the largest 2D factor (shape 15, `1.15x` over the CPU).

### 2. `dss.hetero.chol_solve.f32` (forward and backward solve with K right-hand sides)

| Size | Fastest Apple base (hot) | Hot base (ms) | Hot ours (ms) | **Hot ratio** | Cold base (ms) | Cold ours (ms) | **Cold ratio** | Ours accuracy | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `16384x16` | `gcd/chol/metis` | 2.277 | 1.425 | **1.598x** | 2.236 | 1.471 | **1.520x** | backward error `1.75e-09` over 16 systems; ND order | pass |
| `16384x64` | `gcd/chol/def` | 5.501 | 2.689 | **2.046x** | 4.950 | 2.571 | **1.925x** | backward error `1.86e-09` over 64 systems; ND order | pass |
| `65536x16` | `gcd/chol/mtmetis` | 12.869 | 9.101 | **1.414x** | 11.953 | 9.070 | **1.318x** | backward error `1.13e-09` over 16 systems; ND order | pass |
| `65536x64` | `gcd/chol/mtmetis` | 19.398 | 14.057 | **1.380x** | 18.951 | 13.994 | **1.354x** | backward error `1.13e-09` over 64 systems; ND order | pass |

The interleaved multi-column sweep wins at every size against Apple's best, which is its 10-thread GCD driver solving column slices in parallel. In the survey, HETERO runs these solves on the CPU alone, because the GPU solve is slower (shapes 3, 4 and 16).

### 3. `dss.hetero.ldlt_factor.f32` (symmetric indefinite LDL^T, 3D shifted Laplacian)

| Size | Fastest Apple base (hot) | Hot base (ms) | Hot ours (ms) | **Hot ratio** | Cold base (ms) | Cold ours (ms) | **Cold ratio** | Ours accuracy | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `4096x1` | `ldltTPP/mtmetis` | 1.007 | 1.024 | 0.983x | 0.997 | 1.059 | 0.941x | backward error `4.13e-08`; inertia (3825,271,0) want (3825,271,0), log\|det\| rel err `2.5e-08`; ND order | pass |
| `16384x1` | `ldltU/def` | 6.155 | 5.639 | **1.091x** | 6.426 | 4.650 | **1.382x** | backward error `7.08e-08`; inertia (15581,803,0) want (15581,803,0), log\|det\| rel err `8.3e-09`; ND order | pass |
| `32768x1` | `ldltTPP/mtmetis` | 23.362 | 10.037 | **2.328x** | 24.114 | 9.678 | **2.492x** | backward error `1.17e-07`; inertia (31257,1511,0) want (31257,1511,0), log\|det\| rel err `3.7e-08`; ND order | pass |
| `65536x1` | `ldltTPP/ours` | 52.616 | 24.176 | **2.176x** | 51.114 | 23.171 | **2.206x** | backward error `6.1e-08`; inertia (62266,3270,0) want (62266,3270,0), log\|det\| rel err `1.7e-10`; ND order | pass |

The inertia matches the closed-form spectrum at every size. At `4096x1` the fastest Apple run is threshold-pivoted LDL^T with mtMETIS order (`0.98x`). At `16384x1` it is Apple's unpivoted LDL^T, which skips pivoting altogether. At the larger sizes unpivoted LDL^T fails Apple's own accuracy check in some runs (listed as `FAIL` in the trials), and the pivoted variants are `2.2x` to `2.5x` slower than ours.

### 4. `dss.hetero.lu_factor.f32` (unsymmetric convection-diffusion LU)

| Size | Fastest Apple base (hot) | Hot base (ms) | Hot ours (ms) | **Hot ratio** | Cold base (ms) | Cold ours (ms) | **Cold ratio** | Ours accuracy | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `4096x1` | `luU/def` | 1.086 | 1.222 | 0.889x | 1.103 | 1.274 | 0.866x | backward error `2.38e-09`; ND order | pass |
| `16384x1` | `luU/def` | 3.697 | 5.891 | 0.628x | 4.130 | 5.803 | 0.712x | backward error `1.5e-09`; ND order | pass |
| `32768x1` | `luU/def` | 15.363 | 11.407 | **1.347x** | 15.610 | 11.380 | **1.372x** | backward error `1.12e-09`; ND order | pass |
| `8192x8` | `gcd/luU/def` | 6.632 | 10.197 | 0.650x | 6.388 | 9.904 | 0.645x | backward error `2.16e-09` over 8 matrices; ND order | pass |

The fastest Apple LU at every size is `luU`, which does no pivoting at all; ours does partial pivoting (default threshold `1.0`) among each panel's fully summed rows. Against Apple's fastest LU other than `luU` in the same runs (hot trials of `lu`, `luTPP` and `luSPP` under each ordering) the picture is mixed:

| Size | Ours | Apple's fastest LU other than `luU` (trial) |
|---|---:|---:|
| `4096x1` | 1.22 ms | 1.57 ms |
| `16384x1` | 5.89 ms | 4.41 ms |
| `32768x1` | 11.41 ms | 16.25 ms (`lu/ours`) |
| `8192x8` | 10.20 ms | 8.72 ms (`gcd/luTPP`, the last trial the run prints) |

### 5. `gpu.dss.batch_chol.f32` (batched sparse Cholesky factor + solve on the GPU, 2D grids)

| Size | Fastest Apple base (hot) | Hot base (ms) | Hot ours (ms) | **Hot ratio** | Cold base (ms) | Cold ours (ms) | **Cold ratio** | Ours accuracy | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `64x1024` | `gcd/chol/ours` | 0.939 | 4.210 | 0.223x | 0.985 | 4.228 | 0.233x | backward error `2.68e-09` over 64 systems, summary status 0/0; AMD order | pass |
| `128x1024` | `gcd/chol/metis` | 3.007 | 7.921 | 0.380x | 2.052 | 7.934 | 0.259x | backward error `2.72e-09` over 128 systems, summary status 0/0; AMD order | pass |
| `256x1024` | `gcd/chol/mtmetis` | 6.422 | 15.375 | 0.418x | 5.031 | 15.436 | 0.326x | backward error `2.65e-09` over 256 systems, summary status 0/0; AMD order | pass |
| `64x4096` | `gcd/chol/metis` | 7.764 | 17.530 | 0.443x | 4.112 | 17.472 | 0.235x | backward error `1.32e-09` over 64 systems, summary status 0/0; AMD order | pass |

The GPU loses this case by `2.3x` to `4.5x`. The factorization dispatches one threadgroup per front per matrix, level by level, with a barrier between levels. For `n = 1024` matrices the per-level cost dominates: on survey shape 19, 21 matrices take `0.91 ms` of GPU time and 32 matrices take `1.09 ms`. Our CPU comes much closer. On the survey's 64-matrix `n = 1024` grids (shapes 13 and 14) it factors in `0.77 ms` and solves in `0.27 ms`, `1.05 ms` in all against Apple's `0.94 ms` here, and HETERO picks the CPU for those batches.

### 6. `gpu.dss.trsv_levelset.f32` (level-set lower triangular solve on the GPU)

| Size | Fastest Apple base (hot) | Hot base (ms) | Hot ours (ms) | **Hot ratio** | Cold base (ms) | Cold ours (ms) | **Cold ratio** | Ours accuracy | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `16384x32` | `gcd/chol/amd` | 1.456 | 2.668 | 0.546x | 1.465 | 3.149 | 0.465x | L^T solve of the output then P^T: backward error `1.8e-09` over 32 columns; ND order | pass |
| `32768x32` | `gcd/chol/mtmetis` | 3.191 | 6.107 | 0.523x | 3.472 | 6.123 | 0.567x | L^T solve of the output then P^T: backward error `1.42e-09` over 32 columns; ND order | pass |
| `65536x32` | `gcd/chol/metis` | 7.064 | 12.375 | 0.571x | 6.723 | 12.399 | 0.542x | L^T solve of the output then P^T: backward error `1.1e-09` over 32 columns; ND order | pass |
| `65536x64` | `gcd/chol/mtmetis` | 9.915 | 16.724 | 0.593x | 9.726 | 16.722 | 0.582x | L^T solve of the output then P^T: backward error `1.17e-09` over 64 columns; ND order | pass |

The GPU level-set solve reaches `0.47x` to `0.59x` of Apple's 10-thread GCD driver, which splits the columns across cores. Near the root of a nested-dissection tree each level holds a few large supernodes, so the GPU runs only a few threadgroups there. The CPU sweep is about three times faster than the GPU on the same kind of problem: `0.73 ms` against `2.30 ms` on survey shape 11, a 3D grid with `n = 13824` and `K = 32`, and HETERO runs it there.

## 20-Shape Deterministic Survey (`seed=155`)

Twenty deterministic shapes cover every operation, all three kinds, ND and AMD orders, batches and odd right-hand-side counts. Each runs on `BM_DSS_CPU`, `BM_DSS_GPU` and `BM_DSS_HETERO` after warm-up; each time is the median of the last 7 of 16 calls. Solves use the CPU's factor, so parity compares the solves alone; factors compare `log|det|`, its sign and the inertia.

**20/20 pass, worst parity `1.37e-05`.** HETERO lands within `0.91x` to `1.15x` of the CPU on every shape.

| # | Op | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | GPU/CPU | HET/CPU | Split (G/C) | Parity |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `chol_factor` | `grid2d m=128, n=16384, B=1, K=1, ND` | 2.165 | 2.756 | 2.166 | 0.79x | 1.00x | 0/1 | `0.00e+00` (ok) |
| 2 | `chol_factor` | `grid3d m=24, n=13824, B=1, K=1, ND` | 3.441 | 8.723 | 3.499 | 0.39x | 0.98x | 0/1 | `7.23e-08` (ok) |
| 3 | `chol_solve` | `grid2d m=96, n=9216, B=1, K=8, ND` | 0.397 | 1.131 | 0.405 | 0.35x | 0.98x | 0/8 | `4.31e-07` (ok) |
| 4 | `chol_solve` | `grid3d m=20, n=8000, B=1, K=32, ND` | 0.709 | 3.734 | 0.780 | 0.19x | 0.91x | 0/32 | `9.79e-07` (ok) |
| 5 | `ldlt_factor` | `kkt m=80, n=7000, B=1, K=1, ND` | 0.990 | 2.302 | 0.968 | 0.43x | 1.02x | 0/1 | `6.63e-08` (ok) |
| 6 | `ldlt_factor` | `helmholtz m=100, n=10000, B=1, K=1, ND` | 1.478 | 3.111 | 1.493 | 0.48x | 0.99x | 0/1 | `0.00e+00` (ok) |
| 7 | `ldlt_solve` | `helmholtz m=80, n=6400, B=1, K=16, ND` | 0.317 | 1.301 | 0.313 | 0.24x | 1.01x | 0/16 | `1.37e-05` (ok) |
| 8 | `lu_factor` | `convdiff m=100, n=10000, B=1, K=1, ND` | 1.637 | 3.641 | 1.655 | 0.45x | 0.99x | 0/1 | `0.00e+00` (ok) |
| 9 | `lu_factor` | `convdiff m=140, n=19600, B=1, K=1, ND` | 3.141 | 4.700 | 3.135 | 0.67x | 1.00x | 0/1 | `0.00e+00` (ok) |
| 10 | `lu_solve` | `convdiff m=90, n=8100, B=1, K=8, ND` | 0.362 | 0.895 | 0.369 | 0.40x | 0.98x | 0/8 | `0.00e+00` (ok) |
| 11 | `trsv_L` | `grid3d m=24, n=13824, B=1, K=32, ND` | 0.731 | 2.295 | 0.720 | 0.32x | 1.02x | 0/32 | `0.00e+00` (ok) |
| 12 | `trsv_LT` | `grid2d m=128, n=16384, B=1, K=16, ND` | 0.446 | 1.396 | 0.459 | 0.32x | 0.97x | 0/16 | `3.86e-07` (ok) |
| 13 | `batch_chol_factor` | `grid2d m=32, n=1024, B=64, K=1, AMD` | 0.774 | 2.335 | 0.768 | 0.33x | 1.01x | 0/64 | `1.71e-07` (ok) |
| 14 | `batch_chol_solve` | `grid2d m=32, n=1024, B=64, K=1, AMD` | 0.274 | 1.909 | 0.289 | 0.14x | 0.95x | 0/64 | `1.43e-07` (ok) |
| 15 | `chol_factor` | `grid2d m=200, n=40000, B=1, K=1, ND` | 5.285 | 4.590 | 4.601 | 1.15x | 1.15x | 1/0 | `7.15e-08` (ok) |
| 16 | `chol_solve` | `grid3d m=32, n=32768, B=1, K=64, ND` | 6.000 | 20.724 | 6.018 | 0.29x | 1.00x | 0/64 | `1.32e-06` (ok) |
| 17 | `ldlt_solve` | `kkt m=60, n=4000, B=1, K=4, ND` | 0.137 | 0.923 | 0.141 | 0.15x | 0.97x | 0/4 | `5.58e-07` (ok) |
| 18 | `lu_solve` | `convdiff m=120, n=14400, B=1, K=33, ND` | 1.071 | 2.572 | 1.073 | 0.42x | 1.00x | 0/33 | `0.00e+00` (ok) |
| 19 | `batch_ldlt_factor` | `helmholtz m=24, n=576, B=32, K=1, AMD` | 0.264 | 1.188 | 0.279 | 0.22x | 0.94x | 0/32 | `1.14e-07` (ok) |
| 20 | `trsv_U` | `convdiff m=100, n=10000, B=1, K=8, ND` | 0.266 | 0.567 | 0.264 | 0.47x | 1.01x | 0/8 | `0.00e+00` (ok) |

## 30-Second Sustained Thermal Holds

| Workload | Shape | Duration | Calls | Median (ms) | First 5 s (ms) | Last 5 s (ms) | Drift | Throughput | Thermal state |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dss.hetero.chol_solve.f32` | `65536x16` | 30.0 s | 2,988 | 9.037 | 9.064 | 9.035 | **-0.32%** | 113.0 GFLOP/s | `nominal -> nominal` |
| `gpu.dss.trsv_levelset.f32` | `65536x32` | 30.0 s | 2,429 | 12.343 | 12.356 | 12.338 | **-0.15%** | 82.7 GFLOP/s | `nominal -> nominal` |

## Verification & Hygiene Summary

- **Compiler and headers.** C11 and C++17 `-Wall -Wextra -Wpedantic -Werror` checks are clean on `include/baremetal/dss.h` and `include/baremetal/baremetal.h`. Release, Debug, ASan+UBSan and TSan builds each have `0` warnings under `-Wall -Wextra -Werror`.
- **Sanitizers.**
  - Debug: `test_dss` and `test_dss hw` pass.
  - ASan+UBSan (`halt_on_error=1`): `test_dss`, `test_dss hw` and 6/6 `bm vs --quick --reps 1` pass.
  - TSan (`halt_on_error=1`): `test_dss` and `test_dss hw` pass with `0` reports.
- **Binary and ISA.** `otool -L build/libbaremetal.dylib` lists only `Foundation`, `Metal`, `IOKit`, `libSystem.B.dylib`, `CoreFoundation` and `libobjc.A.dylib`, and `nm -u` finds zero Apple compute symbols. `sme_streaming_only` passes with `test_dss` in its list. `bm info` is byte-identical to `origin/main`.
- **Corruption and stability.** `12/12` `bm vs <case> --corrupt ours|base` runs exit `1`, and `3x` `test_dss hw` stress runs pass with `0` failures.
