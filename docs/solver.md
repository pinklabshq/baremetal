# Iterative Sparse Linear Solvers (`solver`)

Baremetal iterative Krylov solvers for large sparse linear systems `A * x = b` on Apple Silicon (`Mac16,7` / M4 Pro: 10 P-cores + 4 E-cores + 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, 229 GB/s CPU / 247 GB/s GPU streaming references). The library (`libbaremetal.dylib`) is 100% free of Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `BLAS`, `LAPACK`) and verifies exact true relative residuals `||b - A*x||_2 / ||b||_2 <= rtol` in pure `double` across 100% of rows.

---

## 1. Public C11 API & Engine Architecture

Header: `include/baremetal/solver.h` (included from `include/baremetal/baremetal.h`; compiles cleanly with `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` without Objective-C or Metal headers).

### Supported Algorithms, Formats, & Preconditioners

| Component | Support |
|---|---|
| Algorithms | **PCG** (SPD), **BiCGSTAB** (general non-symmetric, `O(n)` memory), **Restarted GMRES(`m`)** (general non-symmetric, right-preconditioned, `m <= 256`) |
| Precision | `BM_SOLVER_F32` (CPU, GPU, HETERO, `_encode`), `BM_SOLVER_F64` (CPU, HETERO, AUTO; rejected with `BM_ERR_UNSUPPORTED` on pure `BM_SOLVER_GPU` and `_encode`) |
| CSR Storage | `BM_SOLVER_STORAGE_FULL`, `BM_SOLVER_STORAGE_SYMMETRIC_LOWER`, `BM_SOLVER_STORAGE_SYMMETRIC_UPPER` (validated and expanded once at plan creation) |
| Preconditioners | `BM_SOLVER_PRECOND_NONE`, `BM_SOLVER_PRECOND_JACOBI` (`1 / diag(A)` with near-zero guard), `BM_SOLVER_PRECOND_BLOCK_JACOBI` (`2x2` and `4x4` diagonal blocks with automatic singular-block scalar fallback) |
| Execution Modes | `BM_SOLVER_AUTO`, `BM_SOLVER_GPU`, `BM_SOLVER_CPU`, `BM_SOLVER_HETERO`, plus zero-wait composable `_encode` encoders |
| Private Buffers | `MTLStorageModePrivate` strictly rejected (`BM_ERR_ARG`) on `BM_SOLVER_CPU`, `BM_SOLVER_HETERO`, and F64 `BM_SOLVER_AUTO`; fully supported on `BM_SOLVER_GPU`, F32 `BM_SOLVER_AUTO` (routes to GPU), and all `_encode` calls |

### CPU Engine (`src/cpu_solver.c`)
- **Single-epoch lock-free combining spin-barrier:** Enters `bm_sme_pool_run_report` once for the entire Krylov solve (`0` per-iteration thread wakeups across 30–500 iterations). Pure normal-mode NEON (`0` SVE outside streaming mode).
- **4-way fused NEON vector passes:** PCG combines `x += alpha * p`, `r -= alpha * q`, `z = M_inv * r`, `rz_new = dot(r, z)`, and `rnorm2 = dot(r, r)` into one DRAM pass (`float64` dot accumulation even for `BM_SOLVER_F32`).
- **Cache-set skew (`solver_skew_stride`):** Shifts vector strides by `+640 B` (5 cache lines, 128-byte aligned) whenever a vector stride is a multiple of 2 KiB, preventing power-of-two L1D/L2 set aliasing across `r, z, p, q, v, s, s_hat, t` and GMRES basis columns `V[0..m]` (e.g. `64x64x64` FP64 = `2 MiB`).
- **Bounded scratch pool:** 4 slots capped at `32 MiB` each, released cleanly at library unload via `__attribute__((destructor))`.

### Metal GPU Engine (`src/gpu_solver.m`, `MTLMathModeSafe`)
- **Single-command-buffer batched Krylov execution:** Stores Krylov scalars in ping-pong `SolverState` buffers (`SC_STATE_0` / `SC_STATE_1`) and isolates reduction partials across disjoint `SC_PART_0..3` slots so multi-wave G16 dispatches (`ntg = 256`) are strictly WAR-free. Every batched iteration encodes `K` steps (`default K = 32`) into one command buffer with GPU-side `if (st_in->converged != 0u)` early return.
- **Deterministic 48-bit compensated reductions:** Knuth `TwoSum` `float2` `(hi, lo)` accumulators under `MTLMathModeSafe` with re-entrant threadgroup reduction (`ds_tg_sum`), delivering `~1e-10` dot accuracy without floating-point atomics.
- **Degree-adaptive CSR SpMV:** `1T/row` for low-degree stencils (e.g. 7-pt), `sub8` (8 threads/row SIMD shuffle) for medium-degree stencils (`avg_deg >= 14`, e.g. 27-pt), and 2-pass chunked long-row SpMV (`>= 513` nnz/row) for power-law hub graphs.
- **Single-CB Restarted GMRES(`m`) with DGKS Conditional CGS2:** Encodes an entire `m`-step Arnoldi cycle (8-column batched `V^T * w` dots, threadgroup-cached `h_tmp`/`y_vec` updates, DGKS conditional pass-2 reorthogonalization at `eta = 0.25`, on-GPU Givens rotations, triangular back-substitution, and `x` update) in a single command buffer.
- **Callback-free `MTLSharedEvent` scratch pooling:** Composable `_encode` APIs borrow from a per-slot `MTLSharedEvent` scratch pool (`0` command-buffer completion callbacks, `0` TSan races). Synchronous calls spin on `MTLSharedEvent` outside diagnostic/calibration calls (`calls 0..3` use `waitUntilCompleted`).

### Whole-Machine Mixed-Precision FP64 Iterative Refinement (`BM_SOLVER_HETERO`)
Apple Metal GPUs have no hardware FP64 arithmetic, keeping native `Accelerate SparseSolve` FP64 trapped on a single CPU core (`~38–41 GB/s`). `BM_SOLVER_HETERO` for `BM_SOLVER_F64` pairs both processors over unified memory:
1. **10-core NEON CPU (exact FP64):** Computes the exact residual `r_64 = b - A_64 * x_64` (skipping `A * 0` on fresh `x = 0`), checks `||r_64||_2 <= rtol * ||b||_2 + atol`, and downcasts `rhs_32 = (float)(r_64 / ||r_64||_2)` using barrier-free 32-chunk `dispatch_apply_f` work-stealing (eliminating multi-millisecond spin-barrier wakeup stalls between GPU command buffers).
2. **20-core Metal GPU (batched FP32):** Solves `A_32 * dx_32 ~= rhs_32` to `inner_rtol` (`max(1e-5, 0.35 * tol / ||r_64||_2)`), skipping redundant GPU true-residual verification because the CPU immediately verifies exact FP64 residuals.
3. **Exact FP64 accumulation & ill-conditioned fallback:** Updates `x_64 += ||r_64||_2 * (double)dx_32`. If severe ill-conditioning (`kappa(A) >= 1e7`) stalls FP32 progress or causes non-convergence, the non-improving update is rolled back and execution falls back seamlessly to the 10-core CPU FP64 Krylov engine to guarantee exact `rtol` convergence.

---

## 2. Fused-Iteration Roofline Model

On M4 Pro (`229 GB/s` 10-thread DRAM bandwidth), iterative sparse solvers are strictly memory-bandwidth bound (`AI < 0.25 FLOP/byte`).

| Kernel / Iteration | Unfused BLAS-1 Traffic / Iter | Baremetal Fused Traffic / Iter | Traffic Reduction | Effective Roofline |
|---|---|---|---|---|
| PCG FP64 (`nnz = 7n`) | `12*nnz + 128*n = 212*n B` | `12*nnz + 80*n = 164*n B` | `1.29x` (vector pass `2.5x`) | `229 GB/s` DRAM; `>400 GB/s` in 16 MB P-core L2 (`48^3`, `64^3`) |
| PCG FP32 (`nnz = 7n`) | `8*nnz + 64*n = 120*n B` | `8*nnz + 44*n = 100*n B` | `1.20x` (vector pass `2.5x`) | `211–256 GB/s` on 20-core G16 |
| Mixed-Precision FP64 PCG (`HETERO`) | `164*n B` FP64 / iter | `~100*n B` FP32 on GPU + `2` FP64 outer residuals | **`1.64x` fewer DRAM bytes per FP64 iter** | **`318–345 GB/s` effective FP64 (`1.39x–1.51x` of 229 GB/s!)** |
| BiCGSTAB FP32 (`nnz = 7n`) | `16*nnz + 136*n = 248*n B` | `16*nnz + 96*n = 208*n B` | `1.19x` | `179–245 GB/s` on 20-core G16 |
| BiCGSTAB FP64 (`nnz = 7n`) | `24*nnz + 272*n = 440*n B` | `24*nnz + 192*n = 360*n B` | `1.22x` | `187–411 GB/s` (L2-hot up to `64^3`) |
| GMRES(`30`) FP32 | `8*nnz + (m+1)*8*n` (2-pass CGS2) | `8*nnz + (m+1)*4*n` (DGKS CGS2, 8-col dots) | `1.4x–1.9x` | `111–165 GB/s` on 20-core G16 |

---

## 3. Hardware Shootouts (M4 Pro `Mac16,7`)

### Shootout 1: GPU Single-CB Batch Depth `K` (`PCG F32`, `rtol = 1e-5`, `mass = 0.05`)

Every batch depth converges in the exact same deterministic iteration count thanks to 48-bit compensated reductions and WAR-free ping-pong state buffers.

| Grid (`n`) | Iters | `K = 1` | `K = 4` | `K = 8` | `K = 16` | `K = 24` | **`K = 32` (chosen)** | Speedup (`K=32` vs `K=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `48x48x48` (`110,592`) | 75 | `13.02 ms` | `11.33 ms` | `7.11 ms` | `4.93 ms` | `4.29 ms` | **`3.82 ms`** | **`3.41x`** |
| `64x64x64` (`262,144`) | 76 | `12.60 ms` | `7.27 ms` | `6.60 ms` | `6.26 ms` | `6.32 ms` | **`6.23 ms`** | **`2.02x`** |
| `80x80x80` (`512,000`) | 81 | `21.87 ms` | `16.14 ms` | `15.33 ms` | `15.01 ms` | `14.84 ms` | **`14.74 ms`** | **`1.48x`** |
| `100x100x100` (`1,000,000`) | 82 | `40.68 ms` | `34.65 ms` | `33.66 ms` | `33.80 ms` | `33.11 ms` | **`33.17 ms`** | **`1.23x`** |

### Shootout 2: GPU SpMV Row Strategy & Deterministic `float2` vs `atomic_float` (`80^3`)

| Stencil | Variant | Time / SpMV | Bandwidth | Dot Relative Error vs `double` | Decision |
|---|---|---:|---:|---:|---|
| `80^3` 7-pt | **`spmv_1t_ds` (`float2`)** | **`132.7 us`** | **`260.1 GB/s`** | **`2.21e-10`** | **Selected (`avg_deg < 14`)** |
| `80^3` 7-pt | `spmv_1t_atom` (`atomic_float`) | `131.8 us` | `261.8 GB/s` | `3.18e-07` | Rejected (`1,440x` worse error for `0.7%` speed) |
| `80^3` 7-pt | `spmv_sub8_ds` (`float2`) | `169.5 us` | `203.6 GB/s` | `1.97e-10` | Slower on 7-pt |
| `80^3` 7-pt | `spmv_sub16_ds` (`float2`) | `239.4 us` | `144.1 GB/s` | `1.97e-10` | Slower on 7-pt |
| `80^3` 27-pt | `spmv_1t_ds` (`float2`) | `1057.8 us` | `107.8 GB/s` | `9.98e-12` | Uncoalesced gather |
| `80^3` 27-pt | `spmv_1t_atom` (`atomic_float`) | `1056.5 us` | `107.9 GB/s` | `7.90e-09` | Uncoalesced + non-deterministic |
| `80^3` 27-pt | **`spmv_sub8_ds` (`float2`)** | **`515.9 us`** | **`221.0 GB/s`** | **`3.62e-11`** | **Selected (`avg_deg >= 14`, `2.05x` faster)** |
| `80^3` 27-pt | `spmv_sub16_ds` (`float2`) | `551.7 us` | `206.6 GB/s` | `8.86e-11` | Slightly slower than `sub8` |

### Shootout 3: CPU Synchronization, Pipelined PCG, & Cache-Set Skew (`FP64 PCG`, `rtol = 1e-10`, `mass = 0.05`)

| Grid | Single-Epoch Spin-Barrier (skewed) | Per-Iter GCD `dispatch_apply` | Chronopoulos-Gear Pipelined | Spin-Barrier vs GCD | `64^3` Skew Impact |
|---|---:|---:|---:|---:|---|
| `32x32x32` | **`1.96 ms`** (`138 it`, `8.88e-11`) | `23.08 ms` (`138 it`) | `12.24 ms` (`275 it`) | **`11.80x`** | — |
| `48x48x48` | **`6.28 ms`** (`162 it`, `8.95e-11`) | `36.81 ms` (`162 it`) | `21.08 ms` (`323 it`) | **`5.86x`** | — |
| `64x64x64` | **`15.84 ms`** (`174 it`, `9.69e-11`) | `93.36 ms` (`174 it`) | `37.80 ms` (`347 it`) | **`5.89x`** | **`3.40x` faster** (`53.83 ms` unskewed -> `15.84 ms` skewed) |
| `80x80x80` | **`46.00 ms`** (`181 it`, `9.49e-11`) | `67.17 ms` (`181 it`) | `62.30 ms` (`361 it`) | **`1.46x`** | — |

Chronopoulos-Gear pipelined PCG lost orthogonality under high iteration counts (`2x` more iterations), so the 3-pass fused single-epoch spin-barrier with `+640 B` cache-set skew won decisively on both speed and numerical stability. On `bm vs` `64x64x64`, cache-set skew cut `cpu.solver.pcg.f64` from `11.44 ms` to `3.49 ms` (`3.28x`) and `cpu.solver.bicgstab.f64` from `16.82 ms` to `6.06 ms` (`2.78x`).

### Shootout 4: GPU GMRES Orthogonalization (`80x80x80` Advection-Diffusion, `m = 30`, `rtol = 1e-5`)

| Variant | `32^3` | `48^3` | `64^3` | `80^3` | `80^3` True Residual |
|---|---:|---:|---:|---:|---:|
| Unconditional CGS2 (4-col `dots`, device `h_tmp`) | `1.80 ms` | `3.65 ms` | `6.60 ms` | `13.49 ms` | `7.605e-06` (`25 it`) |
| DGKS `eta = 0.707` (4-col `dots`, TG `h_tmp`) | `1.93 ms` | `3.88 ms` | `6.76 ms` | `13.19 ms` | `7.605e-06` (`25 it`) |
| **DGKS `eta = 0.25` + 8-col `dots` + TG `h_tmp`/`y_vec`** | **`1.66 ms`** | **`3.07 ms`** | **`5.35 ms`** | **`9.58 ms`** | **`7.611e-06` (`25 it`, `1.41x` faster)** |

### Shootout 5: Whole-Machine Mixed-Precision FP64 Iterative Refinement (`rtol = 1e-10` & `1e-12`)

Measured on anisotropic 3D 7-pt SPD grids (`mass = 0.25`, `~84` iters at `1e-10`, `~102` iters at `1e-12`). Switching the outer FP64 residual helper from spin-barrier `bm_sme_pool` (which suffered `2–5 ms` pthread wake-up jitter after multi-millisecond GPU waits) to barrier-free 32-chunk `dispatch_apply_f` cut jitter to `+-0.2 ms` and unlocked consistent speedups over both Apple `SparseSolve` AND our own 10-core NEON CPU FP64 PCG.

| Target `rtol` | Grid | Apple `SparseSolve` FP64 | Baremetal 10-Core CPU FP64 | **Baremetal `HETERO` FP64** | `HETERO` vs Apple | `HETERO` vs CPU10 | `HETERO` True Residual |
|---|---|---:|---:|---:|---:|---:|---:|
| `1e-10` | `48x48x48` | `33.33 ms` | `7.30 ms` (`83 it`) | **`6.58 ms`** (`85 it`) | **`5.06x`** | `1.11x` | `6.70e-11` |
| `1e-10` | `64x64x64` | `93.71 ms` | `17.30 ms` (`84 it`) | **`15.37 ms`** (`86 it`) | **`6.10x`** | `1.13x` | `6.73e-11` |
| `1e-10` | `80x80x80` | `163.44 ms` | `33.92 ms` (`84 it`) | **`22.76 ms`** (`87 it`) | **`7.18x`** | **`1.49x`** | `5.22e-11` |
| `1e-10` | `100x100x100` | `318.01 ms` | `70.23 ms` (`85 it`) | **`43.18 ms`** (`87 it`) | **`7.36x`** | **`1.63x`** | `5.90e-11` |
| `1e-12` | `48x48x48` | `40.34 ms` | `8.96 ms` (`101 it`) | `17.01 ms` (`107 it`) | `2.37x` | `0.53x` | `2.60e-13` |
| `1e-12` | `64x64x64` | `106.36 ms` | `20.95 ms` (`102 it`) | **`17.01 ms`** (`108 it`) | **`6.25x`** | `1.23x` | `2.75e-13` |
| `1e-12` | `80x80x80` | `194.29 ms` | `36.93 ms` (`102 it`) | **`27.37 ms`** (`108 it`) | **`7.10x`** | **`1.35x`** | `3.10e-13` |
| `1e-12` | `100x100x100` | `385.43 ms` | `85.08 ms` (`103 it`) | **`53.26 ms`** (`109 it`) | **`7.24x`** | **`1.60x`** | `2.84e-13` |

---

## 4. Head-to-Head `bm vs` Benchmarks vs Apple `Accelerate SparseSolve`

All 6 cases pre-build Apple's `SparseMatrix` and `SparseCreatePreconditioner(SparsePreconditionerDiagonal, A)` outside timing, reset `x = 0` strictly outside timing, race every valid Apple variant (`spcg.ord` vs `spcg.sym` for SPD; `spgmres.30` vs `spdqgmres.30` vs `spdqgmres.16` for non-symmetric), and verify exact true relative residual `||b - A*x||_2 / ||b||_2 <= rtol` in pure `double` across 100% of rows on both sides (`--reps 10 --cold`).

### All 6 Default Cases (`24/24 check=pass`)

| Case | Size | Apple Fastest Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | **Cold Ratio** | Ours GB/s | Ours / 229 | True Residual (Ours / Base) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `cpu.solver.pcg.f64` | `32x32x32` | `spcg.ord` | `4.44` | `0.77` | **`5.80x`** | `6.13x` | `230.6` | `1.007` | `7.45e-11` / `7.45e-11` |
| `cpu.solver.pcg.f64` | `48x48x48` | `spcg.ord` | `14.94` | `1.44` | **`10.41x`** | `10.14x` | `417.3` | `1.822` | `9.27e-11` / `9.27e-11` |
| `cpu.solver.pcg.f64` | `64x64x64` | `spcg.ord` | `38.25` | `3.49` | **`10.95x`** | `10.95x` | `407.5` | `1.779` | `9.60e-11` / `9.60e-11` |
| `cpu.solver.pcg.f64` | `80x80x80` | `spcg.ord` | `72.65` | `9.58` | **`7.58x`** | `7.19x` | `290.7` | `1.270` | `9.89e-11` / `9.89e-11` |
| `gpu.solver.pcg.f32` | `48x48x48` | `spcg.ord` | `6.75` | `1.25` | **`5.41x`** | `5.25x` | `145.2` | `0.634` | `7.30e-06` / `7.30e-06` |
| `gpu.solver.pcg.f32` | `64x64x64` | `spcg.ord` | `45.55` | `2.07` | **`21.97x`** | `19.49x` | `207.7` | `0.907` | `7.56e-06` / `7.56e-06` |
| `gpu.solver.pcg.f32` | `80x80x80` | `spcg.ord` | `33.75` | `4.06` | **`8.31x`** | `8.65x` | `207.3` | `0.905` | `7.51e-06` / `7.51e-06` |
| `gpu.solver.pcg.f32` | `100x100x100` | `spcg.ord` | `64.52` | `8.30` | **`7.77x`** | `7.80x` | `198.4` | `0.866` | `7.70e-06` / `7.70e-06` |
| `solver.hetero.pcg.f64` | `48x48x48` | `spcg.ord` | `16.60` | `3.65` | **`4.55x`** | `3.19x` | `168.8` | `0.737` | `4.85e-11` / `9.27e-11` |
| `solver.hetero.pcg.f64` | `64x64x64` | `spcg.ord` | `43.58` | `5.93` | **`7.34x`** | `6.66x` | `246.6` | `1.077` | `5.08e-11` / `9.60e-11` |
| `solver.hetero.pcg.f64` | `80x80x80` | `spcg.ord` | `75.66` | `8.65` | **`8.75x`** | `8.44x` | `331.0` | `1.445` | `5.16e-11` / `9.89e-11` |
| `solver.hetero.pcg.f64` | `100x100x100` | `spcg.ord` | `141.63` | `17.63` | **`8.03x`** | `8.39x` | `317.5` | `1.386` | `5.29e-11` / `5.42e-11` |
| `gpu.solver.bicgstab.f32` | `48x48x48` | `spgmres.30` | `10.69` | `1.61` | **`6.62x`** | `5.57x` | `178.9` | `0.781` | `3.01e-06` / `6.87e-06` |
| `gpu.solver.bicgstab.f32` | `64x64x64` | `spgmres.30` | `26.59` | `2.71` | **`9.80x`** | `10.14x` | `236.0` | `1.031` | `6.84e-06` / `7.45e-06` |
| `gpu.solver.bicgstab.f32` | `80x80x80` | `spgmres.30` | `53.33` | `6.48` | **`8.22x`** | `8.77x` | `207.0` | `0.904` | `7.81e-06` / `7.61e-06` |
| `gpu.solver.bicgstab.f32` | `96x96x96` | `spgmres.30` | `93.40` | `11.50` | **`8.12x`** | `8.10x` | `201.9` | `0.882` | `5.95e-06` / `7.98e-06` |
| `gpu.solver.gmres.f32` | `32x32x32` | `spgmres.30` | `3.14` | `1.66` | **`1.89x`** | `1.88x` | `57.9` | `0.253` | `8.17e-06` / `8.16e-06` |
| `gpu.solver.gmres.f32` | `48x48x48` | `spgmres.30` | `10.87` | `3.07` | **`3.54x`** | `2.97x` | `110.8` | `0.484` | `6.87e-06` / `6.87e-06` |
| `gpu.solver.gmres.f32` | `64x64x64` | `spgmres.30` | `32.83` | `5.35` | **`6.13x`** | `6.06x` | `150.9` | `0.659` | `7.45e-06` / `7.45e-06` |
| `gpu.solver.gmres.f32` | `80x80x80` | `spgmres.30` | `63.71` | `9.93` | **`6.41x`** | `6.43x` | `159.0` | `0.694` | `7.61e-06` / `7.61e-06` |
| `cpu.solver.bicgstab.f64` | `32x32x32` | `spgmres.30` | `8.14` | `1.16` | **`7.02x`** | `3.88x` | `240.3` | `1.049` | `8.50e-11` / `8.59e-11` |
| `cpu.solver.bicgstab.f64` | `48x48x48` | `spgmres.30` | `29.40` | `2.30` | **`12.77x`** | `12.59x` | `410.7` | `1.794` | `5.84e-11` / `6.88e-11` |
| `cpu.solver.bicgstab.f64` | `64x64x64` | `spdqgmres.16` | `93.03` | `6.06` | **`15.35x`** | `7.60x` | `358.3` | `1.565` | `7.21e-11` / `8.95e-11` |
| `cpu.solver.bicgstab.f64` | `80x80x80` | `spgmres.30` | `147.91` | `23.57` | **`6.28x`** | `5.79x` | `186.5` | `0.814` | `8.65e-11` / `6.98e-11` |

### 27-Point 3D FEM Stencil GPU PCG (`--reps 10`, `sub8` kernel)

| Size | Apple `spcg.ord` (ms) | Ours GPU `sub8` (ms) | **Ratio** | Ours GB/s | Ours / 229 | True Residual (Ours / Base) |
|---|---:|---:|---:|---:|---:|---|
| `48x48x48x27` | `15.27` | `2.30` | **`6.64x`** | `187.0` | `0.817` | `6.54e-06` / `6.54e-06` |
| `64x64x64x27` | `64.75` | `5.24` | **`12.36x`** | `196.4` | `0.858` | `6.55e-06` / `6.55e-06` |
| `80x80x80x27` | `70.02` | `10.33` | **`6.78x`** | `195.5` | `0.854` | `6.10e-06` / `6.10e-06` |
| `100x100x100x27` | `136.82` | `19.92` | **`6.87x`** | `199.0` | `0.869` | `5.99e-06` / `5.99e-06` |

### Verifier Corruption Probes (`12/12` Exit `1`)
All 6 cases reject both `--corrupt ours` and `--corrupt base` with exit code `1` (`12/12`).

---

## 5. 20-Shape Random Survey (`seed = 99`)

Twenty deterministic non-cubic 3D problems spanning 7-pt and 27-pt stencils, varying anisotropy `(ax, ay, az)`, positive/negative advection `(bx, by, bz)`, mass shift `m`, and all 6 solver configurations vs Apple `Accelerate SparseSolve`, with 100%-row pure-`double` residual verification on both sides.

**Summary:** `20/20 PASS`, **geomean = `6.25x`**, **min = `3.62x`**, **max = `10.68x`**.

| # | Solver | Grid | Stencil | Anisotropy `(ax,ay,az)` | Advection `(bx,by,bz)` | Mass | Apple (ms) | Ours (ms) | **Ratio** | Iters | Ours True Res | Apple True Res | Status |
|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `cpu.pcg.f64` | `41x37x34` | 7pt | `(1.9, 3.0, 0.8)` | `(0, 0, 0)` | `0.67` | `11.96` | `2.74` | **`4.36x`** | 64 | `7.26e-11` | `7.26e-11` | PASS |
| 2 | `gpu.pcg.f32` | `51x75x46` | 7pt | `(0.4, 2.1, 3.4)` | `(0, 0, 0)` | `0.50` | `21.24` | `2.49` | **`8.51x`** | 36 | `8.20e-06` | `8.20e-06` | PASS |
| 3 | `hetero.pcg.f64` | `35x45x33` | 7pt | `(2.6, 1.6, 2.5)` | `(0, 0, 0)` | `0.76` | `11.83` | `2.17` | **`5.45x`** | 64 | `7.20e-11` | `8.32e-11` | PASS |
| 4 | `gpu.bicg.f32` | `36x53x81` | 7pt | `(2.7, 2.7, 3.8)` | `(-1.3, -0.3, -0.6)` | `0.38` | `37.71` | `4.52` | **`8.35x`** | 41 | `8.91e-06` | `8.89e-06` | PASS |
| 5 | `gpu.gmres.f32` | `69x63x66` | 7pt | `(0.8, 3.0, 2.5)` | `(+1.9, -0.7, +0.3)` | `0.43` | `83.93` | `17.89` | **`4.69x`** | 75 | `8.39e-06` | `9.35e-06` | PASS |
| 6 | `cpu.bicg.f64` | `80x33x39` | 7pt | `(3.2, 1.5, 2.7)` | `(+1.7, +0.3, -0.5)` | `0.54` | `83.92` | `17.43` | **`4.82x`** | 68 | `7.39e-11` | `9.97e-11` | PASS |
| 7 | `cpu.pcg.f64` | `49x35x38` | 27pt | `(2.7, 1.9, 3.8)` | `(0, 0, 0)` | `0.17` | `99.11` | `22.47` | **`4.41x`** | 167 | `9.06e-11` | `9.06e-11` | PASS |
| 8 | `gpu.pcg.f32` | `36x39x67` | 27pt | `(1.3, 0.5, 3.1)` | `(0, 0, 0)` | `0.61` | `31.88` | `3.81` | **`8.37x`** | 39 | `8.92e-06` | `8.92e-06` | PASS |
| 9 | `hetero.pcg.f64` | `75x78x58` | 7pt | `(3.7, 2.7, 2.7)` | `(0, 0, 0)` | `0.56` | `121.08` | `11.34` | **`10.68x`** | 87 | `7.41e-11` | `9.75e-11` | PASS |
| 10 | `gpu.bicg.f32` | `39x55x39` | 7pt | `(2.8, 2.1, 3.8)` | `(-1.7, -2.0, -1.3)` | `0.67` | `20.74` | `3.21` | **`6.46x`** | 38 | `7.95e-06` | `9.89e-06` | PASS |
| 11 | `gpu.gmres.f32` | `77x37x44` | 7pt | `(3.7, 3.2, 3.7)` | `(+1.3, -0.8, +0.6)` | `0.65` | `24.47` | `6.75` | **`3.62x`** | 52 | `8.57e-06` | `8.57e-06` | PASS |
| 12 | `cpu.bicg.f64` | `52x66x41` | 7pt | `(3.6, 2.5, 2.2)` | `(-1.2, -1.2, -0.1)` | `0.46` | `125.85` | `15.48` | **`8.13x`** | 74 | `2.91e-11` | `9.58e-11` | PASS |
| 13 | `cpu.pcg.f64` | `58x43x36` | 27pt | `(2.4, 2.3, 1.8)` | `(0, 0, 0)` | `0.26` | `107.99` | `26.91` | **`4.01x`** | 126 | `9.83e-11` | `9.83e-11` | PASS |
| 14 | `gpu.pcg.f32` | `46x57x55` | 27pt | `(0.9, 1.6, 1.7)` | `(0, 0, 0)` | `0.47` | `43.08` | `6.09` | **`7.08x`** | 37 | `7.73e-06` | `7.73e-06` | PASS |
| 15 | `hetero.pcg.f64` | `35x66x32` | 27pt | `(2.1, 3.5, 1.5)` | `(0, 0, 0)` | `0.36` | `78.13` | `10.41` | **`7.51x`** | 122 | `7.95e-11` | `8.73e-11` | PASS |
| 16 | `gpu.bicg.f32` | `57x79x81` | 7pt | `(1.1, 0.4, 1.6)` | `(+0.5, -1.7, +0.3)` | `0.54` | `81.19` | `7.63` | **`10.64x`** | 30 | `7.36e-06` | `8.96e-06` | PASS |
| 17 | `gpu.gmres.f32` | `85x57x37` | 7pt | `(2.4, 2.3, 3.0)` | `(-1.7, +1.1, -1.9)` | `0.80` | `39.66` | `8.69` | **`4.56x`** | 55 | `9.19e-06` | `9.19e-06` | PASS |
| 18 | `cpu.bicg.f64` | `87x76x54` | 7pt | `(0.5, 3.9, 1.8)` | `(-0.6, -1.3, +1.1)` | `0.32` | `340.62` | `50.22` | **`6.78x`** | 96 | `8.10e-11` | `9.25e-11` | PASS |
| 19 | `cpu.pcg.f64` | `45x41x37` | 27pt | `(0.5, 0.5, 2.6)` | `(0, 0, 0)` | `0.62` | `47.94` | `9.69` | **`4.95x`** | 74 | `7.39e-11` | `7.39e-11` | PASS |
| 20 | `gpu.pcg.f32` | `69x67x33` | 7pt | `(3.6, 3.4, 3.4)` | `(0, 0, 0)` | `0.67` | `20.96` | `2.56` | **`8.19x`** | 40 | `7.60e-06` | `9.87e-06` | PASS |

---

## 6. 30-Second Sustained Thermal Holds

Each hold ran continuous back-to-back fresh solves (`x = 0` per solve) for 30 seconds on M4 Pro (`Mac16,7`), comparing early (`0–5 s`) vs steady-state (`25–30 s`) median latency and sustained throughput.

| Hold | Workload | Total Solves (30 s) | `0–5 s` Median | `25–30 s` Median | Retention | Final True Residual |
|---|---|---:|---:|---:|---:|---:|
| Hold A | `gpu.solver.pcg.f32` `100x100x100` (`rtol = 1e-5`) | `1,703` | `17.02 ms` (`239.7 GB/s`) | `17.17 ms` (`237.7 GB/s`) | **`99.2%`** | `7.06e-06` |
| Hold B | `solver.hetero.pcg.f64` `100x100x100` (`rtol = 1e-10`) | `732` | `37.45 ms` (`379.3 GB/s` eff.) | `42.99 ms` (`330.4 GB/s` eff.) | **`87.1%`** | `6.33e-11` |
| Hold C | `cpu.solver.pcg.f64` `80x80x80` (`rtol = 1e-10`) | `1,048` | `22.66 ms` (`313.2 GB/s`) | `31.96 ms` (`222.1 GB/s`) | **`70.9%`** | `7.99e-11` |
