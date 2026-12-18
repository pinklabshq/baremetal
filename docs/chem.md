# Whole-Machine Baremetal Quantum Chemistry (`chem`) Engine

`chem` is a 100% Apple-compute-free analytical Gaussian molecular integral, direct Hartree-Fock self-consistent field (RHF-SCF + Pulay DIIS), and molecular density functional theory (Becke-grid LDA/PBE exchange-correlation) engine for Apple Silicon, written in C11 (`src/cpu_chem.c`) and Objective-C / runtime-compiled Metal (`src/gpu_chem.m`), exposed through [`include/baremetal/chem.h`](../include/baremetal/chem.h).

`libbaremetal.dylib` links only Foundation, Metal, IOKit, CoreFoundation, libobjc, and libSystem. It contains zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `LAPACK`, `cblas`, or `CoreML` references (`otool -L` and `nm -u` verified), compiles with `-Wall -Wextra -Werror`, and emits zero SVE instructions outside streaming mode (`tests/check_streaming.sh`).

All measurements below were taken on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`; streaming reference ceilings `229 GB/s` CPU / `247 GB/s` GPU).

---

## 1. Architecture Overview

The engine spans five quantum-chemistry pillars across three execution backends (`BM_CHEM_CPU`, `BM_CHEM_GPU`, `BM_CHEM_HETERO`, plus `BM_CHEM_AUTO`) and five composable zero-wait single-command-buffer `_encode` APIs:

| Pillar | CPU (`src/cpu_chem.c`, 10-core normal-mode NEON + Dual-SME2) | GPU (`src/gpu_chem.m`, `MTLMathModeSafe` Metal) | Whole-Machine `BM_CHEM_HETERO` |
| --- | --- | --- | --- |
| **1. Boys Function & 1-Electron Integrals ($S, T, V$)** | Exact Taylor / 7th-order Chebyshev minimax + downward recurrence / subnormal-safe asymptotic $F_m(T)$ ($m \le 8$, `max_ulp = 1` across $T \in [0, \infty)$), translation-invariant Gaussian product shifts, closed-form $l_{\text{sum}} \le 2$ nuclear attraction, full McMurchie-Davidson `s/p/d` recurrences | Indirectly dispatched zero-spill dedicated `s/p` pipeline (`chem_one_electron_sp_f32`) + general `s/p/d` pipeline (`chem_one_electron_f32`) selected via `chem_prep_sp_ind` (`max_l <= 1`) | 128B cache-line-disjoint shell-pair split (`15.93 Mpairs/s`, `1.72x` over best single device at `N=128`) |
| **2. Batched 4-Center ERI Quartets** | Precomputed compacted shell-pair data (`mu*r^2 > 28` skipped), closed-form scalar path for $l_{\text{sum}} \le 4$, full McMurchie-Davidson `s/p/d` + Schwarz screening | Dedicated zero-spill `s/p` (`chem_eri_precomp_sp_f32`) + general `s/p/d` (`chem_eri_precomp_gen_f32`) batched quartet pipelines | 128B cache-line-disjoint quartet-range split (**`95.31 Mq/s`**, `both/sum = 0.995`) |
| **3. Direct Schwarz-Screened $J/K$ Fock Build** | Zero-$O(N^4)$ direct on-the-fly shell-pair contraction with primitive compaction, density-weighted Schwarz screening (`q_prod * |P| < tol`), and 48-bit compensated accumulation | Zero-atomic simdgroup-parallel single-CB direct $J/K$ build (`chem_fock_fill_prims`, `chem_fock_schwarz_f32`, `chem_fock_jk_sg_sp_f32` / `chem_fock_jk_sg_f32`, `chem_fock_sym_f32`) with Knuth `TwoSum` | 128B cache-line-disjoint row-block split (`1.18x` over GPU-only, `both/sum = 0.879`) |
| **4. Direct RHF-SCF + Pulay DIIS** | Symmetric Löwdin $X = S^{-1/2}$ via `bm_cpu_syevd`, direct $J/K$ Fock build, Jacobi-equilibrated Pulay DIIS commutator $e = FPS - SPF$ with chronological subspace pruning (`H2O` converges in `7` iterations vs `14` plain) | Complete RHF-SCF + Pulay DIIS inside **ONE** `MTLCommandBuffer` using indirect-dispatch early exit, 48-bit double-float Householder/QL eigensolver (`chem_syev_ql_f32`), 48-bit Löwdin $X$, and 48-bit Jacobi-equilibrated Pulay DIIS (`chem_scf_diis_step_f32`) | Single-CB GPU (`5.03x–18.82x` vs Apple `$NEWLAPACK + cblas/vForce/MPS`, `49x` less CPU work at `192x15`) |
| **5. Molecular DFT Becke-Grid XC (LDA/PBE)** | 4-wide NEON basis + gradient evaluation with `vmaxvq_f32(arg) < -30` early skip, L1-blocked `16x16` transposition, fused 4-wide NEON $\rho/\nabla\rho$ contractions, Slater+VWN5 LDA & PBE GGA functionals, and Dual-SME2 `bm_sme_sgemm` $V^{\text{xc}}$ assembly | Coalesced `(shell, grid)` basis evaluation (`chem_dft_basis_f32`), SLC-resident `chunk_g = 4096` streaming, 48-bit compensated `E_xc`/`N_e` reductions, and GPU matrix-multiply $V^{\text{xc}}$ assembly | 128B cache-line-disjoint grid-point split (`1.86x` over best single device, `both/sum = 0.980`, `24.34 Mpts/s`) |

### Resource, Concurrency, and Adaptive Split Hygiene

- **Zero completion handlers**: Composable `_encode` calls recycle device scratch strictly via a per-slot `MTLSharedEvent` pool (`BmChemScratchPool`). Synchronous `BM_CHEM_GPU` and steady-state `BM_CHEM_HETERO` calls synchronize on `MTLSharedEvent` (`info == NULL`) with a `60 s` spin timeout.
- **ARC-safe initialization & teardown**: All Metal libraries compile with `MTLMathModeSafe`. A dedicated `free_chem_cache(...)` helper nils every strong Objective-C pipeline, event, and buffer field before `free(c)` on both pipeline-creation failure and concurrent-init race paths.
- **Overflow-proof summary reductions & finiteness priority**: Squared `float32` summary reductions pre-scale by `1 / gmx` whenever `gmx > 1e15f` (unscaling in `double` on host). Pure-GPU synchronous `info` return paths, CPU paths, and HETERO merge paths all verify `!isfinite(...) -> BM_ERR_NONFINITE`, and `BM_ERR_NONFINITE` (`1u`) strictly overrides `BM_ERR_RANGE` (`2u`) uniformly across CPU, GPU, HETERO, and 16-byte `_encode` `summary_buf` readbacks.
- **Private-buffer contract**: `MTLStorageModePrivate` buffers are strictly rejected with `BM_ERR_ARG` on every active slot under `BM_CHEM_CPU` and `BM_CHEM_HETERO`, and fully supported on every active slot under `BM_CHEM_GPU`, `BM_CHEM_AUTO`, and all five `_encode` APIs (verified with `off4 = 4u` byte-offset canaries and `0xA5` trailing guard bytes).
- **P-state-resilient `BM_CHEM_HETERO` calibration**: Shape keys include mode/functional/angular-momentum bits, warmup calls `0..1` prime GPU clocks before calibrating on calls `2..5`, upward P-state boosts snap immediately (`> 1.15x`), `frac <= 0.0` routes cleanly to CPU while still incrementing `tr->calls++` and probing with `MIN_FRAC` on every 64-call periodic recalibration, and multi-stage HETERO ops validate inputs globally even if stage 1 falls back to CPU.

---

## 2. Public C11 API Summary

Header: [`include/baremetal/chem.h`](../include/baremetal/chem.h) (re-exported by [`include/baremetal/baremetal.h`](../include/baremetal/baremetal.h)).

- **Pure helpers & validators**: `bm_chem_shell_ncart`, `bm_chem_boys_f32`, `bm_chem_boys_f64`, `bm_chem_shell_normalize_f32`, `bm_chem_basis_desc_check`, `bm_chem_one_electron_params_check`, `bm_chem_eri_params_check`, `bm_chem_fock_params_check`, `bm_chem_rhf_scf_params_check`, `bm_chem_dft_xc_params_check`.
- **Direct CPU API**: `bm_cpu_chem_{one_electron,eri,fock_build,rhf_scf,dft_xc}_f32`.
- **GPU / HETERO lifecycle**: `bm_gpu_chem_create`, `bm_gpu_chem_free`, `bm_gpu_chem_set_split`.
- **Synchronous GPU / CPU / AUTO / HETERO API**: `bm_gpu_chem_{one_electron,eri,fock_build,rhf_scf,dft_xc}_f32`.
- **Composable zero-wait Metal encoders**: `bm_gpu_chem_{one_electron,eri,fock_build,rhf_scf,dft_xc}_f32_encode` (supporting 4-byte-aligned `off4 = 4u` offsets on every buffer slot and optional 16-byte `summary_buf`).

---

## 3. Quantum-Chemistry & Numerical Proofs Verified

Every invariant below is asserted automatically in [`tests/test_chem.m`](../tests/test_chem.m) across CPU, Metal GPU, HETERO, and chained single-CB `_encode`:

1. **Boys Function Sub-2-ULP Accuracy across $T \in [0, \infty)$**:
   - Verified across orders $m = 0 \dots 8$ and `1,514` grid points spanning $T = 0$, subnormal/tiny $T$, Chebyshev transition intervals, and asymptotic/large $T \to 10^{30}$: **`max_ulp = 1`** (achieved at $m = 5, T = 10^{-4}$), with strict monotonicity $F_m(T) > F_{m+1}(T) > 0$.
2. **Contracted GTO 1-Electron Integrals ($S, T, V$)**:
   - Full `s/p/d` contracted basis (`n_bf = 13`) matches independent pure-`double` reference to `rel_l2`: **`S = 4.17e-8`, `T = 4.50e-8`, `V = 5.27e-8`** (`GPU vs CPU = 5.9e-8`), with exact symmetry ($S = S^T, T = T^T, V = V^T$), strict positive-definiteness of $S$ and $T$, and exact diagonal ones $S_{\mu\mu} = 1$ for normalized shells.
3. **4-Center Two-Electron Repulsion Integrals (ERI)**:
   - Exact closed-form `(ss|ss)` verification, exact 8-fold permutational symmetry $(\mu\nu|\lambda\sigma) = (\nu\mu|\lambda\sigma) = (\mu\nu|\sigma\lambda) = (\lambda\sigma|\mu\nu)$, strict positivity of self-repulsion $(\mu\nu|\mu\nu) > 0$, and pure-`double` `s/p/d` parity **`rel_l2 = 8.94e-8`** (`GPU vs CPU = 0.0e+00` bit-identical on screened `s/p/d` set).
4. **Direct Schwarz-Screened $J/K$ Fock Build**:
   - Exact symmetry $J = J^T, K = K^T$ and dense $O(N^4)$ contraction parity on `s/p/d` (`n_bf = 13`): **`J = 5.62e-8`, `K = 6.39e-8`** (`GPU vs CPU J = 3.2e-8, K = 8.3e-8`).
5. **Exact STO-3G RHF-SCF + Pulay DIIS Total Energies & Convergence Invariants**:
   - Verified on CPU and single-CB Metal GPU against pure-`double` Roothaan-Hall references, exact electron count $\mathrm{Tr}(PS) = N_e$, idempotency $\|PSP - 2P\|_F$, and converged commutator $\|FPS - SPF\|_F$:

| System (STO-3G) | Pure-`double` Ref (Ha) | CPU $E_{\text{tot}}$ (Ha) | CPU Iters / Idemp / Comm | GPU $E_{\text{tot}}$ (Ha) | GPU Iters / Idemp / Comm | $\mathrm{Tr}(PS)$ |
| --- | ---: | ---: | --- | ---: | --- | ---: |
| $\mathrm{H}_2$ (`R = 1.4 Bohr`) | `-1.116714` | `-1.116714` | `2` / `4.3e-7` / `2.5e-8` | `-1.116714` | `2` / `4.3e-7` / `5.9e-8` | `2.00000` |
| $\mathrm{HeH}^+$ (`R = 1.4632 Bohr`) | `-2.841837` | `-2.841837` | `5` / `3.2e-7` / `3.3e-7` | `-2.841836` | `5` / `4.9e-7` / `1.5e-7` | `2.00000` |
| $\mathrm{H}_2\mathrm{O}$ (`n_bf = 7`) | `-74.962940` | `-74.962927` | `7` (vs `14` plain) / `1.0e-6` / `6.4e-6` | `-74.962944` | `25` / `3.4e-6` / `8.6e-6` | `10.00000` |
| $\mathrm{H}_2\mathrm{O}+d$ (`n_bf = 13`) | `-74.998248` | `-74.998226` | `12` / `1.6e-6` / `4.8e-6` | `-74.998245` | `12` / `2.8e-6` / `1.1e-5` | `10.00000` |
| 5-Water Cluster (`n_bf = 35`) | `-374.76259` (CPU) | `-374.76259` | converged | `-374.76263` | converged (`|dE| = 4e-5 Ha`) | `50.00000` |

6. **Molecular DFT Becke-Grid Exchange-Correlation (LDA & PBE GGA)**:
   - $\mathrm{H}_2$ Becke-grid density normalization recovers **`N_e = 1.99993`**, `E_xc(LDA) = -0.67905 Ha`, `E_xc(PBE) = -0.70987 Ha`.
   - Exact symmetry $V^{\text{xc}} = (V^{\text{xc}})^T$ and central finite-difference functional derivative verification $\partial E_{\text{xc}} / \partial P_{\mu\nu} = V^{\text{xc}}_{\mu\nu}$ on `s/p/d` contracted shells: **`LDA max_rel = 1.51e-3`, `PBE max_rel = 1.52e-3`**.

---

## 4. Whole-Machine Shootout (CPU vs GPU vs HETERO) & `gpu_frac` Sweeps

Measured standalone on M4 Pro (`BM_CHEM_CPU`, `BM_CHEM_GPU`, `BM_CHEM_HETERO`; warmup + timed median, `info = NULL`). `BM_CHEM_HETERO` beats both 10-core CPU and 20-core GPU on all 13 tested shapes:

| Workload | 10-Core NEON/SME2 CPU (ms) | 20-Core G16 GPU (ms) | Whole-Machine HETERO (ms) | HETERO / Best Single | `both/sum` Efficiency | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `one_electron 128` | 1.137 | 1.088 | **0.633** | **1.72x** | **0.878** | **13.05 Mpairs/s** |
| `one_electron 256` | 6.900 | 2.381 | **2.065** | **1.15x** | **0.857** | **15.93 Mpairs/s** |
| `one_electron 512` | 46.374 | 13.296 | **12.036** | **1.10x** | **0.858** | **10.91 Mpairs/s** |
| `eri 262144` | 29.178 | 4.505 | **4.220** | **1.07x** | **0.925** | **62.12 Mq/s** |
| `eri 1048576` | 116.707 | 13.334 | **12.327** | **1.08x** | **0.971** | **85.06 Mq/s** |
| `eri 4194304` | 463.861 | 48.371 | **44.008** | **1.10x** | **0.995** | **95.31 Mq/s** |
| `fock 64` | 95.810 | 30.472 | **27.059** | **1.13x** | **0.854** | — |
| `fock 128` | 456.462 | 157.465 | **133.169** | **1.18x** | **0.879** | — |
| `fock 256` | 1590.568 | 611.700 | **522.794** | **1.17x** | **0.845** | — |
| `dft 32768x64` (PBE) | 1.813 | 3.498 | **1.346** | **1.35x** | **0.887** | **24.34 Mpts/s** |
| `dft 65536x128` (PBE) | 8.510 | 8.329 | **4.796** | **1.74x** | **0.878** | **13.67 Mpts/s** |
| `dft 131072x128` (PBE) | 18.205 | 16.319 | **8.785** | **1.86x** | **0.980** | **14.92 Mpts/s** |
| `dft 262144x128` (PBE) | 34.749 | 32.602 | **18.042** | **1.81x** | **0.932** | **14.53 Mpts/s** |

### `gpu_frac` Split Sweeps (`one_electron 256`, `eri 1M`, `fock 128`, `dft 131072x128`)

| `gpu_frac` | `1e 256` (ms) | `ERI 1M` (ms) | `Fock 128` (ms) | `DFT 131k x 128` (ms) |
| --- | ---: | ---: | ---: | ---: |
| `0.00` (CPU only) | 6.950 | 120.459 | 466.651 | 18.336 |
| `0.25` | 5.487 | 90.062 | 370.206 | 12.892 |
| `0.50` | 3.657 | 60.324 | 260.437 | **8.439** |
| `0.65` | 2.720 | 42.369 | 217.550 | 10.802 |
| `0.75` | **2.104** | 30.391 | 166.210 | 12.432 |
| `0.85` | 2.461 | 18.193 | **130.477** | 14.003 |
| `0.95` | 2.431 | **12.718** | 149.868 | 15.606 |
| `1.00` (GPU only) | 2.337 | 13.285 | 158.676 | 16.342 |
| **`auto` (adaptive)** | **2.129** | **12.839** | **136.744** | **9.258** |

---

## 5. Head-to-Head `bm vs --cold --reps 3` Results (6 Cases, 24 Default Sizes)

Every case pre-allocates all buffers/scratch outside timing (`<= 6 GiB` cap enforced), passes `info = NULL` inside timed loops, checks `dims[i] == 0 || dims[i] > UINT32_MAX - 1`, verifies 100% of outputs on both sides against an independent pure-`double` reference (`check=pass`), races Apple `MPSGraph` (`L1/L0/exL1/exL0 + .ev`), `Accelerate` (`$NEWLAPACK ssyevd_`, `cblas_sgemm`, `vForce`, `vDSP`), `MPSMatrixMultiplication`, and zero-malloc 10-core GCD baselines, and exits `1` on all 12 `--corrupt ours|base` probes.

### 5.1 `chem.hetero.one_electron.f32` (`N_bf`, Whole-Machine Contracted GTO $S, T, V$)

| Size (`N_bf`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours Accuracy (`S / T / V`) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `64` | `vforce.10c` / `vforce.10c` | 1.452 | **0.566** | **2.566x** | 1.439 | **0.566** | **2.540x** | `4.33e-8 / 4.17e-8 / 4.45e-8` | pass |
| `128` | `vforce.10c` / `vforce.10c` | 10.060 | **0.874** | **11.506x** | 10.107 | **0.954** | **10.594x** | `4.31e-8 / 4.17e-8 / 4.33e-8` | pass |
| `256` | `vforce.10c` / `vforce.10c` | 72.947 | **2.673** | **27.295x** | 74.649 | **2.965** | **25.175x** | `4.10e-8 / 4.17e-8 / 4.00e-8` | pass |
| `512` | `vforce.10c` / `vforce.10c` | 561.878 | **11.430** | **49.159x** | 558.989 | **12.468** | **44.833x** | `3.92e-8 / 4.17e-8 / 4.26e-8` | pass |

### 5.2 `chem.hetero.eri_quartets.f32` (`N_quartets`, Whole-Machine Batched 4-Center ERI)

| Size (`N_q`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | vs `MPSGraph` | Ours `rel_l2` | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `262144` | `vforce.10c` / `vforce.10c` | 58.772 | **4.170** | **14.095x** | 58.734 | **4.183** | **14.040x** | **59.0x** | `6.48e-8` | pass |
| `1048576` | `vforce.10c` / `vforce.10c` | 246.667 | **12.700** | **19.423x** | 249.499 | **12.203** | **20.445x** | **77.0x** | `6.32e-8` | pass |
| `4194304` | `gcd.10c` / `gcd.10c` | 1027.350 | **44.827** | **22.918x** | 1018.656 | **44.713** | **22.782x** | **89.4x** | `6.24e-8` | pass |
| `8388608` | `gcd.10c` / `gcd.10c` | 2019.328 | **113.491** | **17.793x** | 1972.641 | **101.789** | **19.380x** | **70.2x** | `6.23e-8` | pass |

### 5.3 `chem.hetero.fock_build.f32` (`N_bf`, Whole-Machine Direct Schwarz $J/K$ Fock Build)

| Size (`N_bf`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours Accuracy (`J / K`) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `64` | `vforce.10c` / `vforce.10c` | 315.134 | **32.304** | **9.755x** | 312.939 | **32.362** | **9.670x** | `5.34e-8 / 6.18e-8` | pass |
| `128` | `vforce.10c` / `vforce.10c` | 2860.963 | **370.994** | **7.712x** | 2609.777 | **297.695** | **8.767x** | `5.25e-8 / 5.82e-8` | pass |
| `256` | `gcd.10c` / `gcd.10c` | 8742.615 | **850.254** | **10.282x** | 4875.290 | **833.035** | **5.852x** | `5.10e-8 / 6.02e-8` | pass |
| `384` | `gcd.10c` / `vforce.10c` | 11216.896 | **2217.847** | **5.058x** | 11194.316 | **2235.855** | **5.007x** | `5.32e-8 / 6.24e-8` | pass |

### 5.4 `gpu.chem.fock_build.f32` (`N_bf`, Single-CB Zero-Atomic GPU Direct $J/K$ Fock Build)

| Size (`N_bf`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours Accuracy (`J / K`) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `64` | `gcd.10c` / `gcd.10c` | 310.185 | **33.340** | **9.304x** | 309.248 | **33.330** | **9.278x** | `5.48e-8 / 6.11e-8` | pass |
| `128` | `vforce.10c` / `gcd.10c` | 1732.301 | **240.664** | **7.198x** | 1730.776 | **236.779** | **7.310x** | `5.48e-8 / 6.79e-8` | pass |
| `256` | `vforce.10c` / `vforce.10c` | 4852.336 | **981.135** | **4.946x** | 4808.472 | **977.774** | **4.918x** | `5.63e-8 / 6.65e-8` | pass |
| `384` | `vforce.10c` / `vforce.10c` | 11225.664 | **2601.647** | **4.315x** | 11214.343 | **2614.648** | **4.289x** | `5.53e-8 / 6.46e-8` | pass |

### 5.5 `gpu.chem.rhf_scf.f32` (`N_bf x max_iter`, Single-CB Indirect-Dispatch GPU RHF-SCF + Pulay DIIS)

| Size (`N_bf x it`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours Accuracy (`dE / P / F`) | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `32x15` | `lapack+vforce.10c` / `lapack+cblas.10c` | 1411.250 | **74.976** | **18.823x** | 1410.396 | **75.488** | **18.684x** | `6.65e-5 / 1.87e-6 / 4.97e-7` | pass |
| `64x15` | `lapack+cblas.10c` / `lapack+vforce.10c` | 4961.676 | **585.980** | **8.467x** | 4957.848 | **586.154** | **8.458x** | `1.09e-4 / 4.30e-6 / 5.40e-7` | pass |
| `128x15` | `lapack+cblas.10c` / `mps+lapack.ev` | 25254.466 | **3856.517** | **6.549x** | 25291.873 | **3867.379** | **6.540x** | `1.14e-4 / 1.33e-5 / 4.85e-7` | pass |
| `192x15` | `lapack+cblas.10c` / `mps+lapack.ev` | 43943.375 | **8742.473** | **5.026x** | 44001.142 | **8755.195** | **5.026x** | `2.97e-4 / 5.85e-6 / 5.44e-7` | pass |

### 5.6 `chem.hetero.dft_xc.f32` (`N_grid x N_bf`, Whole-Machine Molecular Becke-Grid PBE GGA XC)

| Size (`G x N_bf`) | Fastest Baseline (Hot / Cold) | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | vs `MPSGraph` | Ours `Vxc` `rel_l2` | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `32768x64` | `cblas+vforce.10c` / `cblas+gcd.10c` | 2.215 | **1.264** | **1.753x** | 2.579 | **1.335** | **1.932x** | **3.08x** | `2.69e-7` | pass |
| `65536x128` | `cblas+vforce.10c` / `cblas+vforce.10c` | 9.496 | **4.437** | **2.140x** | 9.774 | **4.506** | **2.169x** | **3.56x** | `3.37e-7` | pass |
| `131072x128` | `cblas+vforce.10c` / `cblas+vforce.10c` | 18.701 | **9.038** | **2.069x** | 20.068 | **11.699** | **1.715x** | **3.49x** | `2.29e-7` | pass |
| `262144x128` | `cblas+vforce.10c` / `cblas+vforce.10c` | 40.823 | **17.462** | **2.338x** | 38.927 | **17.125** | **2.273x** | **3.62x** | `2.73e-7` | pass |

---

## 6. 20-Shape Random Survey (`SplitMix64`, `seed=138`)

Twenty randomly drawn odd-sized molecular shapes spanning all five pillars, mixed `s/p` and `s/p/d` contracted shells, and both LDA and PBE functionals verified GPU vs CPU and HETERO vs CPU parity (**20/20 PASS**):

| # | Workload | `GPU vs CPU` | `HETERO vs CPU` | Median (ms) | Status |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `1e N=33 s/p` | `1.31e-07` | `1.31e-07` | 0.248 | PASS |
| 2 | `ERI N=34 Q=7250 s/p/d` | `6.06e-08` | `4.88e-08` | 2.483 | PASS |
| 3 | `Fock N=45 s/p` | `5.36e-08` | `5.36e-08` | 19.070 | PASS |
| 4 | `SCF N=21 s/p/d` | `dE=1.53e-05` | `F_rel=3.01e-07` | 150.082 | PASS |
| 5 | `DFT LDA N=59 G=6067 s/p` | `3.50e-07` | `3.50e-07` | 0.632 | PASS |
| 6 | `1e N=100 s/p/d` | `6.67e-08` | `5.22e-08` | 2.521 | PASS |
| 7 | `ERI N=21 Q=5184 s/p` | `4.05e-08` | `3.66e-08` | 1.544 | PASS |
| 8 | `Fock N=47 s/p/d` | `5.55e-08` | `5.55e-08` | 78.491 | PASS |
| 9 | `SCF N=24 s/p` | `dE=1.53e-05` | `F_rel=1.62e-07` | 50.002 | PASS |
| 10 | `DFT PBE N=47 G=12839 s/p` | `3.02e-07` | `2.96e-07` | 1.074 | PASS |
| 11 | `1e N=145 s/p` | `1.31e-07` | `9.24e-08` | 0.863 | PASS |
| 12 | `ERI N=43 Q=5942 s/p/d` | `6.58e-08` | `5.71e-08` | 2.484 | PASS |
| 13 | `Fock N=58 s/p` | `6.52e-08` | `5.11e-08` | 32.185 | PASS |
| 14 | `SCF N=22 s/p/d` | `dE=1.53e-05` | `F_rel=9.47e-07` | 160.844 | PASS |
| 15 | `DFT LDA N=56 G=22407 s/p/d` | `2.58e-07` | `2.09e-07` | 1.628 | PASS |
| 16 | `1e N=51 s/p/d` | `7.26e-08` | `7.26e-08` | 1.450 | PASS |
| 17 | `ERI N=37 Q=8644 s/p` | `4.40e-08` | `4.01e-08` | 1.601 | PASS |
| 18 | `Fock N=21 s/p/d` | `5.85e-08` | `5.85e-08` | 12.602 | PASS |
| 19 | `SCF N=35 s/p` | `dE=3.05e-05` | `F_rel=3.62e-07` | 97.765 | PASS |
| 20 | `DFT PBE N=74 G=8257 s/p/d` | `2.69e-07` | `1.96e-07` | 0.766 | PASS |

---

## 7. 30-Second Continuous Whole-Machine Thermal Holds

Three consecutive 30-second sustained `BM_CHEM_HETERO` runs bucketed into six 5-second windows (`19,376` total whole-machine calls, `0` errors):

### 7.1 `HETERO one_electron 256` (`kept = 0.981`, `total_errs = 0`)

| Window | Calls | Median (ms) | Throughput (Mpairs/s) | Errors |
| --- | ---: | ---: | ---: | ---: |
| `0–5s` | 2,335 | 2.130 | 15.45 | 0 |
| `5–10s` | 2,317 | 2.157 | 15.25 | 0 |
| `10–15s` | 2,308 | 2.172 | 15.15 | 0 |
| `15–20s` | 2,312 | 2.170 | 15.16 | 0 |
| `20–25s` | 2,311 | 2.170 | 15.16 | 0 |
| `25–30s` | 2,307 | 2.170 | 15.16 | 0 |

### 7.2 `HETERO eri_quartets 1048576` (`kept = 0.980`, `total_errs = 0`)

| Window | Calls | Median (ms) | Throughput (Mquartets/s) | Errors |
| --- | ---: | ---: | ---: | ---: |
| `0–5s` | 388 | 12.857 | 81.56 | 0 |
| `5–10s` | 382 | 13.037 | 80.43 | 0 |
| `10–15s` | 381 | 13.078 | 80.18 | 0 |
| `15–20s` | 378 | 13.121 | 79.92 | 0 |
| `20–25s` | 377 | 13.129 | 79.87 | 0 |
| `25–30s` | 376 | 13.116 | 79.95 | 0 |

### 7.3 `HETERO dft_xc 131072x128` PBE (`kept = 0.951`, `total_errs = 0`, 60–90s cumulative)

| Window | Calls | Median (ms) | Throughput (Mpts/s) | Errors |
| --- | ---: | ---: | ---: | ---: |
| `0–5s` | 551 | 9.053 | 14.48 | 0 |
| `5–10s` | 554 | 8.889 | 14.75 | 0 |
| `10–15s` | 549 | 8.989 | 14.58 | 0 |
| `15–20s` | 526 | 9.319 | 14.07 | 0 |
| `20–25s` | 510 | 9.589 | 13.67 | 0 |
| `25–30s` | 514 | 9.516 | 13.77 | 0 |

---

## 8. Verification & Build Hygiene

- **Compiler warnings**: `0` warnings under `-Wall -Wextra -Werror` across Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`), and TSan (`-DBM_SANITIZE=thread`).
- **Strict C11 header**: `cc -std=c11 -pedantic -Wall -Wextra -Werror -fsyntax-only` passes cleanly on `include/baremetal/baremetal.h` and `include/baremetal/chem.h`.
- **Sanitizers**: `test_chem` (CPU + `hw`) passes under Debug, ASan+UBSan (`halt_on_error=1`, plus all 6 `bm vs --quick --reps 1` cases), and TSan (`halt_on_error=1`, `0` data races across 4-thread CPU and 4-caller shared-handle GPU/HETERO/`_encode` stress).
- **Streaming-mode safety**: `tests/check_streaming.sh` reports `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `tests/test_chem`.
- **Negative probes**: All 12 `--corrupt ours` and `--corrupt base` invocations across all 6 `bm vs` cases exit with `rc = 1`.
- **Canaries & private buffers**: Every composable `_encode` output is verified in a single chained command buffer at `off4 = 4u` with `0xA5` trailing guard bytes, and `MTLStorageModePrivate` buffers are verified across every active slot on `BM_CHEM_GPU`, `BM_CHEM_AUTO`, and `_encode`, while cleanly rejected (`BM_ERR_ARG`) on `BM_CHEM_CPU` and `BM_CHEM_HETERO`.
