# Baremetal VLSI Physical Design & EDA Engine (`eda`)

The `eda` subsystem implements a six-pillar VLSI physical design and electronic design automation engine for Apple Silicon (`Mac16,7` Apple M4 Pro: 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, 229 GB/s CPU / 247 GB/s GPU streaming references). Inside `libbaremetal.dylib`, every CPU and GPU kernel is 100% self-contained with zero links to `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `vForce`, `vImage`, `BNNS`, `MPS`, `MPSGraph`, or `CoreML`.

## Architecture

- **Public C11 API (`include/baremetal/eda.h`):** Strict C11 descriptors, deterministic CPU entry points (`bm_cpu_eda_*`), synchronous GPU/AUTO/HETERO entry points (`bm_gpu_eda_*`), composable single-command-buffer Metal encoders (`bm_gpu_eda_*_encode`), and STA DAG utilities (`bm_eda_sta_build_rev_csr`, `bm_eda_sta_toposort_levels`).
- **10-Core Normal-Mode ARM64 NEON CPU (`src/cpu_eda.c`):** Pure normal-mode NEON (zero SVE outside streaming) with `#pragma clang fp contract(off)`, parallel CSR/DAG validation via `bm_pool_run`, persistent `pthread_key_t` thread-local scratch (zero per-call heap allocations in hot paths and zero leaks on thread exit), Cody-Waite + minimax NEON `exp` (`< 1.5 ULP` on `[-88, 0]`), self-contained radix-2 FFT / DCT-II / IDCT-II / spectral DST-I (`8..2048`), exact continuous and site-snapped Abacus PAVA legalization, interleaved 2-corner and 4-corner NEON multi-corner STA, and deterministic 8-phase parallel global routing.
- **20-Core Metal 3.1 GPU (`src/gpu_eda.m`):** 45 runtime-compiled compute pipelines under `MTLLanguageVersion3_1` and `MTLMathModeSafe` with 48-bit Knuth double-float reductions, direct `/ scale` division (immune to G16 subnormal FTZ zeroing), simdgroup-32 `threadExecutionWidth == 32u` guards, per-slot `MTLSharedEvent` scratch pooling (`zero addCompletedHandler`), and pre-encoder validation and buffer reservation atomicity (`UINT32_MAX` per-buffer and 4 GiB total scratch caps checked before `[cb computeCommandEncoder]`).
- **Whole-Machine Unified-Memory `BM_EDA_HETERO`:** Splits CSR nets (`hpwl_grad`), standard-cell rows (`legalize_rows`), and PVT timing corners (`sta_propagate`) across 20-core Metal GPU and 10-core NEON CPU on strict 128-byte cache-line-disjoint boundaries. A 9-call GPU-first warm calibration measures GPU-alone, CPU-alone, and calibrated split full wall times (immune to cold G16 P-state ramping), enforces CPU-alone and GPU-alone guards when splitting cannot beat either device alone, recalibrates every 64 calls (even with `info == NULL`), and supports explicit override via `bm_gpu_eda_set_split`.

### Storage-Mode & Error Precedence Contract

| Mode | `MTLStorageModeShared` | `MTLStorageModePrivate` | Behavior |
|---|---|---|---|
| `BM_EDA_CPU` | Accepted | Rejected (`BM_ERR_ARG`) | Dispatches to 10-core NEON CPU |
| `BM_EDA_HETERO` | Accepted | Rejected (`BM_ERR_ARG`) | Adaptive GPU+CPU split with alone-guards |
| `BM_EDA_GPU` | Accepted | Accepted | Single-CB Metal GPU execution |
| `BM_EDA_AUTO` | Accepted | Accepted | Selects CPU on tiny shared shapes, GPU otherwise |

All validators enforce `BM_ERR_NONFINITE > BM_ERR_RANGE` across every input array (including private GPU buffers via in-CB validation kernels) before outputs are published. Composable `*_encode` entry points validate non-overlapping byte ranges with 32-bit offset wraparound checks and support arbitrary 4-byte-aligned sub-buffer offsets (`off4 = 4u` canary verified across all six operations chained in one `MTLCommandBuffer`).

## Physical Design Mathematical Formulations & Analytical Proofs

### 1. Exact HPWL & Smooth WA / LSE Wirelength Gradient
For each hyperedge $e$ with weight $w_e \ge 0$ and pins $p \in e$ at coordinates $(x_p, y_p) = (x_{c(p)} + o_{x,p}, y_{c(p)} + o_{y,p})$, max-shifted exponentials $e^+_p = \exp((x_p - x_{\max})/\gamma)$ and $e^-_p = \exp((x_{\min} - x_p)/\gamma)$ evaluate without overflow:
- **Weighted-Average (`BM_EDA_WL_WA`):** $W_{\text{WA},x}(e) = (x_{\max} - x_{\min}) + \mu^+_x - \mu^-_x$, where $\mu^\pm_x = \sum_p (x_p - x_{\max/\min}) e^\pm_p / \sum_p e^\pm_p$, with exact analytical gradient $\partial W_{\text{WA},x}/\partial x_p = \frac{e^+_p}{S^+_x}(1 + \frac{x_p - x_{\max} - \mu^+_x}{\gamma}) - \frac{e^-_p}{S^-_x}(1 - \frac{x_p - x_{\min} - \mu^-_x}{\gamma})$.
- **Log-Sum-Exp (`BM_EDA_WL_LSE`):** $W_{\text{LSE},x}(e) = (x_{\max} - x_{\min}) + \gamma(\ln S^+_x + \ln S^-_x)$ and $\partial W_{\text{LSE},x}/\partial x_p = e^+_p/S^+_x - e^-_p/S^-_x$.
- Two-pin nets use the exact closed-form identity $W_{\text{WA},x} = h_x \frac{1-e}{1+e}$ ($e = e^{-h_x/\gamma}$); high-fanout nets (`deg > 64`) compact into an indirect GPU threadgroup-cooperative kernel with 48-bit Knuth reduction.

### 2. Single-CB 2D Electrostatic Density & Neumann Poisson Electric Field (`ePlace`/`DREAMPlace`)
Each cell $[x_i, x_i+w_i] \times [y_i, y_i+h_i]$ deposits exact piecewise-linear hat-kernel overlap area onto the $M_x \times M_y$ bin grid $\rho_{u,v}$. The discrete 2D Neumann Poisson system $-\nabla_h^2 \phi = \rho - \bar{\rho}$ (with zero-mean gauge $\sum \phi = 0$) is solved in one `MTLCommandBuffer` via six single-FFT threadgroup-SRAM kernels (`DCT-II` rows, `DCT-II` columns + spectral inverse eigenvalue $\lambda_{k_x,k_y} = \frac{4}{b_x^2}\sin^2\frac{\pi k_x}{2 M_x} + \frac{4}{b_y^2}\sin^2\frac{\pi k_y}{2 M_y}$, `IDCT-II` columns, `DST-I` columns, `IDCT-II` rows, `DST-I` rows) yielding exact cell-center potential $\phi$ and face-staggered electric fields $(E_x, E_y) = (-\partial_x \phi, -\partial_y \phi)$. Cell electrostatic forces integrate $F_i = -\nabla_{\mathbf{r}_i} E_{\text{elec}}$ where $E_{\text{elec}} = \frac{1}{2} b_x b_y \sum_{u,v} \rho_{u,v}\phi_{u,v}$.

### 3. Single-CB Multi-Step Nesterov `ePlace` Analytical Global Placement
Executes $K$ Barzilai-Borwein Nesterov iterations entirely on-device inside one `MTLCommandBuffer`: combines wirelength gradient and electrostatic force $g_k = \nabla W(u_k) - \lambda_k F(u_k)$, estimates the Barzilai-Borwein Lipschitz step $\alpha_k = \|u_k - u_{k-1}\|_2 / \|g_k - g_{k-1}\|_2$, updates Nesterov lookahead $u_{k+1} = \Pi_{\text{die}}(v_{k+1} + \beta_k (v_{k+1} - v_k))$, adapts $\lambda_{k+1}$ from HPWL progression, and computes exact final metrics at the projected positions.

### 4. Optimal Row Legalization (`Abacus` Quadratic Displacement)
Solves $\min \sum_{k=0}^{m-1} w_k (x_k - x^{\text{init}}_k)^2$ subject to $x_{\min} \le x_0$, $x_k + \text{width}_k \le x_{k+1}$, and $x_{m-1} + \text{width}_{m-1} \le x_{\max}$ across rows in parallel. Continuous mode (`site_width == 0`) uses exact weighted Pool Adjacent Violators (PAVA) via a 32-thread associative binary-tree stack merge on GPU with overflow-guarded division-free cross-multiplication; site-snapped mode (`site_width > 0`) runs exact discrete Abacus cluster merging with float32 1-ULP non-overlap enforcement.

### 5. Multi-Corner Levelized Static Timing Analysis (`STA`)
Propagates Elmore RC wire delay $d_{\text{wire}} = R_{\text{drv}} C_{\text{wire}} + d_{\pi}$ and linear gate delay $d_{\text{gate}} = d_0 + k_c C_{\text{load}} + k_s s_u \cdot \alpha_{\text{slew}}$ forward across Kahn topological levels for Late/Early Arrival Times and backward for Required Times, Setup/Hold Slacks, WNS, and TNS. Private scratch packs 4 corners into interleaved `float4` (`128`-bit NEON on CPU and `device float4 *` on GPU), cutting random-gather DRAM traffic by 4x.

### 6. Parallel Congestion-Aware Global Routing
Runs deterministic 8-phase rip-up-and-reroute across $G_x \times G_y$ G-cell grids using parallel per-row/per-column exclusive prefix sums of congestion + historical edge costs to evaluate all L-shape, sampled Z-shape, and bounded C-detour routes in $O(1)$ per candidate, achieving bit-exact `1T == 10T == GPU == AUTO` parity.

### Verified Analytical Proofs (`tests/test_eda.m`)

| Pillar | Verification Property | Bound | Measured Status |
|---|---|---|---|
| 1. HPWL / WA / LSE | Pure-`double` ref & central-FD gradient on every cell; $\lim_{\gamma\to 0^+} W_{\text{WA}} = \text{HPWL}$ | `< 1e-6` ref, `< 1e-4` FD | Pass (`239/239` CPU, `598/598` HW) |
| 2. Density / Poisson eField | Discrete 2D Neumann residual; pure-`double` variational FD force; single cosine eigenmode; uniform zero-force | `< 1e-5` residual/eigenmode, `< 1e-5` FD | Pass (zero mean gauge `< 1e-6`, area conserved `< 1e-5`) |
| 3. Nesterov `ePlace` | Pure-`double` trajectory parity; strict die containment; monotone overflow reduction (`0.70 -> <0.05`) | `< 1e-4` 10-step trajectory, `0` OOB | Pass (single-CB zero host trips) |
| 4. Abacus Legalization | Zero overlap / bound violations; first-order KKT cluster optimality vs active-set QP; capacity overflow rejection | `0` violations, `< 1e-4` KKT, `< 1e-6` ref | Pass (`1T == 10T == GPU == HETERO`) |
| 5. Multi-Corner STA | Pure-`double` DAG ref; global timing duality $\min_v s_{\text{setup}}(v) = T_{\text{clk}} - \max_{\text{PO}} a_{\max}$; cyclic rejection | `< 1e-6` ref, exact duality | Pass (incl. private `level_ptr_buf`) |
| 6. Global Routing | Contiguous Manhattan walks; exact edge-usage conservation; zero-congestion Manhattan lower bound; monotone overflow drop | `0` mismatches, bit-exact `1T==10T==GPU` | Pass (all 8 phases deterministic) |

## Head-to-Head `bm vs --cold --reps 3` Benchmarks (Apple M4 Pro)

Every benchmark case competes against the fastest passing baseline among Apple `MPSGraph` (`exL1`/`exL0`/`L1`/`L0`, with and without `MTLSharedEvent`), Apple `Accelerate` (`vDSP` FFT/DCT and `vForce` `vvexpf`), and zero-malloc 10-core GCD implementations. All 48 hot+cold rows pass full-output verification (`check=pass`), and all 12 `--corrupt ours` / `--corrupt base` integrity probes exit non-zero (`rc=1`).

| Case | Size | Fastest Passing Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Speedup | Cold Base (ms) | Cold Ours (ms) | Cold Speedup | Check |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `eda.hetero.hpwl_grad.f32` | `131072x131072` | `vForce+gcd10` | 0.991 | 0.499 | **1.99x** | 0.984 | 0.381 | **2.58x** | pass |
| `eda.hetero.hpwl_grad.f32` | `262144x262144` | `MPSGraph.L0.ev` / `vForce+gcd10` | 2.468 | 0.595 | **4.15x** | 1.998 | 0.621 | **3.22x** | pass |
| `eda.hetero.hpwl_grad.f32` | `524288x524288` | `MPSGraph.exL0.ev` | 5.177 | 1.398 | **3.70x** | 5.189 | 1.410 | **3.68x** | pass |
| `eda.hetero.hpwl_grad.f32` | `1048576x1048576` | `MPSGraph.exL0.ev` / `MPSGraph.exL1.ev` | 10.648 | 3.425 | **3.11x** | 10.734 | 3.449 | **3.11x** | pass |
| `gpu.eda.density_efield.f32` | `262144x256` | `vDSP+gcd10` | 2.543 | 0.590 | **4.31x** | 2.044 | 1.506 | **1.36x** | pass |
| `gpu.eda.density_efield.f32` | `524288x512` | `vDSP+gcd10` | 5.143 | 0.831 | **6.19x** | 4.497 | 1.827 | **2.46x** | pass |
| `gpu.eda.density_efield.f32` | `1048576x512` | `vDSP+gcd10` | 7.517 | 1.259 | **5.97x** | 7.931 | 1.282 | **6.19x** | pass |
| `gpu.eda.density_efield.f32` | `1048576x1024` | `vDSP+gcd10` / `MPSGraph.L0` | 11.986 | 2.037 | **5.88x** | 12.748 | 2.049 | **6.22x** | pass |
| `gpu.eda.place_step.f32` | `131072x256x10` | `vDSP+vForce+gcd10` | 24.876 | 4.621 | **5.38x** | 25.754 | 4.613 | **5.58x** | pass |
| `gpu.eda.place_step.f32` | `262144x512x10` | `vDSP+gcd10` | 48.181 | 9.751 | **4.94x** | 49.307 | 9.733 | **5.07x** | pass |
| `gpu.eda.place_step.f32` | `524288x512x10` | `vDSP+gcd10` | 89.179 | 15.794 | **5.65x** | 87.576 | 15.778 | **5.55x** | pass |
| `gpu.eda.place_step.f32` | `1048576x512x5` | `vDSP+gcd10` | 82.518 | 15.284 | **5.40x** | 81.695 | 15.277 | **5.35x** | pass |
| `eda.hetero.legalize.f32` | `128x1024` | `gcd10` | 0.188 | 0.095 | **1.98x** | 0.224 | 0.258 | 0.87x | pass |
| `eda.hetero.legalize.f32` | `256x1024` | `gcd10` | 0.703 | 0.478 | **1.47x** | 0.831 | 0.551 | **1.51x** | pass |
| `eda.hetero.legalize.f32` | `512x1024` | `gcd10` | 1.018 | 1.042 | 0.98x | 1.017 | 0.689 | **1.48x** | pass |
| `eda.hetero.legalize.f32` | `512x2048` | `gcd10` | 2.312 | 1.144 | **2.02x** | 2.498 | 1.172 | **2.13x** | pass |
| `eda.hetero.sta_propagate.f32` | `65536x16` | `gcd10` | 1.089 | 0.763 | **1.43x** | 1.065 | 0.757 | **1.41x** | pass |
| `eda.hetero.sta_propagate.f32` | `131072x16` | `gcd10` | 2.499 | 0.954 | **2.62x** | 2.554 | 0.934 | **2.74x** | pass |
| `eda.hetero.sta_propagate.f32` | `262144x16` | `gcd10` | 6.211 | 1.749 | **3.55x** | 6.262 | 1.732 | **3.62x** | pass |
| `eda.hetero.sta_propagate.f32` | `524288x8` | `gcd10` | 7.072 | 2.300 | **3.07x** | 7.218 | 2.315 | **3.12x** | pass |
| `gpu.eda.global_route.u32` | `65536x128` | `gcd10` | 30.667 | 3.354 | **9.14x** | 30.713 | 3.334 | **9.21x** | pass |
| `gpu.eda.global_route.u32` | `131072x256` | `gcd10` | 82.197 | 7.359 | **11.17x** | 82.871 | 7.345 | **11.28x** | pass |
| `gpu.eda.global_route.u32` | `262144x256` | `gcd10` | 158.847 | 12.990 | **12.23x** | 157.860 | 12.935 | **12.20x** | pass |
| `gpu.eda.global_route.u32` | `524288x512` | `gcd10` | 433.327 | 31.716 | **13.66x** | 434.838 | 31.710 | **13.71x** | pass |

## Mode Shootout & `BM_EDA_HETERO` Split Sweeps

| Operation & Shape | CPU 1T (ms) | CPU 10T (ms) | GPU (ms) | AUTO (ms) | HETERO (ms) | Best vs 1T | Best vs 10T |
|---|---:|---:|---:|---:|---:|---:|---:|
| HPWL `524288x524288` | 63.105 | 7.487 | 1.053 | 1.041 | **1.029** | 61.3x | 7.28x |
| Density eField `524288x512` | 38.832 | 5.743 | 1.113 | **0.943** | — | 41.2x | 6.09x |
| Nesterov `ePlace` `262144x512x10` | 346.656 | 55.498 | **10.628** | — | — | 32.6x | 5.22x |
| Abacus Legalize `512x2048` | 17.525 | 1.927 | 0.835 | 0.841 | **0.835** (0.711 @ `0.7`) | 24.6x | 2.71x |
| Multi-Corner STA `262144x16` | 30.579 | 4.529 | 1.762 | 1.769 | **1.760** | 17.4x | 2.57x |
| Global Route `262144x256` | 86.758 | 70.174 | **7.593** | — | — | 11.4x | 9.24x |

Explicit `bm_gpu_eda_set_split` sweep (ms) across GPU fraction `0.1..0.9`:

| Operation | `0.1` | `0.2` | `0.3` | `0.4` | `0.5` | `0.6` | `0.7` | `0.8` | `0.9` | GPU-alone |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HPWL `524288x524288` | 6.725 | 6.002 | 5.290 | 4.541 | 4.939 | 3.324 | 2.420 | 1.857 | 1.567 | **1.053** |
| Legalize `512x2048` | 1.762 | 1.551 | 1.364 | 1.464 | 0.999 | 0.824 | **0.711** | 0.742 | 0.817 | 0.835 |
| STA `262144x16` | 4.548 | 6.845 | 6.854 | 3.302 | 2.604 | 2.338 | 2.283 | 2.134 | 2.150 | **1.762** |

Abacus legalization achieves genuine whole-machine synergy at `split=0.7` (`0.711 ms`, beating both GPU-alone `0.835 ms` and 10-core CPU `1.927 ms` with zero post-merge pass), while on HPWL and STA the adaptive GPU-alone guard detects that the host gradient merge or host DAG validation adds more latency than CPU concurrency removes and switches directly to GPU-alone execution.

## 20-Shape Random Survey (`seed=164`)

All 20 randomly sampled shapes across all six operations (including WA/LSE wirelength with giant fanout nets, rectangular non-square density grids, continuous and site-snapped Abacus, multi-corner DAGs, and rectangular global routing grids) match CPU reference outputs (`20/20 PASS`):

| # | Operation | Shape | Error vs CPU Ref | Latency (us) | Result |
|---:|---|---|---:|---:|---|
| 1 | `hpwl_WA` | `26873 cells, 55883 nets, 362151 pins` | `7.67e-08` | 866.2 | PASS |
| 2 | `density` | `32468 cells, 128x64 grid` | `3.61e-07` | 252.2 | PASS |
| 3 | `place` | `6309 cells, 64x64 grid, 6 iters` | `4.57e-08` | 708.3 | PASS |
| 4 | `legalize_site` | `100 rows x 474 cells` | `0.00e+00` | 1147.2 | PASS |
| 5 | `sta` | `6870 pins, 10 levels, 12 corners` | `0.00e+00` | 276.5 | PASS |
| 6 | `route` | `54x81 grid, 3772 nets` | bit-exact (`0`) | 1131.3 | PASS |
| 7 | `hpwl_WA` | `47078 cells, 60017 nets, 389961 pins` | `6.71e-08` | 806.9 | PASS |
| 8 | `density` | `54787 cells, 256x64 grid` | `4.47e-07` | 291.3 | PASS |
| 9 | `place` | `8953 cells, 32x32 grid, 6 iters` | `7.22e-08` | 756.2 | PASS |
| 10 | `legalize_site` | `120 rows x 426 cells` | `0.00e+00` | 1038.8 | PASS |
| 11 | `sta` | `6147 pins, 9 levels, 14 corners` | `0.00e+00` | 273.7 | PASS |
| 12 | `route` | `87x79 grid, 9008 nets` | bit-exact (`0`) | 1411.3 | PASS |
| 13 | `hpwl_WA` | `57982 cells, 21031 nets, 136446 pins` | `6.45e-08` | 633.5 | PASS |
| 14 | `density` | `8084 cells, 512x64 grid` | `2.41e-07` | 284.9 | PASS |
| 15 | `place` | `1042 cells, 64x64 grid, 6 iters` | `3.99e-08` | 689.1 | PASS |
| 16 | `legalize_site` | `54 rows x 275 cells` | `0.00e+00` | 747.7 | PASS |
| 17 | `sta` | `7091 pins, 7 levels, 3 corners` | `0.00e+00` | 238.7 | PASS |
| 18 | `route` | `122x111 grid, 5321 nets` | bit-exact (`0`) | 1627.1 | PASS |
| 19 | `hpwl_WA` | `25399 cells, 7486 nets, 48810 pins` | `6.03e-08` | 235.3 | PASS |
| 20 | `density` | `30070 cells, 256x32 grid` | `2.93e-07` | 262.0 | PASS |

## Continuous 30-Second Thermal Holds

Three back-to-back 30-second continuous loops partitioned into six 5-second windows show zero errors and under `0.7%` latency drift:

| Hold | Workload | Calls | Errors | 5s Windows `w0..w5` (ms) | Drift (`w5` vs `w0`) |
|---|---|---:|---:|---|---:|
| 1 | `hpwl_grad` (`BM_EDA_HETERO`, `524288x524288`) | 31,628 | 0 | `0.947, 0.949, 0.949, 0.949, 0.949, 0.948` | `+0.08%` |
| 2 | `density_efield` (`BM_EDA_GPU`, `1048576x512`) | 19,882 | 0 | `1.503, 1.507, 1.510, 1.511, 1.512, 1.513` | `+0.66%` |
| 3 | `sta_propagate` (`BM_EDA_HETERO`, `262144x16`) | 16,798 | 0 | `1.787, 1.787, 1.786, 1.784, 1.786, 1.787` | `-0.03%` |
