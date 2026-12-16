# Whole-Machine Baremetal Quantitative Finance, PDE Pricing, Longstaff-Schwartz American Options & Portfolio VaR Engine (`fin`)

## Overview

`fin` provides a zero-Apple-compute-dependency (zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML` references inside `libbaremetal.dylib`) quantitative finance, finite-difference PDE pricing, stochastic-volatility ADI, American Monte Carlo, and portfolio risk engine targeting Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming references).

Public API header: `include/baremetal/fin.h` (strict C11, passes `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` without Objective-C or Metal headers).

### Capabilities

1. **Batched Analytic Black-Scholes-Merton Pricing, Exact Greeks & Implied Volatility Inversion (`bm_{cpu,gpu}_fin_bsm_greeks_f32`, `bm_{cpu,gpu}_fin_implied_vol_f32`, `_encode`)**
   - Evaluates batched European Call/Put price and all five exact first- and second-order Greeks (`Price`, `Delta`, `Gamma`, `Vega`, `Theta`, `Rho` in `[6, N]` SoA layout) in a single coalesced pass (`217.2 GB/s`, `4.43 B options/s` at `N = 4,194,304`) using `<= 1 ULP` baremetal `erf`/`exp`/`log` primitives with DAZ/FTZ-safe evaluation on Apple G16.
   - Safeguarded rational initial guess + Halley/Newton-Raphson implied-volatility inversion handling extreme moneyness (`0.2 <= K/S <= 5.0`), deep OTM/ITM, near-intrinsic prices, and maturities `T = 1e-3..10` (`933 M inversions/s` at `N = 8,388,608`), returning explicit per-element `BM_FIN_IV_STATUS` (`CONVERGED`, `OUT_OF_BOUNDS`, `NON_FINITE`) with exact CPU/GPU parity.
2. **Batched 1D Black-Scholes Crank-Nicolson & Rannacher-Smoothed PDE Solver (`bm_{cpu,gpu}_fin_pde_1d_f32`, `_encode`)**
   - Solves `B` simultaneous 1D log-spot PDE grids (`N_s` spatial nodes × `N_t` timesteps, 2 Rannacher implicit half-steps + Crank-Nicolson) for **European**, **American**, and **Barrier** (`DOWN_OUT` / `UP_OUT`) calls and puts inside a single `MTLCommandBuffer`, outputting `price`, `delta`, and `gamma` via 4-point cubic Lagrange interpolation.
   - Uses a cancellation-free difference stencil (`fma(1 - w*r, vc, fma(w*l, v_lo - vc, w*u*(v_hi - vc)))`) to eliminate float32 catastrophic cancellation on fine spatial grids (`N_s` up to `4096`), plus a simdgroup-resident Howard Policy Iteration LCP solver with per-thread active-set convergence detection (`N_s <= 1024`) and a general device-memory tier.
3. **2D Heston Stochastic-Volatility PDE Solver via Craig-Sneyd ADI Splitting (`bm_{cpu,gpu}_fin_heston_adi_f32`, `_encode`)**
   - Solves the 2D `(x, v)` Heston PDE including the mixed correlation derivative `rho * sigma_v * v * d^2V/(dx dv)` across `B` parameter sets on stretched sinh-clustered `(N_s x N_v)` grids using 2 Rannacher implicit half-steps followed by second-order Craig-Sneyd ADI (`theta = 0.5`: explicit predictor -> implicit `x`-tridiagonal -> implicit `v`-tridiagonal -> mixed-derivative corrector -> implicit `x` & `v` tridiagonal) for European and Ikonen-Toivanen operator-split American Heston options inside one `MTLCommandBuffer`.
4. **Longstaff-Schwartz Least-Squares Monte Carlo American & Bermudan Pricer (`bm_{cpu,gpu}_fin_lsm_american_f32`, `_encode`)**
   - Generates `N_paths x N_steps` antithetic or standard GBM paths via counter-based Philox4x32-10 (`CPU == GPU` deterministic paths), then executes backward dynamic programming across `N_steps` exercise dates fitting exact degree-3 Laguerre polynomial continuation values (`4 x 4` normal equations accumulated with 48-bit Knuth `TwoSum` compensated reductions and solved via regularized Cholesky) inside a single `MTLCommandBuffer`.
5. **Correlated Portfolio Value-at-Risk (`VaR`), Expected Shortfall (`CVaR`) & Full-Revaluation Scenario Engine (`bm_{cpu,gpu}_fin_portfolio_var_f32`, `_encode`)**
   - Generates `N_scen` correlated `M`-asset normal shocks via pre-factored lower-triangular Cholesky `L` + Philox4x32-10, evaluates full portfolio P&L (linear Delta + quadratic Gamma + exact BSM repricing across `K` options), and computes exact `alpha`-quantile `VaR`, tail `CVaR`, mean, and standard deviation with 48-bit compensated reductions and whole-machine `BM_FIN_HETERO` scenario splitting.
6. **Whole-Machine Unified-Memory Execution (`BM_FIN_HETERO`)**
   - Splits batched BSM/Greeks, Implied Volatility, batched 1D/2D PDE contracts, and Portfolio VaR scenarios concurrently across the 20-core Metal GPU and 10-core normal-mode ARM64 NEON CPU on strict 128-byte cache-line-disjoint boundaries (`cacheline_step_u64` + aligned `max_gpu` clamp), with shape-key-aware calibration (`tr->key != key || tr->calls < 4 || tr->recal != 0`) and honoring adaptive `frac <= 0.0` on CPU.

---

## Architecture

### CPU Engine (`src/cpu_fin.c`)
- Normal-mode ARM64 NEON (`float32x4_t` for BSM/Greeks, Philox4x32-10, Cholesky scenario evaluation, and finite-difference sweeps; `double` accumulation for normal equations and VaR/CVaR summaries) compiled without `-mcpu=apple-m4` so zero SVE instructions are emitted anywhere.
- Parallelized across 10 performance cores via `bm_sme_pool_run`.
- Bounded global scratch cache (`<= 32 MiB` cap) released cleanly via `__attribute__((destructor))`.

### Metal GPU & Whole-Machine Engine (`src/gpu_fin.m`)
- Runtime-compiled MSL under `MTLMathModeSafe` into a per-device cached `MTLLibrary` with `clear_fin_cache()` ARC cleanup on partial pipeline initialization failure and `pso.maxTotalThreadsPerThreadgroup` guards (`BM_ERR_UNSUPPORTED`) before every dispatch.
- **1D PDE Simdgroup Howard LCP (`fin_pde1d_sg`):** One 32-thread simdgroup solves one full contract (`N_s <= 1024`) entirely in threadgroup memory using parallel cyclic reduction + Thomas with per-thread active-set bitmask convergence (`!simd_any(cur_act != prev_act)`), eliminating the redundant second solve on >95% of timesteps while preserving bit-exact free-boundary equality.
- **2D Heston ADI Single-CB Chain:** Fuses stretched grid generation, explicit 9-point mixed-derivative predictor, batched `x`-tridiagonal and `v`-tridiagonal sweeps, Craig-Sneyd mixed corrector, Ikonen-Toivanen American projection, and bilinear spot/variance interpolation inside one `MTLCommandBuffer` (`102.8 GB/s` sustained at `64x128x64x100`).
- **Composable `_encode` Scratch Pool:** Per-slot `MTLSharedEvent` scratch pool (`BmFinScratchPool`) with zero `[cb addCompletedHandler:...]` callbacks, pre-validating all buffer bounds, full `M x M` output-output and `M x N` output-input overlaps, extreme float32 ratios (`BM_ERR_RANGE`), and pre-allocating all host and GPU scratch before creating any `MTLCommandBuffer`.
- **Private-Buffer Safety:** Rejects `MTLStorageModePrivate` with `BM_ERR_ARG` on every active slot under `BM_FIN_CPU` and `BM_FIN_HETERO`, while cleanly supporting `MTLStorageModePrivate` (including minimal `N = 1`, `B = 1`, `N_scen = 2, M = 1` without CPU shortcutting) across `BM_FIN_GPU`, `BM_FIN_AUTO`, and every composable `bm_gpu_fin_*_encode` API.

---

## Quantitative Finance Verification Proofs

All analytical and numerical proofs are enforced automatically inside `tests/test_fin.m` across Release, Debug, ASan+UBSan (`halt_on_error=1`), and TSan (`halt_on_error=1`, 0 data races):

| Proof | Setup | Criterion | Status |
|---|---|---|---|
| **BSM + 5 Greeks vs Pure-`double`** | `N = 4099` odd batch (`0.25 <= K/S <= 4.0`, `T = 0.005..8.0`, `sig = 0.05..1.5`) + NaN propagation | `rel_l2 < 1e-5` all 6 planes (`1.79e-7` measured in `bm vs`) | Pass |
| **Exact Put-Call Parity** | `C - P == S e^{-qT} - K e^{-rT}` across `4096` contracts | `max_rel < 1e-5` | Pass |
| **Central Finite-Difference Greeks** | Call & Put `(S=115, K=105, r=4.5%, q=1.5%, sig=28%, T=1.25)` | `|Delta, Gamma| < 1e-4`, `|Vega, Theta, Rho| < 1e-3` | Pass |
| **Implied Volatility Inversion & Status** | `N = 2051` extreme moneyness (`K/S = 0.2..5.0`), `T = 1e-3..10`, plus OOB/NaN/Inf | `2046/2046` converged, forward-inverse `< 1e-5 * S`, exact CPU==GPU status | Pass |
| **1D PDE vs Closed-Form BSM & Reiner-Rubinstein Barriers** | `N_s = 512, N_t = 256`: European Call/Put, `DOWN_OUT` Call, `UP_OUT` Put, knocked-out | `< 2e-3` vs BSM, `< 3e-3` vs continuous barrier formula, `== 0` knocked-out | Pass |
| **1D PDE American vs CRR Binomial (`N = 2000`)** | American Put (`q = 0`) & dividend-paying American Call (`q = 8%`) | Strictly `> European` and `< 2e-3` vs pure-`double` CRR(2000) | Pass |
| **2D Heston ADI vs Albrecher Little Heston Trap Fourier Integral** | `128x64x120`, negative & positive `rho` (`-0.7, -0.6, +0.5`), Feller satisfied & violated, plus American Heston Put | `< 1.5e-3` vs semi-analytic Fourier integral, `< 1e-4` vs pure-`double` ADI, American `> European` | Pass |
| **Longstaff-Schwartz LSM vs Pure-`double` & CRR(`N = 2000`)** | `32,768 x 50` antithetic American Put + Bermudan (`stride = 5`) | `rel_l2 < 1e-3` on identical Philox paths (`5.57e-6` at 524K), `< 1.5%` vs CRR(2000) | Pass |
| **Portfolio VaR/CVaR vs Analytical Gaussian & Coherence** | `131,072 x 32` linear Gaussian (`alpha = 0.95`), `16,384 x 32 + 16` full revaluation, heavy-tie stress | Matches `-z_alpha * sigma_p` & `phi(z)/(1-alpha) * sigma_p`, `rel_l2 < 1e-4`, `CVaR >= VaR` | Pass |

---

## Single-Device vs Whole-Machine Mode Shootout (Apple M4 Pro `Mac16,7`)

Measured on Apple M4 Pro (`Mac16,7`, 24 GiB LPDDR5X unified memory):

| Workload | `BM_FIN_CPU` (10-Core NEON) | `BM_FIN_GPU` (20-Core Metal) | `BM_FIN_HETERO` (Whole-Machine) | Whole-Machine vs GPU | Whole-Machine vs CPU |
|---|---:|---:|---:|---:|---:|
| Portfolio VaR `1048576x64` (`K = 16` options) | `31.932 ms` | `8.880 ms` | **`7.076 ms`** | **1.25×** | **4.51×** |
| BSM + 5 Greeks `8388608` (`411 MB/call`) | `7.740 ms` (`53.1 GB/s`) | **`1.852 ms`** (`221.9 GB/s`) | `1.932 ms` (`212.7 GB/s`) | `0.96×` | **4.01×** |

Note: Compute-dense Portfolio VaR (64×64 Cholesky factor multiplication + 16 full BSM option repricings per scenario) scales strongly across both processors concurrently (**1.25×** over the 20-core GPU alone, **4.51×** over 10-core NEON alone). Memory-streaming BSM + 5 Greeks at `8M` already reaches `221.9 GB/s` (`90%` of the `247 GB/s` GPU LPDDR5X ceiling) on the GPU alone, leaving minimal spare DRAM headroom for concurrent CPU writes (`212.7 GB/s` in `BM_FIN_HETERO`, peaking at `217.2 GB/s` at `4M`).

---

## Head-to-Head `bm vs --cold` Results (Apple M4 Pro `Mac16,7`)

Every row verifies 100% of all output elements on both sides against independent pure-`double` references using strict `&&` (`rel_l2` AND scale-aware `max_abs`). All 24/24 shapes pass (`check=pass`) and win both hot and cold, and all 12/12 `--corrupt ours|base` probes exit `1`.

| Case | Size | Fastest Passing Baseline | Hot Base | Hot Ours | Hot Ratio | Cold Ratio | vs `MPSGraph` | Ours Throughput | Ours Accuracy | Check |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| `fin.hetero.bsm_greeks.f32` | `1048576` | `vforce.gcd10` | `1.320 ms` | `0.530 ms` | **2.49×** | **4.68×** | **3.30×** | `96.9 GB/s` (`188.4` cold) | `rel_l2=1.80e-7` | `pass` |
| `fin.hetero.bsm_greeks.f32` | `4194304` | `vforce.gcd10` | `5.161 ms` | `0.946 ms` | **5.45×** | **2.97×** | **8.34×** | **`217.2 GB/s`**, `4.43 B opt/s` | `rel_l2=1.79e-7` | `pass` |
| `fin.hetero.bsm_greeks.f32` | `8388608` | `vforce.gcd10` | `9.944 ms` | `1.940 ms` | **5.13×** | **5.05×** | **8.52×** | **`211.9 GB/s`**, `4.32 B opt/s` | `rel_l2=1.79e-7` | `pass` |
| `fin.hetero.bsm_greeks.f32` | `16777216` | `vforce.gcd10` | `19.576 ms` | `3.795 ms` | **5.16×** | **5.12×** | **8.82×** | **`216.6 GB/s`**, `4.42 B opt/s` | `rel_l2=1.79e-7` | `pass` |
| `gpu.fin.implied_vol.f32` | `524288` | `gcd.10c` | `4.618 ms` | `0.657 ms` | **7.03×** | **4.31×** | **13.45×** | `798 M inv/s` (`23.9 GB/s`) | `rel_l2=1.80e-7` | `pass` |
| `gpu.fin.implied_vol.f32` | `2097152` | `gcd.10c` | `18.220 ms` | `2.323 ms` | **7.84×** | **7.80×** | **19.00×** | `903 M inv/s` (`27.1 GB/s`) | `rel_l2=1.79e-7` | `pass` |
| `gpu.fin.implied_vol.f32` | `4194304` | `gcd.10c` | `36.221 ms` | `4.549 ms` | **7.96×** | **7.99×** | **23.23×** | `922 M inv/s` (`27.7 GB/s`) | `rel_l2=1.80e-7` | `pass` |
| `gpu.fin.implied_vol.f32` | `8388608` | `gcd.10c` | `72.855 ms` | `8.998 ms` | **8.10×** | **8.33×** | **25.70×** | **`932 M inv/s`** (`28.0 GB/s`) | `rel_l2=1.80e-7` | `pass` |
| `gpu.fin.pde1d_american.f32` | `256x256x200` | `gcd.10c` | `10.933 ms` | `2.323 ms` | **4.71×** | **4.67×** | — | `45.1 GB/s`, `110K pde/s` | `p=8.43e-6` | `pass` |
| `gpu.fin.pde1d_american.f32` | `512x256x200` | `gcd.10c` | `21.829 ms` | `3.561 ms` | **6.13×** | **6.16×** | — | `58.9 GB/s`, `144K pde/s` | `p=9.02e-6` | `pass` |
| `gpu.fin.pde1d_american.f32` | `1024x256x200` | `gcd.10c` | `43.251 ms` | `6.035 ms` | **7.17×** | **7.17×** | — | **`69.5 GB/s`**, `170K pde/s` | `p=9.52e-6` | `pass` |
| `gpu.fin.pde1d_american.f32` | `1024x512x200` | `gcd.10c` | `87.299 ms` | `25.536 ms` | **3.42×** | **3.42×** | — | `32.9 GB/s`, `40.1K pde/s` | `p=2.46e-5` | `pass` |
| `gpu.fin.heston_adi.f32` | `16x128x64x100` | `gcd.10c` | `37.512 ms` | `7.898 ms` | **4.75×** | **4.72×** | **11.31×** | `53.1 GB/s`, `2.03K pde/s` | `rel_l2=3.68e-6` | `pass` |
| `gpu.fin.heston_adi.f32` | `32x128x64x100` | `gcd.10c` | `72.899 ms` | `10.815 ms` | **6.74×** | **6.74×** | **16.65×** | `77.6 GB/s`, `2.96K pde/s` | `rel_l2=3.43e-6` | `pass` |
| `gpu.fin.heston_adi.f32` | `64x128x64x100` | `gcd.10c` | `130.810 ms` | `16.334 ms` | **8.01×** | **8.05×** | **21.69×** | **`102.7 GB/s`**, `3.92K pde/s` | `rel_l2=4.10e-6` | `pass` |
| `gpu.fin.heston_adi.f32` | `64x256x64x100` | `gcd.10c` | `292.202 ms` | `41.289 ms` | **7.08×** | **7.04×** | — | `81.3 GB/s`, `1.55K pde/s` | `rel_l2=1.22e-5` | `pass` |
| `gpu.fin.lsm_american.f32` | `65536x50` | `gcd.10c` | `10.372 ms` | `1.754 ms` | **5.91×** | **6.49×** | **6.69×** | `1.87 G path-step/s` | `rel_l2=8.59e-5` | `pass` |
| `gpu.fin.lsm_american.f32` | `131072x50` | `gcd.10c` | `16.660 ms` | `2.280 ms` | **7.31×** | **7.32×** | **8.95×** | `2.88 G path-step/s` | `rel_l2=1.76e-5` | `pass` |
| `gpu.fin.lsm_american.f32` | `262144x50` | `gcd.10c` | `27.108 ms` | `3.414 ms` | **7.94×** | **7.91×** | **13.12×** | `3.84 G path-step/s` | `rel_l2=2.64e-5` | `pass` |
| `gpu.fin.lsm_american.f32` | `524288x50` | `gcd.10c` | `51.762 ms` | `4.520 ms` | **11.45×** | **11.19×** | **19.26×** | **`5.80 G path-step/s`** | `rel_l2=5.57e-6` | `pass` |
| `fin.hetero.portfolio_var.f32` | `262144x64` | `mpsg.exL0` | `22.211 ms` | `2.146 ms` | **10.35×** | **10.30×** | **10.35×** | `122.2 M scen/s` | `pnl=1.44e-6` | `pass` |
| `fin.hetero.portfolio_var.f32` | `524288x64` | `mpsg.L0.ev` | `48.472 ms` | `4.064 ms` | **11.93×** | **11.51×** | **11.93×** | `129.0 M scen/s` | `pnl=1.45e-6` | `pass` |
| `fin.hetero.portfolio_var.f32` | `1048576x64` | `mpsg.L1.ev` | `96.067 ms` | `7.668 ms` | **12.53×** | **12.11×** | **12.53×** | **`136.7 M scen/s`** | `pnl=1.45e-6` | `pass` |
| `fin.hetero.portfolio_var.f32` | `1048576x128` | `mpsg.exL0` | `181.908 ms` | `17.327 ms` | **10.50×** | **10.58×** | **10.50×** | `60.5 M scen/s` | `pnl=1.24e-6` | `pass` |

Note on `gpu.fin.pde1d_american.f32` and `gpu.fin.heston_adi.f32` `64x256x64x100`: `MPSGraph` batched-inverse `pde1d` uses operator-split `max(M_inv * rhs, payoff)` rather than exact Brennan-Schwartz LCP, so on high-step American free boundaries (`n_t = 200`) it exceeds the strict Gamma verification tolerance and is excluded by `verify_side`, leaving the zero-malloc 10-core GCD exact Brennan-Schwartz baseline as the fastest passing baseline (`3.42–7.17×` slower than our GPU simdgroup Howard LCP solver). On `heston_adi` `64x256x64x100`, precomputed dense `[B, n_v, m_s, m_s]` inverses exceed the `512 MiB` `MPSGraph` candidate cap; at `16x128x64x100`..`64x128x64x100` where `MPSGraph` fits and passes exact Craig-Sneyd verification (`rel_l2 = 2.25e-6`), our single-CB Metal ADI solver is **11.3–21.7×** faster than `MPSGraph` and **4.75–8.05×** faster than 10-core GCD.

---

## 20-Shape Random Survey (`seed=123`, `--reps 3`)

Generated deterministically with Python `random.Random(123)` using strictly odd, non-power-of-2 dimensions spanning all six cases (exercising odd NEON tails, non-antithetic odd path/scenario counts, and arbitrary grid sizes). **20/20 passed (`check=pass`), 20/20 won (`2.24–15.45×`)**:

| # | Case | Random Size | Fastest Baseline | Hot Base | Hot Ours | Ratio | Ours GB/s | Check |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `fin.hetero.bsm_greeks.f32` | `939257` | `vforce.gcd10` | `1.120 ms` | `0.488 ms` | **2.30×** | `94.3` | `pass` |
| 2 | `gpu.fin.implied_vol.f32` | `1372719` | `gcd.10c` | `11.880 ms` | `1.555 ms` | **7.64×** | `26.5` | `pass` |
| 3 | `gpu.fin.pde1d_american.f32` | `217x305x149` | `gcd.10c` | `8.315 ms` | `2.179 ms` | **3.82×** | `36.2` | `pass` |
| 4 | `gpu.fin.heston_adi.f32` | `15x73x57x75` | `gcd.10c` | `10.952 ms` | `4.885 ms` | **2.24×** | `30.7` | `pass` |
| 5 | `gpu.fin.lsm_american.f32` | `180177x41` | `gcd.10c` | `19.012 ms` | `2.290 ms` | **8.30×** | `25.8` | `pass` |
| 6 | `fin.hetero.portfolio_var.f32` | `309749x39` | `mpsg.exL1.ev` | `29.019 ms` | `1.880 ms` | **15.44×** | `0.66` | `pass` |
| 7 | `fin.hetero.bsm_greeks.f32` | `1839345` | `vforce.gcd10` | `2.129 ms` | `0.453 ms` | **4.70×** | `199.1` | `pass` |
| 8 | `gpu.fin.implied_vol.f32` | `816473` | `gcd.10c` | `7.062 ms` | `0.967 ms` | **7.30×** | `25.3` | `pass` |
| 9 | `gpu.fin.pde1d_american.f32` | `473x383x165` | `gcd.10c` | `25.270 ms` | `5.654 ms` | **4.47×** | `42.3` | `pass` |
| 10 | `gpu.fin.heston_adi.f32` | `23x105x33x97` | `gcd.10c` | `16.648 ms` | `5.155 ms` | **3.23×** | `48.0` | `pass` |
| 11 | `gpu.fin.lsm_american.f32` | `147135x25` | `accel.gcd10` | `10.866 ms` | `1.276 ms` | **8.51×** | `23.1` | `pass` |
| 12 | `fin.hetero.portfolio_var.f32` | `444387x81` | `accel.tiled` | `69.753 ms` | `4.515 ms` | **15.45×** | `0.40` | `pass` |
| 13 | `fin.hetero.bsm_greeks.f32` | `1086171` | `vforce.gcd10` | `1.259 ms` | `0.529 ms` | **2.38×** | `100.6` | `pass` |
| 14 | `gpu.fin.implied_vol.f32` | `277661` | `gcd.10c` | `2.424 ms` | `0.609 ms` | **3.98×** | `13.7` | `pass` |
| 15 | `gpu.fin.pde1d_american.f32` | `451x325x107` | `gcd.10c` | `13.259 ms` | `2.843 ms` | **4.66×** | `44.1` | `pass` |
| 16 | `gpu.fin.heston_adi.f32` | `11x87x41x49` | `gcd.10c` | `5.846 ms` | `2.386 ms` | **2.45×** | `25.8` | `pass` |
| 17 | `gpu.fin.lsm_american.f32` | `239881x21` | `gcd.10c` | `13.038 ms` | `1.420 ms` | **9.18×** | `28.4` | `pass` |
| 18 | `fin.hetero.portfolio_var.f32` | `284061x87` | `accel.tiled` | `45.037 ms` | `3.011 ms` | **14.96×** | `0.39` | `pass` |
| 19 | `fin.hetero.bsm_greeks.f32` | `5310095` | `vforce.gcd10` | `6.085 ms` | `1.243 ms` | **4.90×** | **`209.4`** | `pass` |
| 20 | `gpu.fin.implied_vol.f32` | `2250361` | `gcd.10c` | `20.089 ms` | `2.492 ms` | **8.06×** | `27.1` | `pass` |

---

## 30-Second Sustained Thermal Holds (Apple M4 Pro `Mac16,7`)

Measured back-to-back in six 5-second windows over 30 seconds per workload:

| Workload | Duration | Total Calls | Mean Rate | Peak Rate | First 5s | Last 5s | Drift | Mean GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hetero.bsm_greeks.8388608` | `30.00 s` | `15,425` | **`4.312 B opt/s`** | `4.327 B opt/s` | `4.327` | `4.312` | **`-0.36%`** | **`211.31`** (`212.02` peak) |
| `gpu.implied_vol.4194304` | `30.01 s` | `6,594` | **`921.60 M inv/s`** | `921.68 M inv/s` | `921.59` | `921.60` | **`+0.00%`** | `27.65` |
| `gpu.heston_adi.64x128x64x100` | `30.04 s` | `1,820` | **`3,877.5 pde/s`** | `3,901.2 pde/s` | `3,901.2` | `3,854.8` | **`-1.19%`** | **`101.65`** (`102.27` peak) |
| `hetero.portfolio_var.1048576x64` | `30.02 s` | `4,125` | **`144.06 M scen/s`** | `144.61 M scen/s` | `144.61` | `144.36` | **`-0.17%`** | `0.58` |

All four 30-second sustained holds exhibit flat thermal profiles (`<= 1.19%` drift from the first 5-second window to the final 5-second window), sustaining **`4.31 B BSM+5-Greeks evaluations/s`** (`211.3 GB/s`), **`921.6 M implied-volatility inversions/s`**, **`3,877.5 2D Heston ADI surfaces/s`** (`101.7 GB/s`), and **`144.1 M correlated 64-asset full-revaluation VaR scenarios/s`** continuously with zero thermal throttling.
