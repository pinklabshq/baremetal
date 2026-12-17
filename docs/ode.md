# Whole-Machine Baremetal Stiff/Non-Stiff Batched ODE, Continuous Adjoint Neural-ODE & SDE Integrator Engine (`ode`)

Whole-machine baremetal adaptive explicit Runge-Kutta (`DOPRI5` / `Tsit5`), adaptive stiff implicit (`ROS4` Rosenbrock-W / `SDIRK34` with dense partial-pivoting LU), `O(1)`-memory continuous adjoint Neural-ODE (`RK4` / `Midpoint` with `tanh` MLP vector field), and zero-materialization antithetic stochastic differential equation (`Milstein` / `Euler-Maruyama` with counter-based Philox-4x32-10 RNG and 48-bit Knuth `TwoSum` statistics) integrator engine for Apple Silicon (`Mac16,7` / Apple M4 Pro: 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming references).

The shared library (`libbaremetal.dylib`) is 100% free of Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `BLAS`, `LAPACK`, `CoreML`), compiles its Metal shader library at runtime under strict `MTLMathModeSafe`, executes pure normal-mode ARM64 NEON on the CPU (`0` SVE instructions outside streaming mode), exposes zero-wait composable single-command-buffer `_encode` entry points backed by a callback-free `MTLSharedEvent` scratch pool, and verifies 100% of output elements against pure-`double` references.

---

## 1. Public C11 API & Four-Pillar Engine Architecture

Header: `include/baremetal/ode.h` (included from `include/baremetal/baremetal.h`; compiles cleanly as standalone strict C11 via `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only -Iinclude include/baremetal/ode.h` with zero Objective-C or Metal header dependencies).

### Four Pillars & Contracts

| Pillar | Mathematical Formulation & Methods | Supported Systems & Contracts |
|---|---|---|
| **1. Non-Stiff Adaptive Explicit RK45** | Embedded 5(4) Dormand-Prince (`BM_ODE_RK45_DOPRI5`, FSAL 7-stage) and Tsitouras (`BM_ODE_RK45_TSIT5`, FSAL 7-stage) with PI step-size controller (`h_min`, `h_max`, `rtol`, `atol`), forward and backward (`t1 < t0`) integration | `HARMONIC` (`2..32` even `D`), `KEPLER` (`D=4` 2D or `D=6` 3D perturbed gravity), `LORENZ` (`D=3` chaotic attractor), `FITZHUGH` (`D=2` FitzHugh-Nagumo), `LOTKA_VOLTERRA` (`D=2` predator-prey), `MLP_FLOW` (`D, H <= 32` `tanh` neural vector field); per-trajectory or `BM_ODE_FLAG_SHARED_PARAMS`; exact in-place `y1 == y0`; optional `steps`, `rejects`, `status` |
| **2. Stiff Implicit Adaptive (`ROS4` / `SDIRK34`)** | 4-stage 4(3) L-stable Rosenbrock (`BM_ODE_STIFF_ROS4`, `gamma = 0.5728160625`) and 3-stage 3(2) L-stable Singly Diagonally Implicit Runge-Kutta (`BM_ODE_STIFF_SDIRK34`, Alexander `gamma = 0.4358665215`) with simplified Newton iterations and dense partial-pivoting LU factorization (`W = I - gamma h J`) | `ROBERTSON` (`D=3` 11-decade chemical kinetics, `k2 = 3e7`), `VANDERPOL` (`D=2` relaxation oscillator, `mu <= 1e6`), `OREGONATOR` (`D=3` Belousov-Zhabotinsky chemical oscillator), `CHAIN` (`D=2..32` nonlinear coupled stiff lattice); exact analytic Jacobian or central finite-difference Jacobian (`BM_ODE_FLAG_FD_JACOBIAN`); exact in-place `y1 == y0` |
| **3. Continuous Adjoint Neural-ODE** | `O(1)`-memory-in-`N_steps` reverse-time augmented state + adjoint integration (`dz/dt = f_theta(z, t)`, `da/dt = -a^T df/dz`, `dL/dtheta = int a^T df/dtheta dt`) with `BM_ODE_ADJOINT_RK4` and `BM_ODE_ADJOINT_MIDPOINT` over MSE loss `L = (1 / (2 B D)) ||z(t1) - target||_2^2` | 2-layer `tanh` MLP `f_theta(z, t) = W2 tanh(W1 z + w_t t + b1) + b2` up to `D, H <= 256`, `N_steps <= 4096`; packed weights `W1[H,D] | wt[H] | b1[H] | W2[D,H] | b2[D]` (`bm_ode_mlp_weight_count`); returns `z1`, optional `dz0`, `dw`, optional `loss` |
| **4. Batched Stochastic Differential Equations** | Strong-order-1.0 `BM_ODE_SDE_MILSTEIN` and strong-order-0.5 `BM_ODE_SDE_EULER_MARUYAMA` with deterministic counter-based Philox-4x32-10 PRNG + Box-Muller normals, optional `BM_ODE_FLAG_ANTITHETIC` (`+Z, -Z` variance reduction), zero-materialization (`x_out == NULL`) online mean & covariance via 48-bit Knuth `TwoSum` | `GBM` (coupled geometric Brownian motion), `OU` (coupled Ornstein-Uhlenbeck), `CIR` (Cox-Ingersoll-Ross square-root diffusion), `LANGEVIN` (double-well overdamped Langevin), `FLOW_SDE` (variance-preserving reverse diffusion SDE); `D <= 16`; exact `df_from_u32` denominator precision past `2^24` paths |

### Execution Modes, Safety, & Memory Hygiene

- **Execution modes:** `BM_ODE_AUTO`, `BM_ODE_GPU`, `BM_ODE_CPU`, `BM_ODE_HETERO`, plus zero-wait composable single-command-buffer `bm_gpu_ode_*_encode` APIs supporting 4-byte-aligned byte offsets (`off = 4u`, `16u`, ...).
- **Private buffer matrix:** `MTLStorageModePrivate` buffers are strictly rejected (`BM_ERR_ARG`) on every active slot under `BM_ODE_CPU` and `BM_ODE_HETERO`, and supported natively (including minimal `B = 1` with no CPU shortcut) under `BM_ODE_GPU`, `BM_ODE_AUTO` (routes automatically to GPU), and all `_encode` APIs.
- **Full overlap & error discipline:** Every entry point checks full `M x M` output-output and `M x N` output-input aliasing (allowing only documented exact in-place `y1 == y0` on RK45 and stiff), validates `pso.maxTotalThreadsPerThreadgroup` (`BM_ERR_UNSUPPORTED`), pre-allocates all host/GPU scratch before creating or encoding any `MTLCommandBuffer`, never writes to handle-shared `ro_dummy`, and distinguishes non-finite inputs/outputs (`summary_out[3] == 1.0f` -> `BM_ERR_NONFINITE`) from range/singular/underflow failures (`summary_out[3] == 2.0f` -> `BM_ERR_RANGE`).
- **Callback-free `MTLSharedEvent` scratch pool:** Composable `_encode` APIs borrow per-slot scratch containers synchronized via `encodeSignalEvent:` (`0` completion handlers, `0` TSan data races), recycled only once `doneEvent.signaledValue >= doneSig`. CPU scratch is capped at `<= 32 MiB` and freed via `__attribute__((destructor))`.

---

## 2. Apple Silicon Kernel Engineering & Performance Architecture

### 10-Core Normal-Mode ARM64 NEON CPU Engine (`src/cpu_ode.c`)
- **Pure normal-mode ARM64 NEON (`<arm_neon.h>`):** Verified by `tests/check_streaming.sh` to execute `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `tests/test_ode`. Parallelized across all 10 P-cores via `bm_sme_pool_run` with lock-free per-worker partitioning.
- **4-wide batched NEON microkernels (`rk45_integrate_group4_neon`, `stiff_ros4_robertson_group4_neon`, `sde_step_v4`):** Integrates 4 trajectories simultaneously in `float32x4_t` registers with lockstep step-size / convergence masks, vectorized Philox-4x32-10 + Box-Muller, and `double`-precision online accumulators (`sum_dx`, `sum_dxdx`) on CPU.
- **IEEE-754 NEON `+Inf` pivot guard:** Every NEON float32 pivot check (`vcgtq_f32(dv, min_piv)`) is paired with an explicit IEEE-754 exponent-mask finiteness check (`exp_m = 0x7F800000u`) because `vcgtq_f32` returns true for `+INFINITY` (`1.0f / +Inf = 0.0f`), ensuring non-finite pivots cleanly fall back to scalar and return `BM_ERR_NONFINITE`.

### 20-Core Metal G16 GPU Engine (`src/gpu_ode.m`, `MTLMathModeSafe`)
Every GPU kernel was shaped directly by M4 Pro G16 silicon profiling:

1. **Register-resident explicit RK45 & 3x3 Robertson (`ode_rk45_kepler4_f32`, `ode_rk45_lorenz3_f32`, `ode_stiff_robertson_ros4_f32`):**
   - Keeps the entire state, FSAL stage vectors, and exact analytical `3x3` cofactor inverse (`W = I - gamma h J`) permanently in scalar float registers with zero threadgroup SRAM (`0 B` TG SRAM) and zero stack spills, hitting **`21.25x`** on Kepler, **`37.17x`** on Lorenz, and **`40.05x`** on Robertson over Apple's fastest baseline.
2. **Zero-TG-SRAM named-register dense pivoted LU stiff solvers (`ode_stiff_d16_ros4_f32`, `ode_stiff_d32_ros4_f32`):**
   - Apple M4 Pro G16 provides `256 KiB` of register file per core (`8x` larger than `32 KiB` threadgroup SRAM), whereas dynamically indexed thread-local arrays spill to device stack.
   - By distributing a full `D x D` Jacobian matrix row-per-thread across 16 threads (`HALF16` = 2 trajectories per 32-thread simdgroup for `D = 16`, `c0..c15` named scalar registers) or 32 threads (`1` trajectory per simdgroup for `D = 32`, `c0..c31` named scalar registers), full dense partial-pivoting Gaussian elimination + 4 Rosenbrock triangular solves run with **`0 B` threadgroup SRAM, `0` barriers, and `0` stack spills** using `simd_shuffle` / `simd_broadcast` — cutting `8192x32` from `180 ms -> 41.8 ms` (**`4.60x` faster than 10-core Apple `Accelerate $NEWLAPACK`**)!
   - General dimensions (`D <= 32`, `SDIRK34`, or finite-difference Jacobians) use stride-1 column-major `tg_M[c * 32 + sgl]` in `ode_stiff_sg16_f32` / `ode_stiff_sg32_f32` (`4 KiB` TG SRAM, zero cross-thread bank conflicts).
3. **Named-scalar `simdgroup_float8x8` Continuous Adjoint Neural-ODE (`ode_adjoint_sgm64_f32`, `ode_adj_f128_fwd_f32`, `ode_adj_f128_bwd2_f32`, `ode_adj_mm_*`):**
   - On Apple G16, indexed arrays of `simdgroup_float8x8` spill to device stack memory on every MMA (dropping throughput ~10x). Every adjoint MMA kernel therefore uses explicit named scalar matrix registers (`s00..s33`, `a0..a3`, double-buffered `b0, b1`) with `packed_float4` device loads (4-byte-offset safe for `off = 4u`).
   - **`D, H <= 64` (`ode_adjoint_sgm64_f32`):** Runs ALL `N` forward + `N` backward RK4/Midpoint steps in **1 single dispatch**, using `BM = 32, NT = 256` (`8` simdgroups) and `16 KiB` TG SRAM (`2` TGs/core = `16` simdgroups/core), beating 10-core `Accelerate cblas + vForce` and `MPSGraph` by **`1.30x–1.95x`**.
   - **`64 < max(D, H) <= 128` (`use_f128`):** Uses a **single `16 KiB` in-place TG buffer** (`NT = 128`, `4` simdgroups doing branch-free `4x4` MMA -> `2` TGs/core) to run ALL `N` forward steps in **1 dispatch** (`ode_adj_f128_fwd_f32`), 2 fused backward stages per dispatch (`ode_adj_f128_bwd2_f32`), and Split-K `4x4`-MMA `dW` accumulation (`ode_adj_mm_dw_accum_f32`, `40` TGs = exact `2.0` TGs/core on 20 cores) inside a single `MTLDispatchTypeConcurrent` encoder with `9` fixed buffer slots bound once and `chunk_cap = 4096` (`O(1)` memory in `N_steps`), beating `MPSGraph` by **`1.16x–1.73x`** while achieving **`3.3x` tighter `dW` accuracy** (`8.20e-8` vs `2.73e-7`).
   - **`128 < max(D, H) <= 256` or non-multiple-of-8 (`use_l2_mm`):** Concurrent fixed-slot `4x4`-MMA (`BM = 64, BN = 64, 16 KiB` TG) with direct-weight `BK = 64` fast path when `(D & 63) == 0 && (H & 63) == 0` and general `BK = 32` fallback.
4. **Zero-Materialization Antithetic SDE (`ode_sde_d4_f32`, `ode_sde_f32`, `ode_sde_reduce_f32`):**
   - Generates Philox-4x32-10 + Box-Muller normals on-the-fly per step in registers, pairs `+Z` and `-Z` antithetic paths in the same thread, accumulates `dx` and `dx dx^T` in 48-bit Knuth `TwoSum` (`float2`) with zero path-buffer writes when `x_out == NULL`, and divides by exact 48-bit `df_from_u32(total_paths)` (maintaining full precision past `2^24` paths).

### Whole-Machine Unified-Memory Engine (`BM_ODE_HETERO`)
- **Strict 128-byte cache-line disjointness:** Computes `cacheline_step = 128 / gcd(stride_bytes & 127, 128)` across all active outputs (and enforces even alignment for antithetic SDE pairs) so GPU writes `[0, g)` and 10-core NEON CPU writes `[g, B)` never touch a shared 128-byte cache line even under pinned `0.01` / `0.99` splits.
- **Shape-key-aware adaptive calibration:** Tracks per-shape-key `(B, D, sys, method)` turnaround latency and GPU/CPU throughput EMAs, honors `frac <= 0.0` directly on CPU, and fuses GPU/CPU partial `TwoSum` moments in `double` for exact whole-machine SDE mean & covariance.

---

## 3. Analytical & Physical Invariant Verification (`tests/test_ode.m`)

All invariants pass across Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`, `halt_on_error=1`), and TSan (`-DBM_SANITIZE=thread`, `halt_on_error=1`, `0` data races):

| Verification Check | Scope & Conditions | Acceptance Bound | Status |
|---|---|---|---|
| Closed-Form Harmonic Oscillator & Exponential Decay | `DOPRI5` and `Tsit5`, forward + backward reversibility (`t0 <-> t1`) | `rel_l2 < 1e-4` | Pass |
| Kepler Orbit Energy & Angular Momentum Conservation | `e = 0.00..0.45`, `5` full orbital periods (`t1 = 10 pi`) | `\|dE/E\| < 1e-4`, `\|dL/L\| < 1e-4` | Pass |
| Explicit-vs-Implicit Stiff Stability Proof | `lambda = -5000`, `t in [0, 0.5]`, `max_steps = 250`: explicit DOPRI5 hits `MAX_STEPS`, L-stable ROS4 converges | `ROS4` `< 60` steps, `\|y\| < 1e-5` | Pass |
| Stiff Robertson Mass Conservation & 11-Decade Kinetics | `y0 + y1 + y2 == 1.0` at `t = 1e4`, `ROS4` & `SDIRK34`, analytic & FD Jacobian | `\|sum - 1\| < 1e-5`, `rel_l2 < 2e-4` | Pass |
| Stiff Van der Pol (`mu = 100..250`), Oregonator, & Chain (`D = 4..32`) | Scalar + NEON CPU, GPU register-LU (`d16`, `d32`) & `sg16`/`sg32`, `+Inf` / singular pivot guards | `rel_l2 < 5e-4`, exact `BM_ERR_NONFINITE`/`BM_ERR_RANGE` | Pass |
| Continuous Adjoint vs Central Finite Differences | `dz0` and all packed weights `dw` (`W1, wt, b1, W2, b2`) vs `double` FD (`h = 1e-5`) for `RK4` and `Midpoint` | `rel_l2 < 1e-4` (RK4 FD), `< 2e-3` (Midpoint FD), `< 2e-4` (GPU vs CPU) | Pass |
| Large-Batch Adjoint Kernel Matrix (`f128` + `l2_mm`) | `B = 260, D=H=128` (RK4 + Midpoint, Private, `off=4u` + `0xA5` canaries, NaN), `96x72` partial-SG, `70x68` non-mult-of-8, `192x192` `BK=64` | `rel_l2 < 2e-4`, `0` corrupt canary bytes | Pass |
| SDE Analytical Moments, Strong Order 1.0 vs 0.5, & `> 2^24` Precision | Exact GBM/OU mean & variance, Milstein `O(dt)` vs EM `O(sqrt(dt))` strong convergence, `16,777,218`-path antithetic exact mean `1.01` via `df_from_u32` | Exact moments & `< 1e-6` past `2^24` | Pass |
| `MTLStorageModePrivate` Matrix (All 4 Pillars, `B = 1` & `B = 33`) | Every active slot rejected (`BM_ERR_ARG`) under `CPU`/`HETERO`; all-private succeeds with parity under `GPU`/`AUTO`/`_encode` | `100%` exact status & parity | Pass |
| Single-CB 4-Pillar Chaining & `0xA5` Guard Canaries | All 4 `_encode` ops chained in ONE `MTLCommandBuffer` at `off = 4u`, verifying `0xA5` bytes immediately after `off + documented_bytes` | `0` corrupt bytes | Pass |
| Distinct Error Status & Multi-Caller TSan Stress | `summary_out[3] == 1.0f` (`BM_ERR_NONFINITE`) vs `2.0f` (`BM_ERR_RANGE`); 4 concurrent pthreads sharing CPU and `BM_ODE_HETERO` + `_encode` handles | `0` data races | Pass |

---

## 4. Whole-Machine Shootout (`CPU` vs `GPU` vs `HETERO` on M4 Pro)

Measured on Apple M4 Pro (`Mac16,7`, 10 P-core NEON CPU vs 20-core G16 GPU vs whole-machine adaptive `BM_ODE_HETERO`, median of 7 runs after 3 warmup calls):

| Operation | Shape | 10c NEON CPU (`ms`) | 20c G16 GPU (`ms`) | Whole-Machine HETERO (`ms`) | GPU / CPU | HETERO / Best Single | Best Throughput | Adaptive `gpu_frac` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rk45.kepler.f32` | `262144` | `29.166` | `1.638` | **`1.486`** | `17.80x` | **`1.10x`** | **`176.4 M traj/s`** | `0.95` |
| `rk45.lorenz.f32` | `262144` | `30.688` | `1.570` | **`1.245`** | `19.54x` | **`1.26x`** | **`210.6 M traj/s`** | `0.96` |
| `stiff.robertson.f32` | `131072` | `29.872` | **`1.361`** | `1.388` | `21.95x` | `0.98x` | **`96.3 M traj/s`** | `0.96` |
| `stiff.chain.f32` | `8192x16` | `96.806` | `21.172` | **`17.779`** | `4.57x` | **`1.19x`** | **`460.8 K traj/s`** | `0.83` |
| `stiff.chain.f32` | `8192x32` | `344.752` | `40.258` | **`36.283`** | `8.56x` | **`1.11x`** | **`225.8 K traj/s`** | `0.90` |
| `adjoint.f32` | `2048x64x32` | `86.663` | **`8.237`** | `8.287` | `10.52x` | `0.99x` | **`248.6 K traj/s`** | `0.92` |
| `adjoint.f32` | `2048x128x32` | `347.565` | **`24.407`** | `24.485` | `14.24x` | `1.00x` | **`2.46 TFLOP/s`** | `0.94` |
| `sde.milstein.f32` | `524288x100` | `27.174` | `4.183` | **`3.846`** | `6.50x` | **`1.09x`** | **`13.63 B path-steps/s`** | `0.88` |

On high-parallelism batched workloads (`kepler`, `lorenz`, `stiff.chain`, `sde.milstein`), whole-machine `BM_ODE_HETERO` runs **`1.09x–1.26x` faster than the 20-core GPU alone**, peaking at **`210.6 M traj/s`** on Lorenz and **`13.63 B path-steps/s`** on 4D coupled antithetic Milstein SDEs.

---

## 5. Head-to-Head `bm vs` Benchmarks (All 6 Cases, 24 Default Shapes, Hot + Cold)

Executed on Apple M4 Pro (`Mac16,7`) via `./build/bm vs <case> --cold --reps 3`. Every baseline candidate (`10c.gcd`, `10c.newlapack`, `10c.cblas+vforce`, `10c.vforce`, `1t.cpu`/`1t.newlapack`, and Apple `MPSGraph` `L1/L0/exL1/exL0 + .ev`) uses pre-allocated zero-malloc scratch and passes 100%-element pure-`double` verification; `bm vs` pits `ours` against the **fastest passing baseline** on every shape. All **24 / 24** default shapes win cleanly both hot and cold (`check=pass`).

### 5.1 `gpu.ode.rk45_kepler.f32` (GPU Adaptive DOPRI5 2D Perturbed Kepler)

| Shape (`B`) | Fastest Base | Hot Base (`ms`) | Hot Ours (`ms`) | Hot Ratio | Cold Base (`ms`) | Cold Ours (`ms`) | Cold Ratio | `10c.gcd` (`ms`) | Base `rel_l2` | Ours `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `16384` | `mpsg.exl1.ev` | `3.161` | **`0.203`** | **`15.55x`** | `3.149` | **`0.215`** | **`14.68x`** | `5.039` | `6.49e-5` | **`1.96e-5`** | Pass |
| `65536` | `mpsg.exl1.ev` | `9.164` | **`0.488`** | **`18.77x`** | `9.181` | **`0.499`** | **`18.38x`** | `20.09` | `6.53e-5` | **`1.96e-5`** | Pass |
| `131072` | `mpsg.exl1.ev` | `16.629` | **`0.864`** | **`19.25x`** | `16.600` | **`0.873`** | **`19.01x`** | `40.21` | `6.56e-5` | **`1.96e-5`** | Pass |
| `262144` | `mpsg.exl0.ev` | `34.231` | **`1.611`** | **`21.25x`** | `34.011` | **`1.622`** | **`20.97x`** | `80.34` | `6.54e-5` | **`1.96e-5`** | Pass |

### 5.2 `ode.hetero.rk45_lorenz.f32` (Whole-Machine Adaptive Tsit5 Lorenz Chaos)

| Shape (`B`) | Fastest Base | Hot Base (`ms`) | Hot Ours (`ms`) | Hot Ratio | Cold Base (`ms`) | Cold Ours (`ms`) | Cold Ratio | `10c.gcd` (`ms`) | Base `max_abs` | Ours `max_abs` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `32768` | `mpsg.l0.ev` | `5.647` | **`0.276`** | **`20.45x`** | `5.602` | **`0.257`** | **`21.80x`** | `7.808` | `3.54e-2` | **`6.53e-3`** | Pass |
| `65536` | `mpsg.exl1.ev` | `9.770` | **`0.402`** | **`24.33x`** | `9.771` | **`0.414`** | **`23.63x`** | `14.50` | `3.54e-2` | **`6.53e-3`** | Pass |
| `131072` | `mpsg.l0.ev` | `25.546` | **`0.762`** | **`33.54x`** | `25.492` | **`0.733`** | **`34.79x`** | `29.07` | `3.54e-2` | **`1.26e-2`** | Pass |
| `262144` | `mpsg.exl1.ev` | `52.268` | **`1.406`** | **`37.17x`** | `51.981` | **`1.396`** | **`37.25x`** | `58.09` | `3.82e-2` | **`1.26e-2`** | Pass |

### 5.3 `gpu.ode.stiff_robertson.f32` (GPU Stiff ROS4 11-Decade Chemical Kinetics)

| Shape (`B`) | Fastest Base | Hot Base (`ms`) | Hot Ours (`ms`) | Hot Ratio | Cold Base (`ms`) | Cold Ours (`ms`) | Cold Ratio | `10c.gcd` (`ms`) | Base `rel_l2` | Ours `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `4096` | `10c.gcd` | `5.378` | **`0.399`** | **`13.47x`** | `5.358` | **`0.408`** | **`13.14x`** | `5.430` | `4.89e-7` | **`3.99e-7`** | Pass |
| `16384` | `mpsg.exl1.ev` | `7.892` | **`0.249`** | **`31.73x`** | `7.895` | **`0.262`** | **`30.17x`** | `21.28` | `2.87e-6` | **`4.01e-7`** | Pass |
| `65536` | `mpsg.l0.ev` | `19.655` | **`0.638`** | **`30.81x`** | `19.655` | **`0.649`** | **`30.29x`** | `84.31` | `2.86e-6` | **`4.01e-7`** | Pass |
| `131072` | `mpsg.exl1.ev` | `46.271` | **`1.155`** | **`40.05x`** | `46.240` | **`1.168`** | **`39.58x`** | `168.5` | `2.86e-6` | **`4.01e-7`** | Pass |

### 5.4 `gpu.ode.stiff_chain.f32` (GPU Zero-TG-SRAM Register-LU Dense Stiff ROS4 Chain)

| Shape (`B x D`) | Fastest Base | Hot Base (`ms`) | Hot Ours (`ms`) | Hot Ratio | Cold Base (`ms`) | Cold Ours (`ms`) | Cold Ratio | `10c.gcd` (`ms`) | Base `rel_l2` | Ours `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `4096x16` | `10c.newlapack` | `34.777` | **`11.583`** | **`3.00x`** | `34.672` | **`11.543`** | **`3.00x`** | `51.06` | `1.13e-6` | **`1.07e-6`** | Pass |
| `8192x16` | `10c.newlapack` | `69.382` | **`22.247`** | **`3.12x`** | `68.676` | **`22.293`** | **`3.08x`** | `102.5` | `1.11e-6` | **`1.06e-6`** | Pass |
| `16384x16` | `10c.newlapack` | `141.925` | **`43.628`** | **`3.25x`** | `143.161` | **`43.631`** | **`3.28x`** | `207.7` | `1.11e-6` | **`1.06e-6`** | Pass |
| `8192x32` | `10c.newlapack` | `192.312` | **`41.785`** | **`4.60x`** | `191.100` | **`41.869`** | **`4.56x`** | `335.5` | `1.01e-6` | **`9.40e-7`** | Pass |

### 5.5 `gpu.ode.neural_adjoint.f32` (GPU `O(1)`-Memory Continuous Adjoint Neural-ODE)

| Shape (`B x D x N`) | Fastest Base | Hot Base (`ms`) | Hot Ours (`ms`) | Hot Ratio | Cold Base (`ms`) | Cold Ours (`ms`) | Cold Ratio | Best `MPSGraph` (`ms`) | Base `dw rel_l2` | Ours `dw rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1024x64x32` | `10c.cblas+vforce` | `8.113` | **`4.162`** | **`1.95x`** | `8.196` | **`4.594`** | **`1.78x`** | `15.00` (`3.60x`) | `7.92e-8` | `3.81e-7` | Pass |
| `2048x64x32` | `10c.cblas+vforce` | `11.462` | **`8.133`** | **`1.41x`** | `11.445` | **`8.133`** | **`1.41x`** | `22.61` (`2.78x`) | `8.16e-8` | `2.95e-7` | Pass |
| `4096x64x32` | `mpsg.exl0.ev` | `21.174` | **`16.269`** | **`1.30x`** | `20.396` | **`16.361`** | **`1.25x`** | `20.38` (`1.25x`) | `2.15e-7` | `3.41e-7` | Pass |
| `2048x128x32` | `mpsg.exl1.ev` | `28.300` | **`24.338`** | **`1.16x`** | `28.299` | **`24.311`** | **`1.16x`** | `28.32` (`1.16x`) | `2.73e-7` | **`8.20e-8`** | Pass |

### 5.6 `ode.hetero.sde_milstein.f32` (Whole-Machine Zero-Materialization Antithetic Milstein SDE)

| Shape (`N_paths x N_steps`) | Fastest Base | Hot Base (`ms`) | Hot Ours (`ms`) | Hot Ratio | Cold Base (`ms`) | Cold Ours (`ms`) | Cold Ratio | `10c.vforce` (`ms`) | Base `mean / cov` | Ours `mean / cov` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `65536x100` | `mpsg.exl0.ev` | `3.305` | **`0.703`** | **`4.70x`** | `3.305` | **`0.727`** | **`4.54x`** | `3.508` | `4.52e-4 / 1.99e-2` | **`5.05e-8 / 5.07e-8`** | Pass |
| `131072x100` | `mpsg.exl0.ev` | `5.834` | **`1.227`** | **`4.75x`** | `5.781` | **`1.228`** | **`4.71x`** | `6.994` | `2.59e-4 / 1.34e-2` | **`2.30e-8 / 4.99e-8`** | Pass |
| `262144x100` | `mpsg.exl1.ev` | `10.032` | **`2.068`** | **`4.85x`** | `10.056` | **`2.125`** | **`4.73x`** | `14.56` | `1.18e-4 / 6.59e-3` | **`2.79e-8 / 5.08e-8`** | Pass |
| `524288x100` | `mpsg.l0.ev` | `18.715` | **`3.647`** | **`5.13x`** | `18.686` | **`3.607`** | **`5.18x`** | `27.94` | `8.37e-5 / 4.70e-3` | **`3.78e-8 / 4.02e-8`** | Pass |

*(Because `ours` computes exact Philox-4x32-10 + Box-Muller normals and 48-bit Knuth `TwoSum` reductions without materializing paths, our mean accuracy is **`~2,200x` tighter** and our covariance accuracy is **`~117,000x` tighter** than `MPSGraph` while running **`5.18x` faster**.)*

### 5.7 Verifier Integrity (`--corrupt ours|base` Probes)

All **`12 / 12`** corruption probes across all 6 `bm vs` cases (`ours` and `base` on each case) were caught by the pure-`double` 100%-element verifier and exited with `rc = 1`:

| Case | `--corrupt ours` | `--corrupt base` |
|---|---|---|
| `gpu.ode.rk45_kepler.f32` | `rc = 1` (caught) | `rc = 1` (caught) |
| `ode.hetero.rk45_lorenz.f32` | `rc = 1` (caught) | `rc = 1` (caught) |
| `gpu.ode.stiff_robertson.f32` | `rc = 1` (caught) | `rc = 1` (caught) |
| `gpu.ode.stiff_chain.f32` | `rc = 1` (caught) | `rc = 1` (caught) |
| `gpu.ode.neural_adjoint.f32` | `rc = 1` (caught) | `rc = 1` (caught) |
| `ode.hetero.sde_milstein.f32` | `rc = 1` (caught) | `rc = 1` (caught) |

---

## 6. 20-Shape Deterministic Random Survey (`seed = 126`)

Generated deterministically via Python `random.Random(126)` across all 6 `bm vs` cases covering odd / non-power-of-two batches, varied stiff dimensions (`D = 16, 24, 32`), varied adjoint sizes (`D = 64, 96, 128`, `B > 2048`, `N = 12..28`), and varied SDE horizons (`70..140` steps): **`20 / 20` passed (`check=pass`)** and **`20 / 20` won (`1.18x` min, `6.34x` median, `33.88x` max)**.

| # | Case | Random Shape | Fastest Base | Base (`ms`) | Ours (`ms`) | Ratio | Check |
|---:|---|---|---|---:|---:|---:|---|
| 1 | `gpu.ode.rk45_kepler.f32` | `162097` | `mpsg.exl0.ev` | `21.171` | `1.100` | `19.24x` | Pass |
| 2 | `gpu.ode.rk45_kepler.f32` | `27785` | `mpsg.exl1.ev` | `4.538` | `0.305` | `14.85x` | Pass |
| 3 | `gpu.ode.rk45_kepler.f32` | `163535` | `mpsg.l0.ev` | `21.347` | `1.104` | `19.33x` | Pass |
| 4 | `ode.hetero.rk45_lorenz.f32` | `172101` | `mpsg.exl0.ev` | `34.597` | `1.889` | `18.31x` | Pass |
| 5 | `ode.hetero.rk45_lorenz.f32` | `135628` | `mpsg.l0.ev` | `26.845` | `1.993` | `13.47x` | Pass |
| 6 | `ode.hetero.rk45_lorenz.f32` | `80879` | `mpsg.l0.ev` | `11.690` | `1.117` | `10.47x` | Pass |
| 7 | `gpu.ode.stiff_robertson.f32` | `88559` | `mpsg.exl1.ev` | `26.737` | `0.815` | `32.82x` | Pass |
| 8 | `gpu.ode.stiff_robertson.f32` | `26972` | `mpsg.exl0.ev` | `11.121` | `0.328` | `33.88x` | Pass |
| 9 | `gpu.ode.stiff_robertson.f32` | `65845` | `mpsg.l0.ev` | `20.498` | `0.624` | `32.86x` | Pass |
| 10 | `gpu.ode.stiff_chain.f32` | `5373x16` | `10c.newlapack` | `68.640` | `14.962` | `4.59x` | Pass |
| 11 | `gpu.ode.stiff_chain.f32` | `2786x32` | `10c.newlapack` | `95.192` | `15.058` | `6.32x` | Pass |
| 12 | `gpu.ode.stiff_chain.f32` | `2589x24` | `10c.newlapack` | `49.008` | `33.725` | `1.45x` | Pass |
| 13 | `gpu.ode.stiff_chain.f32` | `2223x32` | `10c.newlapack` | `78.136` | `12.278` | `6.36x` | Pass |
| 14 | `gpu.ode.neural_adjoint.f32` | `1091x96x16` | `mpsg.exl1.ev` | `11.561` | `6.668` | `1.73x` | Pass |
| 15 | `gpu.ode.neural_adjoint.f32` | `2551x96x12` | `mpsg.exl0.ev` | `10.381` | `8.475` | `1.22x` | Pass |
| 16 | `gpu.ode.neural_adjoint.f32` | `2219x64x20` | `10c.cblas+vforce` | `10.412` | `6.687` | `1.56x` | Pass |
| 17 | `gpu.ode.neural_adjoint.f32` | `2474x128x28` | `mpsg.exl1.ev` | `27.643` | `23.448` | `1.18x` | Pass |
| 18 | `ode.hetero.sde_milstein.f32` | `33694x140` | `mpsg.exl1.ev` | `3.458` | `0.666` | `5.19x` | Pass |
| 19 | `ode.hetero.sde_milstein.f32` | `67412x80` | `mpsg.exl1.ev` | `2.955` | `0.723` | `4.08x` | Pass |
| 20 | `ode.hetero.sde_milstein.f32` | `124644x70` | `mpsg.l0.ev` | `4.305` | `1.209` | `3.56x` | Pass |

---

## 7. 30-Second Sustained Thermal Holds (M4 Pro `Mac16,7`)

Continuous 30-second back-to-back execution across all four pillars comparing median latency over the first 5 seconds against the final 5 seconds (`retention = 100 * early5s_ms / late5s_ms`):

| Workload | Shape | 30 s Calls | Early-5 s Median (`ms`) | Late-5 s Median (`ms`) | Overall Median (`ms`) | Retention | Sustained Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| `rk45_kepler` (`BM_ODE_GPU`) | `262144` | `19,798` | `1.514` | `1.514` | `1.514` | **`100.0%`** | **`173.1 M traj/s`** |
| `stiff_chain` (`BM_ODE_GPU`) | `8192x32` | `747` | `40.165` | `40.156` | `40.169` | **`100.0%`** | **`204.0 K traj/s`** |
| `neural_adjoint` (`BM_ODE_GPU`) | `2048x128x32` | `1,233` | `24.329` | `24.329` | `24.330` | **`100.0%`** | **`2.47 TFLOP/s`** |
| `hetero_sde` (`BM_ODE_HETERO`) | `524288x100` | `7,696` | `3.726` | `4.016` | `3.908` | **`92.8%`** | **`13.42 B path-steps/s`** |

All three GPU-only pillars sustain **`100.0%`** throughput across 30 seconds with zero thermal cliff and zero memory growth, and whole-machine `BM_ODE_HETERO` driving all 10 P-cores and all 20 GPU cores simultaneously sustains **`92.8%`** (`13.42 B path-steps/s`).
