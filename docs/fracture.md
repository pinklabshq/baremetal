# Computational Fracture Mechanics, Peridynamics & Contact Engine (`fracture`)

`include/baremetal/fracture.h` provides six computational fracture mechanics,
damage, peridynamics, and elastic contact solvers:

1. **2D Phase-Field Brittle Fracture (`phasefield`)**: coupled staggered linear
   elasticity and Ambrosio-Tortorelli AT1/AT2 phase-field damage on structured
   2D Q4 grids with Miehe spectral tension-compression decomposition and a
   monotonic irreversibility history field `H`.
2. **2D/3D Peridynamics Dynamic Fracture (`peridyn`)**: bond-based and ordinary
   state-based (OSB) non-local peridynamic force density, dilatation, critical-
   stretch irreversible bond breaking, local damage index, and multi-step
   Velocity-Verlet integration with spatial-hash CSR bond builder.
3. **Batched LEFM Domain J-Integral & Interaction M-Integral (`jintegral`)**:
   Li-Shih-Needleman equivalent domain J-integral and Stern-Soni-Shih
   interaction M-integrals over nested smooth-plateau annular rings extracting
   `K_I`, `K_II`, `K_III`, Irwin energy release rate `G`, mode-mixity angle
   `psi = atan2(K_II, K_I)`, and elastic `T`-stress.
4. **Batched Fatigue Crack Growth & Remaining Useful Life (`fatigue`)**:
   Paris-Erdogan, Walker, and Forman-NASGRO crack growth with Elber closure,
   CCT/SENT geometry factors, and Wheeler plastic-zone overload retardation
   integrated via adaptive RK4 with 24-step rupture bisection.
5. **Batched Cohesive-Zone Interface Traction-Separation (`czm`)**:
   Xu-Needleman exponential and Bilinear / Benzeggagh-Kenane (BK) mixed-mode
   delamination returning normal/tangential tractions `(T_n, T_t1, T_t2)`,
   consistent `3 x 3` algorithmic tangent moduli, secant damage history, and
   unilateral interpenetration contact repulsion.
6. **2D Half-Space FFT Elastic Contact (`contact`)**: unilateral Signorini
   elastic contact solved inside a single `MTLCommandBuffer` via custom 2D FFT
   convolution with the Love rectangular-patch Boussinesq influence kernel and
   Polonsky-Keer projected conjugate gradients (indentation- or load-controlled)
   with optional subsurface von Mises and maximum shear stress evaluation.

Every solver runs on the 10-core ARM64 NEON CPU (`src/cpu_fracture.c`), the
20-core Apple G16 Metal GPU (`src/gpu_fracture.m`, runtime-compiled pure
compute MSL under `MTLMathModeSafe`), or across both processors simultaneously
over unified memory (`BM_FRACTURE_HETERO`). `libbaremetal.dylib` links no Apple
compute framework (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`,
`BNNS`, `vForce`, `vImage`, or `CoreML`).

Machine for all measurements below: Apple M4 Pro (`Mac16,7`), 10 performance
and 4 efficiency cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory.
Streaming references: 229 GB/s CPU (10 threads) and 247 GB/s GPU.

## 1. Public API & Buffer Contracts

All arrays are dense `float32` (`uint32` for BC bitmasks and CSR bond indices).
Every synchronous GPU call accepts bridged `id<MTLBuffer>` handles via
`bm_fracture_buf{mtl_buffer, byte_offset}` (4-byte aligned offsets). Every
`_encode` variant appends its compute passes directly into a caller-supplied
`MTLCommandBuffer` with an optional 32-byte GPU summary buffer
(`BM_FRACTURE_SUMMARY_WORDS = 8` words: `[total_bits, rms_bits, peak_bits,
status_code_bits (0 ok / 1 nonfinite / 2 range), items, status_flags,
max_iters, aux_count]`).

| Pillar | Inputs | In-Place / Outputs | Entry Points |
|---|---|---|---|
| Phase-Field | `bc_mask [nx*ny]`, optional `body_force [nx*ny, 2]` | `u_io [nx*ny, 2]`, `d_io [nx*ny]`, `h_io [nx*ny]`, `stress_out [nx*ny, 4]` (`sxx, syy, sxy, psi+`) | `bm_{cpu,gpu}_fracture_phasefield_f32[_encode]` |
| Peridynamics | `x_ref [N, 4]` (`x, y, z, V`), `u_in [N, 4]`, optional `v_io [N, 4]` / `ext_f [N, 4]`, CSR `row_ptr [N+1]`, `col_idx [M]` | `bond_alive [M]`, `force_out [N, 4]` (`fx, fy, fz, W_i`), `damage_out [N]` | `bm_cpu_fracture_peridyn_build_bonds`, `bm_{cpu,gpu}_fracture_peridyn_f32[_encode]` |
| J/M-Integral | `pts [P, 4]` (`x, y, w_A, 0`) or `[F, P, 4]`, `grad_u [F, P, 8]`, `rings [R, 2]` (`r_in, r_out`) | `sif_out [F, R, 8]` (`J, K_I, K_II, K_III, G_Irwin, psi, T, 0`) | `bm_{cpu,gpu}_fracture_jintegral_f32[_encode]` |
| Fatigue RUL | `comp [B, 8]` (`a0, ac, C, m, Kic, dKth, Y0, W`), optional `extra [B, 4]` (`p, q, gam_f0, wheeler_g`), `blocks [nb, 4]` or `[B, nb, 4]` | `rul_out [B, 4]` (`a_f, N_f, status, K_max`) | `bm_{cpu,gpu}_fracture_fatigue_f32[_encode]` |
| Cohesive Zone | `delta [N, 4]` (`dn, dt1, dt2, 0`), `mat [8]` or `[N, 8]` (`smax, tmax, GIc, GIIc, Kn, Kt, eta, Kpen`) | `hist_io [N, 2]` (`d_max_eff, D`), `traction_out [N, 4]` (`Tn, Tt1, Tt2, W_d`), optional `tangent_out [N, 9]` | `bm_{cpu,gpu}_fracture_czm_f32[_encode]` |
| FFT Contact | `gap0 [nx*ny]` | `p_io [nx*ny]`, `uz_out [nx*ny]`, optional `gap_out [nx*ny]`, optional `sub_out [nx*ny, 2]` (`sigma_vM, tau_max`) | `bm_{cpu,gpu}_fracture_contact_f32[_encode]` |

### Validation Priority & Numerical Safety

- Strict error precedence across CPU, GPU, HETERO, AUTO, `MTLStorageModePrivate`,
  and `info == NULL`: **`BM_ERR_ARG` > `BM_ERR_NONFINITE` > `BM_ERR_RANGE`**.
- Positive-parameter and derived-product checks enforce `v >= FLT_MIN`
  (`1.17549435e-38f`) identically on CPU and GPU, eliminating FP32 subnormal
  flush-to-zero disparity between ARM64 NEON and Apple G16 Metal pipelines.
- All divisions use direct `/ x` (never `1.0f / x` reciprocal scaling), derived
  products check `!isfinite(a * b)` against `+Inf`, zero-coefficient guards
  prevent `0 * +Inf`, explicit `!isfinite` guards precede every NEON `vminq` /
  `vmaxq` (`vceqq_f32`) and MSL `fmax` / `clamp`, and `atan2(0, 0)` is guarded
  explicitly to return `0.0f` under `MTLMathModeSafe`.
- Every GPU and `_encode` call validates `buf.device == ctx->dev`,
  `cb.device == ctx->dev`, 4-byte offset alignment, 32-bit byte-range wrap,
  buffer length bounds, active optional buffers, and pairwise overlap between
  outputs and inputs **before** routing to CPU or opening a command encoder.
- `MTLStorageModePrivate` buffers are accepted on `BM_FRACTURE_GPU` and
  `BM_FRACTURE_AUTO` (routing automatically to GPU) and rejected with
  `BM_ERR_ARG` on `BM_FRACTURE_CPU` and `BM_FRACTURE_HETERO`.

## 2. Architecture

### 10-Core ARM64 NEON CPU (`src/cpu_fracture.c`)

- Dispatches across 10 performance threads via `libdispatch` (`dispatch_apply`)
  in pure normal-mode ARM64 NEON (zero SVE/SME instructions outside streaming).
- `phasefield`: element-wise Miehe spectral decomposition on Q4 cells, matrix-
  free Jacobi-PCG displacement solve, monotonic history update, and AT1/AT2
  box-projected damage Helmholtz PCG using exact 1D line search
  `alpha = (r . p) / (p . A p)` and relative tolerance `tol^2 * ||d_rhs||^2`.
- `peridyn`: two-pass bond-based and OSB evaluation (Pass 1 computes weighted
  volume `m_i`, dilatation `theta_i`, irreversible stretch breaking, and damage
  `phi_i`; Pass 2 evaluates symmetric bond force states `t_ij + t_ji` and
  strain-energy density `W_i`) plus Velocity-Verlet time stepping and an O(N)
  spatial-hash CSR bond builder (`bm_cpu_fracture_peridyn_build_bonds`).
- `jintegral`: precomputes shared-point Williams auxiliary stress and
  displacement-gradient fields once per point (`ji_pt_aux`) when
  `BM_FRACTURE_JI_FLAG_SHARED_PTS` is set, then evaluates all crack fronts and
  rings with NEON-vectorized inner loops and double accumulators.
- `fatigue`: per-component adaptive RK4 (`<= 4%` crack increment per step) with
  24-iteration bisection on rupture and per-substep Wheeler plastic-zone
  envelope updates.
- `czm`: fast FP32 Xu-Needleman and Bilinear/BK traction + consistent `3 x 3`
  tangent evaluation with explicit NEON NaN guards.
- `contact`: precomputes the exact Love rectangular-patch Boussinesq influence
  kernel on the `2*nx x 2*ny` zero-padded periodic grid via custom radix-2 2D
  FFT, then executes Polonsky-Keer projected CG with exact load scaling or
  fixed indentation plus optional spectral subsurface stress evaluation.

### 20-Core Metal GPU (`src/gpu_fracture.m`)

- Compiles 59 pure compute MSL kernels at runtime under `MTLMathModeSafe`.
- Manages scratch allocations through a 4-slot pool fenced by per-slot
  `MTLSharedEvent` values (`bm_gpu_fracture_wait_slot`), eliminating
  `addCompletedHandler` latency and supporting >= 10 concurrent in-flight
  command buffers.
- `phasefield`: entire staggered step (Miehe element split, displacement PCG,
  monotonic history update, AT1/AT2 box-projected damage PCG with exact line
  search, crack-surface functional reduction, and nodal stress averaging) runs
  inside a single `MTLCommandBuffer`.
- `jintegral`: `k_ji_aux` precomputes shared-point Williams auxiliary fields;
  `k_ji_eval_sh` assigns one threadgroup per front and reads `grad_u` once
  across all rings with zero trig operations in the front loop while scanning
  every `grad_u` entry for non-finite values even if a range error occurred.
- `czm`: `k_czm_eval` fuses input validation, traction evaluation, damage
  history update, and consistent `3 x 3` tangent output into a single DRAM
  pass while preserving strict `BM_ERR_NONFINITE > BM_ERR_RANGE` ordering.
- `contact`: caches immutable transposed Love `K_hat^T[hx][my]` spectra in a
  4-slot mutex-protected cache, executes fused dual-radix-2 (radix-4)
  threadgroup 1D FFTs with 2-real-rows-per-complex-FFT packing in X
  (`ny / 2` threadgroups), a bank-conflict-free `16 x 16` threadgroup-SRAM
  transpose (`17`-element padded stride), and 100%-coalesced column FFT +
  spectral multiply inside a single `MTLCommandBuffer`.
- Multi-simdgroup kernels use uniform `tid == 0 -> threadgroup uint tg_skip` +
  `threadgroup_barrier` before any early return, `mem_device | mem_threadgroup`
  barriers on cross-simdgroup device collaboration, and `((buf_off & 15u) == 0u)`
  guards on `float4` loads.

### Whole-Machine Unified Memory (`BM_FRACTURE_HETERO`)

- Splits independent output batches across the 20-core Metal GPU and 10-core
  NEON CPU for `peridyn`, `jintegral`, `fatigue`, and `czm` on strict
  128-byte cache-line-disjoint boundaries (falling back cleanly when no aligned
  split exists). `phasefield` and `contact` stay GPU-resident inside one
  command buffer.
- Shape-keyed warm-clock EMA calibrator tracks GPU hardware timestamps
  (`have_hw_gpu_ns = (g1 > g0 && g0 > 0.0)`) to detect shadowed GPU execution,
  skips cold first-dispatch clock wake-up (`calls == 1`), probes GPU-alone at
  call 3 when `frac >= 0.50`, rate-gates CPU-alone probes so cold GPU wake-up
  cannot lock onto CPU, preserves 64-call periodic recalibration even on
  `frac <= 0.0` fallback, and holds `ctx->cal_lock` around every
  `split_override` read (`bm_gpu_fracture_set_split`).

## 3. Analytical Verification (`tests/test_fracture.m`)

`test_fracture` runs 138 CPU checks and 101 hardware (`hw`) checks verifying:

- **Phase-Field**: exact 1D homogeneous bar peak critical stress
  `sigma_c = sqrt(27 E G_c / (256 l_0))` (AT2) and
  `sigma_c = sqrt(3 E G_c / (8 l_0))` (AT1) plus softening curve to `< 1e-4`,
  pure-compression zero-damage invariance (`d == 0` to `< 1e-6`), monotonic
  irreversibility `d^{n+1} >= d^n`, non-negative crack surface functional
  `Gamma(d) >= 0`, and pure-`double` + `1T == 10T == GPU == HETERO == AUTO`
  parity.
- **Peridynamics**: 2D plane-stress (`c = 9 E / (pi h delta^3)`) and 3D
  (`c = 18 K / (pi delta^4)`) continuum strain-energy equivalence to `< 1e-3`,
  rigid-body translation & rotation zero-force invariance (`< 1e-6`), linear
  and angular momentum conservation across bond breaking, critical-stretch
  damage monotonicity `phi_i in [0, 1]`, multi-step Velocity-Verlet parity, and
  pure-`double` + cross-backend parity.
- **J/M-Integral**: exact Williams asymptotic Mode-I, Mode-II, and Mode-III
  SIF extraction (`< 1e-3`), Irwin identity `J = (K_I^2 + K_II^2)/E' +
  K_III^2/(2 mu)` (`< 1e-4`), three-ring annular path independence (`< 1e-3`),
  pure-mode orthogonal separation (`|K_II|/K_I < 1e-4`), and cross-backend
  parity.
- **Fatigue RUL**: exact closed-form Paris cycle life for both `m != 2` and
  `m = 2` (`< 1e-5`), threshold arrest (`dK <= dK_th`), toughness rupture
  trigger (`K_max >= K_Ic`), Wheeler overload retardation bound
  (`N_f^{overload} > N_f^{baseline}`), Walker and Forman-NASGRO parity, and
  cross-backend parity.
- **Cohesive Zone**: exact analytical fracture work integral `int T_n d(delta_n)
  = G_Ic` for Bilinear and Xu-Needleman (`< 1e-5`), central-FD consistent
  `3 x 3` tangent stiffness (`< 1e-4`), unilateral interpenetration repulsion
  with zero damage growth, secant unloading-reloading irreversibility, BK
  mixed-mode fracture energy law, and cross-backend parity.
- **FFT Contact**: exact analytical Hertzian sphere-on-half-space contact
  radius `a = (3 F R / (4 E*))^{1/3}`, peak pressure `p_0 = 3 F / (2 pi a^2)`,
  indentation `delta = a^2 / R`, and pressure profile `p(r) = p_0 sqrt(1 -
  r^2/a^2)` (`< 1.5%` on `128^2`, `< 0.8%` on `256^2`), Signorini
  complementarity (`< 1e-5`), load equilibrium (`< 1e-5`), subsurface max-shear
  depth (`z_max ~ 0.48 a`, `tau_max ~ 0.31 p_0`), and cross-backend parity.
- **Composability & Hardening**: `check_range` before CPU fallback, 4-mode
  `MTLStorageModePrivate` handling, `BM_ERR_NONFINITE > BM_ERR_RANGE` with
  `info == NULL` on all six pillars, single-CB 6-`_encode` chain at
  `byte_offset = 4` with `0xA5` guard canaries, 10 concurrent in-flight CBs,
  extreme HETERO splits (`0.01`, `0.50`, `0.99`), `B = 1`, 66-call periodic
  recalibration, and 4-thread CPU + HW TSan tests.

## 4. M4 Pro Benchmarks (`bm vs`)

All six head-to-head cases compare `baremetal` against the fastest passing
Apple baseline on each size (compiled `MPSGraph` `ex1`/`ex0`/`l1`/`l0` with
both `waitUntilCompleted` and `MTLSharedEvent` `.ev`, Accelerate `vDSP` /
`vForce` + 10-core GCD, and zero-malloc 10-core GCD). Every case verifies
`12/12` corruption rejection (`--corrupt base` and `--corrupt ours` exit `1`).

### Default 24-Size Hold (`--cold --reps 3`, 48/48 Wins, 0 Failures)

| Case | Size | Fastest Apple Base | Hot Base | Hot Ours | Hot Speedup | Cold Base | Cold Ours | Cold Speedup | Ours % of 229 GB/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gpu.fracture.phasefield.f32` | `128x128x32` | `vdsp` | `3.12 ms` | `0.755 ms` | **4.14x** | `3.41 ms` | `1.47 ms` | **2.32x** | `12.9%` |
| `gpu.fracture.phasefield.f32` | `256x256x32` | `vdsp` | `8.06 ms` | `1.42 ms` | **5.66x** | `8.12 ms` | `1.42 ms` | **5.71x** | `27.3%` |
| `gpu.fracture.phasefield.f32` | `384x384x32` | `vdsp` | `15.22 ms` | `2.70 ms` | **5.63x** | `14.59 ms` | `2.67 ms` | **5.46x** | `32.4%` |
| `gpu.fracture.phasefield.f32` | `512x512x16` | `l1.ev` | `16.80 ms` | `2.43 ms` | **6.90x** | `16.39 ms` | `2.44 ms` | **6.72x** | `33.9%` |
| `fracture.hetero.peridyn.f32` | `32768x32` | `vforce` | `0.838 ms` | `0.392 ms` | **2.14x** | `0.840 ms` | `0.374 ms` | **2.25x** | `16.2%` |
| `fracture.hetero.peridyn.f32` | `65536x32` | `vforce` | `1.63 ms` | `0.644 ms` | **2.54x** | `1.75 ms` | `0.645 ms` | **2.72x** | `19.7%` |
| `fracture.hetero.peridyn.f32` | `131072x32` | `gcd10` | `3.57 ms` | `2.71 ms` | **1.32x** | `3.41 ms` | `1.25 ms` | **2.72x** | `9.4%` |
| `fracture.hetero.peridyn.f32` | `131072x64` | `vforce` | `6.29 ms` | `2.38 ms` | **2.64x** | `7.28 ms` | `2.42 ms` | **3.01x** | `19.9%` |
| `fracture.hetero.jintegral.f32` | `256x512` | `vdsp` | `0.303 ms` | `0.105 ms` | **2.90x** | `0.188 ms` | `0.133 ms` | **1.41x** | `17.6%` |
| `fracture.hetero.jintegral.f32` | `512x512` | `vdsp` | `0.334 ms` | `0.196 ms` | **1.70x** | `0.335 ms` | `0.213 ms` | **1.57x** | `18.8%` |
| `fracture.hetero.jintegral.f32` | `1024x512` | `vdsp` | `0.641 ms` | `0.179 ms` | **3.59x** | `0.643 ms` | `0.197 ms` | **3.27x** | `41.2%` |
| `fracture.hetero.jintegral.f32` | `1024x1024` | `vdsp` | `1.23 ms` | `0.242 ms` | **5.09x** | `1.24 ms` | `0.235 ms` | **5.29x** | `60.7%` |
| `fracture.hetero.fatigue.f32` | `8192x256` | `vforce` | `30.06 ms` | `3.98 ms` | **7.56x** | `30.76 ms` | `4.03 ms` | **7.63x** | `0.1%` |
| `fracture.hetero.fatigue.f32` | `16384x256` | `vforce` | `59.55 ms` | `7.06 ms` | **8.44x** | `60.73 ms` | `7.12 ms` | **8.53x** | `0.1%` |
| `fracture.hetero.fatigue.f32` | `32768x256` | `vforce` | `123.60 ms` | `11.52 ms` | **10.73x** | `124.39 ms` | `11.50 ms` | **10.82x** | `0.1%` |
| `fracture.hetero.fatigue.f32` | `32768x512` | `vforce` | `262.54 ms` | `25.80 ms` | **10.18x** | `263.98 ms` | `25.87 ms` | **10.21x** | `<0.1%` |
| `fracture.hetero.czm.f32` | `262144` | `gcd10` | `0.231 ms` | `0.152 ms` | **1.52x** | `0.204 ms` | `0.152 ms` | **1.34x** | `63.4%` |
| `fracture.hetero.czm.f32` | `524288` | `vforce` | `0.403 ms` | `0.242 ms` | **1.66x** | `0.398 ms` | `0.240 ms` | **1.66x** | `79.3%` |
| `fracture.hetero.czm.f32` | `1048576` | `vforce` | `0.791 ms` | `0.480 ms` | **1.65x** | `0.771 ms` | `0.475 ms` | **1.62x** | `80.1%` |
| `fracture.hetero.czm.f32` | `2097152` | `vforce` | `1.56 ms` | `0.922 ms` | **1.69x** | `1.57 ms` | `0.916 ms` | **1.71x** | `83.4%` |
| `gpu.fracture.contact.f32` | `128x128x32` | `vdsp` | `8.89 ms` | `2.20 ms` | **4.04x** | `8.58 ms` | `2.16 ms` | **3.98x** | `2.7%` |
| `gpu.fracture.contact.f32` | `256x256x32` | `ex1.ev` | `6.51 ms` | `4.02 ms` | **1.62x** | `6.41 ms` | `4.03 ms` | **1.59x** | `5.8%` |
| `gpu.fracture.contact.f32` | `512x512x16` | `ex0.ev` | `9.79 ms` | `5.89 ms` | **1.66x** | `9.88 ms` | `5.92 ms` | **1.67x** | `8.4%` |
| `gpu.fracture.contact.f32` | `512x512x32` | `ex1.ev` | `19.12 ms` | `11.48 ms` | **1.67x** | `19.05 ms` | `11.52 ms` | **1.65x** | `8.1%` |

### 20-Shape Non-Default Survey (`seed=193`, `--cold --reps 1`, 20/20 Pass)

Across 20 distinct non-default shapes spanning all six pillars (including
non-square phase-field `320x256x24` and non-square FFT contact `128x256x24`,
`256x128x20`, `256x512x24`), all 20 pass verification with **20/20 cold wins**
(`1.06x`–`10.50x`) and **18/20 hot wins** (up to `10.53x` on fatigue
`24576x384` and `7.02x` on phase-field `224x224x20`).

### 6 x 30 s Sustained Thermal Holds (0 Failures, Zero Positive Drift)

| Case | Size | Duration | Samples | Start | Median | End | Drift | Median Speedup (Min) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gpu.fracture.phasefield.f32` | `512x512x16` | `30.0 s` | `20` | `2.441 ms` | `2.444 ms` | `2.427 ms` | `-0.6%` | **5.87x** (`5.61x`) |
| `fracture.hetero.peridyn.f32` | `131072x64` | `30.1 s` | `21` | `2.442 ms` | `2.416 ms` | `2.394 ms` | `-2.0%` | **2.73x** (`2.04x`) |
| `fracture.hetero.jintegral.f32` | `1024x1024` | `30.5 s` | `61` | `0.430 ms` | `0.406 ms` | `0.393 ms` | `-8.5%` | **3.08x** (`2.84x`) |
| `fracture.hetero.fatigue.f32` | `32768x256` | `32.7 s` | `7` | `11.559 ms` | `11.526 ms` | `11.514 ms` | `-0.4%` | **11.15x** (`10.60x`) |
| `fracture.hetero.czm.f32` | `2097152` | `30.3 s` | `25` | `0.927 ms` | `0.922 ms` | `0.924 ms` | `-0.4%` | **1.70x** (`1.65x`) |
| `gpu.fracture.contact.f32` | `512x512x32` | `31.4 s` | `10` | `11.450 ms` | `11.453 ms` | `11.443 ms` | `-0.1%` | **1.74x** (`1.72x`) |
