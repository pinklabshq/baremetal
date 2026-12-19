# Analog SPICE Circuit Simulation Engine (`circuit`)

`include/baremetal/circuit.h` simulates nonlinear analog circuits and on-chip
power-delivery networks across five operations: batched semiconductor compact
device evaluation, batched nonlinear DC operating-point Newton-Raphson Modified
Nodal Analysis (MNA), multi-step nonlinear L-stable TR-BDF2 and Backward-Euler
transient integration, batched complex small-signal AC frequency sweeps, and
large 2D resistive-capacitive PDN IR-drop and switching-noise solves. It runs
on the 10 performance cores with normal-mode NEON, on the 20-core Metal GPU, or
on both at once (`BM_CIRCUIT_CPU`, `BM_CIRCUIT_GPU`, `BM_CIRCUIT_AUTO`,
`BM_CIRCUIT_HETERO`). `libbaremetal.dylib` links no Apple compute framework.

| Operation | CPU | GPU and HETERO |
| --- | --- | --- |
| Batched MOSFET, diode, and BJT evaluation | `bm_cpu_circuit_device_eval_f32` | `bm_gpu_circuit_device_eval_f32`, `_encode` |
| Batched nonlinear DC Newton-Raphson MNA | `bm_cpu_circuit_dc_solve_f32` | `bm_gpu_circuit_dc_solve_f32`, `_encode` |
| Nonlinear TR-BDF2 / Backward-Euler transient | `bm_cpu_circuit_transient_f32` | `bm_gpu_circuit_transient_f32`, `_encode` |
| Batched complex small-signal AC Bode sweep | `bm_cpu_circuit_ac_sweep_f32` | `bm_gpu_circuit_ac_sweep_f32`, `_encode` |
| 2D on-chip PDN IR-drop and RC-grid PCG | `bm_cpu_circuit_pdn_solve_f32` | `bm_gpu_circuit_pdn_solve_f32`, `_encode` |

## Compact Models and MNA Formulation

### Semiconductor Device Physics

`bm_cpu_circuit_device_eval_f32` and `bm_gpu_circuit_device_eval_f32` evaluate
heterogeneous batches of five device types (`BM_CIRCUIT_DEV_DIODE`,
`BM_CIRCUIT_DEV_NMOS`, `BM_CIRCUIT_DEV_PMOS`, `BM_CIRCUIT_DEV_NPN`,
`BM_CIRCUIT_DEV_PNP`) with 4 terminal voltages and 8 model parameters per
device, returning 8 currents, conductances, and Meyer or depletion capacitances
per device:

- **Shockley PN diode**: exponential forward conduction up to
  $V_{\max} / (n V_T)$ (capped at 60) with $C^1$-continuous linear tangent
  continuation above $V_{\max}$, series $g_{\min}$ conductance, optional SPICE
  `pnjlim` junction limiting, depletion capacitance $C_j(V_d)$ with $C^1$
  linear continuation above $V_d / V_j = 0.5$, and transit-time diffusion
  capacitance $\tau_t g_d$.
- **Smooth $C^1$ EKV / Shichman-Hodges MOSFET (NMOS and PMOS)**:
  smoothly clamped body-effect threshold $V_{\text{th}}(V_{bs})$ with exact
  $\partial V_{\text{th}}/\partial V_{bs}$, log-1p softplus forward and
  reverse inversion charges $q_f, q_r$ spanning subthreshold, triode, and
  saturation without piecewise derivative kinks, smooth hyperbolic
  channel-length modulation $1 + \lambda(\sqrt{V_{ds}^2 + \delta^2} - \delta)$,
  exact analytical transconductances ($g_m, g_{ds}, g_{mb}$), and smooth
  Meyer gate capacitances ($C_{gs}, C_{gd}, C_{gb}$).
- **Ebers-Moll BJT (NPN and PNP)**: forward and reverse exponential-linear
  junctions with smooth Early voltage modulation $V_{AF}$, exact collector,
  base, and emitter currents ($I_e = -(I_c + I_b)$), small-signal parameters
  ($g_\pi, g_m, g_o, g_\mu$), and base-emitter junction capacitance $C_{be}$.

### DC Newton-Raphson, TR-BDF2 Transient, AC Sweep, and PDN

- **DC operating point**: solves $\mathbf{G}_c \mathbf{v}_c +
  \mathbf{f}_{\text{nl},c}(\mathbf{v}_c) = \mathbf{i}_c$ for $N_{\text{ckt}}$
  independent circuits with $N_{\text{mna}} \in [1, 48]$ unknowns using damped
  Newton-Raphson, maximum step limiting (`vstep_max`), optional SPICE `pnjlim`
  damping on diode and BJT junctions, optional 4-stage $G_{\min}$ stepping
  ($10^{-2} \to 10^{-4} \to 10^{-6} \to 0$ S) on voltage nodes, and
  partial-pivoted LU factorization. Convergence requires both
  $\|\Delta \mathbf{v}\|_\infty \le v_{\text{tol}}(1 + \|\mathbf{v}\|_\infty)$
  and $\|\mathbf{f}(\mathbf{v})\|_\infty \le i_{\text{tol}}$.
- **Transient integration**: advances
  $\mathbf{C}_c \dot{\mathbf{x}}_c + \mathbf{G}_c \mathbf{x}_c +
  \mathbf{f}_{\text{nl},c}(\mathbf{x}_c) = \mathbf{u}_{\text{dc},c} +
  \mathbf{u}_{\text{ac},c}\sin(\omega t + \phi)$ over $N_{\text{steps}} \in
  [1, 4096]$ steps using either Bank's L-stable 2nd-order TR-BDF2
  ($\gamma = 2 - \sqrt{2}$, trapezoidal stage to $t + \gamma h$ followed by
  BDF2 stage to $t + h$, both sharing the identical Jacobian coefficient
  $\alpha_c = (2 - \gamma) / ((1 - \gamma) h) = (2 + \sqrt{2})/h$) or
  1st-order Backward Euler. Linear circuits (`n_nl == 0`) factor
  $\mathbf{G}_c + \alpha_c \mathbf{C}_c$ once and reuse the LU factors across
  all stages and timesteps.
- **Complex AC sweep**: solves
  $(\mathbf{G}_c + j\omega_k \mathbf{C}_c)\mathbf{V}_{c,k} = \mathbf{I}_{c,k}$
  across $N_{\text{ckt}} \times N_{\text{freq}}$ circuit-frequency pairs with
  overflow-safe complex division and `hypot`, writing interleaved complex node
  voltages and optional dB magnitude and wrapped or unwrapped Bode phase.
- **2D on-chip PDN solver**: solves the symmetric positive-definite 5-point
  resistive-capacitive grid
  $(g_{\text{tap}} + \alpha_c C_{\text{node}} - \nabla \cdot g \nabla) V =
  g_{\text{tap}} V_{\text{tap}} - I_{\text{load}} + C_{\text{node}}(b_1 V^{n-1}
  + b_2 V^{n-2})$ via matrix-free preconditioned Conjugate Gradient with either
  diagonal Jacobi or degree-3 Chebyshev polynomial preconditioning over
  $[\lambda_{\min}, \lambda_{\max}] = [0.05, 2.0]$ and 48-bit Knuth `TwoSum`
  dot products. Inputs are normalized by $\max d_i$ and $\max |b_i|$ so large
  or tiny conductance scales never overflow `float32`.

## CPU Engine

`src/cpu_circuit.c` executes pure normal-mode NEON across the 10 performance
cores via `bm_sme_pool_run` (zero SVE instructions outside streaming mode).
`device_eval` processes 4 same-type devices per vector using a 4-wide NEON
polynomial `exp`/`log` kernel for MOSFET and diode hot loops. DC, transient,
and AC sweeps assign independent circuits or `(circuit, frequency)` slices
across worker threads with compact stack frames well below macOS's 512 KiB
worker-thread stack limit and direct in-place row-major partial-pivoted LU.
PDN PCG tiles rows across threads with NEON 5-point stencil inner loops and
`double` reductions.

## Metal GPU and Whole-Machine Engine

`src/gpu_circuit.m` compiles its Metal kernels at run time under
`MTLMathModeSafe` into a per-device library with ARC-safe destructor cleanup.

- **Batched MNA tiers**: DC and transient dispatch four specialized tiers by
  $N_{\text{mna}}$:
  - $N_{\text{mna}} \le 16$: 16 threads per circuit (2 circuits per simdgroup),
    8 KiB threadgroup SRAM caching $\mathbf{G}$ (or $\mathbf{A}, \mathbf{C}$),
    register-resident 16-column LU via `simd_shuffle`.
  - $17 \le N_{\text{mna}} \le 24$: 1 simdgroup per circuit, 9 KiB threadgroup
    SRAM, register-resident 24-column LU via `simd_broadcast`.
  - $25 \le N_{\text{mna}} \le 32$: 1 simdgroup per circuit, 8–16 KiB
    threadgroup SRAM, register-resident 32-column LU.
  - $33 \le N_{\text{mna}} \le 48$: 1 circuit per 64-thread threadgroup with
    threadgroup-SRAM LU.
  Device stamping collapses all terminal Jacobian updates into four conditional
  column weights per row and skips non-incident rows before column dispatch.
- **AC sweep tiers**: $N_{\text{mna}} \le 16$ runs zero-TG-SRAM 16-thread
  register-resident complex LU; $17 \le N_{\text{mna}} \le 32$ runs
  simdgroup-synchronous complex LU in threadgroup SRAM (no threadgroup
  barriers); $33 \le N_{\text{mna}} \le 48$ uses a 64-thread threadgroup.
- **PDN indirect-dispatch PCG**: encodes setup, all PCG iterations, and
  unscaling inside one `MTLCommandBuffer`. A single-thread control kernel
  computes $\alpha$ and $\beta$ in double-float arithmetic and zeroes the
  indirect threadgroup-count buffer upon convergence or error so post-exit
  iterations dispatch zero work without host readback.
- **Composable `_encode` APIs and scratch pool**: every `_encode` entrypoint
  validates arguments, buffer lengths, overlaps, and threadgroup limits before
  borrowing a scratch slot gated by a per-slot `MTLSharedEvent` (no completion
  handlers). Buffer byte offsets need only 4-byte alignment. Optional 16-byte
  summaries compute overflow-proof full-range `[FLT_MIN, FLT_MAX]` componentwise
  $L_\infty$-scaled RMS and peak norms via direct `/ sc` division alongside
  iteration count and status (`0` OK, `1` `BM_ERR_NONFINITE`, `2`
  `BM_ERR_RANGE`). `BM_ERR_NONFINITE` outranks `BM_ERR_RANGE` on every CPU,
  GPU, HETERO, and `_encode` path regardless of whether `info` is `NULL`.
- **Whole-machine `BM_CIRCUIT_HETERO`**: partitions `device_eval`, `dc_solve`,
  `transient`, and `ac_sweep` across the GPU and 10-core CPU on 128-byte
  cache-line-aligned output boundaries. Calls 0 and 1 run at warm-up clocks;
  calls 2–5 and every 64th call recalibrate GPU/CPU rates and GPU launch
  overhead via EMA. `bm_gpu_circuit_set_split` pins a fraction in `(0, 1)` or
  resets adaptive mode (`0.0`). `BM_CIRCUIT_CPU` and `BM_CIRCUIT_HETERO` reject
  `MTLStorageModePrivate` buffers with `BM_ERR_ARG`; `BM_CIRCUIT_GPU` and
  `BM_CIRCUIT_AUTO` accept them.

## Validation

`tests/test_circuit.m` verifies every operation against independent
`double`-precision references and analytical circuit theorems:

- **Device physics**: pure-`double` parity (`rel_l2 < 1e-5`), central
  finite-difference Jacobian proofs for every terminal conductance of diode,
  NMOS, PMOS, NPN, and PNP (`< 1e-4`), strict $C^1$ continuity across MOSFET
  threshold and pinch-off boundaries, and exact passive reciprocity.
- **DC operating point**: pure-`double` parity (`rel_l2 < 1e-5`), KCL residual
  $\|\mathbf{f}(\mathbf{v}^*)\|_\infty < 10^{-5}$ at every node, exact
  resistor-divider and diode-bridge equilibria, symmetric CMOS inverter
  midpoint ($V_{\text{out}} = 0.900000\text{ V}$ at $V_{\text{in}} = 0.9\text{ V}$,
  $V_{DD} = 1.8\text{ V}$), and NMOS differential-pair transfer balance.
- **Transient integration**: pure-`double` parity (`rel_l2 < 1e-4`), exact
  RC decay, analytical underdamped, critically-damped, and overdamped RLC
  waveforms (`< 1e-4`), TR-BDF2 second-order $O(h^2)$ step-halving convergence
  (order $1.99+$), L-stability damping of stiff $10^6\text{ s}^{-1}$ modes
  without trapezoidal oscillation, and capacitor charge and inductor flux
  conservation.
- **AC small-signal sweep**: pure-`double` parity (`rel_l2 < 1e-5`), exact
  series/parallel RLC resonant frequency $f_0 = 1/(2\pi\sqrt{LC})$ and Q-factor
  peak, 4th-order Butterworth LC ladder $|H(j\omega)|^2 = (1 +
  (\omega/\omega_c)^8)^{-1}$ to `< 1e-5`, and Tellegen's complex power theorem
  $\mathbf{V}^H\mathbf{I} = \mathbf{V}^H(\mathbf{G} + j\omega\mathbf{C})
  \mathbf{V}$.
- **2D PDN IR-drop and switching noise**: pure-`double` parity
  (`rel_l2 < 1e-5`), discrete KCL residual `< 1e-5`, discrete maximum
  principle $\min V_{\text{tap}} \le V_{i,j} \le \max V_{\text{tap}}$, and
  global power conservation
  $\sum g_{\text{tap}}(V_{\text{tap}} - V)V_{\text{tap}} =
  \sum g_{\text{tap}}(V_{\text{tap}} - V)^2 + \sum g_e(\Delta V_e)^2 +
  \sum V I_{\text{load}}$.

`circuit_hw` (label `hw`) verifies GPU, HETERO, and AUTO parity with the CPU
across all MNA kernel tiers ($N_{\text{mna}} \in \{4, 16, 17, 24, 32, 33,
48\}$), strict `MTLStorageModePrivate` acceptance/rejection per mode,
full-range `[1e-35f, 2e38f]` summaries and `info` finiteness parity,
cross-split `BM_ERR_NONFINITE > BM_ERR_RANGE` priority, single-CB 5-op
`_encode` chaining at byte offset 4 with `0xA5` guard canaries, extreme
`0.01/0.50/0.99` HETERO splits with 66-call recalibration, and 4-caller
shared-handle concurrency under ThreadSanitizer.

## Measuring

```
./build/bm vs circuit.hetero.device_eval.f32 circuit.hetero.dc_solve.f32 \
  gpu.circuit.dc_solve.f32 gpu.circuit.transient.f32 \
  circuit.hetero.ac_sweep.f32 gpu.circuit.pdn_solve.f32
```

Every case validates both sides against independent pure-`double` references
and physics invariants (KCL residual, Tellegen complex power, PDN maximum
principle, and global power balance) before timing. Baselines race Apple
`MPSGraph` (`exL1/exL0/L1/L0` with `MTLSharedEvent` spin-wait), Accelerate
`$NEWLAPACK` `sgesv_`/`cgesv_`, Accelerate `SparseSolve` diagonal-preconditioned
CG, 10-core GCD with Accelerate `vForce`/`vDSP`, and zero-malloc 10-core GCD.

### Results on an M4 Pro

Measured on an Apple M4 Pro (10 performance + 4 efficiency cores, 20-core G16
GPU, 24 GiB LPDDR5X, `229 GB/s` CPU / `247 GB/s` GPU streaming references)
with `--reps 7`, hot, at load average 4.68–5.73. Speed-up
is the fastest passing Apple baseline time over ours. Every row passes
verification on both sides (24/24 wins).

| Case | Size | Apple baseline | Apple ms | Ours ms | Speed-up |
| --- | --- | --- | ---: | ---: | ---: |
| `circuit.hetero.device_eval.f32` | `262144` | `10c.gcd+vforce` | 0.285 | 0.257 | 1.11x |
| `circuit.hetero.device_eval.f32` | `1048576` | `10c.gcd+vforce` | 1.165 | 0.625 | 1.86x |
| `circuit.hetero.device_eval.f32` | `4194304` | `10c.gcd+vforce` | 4.469 | 1.962 | 2.28x |
| `circuit.hetero.device_eval.f32` | `8388608` | `10c.gcd+vforce` | 8.841 | 3.279 | 2.70x |
| `circuit.hetero.dc_solve.f32` | `4096x16` | `10c.gcd` | 4.582 | 2.443 | 1.88x |
| `circuit.hetero.dc_solve.f32` | `8192x24` | `10c.gcd` | 17.565 | 6.377 | 2.75x |
| `circuit.hetero.dc_solve.f32` | `16384x16` | `10c.gcd` | 18.408 | 7.250 | 2.54x |
| `circuit.hetero.dc_solve.f32` | `8192x32` | `10c.gcd` | 27.043 | 9.039 | 2.99x |
| `gpu.circuit.dc_solve.f32` | `4096x16` | `10c.gcd` | 4.628 | 2.776 | 1.67x |
| `gpu.circuit.dc_solve.f32` | `8192x24` | `10c.gcd` | 17.200 | 8.422 | 2.04x |
| `gpu.circuit.dc_solve.f32` | `16384x16` | `10c.gcd` | 18.209 | 10.285 | 1.77x |
| `gpu.circuit.dc_solve.f32` | `8192x32` | `10c.gcd` | 31.288 | 11.461 | 2.73x |
| `gpu.circuit.transient.f32` | `2048x16x32` | `10c.gcd` | 18.205 | 11.706 | 1.56x |
| `gpu.circuit.transient.f32` | `4096x16x32` | `10c.gcd` | 35.634 | 22.373 | 1.59x |
| `gpu.circuit.transient.f32` | `4096x24x24` | `10c.gcd` | 55.484 | 30.149 | 1.84x |
| `gpu.circuit.transient.f32` | `2048x32x24` | `10c.gcd` | 45.855 | 33.973 | 1.35x |
| `circuit.hetero.ac_sweep.f32` | `256x128x16` | `10c.gcd` | 3.449 | 1.486 | 2.32x |
| `circuit.hetero.ac_sweep.f32` | `512x128x24` | `10c.gcd` | 18.432 | 8.731 | 2.11x |
| `circuit.hetero.ac_sweep.f32` | `256x256x24` | `10c.gcd` | 18.800 | 9.020 | 2.08x |
| `circuit.hetero.ac_sweep.f32` | `256x128x32` | `10c.gcd` | 19.408 | 7.737 | 2.51x |
| `gpu.circuit.pdn_solve.f32` | `256x256x120` | `mpsg.exL0.ev` | 4.744 | 3.337 | 1.42x |
| `gpu.circuit.pdn_solve.f32` | `512x512x120` | `mpsg.L0.ev` | 14.252 | 6.002 | 2.37x |
| `gpu.circuit.pdn_solve.f32` | `768x768x120` | `mpsg.L1.ev` | 32.825 | 11.369 | 2.89x |
| `gpu.circuit.pdn_solve.f32` | `1024x1024x120` | `10c.gcd+vdsp` | 39.055 | 22.559 | 1.73x |

At `8388608` devices, `circuit.hetero.device_eval.f32` sustains `214.9 GB/s`
(`93.8%` of the `229 GB/s` streaming reference) and runs `11.4x` faster than
`MPSGraph`. On `1024x1024x120` PDN IR-drop, `gpu.circuit.pdn_solve.f32` runs
`44.9x` faster than Accelerate `SparseSolve` CG (`1,013 ms`), `2.88x` faster
than `MPSGraph` (`64.95 ms`), and `1.73x` faster than 10-core GCD+`vDSP`.

Cold-cache flagship runs (`--cold --reps 3`, 6/6 wins):

| Case | Size | Apple baseline | Cold Apple ms | Cold Ours ms | Cold speed-up |
| --- | --- | --- | ---: | ---: | ---: |
| `circuit.hetero.device_eval.f32` | `4194304` | `10c.gcd+vforce` | 4.389 | 2.149 | 2.04x |
| `circuit.hetero.dc_solve.f32` | `8192x24` | `10c.gcd` | 17.077 | 6.446 | 2.65x |
| `gpu.circuit.dc_solve.f32` | `8192x32` | `10c.gcd` | 27.813 | 11.465 | 2.43x |
| `gpu.circuit.transient.f32` | `4096x24x24` | `10c.gcd` | 55.299 | 30.169 | 1.83x |
| `circuit.hetero.ac_sweep.f32` | `512x128x24` | `10c.gcd` | 18.262 | 8.719 | 2.09x |
| `gpu.circuit.pdn_solve.f32` | `1024x1024x120` | `10c.gcd+vdsp` | 43.525 | 22.464 | 1.94x |

### Off-Table Survey (`seed=150`)

A deterministic `seed=150` draw of 20 non-default shapes (including odd MNA
dimensions `20, 21, 25, 27` and non-square PDN grids) ran as
`bm vs --reps 3 <case> --size <size>`. Every shape wins (20/20):

| Case | Size | Apple baseline | Apple ms | Ours ms | Speed-up |
| --- | --- | --- | ---: | ---: | ---: |
| `circuit.hetero.device_eval.f32` | `7421952` | `10c.gcd+vforce` | 7.807 | 3.029 | 2.58x |
| `circuit.hetero.device_eval.f32` | `3249152` | `10c.gcd+vforce` | 3.477 | 1.683 | 2.07x |
| `circuit.hetero.device_eval.f32` | `3858432` | `10c.gcd+vforce` | 4.109 | 1.963 | 2.09x |
| `circuit.hetero.device_eval.f32` | `2087936` | `10c.gcd+vforce` | 2.735 | 1.128 | 2.43x |
| `circuit.hetero.dc_solve.f32` | `6784x21` | `10c.gcd` | 12.208 | 4.612 | 2.65x |
| `circuit.hetero.dc_solve.f32` | `10880x16` | `10c.gcd` | 11.938 | 4.720 | 2.53x |
| `circuit.hetero.dc_solve.f32` | `5632x25` | `10c.gcd` | 14.298 | 5.270 | 2.71x |
| `circuit.hetero.dc_solve.f32` | `4480x21` | `10c.gcd` | 8.058 | 3.188 | 2.53x |
| `gpu.circuit.dc_solve.f32` | `8448x21` | `10c.gcd` | 14.368 | 8.216 | 1.75x |
| `gpu.circuit.dc_solve.f32` | `10240x24` | `10c.gcd` | 21.566 | 10.477 | 2.06x |
| `gpu.circuit.dc_solve.f32` | `3840x16` | `10c.gcd` | 4.305 | 2.588 | 1.66x |
| `gpu.circuit.transient.f32` | `2048x27x27` | `10c.gcd` | 42.496 | 35.054 | 1.21x |
| `gpu.circuit.transient.f32` | `1792x21x31` | `10c.gcd` | 25.428 | 16.578 | 1.53x |
| `gpu.circuit.transient.f32` | `2944x16x16` | `10c.gcd` | 12.938 | 8.233 | 1.57x |
| `circuit.hetero.ac_sweep.f32` | `192x112x16` | `10c.gcd` | 2.153 | 1.241 | 1.73x |
| `circuit.hetero.ac_sweep.f32` | `480x144x20` | `10c.gcd` | 12.969 | 6.693 | 1.94x |
| `circuit.hetero.ac_sweep.f32` | `480x256x27` | `10c.gcd` | 48.570 | 19.992 | 2.43x |
| `gpu.circuit.pdn_solve.f32` | `768x864x120` | `mpsg.L0.ev` | 39.062 | 12.643 | 3.09x |
| `gpu.circuit.pdn_solve.f32` | `896x864x120` | `mpsg.L1.ev` | 48.112 | 14.898 | 3.23x |
| `gpu.circuit.pdn_solve.f32` | `896x320x120` | `mpsg.L1.ev` | 15.468 | 6.390 | 2.42x |

### 30-Second Thermal Holds

Five holds ran one flagship shape back to back for 30 s, binned into six 5 s
windows (`Last/first 5 s` is the rate in window 6 divided by window 1):

| Hold | Size | Calls | Mean rate | Last/first 5 s | p50 ms | p95 ms | Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HETERO `device_eval` | `4194304` | 17,815 | 2.491 Gdev/s | 1.013 | 1.64 | 2.03 | 0 |
| HETERO `dc_solve` | `8192x24` | 4,734 | 1.292 Mckt/s | 1.000 | 6.31 | 6.48 | 0 |
| GPU `transient` | `4096x16x32` | 1,343 | 5.868 Mstep/s | 0.996 | 22.34 | 22.41 | 0 |
| HETERO `ac_sweep` | `512x128x24` | 3,348 | 7.313 Mpt/s | 0.970 | 8.95 | 9.27 | 0 |
| GPU `pdn_solve` | `1024x1024x120` | 1,293 | 45.176 Mnode/s | 1.005 | 23.11 | 23.81 | 0 |

All five holds sustain flat throughput (`0.970`–`1.013` last/first ratio) with
zero errors across 28,533 total calls.
