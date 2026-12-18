# Particle-in-Cell Plasma Engine (`plasma`)

`include/baremetal/plasma.h` provides a 3D electromagnetic and
electrostatic particle-in-cell (PIC) engine on a staggered Yee grid:
cloud-in-cell (CIC) and triangular-shaped-cloud (TSC) field gathers,
relativistic Boris and Vay pushers, CIC/TSC charge deposition with the
charge-conserving Esirkepov current, electromagnetic and electrostatic
steps that run many substeps inside one command buffer, and Takizuka-Abe
binary Coulomb collisions. Each operation runs on the CPU, on the GPU, or
split across both at once (`BM_PLASMA_HETERO`). Under it there are
10-thread NEON loops and Metal kernels compiled at runtime under
`MTLMathModeSafe`. `libbaremetal.dylib` links no Apple compute framework.

Machine for every number below: Apple M4 Pro (`Mac16,7`), 10 performance
and 4 efficiency cores, 20-core G16 GPU, 24 GiB LPDDR5X. The streaming
references are 229 GB/s for the CPU (`bm mem`, 10 threads) and 247 GB/s for
the GPU.

## 1. API

### Data

Particle arrays are dense row-major float32 `[n, 3]`: the position `x` and
the proper velocity `u = gamma v`, `gamma = sqrt(1 + |u|^2 / c^2)` (`c = 0`
is classical: `gamma = 1`, `u = v`). The grid has `nx * ny * nz` cells of
`dx * dy * dz`; cell `(i, j, k)` has index `(k ny + j) nx + i`, and a vector
field is three such arrays back to back (`[3, cells]`). The domain is
`[0, nx dx] x [0, ny dy] x [0, nz dz]`, walls included. Yee staggering, in
cells:

| Quantity | Location |
|---|---|
| `rho`, `phi` | `(i, j, k)` |
| `Ex`, `Jx` | `(i + 1/2, j, k)` |
| `Ey`, `Jy` | `(i, j + 1/2, k)` |
| `Ez`, `Jz` | `(i, j, k + 1/2)` |
| `Bx` | `(i, j + 1/2, k + 1/2)` |
| `By` | `(i + 1/2, j, k + 1/2)` |
| `Bz` | `(i + 1/2, j + 1/2, k)` |

`BM_PLASMA_PERIODIC` wraps grid indices and positions. `BM_PLASMA_REFLECT`
clamps grid indices (a zero-gradient field) and mirrors a particle that
leaves the domain, flipping its normal proper velocity. Deposition and the
two steps are periodic only.

### Operations

| Operation | What it computes | CPU / GPU entry points |
|---|---|---|
| Gather | `E` and `B` at each particle from the staggered grid, 8 points (CIC) or 27 (TSC) per component | `bm_cpu_plasma_gather_fields_f32`, `bm_gpu_plasma_gather_fields_f32[_encode]` |
| Push | `(x^n, u^(n-1/2)) -> (x^(n+1), u^(n+1/2))` by Boris or Vay, then the boundary; with `BM_PLASMA_PUSH_GATHER` the fields are the Yee grids and the push gathers them, otherwise they are per-particle `[n, 3]`; exact in place allowed | `*_boris_push_f32` |
| Deposit | `rho = q / dV sum S(x_new)` and the Esirkepov current of `x_old -> x_new` (either optional) | `*_deposit_f32` |
| EM step | `n_substeps` x (gather + push, saving `x^n`; Esirkepov `J^(n+1/2)`; `B` half step; `E` update; `B` half step) | `*_em_pic_step_f32` |
| ES step | `n_substeps` x (`rho`; FFT Poisson solve; `E = -grad_h phi`; gather of `E` and a uniform `b_ext`, push) | `*_es_pic_step_f32` |
| Collide | Takizuka-Abe pairs within each cell; particles sorted by cell; `u -> u_out`, exact in place allowed | `*_coulomb_collide_f32` |

Caps: `n <= 2^26` particles, grid sides in `[4, 1024]` with at most `2^27`
cells, `1..4096` substeps, electrostatic grid sides powers of two up to 512.
Every value must be finite (`BM_ERR_NONFINITE`), particle values at most
`1e18` in magnitude and every position inside the domain (`BM_ERR_RANGE`).
`BM_ERR_NONFINITE` takes priority over `BM_ERR_RANGE` on every path. The
Esirkepov current allows a move of less than one cell per axis (minimum
image, `BM_ERR_RANGE` otherwise). The EM step needs `c > 0` and
`c dt sqrt(1/dx^2 + 1/dy^2 + 1/dz^2) < 1`. Collisions need particles in
non-decreasing cell order (`BM_ERR_RANGE`) and `coulomb_log` 0 (Debye
logarithm per cell) or in `[2, 1e3]`.

The synchronous calls fill an optional `bm_plasma_info`: GPU and CPU item
counts, `max |u|`, `max |E|` and `max |B|`, the kinetic energy
`sum m |u|^2 / (gamma + 1)`, the field energy
`(eps0 / 2) sum (|E|^2 + c^2 |B|^2) dV`, and the GPU time.

### Modes and buffers

`bm_gpu_plasma_create(device, queue, mode, ...)` takes `BM_PLASMA_AUTO`,
`BM_PLASMA_GPU`, `BM_PLASMA_CPU` or `BM_PLASMA_HETERO`. The synchronous
calls take bridged `id<MTLBuffer>`s. CPU and HETERO reject a private buffer
in any active slot with `BM_ERR_ARG`; GPU and AUTO run private buffers on
the GPU at every shape, and AUTO runs shared buffers below 32768 particles
on the CPU. The `_encode` calls add the caller's command buffer, 4-byte
aligned byte offsets per buffer, and an optional 24-byte summary
`[particles, non-finite outputs seen, max |u| bits, status (0 ok,
1 non-finite, 2 range), max |E| bits, max |B| bits]`. They check every
bound, every pairwise overlap among outputs and between outputs and inputs,
and every pipeline's threadgroup limit before any encoder opens. Scratch
comes from a per-slot pool, each slot fenced by its own `MTLSharedEvent`,
so there are no completion handlers. Nothing past `offset + bytes` of an
output is written; the header lists the exact byte count per call.

The electrostatic step's FFTs borrow the engine's own 3D FFT
(`bm_gpu_grid3d`), whose scratch stays with the command buffer until it
completes, so `bm_gpu_plasma_es_pic_step_f32_encode` needs a command buffer
that retains its references and returns `BM_ERR_MEMORY` when its substeps
would hold more than 2 GiB of FFT scratch; the synchronous call splits such
a run into several command buffers.

## 2. How it runs

### CPU (`src/cpu_plasma.c`)

- The pushers run four particles per NEON vector (`vld3q` splits `x`, `y`,
  `z`); `gamma` and `|t|` are computed overflow-proof. The gather and the
  deposition run one particle at a time on each thread.
- Deposition bins particles by the wrapped z of their stencil base. Strips
  of whole z-planes run in two phases (even strips, then odd), each strip at
  least as wide as the stencil, so no two threads of a phase write the same
  plane: no atomics, and a fixed summation order.
- The Yee updates and the Poisson multiply run over z-slabs. The
  electrostatic step uses the CPU 3D FFT (`bm_cpu_grid3d_fft_r2c`/`c2r`).
- Collisions split the particles into ranges; each thread handles the
  cells wholly inside its range, then the cells that cross a boundary run
  afterwards. A cell's pairs run four per vector: Philox, `ln`, `sin`,
  `cos` and `sqrt` are evaluated four-wide (Cephes polynomials, `ln` within
  2 ulp, `sin` and `cos` within 1.1e-7), and the rank map steps by `a`
  from one rank to the next instead of dividing.

### GPU (`src/gpu_plasma.m`)

Seventeen kernels: `pl_gather`, `pl_push` (one thread per particle), the
deposition pipeline `pl_dep_count`, `pl_scan`, `pl_scatter`,
`pl_dep_brick`, the field kernels `pl_yee_b`, `pl_yee_e`, `pl_pois`,
`pl_grad`, the collision kernels `pl_col_head` and `pl_col_cell`, and
`pl_zero_u32`, `pl_finite`, `pl_ke`, `pl_fe`, `pl_finalize` for clears,
non-finite scans, diagnostics and the summary. The gather and the
deposition are templated on the stencil width (2 points for CIC, 3 for
TSC), so every stencil loop unrolls into registers with no dynamic
indexing.

Deposition bins particles into bricks of `4 x 4 x 4` cells by stencil base
(count, prefix scan, scatter of indices; the scan writes the indirect
dispatch arguments). A threadgroup takes a chunk of one brick, adds its
particles' stencils into a `7 x 7 x 7`-cell tile of `rho` and `J` in
threadgroup memory, and then adds each nonzero tile cell to the grid with
one atomic per component. Particles stay where the caller put them; only
the index list is sorted.

The EM step encodes every substep into one command buffer: push (saving the
old positions), the deposition pipeline, then the three Yee updates. The ES
step encodes the deposition, the 3D FFT, the Poisson multiply, the inverse
FFT, the gradient and the push per substep, also in one command buffer. A
collision call first lists the first particle of every cell, then runs one
simdgroup per cell: its 32 threads find the cell's end with a ballot, copy
and check its velocities, reduce the Debye logarithm with `simd_sum` and
`simd_max`, and share its pairs (thread 0 takes an odd cell's triplet). The
diagnostics reduce per threadgroup to (max, sum
scaled by that max) pairs that the host adds in double, so no partial sum
overflows.

### Whole machine (`BM_PLASMA_HETERO`)

The gather, the push and the collisions split by particle at multiples of
32 particles (384 bytes of `[n, 3]` floats, three 128-byte lines), so GPU
and CPU outputs never share a cache line. The GPU takes the low range and
the CPU the high one. For collisions the one cell that crosses the split
runs on the CPU after both finish. Deposition and the steps run on the GPU
in one command buffer under HETERO.

The plan adapts per operation and shape. Calls run in windows of 64. In
each window the first 4 calls run the split (the first waits for GPU
timestamps and refits the GPU and CPU rates and the GPU's launch cost), the
next 8 run the GPU alone, the next 4 run the CPU alone when its last time
or its rate puts it within reach of the faster of the other two, and the
rest take the plan with the lowest call time. Only the second half of each
probe is timed, so the GPU has raised its clock before it is judged, and a
plan's call time is the fastest of its last 4 timed calls: a GPU waking
from idle slows a call or two, not the plan, while a slowdown that lasts 4
calls counts. The fitted GPU share is
`(W / R_cpu - t_launch) / (W (1 / R_gpu + 1 / R_cpu))`, clamped to
`[0.05, 0.97]`; a share at or below zero runs the CPU alone.
`bm_gpu_plasma_set_split` fixes the share instead.

## 3. Mathematics

### Shapes

At grid coordinate `s` (position over cell size, minus 1/2 on a staggered
axis), CIC puts `1 - f`, `f` on nodes `b`, `b + 1` with `b = floor(s)`,
`f = s - b`; TSC puts `(1/2 - f)^2 / 2`, `3/4 - f^2`, `(1/2 + f)^2 / 2` on
nodes `r - 1`, `r`, `r + 1` with `r = floor(s + 1/2)`, `f = s - r`. 3D
weights are products. Both partitions of unity reproduce linear fields
exactly, so a constant or linear field gathers to its value at the
particle.

### Pushers

With `h = q dt / m`, Boris takes `u- = u + h E / 2`,
`t = h B / (2 gamma(u-))`, `s = 2 t / (1 + |t|^2)`,
`u+ = u- + (u- + u- x t) x s`, `u' = u+ + h E / 2`. The rotation keeps
`|u|` exactly in a pure magnetic field. Vay takes
`w = u + h (E + (u / gamma) x B / 2)`, `tau = h B / 2`, solves
`gamma'^2 = (sigma + sqrt(sigma^2 + 4 (|tau|^2 + (w . tau)^2 / c^2))) / 2`
with `sigma = gamma(w)^2 - |tau|^2`, and sets
`u' = (w + (w . t) t + w x t) / (1 + |t|^2)` with `t = tau / gamma'`; a
particle in crossed fields with `E + v x B = 0` keeps a straight line at
any speed. Both engines evaluate the last step as
`u' = w + (w + w x t) x t / (1 + |t|^2)`, the same vector, so the change
to `w` is `O(t)` and a pure-B rotation holds `|u|` to a few ulps. Both
pushers end with `x' = x + dt u' / gamma(u')`.

### Charge conservation

The Esirkepov current puts both shapes of a move on a common base per axis
(`ext = 3` nodes for CIC, 4 for TSC), `dS = Snew - Sold`, and
`Jx(i + 1/2) = -q / (dy dz dt) sum_(i' <= i) dSx(i') A_yz(j, k)` with
`A_yz = Sold_y Sold_z + (dSy Sold_z + Sold_y dSz) / 2 + dSy dSz / 3`
(and cyclically). The backward difference of the prefix sum returns
`dSx(i) A_yz(j, k)`, and the three `A` terms sum, over the axes, to
`Snew_x Snew_y Snew_z - Sold_x Sold_y Sold_z`, so
`(rho1 - rho0) / dt + div_h J = 0` at every node, to rounding.

### Maxwell

The Yee curls satisfy `div_h curl_h = 0`, so `div_h B` never changes, and
`d/dt (div_h E - rho / eps0) = -(div_h J + d rho / dt) / eps0 = 0` with the
Esirkepov current, so Gauss's law keeps its initial residual for every
substep.

### Poisson

`E = -grad_h phi` with forward differences and `div_h` with backward
differences compose to the 7-point Laplacian, whose Fourier eigenvalues are
`-sum_a (2 sin(pi k_a / n_a) / d_a)^2`. Dividing `rho_hat / eps0` by them
(zero at `k = 0`, the neutralizing background) gives
`div_h E = (rho - mean(rho)) / eps0` exactly.

### Collisions

Within a cell of `N` particles the ranks `(a i + b) mod N` (`a` coprime to
`N`, `a` and `b` from Philox-4x32-10 keyed by the seed and countered by
`(cell, step)`) pair as `2r, 2r + 1`; an odd `N >= 3` first collides ranks
0-1, 1-2 and 2-0 at half weight. A pair with relative velocity `g` rotates
`g` by `theta` with `tan(theta / 2) = delta`, `delta` normal with variance
`q^4 n_c lnL dt / (2 pi eps0^2 m^2 |g|^3)` (capped at `1e30`), and `phi`
uniform; each member takes half of `g' - g` with opposite signs, so the
pair's momentum and energy are conserved exactly in exact arithmetic. The
Debye logarithm is `lnL = c0 + 1.5 ln <|u - <u>|^2> - 0.5 ln N`, floored at
2, the closed form of `ln(lambda_D / b0)`.

## 4. Tests (`tests/test_plasma.m`)

`test_plasma` runs the CPU checks; `test_plasma hw` (the `plasma_hw` test,
label `hw`) runs the GPU and whole-machine checks and exits 77 without a
Metal device. Every reference is plain `double` code in the test file,
written from the formulas in section 3 and sharing no code with the engines.

CPU (`test_plasma`):

| Check | What it proves | Bound |
|---|---|---|
| validators, guards | every null, zero, non-finite, out-of-range and aliasing argument returns its error code before any write | exact codes |
| gather parity | CIC and TSC fields at random positions, both boundaries, against the `double` gather; `max_e`, `max_b` | rel L2 < 1e-5 |
| gather reproduction | constant fields come back exactly, linear fields come back linear, the weights sum to 1 | < 1e-6, < 2e-6, < 1e-15 |
| push parity | Boris and Vay, relativistic and not, fused and pre-gathered, against the `double` pushers | rel L2 < 1e-5 |
| pure-B energy | `\|u\|` drift per step and over 1000 steps in a uniform B | < 1e-6, < 1e-5 |
| Larmor orbit | measured radius and gyrofrequency against `m u / (q B)` and the Boris phase error | < 2e-4, < 2e-5 |
| E x B drift | Vay holds the drift `E x B / B^2` every step, Boris on average | < 1e-5, < 2e-3 |
| deposit parity, continuity | rho and Esirkepov J against `double`, total charge, and `(rho_new - rho_old) / dt + div J` at every node, on one thread and on all cores | rel L2 < 1e-4, < 1e-5 |
| EM step parity | x, u, E, B, J and both energies after several substeps | rel L2 < 1e-4 |
| Gauss and div B | `div E - rho / eps0` stays at its initial value and `div B` at 0 over many steps | < 1e-5, < 1e-6 |
| Langmuir | a cold plasma oscillates at the leapfrog-corrected `omega_p` in 1D and 3D | < 2% |
| ES step parity | x, u, rho, phi and E after several substeps | rel L2 < 1e-4 |
| ES neutrality | mean phi is 0, net force is 0, `max_b` reports `b_ext` | < 1e-6, < 1e-5 |
| ES cold and two-stream | cold oscillation frequency; two-stream field energy grows more than 100x; total energy bounded | < 2%, < 5% |
| collide parity, conservation | Takizuka-Abe with fixed and Debye `lnL`, odd cells, against `double`; momentum and energy of every cell | rel L2 < 1e-5, < 1e-6 |
| collide relaxation | a bi-Maxwellian relaxes to `T_par = T_perp` while the mean temperature holds | < 5%, < 1e-5 |
| 4 threads | four callers share the CPU engine under TSan | no race |

GPU and whole machine (`test_plasma hw`):

| Check | What it proves |
|---|---|
| create and guards | bad modes and splits, every encode guard, crossed in-place push, the ES encode refusing 64 substeps of a 256^3 grid with `BM_ERR_MEMORY`, CPU and HETERO refusing a private buffer in every slot of every op |
| GPU parity | all six ops (n = 20011, 24 per cell) against the CPU engine and the `double` references, GPU continuity, Gauss and div B over 10 EM steps |
| summary codes | clean, NaN, out-of-range and both, for every encode and synchronous call |
| private matrix | GPU and AUTO modes with private buffers at n = 1 and 4099 |
| HETERO splits | 0.01 and 0.99 splits, an in-place split collide, 66 adaptive calls that must split at calls 0 and 64 for gather and collide, HETERO deposition on the GPU alone |
| one command buffer | six encoders in one command buffer at offset 4 with `0xA5` canaries before and after every output; a gather, pre-gathered push and deposit chain matches the synchronous calls |
| 4 callers | four threads share one engine in HETERO and GPU modes under TSan |

## 5. CPU, GPU and HETERO

Each operation at its largest `bm vs` shape, called back to back through
the synchronous API in each mode: 3 warm-up calls (70 under HETERO, so its
plan settles), then the median of 31 calls (7 on the CPU). The plan column
is what the last HETERO call ran. Load average 1.7 to 3.5 during this run.

| Workload | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | GPU / HETERO | CPU / HETERO | HETERO plan (GPU : CPU items) | HETERO GB/s | HETERO throughput |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| gather (TSC) | `8388608` | 94.387 | 28.462 | 28.435 | 1.001x | 3.319x | GPU alone 8388608 : 0 | 10.8 | 295 M particles/s |
| Boris push (fused CIC gather) | `8388608` | 49.099 | 11.006 | 10.997 | 1.001x | 4.465x | GPU alone 8388608 : 0 | 37.2 | 763 M particles/s |
| deposit (rho + Esirkepov J) | `8388608` | 189.594 | 14.386 | 14.375 | 1.001x | 13.190x | GPU alone 8388608 : 0 | 14.2 | 584 M particles/s |
| EM-PIC step | `8388608x2` | 469.696 | 46.937 | 47.031 | 0.998x | 9.987x | GPU alone 8388608 : 0 | 27.4 | 357 M particle-substeps/s |
| ES-PIC step | `8388608x2` | 146.539 | 19.043 | 19.054 | 0.999x | 7.691x | GPU alone 8388608 : 0 | 74.8 | 880 M particle-substeps/s |
| Takizuka-Abe collide | `8388608` | 6.664 | 3.398 | 2.916 | 1.165x | 2.285x | split 4811904 : 3576704 | 103.6 | 2877 M particles/s |

HETERO runs the GPU alone for five of the six operations, within 0.2% of
the GPU engine, and splits the collisions 4811904 : 3576704, 1.17x faster
than the GPU alone. On the other five the GPU engine is 3.3 to 13.2x
faster than the 10-core CPU engine. The CPU alone pays at small shapes:
collisions at 262144 particles run on the CPU alone (section 6).

## 6. `bm vs` head to head

Six cases at four sizes each, `bm vs <case> --cold`. Hot samples follow
the default policy: each turn warms one side until three 1 ms windows agree
within 2%, then times at least 30 samples and 200 ms of ours, and the sides
alternate turns. Cold samples are 200 single calls per side, each after
100 us asleep, once our pool's threads have stopped spinning. The base is
the fastest passing of MPSGraph (L1, L0, and executable L1 and L0, each
waited on a shared event), a 10-thread GCD loop that never allocates in a
timed call, that loop with a vDSP 3D FFT for the electrostatic step, and
that loop with vForce transcendentals for collisions. MPSGraph is skipped
where its measured footprint would pass the 6 GiB cap, which is every case
from 4194304 particles up; collisions have no MPSGraph form. Both sides are
checked against a pure-double reference on 100% of their outputs, at 32
particles per cell from seed 139.

The verifier itself is checked: `bm vs <case> --quick --corrupt ours` and
`--corrupt base` write a NaN into the first output of that side before its
check. All 12 runs (6 cases, 2 sides) fail the check, name the side, and
exit 1.

### `plasma.hetero.gather_fields.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M particles/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144` | `10c.gcd` | 1.434 | 0.587 | **2.44x** | 1.445 | 0.487 | 2.97x | `mpsg.exl1.ev` 8.004 | 16.4 | 446 | pass | 5.24 |
| `1048576` | `10c.gcd` | 7.400 | 3.238 | **2.29x** | 7.361 | 2.913 | 2.53x | `mpsg.exl1.ev` 34.340 | 11.9 | 324 | pass | 5.14 |
| `4194304` | `10c.gcd` | 34.571 | 13.893 | **2.49x** | 34.363 | 12.188 | 2.82x | skipped (memory) | 11.1 | 302 | pass | 5.53 |
| `8388608` | `10c.gcd` | 72.993 | 28.440 | **2.57x** | 73.356 | 28.430 | 2.58x | skipped (memory) | 10.8 | 295 | pass | 5.80 |

Errors against double at `8388608`:

- base: `e_p rel=7.9e-08 max=1.8e-08 b_p rel=7.9e-08 max=3.9e-08 vs f64 (all 50331648)`
- ours: `e_p rel=7.7e-08 max=1.8e-08 b_p rel=7.7e-08 max=3.9e-08 vs f64 (all 50331648)`

### `plasma.hetero.boris_push.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M particles/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144` | `10c.gcd` | 1.026 | 0.459 | **2.23x** | 1.027 | 0.284 | 3.62x | `mpsg.l0.ev` 3.281 | 27.8 | 571 | pass | 6.54 |
| `1048576` | `10c.gcd` | 4.644 | 1.295 | **3.59x** | 4.634 | 1.464 | 3.16x | `mpsg.exl0.ev` 13.830 | 39.5 | 810 | pass | 6.89 |
| `4194304` | `10c.gcd` | 20.595 | 5.325 | **3.87x** | 20.468 | 5.335 | 3.84x | skipped (memory) | 38.4 | 788 | pass | 7.22 |
| `8388608` | `10c.gcd` | 42.375 | 10.990 | **3.86x** | 42.021 | 10.988 | 3.82x | skipped (memory) | 37.2 | 763 | pass | 7.01 |

Errors against double at `8388608`:

- base: `x rel=2.3e-08 max=3.8e-06 u rel=5.4e-08 max=7.4e-08 vs f64 (all 50331648)`
- ours: `x rel=2.3e-08 max=3.8e-06 u rel=5.4e-08 max=7.4e-08 vs f64 (all 50331648)`

### `gpu.plasma.deposit_esirkepov.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M particles/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144` | `10c.gcd` | 2.059 | 0.520 | **3.96x** | 1.929 | 0.519 | 3.71x | `mpsg.l0.ev` 3.795 | 12.3 | 504 | pass | 4.87 |
| `1048576` | `10c.gcd` | 5.957 | 1.644 | **3.62x** | 5.935 | 1.659 | 3.58x | `mpsg.l1.ev` 17.860 | 15.6 | 638 | pass | 4.56 |
| `4194304` | `10c.gcd` | 43.299 | 6.424 | **6.74x** | 41.962 | 6.435 | 6.52x | skipped (memory) | 15.9 | 653 | pass | 4.27 |
| `8388608` | `10c.gcd` | 217.105 | 12.979 | **16.73x** | 217.200 | 12.981 | 16.73x | skipped (memory) | 15.8 | 646 | pass | 4.88 |

Errors against double at `8388608`:

- base: `j rel=1.1e-07 max=3.2e-08 vs f64 (all 786432)`
- ours: `j rel=1.3e-07 max=4.0e-08 vs f64 (all 786432)`

### `gpu.plasma.em_pic_step.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M particle-substeps/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144x4` | `10c.gcd` | 14.168 | 2.453 | **5.78x** | 13.938 | 2.468 | 5.65x | `mpsg.exl1.ev` 29.300 | 32.9 | 428 | pass | 3.97 |
| `1048576x4` | `10c.gcd` | 43.881 | 10.908 | **4.02x** | 43.372 | 10.904 | 3.98x | `mpsg.l0.ev` 136.500 | 29.6 | 385 | pass | 3.47 |
| `4194304x4` | `10c.gcd` | 246.515 | 45.081 | **5.47x** | 244.822 | 45.094 | 5.43x | skipped (memory) | 28.6 | 372 | pass | 3.46 |
| `8388608x2` | `10c.gcd` | 511.729 | 46.954 | **10.90x** | 509.282 | 46.929 | 10.85x | skipped (memory) | 27.5 | 357 | pass | 8.45 |

Errors against double at `8388608x2`:

- base: `x rel=3.2e-08 max=5.6e-06 u rel=4.1e-07 max=1.8e-07 e rel=1.3e-05 max=5.5e-07 b rel=8.7e-06 max=3.1e-07 j rel=3.5e-05 max=8.6e-07 vs f64 (all 52690944)`
- ours: `x rel=3.2e-08 max=5.6e-06 u rel=4.1e-07 max=2.0e-07 e rel=1.3e-05 max=5.5e-07 b rel=8.7e-06 max=3.1e-07 j rel=3.5e-05 max=8.6e-07 vs f64 (all 52690944)`

### `gpu.plasma.es_pic_step.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M particle-substeps/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144x4` | `10c.gcd+vdsp.fft` | 6.459 | 1.038 | **6.22x** | 6.447 | 1.441 | 4.48x | `mpsg.exl1.ev` 8.644 | 85.9 | 1010 | pass | 6.91 |
| `1048576x4` | `10c.gcd+vdsp.fft` | 18.202 | 4.294 | **4.24x** | 17.607 | 4.317 | 4.08x | `mpsg.l1.ev` 38.170 | 83.0 | 977 | pass | 6.08 |
| `4194304x4` | `10c.gcd+vdsp.fft` | 64.447 | 18.533 | **3.48x** | 63.929 | 18.567 | 3.44x | skipped (memory) | 77.0 | 905 | pass | 6.32 |
| `8388608x2` | `10c.gcd+vdsp.fft` | 64.189 | 19.072 | **3.37x** | 64.712 | 19.077 | 3.39x | skipped (memory) | 74.8 | 880 | pass | 6.19 |

Errors against double at `8388608x2`:

- base: `x rel=3.2e-08 max=5.5e-06 u rel=2.5e-07 max=8.9e-08 rho rel=2.5e-07 max=9.0e-07 phi rel=6.6e-06 max=1.3e-06 e rel=2.9e-06 max=3.6e-07 vs f64 (all 51642368)`
- ours: `x rel=3.2e-08 max=5.5e-06 u rel=2.8e-07 max=9.6e-08 rho rel=2.5e-07 max=8.4e-07 phi rel=9.1e-06 max=1.5e-06 e rel=3.2e-06 max=4.1e-07 vs f64 (all 51642368)`

### `plasma.hetero.coulomb_collide.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M particles/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144` | `10c.gcd+vforce` | 0.313 | 0.209 | **1.50x** | 0.315 | 0.227 | 1.39x | n/a | 45.1 | 1252 | pass | 3.68 |
| `1048576` | `10c.gcd+vforce` | 1.182 | 0.499 | **2.37x** | 1.179 | 0.740 | 1.59x | n/a | 75.7 | 2103 | pass | 3.68 |
| `4194304` | `10c.gcd+vforce` | 4.669 | 1.509 | **3.09x** | 4.696 | 1.767 | 2.66x | n/a | 100.1 | 2780 | pass | 3.63 |
| `8388608` | `10c.gcd+vforce` | 9.309 | 3.398 | **2.74x** | 9.347 | 3.237 | 2.89x | n/a | 88.9 | 2469 | pass | 4.14 |

Errors against double at `8388608`:

- base: `u rel=1.1e-07 max=1.8e-06 vs f64 (all 25165824)`
- ours: `u rel=9.9e-08 max=1.6e-06 vs f64 (all 25165824)`

24 of 24 sizes pass. Hot: min 1.50x, median 3.61x, max 16.73x. Cold: min 1.39x, median 3.60x, max 16.73x.

Gather runs 2.3 to 3.0x faster than the base, push 2.2 to 3.9x,
deposition 3.6 to 16.7x, the EM step 4.0 to 10.9x, the ES step 3.4 to
6.2x and collisions 1.4 to 3.1x. The 16.7x deposition row leans on the
base: each of its ten threads adds into a private current grid (3 MB at
8388608 particles), and its time grows 5x from 4194304 particles to
8388608; the EM step at that size carries the same effect. Under HETERO,
collisions run on the CPU alone at 262144 particles, split at 1048576,
and split or run on the GPU alone above. The deposition, EM and ES rows
ran at load average 3.5 to 8.5, the others at 3.6 to 7.2.

## 7. 20-shape random survey (`seed = 139`)

Twenty shapes off the `bm vs` sizes, drawn by Python's
`random.Random(139)`: 4 gathers, 4 pushes, 3 depositions, 3 collisions,
3 EM steps and 3 ES steps. Particle counts are log-uniform from 65536 to
8388608 (131072 to 4194304 for the steps), with 2 to 8 substeps per step.
Each shape is one `bm vs <case> --size <shape>` under the default hot
policy, with the same baselines, cap and 100% double check as section 6.
Peak is the whole `bm` process's peak footprint from `/usr/bin/time -l`,
baseline included. Load average 1.7 to 5.3.

| Case | Shape | Base | Base (ms) | Ours (ms) | Ratio | Check | Peak (GB) |
|---|---|---|---:|---:|---:|---|---:|
| `plasma.hetero.gather_fields.f32` | `66018` | `10c.gcd` | 0.288 | 0.274 | **1.05x** | pass | 0.22 |
| `plasma.hetero.gather_fields.f32` | `1909695` | `10c.gcd` | 14.104 | 5.794 | **2.43x** | pass | 2.34 |
| `plasma.hetero.gather_fields.f32` | `895175` | `10c.gcd` | 5.753 | 1.864 | **3.09x** | pass | 1.17 |
| `plasma.hetero.gather_fields.f32` | `4946865` | `10c.gcd` | 40.556 | 16.357 | **2.48x** | pass | 0.85 |
| `plasma.hetero.boris_push.f32` | `6279264` | `10c.gcd` | 29.167 | 7.912 | **3.69x** | pass | 1.34 |
| `plasma.hetero.boris_push.f32` | `1586460` | `10c.gcd` | 6.867 | 1.913 | **3.59x** | pass | 2.44 |
| `plasma.hetero.boris_push.f32` | `2480064` | `10c.gcd` | 11.081 | 2.738 | **4.05x** | pass | 3.71 |
| `plasma.hetero.boris_push.f32` | `932152` | `10c.gcd` | 3.699 | 1.034 | **3.58x** | pass | 1.47 |
| `gpu.plasma.deposit_esirkepov.f32` | `840343` | `10c.gcd` | 5.636 | 1.318 | **4.28x** | pass | 1.10 |
| `gpu.plasma.deposit_esirkepov.f32` | `4891973` | `10c.gcd` | 48.701 | 7.503 | **6.49x** | pass | 0.69 |
| `gpu.plasma.deposit_esirkepov.f32` | `2605385` | `10c.gcd` | 16.440 | 3.979 | **4.13x** | pass | 3.10 |
| `plasma.hetero.coulomb_collide.f32` | `357754` | `10c.gcd+vforce` | 0.432 | 0.349 | **1.24x** | pass | 0.18 |
| `plasma.hetero.coulomb_collide.f32` | `5684644` | `10c.gcd+vforce` | 6.647 | 2.170 | **3.06x** | pass | 0.98 |
| `plasma.hetero.coulomb_collide.f32` | `135084` | `10c.gcd+vforce` | 0.184 | 0.149 | **1.24x** | pass | 0.15 |
| `gpu.plasma.em_pic_step.f32` | `2296965x8` | `10c.gcd` | 209.375 | 48.648 | **4.30x** | pass | 5.19 |
| `gpu.plasma.em_pic_step.f32` | `3119478x8` | `10c.gcd` | 290.151 | 65.868 | **4.41x** | pass | 0.94 |
| `gpu.plasma.em_pic_step.f32` | `289065x4` | `10c.gcd` | 15.244 | 2.675 | **5.70x** | pass | 0.89 |
| `gpu.plasma.es_pic_step.f32` | `1340135x3` | `10c.gcd+vdsp.fft` | 16.585 | 4.081 | **4.06x** | pass | 1.68 |
| `gpu.plasma.es_pic_step.f32` | `391854x2` | `10c.gcd+vdsp.fft` | 3.743 | 0.744 | **5.03x** | pass | 0.59 |
| `gpu.plasma.es_pic_step.f32` | `818138x8` | `10c.gcd+vdsp.fft` | 27.779 | 6.040 | **4.60x** | pass | 1.10 |

20 of 20 pass. Ratio: min 1.05x (`plasma.hetero.gather_fields.f32` at `66018`), median 3.87x, max 6.49x.

Gather runs 1.05 to 3.09x faster than the base, push 3.58 to 4.05x,
deposition 4.13 to 6.49x, collisions 1.24 to 3.06x, the EM step 4.30 to
5.70x and the ES step 4.06 to 5.03x. The narrowest margins are the
shortest calls: gather at 66018 particles (0.274 ms against 0.288 ms) and
collisions at 135084 and 357754 particles (0.149 and 0.349 ms), where the
fixed cost of waking threads, and of a GPU dispatch when the plan uses
one, is a large share of the call. The peak column follows the baseline
more than our engine: MPSGraph's graphs and buffers count when it runs and
are absent where the cap skips it (gather at 4946865 particles, push at
6279264, deposition at 4891973, the EM step at 3119478x8), which is why
the gather at 4946865 particles peaks at 0.85 GB and the one at 1909695 at
2.34 GB. Collisions have no MPSGraph form and peak below 1 GB. Push at
2480064 and 932152 particles and collisions at 5684644 ran twice: their
first runs met a burst of other load (base 54 to 64% slower than on the
second), and the table keeps the second runs, which lowers their ratios.

## 8. 30-second holds

Each operation back to back for 30 s at its largest `bm vs` shape, in the
mode its `bm vs` case uses, one after another in the order shown.
Retention is the early median over the late one (the share of its early
speed it keeps). Load average 1.5 to 3.4.

| Workload | Shape | Mode | Calls in 30 s | Early 5 s (ms) | Late 5 s (ms) | Median (ms) | Retention | GB/s | Throughput |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| gather (TSC) | `8388608` | HETERO | 1039 | 28.438 | 28.436 | 28.436 | 100.0% | 10.8 | 295 M particles/s |
| Boris push (fused CIC gather) | `8388608` | HETERO | 2691 | 10.986 | 10.986 | 10.987 | 100.0% | 37.2 | 764 M particles/s |
| deposit (rho + Esirkepov J) | `8388608` | GPU | 2083 | 14.399 | 14.400 | 14.399 | 100.0% | 14.2 | 583 M particles/s |
| EM-PIC step | `8388608x2` | GPU | 627 | 46.986 | 49.823 | 47.094 | 94.3% | 27.4 | 356 M particle-substeps/s |
| ES-PIC step | `8388608x2` | GPU | 1417 | 19.278 | 22.001 | 21.383 | 87.6% | 66.7 | 785 M particle-substeps/s |
| Takizuka-Abe collide | `8388608` | HETERO | 7115 | 4.129 | 3.998 | 4.070 | 103.3% | 74.2 | 2061 M particles/s |

Gather, push and deposition keep 100.0% of their early speed. The EM step
keeps 94.3% and the ES step 87.6% (19.28 ms in the first 5 s, 22.00 ms in
the last), after the GPU had run flat out for over two minutes. The
collision hold, run last, has a 4.07 ms median; run alone on a rested
machine it held 2.69 ms (2.83 ms early, 2.73 ms late, 103.7%), so the
slower figure is the state the earlier holds left the machine in, not the
collision code.

## 9. Limits

- Particles are never reordered. The GPU sorts an index list into bricks
  on every deposition; a periodic Morton reorder of the particle arrays is
  left to the caller.
- GPU deposition adds tile cells into the grid with float atomics, so its
  summation order, and the last bits of a cell, vary from run to run. The
  CPU order is fixed.
- One species per call: a multi-species plasma calls the push and the
  deposition once per species and sums the currents.
- Collisions are between particles of one species and classical.
- The `_encode` calls always run on the GPU, whatever the engine's mode;
  deposition and both steps run on the GPU alone under `BM_PLASMA_HETERO`.
- The electrostatic encode refuses more substeps than 2 GiB of FFT scratch
  allows (`BM_ERR_MEMORY`); the synchronous call splits them.
- The GPU collision kernel needs about 0.6 ms at 262144 particles, most of
  it fixed cost, so at that size HETERO runs collisions on the CPU alone.
- HETERO picks its plan from timings. When other load on the machine
  changes, the plan can lag by up to one 64-call window.
