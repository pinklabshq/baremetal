# MLS-MPM Continuum Mechanics Engine (`mpm`)

`include/baremetal/mpm.h` provides a 3D moving least squares material point
method (MLS-MPM): batched 3x3 polar SVD with four constitutive models and
their plastic return mappings, quadratic B-spline particle-to-grid (P2G)
and grid-to-particle (G2P) transfers with APIC affine momentum, a grid
update with domain walls and analytical rigid colliders, and a solver that
runs many substeps inside one command buffer. Each operation runs on the
CPU, on the GPU, or split across both at once (`BM_MPM_HETERO`). Under it
there are 10-thread NEON loops and Metal kernels compiled at runtime under
`MTLMathModeSafe`. `libbaremetal.dylib` links no Apple compute framework.

Machine for every number below: Apple M4 Pro (`Mac16,7`), 10 performance
and 4 efficiency cores, 20-core G16 GPU, 24 GiB LPDDR5X. The streaming
references are 229 GB/s for the CPU (`bm mem`, 10 threads) and 247 GB/s for
the GPU.

## 1. API

### Data

Particle arrays are dense row-major float32: `x`, `v` `[n, 3]`; `C`, `F`,
`tau` `[n, 9]` (3x3 row-major, element `(r, c)` at `3 r + c`); the plastic
state `[n]`. The grid has `nx * ny * nz` nodes; node `(i, j, k)` sits at
`(i, j, k) dx`, has index `(k ny + j) nx + i`, and holds 4 floats:
momentum (or velocity) and mass.

### Operations

| Operation | What it computes | CPU / GPU entry points |
|---|---|---|
| Constitutive | `F = U diag(s) V^T`, the model's return mapping on `s` (new `F` and plastic state) and the Kirchhoff stress `tau` | `bm_cpu_mpm_constitutive_f32`, `bm_gpu_mpm_constitutive_f32[_encode]` |
| P2G | `m_g += w m`, `p_g += w (m v + A (x_g - x_p))` with `A = m C - dt V0 (4 / dx^2) tau` | `*_p2g_f32` |
| Grid update | `v = p / m + dt g`, damping `exp(-damping dt)`, walls in the `pad` outer layers, up to 8 colliders (sphere, box, plane) moving rigidly, each `STICKY`, `SLIP` or Coulomb `FRICTION`; `max_speed` and `cfl = max_speed dt / dx` | `*_grid_op_f32` |
| G2P | `v = sum w v_g`, `C = (4 / dx^2) sum w v_g (x_g - x_p)^T`, `F' = (I + dt C) F`, `x' = clamp(x + dt v)` into `[pad dx, (n - 1 - pad) dx]`; with `BM_MPM_G2P_PROJECT`, `F'` also passes the return mapping | `*_g2p_f32` |
| Step | `n_substeps` x (constitutive, P2G with the grid cleared, grid update, G2P) | `*_step_f32` |

Models (`bm_mpm_material.model`):

- `FIXED_COROTATED`: `tau = U diag(2 mu (s^2 - s) + la (J - 1) J) U^T`.
- `SNOW`: each `s` clamped into `[1 - theta_c, 1 + theta_s]`, the plastic
  `Jp` multiplied by `prod(s) / prod(clamped s)`, and the corotated stress
  scaled by `exp(hardening (1 - Jp))` (exponent clamped to `+-10`).
- `SAND`: Drucker-Prager on the Hencky strain `e = log(s)`; expansion
  (`tr e >= 0`) goes to the cone tip, a point outside the cone moves to it
  along the deviatoric direction, and `tau = U diag(2 mu e + la tr e) U^T`.
  The plastic state accumulates the plastic strain.
- `FLUID`: `p = bulk (J^-gamma - 1)`, `tau = -J p I`, and `F` resets to
  `J^(1/3) I`.

Caps: `n <= 2^26` particles, grid sides in `[4, 1024]` with at most `2^27`
nodes, `1..4096` substeps, `dt <= 1e3`, moduli up to `1e12`. P2G needs
every particle in the stencil domain `0.5 dx <= x < (n - 1.5) dx` on each
axis (`BM_ERR_RANGE`). Every input must be finite (`BM_ERR_NONFINITE`) and
at most `1e6` in magnitude (`BM_ERR_RANGE`); an output that overflows
returns `BM_ERR_NONFINITE`.

### Modes and buffers

`bm_gpu_mpm_create(device, queue, mode, ...)` takes `BM_MPM_AUTO`,
`BM_MPM_GPU`, `BM_MPM_CPU` or `BM_MPM_HETERO`. The synchronous calls take
bridged `id<MTLBuffer>`s. CPU and HETERO reject a private buffer in any
active slot with `BM_ERR_ARG`; GPU and AUTO run private buffers on the GPU
at every shape. The `_encode` calls add the caller's command buffer,
4-byte aligned byte offsets per buffer, and an optional 16-byte summary
`[items, non-finite outputs seen, max_speed bits, status]`. They check every
bound, every pairwise overlap among outputs and between outputs and inputs
(the in-place forms the header names are the only aliasing allowed), and
every pipeline's threadgroup limit before any encoder opens. Scratch comes
from a per-slot pool, each slot fenced by its own `MTLSharedEvent`, so there
are no completion handlers. Nothing past `offset + bytes` of an output is
written; the header lists the exact byte count per call.

## 2. How it runs

### CPU (`src/cpu_mpm.c`)

- The polar SVD runs four particles per NEON pass: cyclic Jacobi sweeps on
  `F^T F`, a sort of the columns of `F V` by norm with sign-keeping swaps,
  then Givens QR of `F V`. `U` and `V` are products of rotations, so both
  have `det = +1` and the sign of `det F` lands on `s_2`.
- P2G counting-sorts the particles by base z-plane and splits the planes
  into strips at least two planes wide with even particle counts. Strips
  of one color never touch the same node, so the 10 threads scatter the
  even strips, then the odd ones, with no atomics and a fixed summation
  order.
- The grid update runs over z-slabs; G2P and the constitutive update over
  particle blocks. A step runs the four phases in order on the same
  threads, with the grid scratch the caller passes.

### GPU (`src/gpu_mpm.m`)

Ten kernels: `mpm_constitutive`, `mpm_grid_op`, `mpm_g2p` (one thread per
item), the P2G pipeline `mpm_count`, `mpm_scan`, `mpm_scatter`,
`mpm_p2g_brick`, and `mpm_zero_u32`, `mpm_finite`, `mpm_finalize` for
clears, non-finite scans and the summary.

P2G bins particles into bricks of `4 x 4 x 4` base cells (count, prefix
scan, scatter of indices). A threadgroup takes a chunk of one brick, adds
its particles' 27-node stencils into a `6 x 6 x 6`-node tile in threadgroup
memory, and then adds each nonzero tile node to the grid with one atomic
per component. Particles stay where the caller put them; only the index
list is sorted. A step encodes every substep into one command buffer, and
the host waits once.

### Whole machine (`BM_MPM_HETERO`)

The split points sit on 128-byte line boundaries, so GPU and CPU outputs
never share a cache line:

- constitutive update and G2P: particle ranges;
- grid update: z-slabs of nodes;
- P2G: base z-planes. The GPU takes planes `[0, zs)` and writes grid planes
  `[0, zs + 2)`; the CPU scatters the rest into its own halo and adds the
  two shared planes back after both finish.

The plan adapts per shape (model, grid, flags and particle count are in
the key). Calls run in windows. In each window the first 4 calls run the
split (the first refreshes the GPU and CPU rates), the next 4 run the GPU
alone, the next 4 run the CPU alone when it looks within 25% of the faster
of the other two, and the rest take whichever plan had the lowest average
call time. Only the second half of each probe is timed, because its first
calls also pay for leaving the plan before it. A window starts at 128
calls and doubles, while its calls fit in 200 ms, each time it ends on the
same plan as the window before, so a settled shape spends little time on
probes.

The CPU alone matters on small shapes: on a `64^3` grid the GPU's fixed
cost per call is larger than the whole CPU update. Before the CPU alone has
been timed, the split's CPU rate decides whether to probe it, within a
factor of 8, because the split's CPU share runs slower per item than the
CPU alone (fewer threads, the GPU working beside it) and understates what
all ten cores do. After that, its last time alone decides, shrinking 5% per
window that skips it so that one run slowed by other load does not rule it
out for good. Calls that wait for GPU timestamps to refresh the rates stay
out of the split's average, because that wait is slower than the spin every
other call ends with. `bm_gpu_mpm_set_split` fixes the GPU share instead. A
step under HETERO runs on the GPU in one command buffer.

## 3. Mathematics

### Weights

Per axis, a particle at `x` has base `b = floor(x / dx - 0.5)` and
`fx = x / dx - b` in `[0.5, 1.5)`. The quadratic B-spline weights of nodes
`b + i`, `i = 0, 1, 2`, are

```
w_0 = 0.5 (1.5 - fx)^2,   w_1 = 0.75 - (fx - 1)^2,   w_2 = 0.5 (fx - 0.5)^2
```

With `d_i = i - fx` (the node offset in cells), three identities hold for
every `fx`; each one is a polynomial identity that expands to a constant:

```
sum_i w_i       = 1        (partition of unity)
sum_i w_i d_i   = 0        (first moment)
sum_i w_i d_i^2 = 1/4      (second moment)
```

The 3D weight is the product over axes, so `sum_g w_pg = 1`,
`sum_g w_pg (x_g - x_p) = 0` and `sum_g w_pg (x_g - x_p)(x_g - x_p)^T = D I`
with `D = dx^2 / 4`.

### Conservation in P2G

- Mass: `sum_g m_g = sum_p m sum_g w_pg = sum_p m`.
- Linear momentum: `sum_g p_g = sum_p (m v_p + A_p sum_g w_pg (x_g - x_p))
  = sum_p m v_p`. The affine and stress terms add nothing net, so internal
  forces conserve momentum exactly.
- Angular momentum: with `d = x_g - x_p`,
  `sum_g w d x (A d) = D axial(A)` where
  `axial(M) = (M_32 - M_23, M_13 - M_31, M_21 - M_12)`. So
  `sum_g x_g x p_g = sum_p (x_p x m v_p + m D axial(C_p))`, and the stress
  part of `A` adds `-dt V0 axial(tau) = 0` because `tau` is symmetric.

### G2P reproduces linear fields

If `v_g = v0 + B x_g`, then `v_p = sum w (v0 + B x_g) = v0 + B x_p` by the
first two identities, and
`C_p = (4 / dx^2) sum w (v0 + B x_g) d^T = (4 / dx^2) B D = B`.

### Return mappings

- `U` and `V` are products of plane rotations, so `det U = det V = +1` and
  `tau(Q F) = Q tau(F) Q^T` for any rotation `Q`: the stress is frame
  indifferent.
- At `F = I` every model gives `s = (1, 1, 1)` and zero stress.
- Snow: after the clamp every singular value lies in
  `[1 - theta_c, 1 + theta_s]`, and `Jp det F'` equals `Jp det F`, so the
  total volume change is kept while it moves between elastic and plastic.
- Sand: with `e^ = e - tr(e) / 3` and `c = (3 la + 2 mu) / (2 mu) alpha`,
  a projected point satisfies `|e^| + c tr(e) = 0` exactly (it moves along
  `e^` by `dg = |e^| + c tr(e)` with the trace unchanged), and the tip gives
  `e = 0`. Every output lies inside or on the cone with `tr(e) <= 0`.

### Grid update

A wall or collider acts only on a node moving into it (`v . n < 0`):
`STICKY` zeroes the velocity relative to the body, `SLIP` removes the
normal part, and `FRICTION` removes it and scales the tangential part by
`max(0, 1 + mu (v . n) / |v_t|)`. Afterwards `v . n >= 0` at every wall
node. Nodes with zero mass come out as zeros; a negative mass returns
`BM_ERR_RANGE`.

## 4. Tests (`tests/test_mpm.m`)

`test_mpm` runs the CPU suite in about 0.6 s (label-free). `test_mpm hw`
runs the GPU and HETERO suite in about 2 s (`mpm_hw`, label `hw`). Every
operation is compared with a pure-double reimplementation of the header's
math, never with the other device.

| Test | What it checks |
|---|---|
| `test_validators`, `test_guards` | parameter checks; NULL arrays; overlapping and shifted in-place buffers next to the allowed in-place forms; NaN inputs; particles below and above the stencil domain; negative grid mass |
| `test_svd` | 4000 inputs (well-conditioned, reflected, nearly repeated singular values, random entries, pure rotations, perturbed identities): orthonormal `U`, `V` and `det = +1` within `2e-5`, reconstruction `< 1e-5`, sorted values, `sign(s_2) = sign(det F)` |
| `test_constitutive_parity` | four models against double, `rel_l2 < 1e-4` for `F`, `tau` and the plastic state |
| `test_constitutive_invariants` | zero stress at `F = I`; `tau(QF) = Q tau Q^T` (`1e-4`); snow bounds; sand `tr(e) <= 0` and the cone after projection |
| `test_p2g_parity` | grid `rel_l2 < 1e-4` with and without stress; mass (`1e-5`), linear momentum and angular momentum (`1e-4`) conserved; 3 threads and the default count agree within `1e-6` |
| `test_grid_op_parity` | every wall type with and without colliders, `rel_l2 < 1e-5`; `max_speed` and `cfl`; `v . n >= 0` at every wall node |
| `test_g2p_parity` | `x` (`1e-5`), `v`, `C`, `F` and projection (`1e-4`); a linear field gives `v` within `2e-6` and `C` within `2e-4` |
| `test_angular_momentum_p2g_g2p` | a rigidly rotating body through P2G, the grid update and G2P keeps `sum m x x v + m D axial(C)` within `1e-4` |
| `test_step_parity` | multi-substep elastic, snow, sand and fluid scenes against double, `rel_l2 < 1e-3`; mass after every step |
| `test_free_fall` | 25 stress-free steps match the semi-implicit Euler trajectory `x0 + v0 k dt + g dt^2 k (k + 1) / 2` within `2e-5` |
| `test_elastic_oscillation` | a stretched block springs back: finite, `det F` within `[0.75, 1.2]`, contracts past its rest size, energy never grows past 2% |
| `test_cpu_4thread_tsan` | 4 threads call every CPU operation at once; each result still matches double |
| `test_hw_create_and_guards` | engine creation, split argument checks, GPU-side guards |
| `test_hw_gpu_parity` | every operation in GPU and HETERO mode against double on several scenes |
| `test_hw_summary_codes` | summary words for clean, non-finite and out-of-domain inputs, including `max_speed` |
| `test_hw_private_matrix` | private buffers in one slot and in every slot at `n = 1`; CPU and HETERO reject them |
| `test_hw_hetero_splits_and_recal` | fixed splits 0.01 and 0.99 (both sides get work), then 130 adaptive calls, one window boundary |
| `test_hw_single_cb_chaining_and_canaries` | all five encoders in one command buffer at 4-byte offsets, each feeding the next, `0xA5` canaries past every output |
| `test_hw_4caller_shared_engine_tsan` | 4 threads on one HETERO engine and on one GPU engine with the encode path |

The grid-update scenes put collider surfaces off the lattice (sphere
centers on cell centers with `r^2` a quarter-integer multiple of `dx^2`,
box faces on half-cell planes, and a `(1, 5, 1)` plane through a half
level). A surface through a node lets float and double disagree on
whether the node is inside, which says nothing about either side.

## 5. CPU, GPU and HETERO

Each operation at its largest `bm vs` shape, called back to back through
the synchronous API in each mode: 3 warm-up calls (70 under HETERO, so its
plan settles), then the median of 31 calls (7 on the CPU). The plan column
is what the last HETERO call ran. Load average 7 to 16 during this run.

| Workload | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | GPU / HETERO | CPU / HETERO | HETERO plan (GPU : CPU items) | HETERO GB/s | HETERO throughput |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| constitutive (snow) | `4194304` | 34.366 | 2.377 | 2.376 | 1.000x | 14.462x | GPU alone 4194304 : 0 | 204.7 | 1765 M particles/s |
| P2G | `4194304x128` | 45.358 | 13.831 | 14.468 | 0.956x | 3.135x | GPU alone 4194304 : 0 | 30.1 | 290 M particles/s |
| G2P | `4194304x128` | 19.070 | 7.159 | 7.167 | 0.999x | 2.661x | GPU alone 4194304 : 0 | 89.0 | 585 M particles/s |
| grid update | `192` | 4.336 | 1.129 | 1.129 | 0.999x | 3.839x | GPU alone 7077888 : 0 | 200.5 | 6267 M nodes/s |
| step (elastic) | `2097152x128x8` | 530.743 | 106.265 | 106.210 | 1.001x | 4.997x | GPU alone 2097152 : 0 | 59.4 | 158 M particle-substeps/s |
| step (sand) | `2097152x128x8` | 584.419 | 112.518 | 115.572 | 0.974x | 5.057x | GPU alone 2097152 : 0 | 61.0 | 145 M particle-substeps/s |

At these shapes HETERO settles on the GPU alone for every operation and
runs within 1% of the GPU engine for four of them; its P2G trails the GPU
engine by 4% and its sand step by 3%. The GPU is 2.7 to 14x faster than
the 10-core CPU. The split and the CPU alone pay at smaller shapes: the
`64^3` grid update runs on the CPU alone (section 6).

## 6. `bm vs` head to head

Six cases at four sizes each, `bm vs <case> --cold --reps 3`: 5 warm-up
samples, then 3 timed samples per side, hot (calls back to back) and cold
(one call after 100 us asleep, once our pool's threads have stopped
spinning). The base is the fastest passing of MPSGraph (L1, L0, and
executable L1 and L0, each waited on a shared event), Accelerate
(`$NEWLAPACK sgesvd_`, constitutive update only) and a 10-thread GCD loop
that never allocates in a timed call. Both sides are checked against a
pure-double reference on 100% of their outputs, at 8 particles per cell
from seed 134.

The verifier itself is checked: `bm vs <case> --quick --corrupt ours` and
`--corrupt base` write a NaN into the first output of that side before its
check. All 12 runs (6 cases, 2 sides) fail the check, name the side, and
exit 1.

### `mpm.hetero.constitutive.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M particles/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144` | `mpsg.exl1.ev` | 8.050 | 0.190 | **42.32x** | 8.015 | 0.191 | 41.93x | `mpsg.exl1.ev` 8.036 | 159.9 | 1378 | pass | 1.86 |
| `1048576` | `10c.gcd` | 28.302 | 1.858 | **15.23x** | 28.429 | 8.625 | 3.30x | `mpsg.l0.ev` 40.380 | 65.5 | 564 | pass | 1.86 |
| `2097152` | `10c.gcd` | 66.339 | 1.264 | **52.46x** | 56.847 | 1.299 | 43.76x | `mpsg.l0.ev` 92.100 | 192.4 | 1659 | pass | 2.12 |
| `4194304` | `10c.gcd` | 113.525 | 2.353 | **48.25x** | 120.424 | 2.454 | 49.07x | `mpsg.l0.ev` 202.100 | 206.8 | 1783 | pass | 1.95 |

Errors against double at `4194304`:

- base: `F rel=1.9e-07 max=9.7e-07 plastic rel=1.5e-07 max=1.2e-06 tau rel=5.4e-06 max=1.1e-01 vs f64 (all 79691776)`
- ours: `F rel=2.0e-07 max=1.1e-06 plastic rel=1.7e-07 max=1.4e-06 tau rel=5.7e-06 max=1.3e-01 vs f64 (all 79691776)`

### `gpu.mpm.p2g.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M particles/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144x64` | `10c.gcd` | 3.344 | 0.992 | **3.37x** | 3.323 | 0.965 | 3.44x | `mpsg.exl1.ev` 5.087 | 29.6 | 264 | pass | 2.70 |
| `1048576x64` | `10c.gcd` | 15.011 | 3.495 | **4.30x** | 15.035 | 3.507 | 4.29x | `mpsg.exl0.ev` 20.410 | 30.0 | 300 | pass | 2.70 |
| `2097152x128` | `10c.gcd` | 28.403 | 6.986 | **4.07x** | 27.075 | 6.900 | 3.92x | `mpsg.exl1.ev` 48.250 | 33.6 | 300 | pass | 3.20 |
| `4194304x128` | `10c.gcd` | 51.495 | 13.804 | **3.73x** | 62.333 | 14.055 | 4.43x | `mpsg.l1.ev` 90.140 | 31.6 | 304 | pass | 3.35 |

Errors against double at `4194304x128`:

- base: `grid rel=2.2e-07 max=7.2e-10 vs f64 (all 8388608)`
- ours: `grid rel=8.6e-08 max=2.9e-10 vs f64 (all 8388608)`

### `mpm.hetero.g2p.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M particles/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144x64` | `10c.gcd` | 0.955 | 0.968 | **0.99x** | 0.988 | 0.988 | 1.00x | `mpsg.exl1.ev` 13.090 | 43.3 | 271 | pass | 3.16 |
| `1048576x64` | `10c.gcd` | 3.786 | 1.192 | **3.18x** | 3.812 | 3.938 | 0.97x | `mpsg.exl1.ev` 56.370 | 130.1 | 879 | pass | 3.16 |
| `2097152x128` | `10c.gcd` | 7.862 | 2.357 | **3.33x** | 7.781 | 8.300 | 0.94x | `mpsg.exl1.ev` 117.800 | 142.3 | 890 | pass | 3.06 |
| `4194304x128` | `10c.gcd` | 18.372 | 7.158 | **2.57x** | 17.617 | 18.313 | 0.96x | skipped (memory) | 89.1 | 586 | pass | 3.14 |

Errors against double at `4194304x128`:

- base: `x rel=2.5e-08 max=3.0e-08 v rel=8.5e-08 max=2.7e-07 C rel=9.2e-07 max=2.7e-05 F rel=4.7e-08 max=1.8e-07 vs f64 (all 100663296)`
- ours: `x rel=2.5e-08 max=3.0e-08 v rel=8.5e-08 max=2.7e-07 C rel=9.2e-07 max=2.7e-05 F rel=4.7e-08 max=1.8e-07 vs f64 (all 100663296)`

### `mpm.hetero.grid_op.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M nodes/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `64` | `10c.gcd` | 0.268 | 0.171 | **1.57x** | 0.291 | 0.293 | 0.99x | `mpsg.exl0.ev` 2.009 | 49.2 | 1536 | pass | 3.14 |
| `96` | `10c.gcd` | 1.135 | 0.342 | **3.32x** | 0.887 | 1.011 | 0.88x | `mpsg.exl1.ev` 6.454 | 82.9 | 2589 | pass | 3.14 |
| `128` | `10c.gcd` | 1.745 | 0.459 | **3.80x** | 1.804 | 0.460 | 3.92x | `mpsg.exl1.ev` 18.910 | 146.2 | 4567 | pass | 3.29 |
| `192` | `10c.gcd` | 5.870 | 1.283 | **4.58x** | 5.846 | 5.916 | 0.99x | `mpsg.exl0.ev` 76.270 | 176.6 | 5518 | pass | 3.29 |

Errors against double at `192`:

- base: `grid rel=4.8e-08 max=5.8e-06 vs f64 (all 28311552)`
- ours: `grid rel=4.9e-08 max=5.8e-06 vs f64 (all 28311552)`

### `gpu.mpm.step_elastic.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M particle-substeps/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144x64x8` | `10c.gcd` | 84.712 | 9.868 | **8.58x** | 85.492 | 9.819 | 8.71x | `mpsg.l1.ev` 191.000 | 79.9 | 213 | pass | 3.64 |
| `524288x64x8` | `10c.gcd` | 182.618 | 21.915 | **8.33x** | 181.756 | 21.664 | 8.39x | `mpsg.l1.ev` 402.300 | 65.8 | 191 | pass | 3.44 |
| `1048576x128x8` | `10c.gcd` | 360.643 | 52.595 | **6.86x** | 361.466 | 52.668 | 6.86x | `mpsg.exl0.ev` 947.000 | 70.2 | 159 | pass | 4.01 |
| `2097152x128x8` | `10c.gcd` | 701.463 | 105.815 | **6.63x** | 701.928 | 105.778 | 6.64x | `mpsg.exl0.ev` 1956.000 | 59.6 | 159 | pass | 4.55 |

Errors against double at `2097152x128x8`:

- base: `x rel=7.7e-08 max=2.3e-07 v rel=4.3e-06 max=2.5e-07 C rel=1.8e-05 max=4.7e-05 F rel=1.7e-07 max=1.0e-06 vs f64 (all 50331648)`
- ours: `x rel=7.7e-08 max=2.3e-07 v rel=3.3e-06 max=1.9e-07 C rel=1.5e-05 max=4.0e-05 F rel=1.7e-07 max=1.0e-06 vs f64 (all 50331648)`

### `gpu.mpm.step_plastic.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Best MPSGraph (ms) | Ours GB/s | Ours M particle-substeps/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144x64x8` | `10c.gcd` | 128.265 | 10.262 | **12.50x** | 90.410 | 10.219 | 8.85x | `mpsg.exl0.ev` 209.600 | 85.8 | 204 | pass | 4.30 |
| `524288x64x8` | `10c.gcd` | 193.921 | 22.809 | **8.50x** | 195.558 | 22.752 | 8.60x | `mpsg.l1.ev` 441.500 | 71.3 | 184 | pass | 3.98 |
| `1048576x128x8` | `10c.gcd` | 383.929 | 54.813 | **7.00x** | 385.763 | 55.421 | 6.96x | `mpsg.exl1.ev` 1083.000 | 74.1 | 153 | pass | 3.81 |
| `2097152x128x8` | `10c.gcd` | 804.423 | 112.308 | **7.16x** | 763.061 | 111.966 | 6.82x | skipped (memory) | 62.7 | 149 | pass | 5.07 |

Errors against double at `2097152x128x8`:

- base: `x rel=7.5e-08 max=2.3e-07 v rel=8.8e-05 max=4.4e-06 C rel=2.0e-04 max=6.7e-04 F rel=1.2e-06 max=8.8e-06 plastic rel=1.4e-04 max=1.2e-05 vs f64 (all 52428800)`
- ours: `x rel=7.5e-08 max=2.3e-07 v rel=4.5e-05 max=2.3e-06 C rel=1.1e-04 max=5.1e-04 F rel=9.1e-07 max=9.1e-06 plastic rel=1.1e-04 max=9.7e-06 vs f64 (all 52428800)`

All 24 sizes pass. Hot: min 0.99x, median 5.60x, max 52.46x. Cold: min 0.88x,
median 4.36x, max 49.07x.

Three samples see only the first window of a fresh engine. Under HETERO
that window still probes plans, so the cold samples (calls 5 to 7) land on
probe calls, and the cold G2P and grid-update figures near 1x at some sizes
time a probe, not the settled plan. The G2P `262144x64` hot figure (0.99x)
is the same effect: in three runs long enough to settle (the default
policy) it measured 1.5 to 2.3x. The first five cases ran at load average
1.9 to 5.3. The sand-step rows come from the run before the last HETERO
change, because three later runs of that case each met load above 15 from
other jobs; a step in GPU mode never takes the HETERO path, so the code it
times is unchanged.

## 7. 20-shape random survey (`seed = 134`)

20 shapes drawn by `random.Random(134)`: 4 constitutive updates, 4 P2G,
3 G2P, 3 grid updates, and 3 elastic and 3 sand steps. Particle counts are
log-uniform (65536 to 4194304, or 131072 to 2097152 for steps), grid sides
48 to 224, substeps 2 to 12. Each shape ran `bm vs <case> --size <shape>`
with the default policy (hot, at least 30 samples and 200 ms of ours).
Peak is the whole `bm` process's peak memory footprint.

| Case | Shape | Base | Base (ms) | Ours (ms) | Ratio | Check | Peak (GB) |
|---|---|---|---:|---:|---:|---|---:|
| `mpm.hetero.constitutive.f32` | `490779` | `mpsg.l1.ev` | 24.724 | 1.457 | **16.97x** | pass | 0.88 |
| `mpm.hetero.constitutive.f32` | `149793` | `mpsg.exl1.ev` | 5.793 | 0.161 | **36.04x** | pass | 0.38 |
| `mpm.hetero.constitutive.f32` | `3922323` | `mpsg.exl0.ev` | 190.974 | 2.248 | **84.95x** | pass | 5.79 |
| `mpm.hetero.constitutive.f32` | `2897248` | `10c.gcd` | 78.405 | 1.666 | **47.05x** | pass | 4.06 |
| `gpu.mpm.p2g.f32` | `1739876x154` | `10c.gcd` | 23.167 | 5.948 | **3.90x** | pass | 2.19 |
| `gpu.mpm.p2g.f32` | `203367x131` | `10c.gcd` | 2.341 | 0.925 | **2.53x** | pass | 0.80 |
| `gpu.mpm.p2g.f32` | `1844887x62` | `10c.gcd` | 27.049 | 5.806 | **4.66x** | pass | 1.68 |
| `gpu.mpm.p2g.f32` | `3749169x76` | `10c.gcd` | 47.373 | 12.167 | **3.89x** | pass | 3.25 |
| `mpm.hetero.g2p.f32` | `717508x79` | `10c.gcd` | 2.659 | 0.855 | **3.11x** | pass | 1.37 |
| `mpm.hetero.g2p.f32` | `1040150x106` | `10c.gcd` | 3.966 | 1.245 | **3.19x** | pass | 1.97 |
| `mpm.hetero.g2p.f32` | `3572314x61` | `10c.gcd` | 13.869 | 3.731 | **3.72x** | pass | 5.94 |
| `mpm.hetero.grid_op.f32` | `121` | `10c.gcd` | 1.578 | 0.526 | **3.00x** | pass | 0.73 |
| `mpm.hetero.grid_op.f32` | `180` | `10c.gcd` | 5.128 | 1.083 | **4.73x** | pass | 2.06 |
| `mpm.hetero.grid_op.f32` | `118` | `10c.gcd` | 1.505 | 0.659 | **2.28x** | pass | 0.68 |
| `gpu.mpm.step_elastic.f32` | `304115x56x11` | `10c.gcd` | 135.054 | 15.655 | **8.63x** | pass | 1.09 |
| `gpu.mpm.step_elastic.f32` | `887371x81x12` | `10c.gcd` | 461.797 | 60.940 | **7.58x** | pass | 2.60 |
| `gpu.mpm.step_elastic.f32` | `1474588x140x8` | `10c.gcd` | 494.112 | 74.594 | **6.62x** | pass | 4.56 |
| `gpu.mpm.step_plastic.f32` | `904401x93x12` | `10c.gcd` | 489.447 | 66.316 | **7.38x** | pass | 3.00 |
| `gpu.mpm.step_plastic.f32` | `269381x93x4` | `10c.gcd` | 46.634 | 5.915 | **7.88x** | pass | 1.25 |
| `gpu.mpm.step_plastic.f32` | `2013605x140x10` | `10c.gcd` | 876.156 | 136.162 | **6.43x** | pass | 1.76 |

20 of 20 pass. Ratio: min 2.28x (`mpm.hetero.grid_op.f32` at `118`), median
5.58x, max 84.95x.

## 8. 30-second holds

Each operation back to back for 30 s at its largest `bm vs` shape, in the
mode its `bm vs` case uses. Retention is the early median over the late
one (the share of its early speed it keeps). Load average 1.9 to 2.7.

| Workload | Shape | Mode | Calls in 30 s | Early 5 s (ms) | Late 5 s (ms) | Median (ms) | Retention | GB/s | Throughput |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| constitutive (snow) | `4194304` | HETERO | 12533 | 2.355 | 2.389 | 2.379 | 98.6% | 204.5 | 1763 M particles/s |
| P2G | `4194304x128` | GPU | 2170 | 13.826 | 13.825 | 13.826 | 100.0% | 31.5 | 303 M particles/s |
| G2P | `4194304x128` | HETERO | 4149 | 7.159 | 7.167 | 7.162 | 99.9% | 89.0 | 586 M particles/s |
| grid update | `192` | HETERO | 26672 | 1.047 | 1.212 | 1.115 | 86.4% | 203.2 | 6350 M nodes/s |
| step (elastic) | `2097152x128x8` | GPU | 271 | 106.242 | 110.060 | 107.304 | 96.5% | 58.8 | 156 M particle-substeps/s |
| step (sand) | `2097152x128x8` | GPU | 246 | 118.393 | 118.494 | 119.024 | 99.9% | 59.2 | 141 M particle-substeps/s |

Five of six keep at least 96.5% of their early speed. The grid update, at
about 1 ms a call (26672 calls), keeps 86.4%: 1.047 ms in the first 5 s,
1.212 ms in the last.

## 9. Limits

- Particles are never reordered. The GPU sorts an index list into bricks
  and the CPU into z-strips on every P2G call; a periodic Morton reorder of
  the particle arrays themselves is left to the caller.
- GPU P2G adds tile nodes into the grid with float atomics, so its
  summation order, and the last bits of a node, vary from run to run. The
  CPU order is fixed.
- P2G always clears the grid before it scatters.
- Sand has no friction hardening; the friction angle is fixed per call.
- The `_encode` calls always run on the GPU, whatever the engine's mode.
- A step under `BM_MPM_HETERO` runs on the GPU alone.
- On a `64^3` grid the GPU's fixed cost per call, about 0.25 to 0.3 ms, is
  larger than the whole 10-core update, so HETERO runs the CPU alone there
  and leads the GCD base by only 1.4 to 1.6x.
- HETERO learns its plan per shape. The first window of a new shape runs
  12 probe calls, and when it probes the CPU alone on a large shape those 4
  calls can each take up to 8 times the settled plan's time.
- The first GPU calls of a fresh process run slow, and the first window's
  GPU-alone probe can lose to a slower plan. In three traced runs of the
  `128^3` grid update, the first engine's GPU-alone probe calls took 0.71
  to 1.81 ms (11 of 12 above 1.3 ms), against 0.45 to 0.48 ms for the same
  calls in a second engine a fraction of a second later. The rest of that
  first 128-call window then averaged 1.4 to 2.4 times the settled 0.46 ms
  (the split in two runs, a still-slow GPU alone in the third); the next
  window probes again.
- HETERO's P2G trails the GPU engine by about 4% at `4194304x128`, though
  both run on the GPU alone.
