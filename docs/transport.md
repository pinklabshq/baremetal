# Radiation and Neutron Transport Engine (`transport`)

`include/baremetal/transport.h` provides five transport solvers on a 3D
voxel grid: ray optical depth with Woodcock and ratio tracking, Monte Carlo
photon transport with Henyey-Greenstein scattering, Russian roulette and
next-event estimation, a multi-group Monte Carlo k-eigenvalue power
iteration, discrete-ordinates (S_N) source iteration, and multi-group
flux-limited diffusion. Each runs on the CPU, on the GPU, or across both at
once (`BM_TRANSPORT_HETERO`). Under it there are 10-thread NEON loops and
Metal kernels compiled at runtime under `MTLMathModeSafe`.
`libbaremetal.dylib` links no Apple compute framework.

Machine for every number below: Apple M4 Pro (`Mac16,7`), 10 performance
and 4 efficiency cores, 20-core G16 GPU, 24 GiB LPDDR5X. The streaming
references are 229 GB/s for the CPU (`bm mem`, 10 threads) and 247 GB/s for
the GPU.

## 1. API

### Data

The grid has `nx * ny * nz` cells of `dx * dy * dz`; cell `(i, j, k)` has
index `(k ny + j) nx + i` and covers `[i dx, (i + 1) dx) x ...`. The box is
`[0, nx dx] x [0, ny dy] x [0, nz dz]`. Sides are `1..1024` cells with at
most `2^27` cells, cell sizes in `[1e-4, 1e4]`. Every array is dense
float32 (`uint32` material indices for the k-eigenvalue).

| Operation | Inputs | Outputs | Entry points |
|---|---|---|---|
| Ray optical depth | `rays [n, 8]` = origin, `t_min`, direction, `t_max`; `sigma_t [cells]` | `out [n, 4]` = `tau`, `T = exp(-tau)`, ratio-tracking `T`, Woodcock first-collision distance or -1 | `bm_cpu_transport_ray_tau_f32`, `bm_gpu_transport_ray_tau_f32[_encode]` |
| Photon transport | `medium [cells, 4]` = `sigma_a`, `sigma_s`, `g`, emission `eta` | `flux [cells]` track-length scalar flux; `tally [16]` = 8 (hi, lo) sums | `*_mc_radiative_f32` |
| k-eigenvalue | `mat [cells]`, `xs [materials, 3G + G^2]` = `sigma_t`, `nu sigma_f`, `chi`, `sigma_s[g][g']`; `src [n, 3]` sites (in place) | `gen_out [n_gen, 4]` = k collision, k track length, Shannon entropy, leaked fraction | `*_mc_keff_f32` |
| S_N sweep | `sigma_t`, `sigma_s`, `q [cells]` (or `[angles, cells]`), `phi [cells]` (in place) | `phi`; optional `psi [angles, cells]` | `*_sn_sweep_f32` |
| Diffusion | `e [G, cells]` (in place), `sigma_a`, `sigma_t`, optional `q [G, cells]` | `e`; optional face flux `[G, 3, cells]` | `*_fld_step_f32` |

Photon packets start at a point (isotropic), in a beam, or in the volume
(cell `c` with probability `eta_c / sum eta`, by systematic sampling over
the photon index). The tally holds emitted, absorbed, escaped and surviving
weight, the roulette gain minus loss, the next-event flux at the point
detector, the sum of scattering cosines and the scatterings, each as a
float pair whose sum carries 48 bits.

The k-eigenvalue runs `n_gen` generations of `n` histories over up to 8
groups and 256 materials with vacuum or reflecting walls. Each history
scores `f = nu sigma_f / sigma_t` per collision, keeps one of its collision
sites with probability `f / W` (reservoir sampling, `W` the sum of its
`f`), and writes `q = floor(1024 W + xi)`. The next generation is `n`
systematic draws over the exact 64-bit prefix sums of `q`.

The S_N sweep uses level-symmetric quadratures `S_2`, `S_4`, `S_6`, `S_8`
(8, 24, 48, 80 directions; `bm_transport_sn_quadrature` lists them) with
diamond-difference or step closure and vacuum walls, and runs `n_iters`
source iterations or stops once `max |phi_new - phi_old| <= tol max
|phi_new|`.

The diffusion step is backward Euler on `dE/dt - div(D grad E) + c sigma_a
E = q` per group, `D = c lambda(R) / sigma` on each face from the
start-of-step `E` with the Levermore-Pomraning, Larsen or no limiter, solved
by Jacobi-preconditioned conjugate gradients and clamped at 0. Walls are
reflecting (no flux) or periodic.

Caps: `n <= 2^26` items, `sigma <= 1e6`, values at most `1e18`,
`max_events <= 65536`, `sigma_major` times the box diagonal at most 65536,
`cells * angles <= 2^31`, `G * cells <= 2^28`, `n_gen <= 1024`,
`n_iters <= 1024`, `n_steps <= 4096`, `kappa <= 1e12`. Every input must be
finite (`BM_ERR_NONFINITE`) and inside its range (`BM_ERR_RANGE`);
`BM_ERR_NONFINITE` takes priority on every path, CPU, GPU and HETERO alike.

The synchronous calls fill an optional `bm_transport_info`: GPU and CPU
item counts (rays, photons, histories per generation, S_N directions or
diffusion cells), iterations, capped events, the last residual, and the
totals the checks use (sums of `tau` and `T`, the photon tallies, the last
generation's row and the mean k, the S_N balance terms, and the diffusion
energy before and after).

### Modes and buffers

`bm_gpu_transport_create(device, queue, mode, ...)` takes
`BM_TRANSPORT_AUTO`, `BM_TRANSPORT_GPU`, `BM_TRANSPORT_CPU` or
`BM_TRANSPORT_HETERO`. The synchronous calls take bridged
`id<MTLBuffer>`s. CPU and HETERO reject a private buffer in any active slot
with `BM_ERR_ARG`; GPU and AUTO run private buffers on the GPU. The
`_encode` calls add the caller's command buffer, 4-byte aligned byte
offsets per buffer, and an optional 24-byte summary `[items, non-finite
values seen, status (0 ok, 1 non-finite, 2 range), iterations, residual
bits, events]`. They check every bound, every pairwise overlap among
outputs and between outputs and inputs, and every pipeline's threadgroup
limit before any encoder opens. Scratch comes from a per-slot pool, each
slot fenced by its own `MTLSharedEvent`, so there are no completion
handlers. Nothing past `offset + bytes` of an output is written; the header
lists the exact byte count per call.

## 2. How it runs

### CPU (`src/cpu_transport.c`)

- Every random draw comes from Philox-4x32-10 keyed by the seed, with the
  counter `(item, block, generation, tag)`, so a ray, photon or history
  draws the same numbers on any thread, on the GPU, and in any split.
- Voxel walks are Amanatides-Woo: the distance to the next face on each
  axis is recomputed from the cell index (`fma(i + up, h, -o) / d`), not
  accumulated, so the walk carries no drift. Optical depths add each
  piece with a two-sum.
- Rays and photons split by index across the performance cores; each
  photon thread scores flux into its own grid and the grids are summed at
  the end. Tallies add in double per thread.
- The k-eigenvalue runs each generation as three passes over the
  histories (transport, prefix of `q`, resampling), each split by index.
- The S_N sweep runs four directions of one octant per NEON vector; the
  threads take such tasks in turn and sum private scalar-flux grids.
- The diffusion PCG runs one pass per phase (coefficients, residual,
  matrix-vector product, update, direction) over cell ranges with double
  dot products per thread.

### GPU (`src/gpu_transport.m`)

Thirty kernels. `tr_ray` and `tr_photon` run one thread per ray or
photon. Photon flux adds with float atomics into one grid; each add returns
the value it replaced, so the thread recovers the add's exact rounding error
by two-sum and adds it into a second grid, which `tr_add_f32` folds back at
the end. Without it, the source cell of a 2-million-photon run collects
enough scores for the flux to drift `3e-4` from the double replay; with it
the GPU stays at the CPU's `3e-6`. The tallies reduce per threadgroup as
scaled (hi, lo) pairs. The k-eigenvalue
(`tr_keff_setup`, `tr_keff_track`, `tr_keff_bins`, the 64-bit scans,
`tr_comb_setup`, `tr_keff_resample`, `tr_keff_final`) runs every
generation inside one command buffer, entropy and resampling included.
`tr_sn_sweep` gives each direction a threadgroup that walks the hyperplanes
`i + j + k = p` of its octant in order, cells of a plane in parallel
(the KBA wavefront), with all directions of all eight octants in flight at
once. The three face planes a direction carries from one hyperplane to the
next stay in threadgroup memory (`tr_sn_sweep_tg`) when they fit, up to
about 51 x 51 cells per face on a cube, and in device memory beyond that;
`tr_sn_update` and `tr_sn_conv` close each source iteration on the GPU. The diffusion step runs `tr_fld_coef`, `tr_fld_vec` and
`tr_fld_scalar` per PCG iteration with indirect dispatches whose
threadgroup counts drop to zero once every group converges, so a step
stops issuing work without waiting on the CPU. An empty dispatch still
costs about half a microsecond, and five per iteration at `max_iters =
1000` over 8 steps came to 22 ms a call whatever the grid. The synchronous
call therefore encodes per step the iterations the slowest step of the
last call of the same shape took, plus a quarter (at least 8). The scalar
kernel counts each step's iterations and the steps that ended with a group
still unconverged; if any did, the call restores `E` from a copy taken at
the start and runs again with `max_iters`, so the guess never changes the
answer. The encoders, which cannot wait, always encode `max_iters`.

Every summary reduction is overflow-proof: each threadgroup keeps its sum
as `m (hi + lo)` with `m` the largest magnitude seen, and the host adds the
partials in double. Maxima of non-negative floats (the majorants, the
residual) go through their bit patterns with `atomic_fetch_max` on `uint`;
only values above zero take part, so `-0.0` and NaN count as 0.

### Whole machine (`BM_TRANSPORT_HETERO`)

Rays and photons split by index at a multiple of 32 items, so the GPU's
and the CPU's outputs never share a 128-byte line; the CPU adds its photon
flux grid into the GPU's after both finish. S_N splits by direction: each
side sums its own scalar flux and the CPU merges them after every sweep. A
call with `psi`, the k-eigenvalue and the diffusion step run on the GPU in
one command buffer. The split adapts per shape: every 64 calls it times the
split, the GPU alone and (when within reach) the CPU alone, refits the
GPU and CPU rates from GPU timestamps, and keeps the fastest plan.
`bm_gpu_transport_set_split` fixes the GPU share in `(0, 1)` instead, and
0 restores the adaptive split.

## 3. Mathematics

### Optical depth and transmission

Along `x(t) = o + t d` with piecewise-constant `sigma_t`, `tau = sum_c
sigma_c l_c` over the voxel pieces of `[t_min, t_max]` clipped to the box,
and `T = exp(-tau)` is exact Beer-Lambert. The walk gets each `l_c` as the
difference of two face distances computed from the cell index, so the
error per piece is a few ulps of `t` and never accumulates.

Woodcock tracking draws tentative points at rate `sigma_M >= sigma_t(x)`,
flights `s = -ln(u) / sigma_M`, and accepts one as real with probability
`sigma_t(x) / sigma_M`. Thinning a Poisson process of rate `sigma_M` this
way leaves a Poisson process of rate `sigma_t(x)`, so the first real point
has density `sigma_t(s) exp(-tau(s))` and the chance of no real point on
the segment is `exp(-tau)`: the miss indicator is an unbiased estimate of
`T`. Ratio tracking keeps the same tentative points and multiplies a weight
by `1 - sigma_t(x_k) / sigma_M` at each. For a Poisson process of rate
`lambda`, `E[prod_k f(x_k)] = exp(-int lambda (1 - f))`; with `lambda =
sigma_M` and `f = 1 - sigma_t / sigma_M` that is `exp(-tau)`, so the ratio
estimate is unbiased too, with variance below the miss indicator's.

### Photon transport

Photon flights use the same Woodcock tracking with `sigma_major` over
`sigma_t = sigma_a + sigma_s`. At a real collision the weight becomes `w
sigma_s / sigma_t` (survival biasing) and the difference is scored as
absorbed; the new direction comes from Henyey-Greenstein,

    mu = (1 + g^2 - ((1 - g^2) / (1 - g + 2 g u))^2) / (2 g),  |g| >= 1e-3,
    mu = 1 - 2u,                                               |g| <  1e-3,

which inverts the HG cumulative distribution, so `E[mu] = g` (0 instead
of `g` below `|g| = 1e-3`, where the closed form loses its digits). Russian
roulette below `rr_weight` keeps a photon with probability `w / rr_weight`
at weight `rr_weight`: `E[w'] = w`, so it adds variance and no bias. The
track-length estimator adds `w l / V` to each cell a flight crosses; its
mean is the cell-average scalar flux, because the expected track length
in a cell divided by its volume is the flux.

Every weight change is scored where it happens, so each history satisfies

    emitted + roulette gain - roulette loss = absorbed + escaped + survived

exactly in real arithmetic. The tallies add these float differences in
double, so the sums keep the identity to about `1e-15` relative; the tests
hold it to `1e-5`.

The next-event estimator scores, at the source and at each real
collision, `w p(Omega_det) exp(-tau(x, det)) / r^2` with `p` the emission
or HG density toward the detector. Its mean is the uncollided-plus-
scattered flux at the detector. The `1 / r^2` is clamped at `r = h / 2`
(`h` the smallest cell side) to keep its variance finite when a collision
lands next to the detector; this biases only collisions within half a cell
of it.

Volume emission picks cell `c` with probability `L_c / sum L`, where `L_c
= floor(2^20 eta_c / max eta + 1/2)`. The quantization changes a cell's
share by at most `2^-21 max eta / sum eta`.

### k-eigenvalue

With isotropic scattering, a history's expected sum of `nu sigma_f /
sigma_t` over its collisions is the expected number of fission neutrons it
produces: each collision's rate is `sigma_t phi`, so the sum estimates `int
nu sigma_f phi`. The collision estimate `k_c = sum W_i / n` and the
track-length estimate `k_t = sum nu sigma_f l / n` both converge to the
dominant eigenvalue once the source has converged. Two closed forms the
tests use, for an infinite medium (reflecting walls, uniform material)
and, with two groups, births in group 1 and downscatter only:

    one group:   k = nu sigma_f / sigma_a,
    two groups:  k = nu sigma_f,1 / sigma_r,1
                     + sigma_1->2 nu sigma_f,2 / (sigma_r,1 sigma_a,2),

with `sigma_r,1 = sigma_t,1 - sigma_1->1` the removal from group 1. With
`sigma_s = 0` each history collides once and `W_i = nu sigma_f / sigma_t`
exactly, so every generation's `k_c` equals `nu sigma_f / sigma_a` to
float rounding.

A history keeps collision `j` as its site with probability `f_j / W_i` by
reservoir sampling: on the `j`-th collision it replaces the stored site
with probability `f_j / (f_1 + ... + f_j)`. The integer weights `q_i =
floor(1024 W_i + xi_i)` with `xi_i` uniform have `E[q_i] = 1024 W_i`.
Systematic sampling takes the `n` integer points `floor(m Q / n) + o`, `m
= 0..n-1`, with one random offset `o` in `[0, floor(Q / n))`, over the
64-bit prefix sums of `q` (total `Q`); site `i` is drawn about `q_i n / Q`
times, the comb's spread from that is below one draw, and integer prefixes
leave no float rounding in where a point lands. Shannon entropy `H =
-sum_b p_b log2 p_b` over the share of sites in each box tracks source
convergence.

### Discrete ordinates

Integrating the transport equation over a cell and closing it with diamond
difference gives, per direction `m` and cell,

    sum_a |Omega_a| (psi_out,a - psi_in,a) / d_a + sigma_t psi = Q_m,
    psi_out,a = 2 psi - psi_in,a,

which is the closed form in the header with `c = 2`; step differencing
sets `psi_out,a = psi`, `c = 1`. Multiplying by `w_m V`, summing over all
cells and directions makes the interior faces cancel, which leaves the
balance the engine reports as `totals`:

    leakage + sum (sigma_t - sigma_s) phi V = sum Q V
                                              + sum sigma_s (phi_prev - phi) V.

The last term is the scattering source's lag behind the iterate; it goes
to 0 as the iteration converges.

A manufactured solution checks the discretization itself. Take `psi_m =
X_m(x) Y_m(y) Z_m(z)` with each factor linear and zero on the wall the
direction enters through. The cell average of a product of single-axis
factors is the product of their averages, a linear factor's cell average
is the mean of its two face values, and so the cell averages of `psi_m`
satisfy the diamond-difference relations exactly. Feeding the cell
integral of the equation as `Q_m` must return them to float rounding.

### Flux-limited diffusion

Backward Euler gives, per group, `(1/dt + c sigma_a) E' - div(D grad E')
= E / dt + q`, a symmetric positive-definite 7-point system once `D` is
frozen at the start of the step. With reflecting or periodic walls every
face flux leaves one cell and enters another, so summing the rows gives

    sum E' V = sum E V + dt sum (q - c sigma_a E') V.

With `sigma_a = 0` and `q = 0` the energy is conserved; under PCG the
error is `dt` times the sum of the final residual, so it scales with
`tol`. A face's flux is `F = c lambda(R) |dE| / (h sigma)` with `R = |dE|
/ (h sigma E)`, that is `|F| = c E lambda(R) R`. Levermore-Pomraning has
`lambda R = coth R - 1/R < 1` and Larsen `R / sqrt(9 + R^2) < 1`, so the
limited flux never exceeds `c E` on a face, where the unlimited `lambda =
1/3` exceeds it once `R > 3`.

For constant `D` on a periodic box the discrete Laplacian moves no mass
and shifts no mean, and `sum x^2 Lap E = 2 sum E` per axis. Backward Euler
then grows each axis variance by exactly `2 D dt` per step, so a Gaussian
pulse keeps its variance on the continuous curve `s^2 + 2 D t` while it
stays clear of the wrap.

## 4. Tests

`tests/test_transport.m` runs as two ctest entries: `test_transport` (CPU
only) and `transport_hw` (the GPU and whole-machine paths, `hw` label).
Every stochastic check runs at a fixed seed with a bound of 2 to 4
standard errors of its own estimate.

CPU, against closed forms and double-precision references:

- Validators, quadrature and guards: every parameter at and past its cap,
  `NULL`s, zero counts and overlapping outputs; each quadrature's
  normalized directions, octant signs, weights summing to 1, odd moments 0, and the
  even moments `<mu^2> = 1/3`, `<mu^4> = 1/5`, `<mu^2 eta^2> = 1/15` and
  `<mu^6> = 1/7` up to the order each integrates.
- Rays: a double re-implementation of the walk (`tau` and `T` within
  `1e-5` relative L2); homogeneous and z-layered media against exact
  `exp(-tau)` to `1e-6`; for 200 000 copies of one segment, the Woodcock
  miss rate, the mean ratio estimate and the collision-depth distribution
  at half length within 3 standard errors of exact `T`, and bit-identical
  outputs on 1 and 10 threads.
- Photons: a double replay of every history at `g = -0.5, 0, 0.7` (flux
  within `1e-4` relative L2, every tally within its own bound); the escape
  probability of a point source in a pure absorber against a quadrature of
  `exp(-sigma s(Omega))` over the sphere, with the point-detector estimate
  against the uncollided flux to `1e-5`; HG mean cosines within 2 standard
  errors; a normal beam through a slab against `exp(-sigma L)`, with the
  flux zero off the beam line; two emitting cells at 1 : 3 seen from a
  point detector; and the energy identity to `1e-5` everywhere.
- k-eigenvalue: `sigma_s = 0` gives every generation `k = nu sigma_f /
  sigma_a` to `1e-4`; the two-group infinite medium within 4 standard
  errors of the closed form; a double replay of a two-material lattice
  with vacuum and reflecting walls (each row within `1e-4`); `k` rising
  with the cube's side as leakage falls; sites inside the box, entropy
  near `log2` of the mesh, and bit-identical sites on 1 and 10 threads.
- S_N: a double sweep at every order and both closures (`phi` and `psi`
  within `1e-5`); the manufactured solution with and without scattering to
  `1e-5`; the balance identity to `1e-6` and the converged balance to
  `1e-5`; the solution's symmetry under the cube's reflections and axis
  swaps; the flux `q / sigma_t` deep in a thick absorber; and an anisotropic
  source equal in every direction matching the isotropic one.
- Diffusion: a dense double solve per group at every limiter and wall (`E`
  within `1e-5`, face flux within `1e-4`); energy conserved to `1e-5` over
  many steps; backward-Euler decay `E / (1 + c sigma_a dt)^n` and growth `n
  dt q` from a uniform source to `1e-6`; a Gaussian pulse's variance growth
  `2 D dt` per step to `1e-4` and its peak against the exact discrete
  solution (a `40^3` Fourier sum) to `1e-5`; `|F| <= c E` with the LP and
  Larsen limiters where the unlimited flux exceeds it, and `E >= 0`
  everywhere.
- Precedence: for each operation, a clean input, an out-of-range one, a
  non-finite one and both together return `OK`, `RANGE`, `NONFINITE`,
  `NONFINITE`.
- Concurrency: four threads run every operation twice on private data and
  compare the runs bit for bit (the TSan build runs it under the race
  detector).

Hardware (`transport_hw`):

- Create and guards: `NULL`s, a bad mode, bad split shares, short outputs,
  misaligned offsets, outputs over inputs and over each other (the summary
  included), and a private buffer in each slot of every operation in CPU
  and HETERO mode.
- GPU parity: every operation, three photon sources, against the CPU
  outputs (rays and diffusion to `1e-5`, photons, k and S_N to their
  replay bounds), plus two S_N slabs, 40 x 36 x 4 with its face planes in
  threadgroup memory and 96 x 88 x 4 with them in device memory, each
  matching the CPU's `phi` and leakage to `1e-5`.
- Status parity: the synchronous GPU and HETERO statuses and the
  encoder's summary code for clean, range, non-finite and mixed inputs.
- Private buffers: the minimal and a mid-size scene with every buffer
  private.
- HETERO: fixed shares 0.01 and 0.99 (both sides get work), then 66
  calls of the adaptive split, so each shape crosses a 64-call
  recalibration, each output against the CPU's.
- One command buffer with every encoder at 4-byte offsets: diffusion feeds
  the S_N source, two S_N encodes continue one iteration, the S_N flux
  becomes the ray grid, and `0xA5` canaries around each output stay
  untouched.
- The diffusion iteration budget: a 24 x 20 x 16 step that needs more
  than 128 PCG iterations, so the first guess of 64 falls short and the
  call reruns; `E` matches the CPU's to `1e-5` with no step capped, a
  second call on the learned budget gives the same bits, and at
  `max_iters = 5` the CPU and GPU both report 2 capped steps and 10
  iterations.
- Four threads sharing one engine across all operations, under TSan in the
  TSan build.

## 5. CPU, GPU and HETERO

Each operation at its largest `bm vs` shape, through the engine created in
each mode: medians of 7 CPU calls and of 31 GPU and HETERO calls, after 3,
3 and 70 warm-up calls, so HETERO has passed its first 64-call window.
Diffusion takes 7 calls after 3 in every mode, each from the same initial
field. The plan columns show what HETERO ran on the last timed call.

| Operation | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | GPU / HETERO | CPU / HETERO | HETERO plan | GPU : CPU items |
|---|---|---:|---:|---:|---:|---:|---|---|
| Ray optical depth | `4194304x64` | 187.227 | 9.404 | 9.396 | 1.001x | 19.926x | GPU alone | 4194304 : 0 rays |
| Photon transport | `2097152x64` | 637.706 | 58.913 | 54.560 | 1.080x | 11.688x | split | 1925152 : 172000 photons |
| k-eigenvalue | `524288x4` | 165.160 | 20.619 | 20.595 | 1.001x | 8.019x | GPU alone | 524288 : 0 histories |
| S_N sweep | `64x64x64x80` | 15.094 | 22.132 | 12.001 | 1.844x | 1.258x | split | 29 : 51 directions |
| Diffusion step | `96x96x96x4` | 323.751 | 123.121 | 123.207 | 0.999x | 2.628x | GPU alone | 884736 : 0 cells |

The CPU engine's S_N sweep, four directions per NEON vector, beats the
GPU alone at `64^3x80` (15.1 ms against 22.1 ms) and the 10-thread GCD
base of section 6 (35.3 ms); HETERO gives the CPU 51 of the 80 directions
and finishes in 12.0 ms. Photons split 92 : 8 for 8% over the GPU alone.
For rays the planner kept the GPU alone in this run; an earlier run of the
same library split them 95 : 5 and took 8.93 ms against 9.37 ms. The
k-eigenvalue and the diffusion step run on the GPU alone in HETERO mode by
design. The CPU diffusion step is the weak spot: at 324 ms it is 2.5 times
slower than the 10-thread GCD PCG of section 6, and HETERO never uses it.

## 6. `bm vs` head to head

Six cases at four sizes each, `bm vs <case> --cold --reps 3`: three hot
samples per side after five warm-up samples, sides alternating, then
three cold samples per side, each a single call after 100 us asleep, once
our pool's threads have stopped spinning. Apple ships no transport
library, so the base is the fastest passing of the candidates that do the
same work with Apple's libraries or plain threads:

- rays: a 10-thread GCD voxel walk that never allocates in a timed call,
  and that walk with `exp` from vForce over each block of rays;
- photons, k-eigenvalue and S_N: the same zero-malloc GCD walk, history or
  direction-parallel sweep (photon flux into one private grid per thread,
  summed at the end);
- diffusion: that GCD PCG, the same with vDSP vector operations,
  Accelerate's sparse conjugate gradients with a diagonal preconditioner
  on the symmetric 7-point matrix, and MPSGraph's while-loop PCG at
  optimization levels 1 and 0, run and compiled, each waited on a shared
  event. MPSGraph is skipped where its measured footprint would pass the
  6 GiB cap.

Both sides are checked against a double-precision reference before timing,
from seed 143:

- rays: `tau` and `T` within `1e-5` relative L2 (each value within `1e-4`)
  of a double walk, and the ratio-tracking mean and the Woodcock hit count
  within 4 standard errors of exact `T`;
- photons: flux within `1e-4` relative L2 and every tally within `1e-4` of
  a double replay of the same draws, and the energy identity within
  `1e-5`;
- k-eigenvalue: the first generation within `1e-3` of a double replay,
  every generation's `k` within 5 standard errors (plus `1e-3`) of it, and
  every resampled site in a fuel cell;
- S_N: `phi` within `1e-5` of a double sweep; diffusion: `E` within `1e-4`
  of a double PCG.

The photon, k-eigenvalue and S_N cases carry their state from call to
call, as a power iteration or a source iteration does, so both sides see
the same sequence of inputs. Every diffusion call steps the same initial
field: carried over, the field settles within about 15 calls, after which
a step needs no PCG iteration and both sides would time only its setup.
Sizes read `rays x grid` and `photons x grid`
(a cubic grid of that edge), `histories x generations`, `nx x ny x nz x
directions` for S_N and `nx x ny x nz x steps` for diffusion.

The verifier itself is checked: `bm vs <case> --quick --corrupt ours` and
`--corrupt base` write a NaN into the first output of that side before its
check. All 12 runs (6 cases, 2 sides) fail the check, name the side, and
exit 1.

#### `transport.hetero.ray_tau.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Ours M rays/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `262144x64` | `10c.gcd` | 10.547 | 1.317 | **8.01x** | 10.506 | 1.089 | 9.64x | 199 | pass | 2.48 |
| `1048576x64` | `10c.gcd` | 42.251 | 2.417 | **17.48x** | 42.198 | 3.514 | 12.01x | 434 | pass | 2.48 |
| `2097152x64` | `10c.gcd+vforce` | 85.872 | 4.615 | **18.61x** | 83.498 | 4.951 | 16.86x | 454 | pass | 3.08 |
| `4194304x64` | `10c.gcd` | 169.396 | 9.378 | **18.06x** | 168.942 | 9.416 | 17.94x | 447 | pass | 3.72 |

Errors against double at `4194304x64`:

- base: `tau rel=1.4e-07 T rel=3.7e-08 max=8.5e-06 ratio z=-1.28 hit z=-0.97 vs f64 (all 16777216)`
- ours: `tau rel=6.2e-08 T rel=3.2e-08 max=3.0e-06 ratio z=-1.28 hit z=-0.97 vs f64 (all 16777216)`

#### `transport.hetero.mc_radiative.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Ours M photons/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `131072x64` | `10c.gcd` | 32.658 | 3.669 | **8.90x** | 32.429 | 4.278 | 7.58x | 36 | pass | 4.30 |
| `524288x64` | `10c.gcd` | 113.475 | 12.249 | **9.26x** | 113.571 | 12.256 | 9.27x | 43 | pass | 4.30 |
| `1048576x64` | `10c.gcd` | 254.348 | 25.942 | **9.80x** | 254.183 | 25.930 | 9.80x | 40 | pass | 4.84 |
| `2097152x64` | `10c.gcd` | 629.484 | 58.952 | **10.68x** | 628.928 | 58.882 | 10.68x | 36 | pass | 5.87 |

Errors against double at `2097152x64`:

- base: `flux rel=3.8e-06 tally rel=2.2e-07 balance=0.0e+00 vs f64 replay (all 262160)`
- ours: `flux rel=2.8e-06 tally rel=2.6e-07 balance=0.0e+00 vs f64 replay (all 262160)`

#### `gpu.transport.mc_keff.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Ours M histories/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `65536x8` | `10c.gcd` | 47.625 | 6.155 | **7.74x** | 47.603 | 6.149 | 7.74x | 85 | pass | 6.78 |
| `131072x8` | `10c.gcd` | 89.111 | 11.184 | **7.97x** | 89.942 | 11.125 | 8.08x | 94 | pass | 6.78 |
| `262144x8` | `10c.gcd` | 175.290 | 21.161 | **8.28x** | 176.146 | 21.145 | 8.33x | 99 | pass | 6.32 |
| `524288x4` | `10c.gcd` | 175.133 | 20.668 | **8.47x** | 172.770 | 20.595 | 8.39x | 101 | pass | 6.69 |

Errors against double at `524288x4`:

- base: `gen0 rel=3.7e-07 k z=2.07 off-fuel=0 vs f64 replay (all 1572880)`
- ours: `gen0 rel=5.9e-07 k z=0.44 off-fuel=0 vs f64 replay (all 1572880)`

#### `gpu.transport.sn_sweep.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Ours M cell-directions/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `32x32x32x24` | `10c.gcd` | 1.368 | 1.393 | **0.98x** | 1.442 | 1.407 | 1.03x | 2259 | pass | 4.25 |
| `48x48x48x24` | `10c.gcd` | 5.017 | 4.471 | **1.12x** | 5.468 | 4.448 | 1.23x | 2375 | pass | 4.25 |
| `64x64x64x24` | `10c.gcd` | 13.826 | 10.773 | **1.28x** | 13.513 | 10.766 | 1.26x | 2336 | pass | 4.25 |
| `64x64x64x80` | `10c.gcd` | 35.328 | 22.156 | **1.59x** | 35.363 | 22.144 | 1.60x | 3786 | pass | 4.25 |

Errors against double at `64x64x64x80`:

- base: `phi rel=5.3e-07 max=4.5e-06 vs f64 (all 262144)`
- ours: `phi rel=5.6e-07 max=6.2e-06 vs f64 (all 262144)`

#### `transport.hetero.sn_sweep.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Ours M cell-directions/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `32x32x32x24` | `10c.gcd` | 1.371 | 0.870 | **1.58x** | 2.480 | 1.750 | 1.42x | 3614 | pass | 4.71 |
| `48x48x48x24` | `10c.gcd` | 5.065 | 2.354 | **2.15x** | 5.500 | 4.800 | 1.15x | 4510 | pass | 4.71 |
| `64x64x64x24` | `10c.gcd` | 13.465 | 6.196 | **2.17x** | 13.517 | 10.799 | 1.25x | 4062 | pass | 4.71 |
| `64x64x64x80` | `10c.gcd` | 35.303 | 15.044 | **2.35x** | 35.255 | 22.134 | 1.59x | 5576 | pass | 4.71 |

Errors against double at `64x64x64x80`:

- base: `phi rel=7.0e-07 max=8.2e-06 vs f64 (all 262144)`
- ours: `phi rel=6.7e-07 max=8.0e-06 vs f64 (all 262144)`

#### `gpu.transport.fld_step.f32`

| Size | Base | Base (ms) | Ours (ms) | Ratio | Cold base (ms) | Cold ours (ms) | Cold ratio | Ours M cell-steps/s | Check | Load |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `32x32x32x8` | `10c.gcd+vdsp` | 38.283 | 17.461 | **2.19x** | 41.860 | 17.448 | 2.40x | 15 | pass | 2.15 |
| `48x48x48x8` | `10c.gcd+vdsp` | 78.393 | 34.621 | **2.26x** | 84.909 | 34.637 | 2.45x | 26 | pass | 2.14 |
| `64x64x64x8` | `mpsg.exl1.ev` | 158.153 | 74.204 | **2.13x** | 157.998 | 73.601 | 2.15x | 28 | pass | 2.18 |
| `96x96x96x4` | `10c.gcd` | 129.425 | 123.042 | **1.05x** | 129.655 | 123.261 | 1.05x | 29 | pass | 2.14 |

Errors against double at `96x96x96x4`:

- base: `E rel=1.5e-06 max=5.3e-07 vs f64 (all 1769472)`
- ours: `E rel=1.5e-06 max=5.2e-07 vs f64 (all 1769472)`

Rays and photons are the GPU's best cases: one thread per ray or photon
and no synchronization, 8x to 18.6x the base hot. Each k-eigenvalue
generation (transport, fission bank, 64-bit scan, resampling) stays on the
GPU in one command buffer, 7.7x to 8.5x.

S_N on the GPU alone is the narrow case: 0.98x to 1.59x hot. Each
direction is one threadgroup that must take the planes `i + j + k = p`
in order, so a 24-direction sweep of a `32^3` grid is 24 threadgroups,
about one per GPU core, each stepping through 94 planes with a barrier
between planes, four times per call. At `32^3` the base's 10 threads
finish in 1.37 ms; the same base has measured from 1.37 to 2.6 ms on this
machine at that size. More directions give the GPU more threadgroups: 80
directions at `64^3` reach 1.59x. The whole-machine engine hands the CPU
a share of the directions and wins at every size, 1.58x to 2.35x hot.

The cold columns of the three HETERO cases time the GPU alone. Each run
starts a fresh engine, and its three cold samples fall on the planner's
GPU-alone probe calls, the 5th to 12th of every 64. Cold S_N under HETERO
still beats the base, 1.15x to 1.59x.

Diffusion runs 2.1x to 2.3x up to `64^3` against the fastest base, which
at `64^3` is MPSGraph's compiled PCG at optimization level 1. At `96^3`
the lead is 1.05x: there each PCG iteration streams the vectors and
coefficients of 1.8 million unknowns from memory on either side, and the
CPU's 229 GB/s is close to the GPU's 247 GB/s.

## 7. 20-shape random survey (`seed = 143`)

Twenty shapes drawn by Python `random.Random(143)`: four ray, four
diffusion and three of each other case. Ray, photon and history counts are
log-uniform (2^17 to 2^22 rays, 2^16 to 2^21 photons, 2^15 to 2^19
histories, with grids of 32, 48, 64 or 96 and 2 to 8 generations); S_N
draws 24 to 64 cells per axis and 24, 48 or 80 directions, diffusion 24 to
96 cells per axis and 2 to 8 steps. Each row is one `bm vs <case> --size
<shape>` run; peak is the process footprint from `/usr/bin/time -l`.
Times are hot medians.

| Case | Shape | Fastest base | Base (ms) | Ours (ms) | Ratio | Check | Peak (GB) |
|---|---|---|---:|---:|---:|---|---:|
| `gpu.transport.sn_sweep.f32` | `48x64x60x24` | `10c.gcd` | 8.356 | 7.768 | **1.08x** | pass | 0.16 |
| `gpu.transport.fld_step.f32` | `60x61x70x5` | `10c.gcd+vdsp` | 94.048 | 50.009 | **1.88x** | pass | 0.41 |
| `gpu.transport.sn_sweep.f32` | `34x51x43x24` | `10c.gcd` | 3.463 | 3.064 | **1.13x** | pass | 0.14 |
| `gpu.transport.fld_step.f32` | `55x65x49x6` | `10c.gcd+vdsp` | 80.909 | 41.669 | **1.94x** | pass | 0.35 |
| `transport.hetero.sn_sweep.f32` | `64x54x37x80` | `10c.gcd` | 17.214 | 5.423 | **3.17x** | pass | 0.15 |
| `gpu.transport.mc_keff.f32` | `218596x3` | `10c.gcd` | 52.818 | 6.766 | **7.81x** | pass | 0.17 |
| `transport.hetero.sn_sweep.f32` | `26x56x54x24` | `10c.gcd` | 2.756 | 1.675 | **1.65x** | pass | 0.14 |
| `transport.hetero.sn_sweep.f32` | `60x46x40x48` | `10c.gcd` | 9.309 | 4.619 | **2.02x** | pass | 0.15 |
| `gpu.transport.mc_keff.f32` | `186313x6` | `10c.gcd` | 103.979 | 11.588 | **8.97x** | pass | 0.16 |
| `transport.hetero.ray_tau.f32` | `1578288x64` | `10c.gcd` | 64.595 | 3.558 | **18.15x** | pass | 0.33 |
| `gpu.transport.fld_step.f32` | `40x93x88x6` | `10c.gcd` | 141.356 | 66.563 | **2.12x** | pass | 0.51 |
| `transport.hetero.mc_radiative.f32` | `84768x32` | `10c.gcd` | 7.368 | 0.921 | **8.00x** | pass | 0.13 |
| `gpu.transport.sn_sweep.f32` | `33x52x25x24` | `10c.gcd` | 2.501 | 1.734 | **1.44x** | pass | 0.13 |
| `gpu.transport.fld_step.f32` | `81x44x71x6` | `10c.gcd` | 86.626 | 54.324 | **1.59x** | pass | 0.42 |
| `transport.hetero.ray_tau.f32` | `445957x64` | `10c.gcd` | 17.710 | 1.066 | **16.62x** | pass | 0.18 |
| `transport.hetero.mc_radiative.f32` | `669296x32` | `10c.gcd` | 57.927 | 6.087 | **9.52x** | pass | 0.13 |
| `gpu.transport.mc_keff.f32` | `402957x5` | `10c.gcd` | 169.819 | 19.977 | **8.50x** | pass | 0.21 |
| `transport.hetero.ray_tau.f32` | `722780x96` | `10c.gcd` | 41.383 | 2.443 | **16.94x** | pass | 0.23 |
| `transport.hetero.ray_tau.f32` | `877334x48` | `10c.gcd` | 28.280 | 1.614 | **17.52x** | pass | 0.24 |
| `transport.hetero.mc_radiative.f32` | `122203x32` | `10c.gcd` | 11.772 | 1.333 | **8.83x** | pass | 0.13 |

20 of 20 pass the check on both sides, and ours is faster in 20 of 20.
Ratio min 1.08x, median 5.49x, max 18.15x. The largest peak footprint is
0.51 GB.

The closest row is the GPU-alone S_N sweep at `34x51x43x24`, 1.13x here
and 0.94x in an earlier survey run on the same S_N code, where the base
took 2.89 ms instead of 3.46 ms. Of its 126 planes, 34 hold more than 1024
cells (up to 1293), so each of those takes two passes of the 1024-thread
group. At `33x52x25x24` no plane passes 1024 cells. The whole-machine
sweep runs `34x51x43x24` in 1.66 ms, 1.86x the base.

## 8. 30-second holds

Each operation runs back to back for 30 seconds at its largest `bm vs`
shape (HETERO for rays, photons and one S_N row, the GPU for the rest),
from a fresh state with no warm-up. Early and late are the median call
times of the first and last 5 seconds; retention is early over late, so
100% means no slowdown.

| Workload | Shape | Mode | Calls in 30 s | Early 5 s (ms) | Late 5 s (ms) | Median (ms) | Retention | Throughput |
|---|---|---|---:|---:|---:|---:|---:|---|
| Ray optical depth | `4194304x64` | HETERO | 3228 | 8.932 | 9.374 | 9.353 | 95.3% | 448 M rays/s |
| Photon transport | `2097152x64` | HETERO | 526 | 56.901 | 56.012 | 56.599 | 101.6% | 37 M photons/s |
| k-eigenvalue | `524288x4` | GPU | 1456 | 20.623 | 20.616 | 20.614 | 100.0% | 102 M histories/s |
| S_N sweep | `64x64x64x80` | GPU | 1356 | 22.134 | 22.129 | 22.130 | 100.0% | 3791 M cell-directions/s |
| S_N sweep | `64x64x64x80` | HETERO | 2206 | 11.942 | 11.901 | 11.910 | 100.3% | 7043 M cell-directions/s |
| Diffusion step | `96x96x96x4` | GPU | 244 | 122.976 | 123.250 | 123.222 | 99.8% | 29 M cell-steps/s |

Only the rays slow down: from 8.93 ms in the first 5 seconds to 9.37 ms
in the last, with a 30-second median of 9.35 ms. Every other operation
holds within 2% from start to end.

## 9. Limits

- One global majorant per call. Woodcock tracking costs `sigma_major`
  times the path length in tentative points, so a few dense cells in a
  thin medium slow every ray and photon; there is no per-region majorant
  grid.
- Scattering is isotropic in the k-eigenvalue and S_N solvers; only the
  photon solver has Henyey-Greenstein, with `|g| <= 0.99`.
- The S_N sweep has vacuum walls only and plain source iteration, with no
  diffusion synthetic acceleration: with `sigma_s / sigma_t` near 1 it
  needs many sweeps, and `tol` only stops it early.
- The k-eigenvalue has no fission matrix or flux tallies, one energy
  group structure per call, and no delayed neutrons.
- Diffusion groups are independent and `D` is frozen at the start of each
  step; there is no material energy equation (the caller folds emission
  into `q`).
- The GPU adds photon flux and the S_N scalar flux with float atomics in
  whatever order threads arrive, so their last bits can change between
  runs; the other GPU outputs reduce in a fixed order. The CPU and the GPU
  agree to rounding, not bit for bit.
- A history stops after `2^20` tentative collisions, a photon also after
  `max_events` real ones; both count in `info.events` and as surviving
  weight.
