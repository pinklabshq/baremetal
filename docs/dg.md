# High-Order Nodal Discontinuous Galerkin Spectral Element Engine (`dg`)

`include/baremetal/dg.h` provides a 3D high-order nodal discontinuous
Galerkin spectral element method (DG-SEM) on hexahedra: the sum-factorized
curvilinear volume operator, a matrix-free symmetric interior-penalty (SIPG)
Poisson/Helmholtz operator with a Jacobi-preconditioned conjugate gradient
solve, a first-order acoustics time stepper (LSERK4), a split-form
compressible Euler time stepper (SSP-RK3) with a modal shock sensor and
artificial viscosity, and the nodal-modal Legendre filter with the
Persson-Peraire smoothness indicator. Each operation runs on the CPU, on the
GPU, or on the whole machine (`BM_DG_HETERO`), which splits elements across
both or runs a solve on whichever side is faster for the shape. Under it
there are 10-thread normal-mode NEON loops and Metal kernels compiled at
runtime under `MTLMathModeSafe`. `libbaremetal.dylib` links no Apple compute
framework.

Machine for every number below: Apple M4 Pro (`Mac16,7`), 10 performance
and 4 efficiency cores, 20-core GPU, 24 GiB LPDDR5X, macOS 27.2
(`26B123`). The streaming reference is 229 GB/s for the CPU (`bm mem`,
10 threads).

## 1. API

### Data

Polynomial order `p` runs from 1 to 7. An element carries `(p + 1)^3` nodes
at the tensor-product Gauss-Lobatto-Legendre (GLL) points; node
`n = (k (p + 1) + j) (p + 1) + i` sits at `(xi_i, xi_j, xi_k)`. Every array
is float32 and element major:

| Array | Shape | Contents |
|---|---|---|
| field | `[n_elem, n_comp, (p+1)^3]` | nodal values per component |
| geometry | `[n_elem, 10, (p+1)^3]` | rows `3a + b`: `J a^a_b = J d(xi_a)/d(x_b)`; row 9: `J` |
| SIPG `kappa` | `[n_elem]` | piecewise-constant diffusivity |
| acoustic material | `[n_elem, 2]` | `rho, c` per element |
| sensor | `[n_elem]` | `S_e` |

`bm_dg_geometry_f32` computes the geometry from node coordinates in
double, with the metric terms in Kopriva's conservative curl form so the
discrete metric identities hold (section 3). `bm_dg_gll_f64` and
`bm_dg_legendre_f64` return the GLL nodes, weights, differentiation matrix
and the Legendre Vandermonde matrix and its inverse.

The coupled operators (SIPG, acoustics, Euler) run on a structured brick of
`nex x ney x nez` elements, element `e = (ez ney + ey) nex + ex`; the `+xi`
face of an element meets the `-xi` face of its neighbour node for node.
Each axis is periodic or has one boundary condition on both of its walls:
Dirichlet for SIPG, free (`p = 0`), rigid (`v . n = 0`) or absorbing for
acoustics, rigid (slip) or absorbing (outflow) for Euler.

### Operations

| Operation | CPU | GPU and whole machine | `_encode` |
|---|---|---|---|
| Volume terms of linear advection | `bm_cpu_dg_volume_rhs_f32` | `bm_gpu_dg_volume_rhs_f32` | `bm_gpu_dg_volume_rhs_f32_encode` |
| SIPG apply | `bm_cpu_dg_sipg_apply_f32` | | |
| SIPG Jacobi-PCG solve | `bm_cpu_dg_sipg_solve_f32` | `bm_gpu_dg_sipg_solve_f32` | `bm_gpu_dg_sipg_solve_f32_encode` |
| Acoustic right-hand side | `bm_cpu_dg_acoustic_rhs_f32` | `bm_gpu_dg_acoustic_rhs_f32` | `bm_gpu_dg_acoustic_rhs_f32_encode` |
| Acoustic LSERK4 steps | `bm_cpu_dg_acoustic_step_f32` | `bm_gpu_dg_acoustic_step_f32` | `bm_gpu_dg_acoustic_step_f32_encode` |
| Euler right-hand side | `bm_cpu_dg_euler_rhs_f32` | `bm_gpu_dg_euler_rhs_f32` | `bm_gpu_dg_euler_rhs_f32_encode` |
| Euler SSP-RK3 steps | `bm_cpu_dg_euler_step_f32` | `bm_gpu_dg_euler_step_f32` | `bm_gpu_dg_euler_step_f32_encode` |
| Modal filter and sensor | `bm_cpu_dg_modal_filter_f32` | `bm_gpu_dg_modal_filter_f32` | `bm_gpu_dg_modal_filter_f32_encode` |

Each takes a parameter block with a matching `*_params_check`. The volume
operator takes `n_comp` (1 to 8) and a constant advection velocity. The
solve takes the brick, its lengths, the boundary conditions, `lambda`, the
penalty factor, `max_iters` and `tol` (`tol = 0` runs exactly `max_iters`
iterations). The acoustic stepper takes the flux (central or exact
upwind), `dt` and `n_steps`. The Euler stepper takes `gamma`, the split
form (Kennedy-Gruber or Pirozzoli), the surface flux (Rusanov or HLL),
`dt`, `n_steps` and the artificial viscosity ramp (`av_max`, `s0`,
`kappa`). The filter takes `alpha`, the order `s`, the cutoff mode and the
component the sensor reads.

Every operation returns `BM_OK`, `BM_ERR_ARG` for malformed arguments,
`BM_ERR_NONFINITE` when an input holds a NaN or infinity, and
`BM_ERR_RANGE` when a finite input leaves the range its operation states:
`|u| <= 1e15`, `|J a^a_b| <= 1e8`, `J` in `[1e-18, 1e12]`, coefficients in
`[1e-6, 1e6]`, Euler density and pressure at least `FLT_MIN` (the GPU
flushes subnormals to zero, so a normal float is the floor on every
path). Inputs are checked in full on every path, `BM_ERR_NONFINITE` wins
over `BM_ERR_RANGE` across all of them, and the time steppers treat each
stage state as an input, so CPU, GPU and HETERO return the same status for
the same call. The steppers stop at the first stage that fails; outputs are
unspecified after an error.

`bm_dg_info`, when passed, reports the elements each side ran, the PCG
iterations or time steps, the converged flag or event count, the final
relative residual, operation totals (integrals, energies, conserved
totals, extremes) and the GPU time. A non-NULL `info` makes GPU paths wait
for timestamps, so timed loops pass `NULL`.

### Modes and buffers

`bm_gpu_dg_create` takes a mode: `BM_DG_CPU`, `BM_DG_GPU`,
`BM_DG_HETERO`, or `BM_DG_AUTO` (the CPU below a work threshold, the GPU
above it and for private buffers). CPU and HETERO reject a private buffer
in any slot with `BM_ERR_ARG`; GPU, AUTO and all seven `_encode` calls
accept private and shared buffers at any 4-byte-aligned offset.
`bm_gpu_dg_set_split(ctx, f)` fixes HETERO's GPU share to `f` in `(0, 1)`;
`f = 0` restores adaptive calibration. HETERO splits the volume operator,
the filter and the two right-hand sides by element. The solve and the time
steps run whole on one side, whichever ran the shape faster; a fixed `f`
keeps them on the GPU.

Each `_encode` call checks bounds, overlaps and pipeline limits and
allocates its scratch before it opens an encoder on the caller's command
buffer, so a failed call leaves the buffer as it was. It may write an
optional six-word summary: elements, 0, status (`0` ok, `1`
`NONFINITE`, `2` `RANGE`), iterations or steps, the float bits of the
residual, and events. Scratch returns to a per-slot pool through
`MTLSharedEvent` signals; the engine installs no completion handler.
Outputs may not overlap inputs, except the in-place `u` of the solve and
the steppers and `u_out == u` in the filter.

## 2. How it runs

### CPU (`src/cpu_dg.c`)

Each operator is compiled once per order `p`, so the `(p + 1)`-long
contractions unroll into NEON register arithmetic with no loop overhead.
Elements split evenly across the performance cores (at least 4 per
thread), each thread on its own scratch slot. A volume evaluation loads
the nine metric terms of a node once, forms the three contravariant
fluxes, and differentiates each along its own axis. Face terms read the
neighbour's face nodes directly through the brick indexing. The PCG runs
as passes over the elements (apply, update, direction) whose per-part
partial dot products are summed in double and merged in part order, so the
result does not depend on scheduling. The steppers keep the
LSERK4 residual or the SSP-RK3 stage state in scratch and check every
stage state as the next stage's input.

### GPU (`src/gpu_dg.m`)

One thread per node; a threadgroup holds as many whole elements as fit in
256 threads, and `p` is a function constant, so each order gets its own
pipeline with the loops unrolled. A volume kernel writes the contravariant
fluxes of its nodes to threadgroup memory, waits at one barrier, and each
node then takes three `(p + 1)`-long dot products along its three lines:
`O((p + 1)^4)` work per element, the sum-factorized cost. The acoustic and
Euler kernels add the surface terms in the same dispatch: each face node
reads its neighbour's trace from device memory, so a whole right-hand
side is one dispatch. A Runge-Kutta stage is also one dispatch: the kernel
evaluates the right-hand side and applies the stage update, reading one
state buffer and writing the other, so no element sees a neighbour's
updated trace. The Euler kernel computes the two-point split-form fluxes
`F#(u_n, u_m)` along each line from threadgroup memory, and the modal
sensor and artificial viscosity of the element in the same pass.

Every kernel reports input and output flags (`NONFINITE`, `RANGE`) with
a SIMD-group OR into one atomic word each. Between stages a one-thread
gate dispatch stops all later work once a flag is set, so a failing run
costs no more than its first failing stage. Reductions (integrals,
energies, PCG dot products) accumulate in a float pair with its own integer
exponent: each term enters as mantissa and exponent, the pair rescales to
the larger exponent, and a compensated add keeps about 48 bits. Sums of
squares of values near `FLT_MAX` therefore cannot overflow. Threadgroups
combine through SIMD shuffles into per-threadgroup partials that one more
dispatch merges the same way.

On the GPU the SIPG solve is matrix free and never leaves the device: an
operator dispatch applies `A` (volume and face terms of the SIPG form), a
scalar dispatch computes `alpha`, `beta` and the convergence test from the
partials, and writes the next iteration's threadgroup counts into an
indirect argument buffer, zero once converged. Every later dispatch of the
solve runs through `dispatchThreadgroupsWithIndirectBuffer`, so a converged
solve costs only empty dispatches and the CPU never waits between
iterations. The argument buffer is zeroed when the solve is set up and when
validation fails early.

### Whole machine (`BM_DG_HETERO`)

HETERO splits the elements of the volume operator, the filter and the
right-hand sides: the GPU takes `[0, split)` in one command buffer while the
calling thread runs `[split, n)` on the CPU engine, and the split falls on
an element boundary whose outputs start on a fresh 128-byte line, so the two
sides never write the same cache line. The split comes from measured rates,
per shape: each window of 64 calls runs the split 4 times (the first waits
for GPU timestamps and refits both rates as an EMA), the GPU alone 8 times,
the CPU alone 4 times when its rate puts it in reach, and then the fastest
of the three plans. The split balances the two sides' predicted times,
`f = (W / r_cpu - t_launch) / (W (1 / r_gpu + 1 / r_cpu))` for `W` units of
work, clamped to `[0.05, 0.97]` and moved only when it changes by 2% or
more; `f <= 0` runs the CPU alone.

A PCG iteration or a Runge-Kutta stage depends on all of the previous one,
so splitting a solve or a time step by element would need a CPU-GPU handoff
every stage. HETERO instead runs each such call whole on one side and picks
the side per shape. A new shape starts on the GPU. In each window of 64
calls, the fourth to sixth calls probe the other side when that side's last
time is unknown or within 25% of the current side's, and the probe takes
over when it is at least 3% faster. A call is timed only when the call
before it ran on the same side, and a side's time is the fastest of its last
four timed calls: a GPU woken after a stretch of CPU calls took 12 to 32 ms,
then 5.6 to 6.3 ms, then its steady 4.2 ms on the SIPG solve below. The
losing side's time ages by 5% per window, so it is tried again after a
while. The first window always probes the CPU; on Euler at 2048 elements,
`p = 3`, 16 steps those three calls cost 34 to 128 ms each against 5.6 ms on
the GPU.

## 3. Mathematics

### GLL basis and sum factorization

On `[-1, 1]` the `p + 1` GLL nodes are the endpoints and the roots of
`P_p'`, found by Newton iteration in double; the weights are
`w_i = 2 / (p (p + 1) P_p(xi_i)^2)`. GLL quadrature integrates every
polynomial of degree up to `2p - 1` exactly. The Lagrange basis `l_j` on
these nodes gives the differentiation matrix `D_ij = l_j'(xi_i)`; its
diagonal is set to the negative sum of the rest of its row, so `D` maps a
constant to zero up to the rounding of one row sum.

In 3D the basis is `phi_n(xi, eta, zeta) = l_i(xi) l_j(eta) l_k(zeta)`,
so the derivative along `xi` of a nodal field `u` is

    (D_xi u)_{ijk} = sum_m D_im u_{mjk},

one `(p + 1)`-long dot product per node along its own line. A volume
evaluation needs three such derivatives, `3 (p + 1)^4` multiply-adds per
element, instead of the `(p + 1)^6` of a dense element matrix: at `p = 6`
that is 7203 against 117649, 16 times less. Differentiation is exact for
every polynomial of degree at most `p` per axis, because such a polynomial
is its own nodal interpolant.

### Curvilinear volume terms and free-stream preservation

With contravariant metric terms `J a^a` (`a = xi, eta, zeta`), the
strong-form volume term of advection `u_t + div(a u) = 0` is

    r = -(1 / J) sum_a D_a ((J a^a . a) u).

For a constant state it is `-(u / J) sum_a D_a (J a^a . a)`, which is zero
exactly when the discrete metric identities `sum_a D_a (J a^a_b) = 0` hold
for each `b`. The cross-product form `J a^a = X_eta x X_zeta` does not
satisfy them on curved elements. The conservative curl form

    J a^a_n = -x_a . curl_xi(X_l grad_xi X_m),  (n, m, l) cyclic,

does: each `J a^a_n` is a discrete curl, and the discrete divergence of a
discrete curl vanishes because `D_xi` and `D_eta` act on different indices
and commute. `bm_dg_geometry_f32` evaluates it with the same `D`, so a
constant state stays constant on warped meshes up to rounding (section 4).

### SIPG

On an affine brick the SIPG form is

    a(u, v) = (kappa grad u, grad v) + (lambda u, v)
            - <{kappa grad u} . n, [v]> - <{kappa grad v} . n, [u]>
            + <sigma [u], [v]>,

with `sigma = penalty (p + 1)^2 max(kappa-, kappa+) / h` on each face,
integrated by GLL quadrature on volumes and faces. Each term is a tensor
product of 1D mass and derivative matrices, so `A u` costs `O((p + 1)^4)`
per element like the volume operator. The two consistency terms are each
other's transpose, so `A` is symmetric; for a large enough penalty the
penalty term dominates the consistency terms on every face and `A` is
positive definite. The preconditioner is the exact diagonal of `A`,
computed per node in closed form from its volume and face terms.

The manufactured solution `u = sin(pi x) sin(pi y) sin(pi z)` on `[0, 1]^3`
with `u = 0` walls is analytic, so its best approximation in degree `p`
converges exponentially in `p` at fixed mesh, and SIPG is quasi-optimal in
the energy norm. Section 4 measures the drop.

### Acoustics

`q = (p, v)` obeys `p_t + rho c^2 div v = 0`, `rho v_t + grad p = 0`. Each
face node solves the Riemann problem between its two traces exactly: with
impedances `Z = rho c`,

    p*   = (Z+ p- + Z- p+ + Z- Z+ (v_n- - v_n+)) / (Z- + Z+),
    v_n* = (Z- v_n- + Z+ v_n+ + p- - p+) / (Z- + Z+),

and the surface term corrects the interior flux toward that state. With
central fluxes on a periodic affine mesh the GLL-weighted energy
`E = 1/2 sum J w (p^2 / (rho c^2) + rho |v|^2)` is conserved exactly by the
semi-discrete scheme (summation by parts of `D` with the GLL mass); the
upwind flux adds a face term that is minus a weighted sum of the squared
jumps in `p` and `v_n`, so it only removes energy. LSERK4 is the five-stage,
fourth-order low-storage method of Carpenter and Kennedy.

### Euler

The volume term is in flux-differencing form,

    sum_a 2 sum_m D_a[n][m] F#(u_n, u_m) . (J a^a_n + J a^a_m) / 2,

with a symmetric two-point flux `F#` (Kennedy-Gruber or Pirozzoli). With
`D` of the GLL SBP property, this telescopes, so the scheme conserves mass,
momentum and energy to rounding, and it reduces to the plain derivative of
the flux when `F#` is the arithmetic mean. Rusanov or HLL surface fluxes
are evaluated once per face node pair. The Persson-Peraire indicator of
the density, `S_e = log10(|u - u~|^2 / |u|^2)`, measures the energy in
the top modes; it drives element-local artificial viscosity on the
Legendre modes, `eps_e (1 / J) V (-sum_a k_a (k_a + 1)) V^-1 (J u)`, which
keeps each element's integral, so conservation survives it. SSP-RK3 is the
Shu-Osher three-stage method.

### Modal filter

Per element and component `u_hat = (V^-1 x V^-1 x V^-1) u` gives Legendre
coefficients; each mode `(k_x, k_y, k_z)` is scaled by
`sigma(k_x) sigma(k_y) sigma(k_z)` with
`sigma(k) = exp(-alpha ((k - N_c) / (p - N_c))^s)` above the cutoff `N_c`,
and `u_out = (V x V x V) u_hat`. Each axis is a `(p + 1)`-long contraction,
`O((p + 1)^4)` per element. The norms of the sensor are exact `L2` norms on
the reference cube through the Legendre norms `2 / (2k + 1)`, so Parseval
holds for the indicator.

## 4. Tests (`tests/test_dg.m`)

`test_dg` runs on the CPU engine against double references and exact
solutions; `dg_hw` runs every Metal kernel at every order against the CPU.
The numbers below are from one run on the machine above.

| Property | Measured |
|---|---|
| GLL quadrature, degree `<= 2p - 1`, `p = 1..7` | error `<= 2.2e-16` |
| Volume operator against a double evaluation, `p = 1..7` (warped mesh) | relative error `7.7e-8` to `1.7e-7` |
| Exact differentiation of degree-`p` polynomials, `p = 1..7` | relative error `1.7e-7` to `1.1e-5` |
| Free stream on a sine-warped mesh, `max abs r` for a constant state, `p = 1..7` | `0` to `3.6e-5` (volume), `1.0e-4` at most (Euler) |
| SIPG symmetry `abs(<Au, v> - <u, Av>)` relative to `sum abs(Au_i v_i)`, `p = 1..7` | `2.4e-10` to `1.9e-8` |
| SIPG solve against a dense Cholesky solve of the same operator | relative error `3.4e-7` |
| SIPG `p`-convergence, `2^3` elements, max error, `p = 1..6` | `0.224`, `0.0295`, `1.06e-3`, `1.34e-4`, `6.0e-6`, `6.2e-7` |
| Acoustic energy rate, central flux, periodic and rigid walls, `p = 1, 3, 5, 7` | `abs(dE/dt) <= 4.6e-8` against `E = 3.4` to `31` |
| Acoustic energy rate, upwind flux or absorbing walls | `-0.66` to `-5.7` (strictly negative) |
| Acoustic plane wave, max pressure error, `p = 2, 4, 6` | `0.467`, `0.0149`, `1.86e-4` |
| Acoustic standing wave, central flux, rigid walls, `p = 3, 5` | error `7.97e-3`, `6.82e-5`; energy drift `-2.7e-7`, `-1.5e-6` |
| Euler conservation of mass, momentum and energy, every split form and flux | per-component rate `<= 5.1e-8` against totals `0.09` to `6.7` |
| Euler density wave, max density error, `p = 2, 4, 6` | `0.0293`, `2.53e-4`, `3.12e-5` |
| Isentropic vortex (strength 5) at `t = 1`, max density error, `p = 1, 3, 5` | `0.164`, `0.012`, `6.69e-4` |
| Vortex core density at `t = 1`, `p = 1, 3, 5` (exact `0.49381`) | `0.58594`, `0.48413`, `0.49425` |
| Sod tube with artificial viscosity, smallest density and pressure | `0.111`, `0.0797` (positive) |
| Filter with `alpha = 0` against identity, `p = 1..7` | relative error `1.2e-7` to `1.8e-6` |
| Parseval: nodal `L2` norm against the Legendre coefficient sum, `p = 1..7` | agree to 7 significant digits |
| Smoothness indicator: smooth, discontinuous, zero element (`p = 4`) | `-8.13`, `-2.39`, `-10` (floor) |

The volume free-stream residual is the float rounding of the stored
metric terms: `bm_dg_geometry_f32` satisfies the discrete metric identities
in double, and the float geometry carries `1e-7` relative error per term,
which the derivative multiplies by about `p^2`.

The remaining checks cover statuses and layout: every validator, the
`BM_ERR_NONFINITE` over `BM_ERR_RANGE` order on every array of every
operation, overflow in computed values, 4-caller CPU stress under TSan,
every GPU kernel against the CPU at every order in shared and private
buffers, status and summary parity across CPU, GPU and HETERO, normal-range
`FLT_MIN` inputs, HETERO split fractions from 0.001 to 0.999 and 66 calls of
adaptive recalibration, 70 HETERO calls of each solve and step (the side
each call ran on, and every result against the CPU reference), every encoder
chained into one command buffer with `0xA5` guard canaries at 4-byte
offsets, and 4-caller shared-engine stress.

## 5. CPU, GPU and HETERO

Medians of back-to-back calls, at least 3 s per mode (6 s for the CPU solve
and steppers), `info = NULL`, one engine per mode. The solve and the steps
reset their state before each call, outside the timed region. The plan
column is the last call's: the split's element counts, or how many of 64
further calls ran on the CPU.

| Workload | CPU (ms) | GPU (ms) | HETERO (ms) | HETERO plan (last call) | HETERO / best single | GPU / CPU |
|---|---:|---:|---:|---|---:|---:|
| Volume terms, 16384 x p4 x 4 | 2.031 | 0.739 | 0.686 | 12416 GPU / 3968 CPU elements | 1.08x | 2.75x |
| Filter + sensor, 16384 x p4 x 4 | 2.595 | 3.285 | 1.430 | 6752 GPU / 9632 CPU elements | 1.81x | 0.79x |
| SIPG Jacobi-PCG, 2048 x p3 x 32 iterations | 3.037 | 3.829 | 3.827 | GPU (0 of 64 calls on the CPU) | 0.79x | 0.79x |
| Acoustics, 4096 x p3 x 16 steps | 52.711 | 9.383 | 9.299 | GPU (0 of 64 calls on the CPU) | 1.01x | 5.62x |
| Euler, 2048 x p3 x 16 steps | 52.760 | 5.561 | 5.561 | GPU (0 of 64 calls on the CPU) | 1.00x | 9.49x |

The volume operator and the filter gain from the split. HETERO's volume runs
8% faster than the GPU alone. Its filter runs 1.81x faster than the CPU
alone, because the GPU filter is slower than the CPU's here and the last
call's split handed the CPU 59% of the elements. The steppers run 5 to 10
times faster on the GPU, so HETERO keeps them there. The 10-thread CPU
steppers are the least stable figures: their stage barriers wait for the
slowest thread, and other work on the machine moved them between 32 and 128
ms across runs, while their GPU times moved by at most 4%.

The SIPG row is a miss. HETERO's CPU probe calls ran while other work
held the CPU cores, so HETERO stayed on the GPU. The CPU solve joins its
10 threads about 100 times per call, so a few busy threads from other
programs slow it badly: a trace under similar load measured 46, 17 and
145 ms for the probe calls, and one at a load average of 3.9 measured
8.7 to 10.9 ms, against a steady 2.8 ms when nothing else competes for
the cores. The CPU itself needs no warm-up: after 3 s of GPU-only solves,
its first call took 4.0 to 4.9 ms and its second 2.8 ms. In the 30-second
hold of section 8, run minutes later, HETERO ran the same solve on the
CPU at a 2.936 ms median, 1.45x the GPU alone.

## 6. `bm vs` head to head

`bm vs <case> --cold` on the default sizes. Hot alternates blocks of
back-to-back calls between the two sides; cold times one call per sample,
each after 100 us asleep, 200 samples per side. Before timing, every size
checks all of both sides' outputs against the double replay of the same
operation tape (`rel_l2` at most `1e-5`, `1e-4` for the solve). The
baselines replay the tape on 10-core GCD loops (`gcd.10c`), on Accelerate
(`cblas_sgemm` for the Kronecker-expanded derivatives, vDSP and vForce for
the pointwise work; `.10c` marks a 10-core split), and on MPSGraph in four
builds: the graph or a precompiled `MPSGraphExecutable`, at optimization
level 0 or 1, each waited on through an `MTLSharedEvent` (`.ev`). The
fastest passing baseline races the engine. Our solve and steppers reset
their state by a blit in the same command buffer, inside the timed call.

| Case | Size | Fastest passing baseline | Base hot (ms) | Ours hot (ms) | Hot | Cold |
|---|---|---|---:|---:|---:|---:|
| `dg.hetero.volume_rhs.f32` | `4096x4` | `cblas_sgemm+vdsp+vforce.10c` | 1.006 | 0.365 | **2.75x** | **3.23x** |
| `dg.hetero.volume_rhs.f32` | `8192x4` | `cblas_sgemm+vdsp+vforce.10c` | 1.996 | 0.585 | **3.41x** | **2.96x** |
| `dg.hetero.volume_rhs.f32` | `16384x4` | `cblas_sgemm+vdsp+vforce.10c` | 4.066 | 0.695 | **5.85x** | **3.41x** |
| `dg.hetero.volume_rhs.f32` | `8192x6` | `gcd.10c` | 7.618 | 1.214 | **6.27x** | **4.21x** |
| `dg.hetero.modal_filter.f32` | `4096x4` | `mpsg.L0.ev` | 0.784 | 0.427 | **1.84x** | **1.60x** |
| `dg.hetero.modal_filter.f32` | `8192x4` | `mpsg.exL1.ev` | 2.006 | 0.768 | **2.61x** | **2.63x** |
| `dg.hetero.modal_filter.f32` | `16384x4` | `cblas_sgemm+vdsp+vforce.10c` | 3.923 | 2.208 | **1.78x** | **1.69x** |
| `dg.hetero.modal_filter.f32` | `8192x6` | `mpsg.exL1.ev` | 6.784 | 3.041 | **2.23x** | **2.98x** |
| `gpu.dg.volume_rhs.f32` | `4096x4` | `cblas_sgemm+vdsp+vforce.10c` | 1.008 | 0.607 | **1.66x** | **3.09x** |
| `gpu.dg.volume_rhs.f32` | `8192x4` | `cblas_sgemm+vdsp+vforce.10c` | 1.995 | 0.503 | **3.96x** | **4.73x** |
| `gpu.dg.volume_rhs.f32` | `16384x4` | `gcd.10c` | 4.437 | 0.741 | **5.99x** | **4.34x** |
| `gpu.dg.volume_rhs.f32` | `8192x6` | `gcd.10c` | 7.657 | 1.230 | **6.22x** | **4.78x** |
| `gpu.dg.sipg_solve.f32` | `512x3x32` | `cblas_sgemm+vdsp` | 0.921 | 1.693 | 0.54x | 0.55x |
| `gpu.dg.sipg_solve.f32` | `1024x3x32` | `cblas_sgemm+vdsp` | 1.643 | 2.439 | 0.67x | 0.66x |
| `gpu.dg.sipg_solve.f32` | `2048x3x32` | `cblas_sgemm+vdsp` | 3.171 | 3.843 | 0.82x | 0.84x |
| `gpu.dg.sipg_solve.f32` | `1024x4x32` | `mpsg.exL1.ev` | 3.199 | 3.939 | 0.81x | 0.82x |
| `gpu.dg.acoustic_step.f32` | `1024x3x16` | `cblas_sgemm+vdsp+vforce.10c` | 30.701 | 3.071 | **10.00x** | **10.04x** |
| `gpu.dg.acoustic_step.f32` | `2048x3x16` | `cblas_sgemm+vdsp+vforce.10c` | 53.530 | 5.217 | **10.26x** | **10.22x** |
| `gpu.dg.acoustic_step.f32` | `4096x3x16` | `cblas_sgemm+vdsp+vforce.10c` | 107.345 | 9.367 | **11.46x** | **11.41x** |
| `gpu.dg.acoustic_step.f32` | `1024x5x16` | `cblas_sgemm+vdsp+vforce.10c` | 90.027 | 10.259 | **8.78x** | **8.94x** |
| `gpu.dg.euler_step.f32` | `512x3x16` | `gcd.10c` | 35.570 | 1.833 | **19.40x** | **19.32x** |
| `gpu.dg.euler_step.f32` | `1024x3x16` | `gcd.10c` | 67.138 | 3.065 | **21.91x** | **22.00x** |
| `gpu.dg.euler_step.f32` | `2048x3x16` | `gcd.10c` | 127.214 | 5.658 | **22.48x** | **22.57x** |
| `gpu.dg.euler_step.f32` | `1024x4x16` | `gcd.10c` | 123.370 | 5.747 | **21.47x** | **21.71x** |

20 of 24 sizes win both hot and cold, from 1.60x to 22.57x. The volume
operator wins 1.7x to 6.3x hot, reaching 93% of the CPU streaming rate in
HETERO at 16384 elements. The acoustic and Euler steppers win 8.8x to 22.6x:
each stage is one GPU dispatch, while the baselines run the tape's volume,
face and update operations as separate passes. The four losses are the GPU
solve (0.54x to 0.84x); section 9 explains them. `--corrupt base` and
`--corrupt ours` exit 1 on all six cases (12 of 12).

## 7. 20-shape random survey (`seed = 145`)

Twenty shapes off the default sizes, drawn by Python's
`random.Random(145)`. Each element count is the product of three sides,
from 10 to 32 with `p` from 2 to 7 for the volume operator and the
filter, and from 6 to 16 with `p` from 2 to 5 for the solve and the
steppers, which also draw 16 to 64 iterations or 4 to 16 steps. They run
under the default hot policy. All 20 pass the double checks and 17 win,
from 1.25x to 24.43x; the 3 losses are the GPU solve (0.74x to 0.91x). The
largest peak RSS of any run was 1052 MiB (`/usr/bin/time -l`).

| # | Case | Size | Fastest passing baseline | Base (ms) | Ours (ms) | Speedup |
|---:|---|---|---|---:|---:|---:|
| 1 | `dg.hetero.volume_rhs.f32` | `5980x5` | `cblas_sgemm+vdsp+vforce.10c` | 2.807 | 0.606 | **4.63x** |
| 2 | `dg.hetero.volume_rhs.f32` | `6200x7` | `gcd.10c` | 8.057 | 1.637 | **4.92x** |
| 3 | `dg.hetero.volume_rhs.f32` | `6084x4` | `cblas_sgemm+vdsp+vforce.10c` | 1.493 | 0.491 | **3.04x** |
| 4 | `dg.hetero.volume_rhs.f32` | `4785x4` | `cblas_sgemm+vdsp+vforce.10c` | 1.188 | 0.404 | **2.94x** |
| 5 | `dg.hetero.modal_filter.f32` | `8448x6` | `mpsg.exL0.ev` | 7.052 | 3.093 | **2.28x** |
| 6 | `dg.hetero.modal_filter.f32` | `5832x5` | `mpsg.exL0.ev` | 2.819 | 1.155 | **2.44x** |
| 7 | `dg.hetero.modal_filter.f32` | `3000x6` | `mpsg.L0.ev` | 1.977 | 1.117 | **1.77x** |
| 8 | `dg.hetero.modal_filter.f32` | `4125x2` | `gcd.10c` | 0.300 | 0.240 | **1.25x** |
| 9 | `gpu.dg.volume_rhs.f32` | `4928x5` | `mpsg.exL0.ev` | 2.876 | 0.430 | **6.69x** |
| 10 | `gpu.dg.volume_rhs.f32` | `3080x4` | `cblas_sgemm+vdsp+vforce.10c` | 0.973 | 0.503 | **1.94x** |
| 11 | `gpu.dg.volume_rhs.f32` | `7429x3` | `cblas_sgemm+vdsp+vforce.10c` | 0.925 | 0.457 | **2.02x** |
| 12 | `gpu.dg.sipg_solve.f32` | `2250x4x49` | `mpsg.L0.ev` | 8.899 | 11.331 | 0.79x |
| 13 | `gpu.dg.sipg_solve.f32` | `864x4x30` | `mpsg.L1.ev` | 2.956 | 3.266 | 0.91x |
| 14 | `gpu.dg.sipg_solve.f32` | `882x3x45` | `cblas_sgemm+vdsp` | 2.254 | 3.027 | 0.74x |
| 15 | `gpu.dg.acoustic_step.f32` | `2700x4x14` | `mpsg.L1.ev` | 171.414 | 14.211 | **12.06x** |
| 16 | `gpu.dg.acoustic_step.f32` | `624x3x14` | `cblas_sgemm+vdsp+vforce.10c` | 18.375 | 1.856 | **9.90x** |
| 17 | `gpu.dg.acoustic_step.f32` | `1760x2x10` | `cblas_sgemm+vdsp+vforce.10c` | 19.426 | 2.067 | **9.40x** |
| 18 | `gpu.dg.euler_step.f32` | `810x2x4` | `gcd.10c` | 5.155 | 0.603 | **8.55x** |
| 19 | `gpu.dg.euler_step.f32` | `594x3x5` | `cblas_sgemm+vdsp+vforce.10c` | 17.147 | 0.702 | **24.43x** |
| 20 | `gpu.dg.euler_step.f32` | `1890x2x13` | `gcd.10c` | 26.594 | 2.398 | **11.09x** |

## 8. 30-second holds

Each workload runs back to back for 30 s with `info = NULL`. First / last
divides the median of the first 5 s by the median of the last 5 s. The GPU
solve and steps reset their state by a blit inside the timed call; the
HETERO solve by a `memcpy`, also inside it.

| Workload | Mode | Calls | First 5 s (ms) | Last 5 s (ms) | Median (ms) | First / last | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| Volume terms, 16384 elements, p = 4, 4 components | HETERO | 42574 | 0.689 | 0.685 | 0.685 | 100.5% | 11954 M node-components/s |
| Filter + sensor, 16384 elements, p = 4, 4 components | HETERO | 15802 | 1.653 | 1.866 | 1.644 | 88.6% | 4982 M node-components/s |
| Volume terms, 16384 elements, p = 4, 4 components | GPU | 40452 | 0.743 | 0.742 | 0.743 | 100.2% | 11024 M node-components/s |
| SIPG Jacobi-PCG, 2048 elements, p = 3, 32 iterations | GPU | 7118 | 4.259 | 4.256 | 4.256 | 100.1% | 986 M node-iterations/s |
| SIPG Jacobi-PCG, 2048 elements, p = 3, 32 iterations | HETERO | 9648 | 2.877 | 2.936 | 2.936 | 98.0% | 1428 M node-iterations/s |
| Acoustics upwind, 4096 elements, p = 3, 16 LSERK4 steps | GPU | 3061 | 9.792 | 9.829 | 9.823 | 99.6% | 427 M node-steps/s |
| Euler split form + Rusanov, 2048 elements, p = 3, 16 SSP-RK3 steps | GPU | 5112 | 5.882 | 5.880 | 5.880 | 100.0% | 357 M node-steps/s |

Every GPU workload holds within 0.4%. The HETERO filter ends 13% slower
than it starts: its CPU share is the largest of any split, so other work
on the CPU cores shows in it first (an earlier run of the same hold
measured 96.9%).

## 9. Limits

- **SIPG on the GPU loses to the Kronecker-structured baseline.** The
  baseline's PCG assumes what the `bm vs` case gives it: one `kappa` on an
  affine brick, so `A` is a Kronecker sum and each apply is a few
  GEMMs. The engine accepts a `kappa` per element and does not exploit
  that structure. Measured per iteration at 2048 elements, `p = 3`: the
  operator dispatch takes about 50 us, the first vector update about
  43 us, the second about 21 us and each scalar dispatch about 8 us.
  Most of the vector-update cost is the float-pair reductions (a tree
  per node feeding per-threadgroup partials), and the five dispatches
  per iteration add about 20 us of fixed latency. Reducing several nodes
  per thread before the tree, and folding the scalar steps into the
  vector updates, are the two open changes. On shapes where the
  10-core CPU engine is faster, HETERO now runs the solve there.
- **Float differentiation loses digits as elements get thin.** A
  derivative of an `O(1)` field on an element of width `h` in float32 has
  relative error of about `eps / h`. The first random survey drew element
  counts that split into long bricks with 997, 283 and 859 elements
  along one axis; there both sides missed the `1e-5` check by the same margin
  (relative error `3.0e-4` baseline against `2.5e-4` ours, `5.1e-5`
  against `4.8e-5`, and `2.0e-5` against `2.4e-5`). Element counts that
  cannot split into at most 1024 elements per axis are rejected with
  `BM_ERR_RANGE`.
- **Free stream holds to the rounding of the float geometry.** A
  constant state leaves a volume residual of up to `3.6e-5` (Euler
  `1.0e-4`) on a sine-warped mesh for `p` up to 7. The metric identities
  hold in double and the stored float terms carry their rounding
  (section 4).
- **One mesh family.** Conforming structured bricks of
  `nex x ney x nez` hexahedra, one order `p` for every element, and one
  boundary condition per axis. Curved geometry comes in through the
  node coordinates.
- **HETERO's side choice pays for its probes.** The first window on a
  new solver shape always tries the CPU for three calls; on the Euler
  case that is 34 to 128 ms per call against 5.6 ms on the GPU. A probe
  slowed by other work on the CPU keeps the CPU out until its time ages
  back within 25% of the GPU's, about 24 windows after the slow SIPG
  probe of section 5. The encoders never run on the CPU.
- **The GPU filter is slower than the CPU filter** at 16384 elements,
  `p = 4`, 4 components, so HETERO splits it toward the CPU.
