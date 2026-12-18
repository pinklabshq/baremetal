# Satellite astrodynamics (`astro`)

`astro` propagates, targets, screens, and fits satellite orbits in float32 on the 10 performance cores (NEON), on the Metal GPU, or on both at once over unified memory. It covers five operations: universal-variable Kepler propagation with an optional state transition matrix, gravity-field propagation with J2/J3/J4, C₂₂/S₂₂ and drag, Izzo's Lambert solver, conjunction screening with collision probability, and batch orbit determination. The header is `include/baremetal/astro.h`, included by `include/baremetal/baremetal.h`. Like the rest of `libbaremetal.dylib`, it links only Foundation, Metal, IOKit, CoreFoundation, libobjc and libSystem. It calls no Accelerate, MPS, MPSGraph, BNNS or vForce.

Every figure below was measured on an Apple M4 Pro (`Mac16,7`, 10 performance and 4 efficiency cores, 20-core GPU, 24 GiB unified memory, macOS 27.2).

## API

| Operation | CPU | GPU and whole machine | Inputs → outputs |
| --- | --- | --- | --- |
| Kepler | `bm_cpu_astro_kepler_f32` | `bm_gpu_astro_kepler_f32`, `_encode` | state, dt → state, optional 6x6 STM |
| Gravity-field propagation | `bm_cpu_astro_propagate_f32` | `bm_gpu_astro_propagate_f32`, `_encode` | state, optional ballistic coefficient → state |
| Lambert | `bm_cpu_astro_lambert_f32` | `bm_gpu_astro_lambert_f32`, `_encode` | r1, r2, tof → v1, v2 |
| Conjunction screening | `bm_cpu_astro_conjunction_f32` | `bm_gpu_astro_conjunction_f32`, `_encode` | primary and catalog states → per-primary events (catalog index, TCA, miss, Pc, relative speed) |
| Batch orbit determination | `bm_cpu_astro_batch_od_f32` | `bm_gpu_astro_batch_od_f32`, `_encode` | epoch guesses, observations, stations → epoch states, optional 6x6 covariance and fit statistics |

A `bm_gpu_astro` context runs in one of four modes:

- `BM_ASTRO_GPU` runs every call on the GPU.
- `BM_ASTRO_CPU` runs every call on the CPU.
- `BM_ASTRO_AUTO` sends small calls without private buffers to the CPU and everything else to the GPU.
- `BM_ASTRO_HETERO` splits a call between the two.

CPU and HETERO reject `MTLStorageModePrivate` buffers with `BM_ERR_ARG`; GPU and AUTO run them on the GPU at every size, including a single item. Passing `info = NULL` skips the summary reduction and the timestamp wait. The `_encode` functions record into a caller's command buffer without committing it. They take scratch from a pool gated by one `MTLSharedEvent` per slot, register no completion handlers, accept any 4-byte-aligned offset, and can write a 4-float summary whose last float is 0 (OK), 1 (non-finite) or 2 (range error). Every pipeline is compiled at runtime from MSL with `MTLMathModeSafe`, and each threadgroup width is checked against the pipeline's limit before dispatch.

Input errors follow the library convention. A malformed descriptor or argument is `BM_ERR_ARG`. An out-of-range value is `BM_ERR_RANGE`, which covers a plunge below half the reference radius, a Lambert time of flight below the minimum for `revs`, more events than `max_events`, and a station index outside the table. A non-finite input or result is `BM_ERR_NONFINITE`, which outranks a range error. Items that fail are zeroed; the rest of the batch is still computed.

## How each operation works

### 1. Kepler

The solver works in the universal anomaly χ, which covers elliptic, parabolic and hyperbolic orbits with one equation: √μ·dt = r0·U1 + σ0·U2 + U3, with σ0 = r0·v0/√μ. For an elliptic orbit it first removes whole periods from dt, so a span of many revolutions costs the same as a short one. It then runs Laguerre-Conway iterations (order 5). The Stumpff functions c2 and c3 come from a 10-term series when |αχ²| < 1 and from half-angle forms otherwise, so neither branch cancels near z = 0. The Lagrange coefficients f, g, ḟ and ġ give (r1, v1). The optional 6x6 state transition matrix is analytic: it differentiates f, g, ḟ and ġ through the implicit function χ(r0, v0), and adds back the χ of the removed periods.

The CPU path runs each item in double across the performance cores and converts to float32 once, on output. The GPU kernel runs one item per thread in float32.

The tests check every item against a classical eccentric- or hyperbolic-anomaly propagator in double:

| Check | Threshold |
| --- | --- |
| CPU position and velocity, rel_l2 | < 1e-6 |
| f·ġ − ḟ·g − 1 | < 1e-12 in double |
| Energy and angular momentum drift | < 2e-6 |
| Eccentricity vector | < 5e-6 |
| Propagating forward, then back by the same dt | < 2e-6 |
| STM against central differences | < 1e-4 relative |
| det(STM) − 1 | within float32 rounding bound (symplectic inverse) |
| GPU Lagrange identity | < 1e-4 |

`bm vs` measures our output at rel_l2 1.1e-6 against the double reference on every element.

### 2. Gravity-field propagation

The force model is:

- central gravity
- J2, J3 and J4 zonal harmonics
- C₂₂ and S₂₂ tesseral harmonics (`c22`, `s22`) in a frame rotating at ω
- exponential atmospheric drag on the velocity relative to a co-rotating atmosphere, −½·Bc·ρ(h)·|w|·w

Two fixed-step integrators are available. Yoshida's fourth-order symplectic composition (drift-kick-drift) is for conservative fields. RK4 is chosen automatically when drag is on. Position and velocity are carried as float32 hi + lo pairs: each increment is added with TwoSum and renormalised, so rounding does not build up over thousands of steps. The CPU runs four satellites per NEON vector; the GPU runs one per thread with the whole trajectory in registers.

The tests compare 67 satellites over 400 steps against a double reference of the same scheme, in three field configurations (zonal, plus tesseral, plus drag):

| Check | Threshold |
| --- | --- |
| rel_l2 | < 1e-5 |
| Drift of the Jacobi integral E − ω·h_z | < 2e-6 |
| h_z drift for axisymmetric fields | < 2e-6 |
| With drag | every satellite's Jacobi energy must fall |

A 30-orbit run of an inclined eccentric orbit reproduces the J2 secular rates:

| Rate | Agreement with theory |
| --- | --- |
| Nodal regression | within 1% |
| Apsidal advance | within 2% |

`bm vs` measures our GPU output at rel_l2 1.2e-6 after 512 steps against the double Yoshida reference. The uncompensated float32 baselines sit at 2.2e-5.

### 3. Lambert

This is Izzo's 2015 algorithm. It non-dimensionalises time of flight to T(x, λ), picks Izzo's initial guess for x, and runs third-order Householder iterations. Near x = 1 it switches to the Lancaster/Battin series (hypergeometric ₂F₁), and in the middle it uses Lagrange's form. It supports prograde and retrograde transfers and 0 to 32 revolutions with the left or right branch; with revs > 0 it first finds the minimum-time x by Halley iterations. The GPU path computes the transfer plane from an FMA-exact cross product of the inputs, and λ from s(s − c) = r1·r2·cos²(θ/2). Both choices stay accurate within a degree of 180°, where 1 − c/s and the normalised cross product cancel.

The tests check:

- every solution by propagating (r1, v1) for tof with the independent Kepler reference, at 0, 1 and 2 revolutions and both branches
- that retrograde transfers have h_z < 0
- a 179° Hohmann-like transfer, whose Δv must match the vis-viva value within 2e-5 and be tangential
- that an infeasible revs = 3 returns `BM_ERR_RANGE` with zeroed velocities

On the GPU, 8192 random transfers at 0 and 1 revolutions must match the CPU's v1 and v2 to rel_l2 1e-4. `bm vs` measures our v1 and v2 at 2.3e-7 and 2.5e-7 against the double reference.

### 4. Conjunction screening

Screening runs in four steps:

1. Propagate every primary and catalog object as a two-body orbit to n_intervals + 1 equally spaced times. On the GPU that is one thread per object and sample.
2. Store each interval's cubic Bézier hull as a bounding sphere.
3. For each pair, skip it if the perigee/apogee shells are farther apart than the threshold. Otherwise test the interval spheres, and for each surviving interval find the closest approach of the cubic Hermite relative trajectory: five samples, then Newton on d/ds|P(s)|².
4. For pairs whose minimum falls below the threshold, compute the collision probability. This is Foster's isotropic 2D Gaussian over the hard-body disk, reduced to a radial integral of the scaled Bessel I0 and taken by 64-point Gauss-Legendre over the window where the exponent is within 50 of its minimum. Tiny probabilities keep their relative accuracy.

The GPU screen kernel tiles 8 primaries against 256 catalog objects per threadgroup, staging the primaries' spheres in threadgroup memory. A finalize kernel sorts each primary's events by catalog index in threadgroup memory, so the output is deterministic and matches the CPU's order.

The CPU tests use a brute-force double screen over every pair and interval, with catalog objects built to pass near a primary at a chosen time. They require:

- the same event set, in the same order (100% recall and precision)
- miss distance within 1e-5 km and TCA within 0.01 s
- Pc within 1e-5 relative of an independent Chan series
- cleared unused slots
- `BM_ERR_RANGE` on overflow and negative sigma

Two crossing circular orbits check the geometry exactly: TCA within 0.05 s, miss within 2 m, relative speed within 1e-3. On the GPU, positions come from a float32 two-body solution, which is good to about 3e-6 of the orbit radius (about 20 m in LEO). Miss distances therefore agree with the double screen to 20 m, and a pair whose miss lies that close to the threshold may land on either side of it.

### 5. Batch orbit determination

Each satellite's epoch state is fitted by Levenberg-Marquardt to ground-station range, range-rate, azimuth and elevation, scaled per satellite (distances by r0, times by √(r0³/μ)). Every residual's Jacobian is the measurement partial times the analytic Kepler transition matrix, so one universal-variable solve per observation gives both the prediction and its derivatives. The step solves (JᵀJ + λ·diag(JᵀJ))·dx = Jᵀr by Cholesky. A step is accepted only if the cost falls; otherwise λ grows by 10. The fit stops when the accepted cost falls by less than tol·cost or a rejected step raises it by no more than rounding. The covariance is (JᵀJ)⁻¹ at the solution, scaled back to the caller's length and time.

On the GPU one 32-thread simdgroup fits one satellite. Its threads split the observations and accumulate the 21 unique normal-matrix terms, the gradient and the cost. `simd_sum` then reduces them, and the 6x6 system is solved by Cholesky.

The tests check:

- noiseless data recovers the truth to rel_l2 < 1e-6
- the cost after max_iter = 1..10 never rises
- the covariance is symmetric positive definite and within 1e-3 of the covariance from a central-difference Jacobian
- angles-only and range-only data converge
- a bad station index returns `BM_ERR_RANGE`

On the GPU, states agree with the CPU to 1e-4. The covariance agrees to 5e-2, which is the float32 conditioning of JᵀJ.

### Whole-machine split (`BM_ASTRO_HETERO`)

HETERO encodes the GPU's share of a call, commits it, runs the rest on the CPU pool in the same call, and spins on a `MTLSharedEvent` until the GPU is done. The split point is rounded to a 128-byte boundary of every output array, so the two sides never write the same cache line. Conjunction screening is not split; it runs on the GPU.

Per operation and shape, the context keeps three things:

- a moving estimate of GPU throughput, CPU throughput and launch latency, read from GPU timestamps on the first 16 calls and on every 64th call after that
- the balanced GPU share those rates predict
- a recent wall time for each path: CPU alone, GPU alone and split

A balanced share below 10% runs the call on the CPU, and one above 92% on the GPU. Inside that range the rate model can still lose. A small CPU slice runs the pool below its full rate, and a GPU slice too small to fill the GPU takes about as long as the whole call. Every fourth calibration call therefore runs the faster side alone, and the split is used only if it is at least 15% faster.

That comparison has to see both paths at the same GPU clock. After the GPU sits idle, for example while a CPU-only workload runs, both paths take up to three times longer until its clock comes back up. So the path in use keeps a moving average of its last few calls, a probe of the other path replaces that path's value, and the choice is revisited only right after a probe. While a split is in use the single side is probed every 16th call; while a single side is in use the split is probed every 64th call.

On the M4 Pro the GPU runs these operations 8 to 33 times faster than the 10 CPU cores, so at the benchmark sizes HETERO settles on GPU-only calls. Run back to back against a `BM_ASTRO_GPU` context, it matches it within 1%:

| Shape | GPU mode (ms) | HETERO (ms) |
| --- | ---: | ---: |
| `kepler 1048576` | 0.506 | 0.508 |
| `prop 4096x256` | 0.278 | 0.279 |
| `prop 16384x256` | 0.672 | 0.673 |
| `prop 65536x128` | 1.142 | 1.143 |
| `lambert 1048576` | 0.565 | 0.565 |

Forced splits from `bm_gpu_astro_set_split` show why. A CPU share of 1–5% speeds up only propagation: by 9% at 4096x256 (0.281 against 0.309 ms) and by 4% or less at the larger shapes, short of the 15% the policy requires. Kepler and Lambert only get slower.

| Shape | GPU only | 0.99 | 0.98 | 0.97 | 0.95 | 0.90 | 0.80 | CPU only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kepler 1048576` | 0.537 | 0.608 | 0.625 | 0.763 | 0.882 | 1.635 | 3.285 | 16.017 |
| `prop 4096x256` | 0.309 | 0.281 | 0.282 | 0.284 | 0.306 | 0.293 | 0.559 | 2.359 |
| `prop 16384x256` | 0.668 | 0.678 | 0.690 | 0.666 | 0.662 | 1.016 | 1.917 | 9.320 |
| `prop 65536x128` | 1.139 | 1.136 | 1.147 | 1.112 | 1.098 | 1.878 | 3.737 | 18.615 |
| `lambert 1048576` | 0.568 | 0.616 | 0.694 | 0.769 | 0.925 | 1.848 | 3.692 | 18.601 |

## Benchmarks

`bm vs <case>` races our call against every baseline that has a form of the same computation, and keeps the fastest one that passes its check. All buffers are allocated before timing, timed calls pass `info = NULL`, and every output element of both sides is checked against a pure-double reference. A failed check, on either side, makes `bm vs` exit 1; all 12 `--corrupt ours|base` probes do. The baselines are:

- `gcd10.f64`: the same algorithm in double, written for this comparison, run on 10 threads with `dispatch_apply` and no allocation in the timed loop
- `gcd10.f32`: the same in float32 where the algorithm has a float32 form (Kepler, propagation, Lambert)
- `mpsg.*`: MPSGraph versions of Kepler (unrolled universal-variable iterations), propagation (unrolled Yoshida steps) and Lambert (unrolled Householder iterations). Each runs with and without a separate input-staging graph (`ex`) and with and without `MTLSharedEvent` waiting (`.ev`).

Conjunction screening and batch orbit determination have no reasonable graph form (data-dependent event lists, per-satellite Cholesky with step rejection), so they race the GCD baseline only. The OD baseline uses the same analytic transition matrix for its Jacobian.

Each table was run with `--cold`, with the repetitions and sweeps listed above it. "Hot" is the median of back-to-back calls, "cold" follows an idle pause, and the ratio is baseline time over ours. The sweep column gives the range of hot ratios across the sweeps.

### `astro.hetero.kepler_solve.f32`

Shape: N items. Run with `--cold --reps 5 --sweeps 3`; load average 2.7–2.9.

| Shape | Fastest baseline | Baseline hot (ms) | Ours hot (ms) | Hot ratio | Sweep ratios | Baseline cold (ms) | Ours cold (ms) | Cold ratio | Ours accuracy | Check |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| `65536` | `gcd10.f32` | 0.609 | 0.141 | 4.33x | 2.670-4.519 | 0.603 | 0.136 | 4.44x | 1.15e-06 | pass |
| `262144` | `gcd10.f32` | 2.373 | 0.192 | 12.39x | 5.570-12.579 | 2.368 | 0.206 | 11.52x | 1.11e-06 | pass |
| `524288` | `gcd10.f32` | 4.693 | 0.437 | 10.74x | 4.460-12.107 | 4.695 | 1.056 | 4.45x | 1.11e-06 | pass |
| `1048576` | `gcd10.f32` | 9.331 | 0.491 | 19.01x | 8.459-19.075 | 9.345 | 0.776 | 12.04x | 1.11e-06 | pass |

### `astro.hetero.propagate_j4.f32`

Shape: N satellites x steps of 20 s, J2/J3/J4, Yoshida4. Run with `--cold --reps 5 --sweeps 3`; load average 2.5–5.1.

| Shape | Fastest baseline | Baseline hot (ms) | Ours hot (ms) | Hot ratio | Sweep ratios | Baseline cold (ms) | Ours cold (ms) | Cold ratio | Ours accuracy | Check |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| `4096x256` | `gcd10.f32` | 6.525 | 0.411 | 15.88x | 15.521-17.210 | 6.517 | 1.033 | 6.31x | 6.97e-07 | pass |
| `16384x256` | `gcd10.f32` | 26.032 | 0.666 | 39.10x | 27.165-39.769 | 25.999 | 1.100 | 23.63x | 6.96e-07 | pass |
| `32768x256` | `gcd10.f32` | 52.005 | 1.165 | 44.66x | 44.562-44.990 | 51.983 | 1.174 | 44.26x | 6.96e-07 | pass |
| `65536x128` | `gcd10.f32` | 51.684 | 1.148 | 45.00x | 30.216-45.181 | 51.711 | 1.157 | 44.69x | 2.93e-07 | pass |

### `gpu.astro.propagate_j4.f32`

Shape: N satellites x steps of 20 s, J2/J3/J4, Yoshida4. Run with `--cold --reps 5 --sweeps 3`; load average 3.7–9.1.

| Shape | Fastest baseline | Baseline hot (ms) | Ours hot (ms) | Hot ratio | Sweep ratios | Baseline cold (ms) | Ours cold (ms) | Cold ratio | Ours accuracy | Check |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| `4096x512` | `gcd10.f32` | 13.041 | 0.475 | 27.44x | 19.471-27.554 | 13.061 | 0.767 | 17.04x | 1.21e-06 | pass |
| `16384x512` | `gcd10.f32` | 52.148 | 1.256 | 41.50x | 41.509-41.864 | 52.096 | 1.269 | 41.04x | 1.21e-06 | pass |
| `32768x512` | `gcd10.f64` | 102.531 | 2.240 | 45.78x | 45.610-45.866 | 102.779 | 2.250 | 45.68x | 1.21e-06 | pass |
| `65536x256` | `gcd10.f64` | 102.095 | 2.203 | 46.35x | 46.064-46.534 | 102.599 | 2.254 | 45.53x | 7.15e-07 | pass |

### `astro.hetero.lambert.f32`

Shape: N transfers, zero revolutions. Run with `--cold --reps 5 --sweeps 3`; load average 4.9–5.6.

| Shape | Fastest baseline | Baseline hot (ms) | Ours hot (ms) | Hot ratio | Sweep ratios | Baseline cold (ms) | Ours cold (ms) | Cold ratio | Ours accuracy | Check |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| `65536` | `gcd10.f32` | 0.623 | 0.251 | 2.48x | 2.294-3.722 | 0.622 | 0.266 | 2.34x | 2.27e-07, 2.48e-07 | pass |
| `262144` | `gcd10.f32` | 2.436 | 0.211 | 11.54x | 11.397-11.971 | 2.430 | 0.226 | 10.77x | 2.27e-07, 2.48e-07 | pass |
| `524288` | `gcd10.f32` | 4.862 | 0.440 | 11.04x | 9.915-11.118 | 4.837 | 1.206 | 4.01x | 2.26e-07, 2.47e-07 | pass |
| `1048576` | `gcd10.f32` | 9.692 | 0.566 | 17.11x | 12.091-17.491 | 9.671 | 0.878 | 11.01x | 2.26e-07, 2.48e-07 | pass |

### `gpu.astro.conjunction.f32`

Shape: primaries x catalog objects, 64 intervals over a 3000 s window, 10 km threshold, at most 64 events per primary. Run with `--cold --reps 3 --sweeps 2`; load average 9.2–16.3.

| Shape | Fastest baseline | Baseline hot (ms) | Ours hot (ms) | Hot ratio | Sweep ratios | Baseline cold (ms) | Ours cold (ms) | Cold ratio | Ours accuracy | Check |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| `256x16384` | `gcd10.f64` | 19.893 | 2.866 | 6.94x | 6.902-6.984 | 23.539 | 2.857 | 8.24x | 5517 events (0 in band), max miss diff 10.4 m | pass |
| `512x32768` | `gcd10.f64` | 78.577 | 10.416 | 7.54x | 7.249-8.294 | 80.561 | 10.393 | 7.75x | 11076 events (0 in band), max miss diff 11.7 m | pass |
| `1024x32768` | `gcd10.f64` | 140.553 | 19.645 | 7.16x | 7.004-7.464 | 138.525 | 19.646 | 7.05x | 11222 events (1 in band), max miss diff 9.8 m | pass |
| `2048x65536` | `gcd10.f64` | 534.930 | 77.365 | 6.91x | 6.689-7.097 | 541.107 | 77.459 | 6.99x | 23054 events (1 in band), max miss diff 12.7 m | pass |

### `gpu.astro.batch_od.f32`

Shape: satellites x observations from 6 stations, at most 20 iterations. Run with `--cold --reps 5 --sweeps 3`; load average 5.6–9.0.

| Shape | Fastest baseline | Baseline hot (ms) | Ours hot (ms) | Hot ratio | Sweep ratios | Baseline cold (ms) | Ours cold (ms) | Cold ratio | Ours accuracy | Check |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| `256x64` | `gcd10.f64` | 12.364 | 1.098 | 11.26x | 11.185-11.416 | 12.370 | 1.573 | 7.86x | 1.40e-07, 4.75e-05 | pass |
| `1024x64` | `gcd10.f64` | 47.357 | 3.304 | 14.33x | 14.283-14.653 | 47.352 | 3.348 | 14.14x | 1.47e-07, 4.79e-05 | pass |
| `4096x64` | `gcd10.f64` | 189.682 | 11.274 | 16.82x | 16.652-16.747 | 187.667 | 11.264 | 16.66x | 1.48e-07, 4.90e-05 | pass |
| `8192x64` | `gcd10.f64` | 382.604 | 21.807 | 17.55x | 17.188-17.840 | 383.732 | 21.738 | 17.65x | 1.45e-07, 5.23e-05 | pass |

The MPSGraph versions pass their checks but are not competitive here. At 1M items, the fastest Kepler graph takes 30 ms against 9.5 ms for `gcd10.f32`, and the fastest Lambert graph takes 21 ms against 9.7 ms. A graph of a fixed-count iteration is a long chain of small element-wise kernels, and each one makes a full pass over memory. For propagation each step unrolls into dozens of nodes, and the graph costs about 0.8 ms per step whatever the batch size: 194–199 ms for 256 steps and 397–400 ms for 512.

Cold Kepler and Lambert at 524288 and 1048576 run 1.5–3× slower than hot: after an idle pause the first call waits for the GPU to raise its clock. The ratios still stay above 4×.

## Survey

Twenty shapes drawn with Python's `random.Random(137)`, odd item counts, run with `bm vs <case> --size <shape> --reps 3`:

| # | Case | Shape | Fastest baseline | Baseline (ms) | Ours (ms) | Ratio | Ours accuracy | Check |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | `astro.hetero.kepler_solve.f32` | `175881` | `gcd10.f32` | 1.600 | 0.436 | 3.67x | 1.12e-06 | pass |
| 2 | `astro.hetero.kepler_solve.f32` | `290413` | `gcd10.f32` | 2.621 | 0.648 | 4.04x | 1.11e-06 | pass |
| 3 | `astro.hetero.kepler_solve.f32` | `530015` | `gcd10.f32` | 4.751 | 0.388 | 12.24x | 1.11e-06 | pass |
| 4 | `astro.hetero.kepler_solve.f32` | `441465` | `gcd10.f32` | 4.040 | 0.380 | 10.63x | 1.11e-06 | pass |
| 5 | `astro.hetero.propagate_j4.f32` | `16611x96` | `gcd10.f32` | 9.805 | 0.472 | 20.79x | 1.81e-07 | pass |
| 6 | `astro.hetero.propagate_j4.f32` | `36005x160` | `gcd10.f32` | 35.672 | 0.839 | 42.50x | 4.33e-07 | pass |
| 7 | `astro.hetero.propagate_j4.f32` | `4661x192` | `gcd10.f32` | 5.565 | 0.333 | 16.70x | 5.69e-07 | pass |
| 8 | `gpu.astro.propagate_j4.f32` | `62971x448` | `gcd10.f64` | 172.087 | 3.656 | 47.06x | 9.47e-07 | pass |
| 9 | `gpu.astro.propagate_j4.f32` | `25111x384` | `gcd10.f64` | 59.276 | 1.536 | 38.60x | 7.20e-07 | pass |
| 10 | `gpu.astro.propagate_j4.f32` | `59011x448` | `gcd10.f64` | 161.131 | 3.453 | 46.66x | 9.46e-07 | pass |
| 11 | `astro.hetero.lambert.f32` | `596379` | `gcd10.f32` | 5.530 | 0.529 | 10.44x | 2.26e-07, 2.47e-07 | pass |
| 12 | `astro.hetero.lambert.f32` | `242863` | `gcd10.f32` | 2.263 | 0.634 | 3.57x | 2.27e-07, 2.49e-07 | pass |
| 13 | `astro.hetero.lambert.f32` | `547929` | `gcd10.f32` | 5.059 | 0.497 | 10.17x | 2.26e-07, 2.47e-07 | pass |
| 14 | `astro.hetero.lambert.f32` | `645065` | `gcd10.f32` | 5.951 | 0.583 | 10.21x | 2.26e-07, 2.47e-07 | pass |
| 15 | `gpu.astro.conjunction.f32` | `1261x31609` | `gcd10.f64` | 157.974 | 23.616 | 6.69x | 10775 events, max dmiss 12.4 m | pass |
| 16 | `gpu.astro.conjunction.f32` | `205x49945` | `gcd10.f64` | 63.939 | 7.775 | 8.22x | 16598 events, max dmiss 11.1 m | pass |
| 17 | `gpu.astro.conjunction.f32` | `253x53909` | `gcd10.f64` | 78.145 | 9.819 | 7.96x | 17888 events, max dmiss 12.5 m | pass |
| 18 | `gpu.astro.batch_od.f32` | `8181x96` | `gcd10.f64` | 558.291 | 29.159 | 19.15x | 1.68e-07, 5.29e-05 | pass |
| 19 | `gpu.astro.batch_od.f32` | `1359x64` | `gcd10.f64` | 62.561 | 4.230 | 14.79x | 1.52e-07, 4.67e-05 | pass |
| 20 | `gpu.astro.batch_od.f32` | `7533x48` | `gcd10.f64` | 258.438 | 20.097 | 12.86x | 1.72e-07, 5.66e-05 | pass |

All 20 shapes pass their checks, and ours is faster on all 20. The geometric mean ratio is 12.84x, from 3.57x to 47.06x.

Each survey run takes only three samples per side after 10–15 ms of warm-up, so the GPU is often still at a low clock. Shapes 1, 2 and 12 ran GPU-only at about three times the per-item time of the default-size tables, and their ratios are lower for that reason. The conjunction case sizes each primary's event slots from the shape: 64 at the default sizes and for shape 15, 256 for shapes 16 and 17.

## Thermal holds

Each workload below ran for 30 s back to back on one context with `info = NULL`. The table gives each 5-second window's throughput (work over the summed call time) and the p50 and p95 call times over the whole hold. "Kept" is the last window's throughput over the first's. After each hold, one more call's output is checked against the CPU path, or for OD against the true states.

| Workload | Calls | Errors | Mean throughput | p50 (ms) | p95 (ms) | Per-window throughput (0–5 s … 25–30 s) | Kept | Accuracy after the hold | Check |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| `hetero.kepler_solve 1048576` | 56,379 | 0 | 1.971 Gsolves/s | 0.508 | 0.534 | 1.958 / 1.971 / 1.976 / 1.974 / 1.97 / 1.974 | 1.008 | kepler rel_l2 vs cpu 1.611e-06 | pass |
| `hetero.propagate_j4 32768x256` | 25,350 | 0 | 7.088 Gsat-steps/s | 1.163 | 1.188 | 7.091 / 7.09 / 7.086 / 7.095 / 7.084 / 7.085 | 0.999 | propagate rel_l2 vs cpu 5.794e-07 | pass |
| `hetero.lambert 1048576` | 50,747 | 0 | 1.774 Gsolves/s | 0.565 | 0.597 | 1.77 / 1.772 / 1.775 / 1.775 / 1.776 / 1.775 | 1.003 | lambert v1 rel_l2 vs cpu 2.195e-07 | pass |
| `gpu.conjunction 1024x32768` | 1,438 | 0 | 1.608 Gpairs/s | 20.838 | 20.981 | 1.609 / 1.609 / 1.607 / 1.608 / 1.607 / 1.609 | 1.000 | conjunction events cpu 14698 gpu 14698 | pass |
| `gpu.batch_od 4096x64` | 2,658 | 0 | 362.9 kfits/s | 11.277 | 11.463 | 362.7 / 363 / 362.9 / 362.8 / 362.7 / 363.1 | 1.001 | od rel_l2 vs truth 1.572e-07 | pass |

## Verification

- Release, Debug, ASan+UBSan and TSan builds compile with `-Wall -Wextra -Werror` and no warnings.
- `include/baremetal/astro.h` and `include/baremetal/baremetal.h` pass `clang -std=c11 -pedantic -Wall -Wextra -Werror -fsyntax-only`.
- `otool -L` on `libbaremetal.dylib` lists Foundation, Metal, IOKit, CoreFoundation, libobjc and libSystem only, and `nm -u` shows no Accelerate, MPS, BNNS or vDSP symbol.
- `tests/check_streaming.sh` finds no SVE instruction outside streaming mode in the library, `bm` or `test_astro`.
- `test_astro` and `test_astro hw` pass in all four builds. Under TSan they include 4 CPU threads and 4 callers sharing one GPU, HETERO and `_encode` handle.
- All 12 `bm vs --corrupt ours|base` probes, two per case, exit 1.
- `bm info` prints the same bytes as on the base commit.

## Limits

- Conjunction screening on the GPU propagates in float32. Miss distances agree with the double screen to about 20 m in LEO, so an event whose miss lies within that distance of the threshold can be kept by one side and dropped by the other. `bm vs` checks events that both sides keep and accepts disagreements only inside that band; the default-size runs reported 0 or 1 such events among 5,500–23,000, and the survey shapes 0 to 3 among 10,800–17,900.
- The GPU covariance from batch OD agrees with the CPU's to 5e-2, the float32 conditioning of JᵀJ. Fitted states agree to 1e-4.
- A Lambert transfer whose angle is within about 1e-6 rad of 0° or 180° on the GPU (1e-12 on the CPU) has no defined plane. That item returns zero velocities and the call returns `BM_ERR_RANGE`.
- HETERO does not split conjunction screening.

## Reproducing

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
ctest --test-dir build -LE hw            # CPU and validation
ctest --test-dir build -L hw -R astro    # GPU, HETERO, _encode, private buffers
./build/bm vs astro.hetero.kepler_solve.f32 --cold --reps 5 --sweeps 3
./build/bm vs astro.hetero.propagate_j4.f32 --cold --reps 5 --sweeps 3
./build/bm vs gpu.astro.propagate_j4.f32 --cold --reps 5 --sweeps 3
./build/bm vs astro.hetero.lambert.f32 --cold --reps 5 --sweeps 3
./build/bm vs gpu.astro.conjunction.f32 --cold --reps 3 --sweeps 2
./build/bm vs gpu.astro.batch_od.f32 --cold --reps 5 --sweeps 3
```
