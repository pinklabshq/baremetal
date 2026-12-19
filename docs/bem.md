# Boundary Element Engine (`bem`)

`include/baremetal/bem.h` solves the Laplace and Helmholtz equations on closed
flat-triangle surfaces with piecewise-constant densities and collocation at
panel centroids. It runs on the 10 performance cores with NEON, on the Metal
GPU, or on both at once (`BM_BEM_CPU`, `BM_BEM_GPU`, `BM_BEM_AUTO`,
`BM_BEM_HETERO`). `libbaremetal.dylib` links no Apple compute framework.

| Operation | CPU | GPU and HETERO |
| --- | --- | --- |
| Dense S and D assembly | `bm_cpu_bem_assemble_f32` | `bm_gpu_bem_assemble_f32`, `_encode` |
| Matrix-free `alpha I + beta S + gamma D` | `bm_cpu_bem_matvec_f32` | `bm_gpu_bem_matvec_f32`, `_encode` |
| Treecode for the same operator | `bm_cpu_bem_fmm_f32` | `bm_gpu_bem_fmm_f32`, `_encode` |
| Restarted GMRES | `bm_cpu_bem_solve_f32` | `bm_gpu_bem_solve_f32`, `_encode` |
| Potential, field, far-field amplitude | `bm_cpu_bem_eval_field_f32` | `bm_gpu_bem_eval_field_f32`, `_encode` |

Laplace uses `G = 1/(4 pi r)` on real float32 arrays. Helmholtz uses
`G = exp(i k r)/(4 pi r)` on interleaved complex float32. Panels are
`[n, 9]` floats, counter-clockwise seen from outside, so
`(v1 - v0) x (v2 - v0)` points out. `bm_bem_gen_icosphere_f32` and
`bm_bem_gen_torus_f32` build watertight test surfaces.

## Panel rule

A float engine cannot integrate `1/r` with a fixed rule when the collocation
point sits on or next to the source panel, so the rule depends on the distance
`d` from the point to the panel centroid and the panel's longest edge `h`:

| Pair | S | D |
| --- | --- | --- |
| Self | exact flat-triangle `1/r` integral, plus an 8-point-per-edge polar rule for `(exp(ikr) - 1)/r` | 0 |
| `d < near_ratio h` (default 3) | exact `1/r` integral plus a 7-point degree-5 rule for the smooth remainder | exact solid angle plus the same remainder rule |
| `d < far_ratio h` (default 10) | 3-point degree-2 rule | 3-point degree-2 rule |
| Farther | centroid rule | centroid rule |

Local coordinates are scaled by `h`. For a neighbour's collocation point they
are built from vertex differences, so the height above a nearly coplanar panel
keeps its float precision. The GPU kernels use the same squared-distance
thresholds and the same rules, so CPU, GPU and HETERO results differ only by
float rounding of one rule. The GPU writes each edge term of the exact
integral as one `log` and one `atan2` where the CPU uses two `asinh` and two
`atan`.

## CPU

`src/cpu_bem.c` runs normal-mode NEON on the performance cores through
`bm_sme_pool_run`. Far loops evaluate four panels per vector with one shared
`sincos`, and partial sums are carried in double per 256-panel block. The
treecode sorts panels by Morton code, builds leaves of 4 to 64 panels, and
stores order-4 Cartesian Taylor moments (35 terms). A source cluster of
radius `r` at distance `d` from a target group is expanded when
`r < theta d`, when `d - r` is past `far_ratio` times the cluster's longest
edge, and, for Helmholtz, when `k r < 2 theta`. GMRES restarts every
`restart` steps (default 30) with a right diagonal preconditioner
`diag(alpha + beta S_ii)`.

## GPU and whole machine

`src/gpu_bem.m` compiles its kernels at run time under `MTLMathModeSafe` into
a library cached per device. Assembly runs one thread per matrix entry. The
operator and evaluation run one thread per target row. The treecode builds
its tree on the GPU: bounding box, Morton codes, a block merge sort, leaf
boxes and moments, then a walk per target group.

The operator and potential evaluation each run as two kernels. The first
takes the near and self pairs, the costly tiers. It scans a 256-panel source
tile only when the target lies inside the tile's bounding sphere, widened by
the largest near radius in the tile. The second stages each tile's centroids,
weights and mid-tier rule points in threadgroup memory. It applies the
centroid rule at once and defers mid-tier pairs to the end of each 32-panel
chunk, so a simdgroup runs the three-point rule once per pair that needs it.
Its sums start from the first kernel's, so the tiers add in a fixed order.

A few thousand rows leave most of the GPU idle when each row is one thread.
When rows are fewer than 131,072, the operator (GMRES included) and potential
evaluation split each row's source tiles into up to 16 slices. A join kernel
then adds a row's slices in a fixed order. In the treecode four threads (two
for Helmholtz) share each target's walk, each taking every fourth (second)
accepted cluster or direct leaf. Direct leaves apply the centroid rule at
once and the mid and near tiers after each 32 sources. Results stay bitwise
repeatable from run to run.

A solve whose dense operator fits in 2 GiB (16,384 Helmholtz or 23,168
Laplace panels) runs GMRES on the assembled operator. One kernel assembles
`(beta S + gamma D) / 4 pi` with the assembly tiers. Each step then
multiplies by it with one simdgroup per row and double-float sums. A
matrix-free step would evaluate the whole panel rule again, and on coarse
meshes much of it sits in the costly tiers: about three quarters of the
pairs on a 2,048-panel torus are mid or near. On a 13,552-panel torus a
14-step Helmholtz solve takes 100 ms this way against 138 ms matrix-free.
The matrix stays in the engine's scratch pool until `bm_gpu_bem_free`.
Larger systems, and any system whose matrix the device will not allocate,
run matrix-free.

GMRES runs inside one command buffer. A control kernel writes the indirect
threadgroup counts for the next step, so steps after convergence dispatch
nothing and the host submits a fixed step count without reading anything back.

Every `_encode` call checks bounds, overlaps and threadgroup limits and takes
its scratch from a pool before it opens an encoder. Each pool slot carries an
`MTLSharedEvent` that the command buffer signals, so a slot is reused only
after the GPU is done with it and no completion handler runs. Buffer offsets
need only 4-byte alignment. An optional 16-byte summary receives the RMS and
peak magnitude of the output, the GMRES iteration count, and a status code
(0 OK, 1 `BM_ERR_NONFINITE`, 2 `BM_ERR_RANGE`). NONFINITE outranks RANGE on
every path.

`BM_BEM_HETERO` splits assembly rows, operator rows, treecode target groups
and evaluation targets between the GPU and the CPU at 128-byte output
boundaries. The split for each shape comes from the measured GPU and CPU
rates and the GPU launch latency. Calls 2 to 5 of a shape and every 64th
call after that are timed; calls 0 and 1 run at cold clocks and are not.
Rates are averaged with weight 0.35 and jump straight to a measurement more
than 15% faster. The fraction moves only by steps of 0.015 or more and stays
within [0.08, 0.96]. If the rates give the GPU no work, the CPU takes the
call, and the next 64th call gives the GPU 8% so its rate is measured again.
`bm_gpu_bem_set_split` pins a fraction instead. GMRES always runs on the GPU. CPU and HETERO modes refuse private
buffers because the CPU half reads and writes them directly. GPU and AUTO
accept them.

## Validation

`tests/test_bem.m` holds a double-precision copy of the panel rule and checks
each float path against it:

- Assembly, operator and evaluation within `rel_l2 < 1e-5`.
- GMRES within `1e-4` of an unrestarted double GMRES on the same system.
- Treecode error under `1e-3` at `theta = 0.5` and under `2e-4` at
  `theta = 0.35`, falling as `theta` shrinks, and bitwise repeatable.

The physics checks use no reference code:

- The solid angle `sum_j D_ij = -1/2` at every collocation point.
- Green's identity `1/2 phi + D phi = S dphi/dn` for `1`, `x`, `x^2 - y^2`
  and `x^2 + y^2 - 2 z^2`, converging at second order under refinement and
  below `1e-4` at 81,920 panels with `far_ratio = 20`. At the default ratio
  of 10 the centroid rule leaves the quadratic potentials near `1.1e-4`.
- Sphere capacitance within 1% of `4 pi R`.
- Soft and rigid Mie series within 1% for `ka` from 0.5 to 4. The soft runs
  include `ka = pi` with Burton-Miller.
- The optical theorem within 1%.
- Coulomb decay of a charged sphere's potential.

`bem_hw` (label `hw`) adds GPU, HETERO and AUTO parity with the CPU, the
private-buffer rules per mode, `_encode` at offset 4 with guard bytes after
every documented output length, GPU status priority, split fractions of 0.01
and 0.99, adaptive recalibration, and four concurrent callers on one handle.

Two limits are inherent to the discretisation. S is symmetric up to the
panel-area weights only for pairs on the centroid rule: near pairs integrate
over one panel and collocate at the other's centroid, so `S_ij A_i` and
`S_ji A_j` differ at the order of the discretisation error. The rigid
sphere is solved by the direct formulation `(1/2 I - D) u = S du_inc/dn`,
which is singular at interior Dirichlet resonances such as `ka = pi`.
A Burton-Miller rigid solve needs the hypersingular operator, which this
engine does not provide.

## Measuring

```
./build/bm vs bem.hetero.assemble_helmholtz.f32 bem.hetero.matvec_helmholtz.f32 \
  gpu.bem.fmm_laplace.f32 gpu.bem.fmm_helmholtz.f32 \
  gpu.bem.solve_helmholtz.f32 bem.hetero.eval_field.f32
```

Every case runs on a torus with `R = 1`, `r = 0.4` and `N = 2 n_u n_v`
panels, and checks both sides against a double evaluation of the panel rule
on sampled rows before timing. Helmholtz cases use `k = 4`. The baselines
are 10-core GCD loops with and without vForce `sincos`, Accelerate
`cblas_cgemv` or `cblas_sgemv` on the pre-assembled operator (assembly time
not counted), new-LAPACK `cgesv`, GMRES(30) on `cblas_cgemv`, and MPSGraph
over 2^22-element tiles for field evaluation.

### Results on an M4 Pro

Measured on an M4 Pro (10 performance and 4 efficiency cores, 20-core GPU,
24 GiB) with `--reps 7`, hot, while other jobs kept the load average
between 6 and 11. Sizes give the panel count, then for the solve the GMRES
step limit and for evaluation the target count. Speed-up is the baseline
time over ours. Both sides pass the check on every row.

| Case | Size | Apple baseline | Apple ms | Ours ms | Speed-up |
| --- | --- | --- | ---: | ---: | ---: |
| `bem.hetero.assemble_helmholtz.f32` | 2048 | vForce.10c | 9.58 | 2.33 | 4.11x |
| `bem.hetero.assemble_helmholtz.f32` | 4096 | GCD.10c | 28.05 | 2.51 | 11.17x |
| `bem.hetero.assemble_helmholtz.f32` | 6144 | vForce.10c | 42.62 | 5.13 | 8.30x |
| `bem.hetero.assemble_helmholtz.f32` | 8192 | GCD.10c | 95.22 | 8.10 | 11.76x |
| `bem.hetero.matvec_helmholtz.f32` | 8192 | cblas_cgemv | 4.39 | 4.63 | 0.95x |
| `bem.hetero.matvec_helmholtz.f32` | 16384 | cblas_cgemv | 17.82 | 12.27 | 1.45x |
| `bem.hetero.matvec_helmholtz.f32` | 32768 | vForce.10c | 833.1 | 36.20 | 23.01x |
| `bem.hetero.matvec_helmholtz.f32` | 65536 | vForce.10c | 2,859 | 124.4 | 22.99x |
| `gpu.bem.fmm_laplace.f32` | 16384 | cblas_sgemv | 5.23 | 5.38 | 0.97x |
| `gpu.bem.fmm_laplace.f32` | 32768 | cblas_sgemv | 20.97 | 11.46 | 1.83x |
| `gpu.bem.fmm_laplace.f32` | 65536 | vForce.10c | 1,816 | 21.27 | 85.40x |
| `gpu.bem.fmm_laplace.f32` | 131072 | vForce.10c | 7,598 | 44.00 | 172.69x |
| `gpu.bem.fmm_helmholtz.f32` | 16384 | cblas_cgemv | 17.59 | 9.92 | 1.77x |
| `gpu.bem.fmm_helmholtz.f32` | 32768 | vForce.10c | 733.1 | 20.59 | 35.61x |
| `gpu.bem.fmm_helmholtz.f32` | 65536 | vForce.10c | 2,858 | 40.61 | 70.39x |
| `gpu.bem.fmm_helmholtz.f32` | 131072 | vForce.10c | 10,758 | 84.23 | 127.72x |
| `gpu.bem.solve_helmholtz.f32` | 2048x30 | GMRES30.cgemv | 5.02 | 3.36 | 1.49x |
| `gpu.bem.solve_helmholtz.f32` | 4096x30 | GMRES30.cgemv | 18.74 | 10.30 | 1.82x |
| `gpu.bem.solve_helmholtz.f32` | 8192x30 | GMRES30.cgemv | 84.89 | 37.42 | 2.27x |
| `gpu.bem.solve_helmholtz.f32` | 16384x30 | GMRES30.cgemv | 317.8 | 145.3 | 2.19x |
| `bem.hetero.eval_field.f32` | 16384x8192 | cblas_cgemv | 8.67 | 3.13 | 2.77x |
| `bem.hetero.eval_field.f32` | 32768x16384 | cblas_cgemv | 35.54 | 10.65 | 3.34x |
| `bem.hetero.eval_field.f32` | 65536x16384 | vForce.10c | 620.0 | 21.76 | 28.49x |
| `bem.hetero.eval_field.f32` | 65536x32768 | vForce.10c | 1,239 | 42.26 | 29.32x |

The engine wins 22 of the 24 sizes. Both losses come at the smallest size
of a matrix-free case, where the baseline multiplies by an operator that
was assembled before the clock started. At 8,192 panels one `cgemv` streams
a 537 MB matrix, while the matrix-free operator evaluates every pair again,
and on a mesh that coarse many pairs fall in the mid and near tiers. The
Laplace treecode at 16,384 panels is within 3% of `cblas_sgemv`.

A survey with `seed=147` drew 20 further torus sizes away from the race
sizes: four each for assembly and the operator, three for each other case.
Each ran as `bm vs <case> --size <size> --reps 3`.

| Case | Size | Apple baseline | Apple ms | Ours ms | Speed-up |
| --- | --- | --- | ---: | ---: | ---: |
| `bem.hetero.assemble_helmholtz.f32` | 5100 | vForce.10c | 30.23 | 3.80 | 7.96x |
| `bem.hetero.assemble_helmholtz.f32` | 2346 | vForce.10c | 11.21 | 2.60 | 4.31x |
| `bem.hetero.assemble_helmholtz.f32` | 5304 | vForce.10c | 32.03 | 3.64 | 8.81x |
| `bem.hetero.assemble_helmholtz.f32` | 8154 | vForce.10c | 74.24 | 8.54 | 8.69x |
| `bem.hetero.matvec_helmholtz.f32` | 53582 | vForce.10c | 1,651 | 88.08 | 18.75x |
| `bem.hetero.matvec_helmholtz.f32` | 44820 | vForce.10c | 1,122 | 55.19 | 20.33x |
| `bem.hetero.matvec_helmholtz.f32` | 10044 | cblas_cgemv | 4.08 | 7.22 | 0.56x |
| `bem.hetero.matvec_helmholtz.f32` | 57132 | vForce.10c | 1,837 | 91.84 | 20.00x |
| `gpu.bem.fmm_laplace.f32` | 22196 | cblas_sgemv | 8.86 | 7.55 | 1.18x |
| `gpu.bem.fmm_laplace.f32` | 42640 | vForce.10c | 759.3 | 14.16 | 53.63x |
| `gpu.bem.fmm_laplace.f32` | 16290 | cblas_sgemv | 4.84 | 5.65 | 0.86x |
| `gpu.bem.fmm_helmholtz.f32` | 49432 | vForce.10c | 1,364 | 31.98 | 42.66x |
| `gpu.bem.fmm_helmholtz.f32` | 111150 | vForce.10c | 6,133 | 70.29 | 87.26x |
| `gpu.bem.fmm_helmholtz.f32` | 75542 | vForce.10c | 2,926 | 46.07 | 63.51x |
| `gpu.bem.solve_helmholtz.f32` | 13552x33 | GMRES30.cgemv | 123.3 | 100.2 | 1.23x |
| `gpu.bem.solve_helmholtz.f32` | 5340x56 | GMRES30.cgemv | 21.04 | 17.17 | 1.23x |
| `gpu.bem.solve_helmholtz.f32` | 13432x25 | GMRES30.cgemv | 123.7 | 99.07 | 1.25x |
| `bem.hetero.eval_field.f32` | 22032x13312 | cblas_cgemv | 16.51 | 5.90 | 2.80x |
| `bem.hetero.eval_field.f32` | 51168x13312 | vForce.10c | 322.2 | 13.70 | 23.52x |
| `bem.hetero.eval_field.f32` | 16320x22528 | cblas_cgemv | 23.17 | 7.38 | 3.14x |

The survey wins 18 of 20. The two losses sit where the race losses do: the
operator at 10,044 panels (0.56x) and the Laplace treecode at 16,290 panels
(0.86x). The three GMRES sizes between 5,340 and 13,552 panels win because
their operators fit under the dense limit.

Four holds each called one shape back to back for 30 s and split the time
into six 5 s windows. "Last/first 5 s" is the rate in the last window over
the rate in the first.

| Hold | Size | Calls | Mean rate | Last/first 5 s | p50 ms | p95 ms | Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HETERO `matvec_helmholtz` | 65536 | 253 | 36.2 Gpair/s | 0.945 | 119.7 | 121.4 | 0 |
| GPU `fmm_helmholtz` | 131072 | 356 | 1.55 Mpanel/s | 1.003 | 84.3 | 85.4 | 0 |
| GPU `solve_helmholtz` | 8192x30 | 418 | 28.0 Gpair/s | 1.002 | 71.8 | 72.8 | 0 |
| HETERO `eval_field` | 65536x16384 | 1,369 | 49.0 Gpair/s | 0.949 | 22.1 | 22.5 | 0 |

The GPU-only holds stay flat. The HETERO holds, which put part of each call
on the CPU, lose about 5% over the 30 s.
