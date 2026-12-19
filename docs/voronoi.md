# 3D Voronoi, Power Diagram, Centroidal Voronoi, Semi-Discrete Transport and Distance Transform Engine (`voronoi`)

`include/baremetal/voronoi.h` computes exact 3D Voronoi cells and power
(Laguerre) cells of up to 2^20 sites in a box, bounded by its walls or
periodic, with each cell's volume, centroid, surface area, second moment,
vertex, edge and face counts, and a neighbour table holding each face's area
and the derivative of the volumes in the weights. On top of the cells it runs
Lloyd relaxation toward a centroidal Voronoi tessellation (CVT), solves
semi-discrete optimal transport (SDOT) by damped Newton steps on the
Kantorovich dual, and computes the exact squared Euclidean distance
transform (EDT) of a 3D voxel mask on an anisotropic grid with the nearest
feature voxel of every voxel. Each operation runs on the CPU, on the GPU, or
on the whole machine (`BM_VORONOI_HETERO`), which splits the cells by site
and the distance transform by slab across both, or runs a solve whole on
whichever side is faster for the shape. Under it there are 10-thread
normal-mode NEON loops and Metal kernels compiled at runtime under
`MTLMathModeSafe`. `libbaremetal.dylib` links no Apple compute framework.

Machine for every number below: Apple M4 Pro (`Mac16,7`), 10 performance
and 4 efficiency cores, 20-core GPU, 24 GiB LPDDR5X, macOS 27.2
(`26B123`).

## 1. API

### Data

| Array | Shape | Meaning |
|---|---|---|
| `sites` | `[n, 3]` float | `x, y, z` in `[0, L_a]` per axis |
| `weights` | `[n]` float | `psi_i`, `|psi_i| <= L_x^2 + L_y^2 + L_z^2` (power cells, SDOT) |
| `volume` | `[n]` | `V_i` |
| `centroid` | `[n, 3]` | centre of mass (periodic: wrapped into `[0, L)`) |
| `area` | `[n]` | surface area, walls included |
| `moment` | `[n]` | `int_{V_i} |x - p_i|^2 dx` |
| `topo` | `[n, 4]` uint32 | vertices, edges, faces, neighbour faces |
| `nbr`, `nbr_area`, `nbr_hess` | `[n, max_nbr]` | per neighbour face: the site across it (ascending), `A_ij`, `h_ij = A_ij / (2 |p_i - p_j|)` |
| `mask` | `[nz, ny, nx]` uint8 | nonzero = feature voxel |
| `dist`, `index` | `[nz, ny, nx]` | squared distance to the nearest feature (spacings applied), and that feature's linear index |

A power cell may be empty: volume, area and moment 0, every count 0, and
the centroid at its site. A cell whose volume comes out zero or negative
in float is reported the same way.

### Operations

| Call | Computes |
|---|---|
| `bm_*_voronoi_cells3d_f32` | Voronoi cells |
| `bm_*_voronoi_power3d_f32` | power cells `{x : |x - p_i|^2 - psi_i <= |x - p_j|^2 - psi_j for all j}` |
| `bm_*_voronoi_cvt3d_f32` | `n_iters` Lloyd steps `p <- (1 - omega) p + omega c(p)`, `omega` in `(0, 1.8]`, with the final volumes and the energy history `E_k = sum_i int |x - p_i^(k)|^2` |
| `bm_*_voronoi_sdot3d_f32` | the weights `psi`, `sum psi = 0`, whose power cells have volumes `nu` |
| `bm_*_voronoi_edt3d_f32` | `D(v) = min_s W_x dx^2 + W_y dy^2 + W_z dz^2` and its smallest-index minimizer |

`bm_cpu_*` take host pointers. `bm_gpu_voronoi_*` take `bm_voronoi_buf`
(an `id<MTLBuffer>` and a byte offset) and come in two forms: synchronous
calls in the engine's mode, and `_encode` calls that add the whole operation,
grid build included, to the caller's command buffer and write an optional
8-word summary (items, status code, iterations, residual, events, conjugate
gradient iterations) instead of returning an execution status.

### Modes and buffers

| Mode | Runs |
|---|---|
| `BM_VORONOI_CPU` | the CPU engine; private buffers are rejected |
| `BM_VORONOI_GPU` | the GPU; private and shared buffers |
| `BM_VORONOI_HETERO` | cells split by site and the distance transform by slab between GPU and CPU at 128-byte line boundaries; CVT and SDOT whole on the faster side |
| `BM_VORONOI_AUTO` | the GPU for private buffers or at least 4096 sites (2^18 voxels), else the CPU |

Validation is identical on every path: parameters first, then every array
value in full, with `BM_ERR_NONFINITE` taking priority over `BM_ERR_RANGE`
across all values, so the CPU, GPU and HETERO paths return the same status
for the same input. A cell that needs more than 128 planes or 252 vertices,
or more neighbour faces than the table holds, returns `BM_ERR_RANGE`.

## 2. How it runs

### Cells on the CPU (`src/cpu_voronoi.c`)

Sites go into a uniform grid of about two sites per grid cell (at most 1024
cells per axis) by a stable counting sort, so every path visits the sites of
a grid cell in index order. A cell starts as the box (bounded) or as the box
of side `L` centred on its site (periodic), and is clipped by the bisector
plane `q . x <= (|q|^2 + psi_i - psi_j) / 2`, `q = p_j - p_i` (through the
periodic image), of every site that can reach it. Candidates come in
batches: rings 0 and 1 of grid cells around the site's own, then one ring
at a time, each batch sorted by distance so the near planes cut first and
the far ones are skipped by the radius test.

The cell is held vertex-dually: its planes, and its vertices as triangles of
three planes listed counter-clockwise from outside, at most 128 planes and
252 vertices. A clip drops the vertices beyond the plane by more than
`2^-20 |q| R` (`R` the cell's radius from the site), finds the boundary of
the dropped region from per-plane edge bitmasks, checks that it is a single
loop, and closes the hole with one new vertex per boundary edge, the meeting
point of three planes solved by Cramer's rule in double. When rounding
leaves the dropped vertices without a single boundary loop, a kept vertex
whose three neighbours are all dropped is dropped too (the kept vertices of
a convex cell are connected); failing that, the clip retries with the
tolerance raised 16-fold, at most three times, so only vertices clearly
beyond the plane go. The search stops once the next ring
lies at distance `d >= R` with `d^2 - 2 R d + psi_i - max psi >= 0`.

A finished cell becomes faces by walking each plane's triangles. Vertices
closer than `2^-17 R` count once, faces with fewer than three distinct
vertices drop out, and the integrals are fans of tetrahedra from the site
in double. Cells run on the `bm_sme_pool` workers in chunks of 64 sites in
grid order; every cell depends only on the inputs, so the outputs are
bit-identical for any thread count, and the info totals sum per chunk in a
fixed order.

### CVT, SDOT and EDT on the CPU

A Lloyd step rebuilds the grid, computes the cells, and moves each site
toward its centroid (clamped into the box, or wrapped); the energy history
sums the second moments. SDOT keeps two neighbour tables of width 64 and
runs each Newton step as Jacobi-preconditioned conjugate gradients in double
on the face Laplacian, in the zero-mean subspace, then halves the step from
1 until every cell keeps at least half the smallest of the masses and the
starting volumes and `|V - nu|_1` shrinks by `1 - alpha / 2`. The distance
transform runs three passes on the worker threads: the nearest feature
along each x row, then lower envelopes of parabolas `f_q + W (t - q)^2`
along y and along z in 64-bit integers.

### GPU (`src/gpu_voronoi.m`)

The Metal source compiles at runtime under `MTLMathModeSafe`, once per
device. Every call checks its inputs, builds the grid (count, a three-level
scan, scatter, and a per-cell sort by index so the order matches the CPU's),
and runs one thread per site:

- The fast tier keeps a cell of up to 64 planes and 96 vertices in thread
  memory. A cell that outgrows it, or whose clip fails there, goes to an
  overflow list.
- The big tier reruns the overflow list with 128 planes and 252 vertices in
  device memory, 1024 slots of 12 KiB walked by a grid-stride loop. A cell
  that fails there sets the range flag.

The clipper is the CPU's, templated over the two tiers, with the vertex
solve in float. Totals reduce through fixed trees of float pairs
(`two-sum` per threadgroup), so they do not depend on scheduling.

A CVT call is one command buffer: grid, cells, Lloyd step and energy per
iteration. An SDOT call is one command buffer too: the Newton steps,
conjugate gradient iterations and trial steps are all encoded up front,
and kernels at the head of each stage decide on the device, through
indirect dispatch counts, whether the stage runs, so convergence, the CG
stopping test and the step acceptance never return to the CPU. The
distance transform runs the x pass per row, then the y and z envelopes per
column, each column's envelope stack held in that column's own
`dist` entries ahead of the write-back.

Scratch buffers come from a per-slot pool guarded by `MTLSharedEvent`
values, with no completion handlers; a slot returns to the pool only once
the GPU has signalled past its last use.

### Whole machine (`BM_VORONOI_HETERO`)

Cell calls split the sites between GPU and CPU at a count where every
output's boundary byte starts a 128-byte line, so the two sides never write
the same cache line. The GPU runs its share in one command buffer while the
CPU computes the rest on the calling thread's pool. The split comes from
measured rates per shape: each window of 64 calls runs the split for 4 calls
(refitting the rates from GPU timestamps), the GPU alone for 8, the CPU
alone for 4 when its last time or rate puts it within reach, and the best
plan for the rest. A planned GPU share of 0 or less runs the CPU alone,
except on a recalibrating call, which keeps 5% on the GPU to refit its rate;
any other share is clamped to `[0.05, 0.97]`. The distance transform splits
the x and y passes by z slab and the z pass by y row the same way. CVT and
SDOT run whole on one side: the GPU first, a three-call CPU probe at call 3
of a window when the CPU's last time is unknown or within 25% of the GPU's,
and a switch when the probe wins by 3%. `bm_gpu_voronoi_set_split` fixes the
share, which also keeps the solves on the GPU.

## 3. Mathematics

### Cells and the stop test

The power cell of site `i` is the intersection of the half-spaces
`|x - p_i|^2 - psi_i <= |x - p_j|^2 - psi_j`, which relative to `p_i` read
`q . x <= (|q|^2 + psi_i - psi_j) / 2`; with all weights equal they are the
Voronoi bisectors. Let the current cell lie within `R` of `p_i` and let
every site not yet seen lie at distance at least `d >= R`. For such a site
and any point `x` of the cell, `|x - p_j| >= d - R`, so

    |x - p_j|^2 - psi_j >= (d - R)^2 - max psi
                        >= R^2 - psi_i >= |x - p_i|^2 - psi_i

whenever `d^2 - 2 R d + psi_i - max psi >= 0`: no unseen site can cut the
cell. For Voronoi cells this is `d >= 2 R`.

### The derivative of the volumes

Raising `psi_j` moves the face between cells `i` and `j` toward `p_i` at
rate `1 / (2 |p_i - p_j|)`, so `dV_i/dpsi_j = -A_ij / (2 |p_i - p_j|) =
-h_ij` and `dV_i/dpsi_i = sum_j h_ij`: the volume Jacobian is the weighted
graph Laplacian of the faces. Its rows sum to zero (the volumes sum to the
box volume for every `psi`) and it is symmetric positive semidefinite with
the constants as its null space on a connected diagram.

### Lloyd steps

`E(p, V) = sum_i int_{V_i} |x - p_i|^2 dx` falls under both halves of a
Lloyd step with `omega = 1`: moving each site to its cell's centroid
minimizes `E` over the sites for fixed cells, and recomputing the Voronoi
cells minimizes it over the partitions for fixed sites. So `E_{k+1} <=
E_k` in exact arithmetic; the tests allow `1e-6 E_0` of float rounding.

### Semi-discrete transport

`Phi(psi) = sum_i int_{V_i(psi)} (|x - p_i|^2 - psi_i) dx + sum_i nu_i
psi_i` is concave with gradient `nu - V(psi)` and Hessian `-H`, the face
Laplacian above. A Newton step solves `H delta = nu - V` in the zero-mean
subspace. Kitagawa, Merigot and Thibert show that the damped step (halve
`alpha` until every cell keeps at least `eps` of volume and `|V - nu|_1`
falls by `1 - alpha / 2`) converges globally and then quadratically. The
solve keeps `sum psi = 0`.

### The exact distance transform

With spacings `h_a`, the engine picks `e` so the largest of `h_a^2 2^e` lies
in `[2^37, 2^38)` and sets each integer weight `W_a` to the integer nearest
`h_a^2 2^e`. Every sum `W_x dx^2 + W_y dy^2 + W_z dz^2` over a grid of at
most 2048 per side stays below `2^62`, so every comparison is exact and ties
are true ties of the integer metric. The minimum separates: `min_{x', y',
z'} = min_{z'} (W_z dz^2 + min_{y'} (W_y dy^2 + min_{x'} W_x dx^2))`. The
first pass needs only the nearest feature in each row; the other two are
lower envelopes of parabolas `f_q + W (t - q)^2`, where parabola `u > v`
lies strictly below `v` from the first integer `t > (f_u - f_v + W (u^2 -
v^2)) / (2 W (u - v))` on, computed in integer division. Each pass keeps the
smaller index on ties, which makes the reported feature the smallest linear
index among all minimizers, the same one a brute-force scan in index order
finds. `D = float32(sum) 2^-e`, rounded to nearest even.

## 4. Tests (`tests/test_voronoi.m`)

`test_voronoi` covers the CPU engine; `test_voronoi hw` (the `voronoi_hw`
CTest, label `hw`) covers the GPU, HETERO and AUTO paths.

- **Validation:** every parameter bound, argument errors, output overlaps,
  non-finite values outranking range failures wherever they sit, NULL
  power weights, SDOT mass sums and an empty starting cell, EDT dimensions,
  spacing ratios and flags.
- **Lattices:** simple cubic, body-centred and face-centred cubic sites,
  bounded and periodic: every interior cell has 6, 14 or 12 faces with the
  exact volume, area and second moment (`c^5 / 4` for the cube), and the
  boundary cells have the right counts.
- **Double reference:** a face-list clipper in double over all sites and
  images; volumes, areas and moments within `rel_l2 1e-5`, centroids
  `1e-4`, every face sum within `2e-5 A_i`, for Voronoi and power cells,
  bounded and periodic, including 2 and 7 sites.
- **Partition and threads:** 1 to 120000 sites, bounded and periodic, with
  and without weights: `sum V = Vol` within `1e-5`, Euler on every
  non-empty cell, empty cells all zero, `A_ij = A_ji` and `h_ij = h_ji`,
  info totals equal to sums over the outputs, and the serial and 10-thread
  outputs bit-identical.
- **Degenerate input:** coincident sites (the lower index takes the cell;
  for power cells the larger weight), empty power cells, and clusters on
  spheres up to the vertex limit, past which the call returns
  `BM_ERR_RANGE`.
- **Derivatives:** `V(psi + c) = V(psi)`, and the neighbour table against
  central differences of the double volumes within `1e-4`.
- **CVT:** double Lloyd steps within `rel_l2 1e-4`, the energy never rising
  by more than `1e-6 E_0` with `omega = 1`, thread counts bit-identical.
- **SDOT:** a damped Newton reference in double with dense solves: weights
  within `rel_l2 1e-4`, masses within `1e-3` per cell and `1e-4` in
  `rel_l2`, `|sum psi| <= 1e-5 sum |psi|`, and a warm start that converges
  in zero steps.
- **EDT:** bit-exact against brute force in the integer metric for ties,
  anisotropic spacings up to the 1024 ratio, empty and all-feature masks,
  one feature, `1 x 1 x 1`, single lines, sparse masks, long rows and
  lattice ties, and multi-threaded on `384 x 256 x 160`.
- **GPU, HETERO and AUTO:** ten cell cases against the CPU (including boxes
  of side `1e4` and `1e-3`), EDT bit-identical to the CPU, CVT and SDOT
  against the CPU, the same statuses on every path for every corruption, the
  same through encoders and summaries, private buffers, fixed shares of
  0.01 and 0.99 against the CPU, recalibration at calls 0 and 64, the
  solo-op probe, one command buffer chaining every encoder with canaries
  around each output, and four threads sharing one engine.

## 5. CPU, GPU and HETERO

Medians of back-to-back calls over 3 s per mode (6 s for the CPU Lloyd and
transport solves), after at least 1 s and 20 warm-up calls (2 on the CPU),
with `info = NULL` and one engine per mode, on the `bm vs` inputs. The
plan column counts the plans of 64 further calls made with `info`. The
transport solve resets its weights inside the timed call.

| Workload | CPU (ms) | GPU (ms) | HETERO (ms) | HETERO plan (64 further calls) | HETERO / best single | GPU / CPU |
|---|---:|---:|---:|---|---:|---:|
| Cells, 262144 sites | 167.876 | 153.733 | 105.897 | split on 56 (last 118080 GPU / 144064 CPU sites), GPU alone on 8 | 1.45x | 1.09x |
| Power cells with a 64-wide table, 131072 sites | 97.189 | 87.646 | 57.839 | split on 56 (last 59456 GPU / 71616 CPU sites), GPU alone on 8 | 1.52x | 1.11x |
| Distance transform, 256 x 256 x 256 | 39.438 | 6.869 | 6.963 | split on 31 (14614528 GPU / 2162688 CPU voxels), GPU alone on 33 | 0.99x | 5.74x |
| Lloyd, 32768 sites x 10 steps | 161.071 | 149.850 | 149.740 | GPU; the CPU probe ran 3 of 64 | 1.00x | 1.07x |
| Transport, 16384 sites, at most 12 Newton steps | 1531.061 | 300.941 | 300.673 | GPU; 0 of 64 on the CPU | 1.00x | 5.09x |

The cell calls gain most from the split: the two sides run within 11% of
each other, so HETERO runs 45% (cells) and 52% (power cells) faster than
the GPU alone. Each window of 64 calls still spends 8 on the GPU alone to
refit, which costs about 6% of the window's time against splitting all
64. The distance transform runs 5.7 times faster on the GPU than on the
CPU; a split could save at most 15%, and measured about the same as the
GPU alone, so HETERO moves between the two. The Lloyd steps run within 7%
on either side, close enough that each window probes the CPU for three
calls, and stay on the GPU. The CPU transport solve took 7 Newton steps
and 642 CG iterations where the GPU's took 5 and 505, each stopping when
its line search found no further decrease (`tol = 0`); HETERO keeps it
on the GPU.

## 6. `bm vs` head to head

No Apple framework computes any of these, so every case races baselines
written for the comparison: zero-malloc, 10 GCD threads (`gcd.10c`),
allocated once outside the timed calls.

- **Cells, power cells and Lloyd steps:** a face-list polyhedron clipper
  in blocks of 128 sites over a grid of about two sites per cell. It
  gathers candidates by Chebyshev ring (rings 0 and 1 first, then one ring
  at a time), drops the planes beyond the cell's current radius as it
  gathers them, sorts the rest nearest-first by insertion, clips, and
  closes each cut with a cap chained by edge keys. It stops by the same
  security radius test as the engine.
- **Transport:** the same damped Newton step and line search as the
  engine, its PCG fused into 4 `dispatch_apply` passes per iteration
  (`gcd.10c`), or the CG with Accelerate's `SparseMultiply` and vDSP vector
  operations (`gcd.10c+accelerate.sparse.vdsp`). The faster of the two
  races.
- **Distance transform:** the separable exact lower envelopes in the same
  64-bit integer metric (`gcd.10c.envelope.u64`): the x and y passes by z
  plane, then the z pass by y row, each split in 10 contiguous ranges.

Every size checks both sides before timing: volumes and first moments
`V_i c_i` within `rel_l2 1e-5` of the double clipper, `|sum V - Vol|` and
Euler on every cell, and `sum h` for power cells; Lloyd sites within
`rel_l2 1e-4` with no energy rise beyond `1e-6 E_0`; transport weights
within `rel_l2 1e-4`, masses within `1e-3` per cell and `1e-4` in
`rel_l2`, and the gauge within `1e-5`; the distance transform on 4096
voxels against brute force and every voxel bit-identical between the two
sides. Each timed call passes `info = NULL`; the transport solves reset
their weights by a blit (ours) or a `memset` (base) inside the timed call.

`bm vs <case> --cold` on the default sizes. Hot alternates blocks of
back-to-back calls between the two sides; cold times one call per sample,
each after 100 us asleep, 200 samples per side.

| Case | Size | Fastest passing baseline | Base hot (ms) | Ours hot (ms) | Hot | Cold |
|---|---|---|---:|---:|---:|---:|
| `voronoi.hetero.cells3d.f32` | `16384` | `gcd.10c` | 15.053 | 7.444 | **2.02x** | **1.99x** |
| `voronoi.hetero.cells3d.f32` | `65536` | `gcd.10c` | 68.250 | 26.100 | **2.62x** | **2.62x** |
| `voronoi.hetero.cells3d.f32` | `262144` | `gcd.10c` | 270.884 | 105.320 | **2.57x** | **2.61x** |
| `voronoi.hetero.cells3d.f32` | `524288` | `gcd.10c` | 529.594 | 208.030 | **2.55x** | **2.55x** |
| `voronoi.hetero.power3d.f32` | `16384` | `gcd.10c` | 14.895 | 8.019 | **1.86x** | **1.80x** |
| `voronoi.hetero.power3d.f32` | `65536` | `gcd.10c` | 60.633 | 28.262 | **2.15x** | **2.20x** |
| `voronoi.hetero.power3d.f32` | `131072` | `gcd.10c` | 122.179 | 58.082 | **2.10x** | **2.17x** |
| `voronoi.hetero.power3d.f32` | `262144` | `gcd.10c` | 252.374 | 115.243 | **2.19x** | **2.17x** |
| `gpu.voronoi.cvt3d.f32` | `16384x10` | `gcd.10c` | 111.094 | 78.151 | **1.42x** | **1.43x** |
| `gpu.voronoi.cvt3d.f32` | `32768x10` | `gcd.10c` | 230.180 | 149.432 | **1.54x** | **1.53x** |
| `gpu.voronoi.cvt3d.f32` | `65536x10` | `gcd.10c` | 452.662 | 279.111 | **1.62x** | **1.62x** |
| `gpu.voronoi.cvt3d.f32` | `131072x8` | `gcd.10c` | 768.010 | 458.886 | **1.67x** | **1.67x** |
| `gpu.voronoi.sdot3d.f32` | `8192x12` | `gcd.10c+accelerate.sparse.vdsp` | 331.463 | 162.808 | **2.04x** | **2.02x** |
| `gpu.voronoi.sdot3d.f32` | `16384x12` | `gcd.10c+accelerate.sparse.vdsp` | 754.914 | 300.044 | **2.52x** | not run |
| `gpu.voronoi.sdot3d.f32` | `32768x12` | `gcd.10c` | 2411.768 | 710.019 | **3.40x** | not run |
| `gpu.voronoi.sdot3d.f32` | `65536x10` | `gcd.10c` | 6967.069 | 1790.054 | **3.89x** | not run |
| `voronoi.hetero.edt3d.f32` | `128x128x128` | `gcd.10c.envelope.u64` | 5.377 | 1.427 | **3.77x** | **3.05x** |
| `voronoi.hetero.edt3d.f32` | `256x256x128` | `gcd.10c.envelope.u64` | 28.712 | 3.812 | **7.53x** | **7.37x** |
| `voronoi.hetero.edt3d.f32` | `256x256x256` | `gcd.10c.envelope.u64` | 58.833 | 7.037 | **8.36x** | **8.39x** |
| `voronoi.hetero.edt3d.f32` | `384x384x256` | `gcd.10c.envelope.u64` | 143.117 | 15.682 | **9.13x** | **9.05x** |
| `gpu.voronoi.cells3d.f32` | `16384` | `gcd.10c` | 15.101 | 11.122 | **1.36x** | **1.35x** |
| `gpu.voronoi.cells3d.f32` | `65536` | `gcd.10c` | 61.510 | 39.277 | **1.57x** | **1.56x** |
| `gpu.voronoi.cells3d.f32` | `262144` | `gcd.10c` | 257.985 | 153.677 | **1.68x** | **1.69x** |
| `gpu.voronoi.cells3d.f32` | `524288` | `gcd.10c` | 588.237 | 305.496 | **1.93x** | **1.74x** |

All 24 sizes pass both sides' checks and win hot, from 1.36x to 9.13x;
the 21 cold runs win from 1.35x to 9.05x. The cells run 1.4x to 1.9x
faster on the GPU alone and 2.0x to 2.6x in HETERO, where the CPU's share
runs on top of the GPU's. Power cells, which also fill the 64-wide
neighbour table, win 1.9x to 2.2x, and the Lloyd steps, one command
buffer per call, 1.4x to 1.7x. The transport solve wins 2.0x to 3.9x,
the gap growing with size. The distance transform wins
most, 3.8x to 9.1x: the GPU alone runs it 5.7 times faster than our own
CPU path (section 5), which in turn runs 1.5 times faster than the
baseline.

Cold was not run for the three largest transport sizes: a cold sample is
one call, 0.3 to 7 s there, and 200 samples a side would take 10 to 30
minutes per size; at the sizes run both ways, cold and hot agree within
4%, except the smallest distance transform (3.77x hot, 3.05x cold) and
the largest GPU cells (1.93x hot, 1.74x cold, its baseline 10% faster in
the cold run). Other work on the machine kept the load average between
1.4 and 10.5 during these runs. Load slows the 10-thread baselines more
than the GPU side, so ratios taken at the higher loads may lean in our
favour: shape 18 of section 7 measured 2.62x at a load average of 8.0
and 1.64x at 2.4. `--corrupt base` and
`--corrupt ours` exit 1 on all six cases (12 of 12).

## 7. 20-shape random survey (`seed = 149`)

Twenty shapes off the default sizes, drawn by Python's
`random.Random(149)`: 5000 to 400000 sites for the cells, 5000 to 200000
for power cells, 5000 to 100000 sites with 2 to 12 steps for Lloyd, 5000
to 40000 sites with at most 8 to 12 Newton steps for transport, and 40 to
320 voxels per side for the distance transform. They run under the
default hot policy. Ours passes all 20 checks. Nineteen shapes have a
passing baseline, and ours wins all 19, from 1.39x to 5.32x; shape 11 has
none (below). The largest peak RSS of any run was 459 MiB (`/usr/bin/time
-l`).

| # | Case | Size | Fastest passing baseline | Base (ms) | Ours (ms) | Speedup |
|---:|---|---|---|---:|---:|---:|
| 1 | `voronoi.hetero.cells3d.f32` | `42280` | `gcd.10c` | 39.099 | 16.599 | **2.36x** |
| 2 | `voronoi.hetero.cells3d.f32` | `56436` | `gcd.10c` | 52.703 | 21.775 | **2.42x** |
| 3 | `voronoi.hetero.cells3d.f32` | `136974` | `gcd.10c` | 129.409 | 53.800 | **2.41x** |
| 4 | `voronoi.hetero.cells3d.f32` | `202768` | `gcd.10c` | 192.152 | 80.617 | **2.38x** |
| 5 | `voronoi.hetero.power3d.f32` | `41366` | `gcd.10c` | 38.094 | 17.566 | **2.17x** |
| 6 | `voronoi.hetero.power3d.f32` | `40494` | `gcd.10c` | 37.174 | 17.488 | **2.13x** |
| 7 | `voronoi.hetero.power3d.f32` | `19407` | `gcd.10c` | 17.843 | 9.037 | **1.97x** |
| 8 | `gpu.voronoi.cvt3d.f32` | `7817x4` | `gcd.10c` | 29.478 | 21.264 | **1.39x** |
| 9 | `gpu.voronoi.cvt3d.f32` | `80760x2` | `gcd.10c` | 187.248 | 115.474 | **1.62x** |
| 10 | `gpu.voronoi.cvt3d.f32` | `57440x2` | `gcd.10c` | 132.475 | 83.984 | **1.58x** |
| 11 | `gpu.voronoi.sdot3d.f32` | `9013x10` | none passed (`gcd.10c` timed) | 384.622 | 166.929 | 2.30x |
| 12 | `gpu.voronoi.sdot3d.f32` | `11382x9` | `gcd.10c+accelerate.sparse.vdsp` | 449.211 | 211.082 | **2.13x** |
| 13 | `gpu.voronoi.sdot3d.f32` | `37294x9` | `gcd.10c+accelerate.sparse.vdsp` | 3076.941 | 833.662 | **3.69x** |
| 14 | `voronoi.hetero.edt3d.f32` | `72x237x85` | `gcd.10c.envelope.u64` | 4.571 | 1.160 | **3.94x** |
| 15 | `voronoi.hetero.edt3d.f32` | `120x56x247` | `gcd.10c.envelope.u64` | 5.214 | 1.287 | **4.05x** |
| 16 | `voronoi.hetero.edt3d.f32` | `215x282x273` | `gcd.10c.envelope.u64` | 37.894 | 7.275 | **5.21x** |
| 17 | `voronoi.hetero.edt3d.f32` | `173x250x169` | `gcd.10c.envelope.u64` | 17.821 | 3.349 | **5.32x** |
| 18 | `gpu.voronoi.cells3d.f32` | `339374` | `gcd.10c` | 325.462 | 198.169 | **1.64x** |
| 19 | `gpu.voronoi.cells3d.f32` | `251950` | `gcd.10c` | 244.420 | 147.246 | **1.66x** |
| 20 | `gpu.voronoi.cells3d.f32` | `81832` | `gcd.10c` | 77.699 | 48.958 | **1.59x** |

Shape 11 has no passing baseline, and its run exits 1. Both baseline
builds stall at step 6, where the line search finds no decrease at any
step length: the masses sit within `1.05e-5` in `rel_l2`, but one cell
stays `1.39e-3` off its mass against the `1e-3` bound. Ours ends at
`7.7e-6` on every cell. Its speedup is over a baseline that failed, so
it is not counted. Shape 18 first ran at a load average of 8.0 and
measured 2.62x (baseline 520.308 ms); the row above is its rerun at
2.4.

## 8. 30-second holds

Each workload runs back to back for 30 s with `info = NULL`, after the
same warm-up as section 5. First / last divides the median of the first
5 s by the median of the last 5 s.

| Workload | Mode | Calls | First 5 s (ms) | Last 5 s (ms) | Median (ms) | First / last | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| Cells, 262144 sites | HETERO | 281 | 103.106 | 98.279 | 100.754 | 104.9% | 2.60 M sites/s |
| Power cells with a 64-wide table, 131072 sites | HETERO | 500 | 56.972 | 55.607 | 55.795 | 102.5% | 2.35 M sites/s |
| Distance transform, 256 x 256 x 256 | HETERO | 4268 | 6.960 | 6.951 | 6.957 | 100.1% | 2412 M voxels/s |
| Lloyd, 32768 sites x 10 steps | GPU | 201 | 149.868 | 149.731 | 149.677 | 100.1% | 2.19 M site-steps/s |
| Transport, 16384 sites (5 Newton steps, 505 CG iterations) | GPU | 100 | 300.791 | 300.261 | 300.570 | 100.2% | 3.33 solves/s |
| Cells, 262144 sites | GPU | 196 | 153.625 | 153.772 | 153.674 | 99.9% | 1.71 M sites/s |

Every GPU workload holds within 0.2%. The HETERO cell and power cell
holds end 4.9% and 2.5% faster than they start. Both carry a CPU share,
and other work on the CPU cores eased while they ran (load average 3.1
at the first hold, 2.0 after the last).

## 9. Limits and deviations

- **No Apple baseline exists.** Neither Accelerate nor MPS nor MPSGraph has
  a Voronoi, power diagram, transport or distance transform routine, so the
  `bm vs` baselines are zero-malloc 10-core GCD implementations written for
  the comparison, with Accelerate's `SparseMultiply` and vDSP as a second
  candidate for the transport solve's linear algebra.
- **The volume derivative's sign.** The table stores `h_ij = A_ij / (2 |p_i
  - p_j|) >= 0`, and the derivative is `dV_i/dpsi_j = -h_ij`, `dV_i/dpsi_i
  = sum_j h_ij`. A Hessian written `H_ij = +A_ij / (2 |p_i - p_j|)` is the
  Hessian of the transport dual `Phi`, which is minus this one.
- **The EDT envelope lives in device memory.** Each GPU column keeps its
  envelope stack in its own `dist` entries rather than in threadgroup
  memory. A stack entry is one 32-bit word (the parabola and the first row
  it owns, its height recomputed from the previous pass), but a column runs
  to 2048 rows, so 32 KiB of threadgroup memory would hold four columns, one
  per thread, against the 256 threads a group runs. The column's own `dist`
  entries are free until its write-back, which runs from the last row down
  and overwrites the stack only behind its top.
- **GPU vertices are solved in float.** The CPU solves each new vertex in
  double; the GPU has no double, and its float solve differs from the
  CPU's by up to a few parts in 10^5 of a face area on cells with three
  nearly dependent planes. The GPU checks therefore compare per cell within
  `2e-4 V_i` and in `rel_l2` within `1e-5`.
- **Near-degenerate cells.** The clip tolerance, the walled-in vertex rule
  and the retries keep the vertex structure consistent where rounding would
  break it, at the cost of leaving planes that cut a cell by less than about
  `2^-20 R` unapplied. Power diagrams with weights near the squared site
  spacing make such cells: at 131072 sites with weights spread over
  `0.8 h^2` (`seed = 149`), one cell, without the rule, keeps a vertex
  walled in by dropped ones and fails its clip. A power cell close to
  empty may be reported empty on one path and as a sliver on another; its
  volume differs by less than `1e-6 Vol / n`.
- **The float baselines stall short of the per-cell mass bound on one
  survey shape.** At 9013 sites (section 7, shape 11), both transport
  baselines stop where their line search finds no decrease, with one cell
  `1.39e-3` off its mass; ours, with the same float inputs and Newton
  rule, reaches `7.7e-6`. That shape is reported without a speedup.
- **Limits.** At most 2^20 sites, 128 planes and 252 vertices per cell, 128
  neighbour faces per table row (64 in SDOT), 256 Lloyd steps, 64 Newton
  steps, 1024 conjugate gradient iterations, 2048 voxels per side and 2^27
  voxels.
