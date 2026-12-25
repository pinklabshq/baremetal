# Autonomous LiDAR Perception Engine (`lidar`)

`include/baremetal/lidar.h` implements six batched LiDAR perception and
point-cloud processing solvers: deterministic ground-plane RANSAC with
least-squares PCA refinement, PCA surface normals with 33-D FPFH descriptors,
Normal Distributions Transform (NDT) scan-to-map registration, plane-to-plane
Generalized ICP (GICP) registration, PointPillars bird's-eye-view (BEV)
scatter-encoding, and full-waveform multi-echo Gaussian decomposition. Every
solver runs on the CPU (10-core pure normal-mode ARM64 NEON), on the Metal GPU
(20 runtime-compiled compute pipelines under `MTLMathModeSafe`), or across both
at once through unified memory (`BM_LIDAR_HETERO`). `libbaremetal.dylib` links
no Apple compute framework (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`,
`MPSGraph`, `BNNS`, `vForce`, `vImage`, `CoreML`).

Measurements were taken on Apple M4 Pro (`Mac16,7`): 10 performance and 4
efficiency cores, 20-core G16 GPU, 24 GiB unified memory, with streaming
references of 229 GB/s (CPU, `bm mem`, 10 threads) and 247 GB/s (GPU).

## 1. Public API and Data Layout

Arrays are dense `float32` except neighbour indices, labels and pillar counts
(`uint32_t`). Points use `BM_LIDAR_POINT_STRIDE = 4` floats `{x, y, z, w}`;
`w` is the intensity in PointPillars and is otherwise only checked for
finiteness. Poses come out as row-major 3x4 `[R | t]`; optional initial poses
are twists `(omega, t)` with rotation `exp([omega]x)`. Optional `diag_out`
buffers hold 4 floats per item.

| Solver | Inputs | Outputs | `diag_out[i*4 + 0..3]` | Entry points |
|---|---|---|---|---|
| Ground (`ground`) | `points [S, N, 4]` | `plane [S, 4]`, opt. `height [S, N]`, `label [S, N]` | `inliers, ratio, inlier_rms, curvature` | `bm_{cpu,gpu}_lidar_ground_f32[_encode]` |
| FPFH (`fpfh`) | `points [N, 4]`, `nbr [N, K]` | `normal [N, 4]` (`n`, curvature), `fpfh [N, 33]` | `lambda_0..2, valid_pairs` | `bm_{cpu,gpu}_lidar_fpfh_f32[_encode]` |
| NDT (`ndt`) | `points [S, N, 4]`, `voxels [Gz, Gy, Gx, 12]`, opt. `init [S, 6]` | `pose [S, 12]` | `score, matched, iters, step` | `bm_{cpu,gpu}_lidar_ndt_f32[_encode]` |
| GICP (`gicp`) | `src, tgt [S, P, 4]`, opt. `cov_src, cov_tgt [S, P, 6]`, `init [S, 6]` | `pose [S, 12]` | `cost, rms_mahalanobis, iters, accepted` | `bm_{cpu,gpu}_lidar_gicp_f32[_encode]` |
| PointPillars (`pillar`) | `points [S, N, 4]`, `weight [C, 9]`, `bn [C, 5]` | `bev [S, C, H, W]`, opt. `count [S, H, W]`, `feat [S, N, 9]` | - | `bm_{cpu,gpu}_lidar_pillar_f32[_encode]` |
| Waveform (`waveform`) | `wave [P, T]`, opt. `init [P, 1+3K]` | `params [P, 1+3K]` | `rms, iters, model_area, data_area` | `bm_{cpu,gpu}_lidar_waveform_f32[_encode]` |

CPU-only helpers: `bm_cpu_lidar_ndt_build_map_f32` builds the voxel map (mean
and regularized inverse covariance per voxel with at least `min_points`
points), `bm_cpu_lidar_ndt_eval_f32` returns the NDT score, gradient and
Gauss-Newton Hessian at a pose, and `bm_cpu_lidar_waveform_eval_f32` returns
the waveform model and its Jacobian.

### Caps

| Solver | Batch | Size | Other |
|---|---|---|---|
| `ground` | `S <= 65536` | `3 <= N <= 1048576`, `n_hyps <= 4096` | `n_refine <= 16`, `tau > 0`, `0 <= min_nz <= 1` |
| `fpfh` | - | `2 <= N <= 4194304` | `2 <= K <= 64` |
| `ndt` | `S <= 65536` | `6 <= N <= 1048576` | `iters <= 64`, grid `<= 4096` per axis and `<= 2^24` voxels |
| `gicp` | `S <= 65536` | `3 <= P <= 1048576` | `iters <= 64`, Huber / Tukey `k > 0` |
| `pillar` | `S <= 4096`, `S * N <= 2^28` | `N <= 1048576` | `C <= 128`, `H, W <= 1024`, `H * W <= 262144`, cap `<= 1024` |
| `waveform` | `P <= 1048576` | `8 <= T <= 1024` | `K <= 4` echoes, `iters <= 128` |

### Modes, `_encode`, diagnostics

`bm_gpu_lidar_create` takes `BM_LIDAR_AUTO`, `GPU`, `CPU` or `HETERO`. The
synchronous calls reject `MTLStorageModePrivate` buffers under `CPU` and
`HETERO` with `BM_ERR_ARG` and route `AUTO` to the GPU when any buffer is
private. Each `_encode` call validates every argument, device, bound and
overlap and allocates all scratch before it opens a compute encoder, never
reads shared inputs on the CPU, accepts 4-byte-aligned offsets, and can write
a 12-word summary: `{total, aux, peak}`, a status code (`0` ok, `1`
NONFINITE, `2` RANGE), `{items, aux_count, iters, 0}`, the scaled
sum-of-squares pair, `output_rms`, and the raw status bits.
`bm_lidar_info` reports the GPU / CPU item split, iterations, a per-solver
total and maximum, `output_rms` and `output_peak` over the primary output.

## 2. Algorithms and Identities

### 2.1 Ground plane (`ground`)

Hypothesis `h` of scan `s` takes three distinct points chosen by a 32-bit
hash of `(seed, s, h)`, forms `n = (p1 - p0) x (p2 - p0) / |...|`, rejects
degenerate triples and normals with `|n_z| < min_nz`, orients `n_z >= 0`, and
counts inliers `|n^T p + d| <= tau`. The best count wins (lowest `h` on ties).
Each refinement pass takes the inliers of the current plane, their mean and
covariance, and replaces `n` by the eigenvector of the smallest eigenvalue
(six cyclic Jacobi sweeps); `d = -n^T mean`. The GPU scores hypotheses with one
simdgroup thread per hypothesis streaming 32-point broadcasts and sums the
refinement in double-float; the CPU counts four points per NEON vector.

Checked identities: a tilted plane under 40% obstacles is recovered to
`< 1e-5` of the pure-double least-squares plane of the true ground with every
label correct, `|n| = 1` and `n_z > 0` to `1e-6`, a rigid motion of the cloud
moves the plane exactly as `(R n, d - (R n)^T t)` to `1e-5`, an outlier-free
cloud reproduces its double PCA plane to `1e-5`, and 1, 10 threads, GPU,
HETERO and AUTO agree.

### 2.2 Normals and FPFH (`fpfh`)

Each normal is the smallest-eigenvalue eigenvector of the covariance of the
point and its `K` neighbours, summed in ascending index order so it depends on
the neighbour set only, oriented toward the viewpoint; curvature is
`lambda_0 / (lambda_0 + lambda_1 + lambda_2)`. Pair features follow Rusu's
Darboux frame (source chosen by the smaller `|n . d|` angle): `theta =
atan2(w . n_t, n_s . n_t)`, `alpha = v . n_t`, `phi = n_s . d / |d|`, binned
into 11 bins each. SPFH counts are scaled to 100 per sub-histogram, and
`FPFH_i = SPFH_i + (1/K) sum_j SPFH_j / |p_i - p_j|`, renormalized so each
sub-histogram sums to 100. `atan2` is a Cephes-style polynomial rounded
identically on both sides.

Checked identities: planar normals equal the plane normal and curvature is 0
to `1e-6`; normals on a sphere point radially to `1e-4`; FPFH is invariant to a
rigid motion of the cloud and viewpoint to `1e-5` of the histogram scale; each
sub-histogram sums to 100; normals match a pure-double PCA to `1e-5` and
descriptors a pure-double FPFH; GPU, HETERO and CPU outputs are bit-identical.

### 2.3 NDT (`ndt`)

A transformed point `q = R p + t` falls in voxel `(ix, iy, iz)`; with
`r = q - mu` and `m = r^T Sigma^-1 r` the score is `-d1 sum exp(-d2/2 m)`.
Under the left perturbation `exp(xi) T`, `xi = (omega, nu)`, the Jacobian of
`q` is `[-[q]x | I]`, so the gradient is `sum c (q x u, u)` with `u =
Sigma^-1 r`, `c = d1 d2 exp(-d2/2 m)`, and the Gauss-Newton Hessian is
`sum c J^T Sigma^-1 J`. Each iteration solves `(H + lambda diag H) xi = -g`
by Cholesky and applies `T <- exp(xi) T` with the SE(3) left Jacobian,
re-orthonormalizing `R`. One 256-thread threadgroup handles a scan.

Checked identities: a cloud of voxel means seen from a known pose is aligned
to `1e-4`; at the identity with sources on the means the step is 0 to `1e-6`;
the analytical gradient matches central differences of an independent double
score to `1e-4` of its norm; `R^T R = I` and `det R = 1` to `1e-6`.

### 2.4 GICP (`gicp`)

With `r_i = R p_i + t - q_i` and `M_i = C_B + R C_A R^T + eps I`, the cost is
`sum rho(r_i^T M_i^-1 r_i)` (plain, Huber or Tukey). Gradient and
Gauss-Newton Hessian use the same `[-[q]x | I]` Jacobian with IRLS weight
`rho'(e) / e`. Levenberg-Marquardt accepts a trial when its cost, evaluated
with covariances frozen at the best rotation, does not exceed the best cost;
that is the objective the gradient describes, and judging trials with
covariances rotated by the trial pose rejected most steps. The GPU accumulates
costs in double-float.

Checked identities: plane-to-plane recovery to `1e-5` with residual `< 1e-5`,
the point-to-point case (`C_A = 0`, `C_B = I`) equals the closed-form
Horn / Kabsch alignment to `1e-5`, Tukey recovers the pose exactly under 20%
gross outliers and Huber stays within `1e-2` where least squares does not,
and `R` is orthonormal to `1e-6`.

### 2.5 PointPillars (`pillar`)

A point is dropped outside `z_min <= z <= z_max` or the `H x W` grid; within a
pillar only the first `max_per_pillar` points by index are kept. Features are
`{x, y, z, i, x - x_c, y - y_c, z - z_c, x - x_p, y - y_p}` with the centroid
`c` of the kept points and pillar centre `p`. The linear layer and BatchNorm
fold into `w' = w gamma / sqrt(var + eps)`, `b' = (bias - mean) gamma /
sqrt(var + eps) + beta`; the output is `max(0, w'^T f + b')` max-pooled per
pillar, 0 in empty pillars. The GPU ranks points per pillar in index order
with one simdgroup per scan, prefix-sums the kept counts, scatters point lists,
and writes `[C][H][W]` densely with one thread per (pillar, channel); the
centroid is summed in index order on both sides, so outputs match the CPU bit
for bit.

Checked identities: centroid offsets sum to 0 in every pillar, empty pillars
are 0, shuffling the points leaves the tensor unchanged, clipping and the cap
keep exactly the expected points, and the tensor matches a pure-double
reference to `1e-5`.

### 2.6 Full waveform (`waveform`)

`y(t) = b + sum_k A_k exp(-(t - mu_k)^2 / (2 sigma_k^2))` is fitted by
Levenberg-Marquardt on the analytical Jacobian `(1, e, A e u / sigma,
A e u^2 / sigma)`, `u = (t - mu) / sigma`. Without an initial guess the
baseline comes from the window ends and echoes start at the largest untaken
local maxima of the `[1 2 1]/4`-smoothed pulse. A trial with `A_k <= 0` or
`sigma_k < sigma_min` is rejected like a cost increase. Echoes return sorted
by `mu`. On the GPU each pulse is one simdgroup: its threads write Jacobian rows of
32 samples to threadgroup memory and each thread accumulates up to four of the
`(n+1)(n+2)/2` entries of `[J r]^T [J r]`.

Checked identities: 2- and 3-echo pulses are recovered to `1e-4`, the
Jacobian matches central differences of the double model to `1e-5`,
`sum (y - b) = sum A_k sigma_k sqrt(2 pi)` to `1e-4`, and amplitudes and widths
stay positive.

## 3. Whole-Machine Execution

`BM_LIDAR_HETERO` splits scans, points or pulses between the GPU and the CPU
at the closest index where every writable output starts on a 128-byte cache
line, and falls back to the GPU alone when no such index exists (for example
at a 4-byte offset). FPFH splits run as three phase-synchronous command
buffers (normals, SPFH, FPFH) because each phase reads the previous phase's
results for neighbours on either side.

Calibration is keyed by shape. Call 0 warms both sides; call 1 keeps at least
65% on the GPU to ramp its clock; call 2 starts a three-call GPU-alone burst;
call 3 runs the calibrated split; call 4 probes the CPU alone only when its
rate is at least twice the GPU's and the GPU share is at most 0.35. GPU rates
come from command-buffer `GPUStartTime` / `GPUEndTime`, read on the next call
because they become available about 50 us after the shared-event signal; CPU
rates from the CPU share's own time. Split and GPU-alone wall times decide
between them; an upward GPU clock jump of more than 1.25x discards the stored
GPU-alone time and triggers a new burst. `bm_gpu_lidar_set_split` overrides
the fraction under a mutex.

## 4. Safety Contract

- Validation is ARG, then NONFINITE, then RANGE, for parameters, shared
  buffers and private buffers alike; GPU validation kernels set status bits
  that the compute kernels read through a threadgroup broadcast and barrier
  before any early return.
- Inputs that overflow float32 in covariances, the pillar linear layer, the
  waveform area or a pose return `BM_ERR_RANGE`; `double -> float` casts are
  checked; weighted exponentials skip `exp` arguments below `-87` and treat
  `m` that would overflow as RANGE.
- Kernels hold no dynamically indexed thread-local arrays; per-thread
  histograms and solver scratch live in threadgroup memory.
- All six `_encode` entry points compose in one command buffer at 4-byte
  offsets without touching bytes outside their ranges.

## 5. Verification Summary

- `test_lidar` (CPU): 8,566 checks; `test_lidar hw`: 406 checks; both pass
  under Release, Debug, ASan+UBSan and TSan builds with
  `-Wall -Wextra -Werror` on C and Objective-C, sanitizers set to
  `halt_on_error=1`.
- CPU == GPU == HETERO == AUTO: ground planes to `1e-5`, heights to `1e-4`,
  labels exact; FPFH normals and descriptors and the PointPillars tensor
  bit-identical; NDT and GICP poses to `1e-5`; waveform parameters to `1e-4`
  relative; `output_rms`, `output_peak` and totals to `1e-5` relative.
- `otool -L libbaremetal.dylib` lists Foundation, Metal, IOKit,
  CoreFoundation, libobjc and libSystem only; `nm -u` shows no Accelerate,
  vDSP, BLAS, LAPACK, MPS, BNNS, vForce, vImage or CoreML symbol.
- `bm vs --corrupt base` and `--corrupt ours` exit 1 for all six cases (12/12).

## 6. M4 Pro Benchmarks

### 6.1 Head-to-head `bm vs --cold --reps 3` (default shapes)

`ours` is `BM_LIDAR_HETERO`; the base is the fastest passing of the
candidates in the trials (`MPSGraph` exL1/exL0/L1/L0 for ground and
PointPillars, Accelerate `cblas` / `vForce` / `$NEWLAPACK` with 10-core GCD,
zero-malloc 10-core GCD). Ratios above 1 mean `ours` is faster. All 48 rows
pass their checks and favour `ours`: `1.63x - 12.04x` hot, `1.61x - 12.32x`
cold. Other worktrees were building and testing during the run (load average
16 - 29), which mostly slows the CPU-heavy baselines and the CPU share of
HETERO.

| Case | Size | Base (hot) | Base hot (ms) | Ours hot (ms) | Hot ratio | Base cold (ms) | Ours cold (ms) | Cold ratio | Ours error |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `lidar.hetero.ground.f32` | `16x16384x256` | `gcd.10c` | 2.071 | 0.697 | 2.97x | 2.073 | 1.286 | 1.61x | `plane=5.96e-08 height=1.19e-06` |
| `lidar.hetero.ground.f32` | `32x16384x256` | `gcd.10c` | 5.531 | 1.079 | 5.13x | 4.871 | 1.818 | 2.68x | `plane=5.96e-08 height=1.19e-06` |
| `lidar.hetero.ground.f32` | `32x32768x256` | `gcd.10c` | 10.863 | 1.582 | 6.87x | 8.790 | 1.932 | 4.55x | `plane=5.96e-08 height=1.67e-06` |
| `lidar.hetero.ground.f32` | `64x32768x256` | `gcd.10c` | 18.656 | 2.584 | 7.22x | 16.189 | 2.805 | 5.77x | `plane=5.96e-08 height=1.67e-06` |
| `lidar.hetero.fpfh.f32` | `8192x16` | `vforce.10c` | 1.069 | 0.656 | 1.63x | 1.521 | 0.923 | 1.65x | `normal=2.44e-05 fpfh=1.53e-05 binflip=0.00e+00` |
| `lidar.hetero.fpfh.f32` | `16384x16` | `vforce.10c` | 2.091 | 0.646 | 3.24x | 2.395 | 1.087 | 2.20x | `normal=1.33e-05 fpfh=1.53e-05 binflip=0.00e+00` |
| `lidar.hetero.fpfh.f32` | `16384x32` | `vforce.10c` | 2.646 | 1.421 | 1.86x | 2.634 | 1.511 | 1.74x | `normal=1.79e-05 fpfh=1.53e-05 binflip=0.00e+00` |
| `lidar.hetero.fpfh.f32` | `32768x32` | `vforce.10c` | 5.271 | 0.847 | 6.22x | 5.239 | 1.840 | 2.85x | `normal=4.47e-07 fpfh=1.53e-05 binflip=0.00e+00` |
| `lidar.hetero.ndt.f32` | `32x4096x12` | `vforce+lapack.10c` | 3.297 | 0.530 | 6.22x | 3.308 | 0.593 | 5.58x | `pose max_abs=6.54e-07` |
| `lidar.hetero.ndt.f32` | `64x4096x12` | `vforce+lapack.10c` | 5.808 | 0.915 | 6.35x | 5.836 | 3.210 | 1.82x | `pose max_abs=6.54e-07` |
| `lidar.hetero.ndt.f32` | `64x8192x12` | `vforce+lapack.10c` | 11.680 | 1.250 | 9.35x | 12.872 | 1.279 | 10.06x | `pose max_abs=6.33e-07` |
| `lidar.hetero.ndt.f32` | `128x8192x12` | `vforce+lapack.10c` | 23.693 | 1.968 | 12.04x | 24.240 | 1.968 | 12.32x | `pose max_abs=6.41e-07` |
| `lidar.hetero.gicp.f32` | `32x4096x12` | `gcd.10c` | 6.299 | 0.756 | 8.33x | 6.324 | 1.081 | 5.85x | `pose max_abs=4.80e-06` |
| `lidar.hetero.gicp.f32` | `64x4096x12` | `lapack.10c` | 11.305 | 1.548 | 7.30x | 11.299 | 2.038 | 5.54x | `pose max_abs=4.80e-06` |
| `lidar.hetero.gicp.f32` | `64x8192x12` | `gcd.10c` | 22.376 | 2.741 | 8.16x | 22.460 | 2.637 | 8.52x | `pose max_abs=5.51e-06` |
| `lidar.hetero.gicp.f32` | `128x8192x12` | `lapack.10c` | 48.368 | 4.941 | 9.79x | 42.133 | 4.931 | 8.54x | `pose max_abs=6.77e-06` |
| `lidar.hetero.pillar.f32` | `16x32768x32` | `gcd.10c` | 5.659 | 1.800 | 3.15x | 5.763 | 2.737 | 2.11x | `bev max_rel=0.00e+00` |
| `lidar.hetero.pillar.f32` | `32x32768x32` | `cblas.10c` | 9.114 | 3.188 | 2.86x | 9.069 | 2.748 | 3.30x | `bev max_rel=0.00e+00` |
| `lidar.hetero.pillar.f32` | `32x65536x32` | `cblas.10c` | 18.744 | 5.322 | 3.52x | 18.449 | 5.314 | 3.47x | `bev max_rel=0.00e+00` |
| `lidar.hetero.pillar.f32` | `64x65536x32` | `cblas.10c` | 32.897 | 8.197 | 4.01x | 32.494 | 9.300 | 3.49x | `bev max_rel=0.00e+00` |
| `lidar.hetero.waveform.f32` | `2048x128x3` | `vforce+lapack.10c` | 13.751 | 3.596 | 3.82x | 19.244 | 3.695 | 5.21x | `params max_rel=9.95e-08` |
| `lidar.hetero.waveform.f32` | `4096x128x3` | `gcd.10c` | 28.913 | 6.574 | 4.40x | 27.490 | 15.718 | 1.75x | `params max_rel=1.38e-07` |
| `lidar.hetero.waveform.f32` | `4096x256x3` | `vforce+lapack.10c` | 58.260 | 9.714 | 6.00x | 58.200 | 10.400 | 5.60x | `params max_rel=9.94e-08` |
| `lidar.hetero.waveform.f32` | `8192x256x3` | `vforce+lapack.10c` | 118.658 | 18.799 | 6.31x | 115.563 | 19.276 | 6.00x | `params max_rel=1.10e-07` |

A repeat of the same command on a busier machine (load average 18 - 29, with
other jobs on the performance cores) again passed all 48 rows and favoured
`ours` in each, `2.36x - 36.15x` hot and `2.94x - 20.42x` cold. Those ratios
are inflated: the hot baselines ran up to 7.6 times slower than above
(`ndt 128x8192x12`: 76.5 ms against 23.7 ms), while hot `ours`, mostly on the
GPU, slowed by at most 2.6 times. The table keeps the less contended run.

In the run above `MPSGraph` compiled and passed for ground and PointPillars
and lost every default-shape trial: the ground graph materializes the `[S, N, H]` residual
tensor (27.5 ms at `64x32768x256` against 14.4 ms for GCD), and the
PointPillars graph's scatter-add / scatter-max take 59 ms at `64x65536x32`
against 32.9 ms for `cblas`. It won the trials at two small PointPillars
survey shapes below. FPFH, NDT, GICP and
waveform have no `MPSGraph` candidate: the graph API has no batched small
linear solve or eigen-solver for the per-scan 6x6 and per-pulse Levenberg-
Marquardt systems or the per-point 3x3 PCA, and expressing FPFH histogramming
as one-hot reductions over `N x K x 33` would not be a fair Apple path.

### 6.2 20-shape non-default survey (`seed = 204`, `--reps 1`)

Prime and odd shapes drawn with `random.Random(204)`; all 20 pass their checks
and 19 favour `ours` (`1.92x - 10.52x`). `fpfh 4241x23` measured `0.78x` in the
survey pass; three reruns gave `1.65x`, `1.67x` (`--reps 1`) and `1.28x`
(`--reps 3`), so that row is within run-to-run noise of a small shape whose
HETERO calibration is still probing.

The repeat on the busier machine passed all 20 shapes and favoured `ours` in
all 20 (`1.47x - 24.47x`, `fpfh 4241x23` at `1.81x`), with the same caveat
about slowed CPU baselines.

| Case | Shape | Base | Base (ms) | Ours (ms) | Ratio | Ours error |
|---|---|---|---:|---:|---:|---|
| `lidar.hetero.ground.f32` | `47x7151x257` | `gcd.10c` | 2.413 | 1.181 | 2.04x | `plane=1.19e-07 height=1.19e-06` |
| `lidar.hetero.ground.f32` | `23x8893x193` | `gcd.10c` | 2.047 | 0.506 | 4.05x | `plane=5.96e-08 height=1.43e-06` |
| `lidar.hetero.ground.f32` | `61x16649x89` | `gcd.10c` | 3.912 | 1.364 | 2.87x | `plane=1.19e-07 height=1.19e-06` |
| `lidar.hetero.ground.f32` | `19x16433x193` | `gcd.10c` | 2.845 | 0.800 | 3.56x | `plane=5.96e-08 height=1.19e-06` |
| `lidar.hetero.fpfh.f32` | `4409x23` | `gcd.10c` | 0.964 | 0.368 | 2.62x | `normal=2.21e-06 fpfh=1.53e-05 binflip=0.00e+00` |
| `lidar.hetero.fpfh.f32` | `4241x23` | `gcd.10c` | 0.650 | 0.832 | 0.78x | `normal=1.70e-06 fpfh=1.53e-05 binflip=0.00e+00` |
| `lidar.hetero.fpfh.f32` | `28099x29` | `vforce.10c` | 6.363 | 1.557 | 4.09x | `normal=1.76e-06 fpfh=1.53e-05 binflip=0.00e+00` |
| `lidar.hetero.ndt.f32` | `127x3889x7` | `vforce+lapack.10c` | 6.036 | 0.976 | 6.18x | `pose max_abs=6.41e-07` |
| `lidar.hetero.ndt.f32` | `29x2789x9` | `vforce+lapack.10c` | 1.301 | 0.382 | 3.40x | `pose max_abs=6.18e-07` |
| `lidar.hetero.ndt.f32` | `127x2851x7` | `vforce+lapack.10c` | 4.343 | 2.229 | 1.95x | `pose max_abs=6.63e-07` |
| `lidar.hetero.gicp.f32` | `23x3457x11` | `lapack.10c` | 3.722 | 0.888 | 4.19x | `pose max_abs=3.58e-06` |
| `lidar.hetero.gicp.f32` | `53x2633x9` | `lapack.10c` | 7.228 | 0.749 | 9.65x | `pose max_abs=8.94e-06` |
| `lidar.hetero.gicp.f32` | `109x7333x9` | `lapack.10c` | 28.310 | 2.692 | 10.52x | `pose max_abs=1.19e-05` |
| `lidar.hetero.pillar.f32` | `13x36691x47` | `mpsg.l0.ev` | 6.614 | 2.049 | 3.23x | `bev max_rel=0.00e+00` |
| `lidar.hetero.pillar.f32` | `5x13553x47` | `mpsg.l1.ev` | 1.306 | 0.682 | 1.92x | `bev max_rel=0.00e+00` |
| `lidar.hetero.pillar.f32` | `53x40343x37` | `cblas.10c` | 24.060 | 5.375 | 4.48x | `bev max_rel=0.00e+00` |
| `lidar.hetero.pillar.f32` | `41x47507x11` | `cblas.10c` | 7.860 | 2.872 | 2.74x | `bev max_rel=0.00e+00` |
| `lidar.hetero.waveform.f32` | `3931x509x3` | `vforce+lapack.10c` | 138.135 | 16.352 | 8.45x | `params max_rel=1.16e-07` |
| `lidar.hetero.waveform.f32` | `1861x509x3` | `vforce+lapack.10c` | 61.464 | 7.628 | 8.06x | `params max_rel=9.51e-08` |
| `lidar.hetero.waveform.f32` | `593x509x2` | `gcd.10c` | 12.615 | 1.826 | 6.91x | `params max_rel=9.45e-08` |

### 6.3 Sustained holds (`6 x 30 s`, `BM_LIDAR_HETERO`, `info == NULL`)

Each solver ran back to back for 30 s at its largest default shape: 55,444
calls in 180 s with no error status, and the last output of each hold passed
the same check as the head-to-head runs. The median of the last 5 s stayed
within 3.1% of the median of the first 5 s for every solver; the largest
slowdown was 2.6% (`fpfh`). The load average was about 29 before and after the
holds because of other jobs, and `waveform` ran about twice as slow as in
section 6.1.

| Workload | Wall (s) | Calls | Early 0-5 s median (ms) | Late 25-30 s median (ms) | All median (ms) | Early / late | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ground 64x32768x256` | 30.00 | 8,067 | 3.451 | 3.348 | 3.404 | 103.1% | 0 |
| `fpfh 32768x32` | 30.00 | 26,620 | 0.995 | 1.021 | 1.008 | 97.4% | 0 |
| `ndt 128x8192x12` | 30.00 | 12,126 | 2.215 | 2.173 | 2.186 | 101.9% | 0 |
| `gicp 128x8192x12` | 30.00 | 4,932 | 5.807 | 5.727 | 5.808 | 101.4% | 0 |
| `pillar 64x65536x32` | 30.00 | 2,908 | 10.078 | 10.027 | 10.065 | 100.5% | 0 |
| `waveform 8192x256x3` | 30.00 | 791 | 37.388 | 38.025 | 37.726 | 98.3% | 0 |
