# Compressible Euler and Ideal MHD Engine (`mhd`)

`include/baremetal/mhd.h` provides a 3D finite-volume shock-capturing
engine for the compressible Euler equations and ideal magnetohydrodynamics
(MHD): batched HLLC and HLLD Riemann fluxes, WENO5-Z and MUSCL interface
reconstruction, and multi-step SSPRK3 solvers for Euler and for ideal MHD
with staggered magnetic fields and upwind constrained transport. Each
operation runs on the CPU, on the GPU, or split across both at once
(`BM_MHD_HETERO`). Under it there are 10-thread NEON loops and Metal
kernels compiled at runtime under `MTLMathModeSafe`. `libbaremetal.dylib`
links no Apple compute framework.

Machine for every number below: Apple M4 Pro (`Mac16,7`), 10 performance
and 4 efficiency cores, 20-core GPU, 24 GiB LPDDR5X, macOS 27.2
(`26B123`). The streaming reference is 229 GB/s for the CPU (`bm mem`,
10 threads).

## 1. API

### Data

Conserved states are float32, interleaved per cell or interface:

| Equations | Floats | Order |
|---|---:|---|
| Euler | 5 | `rho, rho*u, rho*v, rho*w, E` |
| Ideal MHD | 8 | `rho, rho*u, rho*v, rho*w, E, Bx, By, Bz` |

The field absorbs `1/sqrt(4 pi)`, so `E = p/(gamma-1) + rho|v|^2/2 +
|B|^2/2`. Grid cell `(i, j, k)` has index `(k ny + j) nx + i`, and batched
grids sit back to back. An MHD grid also carries its face-centred field as
one buffer of `bm_mhd_face_count(nx, ny, nz) = (nx+1) ny nz + nx (ny+1) nz
+ nx ny (nz+1)` floats: all `Bx` x-faces, then `By`, then `Bz`, each in
the same `(k, j, i)` order with the face axis one longer. On a periodic
axis the upper face duplicates face 0; inputs read face 0 and outputs
write both. The cell-centred `Bx, By, Bz` in `U` are the averages of each
cell's two faces.

### Operations

| Operation | CPU | GPU and whole machine | `_encode` |
|---|---|---|---|
| Riemann fluxes, `n` interfaces with normal x | `bm_cpu_mhd_riemann_f32` | `bm_gpu_mhd_riemann_f32` | `bm_gpu_mhd_riemann_f32_encode` |
| Reconstruction along x, y or z | `bm_cpu_mhd_reconstruct_f32` | `bm_gpu_mhd_reconstruct_f32` | `bm_gpu_mhd_reconstruct_f32_encode` |
| Euler steps over `n_batch` grids | `bm_cpu_mhd_euler_step_f32` | `bm_gpu_mhd_euler_step_f32` | `bm_gpu_mhd_euler_step_f32_encode` |
| Ideal MHD steps over `n_batch` grids | `bm_cpu_mhd_step_f32` | `bm_gpu_mhd_step_f32` | `bm_gpu_mhd_step_f32_encode` |

Each takes a parameter block with a matching `*_params_check`. Riemann
takes the solver (`BM_MHD_HLLC` on 5 floats, `BM_MHD_HLLD` on 8), the wave
speed bounds (`BM_MHD_WAVE_EINFELDT` or `BM_MHD_WAVE_DAVIS`) and `gamma`
in `(1, 5]`. Reconstruction takes the grid, `n_var` (1 to 8), the axis,
the method (`BM_MHD_RECON_WENO5Z` or MUSCL with MC, minmod or van Leer
limiters), the boundary rule along the axis and `odd_var_mask`, the
variables that change sign in reflected cells. It writes `ql` (the state
from the cell below each face) and `qr` (from the cell above), `n_var`
floats per face over `axis extent + 1` faces. The steppers take the grid
(`dx, dy, dz`, a boundary rule per axis), the reconstruction, the wave
speed bounds, `gamma`, `n_steps`, and either a fixed `dt` or `dt = 0` with
a CFL number (default 0.4) for an adaptive step per grid and step. The MHD
stepper takes periodic and outflow axes; reflecting walls are Euler only.

Every operation returns `BM_OK`, `BM_ERR_ARG` for malformed arguments,
`BM_ERR_NONFINITE` when an input holds a NaN or infinity, and
`BM_ERR_RANGE` when a finite state has `rho <= 0` or `p <= 0`, when
fluxes or wave speeds overflow, or when an adaptive step is not finite and
positive. `BM_ERR_NONFINITE` wins over `BM_ERR_RANGE` on every path. The
steppers check every state that enters and leaves a Runge-Kutta stage and
stop at the first stage that fails; outputs are unspecified after an
error.

`bm_mhd_info`, when passed, reports the items run on each side, the steps
taken, the time grid 0 advanced, its last `dt`, the largest signal speed
(Riemann), the normalized `max |div B|` of the final MHD state and the
GPU time. It is filled on `BM_OK` only. A non-NULL `info` makes GPU paths
wait for timestamps, so timed loops pass `NULL`.

### Modes and buffers

`bm_gpu_mhd_create` takes a mode: `BM_MHD_CPU`, `BM_MHD_GPU`,
`BM_MHD_HETERO`, or `BM_MHD_AUTO` (the CPU below a work threshold, the GPU
above it, the GPU for private buffers). CPU and HETERO reject a private
buffer in any slot with `BM_ERR_ARG`; GPU, AUTO and all four `_encode`
calls accept private and shared buffers at any 4-byte-aligned offset.
`bm_gpu_mhd_set_split(ctx, f)` fixes HETERO's GPU share to `f` in
`(0, 1)`; `f = 0` restores adaptive calibration.

Each `_encode` call checks bounds, overlaps and pipeline limits and
allocates its scratch before it opens a compute encoder on the caller's
command buffer, so a failed call leaves the buffer as it was. It may write
an optional 16-byte summary: `{max signal speed, 0, 0, status}` for
Riemann, `{0, 0, 0, status}` for reconstruction and `{t of grid 0, last
dt of grid 0, normalized div B (MHD), status}` for the steppers, with
status `0.0f`, `1.0f` (`NONFINITE`) or `2.0f` (`RANGE`). Scratch returns
to a per-slot pool through `MTLSharedEvent` signals; the engine never
installs a completion handler. Outputs may not overlap inputs, except an
exact `u_in == u_out` or `b_in == b_out` alias in the steppers.

## 2. How it runs

### CPU (`src/cpu_mhd.c`)

Riemann batches split into equal parts across up to 10 pool threads, at
least 4096 interfaces each. HLLC runs blocks of 256 interfaces through one
branch-free loop: each branch of the solver becomes a select and each
error check a bit mask, so the compiler vectorizes it 4 wide, and the
fluxes match the scalar solver bit for bit. HLLD runs one interface per
iteration. Reconstruction walks blocks of up to 128 faces along an x line:
it gathers each variable's stencil cells into contiguous rows (unrolled
for 5 and 8 variables), reconstructs the block in branch-free loops that
the compiler vectorizes 4 wide, checks finiteness in vector passes and
interleaves the result back. The steppers run grid by grid in passes over
the pool: primitives and signal speeds per cell, one flux pass per axis
(reconstruction of the primitive variables plus the Riemann solver), the
constrained-transport edge fields, the face update and the cell update.
Scratch persists across calls.

### GPU (`src/gpu_mhd.m`)

Riemann and reconstruction are one kernel each, one interface or face per
thread, plus two tiny kernels that clear and fill the summary. A stepper
call encodes all its steps into one command buffer: per SSPRK3 stage a
primitive kernel, a per-grid control kernel (the step size reduction, the
error and halt flags), three flux kernels, three edge-field kernels and a
face kernel for MHD, and the cell update, followed by the divergence
kernel and the summary. Batched grids run in the same dispatches. A grid
whose stage fails halts in the control word and the rest of its kernels
skip it, so the host never reads back between steps.

The WENO5-Z weights use `fast::divide` for their three ratios and the
normalization. On values scaled by the stencil maximum every denominator
lies in `[1e-30, 200]` and the weight sum in `[1, 1e32]`, inside that
function's 2.5-ulp domain. These four divisions held the kernel at about
128 GB/s at `96^3`; without them it runs at about 225 GB/s. The scale
`1/s` stays exact, and the rest of the library keeps IEEE division.

### Whole machine (`BM_MHD_HETERO`)

Riemann interfaces and reconstruction faces split into a GPU head and a
CPU tail on 128-byte boundaries; the steppers split whole grids, and a
single grid runs on the GPU. The split comes from timings kept per shape:
calls 0 and 1 warm up at 85% GPU, calls 2 to 5 wait for GPU timestamps
and fit the CPU and GPU rates and the launch latency, and the share is
refit on calls 8 and 16 and every 64th call after. A rate model misses
fixed costs: the GPU's launch and clock ramp on short calls, or a whole
grid left on the CPU. So each shape also times GPU-only calls, three back
to back with only the last one sampled because the GPU clock lags the
load a split left it, and one CPU-only call while its splits take under
2 ms. It runs on whichever side alone beats the spin-waited splits, and
the split must win by 10% to stay: the CPU share draws power the GPU
clock needs, so a narrow win does not last. All three timings fall fast
and rise slowly, the first call after 20 ms idle is not sampled, and each
64-call recalibration measures them again.

## 3. Mathematics

### Riemann solvers

HLLC (Toro) solves the Euler equations with three waves. The outer bounds
are Einfeldt's, `SL = min(uL - cL, u~ - c~)` and `SR = max(uR + cR, u~ +
c~)` from Roe averages, or Davis's, `min(uL - cL, uR - cR)` and `max(uL +
cL, uR + cR)`. The contact speed is Batten's:

```
S* = (pR - pL + rhoL uL (SL - uL) - rhoR uR (SR - uR))
     / (rhoL (SL - uL) - rhoR (SR - uR))
```

HLLD (Miyoshi and Kusano, 2005) adds the two rotational discontinuities
of ideal MHD: five waves, four intermediate states. The bounds are
`min(uL, uR) - max(cfL, cfR)` and `max(uL, uR) + max(cfL, cfR)` with the
fast magnetosonic speeds, or Davis's. The total pressure is constant
across the fan and `SM` is the HLL contact speed. Where the star-state
denominator `rho (S - u)(S - SM) - Bn^2` falls within `1e-6` of its two
terms' magnitude, the star state keeps the outer tangential velocity and
field instead of dividing by a vanishing number, as Miyoshi and Kusano
prescribe for that degenerate case. Both solvers take the normal field
as `Bn = (BxL + BxR) / 2` and return a zero flux for it.

### Reconstruction

WENO5-Z (Borges and others, 2008) blends three third-order candidate
stencils with weights `w_k = d_k (1 + tau5 / (beta_k + eps))`, `d = (0.1,
0.6, 0.3)`, `tau5 = |beta_0 - beta_2|`. The engine computes the weights on
values divided by the stencil's largest magnitude, with `eps = 1e-30`, so
they do not depend on the scale of the data, nothing overflows for any
finite input, and a constant stencil returns its value exactly. A stencil
below `FLT_MIN` returns the centre cell. MUSCL extrapolates half a cell
with the MC, minmod or van Leer limited slope on the same scaled values.

Inside the steppers the reconstruction runs on primitive variables
(density, normal and tangential velocity, pressure, tangential field). A
side whose reconstructed density or pressure is not positive and finite
falls back to the first-order cell value.

### Time integration

The steppers use the three-stage strong-stability-preserving Runge-Kutta
scheme of Shu and Osher:

```
U1 = U + dt L(U)
U2 = 3/4 U + 1/4 (U1 + dt L(U1))
U3 = 1/3 U + 2/3 (U2 + dt L(U2))
```

An adaptive step is `dt = cfl / max over cells of sum_a (|v_a| + c_a) /
d_a`, taken at the first stage of each step with the sound speed (Euler)
or the fast magnetosonic speed along each axis (MHD). The update is
dimensionally unsplit: each cell sums the flux differences of all three
axes.

### Constrained transport

The MHD stepper keeps `B` on cell faces and advances it with the edge
electric fields: `dB_a/dt = -(dE_c/db - dE_b/dc)` for `(a, b, c)` cyclic.
The Riemann fluxes of the tangential field are the electric field at each
face centre. An edge takes the four faces that share it and, following
Gardiner and Stone (2005), adds two derivative corrections built from the
cell-centre field `E = -(v x B)`:

```
E_edge = (Eb0 + Eb1 + Ec0 + Ec1) / 4 + (A1 - A2) / 4 + (B1 - B2) / 4
```

Each correction is the difference between a face value and the adjacent
cell-centre value, taken on the upwind side of that face's mass flux, or
the average of both sides when the mass flux is zero.

Because every face update is a discrete curl, `div B` of each cell stays
at its initial value to machine precision; the steppers report the
normalized `max |div_h B| h / max |B|`, scaled cell by cell so it cannot
overflow.

## 4. Tests (`tests/test_mhd.m`)

`test_mhd` checks the CPU engine; `test_mhd hw` (`mhd_hw`, label `hw`)
runs the same physics on the GPU and HETERO engines and adds the hardware
checks. The references are independent double-precision implementations
in the test file. Values from the final run:

| Check | Result |
|---|---|
| HLLC / HLLD fluxes against double, Einfeldt and Davis bounds | `rel_l2` 1.25e-7, 1.36e-7, 1.80e-7, 1.68e-7 |
| Consistency `F(U, U) = F(U)`, mirror symmetry, Rankine-Hugoniot shocks and contacts | worst relative jump error 6.3e-7 |
| HLLD contact and tangential discontinuities, HLLD at `B = 0` against HLLC | pass |
| WENO5-Z / MUSCL against double | `rel_l2` 4.2e-8; constants exact, ramps exact, no new extrema |
| WENO5-Z convergence on smooth data | L1 order 5.16 and 5.37 |
| Euler stepper against double (WENO5-Z, MUSCL-MC) | `rel_l2` 9.2e-8, 9.2e-8 |
| Periodic conservation (mass, momentum, energy) | 2.3e-7, 5.3e-8, 2.2e-7 relative |
| Sod tube along x, y and z against the exact solution | density L1 3.015e-3 on each axis |
| Acoustic wave phase speed | 1.00025 (exact 1) |
| Sedov blast, MUSCL and WENO5-Z | positive to the end, mirror asymmetry 7.5e-7 and 2.7e-7 |
| MHD stepper against double (two cases) | `U` 3.6e-7 / 3.8e-7, face `B` 1.4e-5 / 1.2e-5, `div B` 3.0e-7 / 2.1e-7 |
| Orszag-Tang vortex | `div B` 1.1e-6; mass, momentum, energy 4.4e-7, 4.4e-9, 4.4e-7 |
| Magnetized blast | `div B` 6.2e-7; mass and energy 2.6e-7, 2.5e-7 |
| Circularly polarized Alfven wave | phase speed 0.99602 (exact 1), `div B` 0 |
| Brio-Wu shock tube against double | `U` 2.9e-7, `B` 2.0e-7, `Bx` bit for bit |
| `NONFINITE` over `RANGE` on every path, argument and parameter checks | pass |
| In-place stepping, 4 threads on one engine | pass |
| `hw`: GPU and HETERO physics, private-buffer matrix, `_encode` chains at 4-byte offsets with `0xA5` canaries, fixed and 66-call adaptive splits (66 of 66 ensemble calls split), 4 callers on one handle | pass |

Every commit builds without warnings in Release, and the full Release
`ctest` passes 221 of 221. Debug, ASan+UBSan and TSan builds also build
without warnings, and `test_mhd` and `mhd_hw` pass under each with no
sanitizer report. `check_streaming.sh` finds no SVE outside streaming
mode. The library links only Foundation, Metal, IOKit, CoreFoundation,
libobjc and libSystem. `mhd.h` compiles as C11 and as C++17 with `-Wall
-Wextra -Wpedantic -Werror`. `bm info` output is unchanged.

## 5. CPU, GPU and HETERO

Medians of back-to-back calls, at least 2 s per mode, `info = NULL`, one
engine per mode (`BM_MHD_CPU`, `BM_MHD_GPU`, `BM_MHD_HETERO`):

| Workload | CPU (ms) | GPU (ms) | HETERO (ms) | HETERO plan | HETERO / best single | GPU / CPU |
|---|---:|---:|---:|---|---:|---:|
| HLLC, 8388608 interfaces | 5.859 | 2.690 | 2.370 | 72% GPU | 1.13x | 2.18x |
| HLLD, 8388608 interfaces | 45.290 | 4.561 | 4.562 | GPU only | 1.00x | 9.93x |
| WENO5-Z along x, `96^3`, 5 variables | 1.565 | 0.437 | 0.490 | 76% GPU | 0.89x | 3.58x |
| Euler WENO5-Z + HLLC, `96^3` x 4 steps | 265.725 | 18.273 | 18.286 | GPU only | 1.00x | 14.54x |
| Ideal MHD WENO5-Z + HLLD + CT, `80^3` x 4 steps | 301.025 | 26.688 | 26.703 | GPU only | 1.00x | 11.28x |
| Euler ensemble, 8 x `48^3` x 4 steps | 269.833 | 18.653 | 18.648 | GPU only | 1.00x | 14.47x |

The steppers run 11 to 15 times faster on the GPU than on the 10 CPU
cores, so HETERO keeps every grid there. HLLC at 8M interfaces is where
the CPU adds enough: HETERO gives it 28% of the interfaces and runs 13%
faster than the GPU alone. HLLD's scalar CPU path is too slow to help.
WENO5-Z at `96^3` is the miss: HETERO runs 11% behind the GPU alone.
Inside HETERO its splits take about 0.43 ms and its GPU-only calls about
0.49 ms, both slower than the GPU engine's 0.44 ms. The CPU share draws
power the GPU clock needs, and the clock has not recovered by the next
GPU-only call.

## 6. `bm vs` head to head

`bm vs <case> --cold` on the default sizes. Hot is back-to-back calls;
cold is 200 samples, each after the caches are flushed. Every size checks
100% of both sides' outputs against pure-double references (`rel_l2` and
`max_abs`). The baselines are MPSGraph in four execution variants with and
without `MTLSharedEvent` waits, Accelerate vDSP/vForce over 10 GCD
threads, and fused zero-malloc 10-core GCD loops (the compiler
vectorizes the HLLC and HLLD loops 4 wide); the table shows the fastest
that passed. At every default
size that was the GCD loop. In the selection trials MPSGraph's best
variant ran 2.4 to 8.2 times slower than it.

| Case | Size | Fastest passing baseline | Base hot (ms) | Ours hot (ms) | Hot | Cold | Ours throughput |
|---|---|---|---:|---:|---:|---:|---:|
| `mhd.hetero.riemann_hllc.f32` | `262144` | `gcd.10c` | 0.422 | 0.184 | **2.30x** | 2.56x | 1.43 G interfaces/s |
| `mhd.hetero.riemann_hllc.f32` | `1048576` | `gcd.10c` | 1.629 | 0.639 | **2.55x** | 3.75x | 1.64 G interfaces/s |
| `mhd.hetero.riemann_hllc.f32` | `4194304` | `gcd.10c` | 6.447 | 1.365 | **4.72x** | 4.31x | 3.07 G interfaces/s |
| `mhd.hetero.riemann_hllc.f32` | `8388608` | `gcd.10c` | 12.986 | 2.548 | **5.10x** | 4.75x | 3.29 G interfaces/s |
| `mhd.hetero.riemann_hlld.f32` | `262144` | `gcd.10c` | 1.122 | 0.513 | **2.19x** | 4.41x | 0.51 G interfaces/s |
| `mhd.hetero.riemann_hlld.f32` | `1048576` | `gcd.10c` | 4.427 | 0.698 | **6.34x** | 2.75x | 1.50 G interfaces/s |
| `mhd.hetero.riemann_hlld.f32` | `4194304` | `gcd.10c` | 17.723 | 2.324 | **7.63x** | 7.43x | 1.81 G interfaces/s |
| `mhd.hetero.riemann_hlld.f32` | `8388608` | `gcd.10c` | 35.620 | 4.544 | **7.84x** | 7.75x | 1.85 G interfaces/s |
| `mhd.hetero.weno5_reconstruct.f32` | `32x32x32` | `gcd.10c` | 0.078 | 0.065 | **1.20x** | 0.96x | 0.52 G faces/s |
| `mhd.hetero.weno5_reconstruct.f32` | `48x48x48` | `gcd.10c` | 0.201 | 0.206 | 0.98x | 1.31x | 0.55 G faces/s |
| `mhd.hetero.weno5_reconstruct.f32` | `64x64x64` | `gcd.10c` | 0.439 | 0.331 | **1.33x** | 2.42x | 0.81 G faces/s |
| `mhd.hetero.weno5_reconstruct.f32` | `96x96x96` | `gcd.10c` | 1.416 | 0.514 | **2.75x** | 4.14x | 1.74 G faces/s |
| `gpu.mhd.euler_step.f32` | `32x32x32x8` | `gcd.10c` | 19.032 | 1.831 | **10.39x** | 10.39x | 143 M cell-steps/s |
| `gpu.mhd.euler_step.f32` | `48x48x48x8` | `gcd.10c` | 51.575 | 4.751 | **10.86x** | 10.63x | 186 M cell-steps/s |
| `gpu.mhd.euler_step.f32` | `64x64x64x8` | `gcd.10c` | 112.161 | 10.831 | **10.36x** | 10.40x | 194 M cell-steps/s |
| `gpu.mhd.euler_step.f32` | `96x96x96x4` | `gcd.10c` | 187.389 | 18.296 | **10.24x** | 10.22x | 193 M cell-steps/s |
| `gpu.mhd.ideal_mhd_step.f32` | `32x32x32x8` | `gcd.10c` | 31.278 | 3.757 | **8.32x** | 8.53x | 70 M cell-steps/s |
| `gpu.mhd.ideal_mhd_step.f32` | `48x48x48x8` | `gcd.10c` | 88.139 | 10.632 | **8.29x** | 8.34x | 83 M cell-steps/s |
| `gpu.mhd.ideal_mhd_step.f32` | `64x64x64x6` | `gcd.10c` | 152.701 | 19.490 | **7.83x** | 7.77x | 81 M cell-steps/s |
| `gpu.mhd.ideal_mhd_step.f32` | `80x80x80x4` | `gcd.10c` | 190.964 | 26.669 | **7.16x** | 7.17x | 77 M cell-steps/s |
| `mhd.hetero.euler_ensemble.f32` | `4x32x32x32x4` | `gcd.10c` | 29.306 | 2.871 | **10.21x** | 10.23x | 183 M cell-steps/s |
| `mhd.hetero.euler_ensemble.f32` | `8x32x32x32x4` | `gcd.10c` | 55.494 | 5.581 | **9.94x** | 10.01x | 188 M cell-steps/s |
| `mhd.hetero.euler_ensemble.f32` | `4x48x48x48x4` | `gcd.10c` | 92.755 | 9.448 | **9.82x** | 9.85x | 187 M cell-steps/s |
| `mhd.hetero.euler_ensemble.f32` | `8x48x48x48x4` | `gcd.10c` | 185.055 | 18.654 | **9.92x** | 9.93x | 190 M cell-steps/s |

Two entries lose: WENO5-Z at `48^3` hot (0.98x) and at `32^3` cold
(0.96x). These calls take 0.07 to 0.2 ms. There the GPU launch and clock
ramp cost about what they save, and HETERO's best plan lands within 4% of
the baseline's 10-core loop. `--corrupt base` and `--corrupt ours` exit 1
on all six cases (12 of 12), and `--cold --reps 3` passes on all six.

## 7. 20-shape random survey (`seed = 141`)

Twenty shapes off the default sizes, drawn by Python's
`random.Random(141)`: log-uniform interface counts from 65536 to 8388608,
grid sides from 24 to 112, 2 to 8 steps and up to 8 grids. They run under
the default hot policy. All 20 pass the pure-double checks and all win,
from 1.33x to 10.70x. The largest peak RSS of any run was 1.03 GB
(`/usr/bin/time -l`).

| # | Case | Size | Fastest passing baseline | Base (ms) | Ours (ms) | Speedup |
|---:|---|---|---|---:|---:|---:|
| 1 | `mhd.hetero.riemann_hllc.f32` | `806462` | `vdsp+vforce.10c` | 2.026 | 0.526 | **3.85x** |
| 2 | `mhd.hetero.riemann_hllc.f32` | `75874` | `gcd.10c` | 0.140 | 0.054 | **2.58x** |
| 3 | `mhd.hetero.riemann_hllc.f32` | `2942792` | `gcd.10c` | 4.527 | 1.035 | **4.37x** |
| 4 | `mhd.hetero.riemann_hllc.f32` | `154963` | `gcd.10c` | 0.259 | 0.109 | **2.37x** |
| 5 | `mhd.hetero.riemann_hlld.f32` | `1935495` | `gcd.10c` | 8.601 | 1.194 | **7.20x** |
| 6 | `mhd.hetero.riemann_hlld.f32` | `66057` | `gcd.10c` | 0.368 | 0.247 | **1.49x** |
| 7 | `mhd.hetero.riemann_hlld.f32` | `241649` | `gcd.10c` | 1.036 | 0.505 | **2.05x** |
| 8 | `mhd.hetero.riemann_hlld.f32` | `997955` | `gcd.10c` | 4.213 | 0.692 | **6.09x** |
| 9 | `mhd.hetero.weno5_reconstruct.f32` | `111x67x76` | `gcd.10c` | 0.912 | 0.542 | **1.68x** |
| 10 | `mhd.hetero.weno5_reconstruct.f32` | `54x58x89` | `gcd.10c` | 0.467 | 0.352 | **1.33x** |
| 11 | `mhd.hetero.weno5_reconstruct.f32` | `68x103x85` | `gcd.10c` | 0.966 | 0.575 | **1.68x** |
| 12 | `gpu.mhd.euler_step.f32` | `93x47x44x7` | `gcd.10c` | 73.218 | 6.843 | **10.70x** |
| 13 | `gpu.mhd.euler_step.f32` | `68x70x96x3` | `gcd.10c` | 71.772 | 7.165 | **10.02x** |
| 14 | `gpu.mhd.euler_step.f32` | `93x56x84x6` | `gcd.10c` | 137.497 | 13.762 | **9.99x** |
| 15 | `gpu.mhd.ideal_mhd_step.f32` | `54x40x54x4` | `gcd.10c` | 45.026 | 5.812 | **7.75x** |
| 16 | `gpu.mhd.ideal_mhd_step.f32` | `50x34x57x8` | `gcd.10c` | 79.874 | 9.766 | **8.18x** |
| 17 | `gpu.mhd.ideal_mhd_step.f32` | `38x75x47x8` | `gcd.10c` | 104.401 | 13.152 | **7.94x** |
| 18 | `mhd.hetero.euler_ensemble.f32` | `2x45x43x41x5` | `gcd.10c` | 43.676 | 4.180 | **10.45x** |
| 19 | `mhd.hetero.euler_ensemble.f32` | `6x44x42x38x2` | `gcd.10c` | 44.163 | 4.533 | **9.74x** |
| 20 | `mhd.hetero.euler_ensemble.f32` | `2x24x33x24x4` | `gcd.10c` | 10.497 | 1.086 | **9.67x** |


## 8. 30-second holds

Each workload runs back to back for 30 s with `info = NULL`. First / last
divides the median of the first 5 s by the median of the last 5 s.

| Workload | Mode | Calls | First 5 s (ms) | Last 5 s (ms) | Median (ms) | First / last | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| HLLC, 8388608 interfaces | HETERO | 12071 | 2.434 | 2.441 | 2.402 | 99.7% | 3492 M interfaces/s |
| HLLD, 8388608 interfaces | HETERO | 6513 | 4.580 | 4.599 | 4.584 | 99.6% | 1830 M interfaces/s |
| WENO5-Z along x, `96^3`, 5 variables | HETERO | 60311 | 0.455 | 0.482 | 0.485 | 94.3% | 1844 M faces/s |
| Euler WENO5-Z + HLLC, `96^3` x 4 steps | GPU | 1639 | 18.288 | 18.309 | 18.296 | 99.9% | 193 M cell-steps/s |
| Ideal MHD WENO5-Z + HLLD + CT, `80^3` x 4 steps | GPU | 1123 | 26.693 | 26.762 | 26.693 | 99.7% | 77 M cell-steps/s |
| Euler ensemble, 8 x `48^3` x 4 steps | HETERO | 1563 | 18.669 | 18.683 | 18.681 | 99.9% | 189 M cell-steps/s |

The GPU-only and mostly-GPU workloads hold within 0.4%. WENO5-Z at `96^3`
ends 6% slower than it starts, the same CPU-share drift section 5
describes.

## 9. Limits

- WENO5-Z is not positivity preserving. In a Sedov blast near vacuum the
  scheme can produce a negative pressure in a cell after enough steps,
  and the steppers stop with `BM_ERR_RANGE` instead of clipping it. The
  same run in double precision fails at the same point; the
  first-order face fallback protects the fluxes, not the cell update.
  MUSCL runs these problems to the end.
- The MHD stepper takes periodic and outflow boundaries only.
- `bm_mhd_info` is only filled on `BM_OK`.
- The CPU HLLD path is scalar: about 53 ns per interface per thread,
  against 14 ns for the vectorized loop of the GCD baseline. At 8M
  interfaces the CPU alone takes 45 ms against the baseline's 36 ms; HETERO
  wins by running HLLD on the GPU.
- WENO5-Z at `32^3` to `48^3` (0.07 to 0.2 ms a call) ties the 10-core
  baseline within 4% (section 6).
- GPU and CPU results agree to about `1e-7` relative, not bit for bit: the
  GPU WENO5-Z weights use `fast::divide` (section 2) and the compilers
  fuse different multiply-adds.
- HETERO picks its plan from timings. When other load on the machine
  changes, the plan can lag by up to one 64-call window, and a split that
  slows the GPU clock over a long loop can run up to 11% behind the GPU
  alone (WENO5-Z, section 5).
