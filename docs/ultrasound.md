# Medical Ultrasound and Photoacoustic Imaging Engine (`ultrasound`)

`include/baremetal/ultrasound.h` implements six imaging kernels: delay-and-sum
receive beamforming with a coherence factor, coherent plane-wave compounding
with an optional subarray Capon (MVDR) beamformer, zero-angle Stolt f-k
migration, a 2D nonlinear Westervelt wave solver, Kasai color-flow Doppler,
and photoacoustic universal back-projection with its exact adjoint. Each runs
on the CPU (`src/cpu_ultrasound.c`, the performance cores through the shared
pool), on the GPU (`src/gpu_ultrasound.m`, Metal compiled at run time with
`MTLMathModeSafe`), or on both at once over unified memory
(`BM_ULTRASOUND_HETERO`). `libbaremetal.dylib` calls no Apple compute
framework (`Accelerate`, `vDSP`, `vForce`, `cblas`, `LAPACK`, `MPS`,
`MPSGraph`, `BNNS`, `vImage`, `CoreML`).

Measurements are from the Apple M4 Pro (`Mac16,7`): 10 performance and 4
efficiency cores, 20-core G16 GPU, 24 GiB unified memory, macOS 27.2. The
machine was shared with other builds during every run below; each table lists
the load average `bm vs` reported.

## 1. Interface

All arrays are dense `float32` (complex values interleaved `re, im`) except
the Westervelt cell indices (`uint32_t`). Batches are contiguous, frame-major.

| Kernel | Inputs | Outputs | Entry points |
|---|---|---|---|
| Delay-and-sum | `iq [F, E, S]` complex, `elem_x [E]` | `img [F, Z, X]` complex; optional `cf [F, Z, X]`, `bmode [F, Z, X]` dB | `bm_{cpu,gpu}_ultrasound_das_f32[_encode]` |
| Compounding | `iq [F, A, E, S]` complex, `angles [A]`, `elem_x [E]` | `img [F, Z, X]` complex; optional `diag [F, Z, X, 4]` | `bm_{cpu,gpu}_ultrasound_cpwc_f32[_encode]` |
| Stolt | `rf [F, T, X]` real | `img [F, T, X]` complex | `bm_{cpu,gpu}_ultrasound_stolt_f32[_encode]` |
| Westervelt | `p [F, Z, X]`, optional `p_prev`, `src_idx [K]`, `src_sig [K, N]`, `sens_idx [M]` | `p_out`, optional `p_prev_out`, `trace [F, M, N]`, `diag [F, 4]` | `bm_{cpu,gpu}_ultrasound_westervelt_f32[_encode]` |
| Doppler | `iq [P, N]` complex | `vel [P]`; optional `var [P]`, `pow [P]` dB, `r [P, 4]` | `bm_{cpu,gpu}_ultrasound_doppler_f32[_encode]` |
| Photoacoustic | UBP/DAS: `sig [F, D, T]`; forward: `img [F, Y, X]`; `sensor_xy [D, 2]`, optional `weight [D]` | UBP/DAS: `img [F, Y, X]`; forward: `sig [F, D, T]` | `bm_{cpu,gpu}_ultrasound_pat_f32[_encode]` |

`bm_ultrasound_<kernel>_params_default` fills a usable parameter block and
`bm_ultrasound_<kernel>_params_check` validates one. Checks return
`BM_ERR_ARG` for structural problems (counts, enums, flags, any buffer past
4 GiB), then `BM_ERR_NONFINITE` for non-finite parameters, then
`BM_ERR_RANGE` for values out of range; positive parameters must be at least
`FLT_MIN`. Data-dependent errors follow the same order: a non-finite result
or input that reaches an output is `BM_ERR_NONFINITE`; a steering angle at or
past 90 degrees, a Westervelt cell index outside the grid, a Westervelt
denominator `1 - k p` below 0.5 (the solution has left the weakly nonlinear
regime) or a non-positive photoacoustic weight sum is `BM_ERR_RANGE`.

`bm_ultrasound_info` reports the items each processor took, the step count,
and statistics of the primary output: the sum of magnitudes, the root mean
square (from a scaled sum of squares, so it cannot overflow), the peak
magnitude, and a per-kernel auxiliary value (largest coherence factor,
largest MVDR distortion `|1^H w - 1|`, largest final field energy, largest
speed, or the photoacoustic weight sum).

### Modes and encoders

`bm_gpu_ultrasound_create` takes a device, a queue and a mode.
`BM_ULTRASOUND_CPU` and `BM_ULTRASOUND_HETERO` need shared buffers;
`BM_ULTRASOUND_AUTO` runs small work on the CPU, private buffers on the GPU,
and everything else split. The `_encode` entry points append to a caller's
command buffer and return without waiting. They validate every argument on the
host, accept private buffers and 4-byte offsets, never read a caller buffer
on the CPU, and report data errors through an optional 12-word summary:

| Words | Content |
|---|---|
| 0..2 | total, auxiliary value, peak (float) |
| 3 | status: 0 OK, 1 non-finite, 2 range (float) |
| 4..7 | items, auxiliary count, steps, 0 (uint32) |
| 8..9 | sum-of-squares scale and sum (float) |
| 10 | root mean square (float) |
| 11 | raw status bits |

## 2. Methods and the identities the tests prove

### 2.1 Delay-and-sum with coherence factor

A 0-degree plane wave and receive element `e` at `(x_e, 0)` give the two-way
delay `tau = (z + sqrt((x - x_e)^2 + z^2)) / c`. The channel is sampled at
`s = (tau - t0) fs` with linear or Keys (`a = -1/2`) cubic interpolation and
rotated by `exp(+i 2 pi f_demod tau)`, which undoes the demodulation phase of
an echo from that pixel. Elements outside `|x - x_e| <= z / (2 F#)` are
skipped; the rest carry a rect, Hann or Tukey weight of `u = (x - x_e) / (z /
(2 F#))`. The image is `sum w v / sum w`, and the Mallart-Fink coherence factor
is `|sum v|^2 / (M sum |v|^2)` over the `M` elements whose stencil fits the
record. The phase is reduced to cycles first (`cyc - rint(cyc)` is exact for
every float), then by quarter cycles, so the sine and cosine polynomials only
see `|x| <= pi / 4`; the same polynomial runs on both processors.

Proven: a synthetic point echo focuses on its own pixel with `CF = 1` to
`1e-5`; constant channels give unity gain to `1e-6` under a Tukey window;
`0 <= CF <= 1` everywhere; shifting the array and the grid together leaves the
image unchanged to `1e-5`; the image agrees with a double-precision reference
to `1e-5`.

### 2.2 Plane-wave compounding and MVDR

Steered transmits use `tau = (z cos t_a + x sin t_a + sqrt((x - x_e)^2 +
z^2)) / c`. DAS mode sums the per-angle normalized images, so a scatterer seen
in phase by every angle has gain `N_a`. MVDR mode sums each delayed channel
over angles, forms the spatially smoothed covariance over the `n_elem - L + 1`
subarrays of length `L` (row 0 by direct sums, the rest by the sliding update
`S(i+1, j+1) = S(i, j) - x_i x_j^* + x_(K+i) x_(K+j)^*`), loads the diagonal by
`loading tr(R) / L`, and solves `R a = 1` by complex Cholesky. The weights
`w = a / (1^H a)` are renormalized with a compensated sum so `1^H w` stays at
1 to float precision. `diag` reports `1^H w`, `w^H R w` (as `|G^H w|^2` minus
the loading) and `1^H R 1 / L^2`.

Proven: steered echoes add to `N_a = 5` to `1e-5`; `|1^H w - 1| < 1e-6` on
noisy data; on a Zadoff-Chu channel sequence (perfect periodic
autocorrelation, so `R = I`) the weights collapse to `1/L`, `w^H R w = 1/L` to
`1e-6`; `w^H R w <= 1^H R 1 / L^2` everywhere; DAS mode agrees with a double
reference to `1e-5`.

### 2.3 Stolt migration

For a scatterer at `(x0, z0)` under a 0-degree plane wave the recorded field
has the phase `exp(-i kx x0 - i (w / c + kz) z0)`. Substituting `K = w / c +
kz` gives `w = c (K^2 + kx^2) / (2 K)` for `|K| >= |kx|`, which measured in bins
is `b = m + rho^2 j^2 / m` with `rho = nt c / (2 nx dx fs)`. Each kx column
of the 2D spectrum is interpolated at those bins (linear or Keys), scaled by
the Jacobian `1 - rho^2 j^2 / m^2` unless `NO_JACOBIAN` is set, and inverse
transformed; the image depth step is `c / (2 fs)`.

Proven: a diffraction hyperbola collapses to its scatterer's pixel; a flat
reflector at sample 160 maps to depth row 160 in every column; a circular
shift in x shifts the image by the same amount to `1e-5`; the image energy
never exceeds the input energy on random data; both interpolations agree with
a double-precision FFT reference to `1e-5`.

### 2.4 Westervelt propagation

`p_tt (1 - k p) = c^2 lap(p) + delta lap(p_t) + k p_t^2` with `k = 2 beta /
(rho c^2)` advances by leapfrog, with `p_t` the backward difference and the
fourth-order Laplacian `(16 (p_(i-1) + p_(i+1)) - (p_(i-2) + p_(i+2)) - 30
p_i) / (12 h^2)` per axis. Ghost cells are antisymmetric about a zero half a
cell past each edge (`p_(-1) = 0`, `p_(-2) = -p_0`), which makes the discrete
Laplacian symmetric with the Dirichlet sine modes as exact eigenvectors. The
optional sponge multiplies the update as `g (2 p - g p_prev + dt^2 p_tt)`
with `g = 1 - s ((w - d) / w)^2` inside `w` cells of an edge. Sources add
`dt^2 s(t)` after each step. The reported energy `h^2 / 2 sum [((p^n -
p^(n-1)) / dt)^2 / c^2 - p^n lap(p^(n-1))]` is the quantity leapfrog conserves
exactly for a symmetric Laplacian.

Proven: with `beta = delta = 0` the energy holds to `1e-4` over 300 steps; a
sine mode started on the discrete dispersion relation `cos(w dt) = 1 + (c dt /
h)^2 (l_z + l_x) / 2` keeps that frequency to `1e-4` over 200 steps and is
within `2e-3` of `c |k|`; the second harmonic of a driven source scales as
`beta p0^2` (doubling beta doubles it, doubling the drive quadruples it) to
`1e-2`; swapping source and sensor gives the same trace to `1e-5`; a mirror-
symmetric start stays symmetric to `1e-6`; with `delta > 0` the energy falls in
every segment; the field agrees with a double-precision solver to `1e-5`.

### 2.5 Kasai Doppler

Each ensemble is projected off an orthonormal polynomial basis (order 0, 1 or
2, built by twice-applied Gram-Schmidt in double and shared by both
processors). With `R1 = sum r_(n+1) r_n^*` and `R0` the mean of the two lag-0
sums over the same pairs, `|R1| <= R0` holds by Cauchy-Schwarz and AM-GM, and
a pure tone gives `|R1| = R0` exactly, so the variance `2 PRF^2 (1 - |R1| /
R0) (c / (4 pi f0))^2` is zero for it.

Proven: pure tones return their velocity to `1e-6` of the Nyquist range with
variance below `1e-6` of its scale; a DC clutter of `1e3` leaves residual
power below `1e-10` of the input (over 100 dB) for every wall order;
conjugating the input negates the velocity exactly; `|R1| <= R0` on noisy data;
velocities agree with a double reference to `1e-5`.

### 2.6 Photoacoustic back-projection

UBP forms `b_d(t) = 2 p_d(t) - 2 t p_d'(t)` (central differences inside,
one-sided at the ends) and back-projects `sum_d w_d b_d(|r - r_d| / c) / sum_d
w_d` with linear interpolation; DAS mode skips the derivative. The forward
mode spreads `w_d / sum w * p0(r)` onto the two samples around `|r - r_d| /
c` with the same linear weights, so it is the transpose of DAS mode.

Proven: a Gaussian-windowed N-wave from an off-center absorber reconstructs
its peak on the absorber's pixel; `<F x, y> = <x, F^T y>` to `1e-5`; a
centered absorber seen by a symmetric ring gives an image equal to its
transpose to `1e-5`; reconstruction is linear to `1e-5`; UBP agrees with a
double reference to `1e-5`.

## 3. Architecture

### CPU

Rows, frames, fields or pixels go to the shared performance-core pool in
contiguous chunks. Float expressions are written in a fixed operand order with
`FP_CONTRACT OFF`, so one thread and ten threads give the same bits. The
Westervelt interior stencil runs four cells per NEON register and Doppler runs
four pixels per register, each register element following the scalar order. The
Stolt CPU path transforms rows, then each kx column (temporal FFT, remap,
inverse) and then rows again, in place in the output.

### GPU

Delay-and-sum, compounding (DAS mode), Doppler and back-projection use one
thread per output value. MVDR packs four pixels per threadgroup, each with
its channel vector and Cholesky factor in threadgroup memory, so no thread
array is indexed at run time. Stolt runs three threadgroup-resident radix-2
passes: blocks of up to eight rows are transformed and written as `[kx][t]`
runs of up to eight values into a scratch buffer; one threadgroup per kx then
does the temporal FFT, the remap and the inverse on a contiguous row; blocks
of rows are read back, inverse transformed and scaled. Threadgroup memory is
sized per call, and twiddles come from a per-threadgroup table of `k / n`
fractions that reproduce the CPU's values exactly. Westervelt encodes one
dispatch per step, plus one more per step when there are sources or
sensors, and skips the ghost-cell logic for interior cells.

Every multi-simdgroup kernel decides an early exit through a threadgroup flag
behind a barrier, so whole threadgroups leave together, and barriers fence
both device and threadgroup memory. Each GPU kernel matches the CPU's float
expressions under `#pragma clang fp contract(off)`: delay-and-sum and
Westervelt match the CPU bit for bit in the tests, and the other kernels agree
to well inside `1e-5`.

### HETERO

A synchronous call splits its items (image rows, frames, fields, pixels or
sensor traces) at a boundary where every output starts on a 128-byte line, so
the two processors never share a cache line; when the outputs are not
128-byte aligned the call stays on the GPU. A shape-keyed table calibrates the
split: call 0 warms both sides at 75 % GPU, call 1 keeps at least 65 % on the
GPU while the CPU tail measures a warm CPU rate, call 2 times the GPU alone,
call 3 runs the calibrated split, and call 4 times the CPU alone only when it
measured at least twice the GPU rate on at most 35 % of the work. A GPU rate
that jumps by more than 1.25x drops the GPU-alone time measured before it; the
split recalibrates every 64 calls; `bm_gpu_ultrasound_set_split` fixes the
split behind a mutex.
## 4. Verification

`tests/test_ultrasound.m` runs 228 CPU checks (`ctest` name `test_ultrasound`) and 412 hardware checks (`ultrasound_hw`, label `hw`). The CPU half proves the identities listed in section 2 against double-precision references and checks that one thread and ten threads give identical bits. The hardware half compares every pillar across CPU, GPU, HETERO with a fixed 50 % split and AUTO (all within `1e-5`, with delay-and-sum and Westervelt bit-identical to the CPU, and `output_peak` within `1e-6`), runs private buffers and the mode rules, drives a single NaN sample, an out-of-range angle, an out-of-grid Westervelt index, a Westervelt state past the weakly nonlinear limit and a zero photoacoustic weight sum to their status codes on the GPU and under HETERO, encodes all six kernels into one command buffer eight times at byte offset 4 with `0xA5` guard bytes that must survive and summary words that must carry the item counts and status, pushes 66 calls through the split calibration, checks a fixed 37 % split and the fallback to the GPU for unaligned outputs, and runs four threads through one context. The suite passes under ASan with UBSan and under TSan, both with `halt_on_error=1`.

## 5. M4 Pro results

`bm vs <case> --cold --reps 3` at the default shapes. Ratios above 1 mean ours is faster; times are per call in milliseconds. The base is the fastest passing Apple path picked per shape and mode. Every row passed its check against the double-precision reference (`rel_l2 <= 1e-3`).

### 5.1 Default shapes (44 of 48 hot and cold readings faster)

| Case | Shape | Hot base | Base ms | Ours ms | Hot ratio | Cold base | Base ms | Ours ms | Cold ratio | Load |
|---|---|---|---|---|---|---|---|---|---|---|
| `ultrasound.hetero.das.f32` | 256x128x128 | vforce.10c | 1.242 | 0.742 | 1.68 | gcd.10c | 1.539 | 0.729 | 2.11 | 10.28 |
| `ultrasound.hetero.das.f32` | 512x128x128 | vforce.10c | 2.919 | 0.549 | 5.32 | vforce.10c | 2.540 | 1.208 | 2.10 | 9.69 |
| `ultrasound.hetero.das.f32` | 512x256x128 | vforce.10c | 4.970 | 0.829 | 6.00 | vforce.10c | 4.422 | 1.999 | 2.21 | 9.69 |
| `ultrasound.hetero.das.f32` | 512x256x192 | vforce.10c | 6.221 | 0.742 | 8.38 | vforce.10c | 6.638 | 1.456 | 4.56 | 9.69 |
| `ultrasound.hetero.cpwc.f32` | 256x128x11 | vforce.10c | 14.348 | 2.148 | 6.68 | vforce.10c | 13.755 | 2.463 | 5.58 | 9.08 |
| `ultrasound.hetero.cpwc.f32` | 256x256x11 | vforce.10c | 24.635 | 4.418 | 5.58 | vforce.10c | 24.886 | 4.220 | 5.90 | 8.43 |
| `ultrasound.hetero.cpwc.f32` | 512x128x15 | vforce.10c | 43.536 | 4.153 | 10.48 | vforce.10c | 39.233 | 4.139 | 9.48 | 8.24 |
| `ultrasound.hetero.cpwc.f32` | 512x256x15 | vforce.10c | 78.116 | 7.311 | 10.68 | vforce.10c | 72.939 | 7.135 | 10.22 | 6.61 |
| `gpu.ultrasound.stolt.f32` | 8x256x128 | vdsp.10c | 0.367 | 0.357 | 1.03 | vdsp.10c | 0.355 | 0.465 | 0.76 | 5.76 |
| `gpu.ultrasound.stolt.f32` | 16x256x128 | vdsp.10c | 0.636 | 0.760 | 0.84 | vdsp.10c | 0.637 | 0.904 | 0.71 | 5.76 |
| `gpu.ultrasound.stolt.f32` | 8x512x256 | mpsg.l0.ev | 1.085 | 0.920 | 1.18 | mpsg.l0.ev | 1.132 | 1.221 | 0.93 | 5.76 |
| `gpu.ultrasound.stolt.f32` | 16x512x256 | mpsg.exl0 | 2.249 | 1.557 | 1.44 | mpsg.l0.ev | 2.354 | 2.012 | 1.17 | 5.76 |
| `gpu.ultrasound.westervelt.f32` | 128x128 | mpsg.exl1 | 26.392 | 1.670 | 15.80 | mpsg.exl1 | 26.517 | 2.101 | 12.62 | 5.62 |
| `gpu.ultrasound.westervelt.f32` | 256x128 | vdsp.10c | 9.227 | 1.851 | 4.98 | vdsp.10c | 7.668 | 1.863 | 4.12 | 5.62 |
| `gpu.ultrasound.westervelt.f32` | 256x256 | gcd.10c | 6.659 | 3.140 | 2.12 | gcd.10c | 6.289 | 3.162 | 1.99 | 5.33 |
| `gpu.ultrasound.westervelt.f32` | 512x128 | vdsp.10c | 14.310 | 5.317 | 2.69 | vdsp.10c | 15.143 | 5.297 | 2.86 | 5.33 |
| `ultrasound.hetero.doppler.f32` | 65536x16 | vdsp.10c | 0.385 | 0.196 | 1.97 | vdsp.10c | 0.375 | 0.216 | 1.74 | 5.33 |
| `ultrasound.hetero.doppler.f32` | 131072x16 | vdsp.10c | 0.427 | 0.253 | 1.69 | vdsp.10c | 0.434 | 0.239 | 1.81 | 5.33 |
| `ultrasound.hetero.doppler.f32` | 131072x32 | vdsp.10c | 0.707 | 0.472 | 1.50 | vdsp.10c | 0.696 | 0.438 | 1.59 | 5.14 |
| `ultrasound.hetero.doppler.f32` | 262144x32 | vdsp.10c | 1.347 | 0.566 | 2.38 | vdsp.10c | 1.387 | 0.945 | 1.47 | 5.14 |
| `ultrasound.hetero.pat.f32` | 128x128 | vforce.10c | 0.999 | 0.393 | 2.54 | vforce.10c | 0.390 | 0.201 | 1.94 | 5.14 |
| `ultrasound.hetero.pat.f32` | 256x128 | gcd.10c | 1.222 | 0.486 | 2.52 | gcd.10c | 1.155 | 0.577 | 2.00 | 5.14 |
| `ultrasound.hetero.pat.f32` | 256x256 | gcd.10c | 2.399 | 0.726 | 3.30 | gcd.10c | 2.273 | 1.181 | 1.93 | 5.14 |
| `ultrasound.hetero.pat.f32` | 512x256 | vforce.10c | 9.891 | 1.341 | 7.37 | gcd.10c | 9.929 | 1.497 | 6.63 | 5.14 |

Delay-and-sum, compounding and back-projection beat the fastest Apple path
(vForce or plain GCD on ten cores) by 1.7x to 10.7x; Westervelt beats
MPSGraph, vDSP and GCD by 2.0x to 15.8x; Doppler beats vDSP by 1.5x to 2.4x.
Stolt loses four readings: hot at 16 x 256 x 128 (0.84x) and cold at
8 x 256 x 128, 16 x 256 x 128 and 8 x 512 x 256 (0.76x, 0.71x, 0.93x), and
wins the other four (1.03x to 1.44x). Its three GPU passes run well short of
memory bandwidth: 16 x 512 x 256 moves about 92 MB in 1.43 ms of GPU time,
26 % of the 247 GB/s stream rate. At these sizes vDSP's FFT on ten cores is
fast, and the cold readings also pay for waking the GPU.

### 5.2 Twenty non-default shapes (`seed = 203`, `--reps 2`; 19 of 20 faster, 20 of 20 passing)

| Case | Shape | Base | Base ns | Ours ns | Ratio | Check |
|---|---|---|---|---|---|---|
| `ultrasound.hetero.das.f32` | 224x96x160 | vforce.10c | 1133291.5 | 679125.0 | 1.669 | pass |
| `ultrasound.hetero.das.f32` | 480x192x64 | vforce.10c | 1807729.5 | 446146.0 | 4.052 | pass |
| `ultrasound.hetero.das.f32` | 576x224x192 | vforce.10c | 5961000.5 | 910812.0 | 6.545 | pass |
| `ultrasound.hetero.das.f32` | 288x96x96 | vforce.10c | 887584.0 | 509250.0 | 1.743 | pass |
| `ultrasound.hetero.cpwc.f32` | 352x256x5 | vforce.10c | 17920854.0 | 1851312.5 | 9.680 | pass |
| `ultrasound.hetero.cpwc.f32` | 256x96x5 | vforce.10c | 8277708.0 | 1071791.5 | 7.723 | pass |
| `ultrasound.hetero.cpwc.f32` | 448x256x13 | gcd.10c | 305496250.0 | 6024708.5 | 50.707 | pass |
| `ultrasound.hetero.cpwc.f32` | 480x160x15 | vforce.10c | 56872792.0 | 4809896.0 | 11.824 | pass |
| `gpu.ultrasound.stolt.f32` | 16x128x128 | vdsp.10c | 442250.5 | 348708.0 | 1.268 | pass |
| `gpu.ultrasound.stolt.f32` | 4x256x64 | vdsp.10c | 226208.5 | 315312.5 | 0.717 | pass |
| `gpu.ultrasound.stolt.f32` | 16x512x128 | mpsg.l0.ev | 1226479.0 | 1021104.5 | 1.201 | pass |
| `gpu.ultrasound.westervelt.f32` | 288x80 | vdsp.10c | 14428020.5 | 2039312.5 | 7.075 | pass |
| `gpu.ultrasound.westervelt.f32` | 192x48 | vdsp.10c | 4132833.0 | 1429333.5 | 2.891 | pass |
| `gpu.ultrasound.westervelt.f32` | 352x80 | vdsp.10c | 117311479.0 | 2334479.5 | 50.252 | pass |
| `ultrasound.hetero.doppler.f32` | 327680x40 | mpsg.l0.ev | 8611312.0 | 1339250.0 | 6.430 | pass |
| `ultrasound.hetero.doppler.f32` | 262144x8 | vdsp.10c | 1049604.5 | 349374.5 | 3.004 | pass |
| `ultrasound.hetero.doppler.f32` | 327680x24 | vdsp.10c | 2155666.5 | 888583.0 | 2.426 | pass |
| `ultrasound.hetero.pat.f32` | 352x256 | vforce.10c | 6064333.5 | 765084.0 | 7.926 | pass |
| `ultrasound.hetero.pat.f32` | 320x96 | vforce.10c | 1988812.5 | 746166.5 | 2.665 | pass |
| `ultrasound.hetero.pat.f32` | 256x160 | vforce.10c | 2195333.5 | 827062.5 | 2.654 | pass |

### 5.3 Sustained runs (6 x 30 s, `info == NULL`)

| Kernel | Shape | Mode | Calls | Errors | First 2 s (ms) | Last 2 s (ms) | Drift |
|---|---|---|---|---|---|---|---|
| das | 512x256x128 | HETERO | 49037 | 0 | 0.658 | 0.607 | -7.77% |
| cpwc | 256x256x11 | HETERO | 12677 | 0 | 2.527 | 2.356 | -6.80% |
| stolt | 16x512x256 | GPU | 19656 | 0 | 1.535 | 1.526 | -0.61% |
| westervelt | 256x128 | GPU | 16177 | 0 | 1.857 | 1.857 | +0.01% |
| doppler | 262144x32 | HETERO | 49381 | 0 | 0.549 | 0.597 | +8.74% |
| pat | 256x256 | HETERO | 55326 | 0 | 0.488 | 0.481 | -1.41% |

The first Doppler and PAT holds were run while another process loaded the CPU and GPU (load average above 30); Doppler's last two seconds then took 11.2 ms and PAT ran at 8.9 ms throughout. The rows above are the reruns. A traced 20 s run of compounding at load 10 to 17 showed the calibration settling on the GPU alone at a steady 2.4 ms.

