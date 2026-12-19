# Baremetal Statistical Mechanics & Lattice Gauge Theory Engine (`lattice`)

A whole-machine Monte Carlo engine for lattice spin models and 4D lattice gauge theory on Apple Silicon. It runs on the 10-core normal-mode ARM64 NEON CPU (`src/cpu_lattice.c`), the Metal GPU (`src/gpu_lattice.m`, runtime-compiled MSL with `MTLMathModeSafe`), and both at once through unified memory (`BM_LATTICE_HETERO`). `libbaremetal.dylib` links no Apple compute framework: `nm -u` finds zero `Accelerate`, `vDSP`, `vForce`, `BNNS`, `MPS`, `MPSGraph`, `Sparse` or CoreML symbols.

Every chain is reproducible. Randomness comes from counter-based Philox-4x32-10, discrete acceptance uses integer thresholds computed in `double`, and the heatbath transcendentals are fma-only kernels shared by the C and MSL sources. A chain is therefore bitwise identical across thread counts and across CPU, GPU and HETERO, and the CPU engine is an exact reference for the GPU.

## Hardware & Measurement Baseline

All measurements below were collected on:
- **Machine:** Apple M4 Pro (`Mac16,7`), 10 P-cores + 4 E-cores, 20-core Metal GPU, 24 GiB LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references)
- **Software:** macOS 27.2 (`26B123`), Apple clang 21.0.0, CMake 4.0.3, Command Line Tools only (MSL compiled at runtime with `MTLMathModeSafe`)
- **Build:** Release (`-O3`, `-Wall -Wextra -Werror`, zero warnings), `info = NULL` inside every timed loop, zero `addCompletedHandler` callbacks, per-slot `MTLSharedEvent` scratch recycling

## Architecture Overview

| Pillar | Public API | CPU Engine (`src/cpu_lattice.c`) | GPU Engine (`src/gpu_lattice.m`) | `BM_LATTICE_HETERO` |
|---|---|---|---|---|
| **1. Ising & $q$-state Potts** | `bm_{cpu,gpu}_lattice_ising_sweep_f32` (+ `_encode`) | 10-core GCD over rows of one color; NEON Philox-4x32-10 four counters at a time, 64-site blocks of precomputed words, table lookup of integer Metropolis or heatbath thresholds | One thread per Philox call (4 sites of one color), `int8` spins, per-replica threshold table, 2 dispatches per sweep, all sweeps in one command buffer | Replica split |
| **2. XY ($O(2)$) & Heisenberg ($O(3)$)** | `bm_{cpu,gpu}_lattice_heisenberg_sweep_f32` (+ `_encode`) | Brown-Woch overrelaxation $\mathbf{s}' = 2\frac{\mathbf{s}\cdot\mathbf{h}}{|\mathbf{h}|^2}\mathbf{h} - \mathbf{s}$, exact $O(3)$ heatbath by inverse CDF of $e^{\beta|\mathbf{h}|\cos\theta}$, Best-Fisher von Mises $O(2)$ heatbath, symmetric Metropolis | Same arithmetic per site in MSL; overrelaxation passes first, then heatbath, per color | Replica split |
| **3. 4D $SU(2)$ Gauge** | `bm_{cpu,gpu}_lattice_su2_sweep_f32` (+ `_encode`) | Quaternion links, 6-plane staples in registers, 8-color checkerboard (4 directions x 2 parities), Kennedy-Pendleton heatbath for $\alpha \ge 2$ and Creutz below, Creutz overrelaxation | One thread per link of a color, 8 dispatches per pass, all passes and sweeps in one command buffer | Replica split |
| **4. 4D $SU(3)$ Gauge** | `bm_{cpu,gpu}_lattice_su3_sweep_f32` (+ `_encode`) | Cabibbo-Marinari heatbath and overrelaxation over the 3 $SU(2)$ subgroups, Gram-Schmidt reunitarization after every link update | Same per link in MSL, 18-float links | Replica split |
| **5. Observables & Wilson Loops** | `bm_{cpu,gpu}_lattice_measure_f32` (+ `_encode`) | Energy, magnetization, staggered magnetization, $C(r)$; plaquette, spatial/temporal plaquette, $1\times 2$ rectangle, Polyakov loop, mean link, planar $W(R,T)$, optional Morningstar-Peardon stout smearing (all or spatial links); `double` sums | Per-site walks with 48-bit double-float (Knuth TwoSum) threadgroup reductions, stout steps as ping-pong passes in the same command buffer | Replica split |
| **6. Whole-Machine HETERO** | `bm_gpu_lattice_create(..., BM_LATTICE_HETERO, ...)`, `bm_gpu_lattice_set_split` | Runs the CPU share of replicas on 10 cores while the GPU runs its share | Commits the GPU share in one command buffer before the CPU starts, then waits on an `MTLSharedEvent` (`waitUntilCompleted` on calibration calls) | Splits on 128-byte cache-line-disjoint replica boundaries; warm-clock EMA calibration, 64-call recalibration, CPU fallback at `frac <= 0`; a replica set with no such boundary goes whole to the device `AUTO` would pick |

### Key Implementation Details

- **Philox streams keyed by position.** Ising and Potts use counter `{m >> 2, r, 2 (sweep_offset + s) + color, 0}` with word `m = j w` for the `j`-th site of a color, so four consecutive sites share one Philox call. $O(n)$ uses `{v, r, sweep_offset + s, t}`, gauge links `{v, r, 16 (sweep_offset + s) + 4 mu + g, t}` with subgroup `g` and rejection trial `t < 64`. No RNG state is shared, so any thread count and any CPU/GPU split draws the same numbers, and `sweep_offset` continues a chain on fresh numbers.
- **Integer thresholds.** Acceptance probabilities are computed once per call in `double` and stored as 32-bit thresholds `floor(p 2^32)` (`0xFFFFFFFF` when `p >= 1 - 2^-32`); a site accepts when its Philox word is below the threshold. Potts heatbath draws from integer weights `W_k = floor(2^24 exp(...))`, taking the first state whose running sum exceeds `(w * sum W) >> 32`. The discrete models never touch float arithmetic, which is why CPU, GPU and HETERO agree bit for bit.
- **Shared fma-only transcendentals.** `sincos` of a turn, `log`, `exp`, `expm1` and `log1p` are written as exact range reductions plus fixed polynomials evaluated with `fma`, compiled from one source into C and MSL. With `MTLMathModeSafe` the GPU evaluates the same operations in the same order, so the continuous chains also match the CPU exactly (`rel_l2 = 0` in every parity check below).
- **Heatbath samplers.** $SU(2)$ uses Kennedy-Pendleton for $\alpha = \beta k \ge 2$ and Creutz inversion below it, with up to 64 rejection trials per link on independent counters; a link whose trials all reject is kept. $SU(3)$ applies the same sampler to each of the three $SU(2)$ subgroups (Cabibbo-Marinari), then reunitarizes by Gram-Schmidt on the first two rows and sets the third to their conjugate cross product, which keeps $\det U = 1$.
- **Stout smearing.** Each step forms $W = U A$ from the staple sum $A$, takes $X = \rho$ times the traceless anti-Hermitian part of $W^\dagger$, and sets $U' = e^{X} U$: the exponential scales $X$ to norm at most $1/2$, sums 10 Taylor terms and squares back, and the new link is reunitarized. `BM_LATTICE_SMEAR_SPATIAL` smears only spatial links with spatial staples, the usual input for static-potential Wilson loops.
- **Status semantics.** Every `_encode` validates bounds, overlaps, descriptors, `beta` and `field` and reserves scratch before it opens an encoder. Device-side data errors land in an optional 16-byte summary whose scaled reductions stay finite across `[FLT_MIN, FLT_MAX]`; `BM_ERR_NONFINITE` strictly outranks `BM_ERR_RANGE` on every path. `BM_LATTICE_CPU` and `BM_LATTICE_HETERO` reject `MTLStorageModePrivate` buffers with `BM_ERR_ARG`; `BM_LATTICE_GPU` and `BM_LATTICE_AUTO` run them on the device.

## Analytical & Physical Verification Proofs

Verified by `tests/test_lattice.m` (`test_lattice` on the CPU, 934 checks; `lattice_hw` on GPU, HETERO and AUTO, 1171 checks). Values below are the measured outputs of those checks.

1. **Exact $4 \times 4$ enumeration.** The periodic $4\times4$ Ising model ($\beta = 0.4$, $h = 0.1$) and three-state Potts model ($\beta = 0.9$, $h = 0.05$) are enumerated exactly ($2^{16}$ and $3^{16}$ states). 2048 replicas, each measured 60 times 4 sweeps apart after 60 thermalization sweeps; errors are replica-to-replica standard errors, and the heat capacity $C = \beta^2 N(\langle e^2\rangle - \langle e\rangle^2)$ uses a jackknife over replicas. Every observable lies within $3\sigma$:

   | Model / Update | $\langle E\rangle / N$ | $\langle |m| \rangle$ | $\langle m^2 \rangle$ | $C / N$ |
   |---|---|---|---|---|
   | Ising Metropolis | -1.45386(187) vs `-1.45195` (1.0&sigma;) | 0.78111(78) vs `0.78065` (0.6&sigma;) | 0.67591(99) vs `0.67531` (0.6&sigma;) | 0.84793(268) vs `0.85200` (1.5&sigma;) |
   | Ising heatbath | -1.45171(214) vs `-1.45195` (0.1&sigma;) | 0.78025(87) vs `0.78065` (0.5&sigma;) | 0.67518(108) vs `0.67531` (0.1&sigma;) | 0.85471(286) vs `0.85200` (0.9&sigma;) |
   | Potts $q=3$ Metropolis | -1.54834(158) vs `-1.55090` (1.6&sigma;) | 0.74435(100) vs `0.74592` (1.6&sigma;) | 0.60720(134) vs `0.60914` (1.4&sigma;) | 1.65345(517) vs `1.64997` (0.7&sigma;) |
   | Potts $q=3$ heatbath | -1.55174(123) vs `-1.55090` (0.7&sigma;) | 0.74662(78) vs `0.74592` (0.9&sigma;) | 0.60998(104) vs `0.60914` (0.8&sigma;) | 1.64543(497) vs `1.64997` (0.9&sigma;) |

2. **Onsager across $T_c = 2/\ln(1+\sqrt2) \approx 2.2691853$ ($\beta_c \approx 0.4407$).** On $64 \times 64$ with 16 replicas:
   - Ordered side, $\beta = 0.5$: $E/N = -1.74476 \pm 0.00078$ against Onsager `-1.74556`; $|m| = 0.91099$ against Yang $(1 - \sinh^{-4} 2\beta)^{1/8} = 0.91132$.
   - Disordered side, $\beta = 0.4$: $E/N = -1.10720 \pm 0.00200$ against Onsager `-1.10608`; $|m| = 0.10713$, its finite-size level on $64^2$ (about $\sqrt{\chi T / N}$), against 0.91099 below $T_c$.
   - Limits on $16^3$: $T \to 0$ ($\beta = 20$) gives $E/N = -3.000000$ and $|m| = 1.000000$ exactly; $T \to \infty$ ($\beta = 0$) gives $E/N = -0.002792 \pm 0.004768$ and $|m| = 0.012932$.

3. **Continuous spins.**
   - **1D Fisher closed form:** $\langle \mathbf{s}_i\cdot\mathbf{s}_{i+1}\rangle = \coth(\beta J) - 1/(\beta J)$ for $O(3)$ and $I_1(\beta J)/I_0(\beta J)$ for $O(2)$. With one bond per site, $E/N = -J\langle \mathbf{s}_i\cdot\mathbf{s}_{i+1}\rangle$:
     - $O(3)$ heatbath: `-0.312398 +- 0.000370` against exact `-0.313035`, worst norm defect `1.5e-07`.
     - $O(3)$ Metropolis: `-0.312510 +- 0.000465` against exact `-0.313035`, worst norm defect `1.7e-07`.
     - $O(2)$ heatbath: `-0.445856 +- 0.000379` against exact `-0.446390`, worst norm defect `1.3e-07`.
     - $O(2)$ Metropolis: `-0.446679 +- 0.000577` against exact `-0.446390`, worst norm defect `1.5e-07`.
   - **Norm preservation:** every update keeps $||\mathbf{s}| - 1| < 10^{-6}$ (worst in the runs above: `1.7e-07`).
   - **Microcanonical overrelaxation:** 4 sweeps of pure overrelaxation in a field keep $|\Delta E|/|E|$ at `9.32e-08` ($O(2)$) and `0` ($O(3)$), within the `1e-6` bound, while changing every configuration.

4. **Gauge theory.**
   - **Strong coupling:** $SU(2)$ $\langle P\rangle = \beta/4 - \beta^3/96$ and $SU(3)$ $\langle P\rangle = \beta/18 + \beta^2/216$, within $3\sigma$ plus a truncation allowance of `2e-4` ($SU(2)$) and `1e-4` ($SU(3)$):

     | Group | $\beta$ | Measured $\langle P\rangle$ | Expansion | Worst unitarity defect |
     |---|---:|---|---:|---:|
     | $SU(2)$ | 0.2 | `0.049835 +- 0.000162` | `0.049917` | `3.3e-07` |
     | $SU(2)$ | 0.5 | `0.123855 +- 0.000216` | `0.123698` | `3.2e-07` |
     | $SU(3)$ | 0.2 | `0.011467 +- 0.000280` | `0.011296` | `6.6e-07` |
     | $SU(3)$ | 0.5 | `0.029570 +- 0.000277` | `0.028935` | `6.9e-07` |
   - **Unitarity:** $SU(2)$ $||q|^2 - 1| < 10^{-6}$; $SU(3)$ $\max(\|U^\dagger U - I\|_F, |\det U - 1|) < 10^{-5}$ after every heatbath, overrelaxation and smearing pass (GPU worst: `3.14e-07` and `6.22e-07`).
   - **Local gauge invariance:** a random local $\Omega(x)$ changes the Wilson action by $|\Delta S|/|S| = $ `0` ($SU(2)$) and `0` ($SU(3)$), the smeared plaquette by `0` / `0`, and every $W(R,T)$ by at most `2.98e-08` / `7.45e-09` (CPU); the GPU gives `0`, `0`, `2.98e-08` and `0`, `0`, `2.98e-08`.
   - **Creutz microcanonical overrelaxation:** pure overrelaxation changes $\langle P\rangle$ by `0` ($SU(2)$) and `5.96e-08` ($SU(3)$) on the CPU and `0` / `5.96e-08` on the GPU, inside the `1e-6` bound.
   - **Wilson loops:** cold start ($U = I$) gives $W(R,T) = 1$ exactly (worst deviation `0` / `0`, GPU `0` / `0`); a hot start gives $|W| \le$ `0.0284` ($SU(2)$) and `0.0125` ($SU(3)$). Thermalized loops match an independent `double` walk to `2.75e-08` / `2.77e-08`, and $W(1,1)$ equals the temporal plaquette.

5. **CPU, GPU, HETERO and AUTO parity.** 23 hardware cases (all five operations, 1D to 4D, odd replica counts, private and shared buffers) compare every output element against the CPU engine: worst `rel_l2 = 0`, with Ising and Potts spins bitwise. Fixed HETERO splits of 0.01, 0.5 and 0.99, 66 calls of adaptive recalibration, a single tiny replica (stays on the CPU) and a single $12^4$ replica (runs on the GPU) all reproduce the CPU result.

## Head-to-Head `bm vs` Benchmarks (Hot & Cold)

Apple ships no lattice Monte Carlo, so each case races the fastest passing baseline built from what Apple does ship: MPSGraph checkerboard Metropolis fed the same Philox words and thresholds (`exL1`, `exL0`, and `.ev` on the faster), 10-core `Accelerate` vForce for the $O(3)$ heatbath transcendentals, and zero-malloc 10-core GCD ports of the same algorithms with libm. All runs used `bm vs <case> --cold --reps 5`. Discrete spins are checked bitwise against a deterministic reference, continuous fields against a copy of the library's arithmetic (`rel_l2 <= 1e-5`) plus norm or unitarity `<= 1e-5`, and Wilson loops against an independent `double` walk with stout steps in `double` (`<= 1e-4`). Result: 48/48 checks `pass`, 12/12 `--corrupt ours|base` runs exit `1`, geometric-mean hot speedup **7.02x**.

### 1. `lattice.hetero.ising3d.f32` (Whole-Machine 3D Ising, 16 Checkerboard Metropolis Sweeps)

| Size (`Nx x Ny x Nz x R`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `64x64x64x16` | `gcd.10T` | 52.863 | 4.718 | **11.204x** | 44.472 | 6.446 | **6.899x** | `0 / 4194304` mismatched | pass |
| `64x64x64x32` | `gcd.10T` | 95.026 | 9.143 | **10.393x** | 92.453 | 12.021 | **7.691x** | `0 / 8388608` mismatched | pass |
| `128x128x64x16` | `gcd.10T` | 162.415 | 22.759 | **7.136x** | 161.404 | 17.891 | **9.021x** | `0 / 16777216` mismatched | pass |
| `128x128x128x8` | `gcd.10T` | 160.802 | 22.056 | **7.291x** | 160.238 | 22.091 | **7.253x** | `0 / 16777216` mismatched | pass |

Every size also raced MPSGraph (`exL1`, `exL0`, and the faster with `.ev`) on the same Philox words and thresholds; at `128x128x128x8` its best trial took 268.2 ms against 160.8 ms for 10-core GCD, so GCD is the fastest Apple-side baseline on this case.

### 2. `lattice.hetero.heisenberg3d.f32` (Whole-Machine 3D Classical Heisenberg, 8 Sweeps of Overrelaxation + Heatbath)

| Size (`Nx x Ny x Nz x R`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `rel_l2` / Norm Defect | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `32x32x32x16` | `vforce.10T` | 9.746 | 2.444 | **3.987x** | 9.401 | 4.682 | **2.008x** | `0.0e+00 / 3.1e-07` | pass |
| `64x64x64x8` | `vforce.10T` | 32.643 | 9.277 | **3.519x** | 31.937 | 9.297 | **3.435x** | `0.0e+00 / 3.2e-07` | pass |
| `64x64x64x16` | `vforce.10T` | 64.442 | 14.951 | **4.310x** | 64.185 | 14.668 | **4.376x** | `0.0e+00 / 3.2e-07` | pass |
| `64x64x64x32` | `vforce.10T` | 131.943 | 30.006 | **4.397x** | 130.215 | 28.910 | **4.504x** | `0.0e+00 / 3.2e-07` | pass |

The libm and vForce baselines follow chaotic heatbath chains that drift from ours after the first differing ulp, so they are checked statistically: mean energy within `2e-3 + 10 / sqrt(R N)` of the deterministic reference and every spin norm within `1e-5`. At `32x32x32x16` the winning baseline lands at $E/N = -1.006461$, `2.8e-04` from the reference against a tolerance of `1.6e-02`, with element-wise `rel_l2 = 1.4e-01` and norm defect `3.2e-07`.

### 3. `gpu.lattice.su2_4d.f32` (Single-CB 4D SU(2) Kennedy-Pendleton Heatbath + Creutz Overrelaxation)

| Size (`Nx x Ny x Nz x Nt x sweeps`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `rel_l2` / Norm Defect | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `16x16x16x16x4` | `gcd.10T` | 16.024 | 1.057 | **15.162x** | 15.074 | 1.436 | **10.499x** | `0.0e+00 / 3.3e-07` | pass |
| `16x16x16x32x4` | `gcd.10T` | 21.735 | 1.970 | **11.031x** | 22.833 | 1.964 | **11.629x** | `0.0e+00 / 3.3e-07` | pass |
| `24x24x24x24x4` | `gcd.10T` | 48.860 | 4.461 | **10.953x** | 49.409 | 4.449 | **11.107x** | `0.0e+00 / 3.4e-07` | pass |
| `32x32x32x32x2` | `gcd.10T` | 78.325 | 11.468 | **6.830x** | 77.253 | 11.326 | **6.821x** | `0.0e+00 / 3.4e-07` | pass |

### 4. `gpu.lattice.su3_4d.f32` (Single-CB 4D SU(3) Cabibbo-Marinari Heatbath + Overrelaxation)

| Size (`Nx x Ny x Nz x Nt x sweeps`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `rel_l2` / Unitarity Defect | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `12x12x12x12x2` | `gcd.10T` | 10.528 | 1.270 | **8.290x** | 10.099 | 1.284 | **7.868x** | `0.0e+00 / 7.6e-07` | pass |
| `16x16x16x16x2` | `gcd.10T` | 27.226 | 4.229 | **6.437x** | 27.125 | 4.234 | **6.407x** | `0.0e+00 / 7.3e-07` | pass |
| `16x16x16x32x2` | `gcd.10T` | 54.328 | 7.864 | **6.909x** | 53.370 | 7.809 | **6.835x** | `0.0e+00 / 7.6e-07` | pass |
| `24x24x24x24x2` | `gcd.10T` | 130.407 | 21.076 | **6.187x** | 130.503 | 21.189 | **6.159x** | `0.0e+00 / 8.4e-07` | pass |

### 5. `lattice.hetero.su2_batch.f32` (Whole-Machine 4D SU(2) Replica Batch, 2 Sweeps)

| Size (`Nx x Ny x Nz x Nt x R`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `rel_l2` / Norm Defect | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `12x12x12x12x16` | `gcd.10T` | 24.861 | 2.805 | **8.864x** | 25.875 | 2.832 | **9.138x** | `0.0e+00 / 3.3e-07` | pass |
| `12x12x12x12x32` | `gcd.10T` | 47.747 | 5.487 | **8.701x** | 47.710 | 5.534 | **8.621x** | `0.0e+00 / 3.4e-07` | pass |
| `16x16x16x16x8` | `gcd.10T` | 38.027 | 4.438 | **8.568x** | 41.851 | 5.247 | **7.976x** | `0.0e+00 / 3.4e-07` | pass |
| `16x16x16x16x16` | `gcd.10T` | 74.921 | 11.168 | **6.709x** | 74.777 | 9.332 | **8.013x** | `0.0e+00 / 3.3e-07` | pass |

### 6. `gpu.lattice.wilson_loops.f32` (Single-CB 4D SU(3) Stout Smearing + Plaquette, Rectangle, Polyakov & Wilson Loops)

| Size (`Nx x Ny x Nz x Nt`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours max abs vs `double` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `16x16x16x16` | `gcd.10T` | 33.190 | 5.465 | **6.073x** | 33.181 | 5.481 | **6.054x** | `2.50e-07` | pass |
| `16x16x16x32` | `gcd.10T` | 64.016 | 10.507 | **6.093x** | 66.122 | 10.518 | **6.287x** | `2.23e-07` | pass |
| `24x24x24x24` | `gcd.10T` | 152.233 | 34.146 | **4.458x** | 155.093 | 34.215 | **4.533x** | `2.03e-07` | pass |
| `32x32x32x32` | `gcd.10T` | 502.733 | 83.548 | **6.017x** | 497.259 | 83.572 | **5.950x** | `1.79e-07` | pass |

## 20-Shape `seed=151` Random Survey

SplitMix64 (`seed = 151`) draws 20 shapes: four each of Ising/Potts (Metropolis and heatbath, $q$ up to 7, odd extents), $O(2)/O(3)$ (heatbath and Metropolis with 0 to 2 overrelaxation passes), 4D $SU(2)$, 4D $SU(3)$, and measurement (spin correlations, and stout-smeared spatial loops). Each shape times our 10-core NEON CPU engine against GPU or HETERO (median of 5 calls after warm-up) and compares every output element (`Parity`: mismatched spins, or `rel_l2`). Result: **20/20 PASS**, **3.09x** geometric-mean speedup over our own 10-core NEON CPU. The rows under `1.3x` are shapes whose whole CPU call takes under 2 ms, where a GPU launch is a large share of the call.

| # | Pillar | Shape | Mode | CPU (ms) | Accel (ms) | Speedup | Parity | Check |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | Ising Metro | `70x74x62 R=16 q=2 7s` | HETERO | 23.000 | 2.735 | 8.41x | `0/5138560` | PASS |
| 2 | Potts Metro | `64x26x30 R=6 q=7 10s` | HETERO | 2.432 | 0.424 | 5.73x | `0/299520` | PASS |
| 3 | Ising HB | `42x48 R=19 q=2 11s` | HETERO | 0.158 | 0.191 | 0.83x | `0/38304` | PASS |
| 4 | Potts HB | `42x26 R=12 q=7 5s` | HETERO | 0.184 | 0.159 | 1.15x | `0/13104` | PASS |
| 5 | O(3) HB | `22x28x12 R=10 4s+0OR` | HETERO | 1.033 | 0.215 | 4.80x | `0.00e+00` | PASS |
| 6 | O(2) HB | `46x34x32 R=16 5s+1OR` | HETERO | 20.694 | 2.609 | 7.93x | `0.00e+00` | PASS |
| 7 | O(3) Metro | `24x16x18 R=5 5s+0OR` | HETERO | 0.912 | 0.217 | 4.20x | `0.00e+00` | PASS |
| 8 | O(2) Metro | `26x30x22 R=9 4s+2OR` | HETERO | 4.185 | 0.512 | 8.17x | `0.00e+00` | PASS |
| 9 | SU(2) HB+OR | `10x8x6x20 R=1 2s+0OR` | GPU | 0.577 | 0.213 | 2.71x | `0.00e+00` | PASS |
| 10 | SU(2) HB+OR | `14x16x6x12 R=7 3s+0OR` | HETERO | 7.727 | 2.223 | 3.48x | `0.00e+00` | PASS |
| 11 | SU(2) HB+OR | `10x16x10x6 R=1 1s+2OR` | GPU | 0.526 | 0.285 | 1.84x | `0.00e+00` | PASS |
| 12 | SU(2) HB+OR | `6x16x6x6 R=4 3s+1OR` | HETERO | 1.640 | 0.553 | 2.97x | `0.00e+00` | PASS |
| 13 | SU(3) CM+OR | `4x8x8x12 R=1 1s+0OR` | GPU | 0.435 | 0.349 | 1.24x | `0.00e+00` | PASS |
| 14 | SU(3) CM+OR | `6x12x8x12 R=2 2s+0OR` | HETERO | 3.101 | 1.665 | 1.86x | `0.00e+00` | PASS |
| 15 | SU(3) CM+OR | `12x12x6x10 R=1 1s+0OR` | GPU | 1.079 | 0.604 | 1.79x | `0.00e+00` | PASS |
| 16 | SU(3) CM+OR | `10x10x10x4 R=2 1s+1OR` | HETERO | 1.635 | 1.294 | 1.26x | `0.00e+00` | PASS |
| 17 | Ising measure | `64x54x30 R=6 r<=15` | HETERO | 3.868 | 2.174 | 1.78x | `3.80e-10` | PASS |
| 18 | O(3) measure | `18x48x16 R=15 r<=4` | HETERO | 1.623 | 0.471 | 3.45x | `1.11e-09` | PASS |
| 19 | SU(2) loops | `16x16x8x16 R=2 3stout-sp` | HETERO | 10.823 | 0.948 | 11.41x | `2.28e-09` | PASS |
| 20 | SU(3) loops | `14x12x10x6 R=1 3stout-sp` | GPU | 5.802 | 1.047 | 5.54x | `5.83e-08` | PASS |

## 30-Second Sustained Thermal Holds

Back-to-back calls for 30 s in six 5-second windows (`w0..w5`, `info = NULL`), 13,174 calls in total with 0 errors:

| Workload | Shape | Mode | Calls | `w0..w5` (calls/s) | Kept (`w5/w0`) | `p50` (ms) | `p95` (ms) | Errors |
|---|---|---|---:|---|---:|---:|---:|---:|
| HETERO Ising Metropolis | `64x64x64x32, 16 sweeps` | HETERO | 3236 | `102.4, 109.2, 108.8, 109.0, 109.2, 108.6` | **106.1%** | 9.135 | 10.391 | 0 |
| HETERO O(3) OR+HB | `64x64x64x16, 8 sweeps` | HETERO | 2012 | `68.2, 67.2, 67.2, 66.8, 66.6, 66.4` | **97.4%** | 14.885 | 15.144 | 0 |
| GPU SU(3) CM+OR | `16x16x16x16, 2 sweeps` | GPU | 7068 | `238.0, 237.8, 237.4, 233.0, 233.6, 233.8` | **98.2%** | 4.250 | 4.321 | 0 |
| GPU SU(3) Wilson loops | `24x24x24x24, 2 stout` | GPU | 858 | `29.2, 28.8, 28.6, 28.4, 28.2, 28.4` | **97.3%** | 35.132 | 35.453 | 0 |

## Quick Usage

### Pure C11 CPU API

```c
#include <baremetal/lattice.h>

bm_lattice_ising_desc d = {
    .replicas = 16, .nx = 64, .ny = 64, .nz = 64,
    .n_sweeps = 16, .model = BM_LATTICE_ISING, .q = 2,
    .update = BM_LATTICE_METROPOLIS, .coupling = 1.0f,
    .sweep_offset = 0, .seed = 151, .flags = 0
};
/* spins_in, spins_out: int8 [16][64^3]; beta: float [16]; field may be NULL */
bm_status st = bm_cpu_lattice_ising_sweep_f32(&d, spins_in, spins_out, beta,
                                               NULL, obs, NULL, NULL);
/* continue the chain on fresh random numbers */
d.sweep_offset += d.n_sweeps;
```

### Single-Command-Buffer GPU Chaining (`SU(3) sweeps -> stout-smeared Wilson loops`)

```objc
#import <Metal/Metal.h>
#include <baremetal/lattice.h>

bm_gpu_lattice *ctx = NULL;
bm_gpu_lattice_create((__bridge void *)dev, (__bridge void *)queue,
                      BM_LATTICE_GPU, &ctx, msg, sizeof(msg));

bm_lattice_gauge_desc g = {
    .replicas = 1, .nx = 24, .ny = 24, .nz = 24, .nt = 24, .n_sweeps = 2,
    .n_overrelax = 4, .update = BM_LATTICE_HEATBATH, .sweep_offset = 0,
    .seed = 151, .flags = 0
};
bm_lattice_measure_desc m = {
    .field = BM_LATTICE_FIELD_SU3, .replicas = 1,
    .nx = 24, .ny = 24, .nz = 24, .nt = 24,
    .r_max = 4, .t_max = 4, .n_smear = 2, .smear_rho = 0.1f,
    .flags = BM_LATTICE_SMEAR_SPATIAL
};

id<MTLCommandBuffer> cb = [queue commandBuffer];
bm_gpu_lattice_su3_sweep_f32_encode(ctx, (__bridge void *)cb, &g,
                                    (__bridge void *)links_a, 0,
                                    (__bridge void *)links_b, 0, beta,
                                    NULL, 0, NULL, 0, NULL);
bm_gpu_lattice_measure_f32_encode(ctx, (__bridge void *)cb, &m,
                                  (__bridge void *)links_b, 0, NULL,
                                  (__bridge void *)obs, 0,
                                  (__bridge void *)summary, 0, NULL);
[cb commit];
[cb waitUntilCompleted];
bm_gpu_lattice_free(ctx);
```

## Known Limits

- **Extents:** every used extent even, `2 .. 4096`, at most $2^{26}$ sites per replica and $2^{31}$ elements per buffer; up to 65536 replicas. Gauge lattices are 4D; spin lattices are 1D, 2D or 3D.
- **Chains:** `n_sweeps` in `1 .. 256`, `sweep_offset + n_sweeps <= 2^27`, `n_overrelax <= 16`, Potts `q <= 64`.
- **Measurement:** `r_max <= 256` for spin correlations; Wilson loops up to $8 \times 8$; up to 64 stout steps with $\rho \in (0, 1]$.
- **Heatbath trials:** the $SU(2)$ (and $SU(3)$ subgroup) and $O(2)$ heatbath samplers stop after 64 rejected trials and keep the old link or spin. Each trial of these samplers accepts with probability above one half, so this happens with probability below $2^{-64}$ per update. The $O(3)$ heatbath samples by inverse CDF and never rejects.
- **Float32 subnormals:** the Metal GPU flushes float32 subnormals to zero; summaries are specified across normal-range inputs (`>= 1e-35`).
- **Private buffers:** supported by every `_encode` and by `BM_LATTICE_GPU` / `BM_LATTICE_AUTO`; rejected with `BM_ERR_ARG` under `BM_LATTICE_CPU` and `BM_LATTICE_HETERO`.
