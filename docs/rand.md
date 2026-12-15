# Baremetal Counter-Based PRNG, Quasi-Monte Carlo, & Fused Monte Carlo Engine (`rand`)

`baremetal` provides a clean-room, Apple-compute-free, bit-for-bit deterministic random number generation, Quasi-Monte Carlo (QMC), categorical sampling, and fused Monte Carlo option-pricing engine spanning 10-core normal-mode ARM64 NEON CPU (`src/cpu_rand.c`), Metal GPU (`src/gpu_rand.m`, compiled at runtime with `MTLMathModeSafe`), and concurrent whole-machine unified-memory execution (`BM_RAND_HETERO`):

1. **`Philox-4x32-10` Bitstream & Uniform Generation (`bm_{cpu,gpu}_rand_uniform`, `bm_gpu_rand_uniform_encode`):** exact Salmon et al. (SC11) 10-iteration Feistel bijection (`M0 = 0xD2511F53u`, `M1 = 0xCD9E8D57u`, `W0 = 0x9E3779B9u`, `W1 = 0xBB67AE85u`) mapping `(seed, counter_index)` to `4 x uint32_t`, producing `BM_RAND_U32`, `BM_RAND_F32` (`[low, high)` or open `(0, 1)`), `BM_RAND_F16`, and `BM_RAND_F64` (53-bit on CPU).
2. **Fused Box-Muller Normal & Truncated Normal (`bm_{cpu,gpu}_rand_normal`, `bm_gpu_rand_normal_encode`):** transforms `Philox-4x32-10` 4-tuples directly in registers into Gaussian pairs `(z0, z1), (z2, z3)` with zero intermediate uniform DRAM traffic, optional `(mean, stddev)` scaling, and optional `[lo, hi]` truncation (`BM_RAND_F32`, `BM_RAND_F16`, CPU `BM_RAND_F64`).
3. **Multi-Dimensional Sobol Quasi-Monte Carlo (`bm_{cpu,gpu}_rand_sobol`, `bm_gpu_rand_sobol_encode`):** embedded Joe & Kuo (2008/2010, `new-joe-kuo-6.21201`) direction numbers for `dim = 1..64` using direct `O(1)` Gray-code skip-ahead `x(i) = XOR_{b: bit b of (i ^ (i >> 1)) == 1} V[d, b]`, optional seeded digital-shift scrambling (`BM_RAND_SOBOL_SCRAMBLE`), and optional fused rational inverse-normal CDF (`BM_RAND_SOBOL_NORMAL`).
4. **Fused Batched Categorical Logit Sampling (`bm_{cpu,gpu}_rand_categorical`, `bm_gpu_rand_categorical_encode`):** single-pass Gumbel-Max `argmax_v (L[b, v] / T - log(-log(U[b, k, v])))` over `FP32` or `FP16` logits up to 128,256-token vocabularies, eliminating softmax materialization, prefix-sum CDF passes, and binary search.
5. **Fused Zero-Materialization GBM Monte Carlo Option Pricing (`bm_{cpu,gpu}_rand_mc_gbm`, `bm_gpu_rand_mc_gbm_encode`):** prices batched European and arithmetic Asian calls/puts across `(n_options, n_paths, n_steps)` with optional antithetic variates (`BM_RAND_MC_ANTITHETIC`) and Sobol QMC (`BM_RAND_MC_SOBOL`), computing prices and standard errors via deterministic 2-stage Chan variance reduction (`0` atomics) without writing random or trajectory tensors to DRAM.

All public declarations live in [`include/baremetal/rand.h`](../include/baremetal/rand.h) as strict C11 (`clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only`, zero Objective-C or Metal headers). `libbaremetal.dylib` links zero Apple compute frameworks (`otool -L` lists only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem`), and `tests/check_streaming.sh` verifies `0` SVE instructions outside streaming functions across `libbaremetal.dylib`, `bm`, and `tests/test_rand`.

---

## Hardware Ceilings & Platform Realities

Measured on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`):

| Resource | M4 Pro (`Mac16,7`) Reference | Architectural Impact on `rand` |
| --- | --- | --- |
| Unified DRAM bandwidth | `229 GB/s` CPU STREAM / `247 GB/s` GPU streaming | Write-only PRNG carries zero input traffic. Pure Metal GPU saturates `232.8–237.8 GB/s` (`94–96%` of physical streaming ceiling); `BM_RAND_HETERO` reaches `236.1–240.9 GB/s` at `256M` (`1.03–1.05x` of `229 GB/s`) and boosts `16M` from `153.7` to `184.5–206 GB/s` by hiding GPU dispatch overhead behind concurrent 8-P-core writes. |
| 10 P-cores (normal-mode NEON + scalar GPRs) | Dual issue across NEON SIMD + integer multiply pipes | Splitting Philox generation across 4 NEON counters + 4 scalar-GPR counters in lockstep utilizes both execution domains simultaneously, lifting 10-core CPU Uniform from `65.1` to `78.7 GB/s` (`+20.9%`) and Box-Muller Normal from `28.9` to `36.7–37.6 GB/s` (`+30.1%`). |
| 20-core G16 Metal GPU | `MTLMathModeSafe`, 128-byte coalesced lines | `float4` stores (1 counter/thread, `TG = 512` uniform / `TG = 256` normal) match native `metal::precise::*` speed within `0.04%` (`232.7` vs `232.6 GB/s`) while guaranteeing bit-for-bit cross-device determinism. |
| Unified memory (`MTLStorageModeShared`) | Zero-copy GPU + CPU coherence | `BM_RAND_HETERO` writes disjoint 128-byte-aligned output ranges concurrently from GPU and CPU with zero host staging copies. |

---

## Bit-for-Bit Cross-Device Determinism & Numerical Safety

For any `(seed, offset, count)` — including odd, non-multiple-of-4 counts and arbitrary offsets — `CPU (1T or 10T) == Metal GPU == BM_RAND_HETERO` **bit-for-bit** (`0` bit mismatches across `uniform`, `normal`, `sobol`, and `categorical`):

1. **Symmetric 23-bit Open-Interval Midpoints (`u_open`):**
   Every log-consuming kernel (`normal` and `categorical`) maps raw 32-bit Philox words via `2^23 = 8,388,608` midpoints:
   ```c
   float u_open = fmaf((float)(u >> 9), 0x1.0p-23f, 0x1.0p-24f); // ((u >> 9) + 0.5) / 2^23 in [2^-24, 1 - 2^-24]
   ```
   Because `u_open` is bounded strictly away from `0.0f` and `1.0f` for all `2^32` integers, `log(u_open)` and `log(-log(u_open))` can never emit `-Inf` or `NaN` regardless of seed or sample count (`max |Z| <= 5.77` for Box-Muller FP32).
2. **Identical Cross-Device Polynomials (`rand_log_f32`, `rand_sincospi2_f32`, `rand_norminv_f32`):**
   Both `src/cpu_rand.c` (ARM64 NEON FMA `vfmaq_f32`) and `src/gpu_rand.m` (MSL `MTLMathModeSafe` `fma`) evaluate the exact same degree-8 minimax `logf` (`<= 1 ULP`, 2-op FMA final recombination) and degree-5 `sincos(2*pi*u)` (`<= 1 ULP`, `rintf(u * 4.0f)` quadrant range reduction to `[-0.5, 0.5]`) using identical FP32 constants and FMA ordering.
3. **Exhaustive Hardware `sqrt` Parity Proof (`0 / 8,388,608` Mismatches):**
   Before relying on hardware square root in Box-Muller `sqrt(-2 * rand_log_f32(u_open))`, every one of the `2^23 = 8,388,608` possible `u_open` inputs was evaluated on both ARM64 NEON (`vsqrtq_f32`) and Apple G16 Metal GPU (`precise::sqrt` under `MTLMathModeSafe`). Result: **`0` bit mismatches out of `8,388,608` (`100.000%` identical IEEE-754 bits)**.
4. **Resource Hygiene, Event Pooling, & Private-Buffer Safety:**
   - **Zero `[cb addCompletedHandler:...]`:** `src/gpu_rand.m` uses a per-slot `MTLSharedEvent` scratch pool (`RAND_SCRATCH_SLOTS = 8`) with lock-protected slot acquisition and event wait on reuse, avoiding completion-handler dispatch overhead and ARC retain cycles.
   - **Partial-Init Cleanup & Threadgroup Clamping:** `clear_rand_cache()` releases partial pipelines on any shader compilation failure; every dispatch clamps dynamic threadgroup size via `clamp_tg(pso, want)` to `pso.maxTotalThreadsPerThreadgroup`.
   - **Adaptive `BM_RAND_HETERO` Calibration (`cal_wait`):** calls `0..3` for all five heterogeneous operations synchronize via `waitUntilCompleted` so `hetero_record_locked` reads valid `cb.GPUStartTime` / `cb.GPUEndTime` against `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)` before switching to zero-overhead `MTLSharedEvent` spin-waiting.
   - **Strict `MTLStorageModePrivate` Policy:** every active buffer slot is checked before dispatch; `BM_RAND_CPU` and `BM_RAND_HETERO` return `BM_ERR_ARG` on any private buffer, while `BM_RAND_GPU`, `BM_RAND_AUTO` (automatic GPU fallback), and all composable `bm_gpu_rand_*_encode` APIs operate cleanly on private buffers.

---

## Apple Baseline Audit & macOS 27.2 Findings

Running 100%-element finiteness, range, and pure-`double` statistical-moment verification (`tools/bm/vs_rand.m`) against Apple's public frameworks uncovered three platform behaviors on macOS 27.2 (`26B123`):

1. **`MPSMatrixRandomPhilox` / `MPSMatrixRandomMTGP32` `Inf`/`NaN` Draws & `N % 4 != 0` Abort:**
   - At `N = 16,777,216` FP32 Gaussian draws, `MPSMatrixRandomPhilox` emitted **`3` non-finite (`±Inf`/`NaN`) values** (consistent with hitting `u == 0 -> log(0) = -Inf` at rate `~1 / 2^24`), and `MPSMatrixRandomMTGP32` exhibited the same non-finite draw failure at `N >= 16M`. Our verifier catches and rejects any non-finite candidate (`mps.phx=inf mps.mtgp=inf`).
   - Passing any length with `(N & 3) != 0` (e.g., `N = 49,150,213`) to `MPSMatrixRandomPhilox` or `MPSMatrixRandomMTGP32` aborts the process with `SIGABRT` (`Number of requested results must be a multiple of 4`). `vs_rand.m` guards their registration to `(N & 3) == 0` while `MPSGraph` and `bm_rand` race cleanly on arbitrary odd counts.
2. **`MPSGraph` Normal `InvCDF` Tail Blowup:**
   - At `N = 16,777,216`, `MPSGraphRandomNormalSamplingInvCDF` emitted **`3` draws equal to `-14.3721`** (`|Z| > 12`, whose true Gaussian probability is `< 10^-46`) due to an inverse-`erf` tail clamp artifact. `MPSGraph` Box-Muller (`MPSGraphRandomNormalSamplingBoxMuller`) passes all statistical checks and competes across `L1`, `L0`, `exL1`, `exL0`, and symmetric `.ev` spin-wait.
3. **`MPSGraph` GBM Monte Carlo Materialization & `BNNSRandom` Categorical Layout:**
   - `MPSGraph` has no fused stateful path-evolution loop without tensor materialization; even chunked into `<= 32 MiB` `[O, chunk_pairs, T]` tensors to stay fast in unified memory, it reads/writes intermediate random and trajectory tensors across DRAM (`275.4 ms` on `16x524288x252` vs `18.99 ms` for our zero-materialization GPU kernel = **`14.5x`** slower).
   - `BNNSRandomFillCategoricalFloat` requires `BNNSDataLayout2DFirstMajor` (`size = {rows, V}`, packed `stride = {0, 0}`); using `BNNSDataLayoutRowMajorMatrix` silently fails verification. With the corrected layout, `bnns.gcd` passes cleanly (`2.46–9.96 ms`) alongside `vdsp.gcd` and `MPSGraph`.
   - On small GPU categorical shapes (`64x32000`, `8 MiB`, 64 threadgroups), a single cold call immediately after CPU baselines can run at GPU P1 (`338 MHz`, `~322 us` vs `MPSGraph` `608 us`), whereas warm multi-sweep runs clock up to P15 (`1578 MHz`, `129 us`, `1.914x` pooled speedup).

---

## Kernel Shootouts & Write-Bandwidth Roofline

### 1. CPU 10-Core Normal-Mode NEON Shootout (`16M` / `64M`, `float32`, write-only `GB/s`)

| Kernel Variant | `16M` (`64 MiB`) | `64M` (`256 MiB`) | Delta vs Initial |
| --- | ---: | ---: | ---: |
| Uniform — Pure NEON 4-counter (`philox4x32_neon8`) | `64.3 GB/s` | `65.1 GB/s` | baseline |
| **Uniform — Hybrid 4-NEON + 4-Scalar-GPR (`unif_hybrid`, chosen)** | **`78.7 GB/s`** | **`78.7 GB/s`** | **`+20.9%`** |
| Normal — Initial `normal_part` (register spills + branchy loop) | `28.9 GB/s` | `28.9 GB/s` | baseline |
| Normal — Clean 1x no-spill `vst4q` / `stnp` | `29.7 GB/s` | `29.9 GB/s` | `+3.5%` |
| Normal — Clean 2x no-spill `vst4q` / `stnp` | `34.9 GB/s` | `35.3 GB/s` | `+22.1%` |
| Normal — Pure Scalar-GPR Philox + NEON Box-Muller | `34.5 GB/s` | `35.7 GB/s` | `+23.5%` |
| **Normal — Hybrid 4-NEON + 4-Scalar-GPR + 2x NEON BM (chosen)** | **`36.7 GB/s`** | **`37.6 GB/s`** | **`+30.1%`** |

### 2. Metal GPU Uniform & Normal Shootout (`64M` & `128M`, `float32`, write-only `GB/s`)

| Size | `TG` | `unif_v4` | `unif_v8` | `norm_v4` (bit-exact) | `norm_v8` | `norm_nat` (`precise::log/sincos`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `64M` | `128` | `185.2` | `212.5` | `227.1` | `198.3` | `208.2` |
| `64M` | `256` | `204.0` | `204.0` | `229.5` | `216.7` | `230.3` |
| `64M` | `512` | **`227.5`** | `215.7` | `232.5` | `220.2` | `232.8` |
| `128M` | `128` | `217.9` | `207.3` | `228.6` | `214.7` | `229.0` |
| `128M` | `256` | `224.8` | `214.0` | **`232.7`** | `216.5` | `232.6` |
| `128M` | `512` | **`229.7`** | `216.5` | `230.5` | `217.2` | `227.1` |

**Chosen:** `vec4` (`1` Philox counter = `4` outputs/thread) with `TG = 512` for Uniform and `TG = 256` for Normal (`vec8` halves occupancy and drops `13–16 GB/s`). Bit-exact `rand_log_f32 + rand_sincospi2_f32` (`232.7 GB/s`) matches native Metal `precise::log + precise::sincos` (`232.6 GB/s`) within `0.04%` — zero speed penalty for exact cross-device bit parity.

### 3. Metal GPU Categorical & GBM Monte Carlo Shootouts

- **Categorical (`float32` logits, read+write `GB/s`):** Upgrading from scalar-element 1-pass loads (`62.9 / 110.5 / 105.7 / 167.7 GB/s` across `64x32000`, `256x32000`, `64x128256`, `256x128256`) to 2x-unrolled aligned `float4` loads + 2-op FMA `rand_log_f32` + single-branch monotonic scan + `TG = 512` (1-pass for `V < 65536`, split-K for `V >= 65536`) lifted throughput to **`63.3–73.0 / 125.7–146.5 / 123.2–125.0 / 178.7–196.7 GB/s`**.
- **GBM Monte Carlo (`16x524288x252`, `2.114B` steps/call):**
  - Initial custom `rand_exp_f32` + division: `23.62 ms` (`89.5 Gsteps/s`)
  - Native `precise::exp` + division (`TG = 256, n_tg = 128`): `20.40 ms` (`103.6 Gsteps/s`)
  - **Chosen — Zero-division `precise::exp2(drift_l2 ± vz)` + `precise::log2` + 48-bit double-single Chan 2-stage reduction (`0` atomics):** **`18.99 ms` (`111.3 Gsteps/s`, `+24.4%` faster than initial, `14.08x` over 10-core CPU NEON, `14.5x` over Apple `MPSGraph`)**.

### 4. Whole-Machine Unified-Memory Write Roofline (`BM_RAND_HETERO`)

On M4 Pro, pure GPU already approaches `232.8–237.8 GB/s` (94–96% of the `247 GB/s` streaming ceiling). Under `BM_RAND_HETERO`, adaptive calibration (`RAND_HETERO_MAX_FRAC = 0.96`) allocates `~10–25%` of medium buffers (`16M`) to 8 P-cores to overlap GPU command-buffer launch and ramp latency — lifting `16M` Normal from `153.7 GB/s` (GPU alone) to **`184.5–206 GB/s`** (`+20–32%` over GPU alone, **`1.657x`** over Apple) — and holds `~4–6%` CPU share at `256M` to reach **`236.1–240.9 GB/s`** (`1.03–1.05x` of `229 GB/s`, `97.5%` of physical DRAM peak).

---

## Official `bm vs` Head-to-Head Results (3-Sweep Pooled Hot & Cold)

All 6 benchmark cases (`24/24` sizes) passed 100%-element verification (pure-`double` moments, finiteness, bounds, exact cross-device `bit_exact` checks, and exact Black-Scholes / pure-`double` MC references) and won against Apple's fastest verified baseline (`--sweeps 3 --reps 15`, plus `--cold --reps 15` on one representative size per case):

| Case | Size | Apple Winner | Base (`ms`) | Ours (`ms`) | Ratio (Hot) | Sweep Spread | Ours Rate | Cold Ratio (`--cold`) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `cpu.rand.normal.f32` | `1048576` | `vforce.gcd` | `0.219` | `0.126` | **`1.734x`** | `1.463–2.054` | `33.2 GB/s` | — |
| `cpu.rand.normal.f32` | `4194304` | `vforce.gcd` | `0.600` | `0.461` | **`1.302x`** | `1.205–1.328` | `36.4 GB/s` | — |
| `cpu.rand.normal.f32` | `16777216` | `vforce.gcd` | `2.351` | `1.861` | **`1.263x`** | `1.210–1.275` | `36.1 GB/s` | **`1.253x`** (`1.909` vs `2.393 ms`) |
| `cpu.rand.normal.f32` | `67108864` | `vforce.gcd` | `11.111` | `7.833` | **`1.418x`** | `1.386–1.573` | `34.3 GB/s` | — |
| `gpu.rand.uniform.f32` | `4194304` | `mpsg.L1/exL0.ev` | `0.506` | `0.443` | **`1.143x`** | `1.043–1.145` | `37.9 GB/s` | — |
| `gpu.rand.uniform.f32` | `16777216` | `mpsg.exL0.ev` | `0.515` | `0.451` | **`1.142x`** | `1.174–1.209` | `148.8 GB/s` | — |
| `gpu.rand.uniform.f32` | `67108864` | `mps.phx/mpsg.ev` | `1.366` | `1.156` | **`1.182x`** | `1.155–1.327` | **`232.3 GB/s`** | **`1.098x`** (`1.244` vs `1.365 ms`) |
| `gpu.rand.uniform.f32` | `134217728` | `mpsg.exL0/L0.ev` | `2.563` | `2.306` | **`1.111x`** | `1.098–1.131` | **`232.8 GB/s`** | — |
| `gpu.rand.normal.f32` | `4194304` | `mpsg.*.ev` | `0.186` | `0.161` | **`1.158x`** | `1.118–1.328` | `104.2 GB/s` | — |
| `gpu.rand.normal.f32` | `16777216` | `mpsg.*.ev` | `0.503` | `0.437` | **`1.153x`** | `1.135–1.180` | `153.7 GB/s` | — |
| `gpu.rand.normal.f32` | `67108864` | `mpsg.exL1/L1.ev` | `1.442` | `1.200` | **`1.202x`** | `1.181–1.278` | **`223.7 GB/s`** | **`1.398x`** (`1.220` vs `1.705 ms`) |
| `gpu.rand.normal.f32` | `134217728` | `mpsg.exL1/L0.ev` | `2.710` | `2.306` | **`1.175x`** | `1.173–1.183` | **`232.8 GB/s`** | — |
| `rand.hetero.normal.f32` | `16777216` | `mpsg.exL0/exL1/L0` | `0.603` | `0.364` | **`1.657x`** | `1.366–1.901` | **`184.5 GB/s`** | — |
| `rand.hetero.normal.f32` | `67108864` | `mpsg.exL1/L0` | `1.538` | `1.215` | **`1.266x`** | `1.261–1.282` | **`221.0 GB/s`** | — |
| `rand.hetero.normal.f32` | `134217728` | `mpsg.*.ev` | `2.718` | `2.327` | **`1.168x`** | `1.135–1.189` | **`230.8 GB/s`** | **`1.154x`** (`2.386` vs `2.752 ms`) |
| `rand.hetero.normal.f32` | `268435456` | `mpsg.exL1/exL0.ev` | `5.306` | `4.547` | **`1.167x`** | `1.157–1.171` | **`236.1 GB/s`** | — |
| `gpu.rand.categorical.f32` | `64x32000` | `mpsg.ev/vdsp.gcd` | `0.248` | `0.129` | **`1.914x`** | `0.810–1.947` | `63.3 GB/s` | — |
| `gpu.rand.categorical.f32` | `256x32000` | `mpsg.*.ev` | `1.667` | `0.461` | **`3.613x`** | `3.263–3.554` | `126–147 GB/s` | — |
| `gpu.rand.categorical.f32` | `64x128256` | `mpsg.exL1/L0.ev` | `0.839` | `0.267` | **`3.149x`** | `3.135–3.158` | `123.2 GB/s` | — |
| `gpu.rand.categorical.f32` | `256x128256` | `mpsg.exL0/exL1.ev` | `2.920` | `0.726` | **`4.025x`** | `4.002–4.068` | **`181.0 GB/s`** | **`4.020x`** (`0.746` vs `3.000 ms`) |
| `gpu.rand.mc_gbm.f32` | `16x65536x64` | `cpu.neon` | `8.547` | `0.872` | **`9.807x`** | `9.805–9.817` | `77.0 Gsteps/s` | — |
| `gpu.rand.mc_gbm.f32` | `16x262144x64` | `cpu.neon` | `34.256` | `2.829` | **`12.108x`** | `12.101–12.109` | `94.9 Gsteps/s` | **`12.133x`** (`2.838` vs `34.432 ms`) |
| `gpu.rand.mc_gbm.f32` | `32x262144x128` | `mpsg.exL0/L1.ev` | `138.608` | `9.855` | **`14.065x`** | `14.030–14.100` | `109.0 Gsteps/s` | — |
| `gpu.rand.mc_gbm.f32` | `16x524288x252` | `cpu.neon` | `267.227` | `18.986` | **`14.075x`** | `13.604–14.172` | **`111.3 Gsteps/s`** | — |

On `gpu.rand.mc_gbm.f32`, our 10-core CPU NEON baseline beats Apple `MPSGraph` on three of the four sizes (`267.2 ms` vs `275.4 ms` on `16x524288x252`), so our fused Metal GPU kernel beats the stronger `cpu.neon` baseline by `9.81x–14.08x` and Apple `MPSGraph` by **`10.3x–14.5x`**.

---

## Sobol QMC Whole-Machine Throughput (`1,048,576` Points, `float32`, Scrambled)

Because Gray-code Sobol skip-ahead is compute-bound (32-bit XOR tree + optional rational inverse-normal CDF) rather than DRAM-saturated on a single device, **`BM_RAND_HETERO` beats both standalone CPU and standalone GPU on every configuration** (median of 7 runs after warmup):

| Configuration | CPU 10T (`GB/s`) | GPU (`GB/s`) | `BM_RAND_HETERO` (`GB/s`) | `HETERO` vs Best Single Device |
| --- | ---: | ---: | ---: | ---: |
| `1M x 16` Uniform (`64 MiB`) | `73.4` | `45.1` | **`97.1`** | **`+32.3%`** over CPU (`+115%` over GPU) |
| `1M x 16` Normal (`64 MiB`) | `14.4` | `42.6` | **`51.7`** | **`+21.4%`** over GPU (`+259%` over CPU) |
| `1M x 64` Uniform (`256 MiB`) | `122.2` | `48.9` | **`133.7`** | **`+9.4%`** over CPU (`+173%` over GPU) |
| `1M x 64` Normal (`256 MiB`) | `15.7` | `45.4` | **`56.7`** | **`+24.9%`** over GPU (`+261%` over CPU) |

---

## 20-Shape Random Survey (`seed = 100`, `--reps 7`)

Every one of 20 unaligned, odd, and prime-adjacent shapes generated with `seed = 100` passed 100%-element verification (`20/20` PASS) and beat Apple's fastest verified baseline (`20/20` WIN):

| Case | Random Shape | Apple Winner | Base (`ms`) | Ours (`ms`) | Ratio | Ours Rate | Check |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `cpu.rand.normal.f32` | `11306166` | `vforce.gcd` | `1.566` | `1.233` | **`1.270x`** | `36.67 GB/s` | `pass` (`bit_exact`) |
| `cpu.rand.normal.f32` | `14508636` | `vforce.gcd` | `2.073` | `1.582` | **`1.310x`** | `36.68 GB/s` | `pass` (`bit_exact`) |
| `cpu.rand.normal.f32` | `29477827` | `vforce.gcd` | `4.369` | `3.210` | **`1.361x`** | `36.73 GB/s` | `pass` (`bit_exact`) |
| `cpu.rand.normal.f32` | `18368285` | `vforce.gcd` | `2.610` | `2.002` | **`1.303x`** | `36.69 GB/s` | `pass` (`bit_exact`) |
| `gpu.rand.uniform.f32` | `48997004` | `mpsg.exL0.ev` | `1.009` | `0.880` | **`1.146x`** | `222.7 GB/s` | `pass` (`bit_exact`) |
| `gpu.rand.uniform.f32` | `49150213` | `mpsg.exL0.ev` | `1.014` | `0.884` | **`1.147x`** | `222.3 GB/s` | `pass` (`bit_exact`) |
| `gpu.rand.uniform.f32` | `29692094` | `mpsg.L1.ev` | `0.684` | `0.578` | **`1.185x`** | `205.7 GB/s` | `pass` (`bit_exact`) |
| `gpu.rand.uniform.f32` | `8290557` | `mpsg.exL1.ev` | `0.302` | `0.247` | **`1.223x`** | `134.2 GB/s` | `pass` (`bit_exact`) |
| `gpu.rand.normal.f32` | `62177851` | `mpsg.exL1` | `1.418` | `1.119` | **`1.268x`** | `222.3 GB/s` | `pass` (`bit_exact`) |
| `gpu.rand.normal.f32` | `70897237` | `mpsg.L1` | `1.607` | `1.259` | **`1.276x`** | `225.2 GB/s` | `pass` (`bit_exact`) |
| `gpu.rand.normal.f32` | `99423673` | `mpsg.exL1.ev` | `2.069` | `1.734` | **`1.193x`** | **`229.4 GB/s`** | `pass` (`bit_exact`) |
| `rand.hetero.normal.f32` | `166818459` | `mpsg.exL1.ev` | `3.345` | `2.854` | **`1.172x`** | **`233.8 GB/s`** | `pass` (`bit_exact`) |
| `rand.hetero.normal.f32` | `95848362` | `mpsg.exL1.ev` | `1.994` | `1.724` | **`1.157x`** | `222.4 GB/s` | `pass` (`bit_exact`) |
| `rand.hetero.normal.f32` | `119106988` | `mpsg.exL1.ev` | `2.424` | `2.048` | **`1.184x`** | **`232.6 GB/s`** | `pass` (`bit_exact`) |
| `gpu.rand.categorical.f32` | `191x111465` | `mpsg.exL1` | `2.107` | `0.545` | **`3.865x`** | `156.2 GB/s` | `pass` (`bit_exact`) |
| `gpu.rand.categorical.f32` | `163x53005` | `mpsg.exL0.ev` | `0.890` | `0.257` | **`3.465x`** | `134.5 GB/s` | `pass` (`bit_exact`) |
| `gpu.rand.categorical.f32` | `320x51459` | `mpsg.exL0` | `1.672` | `0.376` | **`4.452x`** | `175.4 GB/s` | `pass` (`bit_exact`) |
| `gpu.rand.mc_gbm.f32` | `6x118012x130` | `cpu.neon` (`mpsg: 12.23 ms`) | `10.156` | `1.131` | **`8.979x`** | `81.4 Gsteps/s` | `pass` (`max_err=0.0162`) |
| `gpu.rand.mc_gbm.f32` | `6x177912x128` | `cpu.neon` (`mpsg: 17.68 ms`) | `14.802` | `1.465` | **`10.106x`** | `93.3 Gsteps/s` | `pass` (`max_err=0.0073`) |
| `gpu.rand.mc_gbm.f32` | `11x167858x100` | `cpu.neon` (`mpsg: 24.40 ms`) | `22.331` | `1.985` | **`11.248x`** | `93.0 Gsteps/s` | `pass` (`max_err=0.0206`) |

---

## 30-Second Sustained Thermal Holds

Both bandwidth-saturated whole-machine RNG and ALU-saturated fused Monte Carlo sustain full throughput over continuous 30-second holds on M4 Pro:

### Hold A: Whole-Machine `BM_RAND_HETERO` Box-Muller Normal (`N = 134,217,728`, `512 MiB`/call)

| Window | Calls | Sustained Write Bandwidth | Draw Rate |
| --- | ---: | ---: | ---: |
| `0–5 s` | `2,156` | `231.47 GB/s` | `57.87 Gdraws/s` |
| `5–10 s` | `2,131` | `228.81 GB/s` | `57.20 Gdraws/s` |
| `10–15 s` | `2,119` | `227.49 GB/s` | `56.87 Gdraws/s` |
| `15–20 s` | `2,045` | `219.52 GB/s` | `54.88 Gdraws/s` |
| `20–25 s` | `2,098` | `225.24 GB/s` | `56.31 Gdraws/s` |
| `25–30 s` | `2,072` | `222.42 GB/s` | `55.61 Gdraws/s` |
| **30.00 s Total** | **`12,621`** (**`1.694 T` draws**) | **`225.82 GB/s` avg** | **`96.09%` kept** |

### Hold B: Fused Metal GPU GBM Monte Carlo (`16 x 524,288 x 252`, `2.114B` steps/call)

| Window | Calls | Sustained Step Rate | Latency / Call |
| --- | ---: | ---: | ---: |
| `0–5 s` | `264` | `111.36 Gsteps/s` | `18.98 ms` |
| `5–10 s` | `264` | `111.35 Gsteps/s` | `18.98 ms` |
| `10–15 s` | `264` | `111.35 Gsteps/s` | `18.98 ms` |
| `15–20 s` | `264` | `111.36 Gsteps/s` | `18.98 ms` |
| `20–25 s` | `264` | `111.33 Gsteps/s` | `18.99 ms` |
| `25–30 s` | `264` | `111.36 Gsteps/s` | `18.98 ms` |
| **30.07 s Total** | **`1,584`** (**`3.348 T` steps**) | **`111.35 Gsteps/s` avg** | **`100.00%` kept** |

---

## Verification, Sanitizer, & Thread-Safety Coverage

`tests/test_rand.m` (`test_rand` and `rand_hw`) verifies:

- Exact Salmon SC11 `Philox-4x32-10` known-answer test vectors (zero, pi-constant, and `0xFFFFFFFF` keys/counters).
- Bit-for-bit `CPU (1T) == CPU (10T) == Metal GPU == BM_RAND_HETERO` parity across odd counts, non-multiple-of-4 offsets, Uniform (`U32`/`F32`/`F16`), Normal (`F32`/`F16`, plain and truncated), Sobol (`dim = 1..64`, plain, scrambled, and inverse-normal), and Categorical (`FP32` and `FP16` logits).
- Large-sample statistical validation (`1M+` draws: mean, variance, skewness, excess kurtosis, Kolmogorov-Smirnov uniformity, categorical chi-squared goodness-of-fit).
- Closed-form Black-Scholes European parity, pure-`double` Asian Monte Carlo parity, exact antithetic standard-error reduction bounds (`ATM call <= 0.74`, `ATM put <= 0.80`, `OTM call <= 0.92`), and Sobol QMC convergence.
- `0xA5` offset guard canaries, single-`MTLCommandBuffer` composable `*_encode` chaining across all five operations, strict `MTLStorageModePrivate` acceptance (`GPU`/`AUTO`/`_encode`) and rejection (`CPU`/`HETERO` on every active buffer slot), and Apple `MPSMatrixRandom` / `MPSGraph` cross-checks.
- Multi-threaded stress (`4` CPU threads + `4` concurrent GPU/HETERO callers sharing one `bm_gpu_rand`) passing cleanly with **`0` warnings** and **`0` errors / `0` races** across Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`), and TSan (`-DBM_SANITIZE=thread`).
- All 12 fault-injection probes (`bm vs <case> --quick --corrupt ours|base`) exit with status `1`.
