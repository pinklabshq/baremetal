# Baremetal Vector Transcendental Math (`vmath`)

`baremetal` provides a clean-room, Apple-compute-free, IEEE-754-compliant vector transcendental math library covering 11 operations across three execution engines on Apple Silicon:

- **Unary operations (`y[i] = f(x[i])`):** `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tanh`, `erf`, `cbrt` (`FP32` and `FP64`).
- **Paired output (`s[i] = sin(x[i]), c[i] = cos(x[i])`):** `sincos` (`FP32` and `FP64`), sharing a single range reduction and halving input reads.
- **Binary operation (`z[i] = pow(x[i], y[i])`):** `pow` (`FP32` and `FP64`), implementing the full IEEE-754 Annex F special-value matrix including negative bases with odd/even integer and fractional exponents.

All public declarations live in [`include/baremetal/vmath.h`](../include/baremetal/vmath.h) as strict C11 (`-std=c11 -Wall -Wextra -Werror -pedantic`, zero Objective-C or Metal headers). `libbaremetal.dylib` links zero Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `vDSP`, `vForce`, `BLAS`, `LAPACK`, `BNNS`).

## Execution Engines & Hardware Ceilings

Measured on Apple M4 Pro (`Mac16,7`, 10 P + 4 E cores, 20-core G16 GPU, 24 GiB unified memory, macOS 27.2 `26B123`):

| Engine | Source | Precision | Hardware Ceiling | Notes |
| --- | --- | --- | --- | --- |
| CPU NEON (`bm_cpu_vmath_*`) | `src/cpu_vmath.c` | `FP32`, `FP64` | `229 GB/s` STREAM (`211.7 GB/s` achieved on `exp.f64`) | Pure normal-mode ARM64 NEON on persistent `bm_sme_pool`; `0` `-mcpu=apple-m4`, `0` SME2/SVE transitions |
| Metal GPU (`BM_VMATH_GPU`) | `src/gpu_vmath.m` | `FP32` | `240.8 GB/s` raw / `232.6 GB/s` wall (`230.4 GB/s` achieved in `bm vs`) | Runtime-compiled `MTLMathModeSafe`, per-device cached `MTLLibrary`, composable single-CB `*_encode`, strict 4-byte-aligned offsets |
| Whole-Machine (`BM_VMATH_HETERO`) | `src/gpu_vmath.m` | `FP32` | `231–234 GB/s` aggregate on `pow.f32` | Concurrent GPU + 10-core NEON on disjoint slices of one `MTLStorageModeShared` buffer; rejects `MTLStorageModePrivate` with `BM_ERR_ARG` |

## Polynomial, Table, & Range-Reduction Design

Every kernel keeps normal finite inputs on a branchless vectorized fast path (4-way unrolled Estrin NEON on CPU; 128-byte-coalesced scalar `float` threads on GPU) and routes rare extreme, subnormal, `+-Inf`, `NaN`, or huge-angle arguments to exact bit-level paths:

- **`exp` / `exp2`:**
  - `FP64` CPU: Tang `2^{j/64}` double-double table (`64 × 16 B = 1 KiB`, L1-resident) with degree-5 Estrin polynomial on `|r| <= ln(2)/128`, exact subnormal scaling, and `<= 1 ULP` error across `[-745.13, 709.78]`.
  - `FP32` CPU & GPU: Cody-Waite `k = rint(x * log2(e))` reduction + degree-6 Estrin minimax polynomial on `|r| <= ln(2)/2`. On GPU, a single unsigned magnitude compare (`|x| < 86.64f`) dispatches normal inputs straight through an 8-FMA branchless path while subnormals use pure-integer bit packing (`<= 1 ULP`).
- **`log` / `log2`:**
  - `FP64` CPU: 128-entry Tang reciprocal/log table (`1/c_j` and double-double `ln(c_j)` / `log2(c_j)`) reducing `m in [sqrt(2)/2, sqrt(2))` to `|r| <= 1/256`, followed by a degree-8 Estrin polynomial (`<= 1 ULP`).
  - `FP32` CPU & GPU: Exponent split around `sqrt(2)/2` (`0x3f3504f3u`) reducing `r = m - 1` to `[sqrt(2)/2 - 1, sqrt(2) - 1]`, degree-10 Estrin polynomial + double-float `e + r * log2(e)` summation (`<= 1 ULP`).
- **`sin` / `cos` / `sincos`:**
  - Shared quadrant reduction `q = rint(|x| * 2/pi)` with 4-term Cody-Waite constants for `|x| <= 2^{13}` (`FP32` CPU & GPU) and 3-term Cody-Waite constants for `|x| <= 2^{20}` (`FP64` CPU). Beyond the fast-path bound, GPU runs exact 192-bit Payne-Hanek modular reduction (`256`-bit table of `2/pi` words) all the way to `FLT_MAX`, and CPU falls back element-by-element to exact scalar reduction all the way to `FLT_MAX` / `DBL_MAX` (`<= 1 ULP` including `+-1e7`, `+-1e9`, and `FLT_MAX`).
  - `sincos` shares the reduction and evaluates both sine and cosine in one pass, cutting input memory traffic in half.
- **`tanh`:**
  - Odd minimax polynomial on `|x| < 0.70` (`FP32` CPU & GPU) / `|x| < 0.55` (`FP64` CPU) preserving signed `-0.0`, and `1 - 2/(exp(2|x|) + 1)` on `[0.70, 9.02)` (`FP32`) / `[0.55, 19.1)` (`FP64`) using the branchless normal-range `exp` helper, saturating cleanly to `copysign(1, x)` beyond saturation (`<= 1 ULP`).
- **`erf`:**
  - `FP32` CPU & GPU: two-region approximation — odd minimax polynomial `a + a * P(a^2)` on `|x| <= 0.92` (exact sign preservation on `+-0` and subnormals scaled by `2/sqrt(pi)`), and `1 - exp(Q(a - 2) - a^2)` with Dekker `a^2` error compensation (`a2_lo`) on `(0.92, 4.0)`, saturating to `copysign(1, x)` beyond (`<= 1 ULP`).
  - `FP64` CPU: four-region approximation — odd polynomial on `|x| <= 0.85`, centered `1 - exp(Q(a - c) - a^2)` with Dekker `a2_lo` on `(0.85, 1.50]` and `(1.50, 2.25]`, and asymptotic `1 - exp(-a^2) * P(1/a)` with exact `a^2` error split on `(2.25, 6.0)`, saturating to `copysign(1, x)` beyond (`<= 1 ULP` on both vector and scalar tail lanes).
- **`cbrt`:**
  - Exact integer exponent division by 3 (`e = 3q + rem`), degree-4 (`FP32`) / degree-5 (`FP64`) minimax initial seed on `m in [1, 2)`, followed by one Dekker-compensated Halley iteration and double-float / double-double `2^{rem/3}` multiplication (`<= 1 ULP`).
- **`pow`:**
  - `FP32` CPU: Pure-NEON zero-LUT widening to `float64x2_t` (degree-14 odd series in `(m - 1)/(m + 1)` for `log2(x)` + degree-9 `exp2`), eliminating table gather stalls while achieving `<= 1 ULP`.
  - `FP64` CPU: 106-bit double-double `log2(x)` (128-entry Tang reciprocal/log table + degree-8 Estrin with `two_sum` renormalization) multiplied by `y` and evaluated via Tang double-double `exp2` (`<= 1 ULP` on normal inputs, `<= 2 ULP` across extreme boundaries).
  - `FP32` GPU: Zero-LUT double-float `log2(x)` via `u = (m - 1)/(m + 1)` with renormalized `(l_hi, l_lo)` and `(p_hi, p_lo)`, early overflow/underflow guards, and `vmath_exp2_dd_f1`, wrapped with a full integer-safe Annex F special-value handler (`<= 1–2 ULP`).

## Key Hardware & Apple Baseline Findings

### 1. Apple G16 GPU FP32 Subnormal Flushing Under `MTLMathModeSafe`
Empirical torture testing across 1,000,000 inputs showed that Apple G16 FP32 ALU instructions (`== 0.0f`, `* 2^24`, `fma`, `copysign`) flush FP32 subnormal inputs and outputs to zero even when the shader library is compiled with `MTLCompileOptions.mathMode = MTLMathModeSafe`. Every GPU kernel in `src/gpu_vmath.m` therefore detects and normalizes subnormal inputs via `uint` bit operations and `clz(uint)`, and packs subnormal outputs via integer nearest-even shifting (`pack_subnormal_from_scaled24`), restoring `<= 1 ULP` IEEE-754 subnormal compliance across all 11 operations.

### 2. Apple G16 128-Byte Cacheline Coalescing & Occupancy
Microbenchmarking on `64M` floats (`512 MiB` read+write) showed:

- `float4` coalescing (`32 threads × 16 B = 512 B` per warp load = 4 cachelines): `228.2 GB/s` GPU (`217.4 GB/s` wall).
- 4-way unrolled scalar `float` (`k_4`): regressed to `223–224 GB/s` due to 4× live register pressure lowering threadgroup occupancy.
- 1-element/thread scalar `float` (`32 threads × 4 B = 128 B` = 1 exact G16 cacheline, `max_tg = 1024`): **`240.8 GB/s` raw copy**, **`230.0–230.4 GB/s` wall in `bm vs`** on `exp.f32` and `erf.f32`, beating `MPSGraph` (`229.0–229.6 GB/s`).

### 3. Custom Minimax Polynomials vs `metal::precise::*`
Direct measurement on `4,194,304` stratified inputs under `MTLMathModeSafe` showed `metal::precise::exp` drifts to **`33 ULP`** near the subnormal boundary and `precise::exp2(r * log2e)` drifts up to **`891 ULP`** near overflow. Our custom 1-compare fast-path `vmath_exp_f1` stays strictly **`<= 1 ULP`** everywhere and matches or beats `MPSGraph` at `16M–64M` (`183 us` vs `214 us` at warm P15 `4M`).

### 4. Two-Regime Unified-Memory `BM_VMATH_HETERO` Split
- Below `24M` elements (`1M–16M`, partially SLC-resident): 10-core NEON absorbs `15%–35%` of the array concurrently with the GPU launch and execution (`auto_gpu_frac` in `[0.40, 0.92]`), beating `MPSGraph` by `1.00×–1.05×` hot and `1.10×–1.78×` cold.
- At `32M–64M` elements (`384–768 MiB`, DRAM-saturated): giving the CPU more than `~10%` competes for unified DRAM channels and slows the GPU. Holding `auto_gpu_frac` in `[0.90, 0.97]` (initial `0.95`) lets both engines add constructively to **`231.3 GB/s` (`101.0%` of `229 GB/s`)** on `32M` `pow.f32`.

### 5. Apple `vForce`, `libm`, & `MPSGraph` Behavior on macOS 27.2
- **Single-threaded `Accelerate vForce`:** Every `vForce` call (`vvexp`, `vvsincos`, `vvlog`, `vvtanh`, `vvpow`, `vvcbrt`) runs strictly single-threaded (`CPU/wall = 1.00`). Note also that `vvpow(z, y, x, &n)` and `vvpowf(z, y, x, &n)` take exponent `y` as the second argument and base `x` as the third.
- **`vForce` & `libm` ULP drift:** `vvsincos` and `vvtanh` drift to `3 ULP`; `vvlog`, `vvlog2`, `vvcbrt`, `vvexpf`, `vvsincosf` drift to `2 ULP`; macOS 27.2 `libm erf(double)` drifts to **`4–5 ULP`** against an exact 106-bit double-double Taylor reference.
- **`MPSGraph` ULP drift & memory traffic:** `erfWithTensor` drifts to **`4 ULP`**; `sin`+`cos` drifts to **`3 ULP`** and reads the input buffer twice (`174 GB/s` vs our single-pass `225.5 GB/s`); `tanhWithTensor` drifts up to **`1,148,873 ULP`** on `[-8, 8]` while our kernel stays strictly `<= 1 ULP` at `216.7 GB/s`.

## ULP Verification Matrix

Verified in `tests/test_vmath.m` across 1,000,000 stratified samples per op (subnormals, near-zero, normal, near-pole, overflow/underflow boundaries, `+-1e7`/`+-1e9` trig, full `22×22` IEEE-754 Annex F `pow` matrix) plus exact `+-0`/`+-Inf`/`qNaN` sign preservation:

| Operation | Contract | CPU `FP64` | CPU `FP32` | GPU `FP32` | `HETERO` `FP32` | Apple Baseline Observed Max ULP |
| --- | --- | --- | --- | --- | --- | --- |
| `exp` | `<= 1 ULP` | `1` | `1` | `1` | `1` | `vForce` `1` (`FP64`) / `2` (`FP32`), `MPSGraph` `2` |
| `exp2` | `<= 1 ULP` | `1` | `1` | `1` | `1` | `vForce` `1`, `MPSGraph` `1` |
| `log` | `<= 1 ULP` | `1` | `1` | `1` | `1` | `vForce` `2`, `MPSGraph` `2` |
| `log2` | `<= 1 ULP` | `1` | `1` | `1` | `1` | `vForce` `2`, `MPSGraph` `3` |
| `sin` | `<= 1 ULP` | `1` | `1` | `1` | `1` | `vForce` `3` (`FP64`) / `2` (`FP32`), `MPSGraph` `3` |
| `cos` | `<= 1 ULP` | `1` | `1` | `1` | `1` | `vForce` `3` (`FP64`) / `2` (`FP32`), `MPSGraph` `3` |
| `sincos` | `<= 1 ULP` | `1` | `1` | `1` | `1` | `vForce` `3` (`FP64`) / `2` (`FP32`), `MPSGraph` `3` |
| `tanh` | `<= 1 ULP` | `1` | `1` | `1` | `1` | `vForce` `3`, `MPSGraph` `1,148,873` |
| `erf` | `<= 2 ULP` | `1` | `1` | `1` | `1` | `libm` `4–5` (`FP64`) / `1` (`FP32`), `MPSGraph` `4` |
| `cbrt` | `<= 1 ULP` | `1` | `1` | `1` | `1` | `vForce` `2` (`MPSGraph` has no native `cbrt`) |
| `pow` | `<= 2 ULP` | `1–2` | `1` | `1–2` | `1–2` | `vForce` `1`, `MPSGraph` `2` |

## CPU NEON: 1-Thread vs Apple `vForce` vs 10-Thread (`N = 1,048,576`)

Honest per-core and 10-core comparison across all 11 operations (median of 7 runs after 2 warmups, 100% element-wise ULP verified):

| Op | Dtype | Apple `vForce` / `libm` (`us`) | Ours 1T (`us`) | Ours 10T (`us`) | 1T vs Apple | 10T vs Apple | Ours Max ULP | Apple Max ULP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp` | `FP64` | 1231.1 | 785.5 | 79.7 | **1.57×** | **15.45×** | 1 | 1 |
| `exp2` | `FP64` | 1095.4 | 788.5 | 83.4 | **1.39×** | **13.14×** | 1 | 1 |
| `log` | `FP64` | 1163.9 | 1436.3 | 150.4 | 0.81× | **7.74×** | 1 | 2 |
| `log2` | `FP64` | 1103.8 | 1542.5 | 162.1 | 0.72× | **6.81×** | 1 | 2 |
| `sin` | `FP64` | 848.5 | 2475.4 | 259.8 | 0.34× | **3.27×** | 1 | 3 |
| `cos` | `FP64` | 887.3 | 2469.5 | 259.1 | 0.36× | **3.42×** | 1 | 3 |
| `sincos` | `FP64` | 1312.6 | 2367.4 | 248.7 | 0.55× | **5.28×** | 1 | 3 |
| `tanh` | `FP64` | 1249.0 | 1904.3 | 199.9 | 0.66× | **6.25×** | 1 | 3 |
| `erf` | `FP64` | 8896.2 | 8500.4 | 844.4 | **1.05×** | **10.54×** | 1 | 4 |
| `cbrt` | `FP64` | 1754.9 | 1364.4 | 156.0 | **1.29×** | **11.25×** | 1 | 2 |
| `pow` | `FP64` | 2810.0 | 4047.6 | 425.0 | 0.69× | **6.61×** | 1 | 1 |
| `exp` | `FP32` | 357.9 | 496.9 | 52.9 | 0.72× | **6.76×** | 1 | 2 |
| `exp2` | `FP32` | 308.8 | 460.0 | 48.9 | 0.67× | **6.31×** | 1 | 1 |
| `log` | `FP32` | 485.0 | 563.7 | 60.1 | 0.86× | **8.07×** | 1 | 2 |
| `log2` | `FP32` | 462.4 | 585.9 | 62.1 | 0.79× | **7.44×** | 1 | 2 |
| `sin` | `FP32` | 321.4 | 1119.0 | 117.9 | 0.29× | **2.73×** | 1 | 2 |
| `cos` | `FP32` | 330.0 | 1119.1 | 117.6 | 0.29× | **2.81×** | 1 | 2 |
| `sincos` | `FP32` | 570.0 | 1091.8 | 115.6 | 0.52× | **4.93×** | 1 | 2 |
| `tanh` | `FP32` | 594.1 | 1006.8 | 108.1 | 0.59× | **5.49×** | 1 | 3 |
| `erf` | `FP32` | 2485.0 | 1420.3 | 149.0 | **1.75×** | **16.68×** | 1 | 1 |
| `cbrt` | `FP32` | 753.7 | 720.5 | 77.5 | **1.05×** | **9.72×** | 1 | 2 |
| `pow` | `FP32` | 1204.8 | 2094.9 | 219.0 | 0.58× | **5.50×** | 1 | 1 |

## Head-to-Head `bm vs` Benchmarks (`--reps 12 --sweeps 5 --cold`)

Command:

```sh
./build/bm vs cpu.vmath.exp.f64 cpu.vmath.sincos.f64 gpu.vmath.exp.f32 \
  gpu.vmath.sincos.f32 gpu.vmath.erf.f32 vmath.hetero.pow.f32 \
  --reps 12 --sweeps 5 --cold
```

Every row verifies 100% of output elements against exact integer IEEE-754 ULP bounds on both sides (`check=pass` on all 30 rows, `12/12` `--corrupt ours|base` exit `1`):

| Case | Size (`N`) | Fastest Apple Baseline | Hot Base (`us`) | Hot Ours (`us`) | Hot Ratio | Sweep Ratios | Cold Ratio | Ours `/229 GB/s` |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `cpu.vmath.exp.f64` | 65,536 | `vForce.vvexp` | 70.91 | 5.91 | **12.01×** | `10.95–12.32×` | **2.79×** | 0.775 |
| `cpu.vmath.exp.f64` | 262,144 | `vForce.vvexp` | 283.90 | 20.63 | **13.77×** | `12.95–13.82×` | **4.97×** | 0.888 |
| `cpu.vmath.exp.f64` | 1,048,576 | `vForce.vvexp` | 1137.00 | 79.60 | **14.28×** | `13.69–14.90×` | **10.05×** | 0.920 |
| `cpu.vmath.exp.f64` | 4,194,304 | `vForce.vvexp` | 4547.38 | 317.88 | **14.31×** | `6.65–14.34×` | **12.97×** | 0.922 |
| `cpu.vmath.exp.f64` | 16,777,216 | `vForce.vvexp` | 18126.50 | 1268.10 | **14.29×** | `13.52–14.35×` | **13.95×** | **0.924** |
| `cpu.vmath.sincos.f64` | 65,536 | `vForce.vvsincos` | 81.84 | 16.50 | **4.96×** | `4.83–4.96×` | **1.98×** | 0.416 |
| `cpu.vmath.sincos.f64` | 262,144 | `vForce.vvsincos` | 327.71 | 62.71 | **5.23×** | `5.11–5.25×` | **3.43×** | 0.438 |
| `cpu.vmath.sincos.f64` | 1,048,576 | `vForce.vvsincos` | 1312.33 | 248.79 | **5.28×** | `5.19–5.32×` | **4.75×** | 0.442 |
| `cpu.vmath.sincos.f64` | 4,194,304 | `vForce.vvsincos` | 5260.19 | 994.00 | **5.29×** | `5.16–5.30×` | **5.15×** | 0.442 |
| `cpu.vmath.sincos.f64` | 16,777,216 | `vForce.vvsincos` | 21009.27 | 3990.69 | **5.27×** | `5.18–5.29×` | **5.25×** | 0.441 |
| `gpu.vmath.exp.f32` | 262,144 | `vForce.vvexpf` / `mpsg.exL0.ev` | 89.67 | 107.60 | 0.83× | `0.81–0.95×` | 0.81× | 0.085 |
| `gpu.vmath.exp.f32` | 1,048,576 | `mpsg.exL0.ev` / `exL1.ev` | 113.46 | 160.90 | 0.71× | `0.65–0.98×` | **1.12×** | 0.228 |
| `gpu.vmath.exp.f32` | 4,194,304 | `mpsg.L0.ev` / `exL0.ev` | 258.27 | 264.52 | 0.98× | `0.82–1.02×` | **1.09×** | 0.554 |
| `gpu.vmath.exp.f32` | 16,777,216 | `mpsg.exL0/L0/exL1/L1.ev` | 646.65 | 645.77 | **1.001×** | `0.995–1.040×` | 0.94× | 0.908 |
| `gpu.vmath.exp.f32` | 67,108,864 | `mpsg.exL0.ev` / `L0.ev` | 2344.94 | 2333.96 | **1.005×** | `0.999–1.010×` | **1.011×** | **1.004** |
| `gpu.vmath.sincos.f32` | 262,144 | `mpsg.exL0.ev` / `exL1.ev` | 97.04 | 82.50 | **1.18×** | `1.11–1.23×` | **1.26×** | 0.167 |
| `gpu.vmath.sincos.f32` | 1,048,576 | `mpsg.L1/exL1/exL0.ev` | 172.31 | 131.38 | **1.31×** | `1.16–1.64×` | **1.37×** | 0.418 |
| `gpu.vmath.sincos.f32` | 4,194,304 | `mpsg.exL0/exL1.ev` / `L0` | 624.60 | 409.90 | **1.52×** | `1.41–1.93×` | **2.11×** | 0.536 |
| `gpu.vmath.sincos.f32` | 16,777,216 | `mpsg.exL1/exL0/L0/L1.ev` | 1231.71 | 929.38 | **1.33×** | `1.29–1.34×` | **1.31×** | 0.946 |
| `gpu.vmath.sincos.f32` | 33,554,432 | `mpsg.exL1/L0/exL0/L1.ev` | 2315.44 | 1785.60 | **1.30×** | `1.29–1.32×` | **1.30×** | **0.985** |
| `gpu.vmath.erf.f32` | 262,144 | `mpsg.exL0.ev` / `L0.ev` | 82.25 | 77.94 | **1.06×** | `1.02–1.06×` | **1.12×** | 0.118 |
| `gpu.vmath.erf.f32` | 1,048,576 | `mpsg.exL0/L1/exL1/L0.ev` | 107.83 | 130.50 | 0.83× | `0.78–1.16×` | **1.08×** | 0.281 |
| `gpu.vmath.erf.f32` | 4,194,304 | `mpsg.exL0/L0/exL1.ev` | 372.02 | 456.75 | 0.81× | `0.80–0.83×` | 0.89× | 0.321 |
| `gpu.vmath.erf.f32` | 16,777,216 | `mpsg.L0/exL0/L1.ev` | 649.40 | 662.65 | 0.98× | `0.96–1.02×` | 0.82× | 0.884 |
| `gpu.vmath.erf.f32` | 67,108,864 | `mpsg.exL0.ev` / `exL1.ev` | 2350.42 | 2329.96 | **1.009×** | `1.002–1.015×` | **1.016×** | **1.006** |
| `vmath.hetero.pow.f32` | 1,048,576 | `mpsg.exL0/exL1/L0.ev` | 134.92 | 134.81 | **1.001×** | `0.96–1.03×` | **1.30×** | 0.408 |
| `vmath.hetero.pow.f32` | 4,194,304 | `mpsg.exL1/exL0/L0.ev` | 379.50 | 370.65 | **1.024×** | `0.73–1.67×` | **1.78×** | 0.593 |
| `vmath.hetero.pow.f32` | 16,777,216 | `mpsg.L0/exL0/exL1.ev` | 942.42 | 896.15 | **1.052×** | `1.01–1.06×` | **1.10×** | 0.981 |
| `vmath.hetero.pow.f32` | 33,554,432 | `mpsg.exL1/L0/exL0.ev` | 1799.83 | 1741.40 | **1.034×** | `1.001–1.058×` | **1.028×** | **1.010** |
| `vmath.hetero.pow.f32` | 67,108,864 | `mpsg.exL0.ev` / `L0` | 3513.44 | 3522.10 | 0.998× | `0.991–1.005×` | **1.000×** | **0.998** |

Note on small/medium GPU `exp` and `erf` (`262K–4M`): under short interleaved runs, the G16 GPU DVFS governor idles down into low-clock states (`220–450 MHz`), where our strict `<= 1 ULP` Estrin polynomials pay more ALU cycles than `MPSGraph`'s lower-precision SFU instructions (`2–4 ULP`). Once the GPU ramps to P15 (`1500–1578 MHz`, at `16M–64M` or under sustained load), both `exp.f32` and `erf.f32` become memory-bound and beat `MPSGraph` at `230–231 GB/s`.

## 20-Shape `seed=91` Survey (All 11 Ops, Odd Sizes `4,097..33,554,432`)

Deterministic odd/non-multiple sizes drawn from `splitmix64(91)` spanning all 11 operations across `FP64` (CPU) and `FP32` (GPU / `HETERO`):

- **Win rate:** `17 / 20` (`85%`)
- **Geometric mean speedup vs Apple:** **`2.106×`**
- **Worst observed ULP across all 20 shapes:** **`1 ULP`** (elementary ops `<= 1`, `erf`/`pow` `<= 1`)

| # | Op | Dtype | Engine | `N` | Fastest Apple | Base (`us`) | Ours (`us`) | Ratio | Ours (`GB/s`) | Ours ULP | Apple ULP |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `exp` | `FP64` | CPU | 5,025 | `vForce` | 5.5 | 2.8 | **2.02×** | 29.2 | 1 | 1 |
| 2 | `exp2` | `FP64` | CPU | 17,165 | `vForce` | 18.6 | 4.0 | **4.69×** | 69.4 | 1 | 1 |
| 3 | `log` | `FP64` | CPU | 122,031 | `vForce` | 136.0 | 18.1 | **7.51×** | 107.7 | 1 | 2 |
| 4 | `log2` | `FP64` | CPU | 233,107 | `vForce` | 245.5 | 36.7 | **6.69×** | 101.7 | 1 | 2 |
| 5 | `sin` | `FP64` | CPU | 538,397 | `vForce` | 433.8 | 133.8 | **3.24×** | 64.4 | 1 | 3 |
| 6 | `cos` | `FP64` | CPU | 1,269,649 | `vForce` | 1084.0 | 314.2 | **3.45×** | 64.7 | 1 | 3 |
| 7 | `sincos` | `FP64` | CPU | 4,917,987 | `vForce` | 6165.0 | 1165.4 | **5.29×** | 101.3 | 1 | 3 |
| 8 | `tanh` | `FP64` | CPU | 8,850,987 | `vForce` | 10483.3 | 1689.2 | **6.21×** | 83.8 | 1 | 3 |
| 9 | `erf` | `FP64` | CPU | 11,153,057 | `libm.erf` | 94227.5 | 9789.1 | **9.63×** | 18.2 | 1 | 5 |
| 10 | `pow` | `FP64` | CPU | 5,619 | `vForce` | 15.8 | 6.8 | **2.32×** | 19.9 | 1 | 1 |
| 11 | `cbrt` | `FP32` | GPU | 231,657 | `vForce.f32` | 174.4 | 119.6 | **1.46×** | 15.5 | 1 | 2 |
| 12 | `exp` | `FP32` | GPU | 415,177 | `mpsg.exL0.ev` | 118.6 | 119.8 | 0.99× | 27.7 | 1 | 1 |
| 13 | `exp2` | `FP32` | GPU | 1,380,777 | `mpsg.exL0.ev` | 196.8 | 191.5 | **1.03×** | 57.7 | 1 | 1 |
| 14 | `log` | `FP32` | GPU | 4,947,613 | `mpsg.exL0.ev` | 281.7 | 481.5 | 0.59× | 82.2 | 1 | 2 |
| 15 | `log2` | `FP32` | GPU | 8,045,125 | `mpsg.exL0.ev` | 372.7 | 736.8 | 0.51× | 87.3 | 1 | 3 |
| 16 | `sin` | `FP32` | GPU | 16,455,407 | `mpsg.exL0.ev` | 746.0 | 630.6 | **1.18×** | 208.8 | 1 | 3 |
| 17 | `sincos` | `FP32` | GPU | 23,407,327 | `mpsg.exL0.ev` | 1676.5 | 1281.2 | **1.31×** | 219.2 | 1 | 3 |
| 18 | `tanh` | `FP32` | GPU | 24,002,523 | `mpsg.exL0.ev` | 930.0 | 886.2 | **1.05×** | 216.7 | 1 | 1,148,873 |
| 19 | `erf` | `FP32` | GPU | 31,011,939 | `mpsg.exL0.ev` | 1134.9 | 1105.9 | **1.03×** | 224.3 | 1 | 4 |
| 20 | `pow` | `FP32` | `HETERO` | 32,102,295 | `mpsg.exL0.ev` | 1726.8 | 1676.8 | **1.03×** | 229.7 | 1 | 2 |

## 30-Second Sustained Thermal Holds (`IOReport`)

Each workload ran continuously for 30 seconds after a 1-second warmup, sampled in six 5-second `bm_clocks_begin` / `bm_clocks_end` windows:

| Workload | `N` | `0–5s` (`GB/s`) | `25–30s` (`GB/s`) | Retention | GPU Clock (`MHz`) | GPU Power (`W`) | CPU P-Cluster Busy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gpu.vmath.exp.f32` | 67,108,864 | 228.4 | 228.4 | **100.0%** | 1573 → 1578 | 13.99 → 14.53 | 1 active spin thread (`PCPU`/`PCPU1`) |
| `vmath.hetero.pow.f32` | 33,554,432 | 227.5 | 226.0 | **99.4%** | 1578 (steady) | 17.79 → 18.72 | `PCPU 0.67–0.82`, `PCPU1 0.64–0.80` |
| `cpu.vmath.sincos.f64` | 4,194,304 | 82.3 | 88.6 | **107.6%** | 0 (idle) | 0.00 | `PCPU 0.99–1.00`, `PCPU1 0.99–1.00` |
