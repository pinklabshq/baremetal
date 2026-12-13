# Baremetal 2D and Depthwise Convolution Engine (Metal GPU + CPU SME2/NEON + Whole-Machine Hetero)

Apple-compute-free NHWC 2D and depthwise convolution engine (`include/baremetal/conv2d.h`, `src/cpu_conv2d.c`, `src/gpu_conv2d.m`) for Apple Silicon M4 Pro supporting **FP32** and **IEEE-754 binary16 (FP16)** inputs and weights with **strict `float32` accumulation** across every algorithm and device:

- **Arbitrary convolution descriptors**: `1x1`, `3x3`, `5x5`, `7x7`, asymmetric `Kh x Kw`, arbitrary strides (`sh, sw`), zero-padding (`ph, pw`), dilations (`dh, dw`), grouped convolutions (`1 <= groups <= min(ci, co)`), depthwise (`groups == ci == co`), ragged/prime channels, optional bias, and fused overflow-free activations (`NONE`, `RELU`, `SILU`, `GELU`).
- **Metal GPU engine (`src/gpu_conv2d.m`)**: runtime-compiled Metal shaders (`MTLMathModeSafe`) combining spill-free named-accumulator `simdgroup_matrix` batched GEMM with strict-`float32` Winograd `F(4x4, 3x3)` and `F(2x2, 3x3)` (up to **`18.96 effTF` GPU / `16.13 effTF` wall** on FP16 `3x3`), Direct `1x1` and Implicit-GEMM with arbitrary byte offsets and on-device `OHWI -> HWIO` weight packing, and compile-time-unrolled halo-tiled Depthwise (`250 GB/s` on `3x3`, **`89.4 GB/s` / `6.11x` wall and `9.57x` GPU over Apple `MPSGraph`** on `7x7` ConvNeXt).
- **CPU SME2 + 10-Core NEON engine (`src/cpu_conv2d.c`)**: pre-packed-B streaming SME2 `FMOPA` kernels entering streaming mode once per engine across all 8 or 18 Winograd slices via `bm_sme_pool_run`, paired with 10-core NEON Winograd transforms and vectorized depthwise stencils (up to **`7.34 effTF`**, **`1.57x–2.44x` faster than pre-transposed NCHW Apple `BNNS`** across all 6 shapes).
- **Whole-machine `BM_CONV2D_HETERO`**: zero-copy unified-memory row splitting running Metal GPU and CPU SME2/NEON simultaneously over the same `MTLStorageModeShared` buffers (up to **`18.81 effTF` wall**, **`1.13x–2.05x` hot and `1.62x–2.25x` cold over Apple's fastest passing GPU baseline** across all 6 shapes).

`libbaremetal.dylib` links **zero** Apple compute frameworks (`otool -L` lists only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem`). All measurements below were collected on Apple M4 Pro (`Mac16,7`, 20-core G16 GPU at `1,578 MHz` P15, 10 P-cores + 4 E-cores across two 16 MiB L2 clusters, 24 GiB unified memory, ~247 GB/s GPU / ~229 GB/s CPU memory bandwidth, macOS 27.2).

---

## 1. Apple baseline audit and silicon kernel shootout

### 1.1 Apple baseline findings on M4 Pro (macOS 27.2)

Every official Apple convolution API was audited against a shared 100%-element pure-`double` direct reference under strict `float32` accumulation (`tol = K * 2^-24 * sum(|x|*|w|) + u_out * |ref|`, `u_out = 2^-11` for FP16, `2^-24` for FP32):

- **`MPSGraph` (`convolution2DWithSourceTensor:`)**: supports `OIHW` and `HWIO` weight layouts (no `OHWI` enum exists in `MPSGraphTensorNamedDataLayout`). Uses Winograd internally on `3x3`, plateauing at **`9.36–9.82 effTF` GPU** (`4x64x320` FP16: `3,076 us` GPU / `3,187 us` wall; FP32: `3,251 us` GPU / `3,377 us` wall). `MPSGraphOptimizationLevel1` suffers a **`4.6x` regression** on `8x56x64` (`949 us` vs `205 us` at `Level0` / compiled `MPSGraphExecutable`). `bm vs` therefore races all 8 `MPSGraph` combinations (`OIHW`/`HWIO` x `L1`/`L0`/`exec.L1`/`exec.L0` with explicit `feedTensors`/`targetTensors` binding) plus symmetric `MTLSharedEvent` spin-wait (`.ev`).
- **`MPSCNNConvolution`**: even with `accumulatorPrecisionOption = MPSNNConvolutionAccumulatorPrecisionOptionFloat`, **fails strict `bound=acc_f32` on FP16 `1x56x64` (`bad=900`, `max_ratio=1.351`) and `8x56x64` (`bad=7,455`, `max_ratio=1.464`)** (2x larger error than `MPSGraph`), while passing on FP32 and wider-channel FP16 shapes (`1x28x128`, `1x64x320`, `1x32x640`, `4x64x320`). On depthwise, `MPSCNNDepthWiseConvolutionDescriptor` (expecting `OHWI` `[C, K, K, 1]`) **fails strict `bound=acc_f32` on every `7x7` FP16 shape** (`bad=11,096`, `max_ratio=1.920` on `1x28x64`) due to internal FP16 accumulation, while standard `MPSCNNConvolutionDescriptor` with `groups = C` aborts with an assertion requiring `Ci / groups % 4 == 0`. `bm vs` includes `MPSCNNConvolution` in every GPU trial and disqualifies any shape that fails `bound=acc_f32`.
- **`MPSGraph` Depthwise (`depthwiseConvolution2D` `HWIO` and `convolution2D` `groups=C` `OIHW`)**: both pass strict `bound=acc_f32`, but both stall at **`9.2–12.5 GB/s`** (`0.20–0.31 effTF`) on `7x7` ConvNeXt (`8x56x96`: `1,032 us` GPU / `1,154 us` wall; `8x28x192`: `386 us` GPU / `527 us` wall).
- **Accelerate `BNNS` (`BNNSFilterCreateLayerConvolution`) vs `im2col + cblas_sgemm`**: `BNNS` rejects NHWC (`BNNSDataLayout3DFirstMajor` returns `NULL`) and requires `BNNSDataLayoutImageCHW` (NCHW). Even with free pre-transposed NCHW input and weights outside the timed loop (`bnns.chw.pure`), `BNNS` reaches `1.75–3.01 effTF` (`1x64x320`: `2,507 us`), beating parallel `im2col + cblas_sgemm` (`2,659 us`) on all 6 default shapes while `im2col + cblas_sgemm` wins on tiny `1x16x32`. `bm vs cpu.conv2d.f32` races all three (`bnns.chw.pure`, `bnns.chw.e2e`, `im2col+cblas_sgemm`).

### 1.2 Metal GPU and CPU kernel shootout

- **FP16 vs strict-FP32 Winograd intermediates**: storing transformed Winograd tiles `U, V, M` in FP16 (`wino2.f16`) fails `bound=acc_f32` across `1x56x64` (`bad=7,511`, `rat=2.89`), `1x14x256` (`bad=5,359`, `rat=611.4`), and `8x56x64` (`bad=62,287`, `rat=3.50`). Keeping `U, V, M` strictly in `float32` passes `bound=acc_f32` on 100% of FP16 and FP32 shapes as well as adversarial canceling-channel (`+8/-8 + 1/16`) and spatial-spike traps.
- **Spill-free named accumulators (`11.5x` speedup)**: declaring an indexed `simdgroup_matrix<float, 8, 8> acc[4][4]` array in MSL spills every accumulator to thread-local stack memory (`1.37–2.18 effTF`). Generating explicit scalar named variables (`sum0_0..sum3_3` with double-buffered `b0, b1`) and 1-channel-per-thread named scalar transform registers (`t00..t55`) eliminates all spills and lifts strict-FP32 `wino4` from `2.18` to **`17.01–18.96 effTF` GPU** (`4x64x320` FP16: `1,776 us`, `1x32x640` FP16: `398 us`, `4x64x320` FP32: `1,865 us`).
- **Halo-tiled Depthwise vectorization and compile-time activation specialization**: in `dw_4x1_al` (`512` threads/TG = 16 simdgroups, `8x8` output tile, 4 vertical rows/thread, conflict-free 32-channel simdgroup stride, `float` weight cache), switching halo tile loads from scalar elements to 16-byte `vec<half, 8>` / `float4` and specializing `conv_apply_act` at pipeline compile time (removing dead `exp()` instructions from the `NONE` kernel's register footprint) cut `8x56x96 7x7` from `197 us` to **`107.9 us` (`89.4 GB/s`, `9.57x` Apple GPU)**. For aligned FP16 `3x3`, `dw_k3_4px_f16` (128 threads, 4 horizontal pixels/thread) reaches **`250 GB/s`** (`19.3 us` GPU on `8x28x192`).
- **Pre-packed-B streaming SME2 `FMOPA` on CPU**: entering SME2 streaming mode once per engine across all 18 (`F(4x4)`) or 8 (`F(2x2)`) Winograd slices (`bm_sme_pool_run(..., 2)`) over pre-packed `32`-column `U` panels eliminates per-slice allocations, `smstart`/`smstop` transitions, and runtime B-packing, lifting `1x64x320` FP32 CPU from `3.1` to **`7.34 effTF` (`1,028 us`, `2.44x` Apple `BNNS`)**.

---

## 2. Architecture and numerical contracts

- **Public C11 API (`include/baremetal/conv2d.h`)**: uses opaque `void *` Metal handles so C11 and Objective-C callers share one header (`#include <baremetal/baremetal.h>`). `bm_conv2d_desc_check` rejects `NULL`, zero dimensions/strides/dilations/groups, non-divisible `groups`, kernels larger than padded inputs, invalid enums/`has_bias`, and `size_t` byte-size overflows.
- **Overflow-free fused activations**: identical IEEE-754 formulas run in CPU NEON, Metal MSL, and double-precision tests:
  - `SILU`: `e = exp(-|x|); x >= 0 ? x / (1 + e) : (x * e) / (1 + e)`
  - `GELU`: `u = sqrt(2/pi) * (x + 0.044715 * x^3); e = exp(-2*|u|); u >= 0 ? x / (1 + e) : (x * e) / (1 + e)`
- **Algorithm routing (`AUTO`)**:
  - `1x1 s=1 p=0 g=1` -> `DIRECT_1X1`
  - `groups == ci == co` -> `DEPTHWISE` (`dw_k3_4px_f16` -> `dw_4x1_al`/`dw_4x1_gen` -> `dw_general`)
  - `3x3 s=1 d=1 g=1` -> strict-FP32 Winograd `F(4x4, 3x3)` for `ho >= 24 && wo >= 24 && ci >= 64 && co >= 64`, else `F(2x2, 3x3)` (explicit `BM_CONV2D_ALGO_WINOGRAD_2X2` forces exact `F(2x2)`)
  - All other shapes (strided, dilated, grouped, `5x5`/`7x7`, asymmetric) -> `IMPLICIT_GEMM`
- **Unified-memory `BM_CONV2D_HETERO` (`src/gpu_conv2d.m`)**:
  - Splits output rows `[0, gpu_rows)` onto Metal GPU and `[gpu_rows, N * Ho)` onto CPU SME2/NEON concurrently over the same `MTLStorageModeShared` buffers, aligned to the Winograd tile height (`4` for `F(4x4)`, `2` for `F(2x2)`).
  - Strictly rejects `MTLStorageModePrivate` across **all 4 buffer slots** (`in`, `w`, `bias`, `out`) with `BM_ERR_ARG` on `BM_CONV2D_CPU` and `BM_CONV2D_HETERO`, while accepting `MTLStorageModePrivate` on `BM_CONV2D_GPU` and `BM_CONV2D_AUTO` (automatic GPU fallback).
  - When paired CPU `F(4x4)` transformed weights would exceed 24 MiB (`36 * Ci * Co * 4 > 24 MiB`, e.g. `4x32x640` at `59 MiB`), `BM_CONV2D_HETERO` automatically selects `F(2x2)` (`26 MiB`, 2.25x smaller DRAM footprint) for the CPU half, reducing DRAM bus contention with the GPU.
  - Adaptive rebalance skips cold call 0 (page faults), calibrates with `GPUStartTime`/`GPUEndTime` on calls 1..4 and periodic every-64-call probes, clamps `gpu_rows` to `[55%, 88%]` so cold GPU starts cannot starve the GPU out of P15, and runs zero-overhead `MTLSharedEvent` spin-wait in steady state under a plan mutex (verified race-free under ThreadSanitizer).

---

## 3. Head-to-head `bm vs` benchmarks (`--reps 12 --sweeps 5 --cold`)

All 32 default shapes across all 5 cases passed 100%-element pure-`double` verification under strict `bound=acc_f32` (`0` failures), and all `10/10` `--corrupt ours` / `--corrupt base` probes exited `1`. GPU cases symmetrically trial `MTLSharedEvent` spin-wait (`.ev`) on both Apple's winning candidate and ours. Tables report 5-sweep pooled caller wall median (`Base wall`, `Ours wall`, `Hot ratio`, `Cold ratio`) alongside 5-sweep median pure Metal GPU kernel time (`Base GPU`, `Ours GPU`).

### 3.1 `gpu.conv2d.f16` (`3x3 s=1 p=1`, FP16 NHWC vs fastest passing `MPSGraph` / `MPSCNNConvolution`)

| Size (`NxHxC`) | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Base GPU (us) | Ours GPU (us) | Ours GPU effTF | Ours wall effTF |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `1x56x64` | `mpsg.hx1/hx0/ox0 .ev` | 120.0 | 125.5 | 0.956x | 0.942–1.048 | **1.001x** | 39.0 | 50.0 | 4.62 | 1.84 |
| `1x28x128` | `mpscnn / mpsg.hx0 .ev` | 131.4 | 123.4 | **1.065x** | 1.025–1.135 | **1.484x** | 47.9 | 48.5 | 4.77 | 1.87 |
| `1x14x256` | `mpsg.ox0/hx0, mpscnn .ev` | 141.7 | 174.0 | 0.814x | 0.759–1.297 | **1.233x** | 56.0 | 44.4 | 5.21 | 1.33 |
| `1x64x320` | `mpscnn / mpsg.o0/ox1/hx1 .ev` | 885.9 | 509.5 | **1.739x** | 1.711–1.792 | **1.707x** | 785.0 | 427.0 | **17.68** | 14.82 |
| `1x32x640` | `mpsg.hx0/h1, mpscnn .ev` | 898.5 | 475.6 | **1.889x** | 1.779–1.958 | **1.867x** | 806.9 | 398.1 | **18.96** | 15.88 |
| `8x56x64` | `mpsg.hx1/hx0/ox0/o1 .ev` | 337.9 | 342.2 | 0.987x | 0.902–1.036 | **1.089x** | 205.5 | 252.8 | 7.32 | 5.41 |
| `8x28x128` | `mpsg.ox0/ox1/hx0/hx1 .ev` | 434.8 | 319.3 | **1.362x** | 0.926–1.542 | **1.307x** | 208.1 | 166.0 | **11.14** | 5.79 |
| `4x64x320` | `mpsg.ox0/o0/o1/hx1 .ev` | 3,186.8 | 1,872.2 | **1.702x** | 1.694–1.715 | **1.689x** | 3,075.7 | 1,775.8 | **17.01** | **16.13** |

*Notes: Candidate labels encode `MPSGraph` OIHW/HWIO x L1/L0 (`mpsg.o1/o0/h1/h0`), compiled `MPSGraphExecutable` (`mpsg.ox1/ox0/hx1/hx0`), and `MPSCNNConvolution` (`mpscnn`). On `1x56x64` and `8x56x64`, `MPSCNNConvolution` fails `bound=acc_f32` (`mpscnn=inf`) and is disqualified. On `1x14x256`, our pure GPU kernel beats Apple by `1.26x` (`44.4 us` vs `56.0 us`) and cold wall wins `1.233x`, while hot wall varies with launch pacing on 44 us dispatches.*

### 3.2 `gpu.conv2d.f32` (`3x3 s=1 p=1`, FP32 NHWC vs fastest passing `MPSGraph` / `MPSCNNConvolution`)

| Size (`NxHxC`) | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Base GPU (us) | Ours GPU (us) | Ours GPU effTF | Ours wall effTF |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `1x56x64` | `mpscnn.ev` | 121.5 | 128.3 | 0.948x | 0.932–0.961 | **1.002x** | 42.5 | 50.6 | 4.57 | 1.80 |
| `1x28x128` | `mpscnn.ev` | 125.1 | 126.2 | 0.992x | 0.551–1.098 | **1.395x** | 48.4 | 48.6 | 4.76 | 1.83 |
| `1x14x256` | `mpsg.hx1, mpscnn .ev` | 159.5 | 150.9 | **1.057x** | 0.901–1.368 | **1.270x** | 56.1 | 44.4 | 5.21 | 1.53 |
| `1x64x320` | `mpsg.h0/h1/o1, mpscnn .ev` | 936.2 | 549.3 | **1.704x** | 1.588–1.737 | **1.664x** | 822.2 | 455.7 | **16.57** | 13.75 |
| `8x56x64` | `mpscnn, mpsg.ox1/hx1/ox0 .ev` | 376.4 | 393.5 | 0.957x | 0.909–1.078 | **1.644x** | 220.2 | 281.7 | 6.57 | 4.70 |
| `4x64x320` | `mpsg.hx1/hx0/h1 .ev` | 3,377.2 | 1,992.8 | **1.695x** | 1.583–1.710 | **1.691x** | 3,250.8 | 1,865.4 | **16.19** | **15.15** |

### 3.3 `gpu.dwconv2d.f16` (`7x7 s=1 p=3 groups=C`, FP16 ConvNeXt Depthwise vs `MPSGraph`)

| Size (`NxHxC`) | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Base GPU (us) | Ours GPU (us) | GPU ratio | Ours GPU GB/s |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `1x56x96` | `mpsg.cgx0/cgx1 .ev` | 391.5 | 116.3 | **3.367x** | 2.506–5.802 | **2.107x** | 131.7 | 17.7 | **7.44x** | 68.6 |
| `1x28x192` | `mpsg.cgx1/cgx0 .ev` | 162.9 | 108.6 | **1.500x** | 1.193–1.951 | **1.929x** | 49.6 | 12.2 | **4.07x** | 50.9 |
| `1x14x384` | `mpsg.cgx1/cgx0 .ev` | 110.3 | 85.4 | **1.291x** | 0.966–1.767 | **1.511x** | 31.9 | 8.5 | **3.75x** | 39.8 |
| `1x7x768` | `mpsg.cgx0/cgx1 .ev` | 98.6 | 88.6 | **1.113x** | 0.931–1.264 | **1.450x** | 18.5 | 6.8 | **2.72x** | 33.2 |
| `8x56x96` | `mpsg.dwx1/dwx0/dw0 .ev` | 1,153.8 | 188.8 | **6.110x** | 6.083–6.208 | **5.593x** | 1,032.1 | 107.9 | **9.57x** | **89.4** |
| `8x28x192` | `mpsg.dw0/dwx1/cgx1/cgx0 .ev` | 527.1 | 146.7 | **3.593x** | 3.520–3.617 | **3.598x** | 385.5 | 64.6 | **5.97x** | **74.9** |

*Notes: `MPSCNNDepthWiseConvolutionDescriptor` failed strict `bound=acc_f32` (`mpscnn.dw=inf`) on all 6 shapes due to FP16 accumulation and was disqualified.*

### 3.4 `cpu.conv2d.f32` (`3x3 s=1 p=1`, FP32 NHWC vs pre-transposed NCHW `BNNS` / `im2col+cblas_sgemm`)

| Size (`NxHxC`) | Winning Apple base | Base (us) | Ours (us) | Hot ratio | Sweep range | Cold ratio | Base effTF | Ours effTF |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `1x56x64` | `bnns.chw.pure` | 128.0 | 75.1 | **1.704x** | 1.597–1.878 | **1.389x** | 1.81 | 3.08 |
| `1x28x128` | `bnns.chw.pure` | 117.0 | 54.1 | **2.164x** | 2.176–3.703 | **1.688x** | 1.98 | 4.28 |
| `1x14x256` | `bnns.chw.pure` | 131.9 | 60.0 | **2.199x** | 0.826–2.518 | **1.721x** | 1.75 | 3.86 |
| `1x64x320` | `bnns.chw.pure` | 2,507.3 | 1,028.1 | **2.439x** | 2.232–2.497 | **2.463x** | 3.01 | **7.34** |
| `4x56x64` | `bnns.chw.pure` | 443.3 | 283.3 | **1.565x** | 1.230–1.597 | **1.470x** | 2.09 | 3.26 |
| `4x28x128` | `bnns.chw.pure / e2e` | 401.2 | 190.3 | **2.109x** | 1.427–2.196 | **1.888x** | 2.31 | **4.86** |

### 3.5 `conv2d.hetero.f16` (Whole-Machine GPU + CPU SME2/NEON vs fastest passing Apple GPU baseline)

| Size (`NxHxC`) | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Base effTF | Ours wall effTF |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `4x64x320` | `mpsg.ox1/ox0/hx1 .ev` | 3,207.4 | 1,687.8 | **1.900x** | 1.807–1.950 | **1.841x** | 9.42 | **17.89** |
| `8x56x64` | `mpsg.h1/ox0/hx0 .ev` | 328.4 | 290.3 | **1.131x** | 0.962–1.238 | **1.615x** | 5.63 | 6.37 |
| `8x28x128` | `mpsg.ox1/ox0/hx0 .ev` | 607.6 | 416.3 | **1.459x** | 0.851–1.987 | **1.969x** | 3.04 | 4.44 |
| `8x14x256` | `mpsg.ox0/hx1/ox1, mpscnn .ev` | 629.8 | 388.7 | **1.620x** | 1.632–2.156 | **2.245x** | 2.94 | 4.76 |
| `4x32x640` | `mpsg.ox0/hx1/hx0 .ev` | 3,290.7 | 1,605.5 | **2.050x** | 1.976–2.088 | **2.030x** | 9.18 | **18.81** |
| `16x28x256` | `mpsg.hx0/h1/hx1/ox0 .ev` | 1,663.1 | 874.6 | **1.902x** | 1.708–2.026 | **1.951x** | 8.90 | **16.92** |

---

## 4. 20-shape general-convolution survey (`seed=87`)

To test generalization outside standard square `3x3` and `7x7` depthwise shapes, we evaluated 20 deterministic shapes (`seed=87`) spanning `1x1`, `3x3`, `5x5`, `7x7` ResNet stem, strided (`s=2`, asymmetric `sh=2, sw=1`), dilated (`d=2`), grouped (`g=4, 8`), asymmetric `3x5`, ragged prime channels (`19 -> 37`, `13 -> 29`), and `3x3`/`7x7` depthwise across FP16 and FP32 against Apple's faster of compiled `MPSGraphExecutable` `L1`/`L0` with symmetric `.ev` spin-wait:

| # | Shape (`NxHxWxCi->Co`) | Kernel | Dtype | Path | Ours GPU (us) | Apple GPU (us) | GPU Ratio | Ours EV (us) | Apple EV (us) | EV Ratio | `acc_f32` |
|--:|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `4x32x32x128->256` | `1x1 s1,1 d1 g1` | FP16 | `1x1` | 236.7 | 238.3 | **1.01x** | 332.3 | 338.2 | **1.02x** | PASS |
| 2 | `2x28x28x96->192` | `1x1 s1,1 d1 g1` | FP32 | `1x1` | 89.4 | 76.4 | 0.86x | 165.7 | 189.0 | **1.14x** | PASS |
| 3 | `2x48x64x128->128` | `3x3 s1,1 d1 g1` | FP16 | `WINO4` | 227.5 | 302.3 | **1.33x** | 280.7 | 456.4 | **1.63x** | PASS |
| 4 | `2x32x48x256->192` | `3x3 s1,1 d1 g1` | FP32 | `WINO4` | 261.4 | 493.9 | **1.89x** | 349.5 | 619.8 | **1.77x** | PASS |
| 5 | `4x16x20x192->256` | `3x3 s1,1 d1 g1` | FP16 | `WINO2` | 537.9 | 339.1 | 0.63x | 634.4 | 688.8 | **1.09x** | PASS |
| 6 | `1x40x30x320->320` | `3x3 s1,1 d1 g1` | FP16 | `WINO4` | 297.1 | 449.2 | **1.51x** | 413.1 | 625.2 | **1.51x** | PASS |
| 7 | `2x28x28x64->96` | `5x5 s1,1 d1 g1` | FP16 | `IGEMM` | 273.3 | 450.3 | **1.65x** | 324.1 | 535.5 | **1.65x** | PASS |
| 8 | `1x24x32x48->64` | `5x5 s1,1 d1 g1` | FP32 | `IGEMM` | 303.8 | 161.8 | 0.53x | 386.1 | 247.4 | 0.64x | PASS |
| 9 | `4x64x64x3->64` | `7x7 s2,2 d1 g1` | FP16 | `IGEMM` | 232.9 | 148.9 | 0.64x | 313.0 | 237.0 | 0.76x | PASS |
| 10 | `2x56x56x3->64` | `7x7 s2,2 d1 g1` | FP32 | `IGEMM` | 142.0 | 113.5 | 0.80x | 220.8 | 200.8 | 0.91x | PASS |
| 11 | `4x56x56x64->128` | `3x3 s2,2 d1 g1` | FP16 | `IGEMM` | 432.5 | 420.7 | 0.97x | 521.9 | 541.1 | **1.04x** | PASS |
| 12 | `2x32x40x96->128` | `3x3 s2,1 d1 g1` | FP32 | `IGEMM` | 174.9 | 300.0 | **1.72x** | 279.5 | 395.6 | **1.42x** | PASS |
| 13 | `2x32x32x128->128` | `3x3 s1,1 d2 g1` | FP16 | `IGEMM` | 247.7 | 715.5 | **2.89x** | 299.5 | 807.2 | **2.70x** | PASS |
| 14 | `1x28x28x64->96` | `3x3 s1,1 d2 g1` | FP32 | `IGEMM` | 80.6 | 150.5 | **1.87x** | 265.8 | 232.5 | 0.87x | PASS |
| 15 | `4x28x28x128->128` | `3x3 s1,1 d1 g4` | FP16 | `IGEMM` | 298.5 | 165.9 | 0.56x | 386.4 | 251.9 | 0.65x | PASS |
| 16 | `2x28x28x256->256` | `3x3 s1,1 d1 g8` | FP32 | `IGEMM` | 402.5 | 172.2 | 0.43x | 484.7 | 274.3 | 0.57x | PASS |
| 17 | `3x23x31x19->37` | `3x3 s1,1 d1 g1` | FP16 | `WINO2` | 137.4 | 54.4 | 0.40x | 225.6 | 137.4 | 0.61x | PASS |
| 18 | `2x19x25x13->29` | `3x5 s1,1 d1 g1` | FP32 | `IGEMM` | 110.4 | 208.5 | **1.89x** | 184.9 | 313.2 | **1.69x** | PASS |
| 19 | `8x28x28x192->192` | `3x3 s1,1 d1 g192` | FP16 | `DW` | 82.3 | 378.4 | **4.60x** | 183.1 | 492.2 | **2.69x** | PASS |
| 20 | `4x32x48x128->128` | `7x7 s1,1 d1 g128` | FP16 | `DW` | 175.9 | 440.2 | **2.50x** | 263.4 | 474.4 | **1.80x** | PASS |

All **20/20** shapes pass strict `bound=acc_f32` (`13/20` wall wins, **`1.18x` geometric mean**; `11/20` GPU wins, **`1.15x` geometric mean**). Remaining headroom is clearly identified: grouped `3x3` (`g=4, 8`) currently routes to `IGEMM` rather than grouped Winograd (`0.57–0.65x`), `Ci=3` ResNet stems (`7x7 s=2`) under-utilize `vec8` input loads (`0.76–0.91x`), and narrow-channel `3x3` (`Ci=19 -> 37`) spends extra transform traffic in `WINO2` (`0.61x`).

---

## 5. 30-second thermal holds (`4x64x320` FP16, `30.20 GFLOPS/call`)

Continuous 30-second holds measured with `IOReport` (`bm_clocks_begin`/`bm_clocks_end`) on `4x64x320` (`3x3 s=1 p=1`, FP16):

| Mode | Calls (30s) | Sustained (effTF) | Steady bins (effTF) | GPU clock | GPU power | CPU busy (`ECPU/PCPU/PCPU1`) |
|---|---:|---:|---|---:|---:|---|
| `gpu.conv2d.f16` (`BM_CONV2D_GPU`) | 15,816 | **15.92** (`99.5%` kept) | `15.99, 15.95, 15.91, 15.88, 15.89, 15.90` | `1,577.2 MHz` | `26.08 W` | `0.213 / 0.413 / 0.582` |
| `conv2d.hetero.f16` (`BM_CONV2D_HETERO`) | 15,371 | **16.42–17.24** steady (`15.47` incl. cold 0–5s) | `8.79*, 16.79, 16.64, 17.24, 16.95, 16.42` | `1,474.6 MHz` | `21.94 W` | `0.668 / 0.979 / 0.980` |

*During sustained whole-machine execution (`PCPU = 97.9%`, `PCPU1 = 98.0%`), shared SoC package power trims mean GPU clock modestly (`1,577 -> 1,475 MHz`, `26.1 -> 21.9 W`), yet concurrent SME2+GPU work holds **`16.42–17.24 effTF`** across seconds 5–30 (`+0.8–1.3 effTF` above standalone GPU). The initial `0–5s` bin (`8.79 effTF`) reflected brief cold-start / background CPU contention before periodic timestamp rebalancing snapped to the P15 steady split.*
