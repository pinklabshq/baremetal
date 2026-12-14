# Baremetal Image & Vision Processing (`img`)

`baremetal` provides a clean-room, Apple-compute-free image and vision processing engine targeting Apple Silicon unified memory across three execution tiers:

1. **Separable 2D Gaussian Blur & General Separable Conv2D (`gaussian`, `sep_conv2d`):** `U8` / `F16` / `F32`, `1` or `4` channels, `CLAMP` or `ZERO` border, radius `1..31`, arbitrary row strides (`stride_elems >= width * channels`).
2. **Edge-Preserving 2D Bilateral Filter (`bilateral`):** `U8` / `F32`, `1` or `4` channels, `CLAMP` or `ZERO` border, radius `1..15`, Euclidean RGB range distance with exact alpha preservation (`dst.a = src.a`) on `RGBA`.
3. **Anti-Aliased High-Quality Image Resize (`resize`):** `BILINEAR`, `BICUBIC` (Keys `a = -0.5`), and anti-aliased `LANCZOS3` (`a = 3`, support scaled by `max(1, src/dst)`), `U8` / `F16` / `F32`, `1` or `4` channels, half-pixel-center mapping `((double)d + 0.5) * (src / dst) - 0.5`.
4. **Fused 3x3 Sobel Gradient Magnitude (`sobel`):** `U8` / `F32`, `1` or `4` channels, `CLAMP` or `ZERO` border, per-channel `sqrt(Gx^2 + Gy^2)`.
5. **Exact 256-Bin Per-Channel Histogram & Fused Equalization (`histogram`, `equalize`):** `U8`, `1` or `4` channels, exact 0-error integer counts and exact 64-bit integer CDF lookup table (preserving alpha on `RGBA8`).

All public declarations live in [`include/baremetal/img.h`](../include/baremetal/img.h) as strict C11 (`-std=c11 -Wall -Wextra -Werror -pedantic`, zero Objective-C or Metal headers). Every floating-point accumulation uses strict `float32` arithmetic (`MTLMathModeSafe` on GPU, exact IEEE-754 `float32` NEON FMA on CPU). `libbaremetal.dylib` links zero Apple compute frameworks (`Accelerate`, `vImage`, `MPS`, `MPSGraph`, `vDSP`, `vForce`, `BLAS`, `LAPACK`, `BNNS`).

## Execution Engines & Architecture

Measured on Apple M4 Pro (`Mac16,7`, 10 P + 4 E cores, 20-core G16 Metal GPU, 24 GiB unified memory):

| Engine | Source | Modes / Entry Points | Key Architectural Techniques |
| --- | --- | --- | --- |
| 10-Core NEON CPU | `src/cpu_img.c` | `bm_cpu_img_*` | L1-resident column-strip vertical ring buffer (`tile_w` sized to 48 KiB L1D) fusing horizontal + vertical passes without full-image intermediate allocation; symmetric kernel folding; 4-slot mutex-protected scratch cache avoiding macOS `MALLOC_LARGE` `mmap`/`munmap` page-fault churn; persistent `bm_sme_pool` threads (`0` SME/SVE transitions); 256-entry `U8` range LUT for bilateral; 4x-replicated `uint64_t`-load per-thread histograms |
| 20-Core Metal GPU | `src/gpu_img.m` | `BM_IMG_GPU`, `bm_gpu_img_*_encode` | Runtime-compiled `MTLMathModeSafe` shaders cached per `MTLDevice`; single-pass streaming ring-buffer 2D convolution (`r <= 12`) with 2px/thread `16x16` symmetric folded `unpack_unorm4x8_to_half` / `pack_float_to_unorm4x8` on `U8` and `32x8`/`32x4` `float4` rings on `F32`/`F16`; `half4` TG halo + `exp2(fma(dr2, nsr_l2e, sp_l2e))` bilateral; TG-tiled 1-pass upsample & LUT-driven 2-pass resize; 1-private-4KB-bank-per-SIMDgroup 2-pass histogram; composable `*_encode` API with 4-byte-aligned byte offsets and per-slot `MTLSharedEvent` scratch pool (`0` completion blocks, `0` TSan races) |
| Whole-Machine (`HETERO`) | `src/gpu_img.m` | `BM_IMG_HETERO`, `BM_IMG_AUTO` | Zero-copy disjoint row-band execution (`[0, gpu_h)` on 20-core Metal GPU concurrently with `[gpu_h, H)` on 10-core NEON CPU) inside the same `MTLStorageModeShared` buffers; cacheline-aligned split row with online GPU/CPU throughput tracking and warm `MTLSharedEvent` spin-wait (`~45 us`); rejects `MTLStorageModePrivate` cleanly with `BM_ERR_ARG` across every active buffer slot |

## Kernel Micro-Benchmark Shootouts

### 1. Single-Pass Streaming Ring vs 2-Pass Separable Gaussian (4K & 8K)

On Apple G16, naive 2-pass separable convolution doubles DRAM traffic (reading and writing a full-frame intermediate). For `F32` (`16 B/px`), a single-pass streaming threadgroup ring buffer (`32x8` for `r <= 6`, `32x4` tight ring for `7 <= r <= 12`, `strip_h = 128`) keeps the entire intermediate inside threadgroup SRAM and cuts DRAM traffic in half (`1.15 ms` at `r=2`, `1.44 ms` at `r=5`, `2.76 ms` at `r=11` on 4K `RGBA32F`).

For `U8` (`RGBA8`), initial `float4` ring designs saturated Apple G16's 64 B/cycle/core threadgroup memory pipe (`16 B/px` × `32` threads = `8` cycles/TG load) and paid redundant `uchar4 -> float4` ALU unpacks. Moving to **2 pixels/thread (`16x16` TG, `W=32`, `strip_h=256`)** with **symmetric folded horizontal reuse**, **`unpack_unorm4x8_to_half`** + **`pack_float_to_unorm4x8`**, and a **`half4` TG ring with strict `float4` accumulation** delivered a **2.0x–2.2x** speedup while maintaining `<= 1` LSB accuracy:

| Resolution & Radius (`RGBA8`) | Initial `float4` Ring + `srow` | `simd_shuffle` Ring (`float4`) | `16x16` 2px Symmetric Folded (`half4` ring, `float4` acc) | Speedup vs Initial |
| --- | ---: | ---: | ---: | ---: |
| `1080x1920`, `r=5` | `0.683 ms` | `0.866 ms` | **`0.311 ms`** | **2.20x** |
| `2160x3840`, `r=5` | `1.032 ms` | `3.126 ms` | **`0.713 ms`** | **1.45x** |
| `2160x3840`, `r=11` | `2.338 ms` | `7.556 ms` | **`1.063 ms`** | **2.20x** |
| `4320x7680`, `r=5` | `3.809 ms` | `12.244 ms` | **`2.010 ms`** | **1.90x** |

### 2. GPU Histogram Bank Layout & Spatial-Coherence Contention

Uniform random noise hides spatial-coherence atomic collisions present in real images where neighboring pixels share similar RGB values. On Apple G16, assigning **one private 4 KiB bank per 32-thread SIMDgroup** (`bank = ((lid >> 5) & 3u) * 1024u`, `128` threads = 4 SIMDgroups, `16 KiB` TG, `ntg = 160`) preserves G16's intra-SIMDgroup hardware atomic coalescing while eliminating cross-SIMDgroup collisions:

| Image (`RGBA8` Natural Smooth + Edges) | Interleaved `lid & 1` (2x, 256 th) | Interleaved `lid & 3` (4x, 256 th) | Interleaved `lid & 7` (8x, 256 th) | **1 Private Bank / SIMDgroup (`(lid >> 5) & 3`, 128 th)** |
| --- | ---: | ---: | ---: | ---: |
| `2160x3840` (4K, `33.2 MB`) | `0.673 ms` | `0.338 ms` | `0.490 ms` | **`0.254 ms`** (**2.65x faster**) |
| `4320x7680` (8K, `132.7 MB`) | `0.770 ms` | `0.707 ms` | `1.132 ms` | **`0.599 ms`** (**221 GB/s pure GPU**) |

On uniform `splitmix64` 8K `RGBA8`, the 2-pass zero-blit zero-global-atomic GPU histogram reaches **`254.3 GB/s`** pure GPU (`0.522 ms`), and whole-machine `BM_IMG_HETERO` sustains **`231–249 GB/s`** on natural 8K and 48MP images (`> 1.0x` of the `229 GB/s` single-device CPU STREAM ceiling).

### 3. Edge-Preserving 2D Bilateral Filter Shootout (4K `RGBA8`)

A threadgroup-resident 256-entry range LUT caused ~10-way random TG bank conflicts (`6.3 ms` on 4K `r=4`). Staging the `U8` halo tile as bit-exact `half4` (`0..255` integer values are exact in FP16) inside a `16x16` TG and evaluating weights with `exp2(fma(dr2, neg_inv2sr_log2e, fma(dx^2 + dy^2, neg_inv2ss_log2e, 0)))` in `float32` cut runtime **2.65x** to `2.37–3.90 ms` on 4K `r=4` and `6.07–9.75 ms` on 4K `r=7` with `<= 1` LSB max error across 100% of pixels.

## Apple `vImage`, `MPSImage`, & `MPSGraph` Survey

All head-to-head benchmarks in `tools/bm/vs_img.m` give each side separate input and output buffers, pre-allocate `vImage` scratch via `kvImageGetTempBufferSize` (without `kvImageDoNotTile` so `vImage` uses all CPU cores), evaluate both zero-copy `MTLBuffer`-backed linear `MTLTexture`s and pre-uploaded `MTLStorageModePrivate` textures (zero copy tax inside timing), and test symmetric `MTLSharedEvent` `.ev` spin-wait alongside `waitUntilCompleted`:

- **`vImageScale_ARGBFFFF`:** `kvImageNoFlags` executes **Lanczos-3** (matching `MPSImageLanczosScale` and our `BM_IMG_INTERP_LANCZOS3`), whereas `kvImageHighQualityResampling` selects **Lanczos-5**.
- **`MPSImageGaussianBlur`:** As documented in Apple's `MPSImageConvolution.h`, `MPSImageGaussianBlur` is a fast ~10-bit approximate Gaussian; for analytically exact Gaussian convolution in MPS, `MPSImageConvolution` (`1 x (2r+1)` + `(2r+1) x 1`) is required. On `U8`, 2-pass `MPSImageConvolution` quantizes the horizontal intermediate to `RGBA8Unorm` (`4 B/px`, fitting 4K inside M4 Pro's 32 MiB SLC), whereas our 1-pass kernel accumulates strictly in `float32`. Both `MPSImageGaussianBlur` (linear & private) and 2-pass `MPSImageConvolution` are raced in `bm vs`.
- **`MPSImageLanczosScale`:** Defaults to `MPSImageEdgeModeZero`; setting `edgeMode = MPSImageEdgeModeClamp` aligns boundary handling with `vImageScale_ARGBFFFF` and our `BM_IMG_INTERP_LANCZOS3`.
- **`MPSImageSobel` & `vImageEqualization_ARGB8888`:** `MPSImageSobel` sets alpha to `1.0` while our Sobel computes per-channel gradient magnitude across all channels; `vImageEqualization_ARGB8888` equalizes all 4 bytes while our `equalize` preserves alpha unchanged on `RGBA8`.
- **`MPSGraph` Bilateral:** Materialized via padded `sliceTensor` accumulation (`L1`, `L0`, `exL1`, `exL0`, plus `.ev`). Runs at `66.8 ms` on 1080p `r=4` (`63.8x` slower than our GPU) and `295 ms` on 4K `r=4` (`75.7x` slower than our GPU), so 10-core NEON CPU (`17.6 ms` / `71.1 ms`) wins the base trial against `MPSGraph` and sets the tougher baseline (`16.9x–21.8x` slower than our GPU).

## Head-to-Head `bm vs` Results (`--reps 12 --sweeps 5 --cold`)

Every entry below verified **100% of output pixels or histogram bins** against an independent pure-double reference (`check=pass`), and all 12 fault-injection probes (`--corrupt ours` and `--corrupt base` across all 6 cases) exited with `rc = 1`.

| Case | Size | Winning Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `gpu.img.gaussian.u8` | `1080x1920x5` | `mps.c2p.ev` | 0.284 | 0.364 | **0.78x** *(1.97x vs `mps.g`)* | 0.69–0.82x | 0.401 | 0.544 | 0.74x |
| `gpu.img.gaussian.u8` | `2160x3840x5` | `mps.c2p.ev` | 0.697 | 0.721 | **0.97x** *(1.44x vs `mps.g`)* | 0.83–0.99x | 0.773 | 0.880 | 0.88x |
| `gpu.img.gaussian.u8` | `2160x3840x11` | `mps.c2p.ev` | 0.986 | 1.192 | **0.83x** *(1.08x vs `mps.g`)* | 0.82–0.83x | 1.000 | 1.204 | 0.83x |
| `gpu.img.gaussian.u8` | `4320x7680x5` | `mps.c2p.ev` | 2.428 | 2.371 | **1.02x** *(1.50x vs `mps.g`)* | 1.02–1.03x | 2.438 | 2.383 | **1.02x** |
| `gpu.img.bilateral.u8` | `1080x1920x4` | `cpu.neon10` *(mpsg 66.8ms)* | 17.648 | 1.046 | **16.87x** *(63.8x vs mpsg)* | 16.29–17.19x | 17.364 | 1.476 | **11.76x** |
| `gpu.img.bilateral.u8` | `2160x3840x4` | `cpu.neon10` *(mpsg 295ms)* | 71.114 | 3.898 | **18.24x** *(75.7x vs mpsg)* | 17.79–18.79x | 72.948 | 3.906 | **18.67x** |
| `gpu.img.bilateral.u8` | `2160x3840x7` | `cpu.neon10` | 212.811 | 9.748 | **21.83x** | 21.13–23.21x | 215.945 | 9.747 | **22.16x** |
| `gpu.img.bilateral.u8` | `4320x7680x4` | `cpu.neon10` | 303.086 | 15.308 | **19.80x** | 19.35–20.25x | 297.800 | 15.297 | **19.47x** |
| `gpu.img.resize.f32` | `2160x3840->1080x1920` | `mps.l3.lin.ev` | 1.537 | 1.347 | **1.14x** | 1.13–1.15x | 1.548 | 1.357 | **1.14x** |
| `gpu.img.resize.f32` | `1080x1920->2160x3840` | `mps.l3.priv.ev` | 1.282 | 1.169 | **1.10x** | 1.09–1.11x | 1.290 | 1.183 | **1.09x** |
| `gpu.img.resize.f32` | `4320x7680->2160x3840` | `mps.l3.lin.ev` | 5.908 | 5.289 | **1.12x** | 1.11–1.13x | 5.913 | 5.303 | **1.12x** |
| `gpu.img.resize.f32` | `2160x3840->1440x2560` | `mps.l3.lin.ev` | 1.834 | 1.670 | **1.10x** | 1.10–1.11x | 1.838 | 1.688 | **1.09x** |
| `cpu.img.gaussian.f32` | `512x512x5` | `vImage.sep` | 0.239 | 0.114 | **2.10x** | 2.03–2.18x | 0.237 | 0.131 | **1.81x** |
| `cpu.img.gaussian.f32` | `1080x1920x5` | `vImage.sep` | 1.690 | 0.797 | **2.12x** | 1.39–2.21x | 1.687 | 0.860 | **1.96x** |
| `cpu.img.gaussian.f32` | `2160x3840x5` | `vImage.sep` | 7.552 | 3.891 | **1.94x** | 1.93–1.96x | 7.560 | 3.893 | **1.94x** |
| `cpu.img.gaussian.f32` | `2160x3840x11` | `vImage.sep` | 10.519 | 7.388 | **1.42x** | 1.41–1.44x | 10.596 | 7.372 | **1.44x** |
| `img.hetero.histogram.u8` | `1080x1920` | `mps.h.priv.ev` | 0.119 | 0.121 | **0.98x** | 0.95–1.05x | 0.114 | 0.110 | **1.03x** |
| `img.hetero.histogram.u8` | `2160x3840` | `mps.h.priv.ev` | 0.482 | 0.478 | **1.01x** | 0.65–1.13x | 0.495 | 0.322 | **1.54x** |
| `img.hetero.histogram.u8` | `4320x7680` | `mps.h.priv.ev` | 0.706 | 0.601 | **1.18x** | 1.17–1.23x | 0.799 | 0.589 | **1.36x** |
| `img.hetero.histogram.u8` | `6000x8000` | `mps.h.priv.ev` | 0.982 | 0.813 | **1.21x** *(236 GB/s)* | 1.11–1.25x | 0.993 | 0.813 | **1.22x** |
| `img.hetero.gaussian.f32` | `2160x3840x5` | `mps.g.priv.ev` | 2.105 | 1.624 | **1.30x** | 1.27–1.33x | 2.114 | 1.616 | **1.31x** |
| `img.hetero.gaussian.f32` | `2160x3840x11` | `mps.c2p.ev` | 2.378 | 2.107 | **1.13x** | 1.08–1.16x | 2.388 | 2.114 | **1.13x** |
| `img.hetero.gaussian.f32` | `4320x7680x5` | `mps.g.priv.ev` | 8.262 | 6.481 | **1.28x** | 1.27–1.30x | 8.242 | 6.554 | **1.26x** |
| `img.hetero.gaussian.f32` | `4320x7680x11` | `mps.c2p.ev` | 9.354 | 8.268 | **1.13x** | 1.05–1.14x | 9.347 | 8.232 | **1.14x** |

## 20-Shape `seed=96` Randomized Survey

Across 20 randomly sampled shapes spanning odd/prime resolutions, extreme wide/tall aspect ratios, all 3 dtypes (`U8`, `F16`, `F32`), both channel counts (`1`, `4`), both border modes (`CLAMP`, `ZERO`), and radii `1..15`, **20/20** passed 100%-element cross-verification across CPU, GPU, and whole-machine `HETERO`:

| # | Op | Shape | Dtype | Ch | Param | Border | CPU (ms) | GPU (ms) | HET (ms) | GPU vs CPU | HET vs CPU | Status |
| ---: | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `sobel` | `504x2595` | U8 | 4 | - | CLAMP | 0.399 | 0.648 | 0.355 | `0.00e+00` | `0.00e+00` | PASS |
| 2 | `equalize` | `1979x519` | U8 | 1 | - | - | 0.120 | 0.858 | 0.478 | `0.00e+00` | `0.00e+00` | PASS |
| 3 | `bilateral` | `100x1310` | U8 | 1 | `r=4` | ZERO | 0.725 | 0.780 | 0.501 | `1.00e+00` | `0.00e+00` | PASS |
| 4 | `gaussian` | `1023x2368` | F32 | 1 | `r=1 s=0.33` | CLAMP | 0.092 | 0.982 | 0.377 | `1.19e-07` | `1.19e-07` | PASS |
| 5 | `sobel` | `663x2063` | F32 | 1 | - | CLAMP | 0.053 | 0.663 | 0.252 | `7.15e-07` | `4.77e-07` | PASS |
| 6 | `bilateral` | `691x798` | U8 | 1 | `r=1` | ZERO | 1.109 | 0.469 | 0.277 | `1.00e+00` | `1.00e+00` | PASS |
| 7 | `sobel` | `2096x413` | F32 | 1 | - | ZERO | 0.034 | 0.435 | 0.223 | `4.77e-07` | `4.77e-07` | PASS |
| 8 | `gaussian` | `830x571` | F16 | 1 | `r=11 s=3.67` | CLAMP | 0.097 | 1.145 | 0.384 | `4.88e-04` | `4.88e-04` | PASS |
| 9 | `resize` | `1452x722->317x267` | F16 | 1 | `LANC3` | - | 0.381 | 1.415 | 0.425 | `4.88e-04` | `4.88e-04` | PASS |
| 10 | `gaussian` | `1351x608` | F16 | 4 | `r=12 s=4.00` | ZERO | 0.941 | 1.355 | 0.684 | `0.00e+00` | `0.00e+00` | PASS |
| 11 | `equalize` | `293x2225` | U8 | 4 | - | - | 0.117 | 0.798 | 0.338 | `0.00e+00` | `0.00e+00` | PASS |
| 12 | `equalize` | `1972x498` | U8 | 1 | - | - | 0.105 | 0.852 | 0.446 | `0.00e+00` | `0.00e+00` | PASS |
| 13 | `bilateral` | `517x785` | U8 | 4 | `r=6` | CLAMP | 7.310 | 1.888 | 1.270 | `1.00e+00` | `1.00e+00` | PASS |
| 14 | `sobel` | `764x1943` | F32 | 1 | - | ZERO | 0.064 | 0.253 | 0.176 | `7.15e-07` | `4.77e-07` | PASS |
| 15 | `gaussian` | `387x1509` | F32 | 4 | `r=15 s=5.00` | CLAMP | 0.654 | 0.734 | 0.547 | `2.98e-07` | `2.98e-07` | PASS |
| 16 | `equalize` | `438x2448` | U8 | 1 | - | - | 0.115 | 0.392 | 0.315 | `0.00e+00` | `0.00e+00` | PASS |
| 17 | `sobel` | `1803x367` | F32 | 4 | - | CLAMP | 0.086 | 0.196 | 0.166 | `7.15e-07` | `7.15e-07` | PASS |
| 18 | `bilateral` | `505x722` | U8 | 1 | `r=4` | ZERO | 2.022 | 0.725 | 0.627 | `1.00e+00` | `1.00e+00` | PASS |
| 19 | `equalize` | `1009x2061` | U8 | 4 | - | - | 0.332 | 0.623 | 0.260 | `0.00e+00` | `0.00e+00` | PASS |
| 20 | `equalize` | `1155x1946` | U8 | 4 | - | - | 0.356 | 0.626 | 0.268 | `0.00e+00` | `0.00e+00` | PASS |

## 30-Second Sustained Thermal Holds

Each whole-machine workload ran continuously for 30 seconds after a 2-second warmup, reporting 5-second throughput buckets and end-to-end thermal drift:

| Workload | Calls (30s) | Median (ms) | Median GB/s | p95 (ms) | 5-Second Buckets (GB/s) | Drift |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `img.hetero.gaussian.f32` 4K (`2160x3840x5`) | 18,195 | 1.644 | **161.5** | 1.721 | `162.9, 162.5, 162.2, 160.4, 159.8, 158.1` | `-2.95%` |
| `img.hetero.gaussian.f32` 8K (`4320x7680x5`) | 4,448 | 6.687 | **158.8** | 7.020 | `158.6, 158.6, 154.9, 158.8, 158.5, 155.1` | `-2.21%` |
| `img.hetero.histogram.u8` 8K (`4320x7680`) | 51,587 | 0.574 | **231.0** | 0.658 | `229.9, 226.8, 227.0, 224.4, 231.6, 229.6` | `-0.09%` |
