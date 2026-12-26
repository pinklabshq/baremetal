# Baremetal Fused Transformer ML Ops (Metal GPU + CPU NEON)

Apple-compute-free elementwise and reduction operator library (`include/baremetal/mlops.h`, `src/cpu_mlops.c`, `src/gpu_mlops.m`) for Apple Silicon M4 Pro covering all six core non-GEMM Transformer operators across **FP32**, **IEEE-754 binary16 (FP16)**, and **bfloat16 (BF16)** with **strict float32 accumulation**:

1. **RMSNorm**: `y[r, j] = x[r, j] * rsqrt(mean_k(x[r, k]^2) + eps) * w[j]`
2. **Fused Residual + RMSNorm**: `res_out[r, j] = x[r, j] + residual[r, j]`, `norm_out[r, j] = RMSNorm(res_out[r, :], w, eps)` (eliminating an intermediate DRAM read and write pass)
3. **LayerNorm**: `y[r, j] = (x[r, j] - mean_r) * rsqrt(var_r + eps) * w[j] + b[j]` (two-pass centered variance in float32, optional `weight` and `bias`)
4. **Row-wise Softmax**: `y[r, j] = exp(x[r, j] - max_r) / sum_k(exp(x[r, k] - max_r))` (including full LLM vocabulary rows `D = 32,000..128,256`)
5. **RoPE & Fused Q+K RoPE**: Rotary Position Embeddings on `[B, H, S, D]` (and single-dispatch GQA-aware Q+K rotation over `[B, Hq, S, D]` + `[B, Hkv, S, D]`), supporting both half-split (`(x[j], x[j + D/2])`) and interleaved (`(x[2j], x[2j+1])`) layouts with `pos_offset`, `theta_base`, or precomputed float32 `cos`/`sin` tables
6. **Fused SwiGLU**: `out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]` (eliminating an intermediate SiLU buffer read and write)

`libbaremetal.dylib` links **zero** Apple compute frameworks (`Accelerate`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, and `BNNS` are completely absent from `otool -L`). Every Metal GPU operator exposes a non-blocking `bm_gpu_*_encode` entry point accepting a caller's `MTLCommandBuffer` and per-buffer byte offsets so an entire Transformer layer can chain into a single command buffer without intermediate host waits or allocations.

All measurements were collected on Apple M4 Pro (`Mac16,7`, 20-core G16 GPU, 10 performance cores across two 16 MiB L2 clusters, ~247–256 GB/s GPU / ~229–245 GB/s CPU memory bandwidth, macOS 27.2).

---

## 1. Apple baseline audit and kernel shootout on M4 Pro

### 1.1 Apple GPU (`MPSGraph` & `MPS`) baseline findings
Before tuning our kernels, we audited every official Apple formulation across both `MPSGraphOptimizationLevel1` and `MPSGraphOptimizationLevel0` plus native `MPS` kernels:

- **RMSNorm**: Native FP16 `MPSGraph` (`square -> mean -> add -> rsqrt -> mul -> mul`) at `Level1` routes `1x4096` to the Neural Engine (`gpu_ns = 0`, `max_err = 2.89e-3`, exceeding strict FP16 error). Casting to float32 inside `MPSGraph` keeps execution accurate (`max_err = 9.73e-4`) and ties or beats native FP16 on every GPU shape. Expressing RMSNorm via `MPSGraph normalizationWithTensor:meanTensor:0:varianceTensor:mean(x^2)` at `Level0` reached **`161.5 GB/s` (`415.6 us` GPU / `571.7 us` wall)** at `4096x4096`, beating the decomposed graph (`97.8 GB/s`, `838.8 us` wall) by `1.47x`, while the decomposed graph won at `4096x8192` (`907.1 us` vs `1265.8 us`). `bm vs gpu.rmsnorm.f16` therefore races all four formulations (`mpsgraph.L1`, `mpsgraph.L0`, `mpsgraph.norm.L1`, `mpsgraph.norm.L0`) on every shape.
- **Residual + RMSNorm**: Returning both `res_out` and `norm_out` from a single `MPSGraph` execution runs at `68.9 GB/s` on `512x4096` (`426.3 us` wall) and `1121.2 us` / `2336.4 us` wall on `4096x4096` / `4096x8192` because the graph cannot fuse the dual-output writeback with the reduction pass. `bm vs gpu.res_rmsnorm.f16` races all four L1/L0 decomposed and `normalizationWithTensor` graphs.
- **Softmax**: Native `MPSMatrixSoftMax` decisively beat `MPSGraph softMaxWithTensor` on `1024x4096` (`334.7 us` vs `456.8 us`), `4096x4096` (`403.7 us` / `280.5 us` GPU = `239.3 GB/s` vs `511.8 us`), and `64x32000` (`245.6 us` vs `349.8 us`). On `1x32000`, `MPSGraph L1` routed off-GPU (`127.8 us` wall vs `170.8 us`), while on `1x128256` all Apple paths stalled at `353–384 us` wall (`228–250 us` GPU = `2.2 GB/s`). `bm vs gpu.softmax.f16` races `mpsgraph.L1`, `mpsgraph.L0`, and `mps.softmax` (for even `D`).
- **RoPE**: Slicing `(x1, x2)` with precomputed `[1, S, D/2]` FP16 `cos`/`sin` tables (`x1*c - x2*s`, `x2*c + x1*s`, `concat`) beat the `rotate_half` formulation (`concat([-x2, x1])`) on every shape (`445.8 us` vs `489.2 us` on `32x512x128`; `873.9 us` vs `1050.7 us` on `32x4096x128`), reaching `100.2 GB/s` GPU on `32x4096x128`. `bm vs gpu.rope.f16` races both formulations at L1 and L0.
- **SwiGLU**: Native FP16 `MPSGraph` (`gate * sigmoid(gate) * up`) at `Level1` on `1x14336` routed to ANE and drifted to `max_err = 0.0292` (failing strict `2e-3` FP16 verification), whereas `Level0` and FP32-cast `L1`/`L0` passed cleanly (`max_err = 1.93e-3`), running `576.5 us` wall (`106.4 GB/s` GPU) on `512x14336` and `1680.9 us` wall on `4096x14336`. `bm vs gpu.swiglu.f16` races all four (`mpsgraph.f32.L1/L0` and `mpsgraph.f16.L1/L0`, disqualifying any failing candidate).

### 1.2 Apple CPU (`Accelerate` `vDSP` / `cblas` / `BNNS`) baseline findings
- **CPU RMSNorm (`FP32`)**: `vDSP_svesq` + `vDSP_vsmul` + `vDSP_vmul` hits `117.9 GB/s` (`0.4 us`) on L1-resident `1x4096` and plateaus at `51–55 GB/s` single-threaded across `32x4096..4096x4096` (`2.63 ms` at `4096x4096`). On giant single rows (`1x32000`, `1x128256`), replacing `vDSP_svesq` with `cblas_sdot(x, x)` wins (`2.1 us` vs `3.0 us`; `6.3 us` vs `12.8 us`) because `cblas_sdot` fans out internally. `bm vs cpu.rmsnorm.f32` races both `vDSP_svesq+vDSP` and `cblas_sdot+vDSP`.
- **CPU Softmax (`FP32`)**: `BNNSFilterCreateLayerActivation(BNNSActivationFunctionSoftmax)` + `BNNSFilterApplyBatch` beat `vDSP_maxv` + `vDSP_vsadd` + `vvexpf` + `vDSP_sve` + `vDSP_vsmul` on every shape (`1.6 vs 2.4 us` at `1x4096`, `12.8 vs 21.0 us` at `1x32000`, `47.9 vs 70.4 us` at `1x128256`, `7.11 vs 8.93 ms` at `4096x4096`), running at `18.6–21.4 GB/s` (`max_err = 2.28e-10`). `bm vs cpu.softmax.f32` races both `bnns.softmax` and `vDSP+vvexpf`.

### 1.3 M4 Pro Metal GPU kernel shootout
- **Indexed register arrays vs zero-spill `*_1vec` & L1-cached streaming**: On Apple G16, declaring an indexed per-thread register array (`vec<half, 8> reg[4]`) inside `rmsnorm` caused thread-local stack spilling and occupancy loss (`335.6 us` / `200.0 GB/s` at `4096x4096` for `TG=256`, `425.2 us` for `TG=512`, `440.9 us` for `TG=1024`), whereas a spill-free 2-pass L1-cached kernel (`rmsnorm_stream_512`) reached **`291.4 us` (`230.3 GB/s`)** on `4096x4096` and **`599.2 us` (`224.0 GB/s`)** on `4096x8192`. Keeping each thread to a single scalar `vec_t` (`*_1vec` when `nvec <= 1024`, zero array indexing, zero spills, one DRAM read and one DRAM write) combined with L1-cached streaming for `nvec > 1024` and `packed_*4` + tail kernels for ragged dimensions delivers peak bandwidth across both aligned and prime/odd shapes.
- **Online 2-pass vs 3-pass Softmax**: On huge vocabulary rows, online 2-pass `softmax_online` (`TG=1024`, `vec<half,8>`, `exp2(x * LOG2E_F)`) beat 3-pass on `1x32000` (`6.0 vs 6.6 us` GPU), `1x128256` (`14.4 vs 17.4 us` GPU), and `64x32000` (`19.1 vs 21.7 us` GPU = `428.3 GB/s` L2-boosted), while hitting **`255.2 GB/s`** (`263.0 us` GPU) on `4096x4096`.
- **SwiGLU**: Vectorized 16-byte `vec<half,8>` / `vec<bfloat,8>` / `float4` loads with float32 `g / (1.0f + exp2(-g * LOG2E_F)) * u` reached **`242.6–250.2 GB/s`** (`98.2%` of the 247 GB/s DRAM ceiling) on `2048x14336`–`4096x14336`.

---

## 2. Architecture and numerical contracts

- **Public C11 interface (`include/baremetal/mlops.h`)**:
  - Uses plain `void *` Metal handles so both C11 and Objective-C callers can include `<baremetal/baremetal.h>` directly.
  - Strict validation returns `BM_ERR_ARG` on NULL pointers, zero dimensions, odd `head_dim`, negative/non-finite `eps`, non-positive/non-finite `theta_base` when tables are NULL, half-provided `cos`/`sin` tables, invalid dtype/layout, excessive thread counts, overlapping `res_out`/`norm_out` ranges, misaligned offsets, undersized `MTLBuffer`s, and 64-bit byte-count overflows.
- **CPU NEON engine (`src/cpu_mlops.c`)**:
  - Pure ARM64 NEON (`float32x4_t`, hardware ARMv8.2 `vcvt_f32_f16`/`vcvt_f16_f32`, exact IEEE-754 ties-to-even `BF16` bitwise conversions) with 4-way unrolled accumulators and a vectorized `neon_expf4` (38-bit Cody-Waite `ln(2)` reduction + degree-6 Estrin polynomial + split-exponent subnormal scaling, verified `<= 3 ULP` across `[-87, +87]`).
  - Zero-overhead single-threaded fast path below `128 KiB` (memory ops) / `64 KiB` (`exp` ops) when `threads == 0`, fanning out across all 10 performance cores via `bm_pool_run` above threshold.
  - Single-row wide `FP32` Softmax (`1x32000`, `1x128256`) and wide `FP32` RMSNorm split the row into disjoint slices across all performance cores; Softmax evaluates `expf` once per element per slice against its local maximum and rescales by `exp(local_max - global_max) / global_sum` in pass 2 (safe for in-place `out == x`).
- **Metal GPU engine (`src/gpu_mlops.m`)**:
  - Caches 16 compiled compute pipelines per dtype (`FP32`, `FP16`, `BF16` with `MTLLanguageVersion3_1` and `MTLMathModeSafe`) under a mutex so concurrent callers and timed runs never trigger runtime compilation.
  - Threadgroup reductions isolate partial slots `sbuf[0..31]` from the broadcast slot `sbuf[32]` so consecutive reductions in LayerNorm and Softmax are completely race-free without extra barriers.
  - Zero SVE instructions outside streaming mode (`tests/check_streaming.sh`: `0` across `libbaremetal.dylib`, `bm`, and all test binaries) and `0` data races under ThreadSanitizer 6-caller concurrent stress.

---

## 3. Head-to-head `bm vs` benchmarks (`--reps 12 --sweeps 5 --cold`)

All 37 default shapes across all 7 cases passed strict double-precision verification (`0` failures; `0` NaN/Inf). Both Apple's winning GPU candidate (`.ev`) and our GPU path symmetrically trial `MTLSharedEvent` spin-wait alongside `waitUntilCompleted`, picking whichever is faster on each shape. GPU tables show both caller wall time (`base_w` / `ours_w`, pooled median across 5 sweeps) and pure Metal GPU timestamp (`base_g` / `ours_g`, median of hot sweeps; `0.0` indicates Apple's `MPSGraph L1` routed execution off-GPU). Effective `GB/s` uses exact ideal minimum traffic (`2*M*D+D` elements for RMSNorm, `4*M*D+D` for Residual+RMSNorm, `2*M*D` for Softmax, `2*H*S*D` + `cos/sin` for RoPE, `3*M*D` for SwiGLU).

With symmetric `MTLSharedEvent` spin-wait enabled on both sides, our GPU kernels win **27/27 shapes cold (`1.045x–2.292x`)** and **24/27 shapes hot (`1.033x–2.686x`)**. The only three sub-`1.0x` hot entries (`gpu.softmax.f16 1x32000`, `gpu.softmax.f16 32x4096`, `gpu.swiglu.f16 32x14336`) are sub-9 us GPU kernels that win on both cold wall time (`1.131x–1.247x`) and pure GPU timestamps (`1.059x–2.625x`), where sequential hot-loop submission shifts by ~8–17 us under macOS AGX DVFS pacing.

### 3.1 `gpu.rmsnorm.f16` (FP16 RMSNorm vs fastest Apple `MPSGraph L1/L0`)

| Size | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Base GPU (us) | Ours GPU (us) | Ours GPU GB/s | Ours wall GB/s |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `1x4096` | `mpsgraph.norm.L0/L1/L0.ev` | 95.3 | 90.3 | **1.056x** | 1.049–1.312 | 1.198x | 6.5 | 3.4 | 7.3 | 0.3 |
| `32x4096` | `mpsgraph.L0/norm.L0/L1.ev` | 94.9 | 81.3 | **1.168x** | 1.059–1.209 | 1.157x | 8.2 | 3.9 | 134.1 | 6.5 |
| `512x4096` | `mpsgraph.L0/norm.L0/L1.ev` | 169.9 | 162.0 | **1.049x** | 0.933–1.474 | 1.500x | 86.3 | 17.5 | 479.6 | 51.8 |
| `2048x4096` | `mpsgraph.norm.L0.ev` | 640.6 | 255.8 | **2.505x** | 2.337–2.568 | 1.624x | 236.8 | 107.7 | 311.0 | 131.0 |
| `4096x4096` | `mpsgraph.L0/norm.L0.ev` | 528.6 | 394.1 | **1.341x** | 1.035–1.605 | 1.532x | 403.9 | 255.9 | **258.6** | 167.9 |
| `4096x8192` | `mpsgraph.L0/L1.ev` | 848.5 | 646.5 | **1.312x** | 1.300–1.350 | 1.330x | 817.8 | 544.2 | **246.5** | 207.5 |

### 3.2 `gpu.res_rmsnorm.f16` (FP16 Fused Residual+RMSNorm vs fastest Apple `MPSGraph L1/L0`)

| Size | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Base GPU (us) | Ours GPU (us) | Ours GPU GB/s | Ours wall GB/s |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `1x4096` | `mpsgraph.L0/L1/norm.L0.ev` | 95.8 | 81.7 | **1.172x** | 0.998–1.391 | 1.233x | 7.7 | 3.8 | 9.8 | 0.5 |
| `32x4096` | `mpsgraph.norm.L0/L0/L1.ev` | 103.9 | 99.2 | **1.047x** | 0.886–1.431 | 1.307x | 9.9 | 4.8 | 222.1 | 10.6 |
| `512x4096` | `mpsgraph.L0/L1/norm.L0.ev` | 382.9 | 160.6 | **2.385x** | 2.117–2.865 | 1.858x | 141.8 | 29.2 | 571.2 | 103.9 |
| `2048x4096` | `mpsgraph.L0/norm.L0/L1.ev` | 683.5 | 368.7 | **1.854x** | 1.714–2.934 | 1.640x | 526.2 | 262.4 | **255.1** | 181.5 |
| `4096x4096` | `mpsgraph.L1/L0/norm.L0.ev` | 1087.5 | 640.0 | **1.699x** | 1.671–1.901 | 1.662x | 1032.5 | 539.1 | **248.1** | 209.0 |
| `4096x8192` | `mpsgraph.L0/L1.ev` | 2285.7 | 1223.8 | **1.868x** | 1.863–1.915 | 1.847x | 890.6* | 1123.2 | **238.4** | 218.8 |

*On `4096x8192`, `MPSCommandBuffer` splits `MPSGraph`'s internal passes across multiple sub-buffers (`2223 us` full span on sweeps 2–3 vs `885–891 us` final sub-buffer on sweeps 1, 4, 5), whereas total caller wall time is consistently `2277–2366 us` vs `1217–1235 us` for our single-kernel fused pass.*

### 3.3 `gpu.softmax.f16` (FP16 Row-wise Softmax vs fastest Apple `MPSMatrixSoftMax` / `MPSGraph`)

| Size | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Base GPU (us) | Ours GPU (us) | Ours GPU GB/s | Ours wall GB/s |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `1x32000` | `mpsgraph.L1/mps.softmax.ev` | 93.0 | 101.0 | 0.921x | 0.900–1.294 | **1.247x** | 15.7 | 6.0 | 21.2 | 1.3 |
| `1x128256` | `mps.softmax/mpsgraph.L1.ev` | 322.1 | 142.7 | **2.257x** | 1.934–2.316 | **2.292x** | 228.4 | 62.6 | 8.2 | 3.6 |
| `32x4096` | `mps.softmax.ev` | 78.9 | 92.4 | 0.854x | 0.818–1.048 | **1.131x** | 6.0 | 3.9 | 133.5 | 5.6 |
| `1024x4096` | `mps.softmax.ev` | 288.3 | 225.5 | **1.278x** | 1.275–1.318 | **1.260x** | 103.7 | 122.8 | 137.0 | 74.5 |
| `4096x4096` | `mps.softmax.ev` | 428.6 | 357.9 | **1.198x** | 0.905–1.228 | **1.220x** | 327.5 | 267.1 | **246.4** | 183.9 |
| `64x32000` | `mps.softmax.ev` | 202.8 | 173.2 | **1.171x** | 1.100–1.184 | **1.159x** | 101.9 | 73.4 | 111.4 | 47.2 |

### 3.4 `gpu.rope.f16` (FP16 Half-Split RoPE vs fastest Apple `MPSGraph L1/L0`)

| Size (`HxSxD`) | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Base GPU (us) | Ours GPU (us) | Ours GPU GB/s | Ours wall GB/s |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `32x1x128` | `mpsgraph.rot.L1.ev/L1` | 115.2 | 91.1 | **1.265x** | 1.208–1.589 | 1.664x | 0.0 (off-GPU) | 4.8 | 3.5 | 0.2 |
| `32x512x128` | `mpsgraph.rot.L1/L0.ev` | 446.7 | 216.8 | **2.060x** | 1.954–2.073 | 1.729x | 120.9 | 30.6 | 282.2 | 39.9 |
| `32x2048x128` | `mpsgraph.rot.L0/L0.ev` | 650.0 | 492.3 | **1.320x** | 1.077–2.401 | 1.947x | 370.3 | 107.5 | **319.0** | 69.7 |
| `32x4096x128` | `mpsgraph.L0/rot.L0/L1.ev` | 976.6 | 363.5 | **2.686x** | 2.280–2.757 | 2.051x | 860.9 | 258.5 | **270.8** | 192.6 |

### 3.5 `gpu.swiglu.f16` (FP16 Fused `SiLU(gate)*up` vs fastest passing `MPSGraph L1/L0`)

| Size | Winning Apple base | Base wall (us) | Ours wall (us) | Hot ratio | Sweep range | Cold ratio | Base GPU (us) | Ours GPU (us) | Ours GPU GB/s | Ours wall GB/s |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `1x14336` | `mpsgraph.f16.L0/f32.L1.ev` | 90.4 | 86.7 | **1.042x** | 0.970–1.466 | 1.122x | 5.2 | 4.8 | 17.1 | 0.9 |
| `32x14336` | `mpsgraph.f16.L0/f32.L1.ev` | 98.5 | 115.7 | 0.851x | 0.824–1.138 | **1.234x** | 9.0 | 8.5 | 325.2 | 23.8 |
| `512x14336` | `mpsgraph.f16.L0.ev` | 526.3 | 359.5 | **1.464x** | 1.432–1.489 | 1.320x | 146.0 | 139.9 | 314.9 | 122.5 |
| `2048x14336` | `mpsgraph.f32.L0/f16.L0.ev` | 833.9 | 807.0 | **1.033x** | 0.977–1.060 | 1.047x | 725.7 | 702.8 | **251.2** | 218.8 |
| `4096x14336` | `mpsgraph.f32.L1/f16.L0.ev` | 1632.7 | 1553.9 | **1.051x** | 1.042–1.059 | 1.045x | 1499.7 | 1450.7 | **243.0** | **226.9** |

Note: on `1x14336`, native `mpsgraph.f16.L1` was automatically disqualified (`inf` in trials) because its ANE path exceeded the FP16 accuracy tolerance (`max_err = 0.0292`).

### 3.6 `cpu.rmsnorm.f32` (Multi-threaded CPU NEON vs fastest Apple `Accelerate`)

| Size | Winning Apple base | Base (us) | Ours (us) | Hot ratio | Sweep range | Cold ratio | Ours GB/s |
|---|---|---:|---:|---:|---|---:|---:|
| `1x4096` | `vDSP_svesq+vDSP` | 0.46 | 0.46 | **0.988x** | 0.912–1.120 | **1.334x** | 105.9 |
| `32x4096` | `vDSP_svesq+vDSP` | 18.89 | 2.79 | **6.767x** | 6.281–6.920 | 1.294x | 381.4 |
| `512x4096` | `vDSP_svesq+vDSP` | 302.28 | 32.83 | **9.208x** | 8.874–9.314 | 5.380x | 511.5 |
| `2048x4096` | `vDSP_svesq+vDSP` | 1207.66 | 163.83 | **7.372x** | 7.228–7.540 | 5.688x | 409.7 |
| `4096x4096` | `vDSP_svesq+vDSP` | 2413.46 | 501.19 | **4.815x** | 4.803–4.821 | 4.479x | **267.8** |

### 3.7 `cpu.softmax.f32` (Multi-threaded CPU NEON vs fastest Apple `BNNS` / `vDSP+vvexpf`)

| Size | Winning Apple base | Base (us) | Ours (us) | Hot ratio | Sweep range | Cold ratio | Ours GB/s |
|---|---|---:|---:|---:|---|---:|---:|
| `1x32000` | `bnns.softmax` | 12.26 | 4.35 | **2.816x** | 2.791–2.852 | 0.731x | 58.8 |
| `1x128256` | `bnns.softmax` | 48.89 | 9.67 | **5.058x** | 4.893–5.137 | 1.774x | 106.2 |
| `32x4096` | `bnns.softmax` | 50.08 | 9.12 | **5.488x** | 5.463–5.519 | 1.802x | 114.9 |
| `1024x4096` | `bnns.softmax` | 1612.33 | 229.55 | **7.024x** | 6.992–7.077 | 6.242x | 146.2 |
| `4096x4096` | `bnns.softmax` | 6476.71 | 968.31 | **6.689x** | 6.678–6.730 | 6.515x | 138.6 |

Note on `cpu.softmax.f32 1x32000` cold (`0.731x` vs `2.816x` hot): after a `100 us` idle sleep, waking all performance-core pool threads costs ~11 us, which exceeds the `11.1 us` single-threaded BNNS time on a 128 KiB row. Above `1x32000` (and on every hot call), multi-core slicing wins decisively (`1.77x–7.02x`).

---

## 4. Multi-precision LayerNorm, Fused Q+K RoPE, and CPU SwiGLU

Standalone measurements comparing `FP16`, `BF16`, and `FP32` Metal GPU LayerNorm (`4096x4096`) and single-dispatch GQA Fused Q+K RoPE (`Hq=32, Hkv=8, S=2048, D=128`) against the fastest `MPSGraph` (`L1`/`L0`) formulation, plus CPU SwiGLU (`FP32`) against Apple `BNNS SiLU + vDSP_vmul` and `vDSP + vvexpf`:

### 4.1 GPU LayerNorm & Fused Q+K RoPE (`FP16` / `BF16` / `FP32`)

| Operator & Shape | Dtype | Ours wall (us) | Ours GPU (us) | Ours GPU GB/s | MPSGraph best wall (us) | MPSGraph GPU (us) | Wall ratio | GPU ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LayerNorm `4096x4096` | `FP16` | 417.9 | 266.2 | **252.2** | 807.0 (`L1`) | 528.0 | **1.93x** | **1.98x** |
| LayerNorm `4096x4096` | `BF16` | 425.8 | 268.0 | **250.5** | 784.7 (`L1`) | 532.1 | **1.84x** | **1.99x** |
| LayerNorm `4096x4096` | `FP32` | 785.3 | 567.8 | **236.4** | 1320.5 (`L0`) | 1081.0 | **1.68x** | **1.90x** |
| Fused Q+K RoPE `(32+8)x2048x128` | `FP16` | 295.1 | 142.6 | **301.4** | 576.8 (`L0`) | 395.0 | **1.95x** | **2.77x** |
| Fused Q+K RoPE `(32+8)x2048x128` | `BF16` | 286.4 | 141.9 | **302.9** | 604.1 (`L1`) | 388.6 | **2.11x** | **2.74x** |
| Fused Q+K RoPE `(32+8)x2048x128` | `FP32` | 491.8 | 327.7 | **259.1** | 1058.6 (`L0`) | 813.2 | **2.15x** | **2.48x** |

### 4.2 CPU SwiGLU (`FP32`) vs Apple `Accelerate`

| Size | Ours NEON (us) | Ours GB/s | `BNNS SiLU + vDSP_vmul` (us) | `vDSP + vvexpf` (us) | Ratio vs fastest Apple |
|---|---:|---:|---:|---:|---:|
| `1x14336` | 4.2 | 40.6 | 6.7 | 7.4 | **1.59x** |
| `32x14336` | 23.9 | 230.2 | 209.8 | 226.0 | **8.77x** |
| `512x14336` | 462.5 | 190.4 | 1134.1 | 4530.4 | **2.45x** |
| `2048x14336` | 1487.2 | **236.9** | 4354.1 | 19075.2 | **2.93x** |
| `4096x14336` | 3041.7 | **231.7** | 8704.1 | 38294.8 | **2.86x** |

---

## 5. CPU vs GPU crossover (`FP16`, `M = 1..4096`)

Comparing `bm_cpu_*` (10 P-cores, zero-overhead single-thread fast path for small `M`) against synchronized `bm_gpu_*_run` (`gpu_wall` includes `~110–130 us` Metal command-buffer commit/wait latency) and pure GPU kernel execution (`gpu_ts`, what a caller pays inside a fused `bm_gpu_*_encode` command buffer):

| Op | `M` | CPU (us) | CPU GB/s | GPU wall (us) | GPU ts (us) | GPU GB/s | Standalone winner | Fused-CB winner |
|---|---:|---:|---:|---:|---:|---:|---|---|
| RMSNorm `D=4096` | `1` | **0.62** | 39.7 | 137.42 | 12.25 | 2.0 | CPU (221x) | CPU |
| RMSNorm `D=4096` | `8` | **2.12** | 65.7 | 135.04 | 12.29 | 11.3 | CPU | CPU |
| RMSNorm `D=4096` | `32` | **4.24** | 125.6 | 118.38 | 14.13 | 37.7 | CPU | CPU |
| RMSNorm `D=4096` | `128` | **15.46** | 136.2 | 133.04 | 24.08 | 87.4 | CPU | CPU |
| RMSNorm `D=4096` | `512` | **57.42** | 146.2 | 175.50 | 59.13 | 142.0 | CPU | Tie |
| RMSNorm `D=4096` | `2048` | **123.33** | 272.1 | 337.79 | 165.08 | 203.3 | CPU | CPU (cache-warm) |
| RMSNorm `D=4096` | `4096` | **245.67** | 273.2 | 402.88 | 260.17 | 258.0 | CPU | Tie (`~258 GB/s`) |
| Softmax `D=4096` | `1` | **1.96** | 8.4 | 118.88 | 3.13 | 5.2 | CPU (61x) | CPU |
| Softmax `D=4096` | `8` | **3.42** | 38.3 | 128.38 | **3.37** | 38.8 | CPU | **GPU** |
| Softmax `D=4096` | `32` | **9.78** | 53.6 | 124.38 | **3.88** | 135.3 | CPU | **GPU** |
| Softmax `D=4096` | `128` | **30.67** | 68.4 | 107.71 | **6.71** | 312.6 | CPU | **GPU** |
| Softmax `D=4096` | `512` | **118.46** | 70.8 | 128.62 | **16.58** | 505.8 | CPU | **GPU** |
| Softmax `D=4096` | `2048` | 467.83 | 71.7 | **257.42** | **110.54** | 303.5 | **GPU** | **GPU** |
| Softmax `D=4096` | `4096` | 948.71 | 70.7 | **415.62** | **260.50** | 257.6 | **GPU** | **GPU** |
| SwiGLU `D=14336` | `1` | **2.06** | 41.8 | 134.54 | 3.67 | 23.5 | CPU (65x) | CPU |
| SwiGLU `D=14336` | `8` | **7.51** | 91.6 | 130.17 | **4.38** | 157.3 | CPU | **GPU** |
| SwiGLU `D=14336` | `32` | **26.37** | 104.4 | 127.92 | **8.25** | 333.6 | CPU | **GPU** |
| SwiGLU `D=14336` | `128` | **100.92** | 109.1 | 157.75 | **21.96** | 501.4 | CPU | **GPU** |
| SwiGLU `D=14336` | `512` | 397.54 | 110.8 | **280.38** | **138.04** | 319.0 | **GPU** | **GPU** |
| SwiGLU `D=14336` | `2048` | 1587.21 | 111.0 | **947.58** | **703.12** | 250.5 | **GPU** | **GPU** |
| SwiGLU `D=14336` | `4096` | 3170.12 | 111.1 | **1665.75** | **1450.04** | 243.0 | **GPU** | **GPU** |

**Takeaway**:
- For standalone synchronized calls (e.g., CPU-driven single-token decode `M = 1..32`), CPU NEON wins by `5x–220x` because it avoids Metal's `~70–130 us` host synchronization floor (`0.62 us` for `1x4096` RMSNorm, `1.96 us` for `1x4096` Softmax, `2.06 us` for `1x14336` SwiGLU).
- For standalone `FP16` Softmax (`D=4096`) and SwiGLU (`D=14336`), GPU beats CPU starting at `M = 512..2048` (and reaches `243–258 GB/s` DRAM bandwidth).
- Inside a fused GPU Transformer command buffer (`bm_gpu_*_encode`, zero host sync between layers), GPU beats CPU starting at `M >= 8` for Softmax and SwiGLU while keeping all activations resident on the GPU without cache-line transfers.

---

## 6. 24-shape seeded random survey (`random.Random(68)`)

Deterministic 24-shape survey mixing standard LLM shapes and forced-odd ragged dimensions (`--reps 10` per shape, symmetric `MTLSharedEvent` spin-wait on both GPU sides, zero re-rolls, every shape verified against double-precision reference):

| Case | Size | Winning Apple base | Base (us) | Ours (us) | Ours GB/s | Ratio | Check |
|---|---|---|---:|---:|---:|---:|---|
| `gpu.rmsnorm.f16` | `2048x8192` | `mpsgraph.L0.ev` | 533.6 | 357.0 | 188.0 | **1.494x** | pass |
| `gpu.rmsnorm.f16` | `2068x1423` | `mpsgraph.norm.L1.ev` | 345.1 | 266.9 | 44.2 | **1.293x** | pass |
| `gpu.rmsnorm.f16` | `3072x6144` | `mpsgraph.L0.ev` | 510.0 | 387.1 | 195.1 | **1.317x** | pass |
| `gpu.rmsnorm.f16` | `1013x4051` | `mpsgraph.norm.L1.ev` | 408.5 | 233.4 | 70.3 | **1.750x** | pass |
| `gpu.res_rmsnorm.f16` | `2048x4096` | `mpsgraph.L0.ev` | 631.4 | 362.7 | 185.0 | **1.741x** | pass |
| `gpu.res_rmsnorm.f16` | `1366x4103` | `mpsgraph.L0.ev` | 692.1 | 301.6 | 148.6 | **2.295x** | pass |
| `gpu.res_rmsnorm.f16` | `3072x4096` | `mpsgraph.L0.ev` | 841.9 | 507.5 | 198.3 | **1.659x** | pass |
| `gpu.res_rmsnorm.f16` | `699x5049` | `mpsgraph.norm.L1` | 332.3 | 157.5 | 179.3 | **2.109x** | pass |
| `gpu.softmax.f16` | `1x2048` | `mps.softmax.ev` | 91.4 | 81.6 | 0.1 | **1.121x** | pass |
| `gpu.softmax.f16` | `2252x12531` | `mpsgraph.L0.ev` | 773.0 | 564.1 | 200.1 | **1.370x** | pass |
| `gpu.softmax.f16` | `1024x2048` | `mps.softmax.ev` | 208.1 | 174.5 | 48.1 | **1.193x** | pass |
| `gpu.softmax.f16` | `1419x1421` | `mpsgraph.L0.ev` | 302.9 | 222.9 | 36.2 | **1.359x** | pass |
| `gpu.rope.f16` | `8x3072x64` | `mpsgraph.rot.L1.ev` | 388.0 | 177.8 | 39.8 | **2.182x** | pass |
| `gpu.rope.f16` | `12x1628x64` | `mpsgraph.rot.L0.ev` | 334.9 | 165.9 | 32.7 | **2.019x** | pass |
| `gpu.rope.f16` | `8x3072x96` | `mpsgraph.L0.ev` | 459.6 | 217.6 | 48.8 | **2.112x** | pass |
| `gpu.rope.f16` | `20x1130x96` | `mpsgraph.L0.ev` | 442.8 | 217.2 | 41.9 | **2.039x** | pass |
| `gpu.swiglu.f16` | `3072x8192` | `mpsgraph.f16.L1.ev` | 764.0 | 712.7 | 211.8 | **1.072x** | pass |
| `gpu.swiglu.f16` | `2308x2457` | `mpsgraph.f16.L1.ev` | 448.8 | 306.4 | 111.1 | **1.465x** | pass |
| `gpu.swiglu.f16` | `3072x8192` | `mpsgraph.f16.L0.ev` | 749.6 | 701.0 | 215.5 | **1.069x** | pass |
| `gpu.swiglu.f16` | `2441x11335` | `mpsgraph.f16.L1.ev` | 974.9 | 769.4 | 215.7 | **1.267x** | pass |
| `cpu.rmsnorm.f32` | `1536x2048` | `vDSP_svesq+vDSP` | 458.7 | 48.8 | 515.5 | **9.394x** | pass |
| `cpu.rmsnorm.f32` | `523x561` | `vDSP_svesq+vDSP` | 50.8 | 5.4 | 437.2 | **9.448x** | pass |
| `cpu.softmax.f32` | `1536x8192` | `bnns.softmax` | 5151.5 | 728.9 | 138.1 | **7.068x** | pass |
| `cpu.softmax.f32` | `1190x1169` | `bnns.softmax` | 552.7 | 80.6 | 138.1 | **6.857x** | pass |

**Summary**: **24/24 pass**, **24/24 wins (`100%`)**, **geomean `2.040x`**, **median `1.700x`**, **min `1.069x`**, **max `9.448x`**.

---

## 7. Reproducing

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j "$(sysctl -n hw.ncpu)"
ctest --test-dir build -R '^(test_mlops|mlops_hw|sme_streaming_only)$' --output-on-failure
./build/bm vs gpu.rmsnorm.f16 gpu.res_rmsnorm.f16 gpu.softmax.f16 \
  gpu.rope.f16 gpu.swiglu.f16 cpu.rmsnorm.f32 cpu.softmax.f32 \
  --reps 12 --sweeps 5 --cold
```
