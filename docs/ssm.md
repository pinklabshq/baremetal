# Baremetal Mamba-2 / State-Space Model (`bm_cpu_ssm_*` and `bm_gpu_ssm_*`)

Whole-machine Mamba-2 / Structured State-Space Duality (`SSD`, Dao & Gu 2024) prefill, fused recurrent decode (`step`), and causal short depthwise `Conv1d + SiLU` across multi-threaded ARM64 NEON + dual-SME2 CPU, Metal GPU, and zero-copy unified-memory concurrent GPU + CPU execution (`BM_SSM_HETERO`), in `FP32` (`BM_SSM_F32`) and `FP16` (`BM_SSM_F16`), with **strict `float32` accumulation (`bound=acc_f32`)**, **`MTLMathModeSafe`**, and **zero Apple compute frameworks linked into `libbaremetal.dylib`**:

- **`bm_cpu_ssm_*` (`src/cpu_ssm.c`)**: combines a decoupled two-pass contiguous-`t` dual-SME2 `FMOPA` + NEON chunked SSD engine (`<= 1.64 TFLOPS` FP32 end-to-end with `36%` lower CPU time than Accelerate `cblas_sgemm` on `1x4096x64x64`), a 10-core NEON streaming recurrent `step`, and a tiled causal `Conv1d + SiLU` implementation. All SME2 streaming kernels reside inside `__arm_locally_streaming` functions (`0` SVE instructions outside streaming mode).
- **`bm_gpu_ssm_*` (`src/gpu_ssm.m`)**: compiles `MTLMathModeSafe` Metal pipelines using explicit named-scalar `simdgroup_matrix` accumulators (zero indexed `acc[][]` arrays, zero register spills) into a per-device cached `MTLLibrary`:
  - **Chunked SSD prefill**: 4-stage factorized zero-`exp` / segsum-guarded pipeline (`Q = 64` or `128`) sustaining **`3.54–3.95 TFLOPS`** FP16 (`2.04x–2.77x` faster than G-shared 6D-broadcast `MPSGraph`) and **`3.25–3.60 TFLOPS`** FP32 (`2.18x–2.67x` faster than `MPSGraph`).
  - **Fused recurrent decode `step`**: single-pass Metal kernel reading and writing `state[B, H, P, N]` exactly once, hitting **`210.3–231.1 GB/s`** wall bandwidth (`2.29x–3.85x` on default sizes, up to `5.36x` in the 20-shape survey) against `MPSGraph`.
  - **Fused causal `Conv1d + SiLU`**: single-pass kernel updating `y` and `conv_state_out` in one sweep at **`194.2 GB/s`** wall (`2.89x–3.16x` faster than `MPSGraph` NHWC `Conv1d + SiLU`).
  - **Whole-machine `BM_SSM_HETERO`**: splits independent `(batch * nheads)` slices across the 20-core G16 GPU and dual-SME2 CPU over zero-copy `MTLStorageModeShared` buffers with **zero cross-device merge**, reaching **`4.88 TFLOPS`** in `bm vs` and **`5.49 TFLOPS`** peak / **`5.03 TFLOPS`** 30-second mean (`99.2%` retention vs first 5 seconds).
  - **Race-free composable `encode`**: `bm_gpu_ssm_*_encode` recycles temporary buffers via a per-slot `MTLSharedEvent` scratch pool (`[cb encodeSignalEvent:sc.doneEvent value:next_sig]`) with zero `[cb addCompletedHandler:...]` blocks (`0` TSan races across 4 concurrent callers).

All measurements below were collected on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, dual SME2, 20-core G16 GPU, 24 GiB unified memory, macOS 27.2 / build `26B123`).

---

## Hardware ceilings and platform realities

| Resource | Apple M4 Pro (`Mac16,7`) measurement | Architectural impact on Mamba-2 SSM |
| --- | --- | --- |
| Unified DRAM bandwidth | `273 GB/s` nominal (`~229 GB/s` CPU STREAM, `~231 GB/s` GPU `step` wall) | Recurrent decode (`seq_len = 1`) moves `2 * 4 * B * H * P * N` state bytes per token (`67–134 MiB` at `B = 16..32`). Updating `state` once in registers beats unfused graph dispatches by `2.3x–5.4x`. |
| Dual SME2 engines | `~1.98 TFLOPS` per engine (`~3.97 TFLOPS` combined continuous `FMOPA` FP32) | All `2,048` head-chunks of `1x4096x64x64` (`13.96 GFLOP`) take only `7.74 ms` on 1 SME2 engine (`3.87 ms` across 2). Keeping SME2 work on `<= 8` P-cores via dynamic atomic claiming balances both clusters while leaving 2 P-cores free for macOS and Metal drivers. |
| P-cluster L1D / L2 caches | `128 KiB` 8-way L1D (`16 KiB/way`), `16 KiB` VM pages, `16 MiB` L2 per 5-core P-cluster | For `[B, L, H, P] = [1, 4096, 64, 64]` FP32, consecutive timesteps of a single head are spaced by `64 * 64 * 4 B = 16 KiB` (exact L1D way and VM page size). Streaming `X`, `Z`, and `Y` in contiguous `t`-order cuts 1-core `X` gather from `6.24 ms` to `1.06 ms` (`5.9x`) and `Y` epilogue from `13.37 ms` to `9.51 ms`, while odd `+32`-float (`+128 B`) head strides eliminate L1D Set-0 conflicts. |
| 20-core G16 Metal GPU | `32 KiB` threadgroup memory (32 banks), `<= 64` regs/thread full occupancy | Keeping `CB^T` (`Q x Q`) in threadgroup memory and accumulating `Y_diag` + `Y_off` with explicit named-scalar `simdgroup_matrix` tiles (`MTLMathModeSafe`) avoids `O(L^2)` DRAM traffic and stack spills. |
| Unified memory (`MTLStorageModeShared`) | Zero-copy coherence between G16 GPU and dual-SME2 CPU | Independent `(b, h)` heads partition cleanly across GPU `[0, split)` and CPU `[split, B*H)` with zero buffer copies and zero post-merge pass, calibrated from `GPUStartTime`/`GPUEndTime`. |

---

## Public C11 API and exactness contracts (`include/baremetal/ssm.h`)

### Supported types, descriptors, and mathematical contracts

- **Data types (`bm_ssm_dtype`)**: `BM_SSM_F32 = 0` (`float`), `BM_SSM_F16 = 1` (IEEE binary16 stored as `uint16_t` / `half`). State tensors (`state_in`, `state_out`), `dt`, `a`, `d`, `dt_bias`, and all internal dot products and recurrences are strictly **`float32` (`bound=acc_f32`)**.
- **Execution modes (`bm_ssm_mode`)**: `BM_SSM_AUTO`, `BM_SSM_GPU`, `BM_SSM_CPU`, `BM_SSM_HETERO`.
- **Flags**:
  - `BM_SSM_DT_SOFTPLUS` (`1u << 0`): fuses `dt_bias` and numerically stable $\operatorname{softplus}(v) = (v > 20 ? v : \log(1 + e^v))$ with optional clamp `[dt_min, dt_max]` when `dt_max > dt_min`.
  - `BM_SSM_CONV_SILU` (`1u << 1`): fuses SiLU activation $v / (1 + e^{-v})$ directly into causal depthwise `Conv1d`.
- **Exact SSD recurrence** (for $b \in [0, B)$, $h \in [0, H)$, group $g = h / (H/G)$, $p \in [0, P)$, $n \in [0, N)$, $t \in [0, L)$):
  $$dA_t = \Delta_t A_h, \qquad H_t[p, n] = e^{dA_t} H_{t-1}[p, n] + (\Delta_t x_{b,t,h,p}) B_{b,t,g,n},$$
  $$y_{b,t,h,p} = \left(\sum_{n=0}^{N-1} C_{b,t,g,n} H_t[p, n] + D_h x_{b,t,h,p}\right) \cdot \operatorname{SiLU}(z_{b,t,h,p})$$
  (with $D_h$ omitted when `d == NULL` and $\operatorname{SiLU}(z)$ omitted when `z == NULL`). Supports arbitrary `L >= 1` (odd, prime, `< Q`, and `L = 1`), `headdim` and `dstate` in `1..256`, grouped `B, C` (`ngroups` $G \mid H$), optional `state_in` (`NULL` = zeros), and optional `state_out` (in-place `state_out == state_in` allowed; partial overlap rejected with `BM_ERR_ARG`).

### Factorized zero-`exp` algebra and overflow-safe segsum guard

Within chunk $c$ of length $Q_c \le Q$ with cumulative log-decay $a_i = \sum_{u=0}^{i} dA_{cQ+u}$:
- **Fast factorized path** (used when $|a_i| \le 20$, $dA_i \ge -16$, and $|x| \le 10^{18}$): scales $\hat{x}_j = \Delta_j e^{-a_j} x_j$ so the causal lower-triangular weight matrix factors as $L_{ij} = e^{a_i} e^{-a_j}$. Each chunk computes:
  1. $CB_g = \operatorname{tril}(C_g B_g^T)$ **once per group** $g$ (shared across all $H / G$ heads),
  2. $Y^{\text{unsc}} = C_g H_{\text{prev}}^T + CB_g \hat{X}$ fused in registers / ZA,
  3. $H_{\text{next}} = e^{a_{Q_c-1}} (H_{\text{prev}} + \hat{X}^T B_g)$,
  4. $y_i = (e^{a_i} Y^{\text{unsc}}_i + D_h x_i) \cdot \operatorname{SiLU}(z_i)$.
- **Exact segsum fallback**: whenever any chunk exhibits large negative decay ($a_i < -20$ or $dA_i < -16$, e.g. $dA = -100$) or extreme input magnitude ($|x| > 10^{18}$), the engine automatically switches that chunk to the explicit non-positive segment-sum exponent $M_{ij} = CB_{ij} \exp\left(\sum_{u=j+1}^{i} dA_u\right)$ (clamped at $-104$ so $\exp(\cdot) \in [0, 1]$ with zero `Inf`/`NaN`).

### Buffer rules, offsets, and thread safety

- `bm_gpu_ssm_create` honors `(NULL, q)`, `(dev, NULL)`, and `(NULL, NULL)` and rejects `q.device != dev` with `BM_ERR_ARG`.
- `bm_gpu_ssm_*_encode` accepts arbitrary 4-byte-aligned byte offsets on `MTLStorageModeShared` and `MTLStorageModePrivate` buffers, validates buffer lengths, and allows chaining `conv1d_encode -> ssd_encode -> step_encode` inside a single `MTLCommandBuffer`.
- `bm_gpu_ssm_ssd`, `bm_gpu_ssm_step`, `bm_gpu_ssm_conv1d`, and `bm_gpu_ssm_conv1d_step` reject `MTLStorageModePrivate` buffers with `BM_ERR_ARG` on `BM_SSM_CPU` and `BM_SSM_HETERO` across every active buffer slot, accept private buffers on `BM_SSM_GPU`, and route private buffers to GPU on `BM_SSM_AUTO`.
- All CPU and GPU entry points are thread-safe (`pthread_mutex_t` + per-slot `MTLSharedEvent` scratch pool, verified with `0` races under TSan).

---

## Architecture and microbenchmark shootouts

### Metal GPU engine (`src/gpu_ssm.m`)

1. **Chunk size (`Q = 64` vs `Q = 128`)**: on `1x4096x64x64` FP16 (`N = 128, G = 8`), `Q = 128` amortizes inter-chunk state passes (`32` chunks vs `64`) and keeps `simdgroup_matrix` `K = 128` tiles dense, reducing both our GPU SSD (`~3.53 ms` at `Q = 128`) and Apple `MPSGraph` (`g64 = 9.7 ms` vs `g128 = 8.0 ms`). For short sequences (`L <= 64`) or `P = 32` small-sequence shapes (`1x1024x64x32`), `Q = 64` minimizes padding waste.
2. **Explicit named-scalar `simdgroup_matrix` + `MTLMathModeSafe`**: every MMA stage (`CB`, `dH`, `Y_off + Y_diag`) uses explicit scalar `simdgroup_float8x8` variables (`c00..c33`) rather than indexed arrays so the Metal compiler never spills accumulators to thread-local memory.
3. **Recurrent `step` & causal `Conv1d + SiLU`**:
   - `ssm_step` maps one 128-thread threadgroup (4 simdgroups) per `(b, h)` head, caches `B[n]` and `C[n]` once in threadgroup memory, and streams `float4` state rows in a single read-modify-write pass (`210.3 GB/s` wall on `32x64x64x128`, `230.2–231.1 GB/s` on `24x64x64x64` and `16x48x128x64`).
   - `ssm_conv1d` caches `[d_conv]` weights per channel in registers and streams `half4`/`float4` channel tiles across `L`, writing `conv_state_out` in the same pass (`194.2 GB/s` wall on `4x2048x4096x4`).

### CPU dual-SME2 + NEON engine (`src/cpu_ssm.c`)

Direct single-core and multi-core profiling on `1x4096x64x64` FP32 drove four concrete architectural changes:

| Experiment / Axis | Variant A | Variant B (Chosen) | Measured delta on M4 Pro |
| --- | --- | --- | --- |
| `X` gather access order (`1x4096x64x64`, 1 core) | Head-outer, `q`-inner (`16 KiB` stride -> Set-0 + page-TLB thrash) | Contiguous `t`-outer, `hh`-inner (`100%` sequential cache lines) | `6.24 ms` -> **`1.06 ms`** (`5.9x` faster) |
| `Y` epilogue + SiLU (`1x4096x64x64`, 1 core) | Head-outer `16 KiB`-strided 2-div `SiLU` | Contiguous `t`-outer 2x-unrolled Newton-Raphson `vrecpeq_f32` `SiLU` | `13.37 ms` -> **`< 9.5 ms`** (`> 1.4x` faster, `0` `fdiv`s) |
| Cross-chunk synchronization (`BM_SSM_HETERO` `2x3072x48x128`) | 10-thread in-kernel spin-barrier (`64` barriers) | Zero-barrier decoupled 2-pass host-joined work-stealing (`<= 8` P-cores) | Eliminated preemption convoy: `101.5 ms` -> **`6.1–9.5 ms`** (`11x–16x` faster) |
| Scratch layout & allocation | Per-call `posix_memalign`/`free` + `32 KiB` power-of-two head stride | 4-slot mutex-guarded reusable pool + `+32`-float (`+128 B`) odd head strides | Zero `mmap`/page-fault tax + zero L1D Set-0 conflict misses |

Thread-scaling sweep (`T = 1..14`, `src/cpu_ssm.c` decoupled 2-pass engine with `d + z` SiLU gate):

| Shape (`BxLxHxP`) | `T1` | `T2` | `T4` | `T6` | `T8` (Default) | `T10` | `T14` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1x512x32x64` | `1.738 ms` | `1.128 ms` | `0.850 ms` | `0.598 ms` | `0.504 ms` | `0.449 ms` | `0.545 ms` |
| `1x2048x64x64` | `12.737 ms` | `7.567 ms` | `4.937 ms` | `4.058 ms` | **`3.563 ms`** | `4.594 ms` | `4.317 ms` |
| `1x4096x64x64` | `25.736 ms` | `15.573 ms` | `9.982 ms` | **`8.138 ms`** | `8.516 ms` | `9.201 ms` | `9.378 ms` |
| `2x2048x64x64` | `25.599 ms` | `15.928 ms` | `10.264 ms` | `8.732 ms` | **`8.563 ms`** | `8.817 ms` | `8.226 ms` |

Running `8` P-cores (`4` per P-cluster) avoids E-core wakeup stalls at `Pass A` joins and leaves 2 P-cores free for macOS and Metal drivers during `BM_SSM_HETERO`, delivering `36%` lower total CPU time than Accelerate's 14-core GCD dispatch (`75.7 ms` vs `117.3 ms` on `1x4096x64x64`).

---

## Apple baseline audit

Every `bm vs` case gives Apple its strongest exact public implementation on M4 Pro, checks 100% of `y` and `state_out` elements against a parallel NEON `float64x2_t` pure-double sequential recurrence reference (`bound=acc_f32`), and trials symmetric `MTLSharedEvent` (`.ev`) spin-waiting on the winning GPU baseline:

1. **G-shared 6D-broadcast `MPSGraph` chunked SSD (`g64` and `g128`, `L1/L0/e1/e0 + .ev`)**: uses the exact same chunked SSD algorithm (`C @ B^T` shared per group `G` and broadcast across `[B, G, H/G, NC, Q, Q]`, `matrixMultiplicationWithPrimaryTensor:` in float32, inter-chunk state scan, and fused skip + SiLU epilogue), racing both `Q = 64` and `Q = 128` across `MPSGraphOptimizationLevel1`, `Level0`, and compiled `MPSGraphExecutable` (`exL1`, `exL0`) with explicit `feedTensors`/`targetTensors` mapping. Every non-multiple `L` is zero-padded cleanly outside timing.
2. **Fused `MPSGraph` recurrent `step` and NHWC `Conv1d + SiLU` (`L1/L0/exL1/exL0 + .ev`)**: encodes the full recurrence / causal depthwise convolution + `conv_state_out` slice inside one `MPSCommandBuffer`.
3. **Accelerate `cblas_sgemm` + 10-core/GCD NEON chunked SSD (`cblas.q64`, `cblas.q128`)**: races both `Q = 64` and `Q = 128` using the identical factorized zero-`exp` algorithm (`dispatch_apply` over `(B * G * K)` for `CB_g` and `(B * H)` for per-head `cblas_sgemm` + vectorized NEON SiLU).

---

## Head-to-head `bm vs` benchmarks (`--reps 12 --sweeps 3 --cold`)

Pooled medians across 3 sweeps x 12 reps (36 hot samples + 36 cold samples per side, 100% `check=pass`, `bound=acc_f32`). Overall: **26/27 hot wins** and **25/27 cold wins**, with `12/12` `--corrupt ours|base` probes exiting `1`.

### 1. `gpu.ssm.step.f16` (Metal GPU FP16 Recurrent Decode Step vs `MPSGraph`)

| Shape (`BxHxPxN`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `1x80x64x128` | `mpsg.exL1/L0.ev` | `0.217` | `0.095` | **`2.288x`** | `1.982–2.387x` | `0.215` | `0.087` | **`2.465x`** | `55.6 GB/s` |
| `4x80x64x128` | `mpsg.L1/exL0.ev` | `0.473` | `0.123` | **`3.847x`** | `3.812–5.558x` | `0.474` | `0.141` | **`3.362x`** | `171.6 GB/s` |
| `16x80x64x128` | `mpsg.L0/L1/exL1.ev` | `1.488` | `0.430` | **`3.460x`** | `3.375–3.477x` | `1.492` | `0.445` | **`3.350x`** | `196.4 GB/s` |
| `32x64x64x128` | `mpsg.exL0/L0.ev` | `2.272` | `0.643` | **`3.534x`** | `3.391–3.543x` | `2.266` | `0.656` | **`3.452x`** | **`210.3 GB/s`** |
| `1x128x64x128` | `mpsg.exL0/L0.ev` | `0.251` | `0.102` | **`2.470x`** | `2.339–2.945x` | `0.266` | `0.114` | **`2.327x`** | `83.0 GB/s` |

### 2. `gpu.ssm.ssd.f16` (Metal GPU FP16 Chunked SSD Prefill vs `MPSGraph`)

| Shape (`BxLxHxP`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `1x512x64x64` | `g128.e0/L0.ev` | `1.363` | `0.493` | **`2.766x`** | `2.755–2.787x` | `1.367` | `0.516` | **`2.647x`** | `3.54 TF` |
| `1x2048x64x64` | `g128.L1/L0/e0.ev` | `4.165` | `1.790` | **`2.326x`** | `2.324–2.393x` | `4.167` | `1.811` | **`2.301x`** | `3.90 TF` |
| `1x4096x64x64` | `g128.L0/L1/e0.ev` | `8.024` | `3.532` | **`2.272x`** | `2.261–3.310x` | `8.058` | `3.630` | **`2.220x`** | **`3.95 TF`** |
| `2x2048x80x64` | `g128.L0/e0.ev` | `10.253` | `4.502` | **`2.277x`** | `2.277–2.493x` | `10.226` | `4.485` | **`2.280x`** | `3.82 TF` |
| `1x4096x64x128` | `g128.e0/e1.ev` | `14.082` | `6.915` | **`2.036x`** | `2.022–2.244x` | `14.141` | `6.831` | **`2.070x`** | `3.88 TF` |

### 3. `gpu.ssm.ssd.f32` (Metal GPU FP32 Chunked SSD Prefill vs `MPSGraph`)

| Shape (`BxLxHxP`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `1x512x64x64` | `g128.L0/e0.ev` | `1.434` | `0.537` | **`2.668x`** | `2.673–2.694x` | `1.447` | `0.559` | **`2.588x`** | `3.25 TF` |
| `1x2048x64x64` | `g128.e0/e1.ev` | `4.495` | `1.967` | **`2.286x`** | `2.285–2.289x` | `4.506` | `1.985` | **`2.270x`** | `3.55 TF` |
| `1x4096x64x64` | `g128.e0/L1.ev` | `8.626` | `3.965` | **`2.175x`** | `2.137–2.177x` | `8.613` | `3.982` | **`2.163x`** | `3.52 TF` |
| `2x2048x64x64` | `g128.e1/L0.ev` | `8.926` | `3.878` | **`2.302x`** | `2.207–2.304x` | `8.913` | `3.898` | **`2.286x`** | **`3.60 TF`** |

### 4. `cpu.ssm.ssd.f32` (CPU Dual-SME2 + NEON FP32 Chunked SSD vs Accelerate `cblas_sgemm`)

| Shape (`BxLxHxP`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf (CPU ms) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `1x512x32x64` | `cblas.q128/q64` | `0.639` | `0.600` | **`1.065x`** | `0.884–1.049x` | `0.599` | `0.599` | `0.999x` | `1.57 TF` (`4.1` vs `6.7`) |
| `1x2048x64x64` | `cblas.q128` | `4.354` | `4.273` | **`1.019x`** | `0.893–1.018x` | `4.443` | `4.326` | **`1.027x`** | `1.63 TF` (`40.3` vs `58.9`) |
| `1x4096x64x64` | `cblas.q128` | `8.688` | `8.653` | **`1.004x`** | `0.874–1.022x` | `8.722` | `8.606` | **`1.014x`** | `1.61 TF` (`75.7` vs `117.3`) |
| `2x2048x64x64` | `cblas.q128` | `8.174` | `8.495` | `0.962x` | `0.909–0.980x` | `8.093` | `8.519` | `0.950x` | `1.64 TF` (`70.7` vs `109.9`) |

*Note:* Accelerate's GCD `dispatch_apply` saturates all 14 cores (`10 P + 4 E`, `109.9–117.3 ms` CPU time), whereas `bm_cpu_ssm_ssd` defaults to `8` P-cores (`70.7–75.7 ms` CPU time, `36%` less total CPU energy) so 2 P-cores remain free for OS and Metal GPU driver threads during `BM_SSM_HETERO`.

### 5. `gpu.ssm.conv1d.f16` (Metal GPU FP16 Causal Depthwise `Conv1d + SiLU` vs `MPSGraph`)

| Shape (`BxLxCxW`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `1x2048x5120x4` | `mpsg.exL1/L0.ev` | `0.912` | `0.316` | **`2.890x`** | `2.830–3.377x` | `0.848` | `0.307` | **`2.765x`** | `133.1 GB/s` |
| `1x4096x5120x4` | `mpsg.exL0.ev` | `1.389` | `0.457` | **`3.040x`** | `2.992–3.048x` | `1.454` | `0.472` | **`3.084x`** | `183.9 GB/s` |
| `4x2048x4096x4` | `mpsg.exL1/L0.ev` | `2.187` | `0.692` | **`3.161x`** | `3.149–3.193x` | `2.203` | `0.727` | **`3.032x`** | **`194.2 GB/s`** |
| `1x4096x8192x4` | `mpsg.exL1/exL0.ev` | `2.162` | `0.697` | **`3.100x`** | `3.086–3.161x` | `2.106` | `0.695` | **`3.031x`** | `192.6 GB/s` |

### 6. `ssm.hetero.ssd.f16` (Whole-Machine GPU + Dual-SME2 FP16 SSD vs Fastest Single-Device Apple Baseline)

| Shape (`BxLxHxP`) | Apple Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Sweep Range | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Perf |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `1x2048x64x64` | `g128.e0/e1.ev` | `4.155` | `1.521` | **`2.732x`** | `2.402–2.828x` | `4.158` | `1.384` | **`3.004x`** | `4.59 TF` |
| `1x4096x64x64` | `g128.e1/L1.ev` | `8.015` | `3.421` | **`2.343x`** | `2.242–2.400x` | `7.996` | `3.345` | **`2.391x`** | `4.08 TF` |
| `2x4096x64x64` | `g128.e0.ev/L1` | `16.144` | `6.090` | **`2.651x`** | `2.600–2.740x` | `16.168` | `5.628` | **`2.873x`** | `4.58 TF` |
| `2x2048x80x64` | `g128.e0/L1.ev` | `10.116` | `3.658` | **`2.766x`** | `2.701–3.029x` | `10.092` | `3.484` | **`2.897x`** | `4.70 TF` |
| `1x4096x64x128` | `g128.L0/e1.ev` | `13.919` | `5.505` | **`2.528x`** | `2.222–2.570x` | `13.934` | `5.481` | **`2.542x`** | **`4.88 TF`** |

---

## 20-shape random survey (`seed=95`)

20 deterministic randomized shapes (`random.Random(95)`) spanning odd/prime sequence lengths (`385`, `513`, `1537`, `3073`), non-power-of-two `P`/`N` (`48`, `96`), all `Conv1d` widths (`2, 3, 5, 8`), `FP32` and `FP16`, and all 6 cases (`20/20 PASS`, `15/20` wins, **`1.879x`** geometric mean speedup, `bound=acc_f32`):

| # | Case | Shape | Apple Base | Base (ms) | Ours (ms) | Ratio | Ours Perf | Check |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | `cpu.ssm.ssd.f32` | `1x1024x16x32` | `cblas.q128` | `0.499` | `0.503` | `0.992x` | `1.33 TF` | `PASS` |
| 2 | `cpu.ssm.ssd.f32` | `1x1537x16x128` | `cblas.q128` | `2.093` | `2.196` | `0.953x` | `1.28 TF` | `PASS` |
| 3 | `cpu.ssm.ssd.f32` | `2x1536x16x128` | `cblas.q128` | `3.863` | `4.402` | `0.878x` | `1.28 TF` | `PASS` |
| 4 | `cpu.ssm.ssd.f32` | `1x1024x32x64` | `cblas.q128` | `1.135` | `1.284` | `0.884x` | `1.46 TF` | `PASS` |
| 5 | `gpu.ssm.step.f16` | `24x64x64x64` | `mpsg.L0.ev` | `1.187` | `0.221` | **`5.362x`** | **`230.2 GB/s`** | `PASS` |
| 6 | `gpu.ssm.step.f16` | `2x32x96x96` | `mpsg.exL1.ev` | `0.416` | `0.226` | **`1.839x`** | `21.0 GB/s` | `PASS` |
| 7 | `gpu.ssm.step.f16` | `16x32x128x128` | `mpsg.L0.ev` | `1.294` | `0.318` | **`4.067x`** | `212.4 GB/s` | `PASS` |
| 8 | `gpu.ssm.step.f16` | `16x48x128x64` | `mpsg.exL1.ev` | `1.117` | `0.221` | **`5.066x`** | **`231.1 GB/s`** | `PASS` |
| 9 | `gpu.ssm.conv1d.f16` | `1x513x6144x2` | `mpsg.L0.ev` | `0.687` | `0.478` | **`1.439x`** | `26.5 GB/s` | `PASS` |
| 10 | `gpu.ssm.conv1d.f16` | `2x3073x3072x3` | `mpsg.exL0.ev` | `1.212` | `0.708` | **`1.713x`** | `106.7 GB/s` | `PASS` |
| 11 | `gpu.ssm.conv1d.f16` | `1x513x3072x5` | `mpsg.exL0.ev` | `0.564` | `0.567` | `0.996x` | `11.2 GB/s` | `PASS` |
| 12 | `gpu.ssm.conv1d.f16` | `4x4096x5120x8` | `mpsg.exL1.ev` | `7.250` | `7.170` | **`1.011x`** | `46.8 GB/s` | `PASS` |
| 13 | `gpu.ssm.ssd.f16` | `2x1024x48x32` | `g64.e0.ev` | `2.336` | `1.219` | **`1.917x`** | `2.42 TF` | `PASS` |
| 14 | `gpu.ssm.ssd.f16` | `2x2048x64x32` | `g128.e0.ev` | `5.408` | `3.150` | **`1.717x`** | `2.39 TF` | `PASS` |
| 15 | `gpu.ssm.ssd.f16` | `1x385x80x32` | `g128.L1.ev` | `1.228` | `0.591` | **`2.078x`** | `1.45 TF` | `PASS` |
| 16 | `gpu.ssm.ssd.f32` | `1x1024x64x32` | `g64.e1.ev` | `1.627` | `0.871` | **`1.868x`** | `2.16 TF` | `PASS` |
| 17 | `gpu.ssm.ssd.f32` | `2x1024x64x64` | `g64.e0.ev` | `5.419` | `1.942` | **`2.790x`** | `3.59 TF` | `PASS` |
| 18 | `ssm.hetero.ssd.f16` | `1x4096x80x64` | `g128.e0.ev` | `9.783` | `3.571` | **`2.739x`** | `4.81 TF` | `PASS` |
| 19 | `ssm.hetero.ssd.f16` | `2x3072x48x128` | `g128.L1` | `28.382` | `9.482` | **`2.993x`** | `3.23 TF` | `PASS` |
| 20 | `ssm.hetero.ssd.f16` | `2x3072x80x64` | `g128.e0.ev` | `17.024` | `6.115` | **`2.784x`** | `4.21 TF` | `PASS` |

---

## 30-second sustained thermal holds

Three back-to-back 30-second continuous holds with post-hold exact numerical verification against `bm_cpu_ssm_step` / `bm_cpu_ssm_ssd`:

| Workload | Iterations | Peak | First 5s | 30s Mean | Last 5s | Kept (vs First 5s / Peak) | 5s Buckets | Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `gpu.ssm.step.f16` `16x80x64x128` | `54,895` | **`211.3 GB/s`** | `181.4 GB/s` | `154.5 GB/s` | `69.8 GB/s`* | `38.5%` / `33.0%`* | `181.4, 181.0, 183.0, 160.4, 151.9, 69.8` | `PASS` |
| `gpu.ssm.ssd.f16` `1x4096x64x64` | `7,842` | **`4.01 TF`** | `2.12 TF`* | `3.65 TF` | **`3.96 TF`** | **`186.5%` / `98.8%`** | `2.12, 3.93, 3.96, 3.96, 3.96, 3.96` | `PASS` |
| `ssm.hetero.ssd.f16` `2x4096x64x64` | `5,402` | **`5.49 TF`** | `5.01 TF` | **`5.03 TF`** | **`4.97 TF`** | **`99.2%` / `90.6%`** | `5.01, 5.05, 5.10, 4.99, 5.04, 4.97` | `PASS` |

\*A transient pre-fan-ramp GPU DVFS dip occurred across seconds 25–35 (straddling bucket 6 of `gpu.ssm.step.f16` and bucket 1 of `gpu.ssm.ssd.f16`). Once fans ramped up, GPU SSD locked onto a flat `3.96 TF` (`98.8%` of peak) and whole-machine `HETERO` sustained `5.03 TF` across all six 5-second buckets (`99.2%` retention).

---

## Verification and reproduction

```sh
# Strict C11 header check
clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only -Iinclude include/baremetal/ssm.h

# Verify libbaremetal.dylib is 100% Apple-compute-free and streaming-safe
otool -L build/libbaremetal.dylib
sh tests/check_streaming.sh build/libbaremetal.dylib build/bm build/tests/test_ssm

# Correctness, state-chaining, adversarial traps, offset canaries, Apple parity, and TSan stress
ctest --test-dir build -R '^(test_ssm|ssm_hw|sme_streaming_only)$' --output-on-failure --no-tests=error --timeout 180

# Head-to-head benchmarks and fault-injection probes
./build/bm vs gpu.ssm.step.f16 gpu.ssm.ssd.f16 gpu.ssm.ssd.f32 cpu.ssm.ssd.f32 gpu.ssm.conv1d.f16 ssm.hetero.ssd.f16 --reps 12 --sweeps 3 --cold
./build/bm vs gpu.ssm.ssd.f16 --quick --corrupt ours   # exits 1
./build/bm vs gpu.ssm.ssd.f16 --quick --corrupt base   # exits 1
```
