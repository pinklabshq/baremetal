# Metal GPU and Whole-Machine Exact Int16 GEMM (`bm_gpu_i16gemm` and `bm_i16gemm_hetero`)

Exact row-major signed 16-bit integer matrix multiplication ($C = A B$, `int16_t A[m, k]`, `int16_t B[k, n]`) across the full `int16_t` domain `[-32768, 32767]` and arbitrary `m, n, k` with zero caller-supplied range hints and zero Apple compute frameworks linked into `libbaremetal.dylib`:

- **`BM_I16GEMM_OUT_I32`**: bit-exact two's-complement modulo-$2^{32}$ accumulation (`int32_t C[m, n]`), matching `bm_sme_i16gemm_i32` on every input.
- **`BM_I16GEMM_OUT_I64`**: bit-exact full signed 64-bit accumulation (`int64_t C[m, n]`), matching `bm_sme_i16gemm_i64` with zero intermediate truncation or overflow.
- **`bm_gpu_i16gemm` (`src/gpu_i16gemm.m`)**: custom Metal GPU engine compiling shaders at runtime under `MTLMathModeSafe`, supporting both `MTLStorageModeShared` and `MTLStorageModePrivate` buffers.
- **`bm_i16gemm_hetero` (`src/i16gemm_hetero.m`)**: whole-machine engine splitting rows between the 20-core Metal GPU and the CPU SME2 `SMOPA.S` / `SMOPA.D` engines simultaneously over unified `MTLStorageModeShared` memory.

All measurements below were taken on Apple M4 Pro (`Mac16,7`, 10 P + 4 E cores, 20-core G16 GPU, 24 GiB unified memory, ~229 GB/s memory bandwidth, macOS 27.2).

## GPU kernel architecture and silicon shootout

Apple's G16 GPU has no native integer matrix-multiply instruction: `simdgroup_matrix` supports `half -> float` MMA at ~7.6 TOPS (exact whenever every partial sum stays inside IEEE-754 float32's exact integer range $[-2^{24}, 2^{24}]$ and every operand stays inside IEEE-754 half's exact integer range $[-2048, 2048]$).

### Exact full-range Karatsuba base-256 decomposition

Every signed `int16_t` value $x \in [-32768, 32767]$ decomposes uniquely without approximation as:

$$x = 256 x_h + x_l, \quad x_l = \text{int8\_t}(x) \in [-128, 127], \quad x_h = \lfloor (x + 128) / 256 \rfloor \in [-128, 128]$$

with sum $x_s = x_h + x_l \in [-255, 254]$. All three components $(x_h, x_l, x_s)$ are exact in IEEE-754 `half`. Writing $H = \sum a_h b_h$, $L = \sum a_l b_l$, and $S = \sum a_s b_s$, the exact product reorganizes into three independent weighted accumulations that share a single per-thread exact accumulator array (`uint4[8]` for `i32`, `ulong4[8]` for `i64`):

$$\sum a_p b_p = 2^{16} H + 2^8(S - H - L) + L = (2^{16} - 2^8) H + (1 - 2^8) L + 2^8 S$$

Exact chunk flush bounds for IEEE-754 `float` (`|sum| <= 2^24`):

- $H$ and $L$: $|a_h b_h|, |a_l b_l| \le 128^2 = 16384 \implies$ flush every **`1024`** $k$-steps ($1024 \cdot 16384 = 2^{24}$).
- $S$: $|a_s b_s| \le 255^2 = 65025 \implies$ flush every **`256`** $k$-steps ($256 \cdot 65025 = 16{,}646{,}400 < 2^{24}$).

All shifts and additions execute in unsigned `uint4` (`i32`, wrap-safe mod-$2^{32}$) or `ulong4` (`i64`, exact two's-complement 64-bit) after signed `int4` / `long4` conversion from exact float32 chunk sums.

### Full-range GPU shootout (`[-32768, 32767]` + adversarial all-`-32768 x -32768`, `bad = 0`)

| Kernel candidate | `2048^3` `i32` | `4096^3` `i32` | `2048^3` `i64` | `4096^3` `i64` |
| --- | ---: | ---: | ---: | ---: |
| **Karatsuba compact 1-dispatch `64x64`, 128T (`H/L=1024, S=256`)** | **7.612 ms (2.26 TOPS)** | **59.290 ms (2.32 TOPS)** | **7.535 ms (2.28 TOPS)** | **58.653 ms (2.34 TOPS)** |
| Karatsuba 3-dispatch `64x64`, 128T (`H/L=1024, S=256`) | 7.566 ms (2.27 TOPS) | 58.771 ms (2.34 TOPS) | 7.536 ms (2.28 TOPS) | 58.307 ms (2.36 TOPS) |
| Karatsuba 1-dispatch `64x64`, 128T (`ck=256` all phases) | 7.814 ms (2.20 TOPS) | 60.968 ms (2.25 TOPS) | 7.881 ms (2.18 TOPS) | 61.445 ms (2.24 TOPS) |
| Karatsuba 1-dispatch `64x64`, 256T (`H/L=1024, S=256`) | 8.340 ms (2.06 TOPS) | 65.276 ms (2.11 TOPS) | 8.410 ms (2.04 TOPS) | 65.664 ms (2.09 TOPS) |
| Karatsuba 1-read 3-acc `32x32`, 128T | 8.103 ms (2.12 TOPS) | 65.339 ms (2.10 TOPS) | 8.137 ms (2.11 TOPS) | 65.723 ms (2.09 TOPS) |
| Karatsuba 1-read 3-acc `64x32`, 256T | 8.008 ms (2.15 TOPS) | 63.402 ms (2.17 TOPS) | 8.048 ms (2.13 TOPS) | 63.726 ms (2.16 TOPS) |
| Karatsuba 1-read 3-acc `64x64`, 512T | 10.409 ms (1.65 TOPS) | 84.114 ms (1.63 TOPS) | 10.585 ms (1.62 TOPS) | 84.711 ms (1.62 TOPS) |
| Native integer `imad` `64x64`, 256T (`4x4`/thread) | 9.297 ms (1.85 TOPS) | 73.047 ms (1.88 TOPS) | 26.543 ms (0.65 TOPS) | 208.879 ms (0.66 TOPS) |

Key findings:

- **Karatsuba compact 1-dispatch `64x64` (128T, `uint4` loads, `H/L=1024`, `S=256`)** wins decisively: it beats native integer `imad` by **+23% on `i32`** and **3.5x on `i64`** (`2.34 TOPS` vs `0.66 TOPS`), avoids 3x `C` read-modify-write traffic of 3-dispatch Karatsuba on short-$k$ shapes while staying within 0.8% at `4096^3`, and avoids register spills (`USE_2X = false` keeps `4096^3 i64` at `58.65 ms` vs `61.09 ms` with 2x stage unrolling).

### Automatic zero-hint fast-path shootout: Strategy S vs Strategy D

Because caller range hints are forbidden, the GPU must select the exact execution tier dynamically on-device (preserving zero host sync and full `MTLStorageModePrivate` compatibility).

- **Strategy S (single compute encoder, 4 serial dispatches, zero host sync)**:
  1. `i16_scan_init` + `i16_scan_multi` (or single-TG `i16_scan_single` for small buffers): computes exact $\max|A|$ and $\max|B|$ into a slot in a 64-slot private metadata ring (`0.123 ms` at `2048^3`, `0.247 ms` at `4096^3` — `272 GB/s`).
  2. `i16_fast_nochunk`: runs when $\max|A|, \max|B| \le 2048$ and $k \cdot \max|A| \cdot \max|B| \le 2^{24}$ (`USE_2X = true`, single epilogue store, zero chunk flush).
  3. `i16_fast_chunk`: runs when $\max|A|, \max|B| \le 2048$, $16 \cdot \max|A| \cdot \max|B| \le 2^{24}$, and $k > \text{ck}$, flushing every $\text{ck} = 16 \lfloor 2^{24} / (16 \max|A| \max|B|) \rfloor$ steps into exact `uint4`/`ulong4`.
  4. `i16_kara_full`: runs whenever $\max|A| > 2048$, $\max|B| > 2048$, or $16 \max|A| \max|B| > 2^{24}$.
  Non-selected kernels exit on line 1 (~2 us total).
- **Strategy D (single monolithic dynamic per-step `tg_max` kernel)**: falls back per-$k$-step inside one kernel.

| Input regime (`2048^3` / `4096^3`) | Strategy S (`i32`) | Strategy D (`i32`) | Strategy S (`i64`) | Strategy D (`i64`) |
| --- | ---: | ---: | ---: | ---: |
| Bounded `[-40, 40]` (`nochunk`) | **2.388 ms (7.20T) / 18.413 ms (7.46T)** | 3.231 ms (5.32T) / 25.489 ms (5.39T) | **2.400 ms (7.16T) / 18.464 ms (7.44T)** | 3.264 ms (5.26T) / 25.750 ms (5.34T) |
| Bounded `[-128, 127]` (`ck=1024`) | **2.420 ms (7.10T) / 18.832 ms (7.30T)** | — | **2.426 ms (7.08T) / 18.828 ms (7.30T)** | — |
| Bounded `[-256, 255]` (`ck=256`) | **2.535 ms (6.78T) / 19.715 ms (6.97T)** | — | **2.572 ms (6.68T) / 19.989 ms (6.88T)** | — |
| Bounded `[-512, 511]` (`ck=64`) | **3.040 ms (5.65T) / 23.838 ms (5.77T)** | — | **3.102 ms (5.54T) / 24.322 ms (5.65T)** | — |
| Bounded `[-1024, 1024]` (`ck=16`) | **4.362 ms (3.94T) / 34.552 ms (3.98T)** | — | **4.693 ms (3.66T) / 37.356 ms (3.68T)** | — |
| Full-range `[-32768, 32767]` | **~59.5 ms (2.30T)** | 101.5 ms (1.35T) | **~59.0 ms (2.33T)** | 123.9 ms (1.11T) |

Strategy S beats Strategy D by **+38%–39% on bounded inputs** and **1.7x–2.1x on full-range inputs** (`i64` `ck=16` still beats Karatsuba by 1.6x, justifying the exact threshold `16 * max_a * max_b <= 2^24`).

Additional GPU tile families handle small and 1-wide shapes without wasting threadgroups: `64x64x16` (128T) for large grids, `32x32x16` (128T) for medium grids, `16x32x16` (64T) for thin-$m$ grids, plus dedicated full-range exact `i16_outer_k1`, `i16_gemv_n1`, and `i16_gemv_m1` kernels.

## Whole-machine adaptive scheduler (`src/i16gemm_hetero.m`)

`bm_i16gemm_hetero` partitions the `m` output rows as `[0, gpu_rows)` on the Metal GPU (`bm_gpu_i16gemm_encode`) and `[gpu_rows, m)` on CPU SME2 (`bm_sme_i16gemm_i32` or `bm_sme_i16gemm_i64`) concurrently:

- **Unified memory contract**: strictly rejects `MTLStorageModePrivate` on every operand (`a_buf`, `b_buf`, `c_buf`) and every split (including `m == 0`, `k == 0`, and CPU-only `gpu_rows == 0`) with `BM_ERR_ARG`.
- **Small / 1-wide routing**: routes `m <= 16`, `n == 1`, `k == 1`, `2 m n k < 1.0e9` (and `m < 64 && 2 m n k < 1.5e9`) directly to CPU SME2/NEON with zero Metal command-buffer or autoreleasepool overhead.
- **Independent mode trackers & bidirectional fast snap**: maintains separate rate/latency states for `BM_I16GEMM_OUT_I32` (seeded at 64% GPU) and `BM_I16GEMM_OUT_I64` (seeded at 38% GPU). Because GPU rate changes by ~3.2x whenever inputs switch between bounded and full-range regimes, `update_gpu_rate` snaps immediately whenever measured GPU throughput diverges by more than `1.35x` in either direction, rebalancing the split in one call.
- **Thread-safe synchronization**: monotonic `MTLSharedEvent` signal assignment, `encodeSignalEvent`, and `[cb commit]` execute under `h->lock`, yielding `0` ThreadSanitizer data races under concurrent multi-caller access to shared handles.

## Head-to-head results (`--reps 12 --sweeps 5 --cold`)

Every run checks `exact_mismatches = 0` (`tol = 0`) on 256 sampled entries, and `2048x2048x2048` performs a full **4,194,304-element** exact check (plus 3-split exact invariance `splits=3` on hetero cases). `gpu.i16gemm.i32` and `gemm.hetero.i16.i32` race all exact Apple baselines on bounded `[-40, 40]` inputs (`mpsg.l0.ev`, `mpsg.l1.ev`, `mps.i16.ev`, `sgemm.pure`, `sgemm.e2e`, `sgemv`/`sger`); `gpu.i16gemm.i64` and `gemm.hetero.i16.i64` race full-range `[-32768, 32767]` inputs against Apple's exact `dgemm.pure`, `dgemm.e2e`, and `dgemv`/`dger` baselines.

### `gpu.i16gemm.i32` and `gemm.hetero.i16.i32` (bounded `[-40, 40]` vs fastest Apple)

| Shape | Fastest Apple | Base hot | `gpu.i16gemm.i32` | GPU ratio (hot / cold) | `gemm.hetero.i16.i32` | Hetero ratio (hot / cold) | Hetero TOPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `256x256x256` | `sgemm.pure` | 0.019 ms | 0.159 ms | 0.119x / 0.137x | **0.015 ms** | **1.236x** / **1.007x** | 2.20 |
| `512x512x512` | `sgemm.pure` | 0.104 ms | 0.352 ms | 0.294x / 0.535x | **0.092 ms** | **1.122x** / **1.111x** | 2.90 |
| `1024x1024x1024` | `mpsg.l0.ev` | 0.493 ms | **0.415 ms** | **1.192x** / **1.123x** | **0.334 ms** | **1.478x** / **1.416x** | 6.43 |
| `2048x2048x2048`* | `mpsg.l0.ev` | 2.823 ms | **2.504 ms** | **1.129x** / **1.121x** | **1.700 ms** | **1.661x** / **1.636x** | **10.11** |
| `2049x2049x2049` | `mpsg.l0.ev` | 2.987 ms | **2.700 ms** | **1.106x** / **1.099x** | **1.786 ms** | **1.673x** / **1.661x** | **9.63** |
| `4096x4096x4096` | `mpsg.l0.ev` | 20.895 ms | **18.729 ms** | **1.115x** / **1.115x** | **12.590 ms** | **1.660x** / **1.659x** | **10.92** |
| `4097x4097x4097` | `mpsg.l1.ev` | 22.375 ms | **19.648 ms** | **1.140x** / **1.144x** | **12.929 ms** | **1.731x** / **1.730x** | **10.64** |
| `8192x1024x8192` | `mpsg.l1.ev` | 22.283 ms | **20.277 ms** | **1.150x** / **1.146x** | **12.979 ms** | **1.717x** / **1.721x** | **10.59** |
| `16x4096x4096` | `mps.i16.ev` | 0.629 ms | **0.397 ms** | **1.511x** / **1.549x** | **0.261 ms** | **2.410x** / **1.933x** | 2.06 |
| `1x4096x4096` | `sgemv.t.pure` | 0.340 ms | **0.221 ms** | **1.558x** / **1.400x** | **0.080 ms** | **4.268x** / **3.213x** | 0.42 |
| `4096x1x4096` | `sgemv.pure` | 0.324 ms | **0.212 ms** | **1.487x** / **1.392x** | **0.052 ms** | **6.283x** / **3.171x** | 0.65 |
| `4096x4096x1` | `mps.i16.ev` | 0.368 ms | 0.364 ms | 0.893x / 0.572x | **0.264 ms** | **1.397x** / **1.282x** | 0.13 |
| `8192x8192x8192`† | `mpsg.l1.ev` | 167.095 ms | — | — | **99.587 ms** | **1.678x** / **1.674x** | **11.04** |

\*`2048^3`: `exact=4194304 splits=3 exact_mismatches=0 tol=0`. †`8192^3`: `--reps 6 --sweeps 3 --cold`. `gemm.hetero.i16.i32` wins **13 / 13** shapes both hot and cold (`1.12x–6.28x`), reaching **11.04 TOPS** at `8192^3` and beating Apple `MPSGraph` by **1.48x–1.73x** across `1024^3..8192^3`. Even standalone `gpu.i16gemm.i32` beats Apple `MPSGraph` by **1.11x–1.19x** on every GPU-sized shape (`7.34 TOPS` wall at `4096^3`).

### `gpu.i16gemm.i64` and `gemm.hetero.i16.i64` (full-range `[-32768, 32767]` vs fastest Apple exact)

| Shape | Fastest Apple | Base hot | `gpu.i16gemm.i64` | GPU ratio (hot / cold) | `gemm.hetero.i16.i64` | Hetero ratio (hot / cold) | Hetero TOPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `256x256x256` | `dgemm.pure` | 0.071 ms | 0.266 ms | 0.269x / 0.282x | **0.016 ms** | **4.394x** / **3.177x** | 2.07 |
| `512x512x512` | `dgemm.pure` | 0.334 ms | 0.385 ms | 0.874x / 0.366x | **0.086 ms** | **3.905x** / **3.455x** | 3.14 |
| `1024x1024x1024` | `dgemm.pure` | 2.489 ms | **1.134 ms** | **2.197x** / **1.529x** | **0.583 ms** | **4.268x** / **4.287x** | 3.68 |
| `2048x2048x2048`* | `dgemm.pure` | 20.534 ms | **7.856 ms** | **2.608x** / **2.603x** | **3.016 ms** | **6.809x** / **6.047x** | **5.70** |
| `2049x2049x2049` | `dgemm.pure` | 21.750 ms | **8.521 ms** | **2.601x** / **2.602x** | **3.302 ms** | **6.587x** / **6.265x** | **5.21** |
| `4096x4096x4096` | `dgemm.pure` | 174.629 ms | **60.262 ms** | **2.792x** / **2.678x** | **23.609 ms** | **7.397x** / **7.291x** | **5.82** |
| `4097x4097x4097` | `dgemm.pure` | 168.826 ms | **63.717 ms** | **2.749x** / **2.753x** | **23.935 ms** | **7.054x** / **7.051x** | **5.75** |
| `8192x1024x8192` | `dgemm.pure` | 153.528 ms | **61.332 ms** | **2.494x** / **2.649x** | **24.227 ms** | **6.337x** / **6.368x** | **5.67** |
| `16x4096x4096` | `dgemm.pure` | 2.930 ms | **0.914 ms** | **3.217x** / **2.448x** | **0.400 ms** | **7.326x** / **9.108x** | 1.34 |
| `1x4096x4096` | `dgemv.t.pure` | 0.825 ms | **0.455 ms** | **1.820x** / **1.774x** | **0.136 ms** | **6.056x** / **5.457x** | 0.25 |
| `4096x1x4096` | `dgemv.pure` | 0.598 ms | **0.262 ms** | **2.262x** / **1.970x** | **0.064 ms** | **9.298x** / **5.906x** | 0.52 |
| `4096x4096x1` | `dgemm.pure` | 1.639 ms | **0.689 ms** | **2.360x** / **2.222x** | **0.528 ms** | **3.102x** / **3.049x** | 0.06 |
| `8192x8192x8192`† | `dgemm.pure` | 1357.019 ms | — | — | **191.878 ms** | **7.072x** / **7.471x** | **5.73** |

\*`2048^3`: `exact=4194304 splits=3 exact_mismatches=0 tol=0`. †`8192^3`: `--reps 6 --sweeps 3 --cold`. `gemm.hetero.i16.i64` wins **13 / 13** shapes both hot and cold by **3.10x–9.30x**, sustaining **5.70–5.82 TOPS** full-range exact 64-bit (`7.05x–7.40x` Apple `cblas_dgemm`), while standalone `gpu.i16gemm.i64` wins **10 / 12** shapes by **1.82x–3.22x** (`2.28 TOPS`).

## Standalone 4-corner matrix and whole-machine `both/sum` efficiency

Measuring every corner (`{i32, i64} x {bounded, full-range}`) with `memcmp == 0` verified across standalone GPU, standalone CPU SME2, and whole-machine hetero (median of 12 runs after 4 warmups, `call_out != NULL`):

| Corner | Shape | GPU alone (wall / dev) | CPU SME2 alone | Hetero (`gpu/cpu` rows) | `both / sum` |
| --- | --- | ---: | ---: | ---: | ---: |
| `i32` bounded `[-40, 40]` | `2048^3` | 2.620 ms (6.56 / 7.10T) | 4.406 ms (3.90T) | 2.119 ms (8.11T*; `1152/896`) | 77.5%* |
| `i32` full `[-32768, 32767]` | `2048^3` | 8.040 ms (2.14 / 2.19T) | 4.410 ms (3.90T) | 3.014 ms (**5.70T**; `704/1344`) | **94.5%** |
| `i64` bounded `[-128, 127]` | `2048^3` | 2.646 ms (6.49 / 7.05T) | 4.459 ms (3.85T) | 2.285 ms (7.52T*; `1088/960`) | 72.7%* |
| `i64` full `[-32768, 32767]` | `2048^3` | 7.937 ms (2.16 / 2.22T) | 4.464 ms (3.85T) | 3.111 ms (**5.52T**; `640/1408`) | **91.8%** |
| `i32` bounded `[-40, 40]` | `4096^3` | 18.841 ms (7.29 / 7.38T) | 35.242 ms (3.90T) | **12.589 ms (10.92T**; `2688/1408`) | **97.5%** |
| `i32` full `[-32768, 32767]` | `4096^3` | 61.184 ms (2.25 / 2.25T) | 35.237 ms (3.90T) | **22.845 ms (6.02T**; `1472/2624`) | **97.9%** |
| `i64` bounded `[-128, 127]` | `4096^3` | 18.940 ms (7.26 / 7.34T) | 35.904 ms (3.83T) | **12.670 ms (10.85T**; `2688/1408`) | **97.9%** |
| `i64` full `[-32768, 32767]` | `4096^3` | 60.330 ms (2.28 / 2.29T) | 35.958 ms (3.82T) | **23.176 ms (5.93T**; `1536/2560`) | **97.2%** |

\*Passing `call_out != NULL` executes `[cb waitUntilCompleted]` to populate exact `gpu_ns` (~0.35 ms host completion latency, visible at `2048^3` bounded); with `call_out == NULL` (as in `bm vs`), `fast_spin` avoids that wake and reaches **10.11 TOPS (`1.700 ms`, 96.6% `both/sum`)** on `2048^3` bounded `i32`. At `4096^3`, all four corners achieve **97.2%–97.9%** whole-machine efficiency, and bounded `i64` (`[-128, 127]`) reaches **10.85 TOPS (~12.8x Apple `cblas_dgemm`)**.

## Sustained 45-second thermal holds (`4096^3`)

| Workload (`4096^3`, continuous back-to-back) | Duration / Calls | First 5 s median | Overall median | Last 5 s median | Retained | `gpu_rows` range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `i32` bounded `[-40, 40]` | 45.0 s (3,533 calls) | 10.91 TOPS (12.60 ms) | **10.90 TOPS** (12.61 ms) | 10.62 TOPS (12.95 ms) | **97.3%** | `2624..3136` |
| `i64` full `[-32768, 32767]` | 45.0 s (1,754 calls) | 5.55 TOPS (24.78 ms) | **5.76 TOPS** (23.88 ms) | 5.85 TOPS (23.49 ms) | **105.5%*** | `1344..2624` |

\*`i64` full-range began immediately after the bounded `i64` test (`split = 2624`) and snapped down to `~1536` on the opening calls, stabilizing at `5.85 TOPS` (`23.49 ms`) through second 45.

## 20-shape seeded random survey (`seed = 77`)

20 log-uniform random shapes drawn from `random.Random(77)` in `[64, 4096]^3` ($2 m n k \le 64\text{ Gop}$, `--reps 8 --sweeps 1`), covering CPU-routed and GPU+CPU-split ragged shapes:

| Case | Exact mismatches | Wins (`>= 1.00x`) | `>= 0.99x` | Geomean vs Apple fastest | Median | Min / Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemm.hetero.i16.i32` | **0 / 20** | **14 / 20 (70%)** | 15 / 20 | **1.112x** | **1.231x** | 0.317x / 1.828x |
| `gemm.hetero.i16.i64` | **0 / 20** | **20 / 20 (100%)** | 20 / 20 | **3.036x** | **3.163x** | 1.606x / 6.454x |

On a separate unconstrained `[1, 4096]^3` draw (`splitmix64(77)`), all 20 draws fell below `7 Mop` (`< 25 us`, e.g. `2x8x26`, `7x1x9`) where `MTLBuffer` validation (`storageMode`/`length`/`contents`) adds ~400 ns over raw C-pointer `cblas_sgemm` (`0 / 20` mismatches; `i32` geomean `0.576x`, `i64` geomean `0.653x`). Callers with tiny host-pointer matrices should call `bm_sme_i16gemm_{i32,i64}` directly.

## Verification

- `tests/test_i16gemm_hetero.m` (`test_i16gemm_hetero` + `i16gemm_hetero_hw`) exhaustively verifies:
  - All 65,536 `int16_t` inputs through the exact Karatsuba base-256 decomposition identity.
  - Bounded tiers `{0}`, `[-40, 40]`, `[-128, 127]`, `[-256, 255]`, `[-512, 511]`, `[-1024, 1024]`, `[-2048, 2048]`, asymmetric `[-2048, 2048] x [-64, 64]`, and chunk boundaries `k = 1024, 1025, 2048, 2049, 4096, 4097`.
  - Full-range `[-32768, 32767]` and adversarial all-`-32768 x -32768` up to `k = 16385` (verifying exact 64-bit sums $> 2^{44}$ and exact mod-$2^{32}$ wrap).
  - Sparse single-outlier traps (`A[255, 255] = B[255, 255] = -32768`, `A[0, 0] = B[0, 0] = 2049`, and `1025 x 1024`).
  - Odd/prime and 1-wide shapes, `k = 0` zero-fill, `m == 0` / `n == 0` no-ops, aligned and unaligned non-zero byte offsets with guard canaries, 4x back-to-back `bm_gpu_i16gemm_encode` into one command buffer, `MTLStorageModePrivate` acceptance in `bm_gpu_i16gemm` and strict rejection in `bm_i16gemm_hetero`, `2048^3` 3-split invariance + regime-switch fast snap, Apple `MPSGraph` and `cblas_dgemm` parity, and 6-caller concurrency stress on independent and shared handles.
- Zero compiler warnings (`-Wall -Wextra -Werror`) across Release, Debug, ASan+UBSan, and TSan builds; `0` TSan data races on `test_i16gemm_hetero` and `i16gemm_hetero_hw`; `tests/check_streaming.sh` clean (`0` SVE outside streaming); `otool -L libbaremetal.dylib` links zero Apple compute frameworks; all `8 / 8` `--corrupt` negative probes exit `1`.
