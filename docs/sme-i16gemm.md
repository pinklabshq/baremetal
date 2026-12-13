# SME2 Int16 GEMM (`bm_sme_i16gemm_i32` and `bm_sme_i16gemm_i64`)

Exact row-major signed 16-bit integer matrix multiplication ($C = A B$, `int16_t A[m, k]`, `int16_t B[k, n]`) with 32-bit two's-complement accumulation (`int32_t C[m, n]` via `FEAT_SME_I16I32` `SMOPA.S`) and full 64-bit signed accumulation (`int64_t C[m, n]` via `FEAT_SME_I16I64` `SMOPA.D`), with zero Apple compute frameworks linked into `libbaremetal.dylib`.

All measurements below were taken on Apple M4 Pro (`Mac16,7`, 10 performance cores across two 16 MiB L2 clusters, 4 efficiency cores, 20-core G16 GPU, 128 KiB L1D per performance core, 128-byte cache lines, 512-bit streaming vector length `SVL = 64` bytes, ~229 GB/s CPU memory bandwidth, macOS 27.2).

## Hardware `SMOPA.S` and `SMOPA.D` ceilings

At `SVL = 64` bytes, each `int16_t` streaming vector holds 32 signed 16-bit elements:

- **`SMOPA.S` (`FEAT_SME_I16I32`, `svmopa_za32_s16_m`)**: 2-way `int16` dot-product outer product into four `16 x 16` `ZA32` tiles (`za0.s..za3.s`), executing $16 \times 16 \times 2 = 512$ MACs (**1,024 ops/inst**).
- **`SMOPA.D` (`FEAT_SME_I16I64`, `svmopa_za64_s16_m`)**: 4-way `int16` dot-product outer product into eight `8 x 8` `ZA64` tiles (`za0.d..za7.d`), executing $8 \times 8 \times 4 = 256$ MACs (**512 ops/inst** — 4x `FMOPA.D` ops/inst).

Load-free inner-loop measurements on M4 Pro performance cores (`1T`, `2T`, and `4T` streaming contention):

| Instruction / Tile layout | Active tiles | 1T GOPS | 2T GOPS | 4T GOPS | 1T ns/inst |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SMOPA.S` (`i16->i32`) 1-tile | 1 | 1002.0 | 1995.5 | 2464.2 | 1.022 |
| `SMOPA.S` (`i16->i32`) 2-tile | 2 | 2005.5 | 3467.3 | 3905.9 | 0.511 |
| `SMOPA.S` (`i16->i32`) 4-tile `2x2` | 4 | **2007.7** | **4005.3** | 3817.7 | 0.510 |
| `SMOPA.S` (`i16->i32`) 4-tile `1x4` | 4 | 2005.6 | 3466.9 | 3904.8 | 0.511 |
| `SMOPA.S` (`i16->i32`) 4-tile `4x1` | 4 | 2005.9 | 3468.0 | 3816.4 | 0.510 |
| `SMOPA.D` (`i16->i64`) 1-tile | 1 | 501.5 | 999.7 | 1547.8 | 1.021 |
| `SMOPA.D` (`i16->i64`) 2-tile | 2 | 1003.8 | 2001.5 | 2313.5 | 0.510 |
| `SMOPA.D` (`i16->i64`) 4-tile `2x2` | 4 | 2008.4 | 3049.7 | 3726.9 | 0.255 |
| `SMOPA.D` (`i16->i64`) 8-tile `2x4` | 8 | **2008.5** | **3998.3** | 3504.8 | 0.255 |

Key hardware facts:

- **Identical 4.00 TOPS two-engine ceiling for both `SMOPA.S` and `SMOPA.D`**: Each P-cluster SME2 engine peaks at **2,008 GOPS** (`~3.92 GHz` SME matrix clock: 0.5 `SMOPA.S`/clock at 1,024 ops/inst, 1.0 `SMOPA.D`/clock at 512 ops/inst), giving **4.00 TOPS** across the two P-cluster engines — **4.0x** M4 Pro's FP64 `FMOPA.D` ceiling (`1.003 TFLOPS`).
- **4T streaming contention collapses throughput**: Running 4 concurrent streaming threads drops peak rate by 4.7% (`SMOPA.S`) to 12.3% (`SMOPA.D`). Production engines strictly cap heavy SME compute at **2 streaming threads** while idle performance cores perform normal-mode NEON packing.
- **Exact hardware semantics verified**:
  - `SMOPA.S`: `(-32768 * -32768) * 2 = +2^31` wraps in exact two's-complement to `-2147483648` (`0x80000000`); `(-32768 * 32767) * 2 = -2147418112`.
  - `SMOPA.D`: `(-32768 * -32768) * 4000 = +4,294,967,296,000` accumulates with zero overflow (exact up to $K > 8 \times 10^9$); `(-32768 * 32767) * 4 = -4,294,836,224`.
  - Partial predicates (`pn = 5, pm = 7` for `ZA32` and `pn = 7, pm = 11` for `ZA64`) produce `0` mismatches.

## Tile-layout and packer shootouts

### L1-hot and 2-thread L2-streaming full-stride tile shootout

On L1-hot packed panels (`1T`, `kc = 2048`), every full-occupancy tile saturates the engine (`i32`: `2x2` 1999.4, `1x4` 1999.4, `4x1` 1993.3 GOPS; `i64`: `2x2` 1992.6, `2x4` 1989.7, `4x2` 1989.7, `1x8` 1989.7 GOPS).

Under realistic 2-thread persistent L2-streaming walks (`4096` total rows, full-stride `ldc = 4096` and odd `ldc = 4097`):

| Workload (2T persistent) | `i32 2x2` (`32x32`) | `i32 1x4` (`16x64`) | `i64 2x4` (`16x32`) | `i64 1x8` (`8x64`) |
| --- | ---: | ---: | ---: | ---: |
| `ldc=4096`, `B=2 MiB`, `kc=1024` | 3707.1 GOPS | **3968.9 GOPS** | 3919.7 GOPS | 3935.6 GOPS |
| `ldc=4096`, `B=4 MiB`, `kc=2048` | 3772.9 GOPS | **3989.5 GOPS** | 3950.0 GOPS | 3963.6 GOPS |
| `ldc=4096`, `B=8 MiB`, `kc=2048` | 3784.7 GOPS | **3970.3 GOPS** | **3944.4 GOPS** | 3938.6 GOPS |
| `ldc=4096`, `B=8 MiB`, `kc=4096` | 3892.5 GOPS | **3977.3 GOPS** | **3873.0 GOPS** | 3870.1 GOPS |
| `ldc=4097`, `B=2 MiB`, `kc=1024` | 3709.3 GOPS | **3898.9 GOPS** | 3781.6 GOPS | 3845.7 GOPS |
| `ldc=4097`, `B=4 MiB`, `kc=2048` | 3737.7 GOPS | **3937.8 GOPS** | 3857.9 GOPS | 3918.6 GOPS |
| `ldc=4097`, `B=8 MiB`, `kc=2048` | 3748.9 GOPS | **3954.8 GOPS** | 3859.9 GOPS | 3904.9 GOPS |
| `ldc=4097`, `B=8 MiB`, `kc=4096` | 3858.4 GOPS | **3964.4 GOPS** | **3857.2 GOPS** | 3855.2 GOPS |

Winning selections:

- **`bm_sme_i16gemm_i32`**: **`1x4` (`MR = 16, NR = 64`)** beats `2x2` by +2.2% to +7.1% on every workload, reaching **3,989.5 GOPS (99.6% of silicon ceiling)** with 1-vector A loads (`64 B/k-pair`) amortized across 4-vector B loads (`256 B/k-pair`), paired with `1x3`, `1x2`, `1x1`, and `2x1` (`32x16`) tail micro-kernels.
- **`bm_sme_i16gemm_i64`**: **`2x4` (`MR = 16, NR = 32`)** reaches **3,950.0 GOPS (98.8% of silicon ceiling)** with 2x smaller packed-B stride and half the packed-A traffic of `1x8`, paired with `1x8` (`8x64`) and `1x4` (`8x32`) for `rows <= 8` tails plus `2x3`, `2x2`, and paired `4x1` (`32x8`) for column remainders.

### Packer bandwidth shootout (`1T`, `4096 x 2048` `int16` = 32 MiB read+write)

| Packer | Layout | Bandwidth (rw) | Time |
| --- | --- | ---: | ---: |
| `pack_a` `i32` (2-way) ZA32 4-tile | `16 x 64` pairs | **127.76 GB/s** | 0.263 ms |
| `pack_a` `i32` (2-way) NEON 4x4 | helper threads | 54.07 GB/s | 0.621 ms |
| `pack_a` `i64` (4-way) ZA64 8-tile | `16 x 32` quads | **169.88 GB/s** | 0.198 ms |
| `pack_a` `i64` (4-way) NEON 2x2 | helper threads | 89.01 GB/s | 0.377 ms |
| `pack_b` `i32` (2-way) 32-col walk | `vzip` | 70.60 GB/s | 0.238 ms |
| `pack_b` `i32` (2-way) 64-col walk | `vzip` | 79.50 GB/s | 0.211 ms |
| `pack_b` `i32` (2-way) **128-col grouped** | 2x `NR=64` | **89.79 GB/s** | 0.187 ms |
| `pack_b` `i64` (4-way) 32-col walk | `vzip` | 70.05 GB/s | 0.240 ms |
| `pack_b` `i64` (4-way) 64-col walk | `vzip` | 79.19 GB/s | 0.212 ms |
| `pack_b` `i64` (4-way) **128-col grouped** | 4x `NR=32` | **88.10 GB/s** | 0.190 ms |

## macOS 27.2 Apple exact Int16 matmul audit

Every Apple framework on macOS 27.2 was probed directly for signed 16-bit integer matrix multiplication:

| Apple API / Formulation | Supported? | Exact range | Measured rate (`1024^3` / `2048^3` / `4096^3`) | Notes |
| --- | --- | --- | --- | --- |
| `MPSMatrixMultiplication` `Int16 -> Int32` | **No** (`SIGABRT`) | — | — | Asserts `Only outputs of MPSDataTypeFloat32 are supported for this input type.` |
| `MPSMatrixMultiplication` `Int16 -> Int64` | **No** (`SIGABRT`) | — | — | Same assertion |
| `MPSMatrixMultiplication` `Int16 -> Float32` | Yes (GPU) | Bounded `\|sum\| <= 2^24` | 2.24 / 2.48 / 2.51 TOPS | `0/64` errors bounded; **`64/64` wrong** on full-range `int16` |
| `MPSGraph` native `si16`/`si32`/`si64` `matmul` (`L1`/`L0`) | **No** (`SIGABRT`) | — | — | MLIR error: `'mps.matmul' op operand #0 must be tensor of floating point values` |
| `MPSGraph` `cast(i16->f32) -> matmul -> cast(i32)` (`L1`/`L0`) | Yes (GPU) | Bounded `\|sum\| <= 2^24` | 4.61 / 6.10 / 6.57 TOPS | `0/64` errors bounded; fails exactness past `2^24` |
| `Accelerate BNNSMatMul` `Int16 -> {Int16, Int32, Float32}` | **No** (`rc = -1`) | — | — | Returns `-1` on all three combinations |
| `Accelerate cblas_sgemm` (e2e `vDSP` / pure `f32`) | Yes (CPU) | Bounded `\|sum\| <= 2^24` | e2e 2.23–2.75 / pure 3.05–3.36 TOPS | Fails exactness past `2^24` |
| `Accelerate cblas_dgemm` (e2e `vDSP` / pure `f64`) | Yes (CPU) | **Full-range `int16` (`K <= 2^23`)** | e2e 0.72–0.78 / pure 0.82–0.83 TOPS | Only exact Apple path for full-range `int16 -> int32/int64` |
| 10-core tiled NEON (`vmlal_s16` / `vmull_s16+vaddw_s32`) | Yes (CPU) | Full-range `i32` / `i64` | `i32`: 0.73–0.82 / `i64`: 0.30–0.33 TOPS | Reference multi-core ARM64 NEON baseline |

Key takeaway on precision domains:

- Apple ships **zero native integer matmul kernels** for `int16 -> int32` or `int16 -> int64` in MPS, MPSGraph, or BNNS on macOS 27.2.
- When inputs are artificially bounded so every output satisfies $|\sum a_p b_p| < 2^{24}$ (`sme.i16gemm.i32`), `MPSGraph` `cast(i16->f32) -> matmul -> cast(i32)` runs on the 20-core G16 GPU at up to 6.58 TOPS (faster than the 4.00 TOPS two-engine CPU silicon ceiling on large cubes) while `MPSMatrixMultiplication` (`Int16->Float32`) plateaus at 2.51 TOPS and `cblas_sgemm` plateaus at 3.36 TOPS.
- For **full-range signed `int16_t`** (anything where $|\sum a_p b_p| \ge 2^{24}$, including `sme.i16gemm.i64`), every float32 CPU and GPU baseline fails exactness (`64/64` mismatches), leaving `Accelerate cblas_dgemm` (~0.82–0.92 TOPS) as Apple's only exact library path.

## Engine architecture (`src/sme_i16gemm.c`)

Both `bm_sme_i16gemm_i32` and `bm_sme_i16gemm_i64` share a 100% Apple-compute-free C11 + SME2 + NEON architecture compiled with `-mcpu=apple-m4`:

- **Feature probes**: `bm_sme_i16i32_present()` checks `bm_sme_present()` + `hw.optional.arm.SME_I16I32` (fallback `FEAT_SME_I16I32`); `bm_sme_i16i64_present()` checks `bm_sme_present()` + `hw.optional.arm.FEAT_SME_I16I64` (fallback `SME_I16I64`).
- **Exact odd-`k` zero-padding**: `i32` pads `k` to multiples of 2 (`pad_even`) and `i64` pads `k` to multiples of 4 (`pad_quad`) with explicit zero-fill in both ZA/NEON packers and unpacked-B streaming tails, making arbitrary `k` (`1, 2, 3, 5, 7, 17, 65, 4097`) bit-exact.
- **Modular `int32` wrap with zero UB**: every scalar fallback and 1-wide NEON tail in `bm_sme_i16gemm_i32` accumulates in `uint32_t` before casting to `int32_t`, matching `SMOPA.S` two's-complement wrap with zero signed-overflow UB under UBSan.
- **Multi-pipeline dispatch**:
  - **1-wide normal-mode NEON GEMV / outer product** (`m == 1`, `n == 1`, `k == 1`) running across all performance cores without SME packing (`195–227 GB/s`, up to 98.9% DRAM bandwidth).
  - **Thin-`m` unpacked-B streaming** (`m <= 64`, `n > NR`, `k > 32`) interleaving B in streaming vectors (`svzip`) without packing B, plus a single-streaming-entry `1T` fast path for small calls.
  - **Single-pass dynamic row-block pack-ahead** (`panels_ahead_dyn`): 2 SME2 engines + up to 4 helpers splitting strip 0 of B (`RAMP0_COLS = 128`) and NEON-packing unclaimed `a_state[b]` blocks while engines overlap SME A-packing with panel-0 packing, then claiming row blocks from opposite ends (`claim_lo`/`claim_hi` and paired `claim_lo2`/`claim_hi2`) over a lock-free 2-slot ring buffer with single-writer `panel_ready` synchronization.
  - **Multi-pass pack-ahead** (`panels_ahead`): lock-free 2-slot ring with strip-owned odd-block balancing (`(t % strips) % parts == part`), ensuring every `C` element is owned by one fixed engine across all `k`-passes.
  - **Tall macro-block pipeline** (`tall_ahead`): 2-slot 16-block NEON A-ring + grouped B passes across arbitrary outer `k`-passes and column groups.
  - **Shallow-wide column-cut pack-ahead** (`col_ahead`): per-engine 2-slot column rings with 2 dedicated B-pack helpers per engine.
  - **2-slot 128-byte-aligned scratch cache**: non-blocking `pthread_mutex_trylock` reuse up to 48 MiB (freed at library unload), with single-asm `ldaxr`/`wfe`/`clrex` waits outside TSan and `sched_yield` under TSan.

## Head-to-head results (`--reps 12 --sweeps 5 --cold`)

Every run verifies `exact_mismatches = 0` (`tol = 0`) on 256 sampled entries, and `2048x2048x2048` performs a full **4,194,304-element** bit-exact check against an independent pure-integer NEON reference cross-checked with scalar `int64_t` dot products (`exact=4194304 exact_mismatches=0 tol=0`).

### `sme.i16gemm.i64` (full-range `int16 -> int64` vs Apple fastest exact & 10-core NEON)

| Shape | Fastest Apple | Base hot | Ours hot | Hot ratio | Cold ratio | Ours TOPS | vs `dgemm.e2e` | vs 10T NEON |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256x256x256` | `dgemm.pure` | 0.071 ms | 0.017 ms | **4.101x** | **2.331x** | 1.93 | 5.31x | 6.34x |
| `512x512x512` | `dgemm.pure` | 0.331 ms | 0.099 ms | **3.335x** | **2.908x** | 2.71 | 4.40x | 8.16x |
| `768x768x768` | `dgemm.pure` | 0.951 ms | 0.277 ms | **3.437x** | **3.434x** | 3.28 | 4.12x | 10.08x |
| `1000x1000x1000` | `dgemm.pure` | 2.031 ms | 0.563 ms | **3.607x** | **3.486x** | 3.55 | 4.24x | 10.47x |
| `1024x1024x1024` | `dgemm.pure` | 2.506 ms | 0.599 ms | **4.182x** | **4.162x** | 3.58 | 4.77x | 11.45x |
| `1536x1536x1536` | `dgemm.pure` | 8.759 ms | 1.928 ms | **4.542x** | **4.541x** | 3.76 | 4.91x | 11.24x |
| `2048x2048x2048`* | `dgemm.pure` | 20.620 ms | 4.469 ms | **4.614x** | **4.600x** | **3.84** | 4.88x | 15.98x |
| `3072x3072x3072` | `dgemm.pure` | 68.456 ms | 14.992 ms | **4.566x** | **4.624x** | **3.87** | 4.83x | 12.14x |
| `4096x4096x4096` | `dgemm.pure` | 166.448 ms | 36.115 ms | **4.609x** | **4.663x** | **3.81** | 4.64x | 38.88x |
| `4097x4097x4097` | `dgemm.pure` | 171.393 ms | 37.163 ms | **4.612x** | **4.712x** | **3.70** | 4.87x | 13.24x |
| `8192x1024x8192` | `dgemm.pure` | 154.427 ms | 36.305 ms | **4.254x** | **4.392x** | **3.79** | 5.09x | 15.20x |
| `1024x4096x2048` | `dgemm.pure` | 21.176 ms | 4.488 ms | **4.719x** | **4.786x** | **3.83** | 5.18x | 22.00x |
| `128x4096x1024` | `dgemm.pure` | 1.642 ms | 0.443 ms | **3.704x** | **3.655x** | 2.42 | 4.65x | 9.08x |
| `16x4096x4096` | `dgemm.pure` | 2.905 ms | 0.374 ms | **7.771x** | **8.083x** | 1.44 | 11.72x | 13.05x |
| `1x4096x4096` | `dgemv.t.pure` | 0.821 ms | 0.229 ms | **3.581x** | **3.443x** | 0.15 | 10.01x | 4.73x |
| `4096x1x4096` | `dgemm.pure` | 0.593 ms | 0.172 ms | **3.448x** | **3.455x** | 0.20 | 11.98x | 0.90x |
| `4096x4096x1` | `dger.pure` | 1.640 ms | 0.592 ms | **2.769x** | **2.660x** | 0.06 | 6.98x | 3.08x |
| `4096x4096x17` | `dgemm.pure` | 2.272 ms | 1.120 ms | **2.029x** | **1.980x** | 0.51 | 4.04x | 1.82x |

\*`2048x2048x2048`: `exact=4194304 exact_mismatches=0 tol=0` on both sides. Across `1024^3..4097^3`, `bm_sme_i16gemm_i64` beats pre-converted `cblas_dgemm` (`dgemm.pure`) by **4.18x–4.72x** while consuming **2.6x–5.5x less total CPU time**, and hits **96.7%** of the 4.00 TOPS `SMOPA.D` hardware ceiling at `3072^3` and **226.5 GB/s (98.9% DRAM)** at `4096x4096x1`.

### `sme.i16gemm.i32` (bounded `|sum| < 2^24` vs all working exact Apple baselines & 10-core NEON)

| Shape | Fastest Apple | Base hot | Ours hot | Hot ratio | Cold ratio | Ours TOPS | vs `sgemm.e2e` | vs `sgemm.pure` | vs `mps.i16.ev` | vs 10T NEON |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256x256x256` | `sgemm.pure` | 0.019 ms | 0.016 ms | **1.170x** | 0.701x | 2.07 | **2.21x** | **1.16x** | **9.33x** | 3.16x |
| `512x512x512` | `sgemm.pure` | 0.098 ms | 0.097 ms | **1.018x** | 0.973x | 2.78 | **2.31x** | **1.03x** | **2.33x** | 4.72x |
| `768x768x768` | `sgemm.pure` | 0.262 ms | 0.278 ms | 0.945x | 0.979x | 3.26 | **1.92x** | 0.95x | **1.65x** | 5.14x |
| `1000x1000x1000` | `mpsg.l1.ev` | 0.488 ms | 0.564 ms | 0.866x | 0.819x | 3.55 | **1.73x** | 0.99x | **1.70x** | 4.85x |
| `1024x1024x1024` | `mpsg.l1.ev` | 0.492 ms | 0.605 ms | 0.814x | 0.789x | 3.55 | **1.82x** | **1.15x** | **1.60x** | 10.13x |
| `1536x1536x1536` | `mpsg.l1.ev` | 1.317 ms | 1.905 ms | 0.692x | 0.680x | **3.81** | **1.37x** | **1.07x** | **1.59x** | 6.12x |
| `2048x2048x2048`* | `mpsg.l0.ev` | 2.837 ms | 4.415 ms | 0.643x | 0.635x | **3.89** | **1.40x** | **1.21x** | **1.57x** | 16.00x |
| `3072x3072x3072` | `mpsg.l1.ev` | 9.085 ms | 14.823 ms | 0.613x | 0.612x | **3.91** | **1.34x** | **1.20x** | **1.56x** | 8.41x |
| `4096x4096x4096` | `mpsg.l1.ev` | 20.885 ms | 35.225 ms | 0.593x | 0.592x | **3.90** | **1.28x** | **1.18x** | **1.56x** | 33.82x |
| `4097x4097x4097` | `mpsg.l0.ev` | 22.342 ms | 36.577 ms | 0.611x | 0.607x | **3.76** | **1.48x** | **1.38x** | **1.87x** | 11.95x |
| `8192x1024x8192` | `mpsg.l1.ev` | 22.269 ms | 35.673 ms | 0.624x | 0.624x | **3.85** | **1.37x** | **1.12x** | **1.54x** | 11.96x |
| `1024x4096x2048` | `mpsg.l0.ev` | 2.907 ms | 4.429 ms | 0.656x | 0.650x | **3.88** | **1.60x** | **1.38x** | **1.58x** | 18.80x |
| `128x4096x1024` | `mpsg.l0.ev` | 0.446 ms | 0.429 ms | **1.039x** | 0.596x | 2.50 | **2.27x** | **1.25x** | **1.77x** | 7.13x |
| `16x4096x4096` | `mps.i16.ev` | 0.630 ms | 0.235 ms | **2.681x** | **2.115x** | 2.29 | **11.14x** | **5.94x** | **2.65x** | 18.55x |
| `1x4096x4096` | `sgemv.t.pure` | 0.332 ms | 0.188 ms | **1.764x** | **1.721x** | 0.18 | **7.98x** | **1.88x** | **48.87x** | 5.65x |
| `4096x1x4096` | `sgemm.pure` | 0.326 ms | 0.174 ms | **1.875x** | **1.879x** | 0.19 | **8.54x** | **1.82x** | **4.71x** | 0.90x |
| `4096x4096x1` | `mps.i16.ev` | 0.372 ms | 0.341 ms | **1.090x** | **1.337x** | 0.10 | **10.11x** | **5.18x** | 0.95x | 1.97x |
| `4096x4096x17` | `mps.i16.ev` | 0.488 ms | 0.533 ms | 0.916x | **1.041x** | 1.07 | **4.51x** | **1.78x** | 0.89x | 1.92x |

\*`2048x2048x2048`: `exact=4194304 exact_mismatches=0 tol=0` on both sides. Notes:

- `bm_sme_i16gemm_i32` sustains **3.89–3.91 TOPS (97.1%–97.7% of the 4.005 TOPS `SMOPA.S` silicon ceiling)** on `2048^3`–`4096^3`.
- Against **CPU Accelerate**, `bm_sme_i16gemm_i32` beats end-to-end `cblas_sgemm.e2e` on **18 / 18 shapes (1.28x–11.14x)** and beats pre-converted `cblas_sgemm.pure` on **16 / 18 shapes (1.03x–5.94x)**, and beats **GPU `MPSMatrixMultiplication` (`Int16 -> Float32`)** on **17 / 18 shapes (1.54x–48.87x)**.
- On large bounded-input cubes (`1000^3..4097^3`), 20-core G16 GPU `MPSGraph` `cast(i16->f32) -> matmul -> cast(i32)` achieves 4.6–6.58 TOPS (0.59x–0.87x vs 2 CPU SME engines). Whenever inputs exceed the float32 exact mantissa bound ($|\sum| \ge 2^{24}$), `MPSGraph`, `MPS`, and `cblas_sgemm` all lose precision and fail exactness, leaving `cblas_dgemm` (~0.82–0.92 TOPS), where `bm_sme_i16gemm_i32` leads by **4.2x–4.8x**.

## 40-shape seeded random survey (`seed = 74`)

40 log-uniform random shapes in `[1, 4096]^3` ($2 m n k \le 32\text{ Gop}$, `--reps 8 --sweeps 1`), run for both `sme.i16gemm.i32` and `sme.i16gemm.i64` (**80 pairs total**):

| Case | Exact mismatches | Wins (`>= 1.00x`) | `>= 0.97x` | Geomean vs Apple fastest | Median | Min / Max | Geomean vs Apple e2e | Geomean vs 10T NEON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sme.i16gemm.i32` | **0 / 40** | **28 / 40 (70.0%)** | 31 / 40 | **1.331x** | 1.163x | 0.433x / 30.512x | **2.517x** | **2.499x** |
| `sme.i16gemm.i64` | **0 / 40** | **32 / 40 (80.0%)** | 32 / 40 | **1.734x** | 1.862x | 0.433x / 12.543x | **3.039x** | **2.534x** |

Every remaining sub-`1.0x` shape on `sme.i16gemm.i64` is a microsecond-scale call (`< 8 us`, such as `1059x11x3`, `318x61x27`, `3x56x3`, `145x4x2`, `1063x3x4`).

## Verification

- `tests/test_i16gemm.m` covers feature probes, argument/NULL/overflow/zero-dimension validation (`C` untouched on error), all `1..67` ragged boundaries and `k % 4` remainders, adversarial `INT16_MIN * INT16_MIN` extremes up to `k = 8193` (proving exact `int64` accumulation past `INT32_MAX` and exact UB-free modular two's-complement wrap in `int32`), canceling multi-pass `k` proofs across every pipeline path (including unequal-strip multi-group `tall_ahead`), guard canaries, busy-pool fallback, 6-caller concurrent stress, and hardware parity (`i16gemm_hw`) against `cblas_dgemm`, `cblas_sgemm`, `MPSMatrixMultiplication`, and `MPSGraph`.
- Clean 0-warning builds across Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`), and ThreadSanitizer (`-DBM_SANITIZE=thread`, 0 data races on `test_i16gemm` and `i16gemm_hw`).
- `tests/check_streaming.sh` verifies `0` SVE instructions outside streaming functions across `libbaremetal.dylib`, `bm`, and `test_i16gemm`; `otool -L libbaremetal.dylib` links zero Apple compute frameworks; all four `--corrupt ours/base` negative probes exit `1`.
