# SME2 FP64 DGEMM (`bm_sme_dgemm`)

Double-precision general matrix multiplication ($C = A B$, row-major `double`, `m x n x k`) using Apple Silicon SME2 `FEAT_SME_F64F64` (`FMOPA.D`), with zero Apple compute frameworks linked into `libbaremetal.dylib`.

All measurements below were taken on Apple M4 Pro (`Mac16,7`, 10 performance cores across two 16 MiB L2 clusters, 128 KiB L1D per performance core, 128-byte cache lines, 512-bit streaming vector length `SVL = 64` bytes, ~229 GB/s memory bandwidth, macOS 27.2).

## Hardware `FMOPA.D` ceiling

At `SVL = 64` bytes, each `double` vector holds `TILE = 8` elements and ZA provides eight independent 8 x 8 `ZA64` accumulator tiles (`za0.d..za7.d`). Each `FMOPA.D` instruction executes $8 \times 8 = 64$ fused multiply-adds (`128` FLOPs).

Load-free `svmopa_za64_f64_m` inner-loop measurements (`64M` instructions per thread):

| Configuration | Active ZA64 tiles | 1-thread GFLOPS | 2-thread GFLOPS | ns / `FMOPA.D` | Cycles / `FMOPA.D` (4.512 GHz P-core) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1-tile | 1 | 125.5 | — | 1.020 | 4.60 |
| 2-tile | 2 | 251.0 | — | 0.510 | 2.30 |
| 4-tile (`2x2`) | 4 | 502.0 | 1003.2 | 0.255 | 1.15 |
| 8-tile (`2x4` / `4x2`) | 8 | 502.0 | 1003.2 | 0.255 | 1.15 |

Key hardware facts:

- **4-cycle tile latency, 1 `FMOPA.D` / SME clock**: 1 tile saturates at 25% (`125.5` GFLOPS), 2 tiles at 50% (`251.0` GFLOPS), and 4 or 8 independent tiles saturate the full **502.0 GFLOPS per P-cluster engine** (`~3.92 GHz` SME matrix clock, `1003.2 GFLOPS` across the two P-cluster engines).
- **Efficiency-cluster engine**: M4 Pro also exposes a third SME2 engine on the efficiency cluster (~80–85 GFLOPS steady-state). Apple Accelerate (`cblas_dgemm` / `vDSP_mmulD`) dispatches across all three engines (`2P + 1E`, ~2.8–3.0x CPU time per wall time, `ECPU ~ 0.50–0.65`) on medium and large shapes (`~1088 GFLOPS` combined ceiling). `bm_sme_dgemm` runs compute on the two performance-cluster engines (`1003.2 GFLOPS` ceiling) and uses idle performance cores strictly for normal-mode NEON packing.

## Micro-kernel shootout: `2x2` vs `2x4` vs `4x2`

On L1-hot packed panels (`kc = 1024`), `2x2` (4-tile `16x16`), `2x4` (8-tile `16x32`), `4x2` (8-tile `32x16`), and `1x8` (8-tile `8x64`, packed B) all reach **501.7–502.2 GFLOPS** (1T) / **1002.6–1003.0 GFLOPS** (2T), 99.96% of the hardware ceiling. Unpacked `1x8` at `ldb = 4096` achieves `331.6 GFLOPS` (1T) / `545.8 GFLOPS` (2T).

Under realistic L2-streaming full-stride (`ldc = 4096`) panel walks on 1 performance engine (`502.0 GFLOPS` ceiling), operand reuse and load balance separate the tile shapes decisively:

| Workload (`ldc = 4096`, 1T) | `2x2` (`16x16`, 4 tiles) | `2x4` (`16x32`, 8 tiles) | `4x2` (`32x16`, 8 tiles) | `2x4` % ceiling |
| --- | ---: | ---: | ---: | ---: |
| `B = 2 MiB, kc = 512, acc = 1` | 453.9 GF | **462.3 GF** | 430.8 GF | 92.1% |
| `B = 4 MiB, kc = 1024, acc = 0` | 484.1 GF | **496.0 GF** | 479.9 GF | 98.8% |
| `B = 4 MiB, kc = 1024, acc = 1` | 471.4 GF | **476.3 GF** | 460.6 GF | 94.9% |
| `B = 4 MiB, kc = 2048, acc = 0` | 488.8 GF | **496.8 GF** | 481.1 GF | 99.0% |
| `B = 8 MiB, kc = 1024, acc = 0` | 487.6 GF | **497.3 GF** | 474.3 GF | 99.1% |
| `4096^3` half (`kc = 1024, acc = 0`) | 486.9 GF | **496.5 GF** | 468.6 GF | 98.9% |
| `4096^3` half (`kc = 2048, acc = 0`) | 480.4 GF | **484.8 GF** | 474.6 GF | 96.6% |

**Winning micro-kernel**: 8-tile **`2x4` (`MR = 16`, `NR = 32` doubles)** wins every single L2-streaming case by +1.8% to +7.3% over `2x2` and `4x2`:

- **Exact cache-line geometry**: `MR = 16` doubles = **128 bytes** (1 cache line per k-step of packed A), `NR = 32` doubles = **256 bytes** (2 cache lines per k-step of packed B), and `MR x KCMAX = 16 x 1024 x 8` = **128 KiB** (exact fit for one performance core's L1D).
- **Higher arithmetic intensity**: `2x4` computes `512` `double` outputs per `16 + 32 = 48` loaded operands (`10.67` FMAs/load) versus `256 / 32 = 8.0` for `2x2` (+33%), cutting packed-A streaming traffic in half compared to `2x2` and cutting C store passes in half compared to `4x2`.
- **Zero-waste tail micro-kernels**:
  - `1x8` (`wide_packed_block` / `wide_block`, `8x64` doubles) and `1x4` (`8x32`) for `m <= 8` and trailing `1..8` rows.
  - `2x2` (`16x16`), `2x3` (`16x24`), and paired **`4x1`** (`32x8`, 4 tiles across two adjacent 16-row blocks) for non-multiple column tails (`n % 32`).

## Architecture and FP64 byte budgets

Because `double` operands are 8 bytes (2x wider than `float`), every buffer budget in `src/sme_dgemm.c` is sized directly in bytes to match M4 Pro's 128 KiB L1D and 16 MiB P-cluster L2:

- **Feature probe**: `bm_sme_f64_present()` checks `bm_sme_present()` plus `hw.optional.arm.FEAT_SME_F64F64` (falling back to `hw.optional.arm.SME_F64F64`), cached in a relaxed atomic.
- **Pass depths**: `KCMAX = 1024` (128 KiB packed A block = exact L1D), `KCMAX_BIG = 2048` past `BIG_B_BYTES = 32 MiB`, and `KC_DEEP = 4096` for large-C multi-pass shapes (capped at `KCMAX = 1024` when `C <= 12 MiB` or narrow `n < 512` with `C <= 16 MiB` so A stays L1D-hot and C stays L2-hot).
- **Packed-B panel budgets**: `PANEL_DOUBLES = 262,144` (`2 MiB`) under `BIG_B_BYTES`, `BIG_PANEL_DOUBLES = 1,048,576` (`8 MiB`) past it. Non-temporal `stnp` B packing engages for 128-byte-aligned large panels (`>= 8 MiB`), with a normal NEON fallback under ThreadSanitizer.
- **Single-pass dynamic row balance (`dgemm_panels_ahead_dyn`)**: two-slot lock-free ring buffer for B panels, `RAMP0_COLS = 128` first strip (`strips >= 3`) to launch engines immediately, startup helpers splitting strip 0 of B and NEON-packing unclaimed `a_state[b]` blocks, two-ended atomic row claiming (`claim_lo` / `claim_hi`, plus `claim_lo2` / `claim_hi2` with `4x1` pairing on `1..8` column tails).
- **Tall NEON macro-block pipeline (`dgemm_tall_ahead`)**: for `m > 2048` (`blocks_a_part > 64`) or deep narrow-n shapes (`n in [33, 511]`, `k > kc`, `A >= 32 MiB` or `n >= 64`). Packs 256-row (16-block) macro-blocks of A with normal-mode NEON 2x2 transposes into a 2-slot ring buffer, supports multi-pass `k` and 16 MiB outer macro-column groups (`TALL_MAX_B_DOUBLES = 2,097,152`), and double-buffers B on single-strip narrow-deep shapes.
- **Shallow-wide column-cut pack-ahead (`dgemm_col_ahead`)**: for `m < 256`, `n >= 512`, `B >= 2 MiB`, gives each engine two dedicated helpers packing into private 2-slot column rings (`512 KiB` strips).
- **Unpacked-B thin-m streaming (`dgemm_thin_unpacked`)**: for `m in [9, 64]` with `n > 32`, streams unpacked B directly with `2x4`, `2x3`, `2x2`, and `1x8` tails; uses a single-streaming-entry `thin_unpacked_small_1t` with 4-tile `16x16` A-packing for tiny single-thread calls.
- **Single-streaming-entry strips (`dgemm_strip`, `pack_a_rows`)**: enters streaming mode once per strip (with `4x1` block pairing on `1..8` column tails) instead of per 16-row block.
- **Normal-mode NEON 1-wide fast paths (`dgemv_n1_part`, `dgemv_m1_part`)**: handles `n == 1` (4-row unrolled NEON dot product across performance cores) and `m == 1` (row-split sequential B streaming into L1D-hot per-core partials, eliminating power-of-2 row-stride aliasing) at full memory bandwidth without SME packing.
- **2-slot 128-byte-aligned scratch cache**: reuses pre-faulted scratch buffers up to 48 MiB via non-blocking `pthread_mutex_trylock` (falling back to aligned heap allocation under concurrent contention and freeing cleanly at library unload), eliminating repeated macOS Mach `vm_allocate` / zero-fill page-fault / `vm_deallocate` overhead on medium and large calls.
- **Wait primitives & TSan safety**: helper waits use `ldaxr` / `wfe` / `clrex` outside TSan and `sched_yield` under TSan; `tests/check_streaming.sh` verifies zero SVE instructions outside streaming mode across every built binary.

## Head-to-head results vs Accelerate (`--sweeps 5 --cold`)

Benchmarked via `bm vs sme.dgemm --sweeps 5 --cold`, racing `bm_sme_dgemm` against the fastest verified Accelerate baseline (`cblas_dgemm`, `vDSP_mmulD`, and for 1-wide dimensions `cblas_dgemv` / `cblas_dgemv(trans)` / `vDSP_vclrD+cblas_dger`) with exact `k / 1024` verification (`max_err = 0, tol = 0` on 256 sampled entries for both sides).

### Core square shapes

| Shape | Fastest Accelerate | Base hot | Ours hot | Hot ratio | Ours GFLOPS | Base cold | Ours cold | Cold ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256x256x256` | `cblas_dgemm`, `vDSP_mmulD` | 0.071 ms | 0.058 ms | **1.222x** | 578.6 | 0.077 ms | 0.066 ms | **1.167x** |
| `512x512x512` | `cblas_dgemm`, `vDSP_mmulD` | 0.331 ms | 0.330 ms | 1.002x | 812.4 | 0.337 ms | 0.341 ms | 0.989x |
| `768x768x768` | `vDSP_mmulD`, `cblas_dgemm` | 1.005 ms | 0.953 ms | **1.055x** | 951.0 | 1.007 ms | 0.957 ms | **1.053x** |
| `1000x1000x1000` | `vDSP_mmulD`, `cblas_dgemm` | 2.026 ms | 2.102 ms | 0.964x | 951.4 | 2.031 ms | 2.102 ms | 0.966x |
| `1024x1024x1024` | `vDSP_mmulD`, `cblas_dgemm` | 2.491 ms | 2.244 ms | **1.110x** | 957.0 | 2.507 ms | 2.241 ms | **1.119x** |
| `1500x1500x1500` | `vDSP_mmulD`, `cblas_dgemm` | 7.895 ms | 7.146 ms | **1.105x** | 944.5 | 7.919 ms | 7.128 ms | **1.111x** |
| `1536x1536x1536` | `cblas_dgemm`, `vDSP_mmulD` | 8.763 ms | 7.610 ms | **1.152x** | 952.5 | 8.744 ms | 7.585 ms | **1.153x** |
| `2000x2000x2000` | `vDSP_mmulD`, `cblas_dgemm` | 18.268 ms | 17.091 ms | **1.069x** | 936.2 | 18.249 ms | 17.038 ms | **1.071x** |
| `2048x2048x2048` | `cblas_dgemm`, `vDSP_mmulD` | 20.495 ms | 18.338 ms | **1.118x** | 936.8 | 20.468 ms | 18.288 ms | **1.119x** |
| `3072x3072x3072` | `vDSP_mmulD`, `cblas_dgemm` | 68.733 ms | 63.307 ms | **1.086x** | 915.9 | 69.168 ms | 63.184 ms | **1.095x** |
| `4096x4096x4096` | `cblas_dgemm`, `vDSP_mmulD` | 163.223 ms | 150.062 ms | **1.088x** | 915.9 | 163.262 ms | 149.583 ms | **1.091x** |
| `4097x4097x4097` | `cblas_dgemm`, `vDSP_mmulD` | 168.540 ms | 147.731 ms | **1.141x** | 931.0 | 168.456 ms | 147.663 ms | **1.141x** |

Notes:
- `512^3` is a statistical tie (`1.002x` hot, `0.989x` cold).
- On `1000^3`, `bm_sme_dgemm` sustains `951.4 GFLOPS` (**94.8%** of the two-P-engine `1003.2 GFLOPS` ceiling) while using 8% less CPU time (`5.46 ms` vs `5.94 ms`); Accelerate reaches `987.1 GFLOPS` by engaging the third efficiency-cluster SME2 engine (`ECPU ~ 0.52`).
- Across `1024^3..4097^3`, `bm_sme_dgemm` leads by **6.9% to 15.3%** both hot and cold while consuming **5% to 27% less CPU time** than Accelerate.

### Rectangular and 1-wide shapes

| Shape | Fastest Accelerate | Base hot | Ours hot | Hot ratio | Base cold | Ours cold | Cold ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1000x3000x1000` | `vDSP_mmulD` | 7.008 ms | 6.280 ms | **1.116x** | 6.981 ms | 6.334 ms | **1.102x** |
| `1024x4096x2048` | `cblas_dgemm`, `vDSP_mmulD` | 21.306 ms | 18.176 ms | **1.172x** | 21.255 ms | 18.179 ms | **1.169x** |
| `2048x4096x2048` | `cblas_dgemm`, `vDSP_mmulD` | 41.430 ms | 36.448 ms | **1.137x** | 41.367 ms | 36.540 ms | **1.132x** |
| `8192x1024x1024` | `vDSP_mmulD`, `cblas_dgemm` | 18.152 ms | 17.828 ms | **1.018x** | 18.255 ms | 17.872 ms | **1.021x** |
| `4096x1024x4096` | `vDSP_mmulD` | 38.939 ms | 37.564 ms | **1.037x** | 39.152 ms | 37.524 ms | **1.043x** |
| `128x4096x1024` | `vDSP_mmulD`, `cblas_dgemm` | 1.660 ms | 1.419 ms | **1.170x** | 1.652 ms | 1.404 ms | **1.177x** |
| `23x4096x4096` | `vDSP_mmulD`, `cblas_dgemm` | 3.085 ms | 1.410 ms | **2.188x** | 3.103 ms | 1.407 ms | **2.205x** |
| `1024x256x4096` | `cblas_dgemm`, `vDSP_mmulD` | 2.482 ms | 2.489 ms | 0.997x | 2.476 ms | 2.437 ms | **1.016x** |
| `4096x4096x17` | `vDSP_mmulD`, `cblas_dgemm` | 2.273 ms | 1.061 ms | **2.142x** | 2.293 ms | 1.060 ms | **2.165x** |
| `8x4096x4096` | `vDSP_mmulD`, `cblas_dgemm` | 2.864 ms | 1.183 ms | **2.421x** | 2.871 ms | 1.216 ms | **2.361x** |
| `1x4096x4096` | `vDSP_mmulD`, `cblas_dgemv(trans)` | 0.822 ms | 0.555 ms | **1.481x** | 0.835 ms | 0.574 ms | **1.453x** |
| `4096x1x4096` | `cblas_dgemv`, `vDSP_mmulD` | 0.600 ms | 0.595 ms | 1.009x | 0.606 ms | 0.608 ms | 0.995x |
| `4096x4096x1` | `vDSP_vclrD+cblas_dger` | 1.573 ms | 1.100 ms | **1.430x** | 1.571 ms | 1.109 ms | **1.417x** |

## 60-shape random survey (`seed = 64`) and boundary sweep

Across 60 log-uniform random shapes in `[32, 4096]^3` (`2 m n k <= 16e9`, `m k + k n + m n <= 64M`, `seed = 64`, `--sweeps 1`):

- **Wins (`>= 1.00x`)**: **46 / 60 (76.7%)** (up from 36 / 60 initial)
- **Within 3% (`>= 0.97x`)**: **51 / 60 (85.0%)**
- **Geometric mean**: **1.1150x** (median **1.1185x**)
- **Net time ahead of Accelerate**: **-7.549 ms** across the 60 shapes (`0.353 ms` total lost across the 14 slower shapes, down 9.7x from `3.412 ms` initial)
- **Remaining sub-0.96x shapes**: two microsecond shapes (`79x33x565`: 12 us vs 18 us, +6 us; `32x306x90`: 4 us vs 5 us, +1 us), `48x135x36` (1 us tie), `59x55x2768` (0.940x, +4 us), `920x323x493` (0.933x, +25 us), and two large shapes where Accelerate engages all three SME2 engines to reach 993–1004 GFLOPS while `bm_sme_dgemm` sustains 925–952 GFLOPS on two P-engines (`2469x624x293`: 0.931x; `2914x784x629`: 0.948x).

An adversarial **19-pair (38-shape) dispatch-boundary sweep** straddling every path threshold (`m = 8/9, 16/17, 32/33, 48/49, 64/65, 255/256, 2048/2064`; `n = 32/33, 63/64, 511/512, 1023/1024`; `k = 8/9, 32/33, 512/513, 1024/1025, 2048/2049`; and B byte caps at 2 MiB, 16 MiB, and 32 MiB) measured **0 cliffs** (`min = 0.958x`, `max = 2.522x`, 35 / 38 winning `>= 1.00x`).

## Correctness and verification

`tests/test_dgemm.c` exercises:

- **Strict IEEE-754 binary64 accumulation**: full 53-bit significand inputs verified against a 106-bit Dekker double-double reference (`|got - ref| <= k * 2^-53 * sum|a_p b_p| + 2^-53 * |ref|`), plus a multi-pass `1.0 + 1e-12 - 1.0` cancellation check (`k = 4101`) that would collapse to `0.0` under float32 accumulation.
- **Bit-for-bit exactness**: `k / 1024` fractional doubles across small, non-multiple, misaligned, and multi-pass shapes (`got == ref` exactly).
- **Memory safety and guards**: 8-double NaN canaries flanking `A`, `B`, and `C` with misaligned starting offsets, plus argument validation (`NULL`, zero dims, `threads > BM_SME_MAX_THREADS`, `size_t` overflow).
- **Concurrency and pool fallback**: real background pool contention (`test_pool_busy`) plus 6-thread concurrent pipeline stress (`test_concurrent_stress`), clean under Release, Debug, ASan+UBSan, and ThreadSanitizer (0 races).
