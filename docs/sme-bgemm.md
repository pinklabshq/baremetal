# SME2 1-Bit Binary GEMM and Hamming Distance (`bm_sme_bgemm_*`, `bm_sme_hamming`)

Bit-for-bit exact 1-bit bipolar matrix multiplication ($C = A B^T$ over $\{-1, +1\}$) and binary Hamming distance matrices on Apple Silicon SME2 `FEAT_SME_BI32I32` (`BMOPA` / `BMOPS`), with zero Apple compute frameworks linked into `libbaremetal.dylib`.

All measurements below were collected on Apple M4 Pro (`Mac16,7`, 10 performance cores across two 16 MiB L2 clusters, 4 efficiency cores, 20-core G16 GPU, 128 KiB L1D per performance core, 128-byte cache lines, 512-bit streaming vector length `SVL = 64` bytes, ~229 GB/s memory bandwidth, 24 GiB unified memory, macOS 27.2, Apple Clang 21).

## Verified M4 Pro `BMOPA` and `BMOPS` semantics

At `SVL = 64` bytes, each 32-bit streaming vector holds `TILE = 16` `uint32_t` words (`16 x 32 = 512` bits), and ZA exposes four independent `16 x 16` `ZA32` accumulator tiles (`za0.s..za3.s`). A single `BMOPA` (`svbmopa_za32_u32_m`) or `BMOPS` (`svbmops_za32_u32_m`) instruction computes `16 x 16 x 32 = 8,192` 1-bit multiply-accumulates (`16,384` binary operations under the standard `2 * M * N * K` GEMM convention).

Hardware probes on live M4 Pro silicon (`sysctl hw.optional.arm.SME_BI32I32 = 1`, checked by `bm_sme_bi32_present()` with `hw.optional.arm.FEAT_SME_BI32I32` fallback) establish three exact architectural facts:

1. **XNOR-popcount accumulation (not bipolar `{−1, +1}`)**: `svbmopa_za32_u32_m` accumulates **`+popcount(~(a ^ b))`** in `[0, 32]`, and `svbmops_za32_u32_m` accumulates **`-popcount(~(a ^ b))`**. Verified on known 32-bit word pairs (`(0, 0) -> 32`, `(0, 0xffffffff) -> 0`, `(0x55555555, 0xaaaaaaaa) -> 0`, `(0x0000ffff, 0) -> 16`, `(1, 0) -> 31`) and 1,000 random `16 x 16` tiles (`0 / 256,000` mismatches for both `BMOPA` and `BMOPS`).
2. **Partial predicates preserve inactive entries**: with partial `svwhilelt_b32` row/column predicates (`5 x 7` active), inactive `ZA32` entries retain their prior values unchanged (`0` mismatches for both `init = 0` and `init = 12345`).
3. **Exact mod-$2^{32}$ dirty-tail algebra**: when `k_bits % 32 != 0`, each row has `k_words = (k_bits + 31) / 32` words and `pad = 32 * k_words - k_bits` unused upper bits in word `k_words - 1`. Masking word `k_words - 1` of both `A` and `B` with `last_mask = (1u << (k_bits % 32)) - 1u` during packing sets all `pad` unused bits in both operands to `0`. Because `~(0 ^ 0) = 1`, every padded bit contributes `+1` to the raw XNOR-popcount sum $X_{\text{total}} = X_{\text{real}} + \text{pad}$, giving exact modulo-$2^{32}$ formulas for all `k_bits <= INT32_MAX` with zero tail epilogue inside the `BMOPA` / `BMOPS` loop:
   - **Hamming distance**: $H = (32 \cdot k_{\text{words}} - X_{\text{total}}) \bmod 2^{32}$. Initializing ZA to `(uint32_t)(32ull * k_words)` and running `BMOPS` computes exact `uint32_t` Hamming distances directly in ZA with zero streaming vector ALU.
   - **Bipolar dot product**: $B = 2 X_{\text{real}} - k_{\text{bits}} = \bigl(2 X_{\text{total}} - (64 \cdot k_{\text{words}} - k_{\text{bits}})\bigr) \bmod 2^{32}$, cast to `int32_t` (or converted via `svcvt_f32_s32_x` for `bm_sme_bgemm_f32`).

## M4 Pro `BMOPA` silicon ceiling

### Load-free and L2-packed instruction throughput

Measurements on persistent warmed threads (`4.498 GHz` P-core clock, `~3.76 GHz` steady-state SME clock; cold burst reaches `~3.92 GHz` SME clock = **64.19 TOPS** 1T / **127.82 TOPS** 4T burst, `0.255 ns/inst`):

| Configuration | Active ZA32 tiles | Threads | TOPS (`2MNK/s`) | TMACS/s (`MNK/s`) | ns / inst | Cycles / inst (4.50 GHz) | % 2-engine steady ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Load-free `BMOPA` 1-tile | 1 | 1 | 15.38 | 7.69 | 1.065 | 4.79 | 12.5% |
| Load-free `BMOPA` 2-tile | 2 | 1 | 30.75 | 15.37 | 0.533 | 2.40 | 25.0% |
| Load-free `BMOPA` 4-tile (`2x2`) | 4 | 1 | **61.50** | **30.75** | **0.266** | **1.20** | 50.0% |
| Load-free `BMOPA` 4-tile (`2x2`) | 4 | 2 | **122.98** | **61.49** | **0.266** | **1.20** | 100.0% |
| Load-free `BMOPS` 4-tile (`2x2`) | 4 | 2 | **122.99** | **61.50** | **0.266** | **1.20** | 100.0% |
| L2-packed `2x2` (`turns2`, `K=16384`) | 4 | 1 | **61.50** | **30.75** | **0.266** | **1.20** | 50.0% |
| L2-packed `2x2` (`turns2`, `K=16384`) | 4 | 2 | **122.96** | **61.48** | **0.266** | **1.20** | 100.0% |
| L2-packed `1x4` (burst, `K=16384`) | 4 | 1 | **64.19** | **32.09** | **0.255** | — | 100.0% (1T burst) |
| Load-free `BMOPA` 4-tile (contention) | 4 | 4 | 42.37 | 21.18 | 1.547 | 6.96 | 34.4% |

Key hardware facts:

- **4-cycle tile latency, 1 `BMOPA` or `BMOPS` / SME clock**: 1 tile saturates at 25%, 2 tiles at 50%, and 4 tiles (`2x2`, `1x4`, or `4x1`) saturate 100% of one performance-cluster matrix engine (**61.50 TOPS** steady-state, **64.19 TOPS** cold burst). Two performance clusters scale cleanly at **1.999x** to **122.98 TOPS** steady-state (**61.49 TMACS/s**).
- **`BMOPS` equals `BMOPA`**: both execute at identical **122.99 TOPS**, making ZA-initialized `BMOPS` strictly faster than `BMOPA` + streaming subtraction for Hamming output.
- **L2-packed loops run at 100.0% of load-free ceiling**: because each `uint32_t` carries 32 bits, a `4096 x 16384`-bit matrix is only `8 MiB` (`512` words/row), fitting inside one performance cluster's 16 MiB L2.
- **4-thread streaming contention collapses to 42.37 TOPS (-65.5%)**: M4 Pro has two performance-cluster SME engines. Keeping exactly two threads in streaming mode and assigning remaining performance cores to normal-mode NEON packing avoids engine contention completely.

### Packing bandwidth (`ZA32` vs normal-mode NEON 4x4 transpose)

Measured aggregate read+write bandwidth (`2 * bytes / wall_s`):

| Packer | Shape (`rows x k_words`) | Matrix bytes | Threads | Bandwidth (rw) | Wall time |
| --- | --- | ---: | ---: | ---: | ---: |
| `pack_za32` (streaming 4-tile) | `4096 x 128` | 2.0 MiB | 1 | 282.0 GB/s | 0.015 ms |
| `pack_za32` (streaming 4-tile) | `4096 x 128` | 2.0 MiB | 2 | 325.5 GB/s | 0.013 ms |
| `pack_neon` (4x4 `vtrn`/`vzip`) | `4096 x 128` | 2.0 MiB | 1 | 91.6 GB/s | 0.046 ms |
| `pack_neon` (4x4 `vtrn`/`vzip`) | `4096 x 128` | 2.0 MiB | 2 | 164.6 GB/s | 0.025 ms |
| `pack_neon` (4x4 `vtrn`/`vzip`) | `4096 x 128` | 2.0 MiB | 4 | 303.9 GB/s | 0.014 ms |
| `pack_neon` (4x4 `vtrn`/`vzip`) | `4096 x 128` | 2.0 MiB | 8 | **451.9 GB/s** | **0.009 ms** |
| `pack_za32` (streaming 4-tile) | `4096 x 512` | 8.0 MiB | 2 | 234.7 GB/s | 0.071 ms |
| `pack_neon` (4x4 `vtrn`/`vzip`) | `4096 x 512` | 8.0 MiB | 4 | 316.7 GB/s | 0.053 ms |
| `pack_neon` (4x4 `vtrn`/`vzip`) | `4096 x 512` | 8.0 MiB | 8 | **528.6 GB/s** | **0.032 ms** |
| `pack_neon` (4x4 `vtrn`/`vzip`) | `65536 x 32` | 8.0 MiB | 8 | **549.1 GB/s** | **0.031 ms** |

Normal-mode NEON 4x4 transposes across 8 idle performance cores pack an entire `8 MiB` matrix in **31–32 us** without occupying either SME engine.

### Output C-store bottleneck and L1-staged 256-column flush

Because `A` and `B` are 1-bit packed while `C` is 32 bits per output (`4 B`), writing `C` dominates medium-`K` runtime. Storing 32 columns per row across power-of-2 row strides (`ldc = 4096` or `65536`) thrashes cache sets and TLB entries.

Staging eight consecutive `32 x 32` tiles (`32 x 256` = 32 KiB L1D-resident stack buffer) via direct `svst1_hor_za32` and flushing row-by-row (`1 KiB` = 8 contiguous 128-byte cache lines per row) via 4-vector streaming stores (`svstnt1_*_x4` for `C >= 32 MiB`, `svst1_*_x4` otherwise) stays inside streaming mode and delivers **1.5x–2.3x** faster output drain (exiting streaming mode per 512 columns to issue NEON `stnp` is 2.4x slower):

| Shape (2T packed Hamming) | `direct_nt` | `staged_neon512_stnp` | **`staged_sve256_nt`** | Speedup vs `direct_nt` |
| --- | ---: | ---: | ---: | ---: |
| `1024x65536x1024` (`C = 256 MiB`) | 5.259 ms (26.13 TOPS) | 5.421 ms (25.35 TOPS) | **2.271 ms (60.51 TOPS)** | **2.32x** |
| `4096x4096x4096` (`C = 64 MiB`) | 2.115 ms (64.97 TOPS) | 2.289 ms (60.05 TOPS) | **1.387 ms (99.06 TOPS)** | **1.52x** |
| `4096x4096x16384` (`C = 64 MiB`) | 5.341 ms (102.92 TOPS) | 6.162 ms (89.21 TOPS) | **4.635 ms (118.60 TOPS)** | **1.15x** |
| `8192x8192x4096` (`C = 256 MiB`) | 8.468 ms (64.92 TOPS) | 9.364 ms (58.71 TOPS) | **5.558 ms (98.91 TOPS)** | **1.52x** |

### Thin-`m` retrieval crossover (`m x 65536 x 1024`)

Comparing a 4x2-tiled 10-core NEON `vcntq_u8` kernel directly against 2 SME engines + 6 NEON packers on binary database retrieval (`65,536` vectors x `1,024` bits = `8 MiB`):

| `m` (queries) | 10-core tiled NEON `vcnt` | 2 SME + 6 NEON packers | Winner |
| ---: | ---: | ---: | --- |
| `1` | **17.1 us** | 85.4 us | NEON (`5.0x`) |
| `2` | **33.6 us** | 84.5 us | NEON (`2.5x`) |
| `4` | **45.1 us** | 84.1 us | NEON (`1.9x`) |
| `8` | 89.4 us | **85.4 us** | SME2 (`1.05x`) |
| `12` | 133.9 us | **119.1 us** | SME2 (`1.12x`) |
| `16` | 178.3 us | **154.0 us** | SME2 (`1.16x`) |

Below `m <= 4` (or `n <= 4`), direct 10-core NEON `vcnt` streams `B` once with zero transpose work; at `m >= 5`, SME2 `1x4` `BMOPA`/`BMOPS` pulls ahead and reaches `2.55x` faster than 10-core NEON at `m = 16`.

## Public API and engine design

Declared in `include/baremetal/sme.h` and implemented in `src/sme_bgemm.c`:

- `int bm_sme_bi32_present(void);`
- `uint32_t bm_sme_bgemm_default_threads(size_t m, size_t n, size_t k_bits);`
- `bm_status bm_sme_bgemm_bipolar(const uint32_t *a, const uint32_t *b, int32_t *c, size_t m, size_t n, size_t k_bits, uint32_t threads);`
- `bm_status bm_sme_bgemm_f32(const uint32_t *a, const uint32_t *b, float *c, size_t m, size_t n, size_t k_bits, uint32_t threads);`
- `bm_status bm_sme_hamming(const uint32_t *a, const uint32_t *b, uint32_t *out, size_t m, size_t n, size_t k_bits, uint32_t threads);`

Data layout and boundary rules:

- `a` is contiguous row-major `[m, k_words]` and `b` is contiguous row-major `[n, k_words]` with `k_words = (k_bits + 31) / 32`, computing `A * B^T` (`[m, n]`).
- Bit `b` in word `w` is `(w >> b) & 1u` (`1 -> +1`, `0 -> -1`). Unused upper bits `[k_bits % 32 .. 31]` of word `k_words - 1` are masked during packing and NEON scans so arbitrary caller garbage in padding bits never affects outputs.
- Boundary checks return `BM_ERR_UNSUPPORTED` when `!bm_sme_bi32_present()` and `BM_ERR_ARG` on `NULL` pointers, zero dimensions, `k_bits > INT32_MAX`, `threads > BM_SME_MAX_THREADS`, or `size_t` overflow.

Core micro-architecture and dispatch paths in `src/sme_bgemm.c`:

- **Single-pass `KCMAX = 2048` words (`65,536` bits)**: avoids reloading `C` on all practical depths; for `k_bits > 65,536`, outer passes accumulate exact `uint32_t` XNOR counts (`c_acc` up to `16M` elements or row-partitioned `c_acc_parts` for huge `M * N * K` float32 outputs) and apply the bipolar/Hamming conversion only on the final pass.
- **Fast strided ZA initialization (`za_fill_u32`)**: fills all 64 horizontal rows of `za0.s..za3.s` with 16 strided `svwrite_za32_u32_vg1x4(s, v4)` instructions (`s = 0..15`) instead of 64 per-slice writes.
- **Three 4-tile micro-kernels**: `2x2` (`32 x 32` square, split into `square_panel_staged` for 256-column L1-staged bursts and `square_panel_direct` for remainder/multi-pass tiles), `1x4` (`16 x 64` wide for `m <= 16`), and `4x1` (`64 x 16` tall for `n <= 16`).
- **Four execution pipelines**:
  1. **Thin NEON `vcnt` (`m <= 4 || n <= 4`)**: 4-row / 4-column unrolled `veorq_u8` + `vcntq_u8` + `vpaddlq_u8`, parallelized across up to 10 performance cores on 128-byte-aligned output partitions (zero false sharing).
  2. **Thin-`m` SME2 wide pack-ahead (`bgemm_thin_wide_ahead`, `m <= 16`, `n >= 1024`)**: 2 streaming SME2 engines running `1x4` `BMOPA`/`BMOPS` fed by up to 6 normal-mode NEON packers over a lock-free 2-slot column ring buffer (`512 KiB` strips).
  3. **Large matrix dynamic pack-ahead (`bgemm_panels_ahead_dyn` / `bgemm_panels_ahead`)**: 2 streaming SME2 engines claiming 32-row blocks from opposite ends (`claim_lo` / `claim_hi`) while normal-mode NEON helpers burst-pack strip 0 and pack ahead subsequent `2 MiB` / `8 MiB` `B` panels in a lock-free 2-slot ring buffer.
  4. **Shared-panel & single-thread path (`bgemm_shared_single` / `bgemm_serial`)**: low-overhead direct execution for small and medium shapes, using `ZA32` transpose packing inside streaming mode when `threads == 1`.
- **2-slot 128-byte-aligned scratch cache**: reuses pre-faulted buffers up to `48 MiB` via non-blocking `pthread_mutex_trylock` (falling back to aligned heap allocation under concurrent callers and freeing at library unload), eliminating Mach page-fault overhead across repeated calls.
- **Strict streaming discipline**: `tests/check_streaming.sh` verifies zero SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and every SME test binary including `test_bgemm`.

## Head-to-head benchmarks (`--reps 12 --sweeps 5 --cold`)

### 1. `bm vs sme.bgemm` — Exact 1-bit Bipolar GEMM (`bm_sme_bgemm_f32`) vs Fastest Apple Library

Each shape races `bm_sme_bgemm_f32` against `Accelerate cblas_sgemm` (`float32` `{-1, +1}`), `MPSMatrixMultiplication` FP16 (`mps.f16.wait` / `mps.f16.event`), and `MPSMatrixMultiplication` Int8 (`mps.i8.wait` / `mps.i8.event`) on the 20-core G16 GPU, selecting the fastest Apple baseline per shape. Every run verifies 256 sampled exact entries (`failed = 0`), and `2048x2048x2048` verifies all `4,194,304` elements bit-for-bit (`exact_mismatches = 0`).

| Shape (`M x N x K_bits`) | Fastest Apple | Base hot | Ours hot | Hot ratio | Ours TOPS | Base cold | Ours cold | Cold ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256x256x1024` | `cblas_sgemm` | 95.0 us | **6.96 us** | **13.66x** | 19.3 | 95.0 us | **7.85 us** | **12.10x** |
| `1024x1024x1024` | `mps.f16` / `cblas_sgemm` | 744.8 us | **66.6 us** | **11.19x** | 32.3 | 480.5 us | **73.3 us** | **6.56x** |
| `2048x2048x2048` | `mps.f16.event` | 2.617 ms | **0.292 ms** | **8.97x** | 58.9 | 2.594 ms | **0.299 ms** | **8.68x** |
| `4096x4096x4096` | `mps.f16.event` | 19.883 ms | **1.761 ms** | **11.29x** | 78.1 | 19.864 ms | **1.773 ms** | **11.21x** |
| `4097x4097x4096` | `mps.f16.event` | 19.217 ms | **1.822 ms** | **10.55x** | 75.5 | 19.207 ms | **1.755 ms** | **10.94x** |
| `4096x4096x8192` | `mps.f16.event` | 37.706 ms | **2.996 ms** | **12.59x** | 91.8 | 37.706 ms | **2.760 ms** | **13.66x** |
| `4096x4096x16384` | `mps.f16.event` | 76.192 ms | **4.972 ms** | **15.33x** | 110.6 | 76.179 ms | **4.963 ms** | **15.35x** |
| `4096x4096x32768` | `mps.f16.event` | 152.403 ms | **9.481 ms** | **16.07x** | **116.0** | 152.364 ms | **9.467 ms** | **16.09x** |
| `8192x8192x4096` | `mps.f16.event` | 75.164 ms | **6.928 ms** | **10.85x** | 79.4 | 75.146 ms | **6.947 ms** | **10.82x** |
| `1x65536x1024` | `mps.f16.event` | 634.3 us | **25.0 us** | **25.37x** | 5.4 | 613.9 us | **42.1 us** | **14.58x** |
| `16x65536x1024` | `mps.i8.event` | 1.360 ms | **80.1 us** | **16.98x** | 26.8 | 1.364 ms | **95.1 us** | **14.35x** |
| `1024x65536x1024` | `mps.f16.event` | 22.208 ms | **3.352 ms** | **6.63x** | 41.0 | 22.181 ms | **3.350 ms** | **6.62x** |

Across all 12 benchmarked shapes, `bm_sme_bgemm_f32` runs **6.63x to 25.37x faster** than Apple's fastest CPU or GPU matrix engine (hot and cold), reaching **116.0 TOPS** (**94.3%** of M4 Pro's steady-state 2-engine `BMOPA` ceiling) on `4096x4096x32768`.

### 2. `bm vs sme.hamming` — Exact Binary Hamming Distance (`bm_sme_hamming`) vs 10-Core Tiled NEON `vcntq_u8`

Both implementations operate on the exact same 1-bit packed `uint32_t` input buffers (`max_err = 0, failed = 0` on all 256 sampled entries, plus all `4,194,304` elements verified exact at `2048x2048x2048`).

| Shape (`M x N x K_bits`) | 10T NEON hot | Ours hot | Hot ratio | Ours TOPS | % 123 TOPS ceiling | 10T NEON cold | Ours cold | Cold ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1x65536x1024` | 23.1 us | **19.4 us** | **1.19x** | 6.9 | *(447 GB/s)* | 35.8 us | **33.8 us** | **1.06x** |
| `256x256x1024` | 14.8 us | **4.88 us** | **3.04x** | 27.5 | 22.4% | 31.4 us | **5.04 us** | **6.22x** |
| `1024x1024x1024` | 201.0 us | **45.2 us** | **4.45x** | 47.5 | 38.6% | 217.6 us | **56.3 us** | **3.87x** |
| `2048x2048x2048` | 1.459 ms | **0.224 ms** | **6.51x** | 76.7 | 62.4% | 1.468 ms | **0.231 ms** | **6.35x** |
| `4096x4096x4096` | 11.081 ms | **1.454 ms** | **7.62x** | 94.5 | 76.8% | 11.017 ms | **1.466 ms** | **7.51x** |
| `4096x4096x8192` | 22.565 ms | **2.572 ms** | **8.77x** | 106.9 | 86.9% | 22.312 ms | **2.578 ms** | **8.66x** |
| `4096x4096x16384` | 43.616 ms | **4.766 ms** | **9.15x** | 115.3 | **93.7%** | 43.572 ms | **4.771 ms** | **9.13x** |
| `4096x4096x32768` | 89.045 ms | **9.301 ms** | **9.57x** | **118.2** | **96.1%** | 89.083 ms | **9.295 ms** | **9.58x** |
| `8192x8192x4096` | 45.812 ms | **5.695 ms** | **8.04x** | 96.5 | 78.5% | 45.714 ms | **5.704 ms** | **8.01x** |
| `16x65536x1024` | 203.5 us | **79.8 us** | **2.55x** | 26.9 | *(158 GB/s)* | 218.5 us | **81.4 us** | **2.68x** |
| `1024x65536x1024` | 12.833 ms | **2.485 ms** | **5.16x** | 55.3 | *(112 GB/s)* | 12.865 ms | **2.513 ms** | **5.12x** |

Even against a genuinely optimized 10-core NEON `vcntq_u8` baseline over the exact same packed bit memory footprint, SME2 `BMOPS` runs **3.04x to 9.57x faster** on matrix workloads while consuming **33x–37x less CPU time** (two SME cores vs ten busy NEON cores), sustaining **115.3–118.2 TOPS** (**93.7%–96.1%** of the steady-state 2-engine silicon ceiling).

## 40-shape seeded random survey (`random.Random(69)`)

Forty log-uniform random shapes with `m, n in [1, 4096]` and `k_bits in [32, 16384]` (all `40 / 40` having non-32-bit `k_bits`, exercising ragged row, column, and bit tails on every shape; `--reps 5 --sweeps 1`):

| Benchmark | Bit-exact | Wins (`>= 1.00x`) | Geomean | Median | Min | Max | Peak TOPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sme.hamming` vs 10T NEON `vcnt` | **40 / 40** | **40 / 40 (100.0%)** | **3.910x** | **3.346x** | **1.048x** | **56.333x** | **106.56** |
| `sme.bgemm` vs fastest Apple | **40 / 40** | **37 / 40 (92.5%)** | **6.143x** | **7.146x** | 0.534x | **44.678x** | **96.76** |

Selected survey highlights:

- **Largest compute shapes**: `1504x981x12785` reaches **106.56 TOPS** (`8.83x` vs 10T NEON) on `sme.hamming` and **96.76 TOPS** (`14.63x` vs `mps.f16.event`) on `sme.bgemm`; `2265x2442x3536` hits **87.06 TOPS** (`8.57x` vs 10T NEON) and **72.76 TOPS** (`10.47x` vs `mps.f16.event`).
- **Extreme rectangular / ragged shapes**: `337x2x2089` wins `44.68x` vs `cblas_sgemm` (`1.75x` vs NEON); `1785x2x2277` wins `42.08x` vs `mps.f16.event` (`1.27x` vs NEON); `661x7x5324` wins `13.61x` vs `mps.f16.event` (`1.07x` vs NEON).
- **Three sub-1.0x shapes on `sme.bgemm`**: `8x8x82` (`0.2 us` vs `0.4 us`, `0.534x`), `25x176x48` (`0.7 us` vs `1.2 us`, `0.611x`), and `775x115x45` (`8.8 us` vs `11.1 us`, `0.795x`). All three have tiny `k_bits <= 82` (`k_words <= 3`) where `cblas_sgemm` operates directly on L1-resident `float32` inputs without bit-transpose packing overhead; the absolute deficit is `0.2–2.3 us`, and all three beat 10-core NEON `vcnt` (`1.32x–4.32x`) on `sme.hamming`.

## Correctness and verification

`tests/test_bgemm.m` builds two CTest targets (`test_bgemm` and `bgemm_hw`, skipping with exit code `77` when `!bm_sme_bi32_present()`):

- **Hardware instruction semantics**: verifies `svbmopa_za32_u32_m` (`+popcount(~(a ^ b))`), `svbmops_za32_u32_m` (`-popcount(~(a ^ b))`), partial predicates (`5 x 7`), and strided `svwrite_za32_u32_vg1x4` across all 1,024 `ZA32` entries.
- **Exhaustive ragged shapes**: bit-for-bit exactness of `bm_sme_bgemm_bipolar`, `bm_sme_bgemm_f32`, and `bm_sme_hamming` across `m, n in {1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 97, 130, 513}` and `k_bits in {1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 257, 1024, 1025, 4096, 4099}`.
- **Dirty upper padding bits**: fills unused bits `[k_bits % 32 .. 31]` with `0xffffffff`, `0xaaaaaaaa`, and random bit patterns and asserts `0` differences against zero-padded inputs across every dispatch path.
- **Multi-pass huge depth (`k_bits = 131,073`)**: forces multiple `KCMAX = 2048`-word passes with `rem_bits = 1` and dirty padding bits across `bipolar`, `f32`, and `hamming`.
- **Extremes, guards, and concurrency**: all-`0` / all-`1` extremes (`+k_bits`, `-k_bits`, `0`, `k_bits`), poison guard canaries flanking every output buffer, thread sweeps (`0, 1, 2, 3, 4, 10`), `BM_SME_MAX_THREADS`, busy-pool fallback, argument and overflow rejections (`BM_ERR_ARG`), and 6-thread concurrent stress clean under Release, Debug, ASan+UBSan, and ThreadSanitizer (`0` data races).
- **Apple hardware parity (`bgemm_hw`)**: bit-for-bit agreement of `bm_sme_bgemm_f32` against `Accelerate cblas_sgemm` and `MPSMatrixMultiplication` (`FP16` and `Int8`) on `{-1, +1}` matrices.


## Fused SME2 1-bit Top-K retrieval (`bm_sme_hamming_topk`, `bm_sme_bgemm_topk`)

Exact fused 1-bit nearest-neighbor retrieval directly from SME2 `BMOPA` / `BMOPS` `ZA32` accumulators without ever materializing the $M \times N$ distance matrix:

- `bm_status bm_sme_hamming_topk(const uint32_t *a, const uint32_t *b, uint32_t *out_dist, uint32_t *out_idx, size_t m, size_t n, size_t k_bits, size_t topk, uint32_t threads);`
- `bm_status bm_sme_bgemm_topk(const uint32_t *a, const uint32_t *b, int32_t *out_dot, uint32_t *out_idx, size_t m, size_t n, size_t k_bits, size_t topk, uint32_t threads);`

### Exact contract and memory footprint

- **Canonical ordering and tie-breaking**: `bm_sme_hamming_topk` returns the `topk` smallest exact Hamming distances in ascending `(dist, idx)` order; `bm_sme_bgemm_topk` shares the identical core and returns the `topk` largest exact bipolar `{-1, +1}` dot products in descending `dot` / ascending `idx` order via `(int32_t)((int64_t)k_bits - 2ll * (int64_t)dist)`. Outputs are bit-for-bit invariant across every thread count `threads in 0..BM_SME_MAX_THREADS` and completely immune to arbitrary garbage bits in unused upper bits `[k_bits % 32 .. 31]`.
- **Input validation and aliasing**: returns `BM_ERR_ARG` without touching `out_*` on `NULL` pointers, zero dimensions, `topk > n`, `n > UINT32_MAX`, `k_bits > INT32_MAX`, `threads > BM_SME_MAX_THREADS`, `size_t` overflow, or any byte-range overlap involving `out_dist`/`out_dot` and `out_idx` (while permitting `a == b` self-search).
- **Zero `O(M * N)` allocation**: on `1024 x 1,048,576 x 1024` (`topk = 16`), an unchunked `uint32_t` distance matrix requires **4.0 GiB** (`4,294,967,296` bytes) and a `256 MiB` chunked GPU baseline still materializes `256 MiB` per pass. The fused SME2 Top-K engine streams `16,384`-column `B` panels through a 4-slot L2-resident ring (`8.0 MiB`) and drains `32 x 256` `uint16_t` tiles through two 32-slot rings (`1.15 MiB` total) into per-query 4-ary heaps (`0.13 MiB`) — **9.44 MiB total working set (`455x` smaller than `O(M * N)` and `27x` smaller than a `256 MiB` chunked matrix)**.

### Hardware shootout findings on M4 Pro (macOS 27.2)

1. **Streaming SVE filtering vs normal-mode NEON threshold rejection**: putting `svqsub_u16` / `svorr_u16` / `svptest_any` filtering directly on the SME2 producer thread stalls the SME pipeline and drops `1024x1048576x1024` throughput from `80+ TOPS` to `26–30 TOPS` (`~2.8x` slower). Keeping the two SME2 producers strictly on `BMOPA` + `svread_za32_u32_vg1x4` + `svuzp1_u16` + `svst1_u16` and offloading threshold-rejecting scans (`vmaxq_u16` over 2 interleaved rows -> single `vmaxvq_u16` branch -> `noinline` `vcgeq_u16` cold hit path) to normal-mode NEON cores sustains full dual-engine throughput.
2. **Exact `uint16_t` narrowing and set-aliasing padding**: for `k_words <= 2047` (`k_bits <= 65,504`), raw XNOR-popcount sums satisfy `0 <= X <= 32 * 2047 = 65,504 <= 65,535`, so `svuzp1_u16` halves ring/L1D traffic with zero loss of precision. Using padded row stride `TOPK_PAD_STRIDE = 288` (`576` bytes) breaks 4 KiB L1D set aliasing on `256`-column tiles. At `k_words == 2048` (`k_bits == 65,536`, where `X = 65,536` overflows `uint16_t`), the engine automatically switches to exact `uint32_t` `BMOPS` staging; for `k_words > 2048` (`k_bits > 65,536`), an L2-tiled `256`-column multi-pass accumulator keeps scratch strictly `O(4 MiB + M * topk)`.
3. **4-ary heap (`heap4`) and `topk == 1` argmin**: packing keys as `((uint64_t)dist << 32) | idx` makes canonical `(dist, idx)` comparison a single unsigned 64-bit integer compare. A cache-friendly 4-ary max-heap handles `topk = 2..100+` cleanly in L1D, while `topk == 1` on thin `m == 1` queries uses a pure register argmin loop.
4. **Dual-cluster SME2 and L2 coherence pairing**: M4 Pro has two 5-core performance clusters (one SME2 engine and one 16 MiB L2 per cluster). Launching `<= 6` active threads lets XNU consolidate all non-SME threads onto one 5-core cluster, stranding the second SME producer alone and incurring `2x–3x` cross-cluster L2 snoop latency (`~35 ms` vs `~12.5 ms` consumer scan). Launching **8 active threads** (`2` SME producers + `2` NEON consumers + `4` B-packers for `k_words >= 24`, or `2` SME + `4` NEON consumers + `2` B-packers for `k_words < 24`) forces both clusters to stay populated while requiring only 2 critical cores (`P + C`) per cluster. On large calls (`M * N * k_bits >= 2e10`), a `~25 us` `cntfrq_el0`-normalized cache-line ping-pong partitions threads into same-cluster (`< 2400 ns` over 16 iterations, `~78 ns/iter`), opposite-cluster (`2400–5500 ns`, `~244 ns/iter`), and efficiency-core (`>= 5500 ns`) buckets, pairing each consumer onto its producer's L2 cache under a scoped `QOS_CLASS_USER_INTERACTIVE` override that restores the caller's original QoS on exit.
5. **Apple macOS 27.2 `MPSGraph` `topK` findings**:
   - At default `MPSGraphOptimizationLevel1`, fused FP16 `matrixMultiplication` + `topK` writes **packed 16-bit indices** (two `uint16_t` values per 32-bit word) into an output tensor whose `.dataType` still reports `MPSDataTypeInt32`, corrupting indices on small `N <= 1025` (reproduced on `17x1025x512` and `64x1024x256`) and on `1024x65536` chunks. `MPSGraphOptimizationLevel0` emits valid 32-bit indices; `bm vs sme.bgemm.topk` verifies every candidate during trial selection and automatically disqualifies any inaccurate candidate (`=inf`).
   - Standalone `MPSGraph` FP16 `topK` returns unsorted, non-maximal `(val, idx)` tuples at `k = 32` under both `Level0` and `Level1` across `N in {1024, 1025, 2048, 4096}`, while `k = 16` is exact.
   - `MPSGraph` GPU `topK` tie-breaking is non-canonical, and `Level1` is up to `3.6x` slower than `Level0` on `1024x1048576` chunks.

### Five-path Top-K dispatch architecture

1. **Path 1 (`m <= 4`)**: 10-core NEON `vcntq_u8` (`1x4` unrolled with register argmin for `m == 1, topk == 1`; `4x2` tiled for `m == 4`) with private `heap4` partitions and exact merge.
2. **Path 2 (`k_words > 2048`, `m >= 5`)**: L2-tiled `256`-column multi-pass `uint32_t` Hamming accumulation reusing `square_panel` / `wide_panel_1x4` + NEON `vminq_u32` threshold rejection + `heap4`.
3. **Paths 3 & 4 (`5 <= m <= 48`, `k_words <= 2048`)**: 2-engine SME2 `N`-split (`1x4` wide `16x64` for `5 <= m <= 16`, `2x2` square `32x32` for `17 <= m <= 48`) draining `1024`-column L1D-private `uint16_t` (or `256`-column `uint32_t`) stages with per-engine 2-slot B-rings, NEON packers, and exact 2-way merge.
4. **Path 5A (`m >= 49`, `k_words <= 256`, large `M * N`)**: `M` super-batched (`<= 8 MiB` A + heaps) async 2-SME continuous `__arm_locally_streaming` producers + cluster-paired NEON consumers over 32-slot `PAD_STRIDE=288` `uint16_t` rings + 4-slot B-panel ring.
5. **Path 5B (`m >= 49`, smaller shapes, explicit low thread counts, `k_words > 256`, or `k_words == 2048`)**: 1–2 SME engines with L1D-staged `1024`-column `uint16_t` / `256`-column `uint32_t` buffers and optional 2-slot B-ring packing (or shared pre-packed B for single-strip calls).

### Head-to-head Top-K benchmarks (`--reps 12 --sweeps 5 --cold`, `topk = 16`)

#### 1. `bm vs sme.hamming.topk` vs 10-Core Tiled NEON `vcntq_u8` + Fused Top-K

Both sides consume identical 1-bit packed `uint32_t` inputs with zero `O(M * N)` allocation (`mismatches = 0`, `corrupt_caught = 1` on every shape):

| Shape (`M x N x K_bits`) | 10T NEON hot | Ours hot | Hot ratio | Sweep ratios | Ours TOPS | 10T NEON cold | Ours cold | Cold ratio |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `1x65536x1024` | 18.27 us | **16.00 us** | **1.142x** | 1.032–1.291 | *(524 GB/s)* | 34.40 us | **31.92 us** | **1.078x** |
| `16x65536x1024` | 220.8 us | **109.4 us** | **2.019x** | 1.966–2.135 | 19.6 | 250.6 us | **128.4 us** | **1.952x** |
| `64x262144x1024` | 3.974 ms | **0.812 ms** | **4.891x** | 4.278–6.626 | 42.3 | 3.985 ms | **0.887 ms** | **4.493x** |
| `256x262144x1024` | 13.896 ms | **2.205 ms** | **6.302x** | 6.052–6.534 | 62.3 | 13.883 ms | **2.139 ms** | **6.489x** |
| `1024x262144x1024` | 51.918 ms | **8.366 ms** | **6.206x** | 5.695–6.533 | 65.7 | 51.934 ms | **8.251 ms** | **6.294x** |
| `256x1048576x1024` | 55.542 ms | **7.330 ms** | **7.577x** | 6.765–7.607 | **75.0** | 55.577 ms | **7.326 ms** | **7.586x** |
| `1024x1048576x1024` | 209.267 ms | **36.043 ms** | **5.806x** | 5.548–5.993 | 61.0 | 209.662 ms | **39.426 ms** | **5.318x** |
| `256x262144x3072` | 37.459 ms | **4.534 ms** | **8.262x** | 6.819–8.434 | **91.0** | 37.436 ms | **4.478 ms** | **8.360x** |

Across all 8 retrieval shapes, `bm_sme_hamming_topk` beats 10-core NEON `vcntq_u8` + fused Top-K by **1.14x–8.26x** hot (**1.08x–8.36x** cold) while using **2.5x–8.8x less total CPU time**, reaching **92.1 TOPS** cold (**91.0 TOPS** hot) on `256x262144x3072`.

#### 2. `bm vs sme.bgemm.topk` vs Fastest Exact Apple Chunked Engine

Each shape races `bm_sme_bgemm_topk` against chunked (`M * chunk_n * 4 <= 256 MiB`) `MPSGraph` compiled executables (`mpsg.f16.topk.l1.ev` and `mpsg.f16.topk.l0.ev`), `MPSMatrixMultiplication` (`mps.f16.topk.ev` and `mps.i8.topk.ev` + vectorized CPU Top-K), and `Accelerate` (`cblas.topk`), with symmetric `MTLSharedEvent` `.ev` spin-wait and automatic accuracy gating (`mismatches = 0`, `corrupt_caught = 1` on every shape):

| Shape (`M x N x K_bits`) | Fastest Exact Apple | Base hot | Ours hot | Hot ratio | Sweep ratios | Ours TOPS | Base cold | Ours cold | Cold ratio |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `1x65536x1024` | `mps.f16.topk.ev` | 631.5 us | **20.00 us** | **31.575x** | 30.55–37.64 | *(419 GB/s)* | 627.4 us | **37.19 us** | **16.870x** |
| `16x65536x1024` | `mps.f16` / `mpsg.l0` | 2.549 ms | **114.5 us** | **22.259x** | 21.12–23.30 | 18.8 | 2.546 ms | **133.9 us** | **19.022x** |
| `64x262144x1024` | `mpsg.l0` / `mps.f16` | 13.651 ms | **0.909 ms** | **15.022x** | 14.14–21.48 | 37.8 | 13.631 ms | **0.802 ms** | **17.003x** |
| `256x262144x1024` | `mps.f16.topk.ev` | 29.128 ms | **2.166 ms** | **13.450x** | 12.29–14.03 | 63.5 | 29.119 ms | **2.172 ms** | **13.408x** |
| `1024x262144x1024` | `mps.f16.topk.ev` | 92.134 ms | **8.349 ms** | **11.036x** | 10.89–11.07 | 65.8 | 92.101 ms | **8.299 ms** | **11.097x** |
| `256x1048576x1024` | `mps.f16.topk.ev` | 116.196 ms | **7.343 ms** | **15.824x** | 15.52–15.97 | **74.9** | 117.222 ms | **7.214 ms** | **16.248x** |
| `1024x1048576x1024` | `mps.f16.topk.ev` | 371.668 ms | **37.410 ms** | **9.935x** | 9.72–10.29 | 58.8 | 371.671 ms | **36.381 ms** | **10.216x** |
| `256x262144x3072` | `mps.f16.topk.ev` | 81.702 ms | **4.399 ms** | **18.574x** | 17.62–19.12 | **93.8** | 81.682 ms | **4.481 ms** | **18.229x** |

Across all 8 shapes, `bm_sme_bgemm_topk` runs **9.94x to 31.58x faster** hot (**10.22x to 19.02x** cold) than Apple's fastest exact GPU/CPU engine, reaching **93.8 TOPS** on `256x262144x3072` (`18.57x`) and **15.82x–16.25x** on `256x1048576x1024` (`74.9–76.2 TOPS`). On `1024x262144x1024` and `1024x1048576x1024`, `mpsg.f16.topk.l1.ev` was automatically disqualified by the accuracy check due to the macOS 27.2 packed-`Int16` index bug on `65,536`-column chunks.

### `topk` sweep (`k_bits = 1024`, 10-rep median, quiet standalone calls)

| `topk` | `256x262144x1024` median | `256x262144` TOPS | `256x262144` qps | `1024x1048576x1024` median | `1024x1048576` TOPS | `1024x1048576` qps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | **1.971 ms** | **69.73** | 129,874 | **25.335 ms** | **86.80** | 40,418 |
| `8` | **1.957 ms** | **70.24** | 130,833 | **26.339 ms** | **83.49** | 38,878 |
| `16` | **2.200 ms** | 62.48 | 116,376 | **27.409 ms** | **80.23** | 37,360 |
| `32` | **2.767 ms** | 49.68 | 92,534 | **29.772 ms** | 73.86 | 34,394 |
| `64` | **3.671 ms** | 37.43 | 69,727 | **33.903 ms** | 64.86 | 30,204 |
| `100` | **4.936 ms** | 27.85 | 51,868 | **38.649 ms** | 56.90 | 26,495 |

### 30-second sustained thermal hold (`1024 x 1,048,576 x 1024`, `topk = 16`)

Continuous back-to-back calls over `30.02 s` on live M4 Pro silicon:

- **Completed calls / queries**: `1,040` calls = **`1,064,960` exact 1M-vector RAG queries** (**`35,480.4` queries/s**).
- **Throughput**: start median **`27.36 ms` (`80.39 TOPS`)**, end median **`27.53 ms` (`79.87 TOPS`)**, overall median **`27.51 ms` (`79.93 TOPS`)**, `p10 = 27.30 ms`, `p90 = 30.35 ms`, mean **`76.19 TOPS`**.
- **Thermal retention (`kept = end_tops / start_tops`)**: **`0.994` (`99.4%`)**.

### 20-shape seeded random survey (`seed = 80`, vs 10-core NEON `vcntq_u8` + Top-K)

Twenty pseudorandom shapes spanning `M in [1, 768]`, `N in [65, 262144]`, `k_bits in [31, 8192]` (including ragged non-32-bit depths `31` and `127` and prime `M`/`N`), and `topk in [1, 100]`:

- **Exactness**: **`20 / 20` bit-for-bit PASS** on both `bm_sme_hamming_topk` and `bm_sme_bgemm_topk`.
- **Speedup vs 10-core NEON**: **`2.73x` geomean**, **`17 / 20` wins**, peaking at **`11.04x` (`76.38 TOPS`)** on `768x32768x1536 (topk=1)`, **`8.99x`** on `17x65x3072 (topk=4)`, and **`8.01x` (`58.02 TOPS`)** on `64x131072x8192 (topk=100)`.
- **Sub-1.0x cases (`3 / 20`)**: `64x1025x256 (topk=100, 0.58x)`, `11x8192x256 (topk=100, 0.57x)`, and `768x1025x3072 (topk=64, 0.95x)`. All three combine small `N` or tiny `k_bits = 256` with high `topk / N` ratios (`6%–10%` of the corpus entering the heap), where 10-core NEON distributes heap churn across 10 cores vs 2 SME consumers; the absolute delta is `80–88 us`.

### Untouched regression controls (interleaved A/B vs `origin/main`)

Existing dense paths in `src/sme_bgemm.c` are untouched and show zero regression (`--reps 12 --sweeps 3`):

| Control | `origin/main` | `bm_sme_*_topk` branch | Delta |
| --- | ---: | ---: | ---: |
| `sme.hamming 4096x4096x32768` | 11.559 ms | **11.548 ms** | **-0.10%** |
| `sme.bgemm 2048x2048x2048` | 292.77 us (`9.016x`) | **293.23 us** (`8.979x`) | **+0.16%** |

### Top-K verification coverage (`tests/test_bgemm.m`)

- **Arguments, overflow, and aliasing**: `NULL` pointers, zero dimensions, `topk == 0`, `topk > n`, `k_bits > INT32_MAX`, `threads > BM_SME_MAX_THREADS`, `size_t` overflow, and overlapping `out_dist`/`out_idx`/`a`/`b` buffers leave pre-poisoned outputs untouched; `a == b` self-search succeeds.
- **Adversarial tie-breaking and worst-case churn**: all-zero, all-`k_bits`, and mid-distance all-tie corpora verify exact `[0, 1, ..., topk-1]` index order; strictly descending corpora force worst-case heap churn on every vector.
- **Exhaustive ragged shapes & `topk` sweep**: 132 odd/prime `(m, n, k_bits)` combinations across `topk in {1, 2, 7, 16, 32, 64, 100, n}`, dirty upper tail bits (`0xffffffff`, random garbage), exact `uint16_t` narrowing boundary (`k_bits in {65504, 65505, 65535, 65536}` including all-zero `X = 65536` vectors), multi-pass huge depth (`k_bits in {65537, 70000, 131073}`), thread-count invariance (`0, 1, 2, 4, 8, 9, 10, BM_SME_MAX_THREADS`), and exact Hamming-to-bipolar consistency.
- **Hardware & concurrency gates (`bgemm_hw`)**: `64 x 262,144 x 1024 (topk=16)` large-N RAG verification, `MPSGraph` `Level0` parity on `64x4096x1024 (k=16)` and `17x1025x512 (k=16)` (`0` mismatches), and 4-caller concurrent stress clean under Release, Debug, ASan+UBSan, and ThreadSanitizer (`0` data races).
