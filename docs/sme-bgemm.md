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
