# Baremetal Computational Genomics & Sequence Alignment Engine (`bio`)

Pure C11, Objective-C, and Metal whole-machine computational genomics and sequence alignment engine for Apple M4 Pro (`Mac16,7`: 10 P-cores + 4 E-cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU and `247 GB/s` GPU streaming references, macOS 27.2 `26B123`). `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` — zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `BLAS`, or `LAPACK` symbols.

Public C11 header: `include/baremetal/bio.h` (clean under `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` without Objective-C or Metal headers). Implementations: `src/cpu_bio.c` and `src/gpu_bio.m`. Tests: `tests/test_bio.m`. Benchmarks: `tools/bm/vs_bio.m`.

## Architecture

### 1. Exact Affine-Gap Smith-Waterman & Needleman-Wunsch Batched Alignment (`bm_{cpu,gpu}_bio_sw_score`, `bm_{cpu,gpu}_bio_nw_score`, + `_encode`)

Evaluates exact Gotoh affine-gap dynamic programming (`H`, `E`, `F` recurrences with gap penalty `-(gap_open + k * gap_extend)` for `k >= 1`) over arbitrary signed integer substitution matrices (`1..32` alphabet symbols, including 4-letter DNA and the standard NCBI 24×24 `BLOSUM62` protein matrix), returning exact `(score, query_end, ref_end)` with deterministic tie-breaking (minimum `ref_end`, then minimum `query_end` for Smith-Waterman; `(Lq, Lr)` for Needleman-Wunsch).

- **CPU (`src/cpu_bio.c`):** 10-core ARM64 NEON multi-path dispatch:
  - 16-way inter-sequence `uint16x8_t` (`2 × 8` pairs) for uniform DNA match/mismatch batches (hiding vertical `F`-recurrence latency across two independent vector chains).
  - 8-way inter-sequence `uint16x8_t` (`sw_inter8_gen_u16`) and `int16x8_t` (`nw_inter8_s16`) for general substitution matrices including `BLOSUM62`.
  - Farrar striped `uint16x8_t` with exact lazy `F`-loop (`sw_farrar_u16_one`) for variable-length pairs and small batches (`B < 8`).
  - Automatic overflow-safe 4-way `int32x4_t` (`sw_inter4_i32` / `nw_inter4_i32`) and scalar `int32_t` fallback whenever worst-case scores exceed 16-bit headroom.
- **Metal GPU (`src/gpu_bio.m`, `MTLMathModeSafe`):**
  - **Fast DNA SW (`bio_sw_dna_k5_x2` for `Lq <= 160`, `k8_x2` for `Lq <= 256`, `k16_x2` for `Lq <= 512`):** 2 pairs packed per 32-thread simdgroup in `ushort2` registers with systolic `simd_shuffle_up` anti-diagonal propagation, a single `uint valid_bits` mask register, zero threadgroup memory, zero barriers, and zero intermediate DRAM matrix writes, sustaining **`199–212 GCUPS`**.
  - **General SW/NW (`bio_align_gen_sg`):** Exact `int32` simdgroup-wavefront kernel staging `score_mat` in `tg_mat[1024]`, supporting variable `q_lens`/`r_lens`, arbitrary `alphabet_size <= 32` (`BLOSUM62`), and arbitrary `query_len` via 256-row horizontal strips.
- **Whole-machine `BM_BIO_HETERO`:** 128-byte cache-line-aligned pair-slab split (`step = 8` pairs) executing GPU `[0, g_n)` concurrently with 10-core NEON `[g_n, B)`, reaching **`248–258 GCUPS`** on DNA SW (`95%` additive efficiency), **`116 GCUPS`** on `BLOSUM62` SW (`99%` additive), and **`151 GCUPS`** on DNA NW.

### 2. Exact Multi-Word Bit-Parallel Myers Edit Distance (`bm_{cpu,gpu}_bio_myers_ed`, + `_encode`)

Computes 100% bit-exact Levenshtein edit distance (global `BM_BIO_MYERS_GLOBAL` and semi-global query-in-reference `BM_BIO_MYERS_SEMIGLOBAL`, returning exact `(distance, end_pos)`) via Myers' word-level bit-parallel recurrence (`Pv, Mv, Eq, Xv, Xh, Ph, Mh`) with exact inter-word carry propagation (`ph_in`, `mh_in`) across arbitrary query lengths (`len_q > 64`).

- **CPU (`src/cpu_bio.c`):** Compile-time-unrolled, zero-spill 6-way (`2 ×` NEON `uint64x2_t` + `2 ×` scalar `uint64_t` for `W = 1..4`, `Lq <= 256`) and 3-way (`1 ×` NEON `uint64x2_t` + `1 ×` scalar `uint64_t` for `W = 5..8`, `257 <= Lq <= 512`) branchless DNA kernels using pure NEON `vceqq_u64`/`vsubq_u64`/`vcltq_u64` score tracking (zero NEON-to-GPR transfer stalls), reaching **`324–450 GCUPS`** on 10 P-cores, plus a general scalar multi-word path supporting arbitrary `Lq` and byte alphabets up to `256`.
- **Metal GPU (`src/gpu_bio.m`, `MTLMathModeSafe`):** Named-register zero-spill 32-bit multi-word DNA kernels (`bio_myers_dna_w4`, `w8`, `w16` for `Lq <= 128, 256, 512`) with sequential 32-byte word packing (`LOAD_MYERS_WORD`), sustaining **`3.78 TCUPS` (`3,785 GCUPS`)**, plus a general 8-bitplane kernel (`bio_myers_gen`) for arbitrary query lengths and alphabets up to `256`.
- **Whole-machine `BM_BIO_HETERO`:** 128-byte aligned batch split (`step = 16` pairs, adaptive split ceiling `0.985`), sustaining up to **`4.24 TCUPS` (`4,240 GCUPS`)** on `131072 × 512 × 512` (`581.6×` faster than 10-core GCD Wagner-Fischer DP).

### 3. Exact 2-Bit Canonical K-Mer Hashing, `(w, k)`-Minimizers, & K-Mer Counting (`bm_{cpu,gpu}_bio_minimizers`, `bm_{cpu,gpu}_bio_kmer_count`, + `_encode`)

Decodes ASCII DNA (`A/a=0, C/c=1, G/g=2, T/t=3`), cleanly skips `'N'` and non-ACGT symbols across all spanning `k`-mers (`k in [1..31]`), computes canonical `k`-mers `min(fwd, revcomp)`, and hashes with a bijective 63-bit SplitMix64 mixer (`bm_bio_kmer_hash`, non-zero at `0` and strictly `< UINT64_MAX`).

- **`(w, k)`-Minimizers:**
  - **CPU (`src/cpu_bio.c`):** Wave-based (`<= 16 MiB` bounded scratch) 10-core `O(1)` monotonic-deque sliding window with 1-window left halo for exact cross-partition deduplication and strict leftmost tie-breaking.
  - **Metal GPU (`src/gpu_bio.m`):** Exploits the monotonicity invariant that each deduplicated minimizer position is emitted at most once globally in strictly ascending order: marks a compact 1-bit `is_min[pos]` bitmask (`8 MiB` at `67M` bases) via `bio_min_mark_fast` (`w <= 64`, 4-window shared-interior min in TG RAM) or `bio_min_mark_gen` (`w > 64`), runs 4096-position tile popcount + two-level prefix scan, and scatters `(hash, pos, strand)` only for set bits (`bio_min_scatter`).
  - **Whole-machine `BM_BIO_HETERO`:** Disjoint window-slab split (`step = 128` windows) with GPU writing directly to `out[0..gpu_cnt)` and 10-core CPU writing to private scratch before contiguous append, sustaining **`9.3–9.5 GB/s`** (`3.10 Gbp/s`, `3.5×` faster than 10-core GCD single-pass monotonic deque and `1.44×` faster than standalone GPU).
- **Canonical K-Mer Counting:**
  - **CPU (`src/cpu_bio.c`):** Concurrent open-addressing hash table using strictly `atomic_compare_exchange_strong_explicit` (`<= 1M` k-mers) and 64-partition L2-hot open-addressing (`> 1M` k-mers), returning strictly ascending `(kmer, count)` pairs.
  - **Metal GPU (`src/gpu_bio.m`):** Lock-free open-addressing GPU hash table (`k <= 15`) with spurious-weak-CAS-safe retry loop (`do { ... } while (exp == EMPTY_KEY32);`) followed by strictly stable atomic-free `simd_ballot` 8-bit LSD radix sort (`bio_rkv64_*`) and segmented RLE emission (`bio_kmer_seg_*`), reaching **`458–508 Mkmers/s`** (`35×` faster than 10-core CPU).

### 4. Exact Checkpointed DNA FM-Index / BWT Backward Search (`bm_{cpu,gpu}_bio_fm_build`, `bm_{cpu,gpu}_bio_fm_count`, + `_encode`)

Constructs a flat unified-memory FM-Index (`[bm_bio_fm_header (32 B)][bm_bio_fm_block[num_blocks] (32 B each)]`) via linear-time `O(N)` SA-IS suffix array construction (`40 ms` for `1M` bp, `181 ms` for `4M` bp), packing 64 BWT bases per 32-byte block (`occ[4]` checkpoints + 2-bit-planar `b0`/`b1` bitmasks, `0.5 bytes/base` overhead).

- **CPU (`src/cpu_bio.c`):** 10-core 8-read software-pipelined backward search with 4-ahead `__builtin_prefetch` and same-block `(sp >> 6) == (ep >> 6)` query fusion, sustaining **`104–110 Mreads/s`** on `32`-bp reads.
- **Metal GPU & `BM_BIO_HETERO` (`src/gpu_bio.m`):** Single-kernel 32-bit `popcount` backward search with same-block fusion sharing the immutable read-only FM-Index across GPU `[0, g_n)` and 10-core CPU `[g_n, n_reads)` with zero shared writes (`step = 16` reads), sustaining up to **`644 Mreads/s`** (`17.7×` faster than 10-core GCD same-block FM-Index search).

### Composable `_encode` Contracts & Resource Hygiene

Every `_encode` entry point encodes into a caller-supplied `MTLCommandBuffer` using a **per-slot `MTLSharedEvent` scratch pool** (`doneEvent` / `doneSig`, zero `[cb addCompletedHandler:...]`), supports `MTLStorageModePrivate` on every active buffer slot, checks `pso.maxTotalThreadsPerThreadgroup` before opening an encoder (`BM_ERR_UNSUPPORTED` rather than silently shrinking fixed-stride kernels), never writes to handle-shared dummy buffers, and writes exact documented byte counts verified with `0xA5` guard canaries immediately at `offset + documented_bytes`:

| `_encode` API | Output / Count Buffer | Exact Bytes Written |
|---|---|---|
| `bm_gpu_bio_sw_score_encode` | `out_buf` | `batch * 16` (`BM_BIO_ALIGN_RESULT_BYTES`) |
| `bm_gpu_bio_nw_score_encode` | `out_buf` | `batch * 16` (`BM_BIO_ALIGN_RESULT_BYTES`) |
| `bm_gpu_bio_myers_ed_encode` | `out_buf` | `batch * 8` (`BM_BIO_MYERS_RESULT_BYTES`) |
| `bm_gpu_bio_minimizers_encode` | `out_buf`, `count_buf` | `min(count, out_cap) * 16`, `4` (`uint32_t`) |
| `bm_gpu_bio_kmer_count_encode` | `out_kmers_buf`, `out_counts_buf`, `count_buf` | `min(cnt, out_cap) * 8`, `* 4`, `4` (`uint32_t`) |
| `bm_gpu_bio_fm_count_encode` | `out_buf` | `n_reads * 8` (`BM_BIO_FM_INTERVAL_BYTES`) |

- **Private buffers (`MTLStorageModePrivate`):** Strictly rejected with `BM_ERR_ARG` on every active buffer slot under `BM_BIO_CPU` and `BM_BIO_HETERO`; supported cleanly on every slot under `BM_BIO_GPU`, `BM_BIO_AUTO` (routes to GPU), and all `bm_gpu_bio_*_encode` APIs (including Metal-blit staging in `bm_gpu_bio_fm_build`).
- **Host & GPU lifecycle:** CPU global scratch pool is bounded `<= 32 MiB` with `__attribute__((destructor))` cleanup; GPU PSO cache rolls back via `clear_bio_cache()` on partial init failure; reused GPU scratch layouts size to `max(grid_a, grid_b)`; blocking spin-waits check `cb.status == MTLCommandBufferStatusError`; all `BM_BIO_HETERO` ops enforce 128-byte cache-line-disjoint splits with aligned `max_gpu` clamps and shape-key-aware calibration (`tr->key != key || tr->calls < 4u`).

## Head-to-Head `bm vs` Benchmarks (M4 Pro, Hot & `--cold`)

All 6 cases use realistic mutated DNA sequences (`~8%` SNPs + `~3%` indels, `~0.5%` scattered `'N'` bases on FASTA minimizers, planted repeat motifs and `~30%` SNP reads on FM-Index search), pre-allocate all inputs, outputs, and 10-core GCD DP/deque scratch strictly outside timed loops (zero `malloc`/`free` inside timing), verify 100% of scores, distances, minimizers, and suffix-array intervals bit-for-bit on both sides (`24/24 check=pass`), and exit `1` on `12/12` `--corrupt ours|base` probes (`--reps 12 --sweeps 3 --cold`).

| Case | Size | Fastest Base | Base Hot | Ours Hot | Hot Ratio | Cold Ratio | Ours Rate | Check |
|---|---|---|---|---|---|---|---|---|
| `gpu.bio.sw.dna` | `4096x150x150` | `gcd.gotoh32.10c` | `17.219 ms` | `0.687 ms` | **`25.07×`** | **`16.37×`** | `134.2 GCUPS` | `exact 100%` |
| `gpu.bio.sw.dna` | `16384x150x150` | `gcd.gotoh32.10c` | `67.406 ms` | `2.407 ms` | **`28.01×`** | **`27.83×`** | `153.2 GCUPS` | `exact 100%` |
| `gpu.bio.sw.dna` | `32768x256x256` | `gcd.gotoh32.10c` | `367.876 ms` | `10.781 ms` | **`34.12×`** | **`34.18×`** | `199.2 GCUPS` | `exact 100%` |
| `gpu.bio.sw.dna` | `16384x512x512` | `gcd.gotoh32.10c` | `680.017 ms` | `20.521 ms` | **`33.14×`** | **`33.10×`** | `209.3 GCUPS` | `exact 100%` |
| `bio.hetero.sw.dna` | `16384x256x256` | `gcd.gotoh32.10c` | `184.833 ms` | `4.785 ms` | **`38.63×`** | **`36.73×`** | `224.4 GCUPS` | `exact 100%` |
| `bio.hetero.sw.dna` | `32768x256x256` | `gcd.gotoh32.10c` | `368.178 ms` | `9.043 ms` | **`40.71×`** | **`41.08×`** | `237.5 GCUPS` | `exact 100%` |
| `bio.hetero.sw.dna` | `65536x256x256` | `gcd.gotoh32.10c` | `736.024 ms` | `17.493 ms` | **`42.08×`** | **`42.01×`** | `245.5 GCUPS` | `exact 100%` |
| `bio.hetero.sw.dna` | `32768x512x512` | `gcd.gotoh32.10c` | `1358.427 ms` | `33.665 ms` | **`40.35×`** | **`39.25×`** | **`255.2 GCUPS`** | `exact 100%` |
| `gpu.bio.myers.ed` | `16384x128x128` | `gcd.wf32.10c` | `35.601 ms` | `0.530 ms` | **`67.16×`** | **`65.04×`** | `506.4 GCUPS` | `exact 100%` |
| `gpu.bio.myers.ed` | `65536x128x128` | `gcd.wf32.10c` | `140.849 ms` | `0.515 ms` | **`273.29×`** | **`92.24×`** | `2.08 TCUPS` | `exact 100%` |
| `gpu.bio.myers.ed` | `65536x256x256` | `gcd.wf32.10c` | `579.723 ms` | `1.235 ms` | **`469.41×`** | **`474.28×`** | `3.48 TCUPS` | `exact 100%` |
| `gpu.bio.myers.ed` | `131072x256x256` | `gcd.wf32.10c` | `1158.731 ms` | `2.266 ms` | **`511.41×`** | **`507.13×`** | **`3.79 TCUPS`** | `exact 100%` |
| `bio.hetero.myers.ed` | `65536x256x256` | `gcd.wf32.10c` | `578.620 ms` | `1.495 ms` | **`387.16×`** | **`327.10×`** | `2.87 TCUPS` | `exact 100%` |
| `bio.hetero.myers.ed` | `131072x256x256` | `gcd.wf32.10c` | `1157.334 ms` | `3.162 ms` | **`366.05×`** | **`358.72×`** | `2.72 TCUPS` | `exact 100%` |
| `bio.hetero.myers.ed` | `262144x256x256` | `gcd.wf32.10c` | `2313.489 ms` | `5.843 ms` | **`395.91×`** | **`487.17×`** | `2.94 TCUPS` | `exact 100%` |
| `bio.hetero.myers.ed` | `131072x512x512` | `gcd.wf32.10c` | `4713.629 ms` | `8.105 ms` | **`581.55×`** | **`578.22×`** | **`4.24 TCUPS`** | `exact 100%` |
| `bio.hetero.minimizers` | `16777216x15x21` | `gcd.deque.10c` | `18.327 ms` | `5.518 ms` | **`3.32×`** | **`3.07×`** | `9.32 GB/s` | `exact 100%` |
| `bio.hetero.minimizers` | `33554432x15x21` | `gcd.deque.10c` | `37.463 ms` | `10.878 ms` | **`3.44×`** | **`3.44×`** | `9.46 GB/s` | `exact 100%` |
| `bio.hetero.minimizers` | `67108864x15x21` | `gcd.deque.10c` | `76.134 ms` | `21.654 ms` | **`3.52×`** | **`3.54×`** | **`9.51 GB/s`** | `exact 100%` |
| `bio.hetero.minimizers` | `67108864x11x31` | `gcd.deque.10c` | `73.741 ms` | `27.021 ms` | **`2.73×`** | **`2.75×`** | `8.70 GB/s` | `exact 100%` |
| `bio.hetero.fm_search` | `1048576x1000000x32` | `gcd.fm_sb.10c` | `26.787 ms` | `2.484 ms` | **`10.78×`** | **`9.73×`** | `422.1 Mrd/s` | `exact 100%` |
| `bio.hetero.fm_search` | `4194304x1000000x32` | `gcd.fm_sb.10c` | `107.050 ms` | `6.662 ms` | **`16.07×`** | **`16.52×`** | `629.6 Mrd/s` | `exact 100%` |
| `bio.hetero.fm_search` | `4194304x4000000x64` | `gcd.fm_sb.10c` | `258.184 ms` | `16.015 ms` | **`16.12×`** | **`17.28×`** | `261.9 Mrd/s` | `exact 100%` |
| `bio.hetero.fm_search` | `8388608x4000000x32` | `gcd.fm_sb.10c` | `230.495 ms` | `13.037 ms` | **`17.68×`** | **`16.85×`** | **`643.5 Mrd/s`** | `exact 100%` |

**24/24 hot wins (`2.73×–581.55×`) and 24/24 cold wins (`2.75×–578.22×`)** across all 6 cases.

## CPU vs GPU vs HETERO Shootouts

### Smith-Waterman & Needleman-Wunsch Alignment (DNA & `BLOSUM62` Protein)

| Workload | Shape (`B × Lq × Lr`) | CPU (10-Core NEON) | GPU (20-Core Metal) | HETERO (GPU + CPU) |
|---|---|---|---|---|
| `sw.dna` | `16384 × 150 × 150` | `8.050 ms` (`45.8 GCUPS`) | `3.121 ms` (`118.1 GCUPS`) | **`2.066 ms` (`178.4 GCUPS`)** |
| `sw.dna` | `32768 × 256 × 256` | `45.164 ms` (`47.5 GCUPS`) | `10.780 ms` (`199.2 GCUPS`) | **`9.745 ms` (`220.4 GCUPS`)** |
| `sw.dna` | `32768 × 512 × 512` | `174.674 ms` (`49.2 GCUPS`) | `40.511 ms` (`212.0 GCUPS`) | **`34.605 ms` (`248.2 GCUPS`)** |
| `sw.blosum62` | `8192 × 128 × 128` | `5.085 ms` (`26.4 GCUPS`) | `3.200 ms` (`41.9 GCUPS`) | **`2.109 ms` (`63.7 GCUPS`)** |
| `sw.blosum62` | `16384 × 256 × 256` | `38.264 ms` (`28.1 GCUPS`) | `12.014 ms` (`89.4 GCUPS`) | **`9.244 ms` (`116.2 GCUPS`)** |
| `nw.dna` | `16384 × 256 × 256` | `23.590 ms` (`45.5 GCUPS`) | `10.871 ms` (`98.8 GCUPS`) | **`7.127 ms` (`150.7 GCUPS`)** |

### Multi-Word Bit-Parallel Myers Edit Distance (Global & Semi-Global)

| Mode | Shape (`B × Lq × Lr`) | CPU (10-Core NEON+GPR) | GPU (20-Core Metal) | HETERO (GPU + CPU) |
|---|---|---|---|---|
| `myers.glob` | `65536 × 128 × 128` | `5.348 ms` (`200.8 GCUPS`) | `1.522 ms` (`705.4 GCUPS`) | **`1.079 ms` (`995.2 GCUPS`)** |
| `myers.glob` | `131072 × 256 × 256` | `26.554 ms` (`323.5 GCUPS`) | **`2.269 ms` (`3785.4 GCUPS`)** | `2.789 ms` (`3080.1 GCUPS`) |
| `myers.glob` | `131072 × 512 × 512` | `76.431 ms` (`449.6 GCUPS`) | `9.110 ms` (`3771.7 GCUPS`) | **`9.063 ms` (`3791.3 GCUPS`)** |
| `myers.semi` | `131072 × 256 × 256` | `26.896 ms` (`319.4 GCUPS`) | **`2.273 ms` (`3778.8 GCUPS`)** | `3.276 ms` (`2622.1 GCUPS`) |

### `(w, k)`-Minimizers, Canonical K-Mer Counting, & FM-Index Backward Search

| Operator | Shape | CPU (10-Core) | GPU (20-Core Metal) | HETERO (GPU + CPU) |
|---|---|---|---|---|
| `minimizers` | `16777216 × w=15 × k=21` | `16.042 ms` (`3.2 GB/s`) | `8.007 ms` (`6.4 GB/s`) | **`5.533 ms` (`9.2 GB/s`)** |
| `minimizers` | `33554432 × w=15 × k=21` | `34.090 ms` (`3.0 GB/s`) | `15.897 ms` (`6.4 GB/s`) | **`11.053 ms` (`9.2 GB/s`)** |
| `minimizers` | `67108864 × w=15 × k=21` | `68.021 ms` (`3.0 GB/s`) | `31.642 ms` (`6.4 GB/s`) | **`21.930 ms` (`9.3 GB/s`)** |
| `minimizers` | `67108864 × w=11 × k=31` | `64.971 ms` (`3.7 GB/s`) | `44.012 ms` (`5.5 GB/s`) | **`27.702 ms` (`8.7 GB/s`)** |
| `kmer_count` | `4194304 × k=15` (`4.05M` uniq) | `304.196 ms` (`13.8 Mkm/s`) | **`9.162 ms` (`457.8 Mkm/s`)** | `13.493 ms` (`310.9 Mkm/s`) |
| `kmer_count` | `8388608 × k=21` (`8.05M` uniq) | `632.705 ms` (`13.3 Mkm/s`) | **`18.006 ms` (`465.9 Mkm/s`)** | `25.986 ms` (`322.8 Mkm/s`) |
| `kmer_count` | `16777216 × k=31` (`15.76M` uniq) | `1295.550 ms` (`12.9 Mkm/s`) | **`49.262 ms` (`340.6 Mkm/s`)** | `63.936 ms` (`262.4 Mkm/s`) |
| `fm_count` | `1048576 × 1M × 32` (`build=39 ms`) | `9.562 ms` (`109.7 Mrd/s`) | **`1.718 ms` (`610.5 Mrd/s`)** | `2.481 ms` (`422.7 Mrd/s`) |
| `fm_count` | `4194304 × 1M × 32` (`build=40 ms`) | `38.865 ms` (`107.9 Mrd/s`) | `6.693 ms` (`626.6 Mrd/s`) | **`6.572 ms` (`638.2 Mrd/s`)** |
| `fm_count` | `4194304 × 4M × 64` (`build=183 ms`) | `77.526 ms` (`54.1 Mrd/s`) | `17.107 ms` (`245.2 Mrd/s`) | **`17.046 ms` (`246.1 Mrd/s`)** |
| `fm_count` | `8388608 × 4M × 32` (`build=181 ms`) | `80.788 ms` (`103.8 Mrd/s`) | **`14.851 ms` (`564.9 Mrd/s`)** | `15.545 ms` (`539.6 Mrd/s`) |

Because `kmer_count` has a `26–35×` GPU-over-CPU throughput advantage on random high-cardinality sequences, `BM_BIO_AUTO` routes large `kmer_count` workloads directly to the GPU (`465.9 Mkmers/s`) while `BM_BIO_HETERO` remains available for explicit split execution.

## 20-Shape Random Survey (`seed = 110`)

Deterministic 20-shape survey spanning all 6 operators (`sw.{dna,blosum62}` with uniform and variable lengths, `nw.{dna,blosum62}`, `myers.{glob,semi}` on DNA and 26-letter byte alphabets, `minimizers` including `w = 95 > 64`, `kmer_count` across both `k <= 15` open-addressing HT and `k > 15` 64-bit radix paths, and `fm_count` with uniform and variable read lengths) with 100% bit-exact parity verification against the CPU engine on both GPU and HETERO (`20/20` passed):

| # | Operator | Shape | GPU | HETERO | Parity |
|---|---|---|---|---|---|
| 1 | `sw.dna` | `7399x197x171(v=0,g=7/4)` | `1.847 ms` (`135.0 GCUPS`) | `1.404 ms` (`177.6 GCUPS`) | `EXACT` |
| 2 | `sw.dna` | `4060x319x109(v=1,g=9/3)` | `1.253 ms` (`112.6 GCUPS`) | `0.817 ms` (`172.8 GCUPS`) | `EXACT` |
| 3 | `sw.blosum62` | `2559x99x165(v=0,g=6/2)` | `1.318 ms` (`31.7 GCUPS`) | `0.832 ms` (`50.3 GCUPS`) | `EXACT` |
| 4 | `sw.blosum62` | `3380x129x88(v=1,g=5/2)` | `0.699 ms` (`54.9 GCUPS`) | `0.511 ms` (`75.0 GCUPS`) | `EXACT` |
| 5 | `nw.dna` | `2336x98x176` | `1.220 ms` (`33.0 GCUPS`) | `0.563 ms` (`71.6 GCUPS`) | `EXACT` |
| 6 | `nw.blosum62` | `4891x132x169` | `2.307 ms` (`47.3 GCUPS`) | `1.261 ms` (`86.5 GCUPS`) | `EXACT` |
| 7 | `myers.glob` | `23009x338x387(a=4)` | `1.540 ms` (`1954.8 GCUPS`) | `1.260 ms` (`2387.9 GCUPS`) | `EXACT` |
| 8 | `myers.semi` | `30070x188x423(a=4)` | `0.980 ms` (`2440.6 GCUPS`) | `0.919 ms` (`2602.5 GCUPS`) | `EXACT` |
| 9 | `myers.glob` | `34074x440x94(a=4)` | `0.643 ms` (`2191.8 GCUPS`) | `0.959 ms` (`1469.7 GCUPS`) | `EXACT` |
| 10 | `myers.semi` | `16359x320x434(a=26)` | `35.271 ms` (`64.4 GCUPS`) | `10.836 ms` (`209.7 GCUPS`) | `EXACT` |
| 11 | `minimizers` | `9137749xw=10xk=28(m=1603396)` | `5.654 ms` (`6.2 GB/s`) | `3.875 ms` (`9.0 GB/s`) | `EXACT` |
| 12 | `minimizers` | `23383251xw=12xk=15(m=3662856)` | `8.684 ms` (`9.4 GB/s`) | `7.435 ms` (`11.0 GB/s`) | `EXACT` |
| 13 | `minimizers` | `24606760xw=28xk=28(m=2226321)` | `13.950 ms` (`4.3 GB/s`) | `8.222 ms` (`7.3 GB/s`) | `EXACT` |
| 14 | `minimizers` | `7802038xw=95xk=8(m=162651)` | `23.676 ms` (`0.4 GB/s`) | `5.781 ms` (`1.8 GB/s`) | `EXACT` |
| 15 | `kmer_count` | `3215517xk=14(u=2962491)` | `7.318 ms` (`439.4 Mkm/s`) | `9.735 ms` (`330.3 Mkm/s`) | `EXACT` |
| 16 | `kmer_count` | `4058772xk=19(u=3689438)` | `7.986 ms` (`508.2 Mkm/s`) | `12.556 ms` (`323.2 Mkm/s`) | `EXACT` |
| 17 | `fm_count` | `751838x1538988x25(v=0)` | `1.588 ms` (`473.4 Mrd/s`) | `1.882 ms` (`399.6 Mrd/s`) | `EXACT` |
| 18 | `fm_count` | `873260x396658x40(v=0)` | `2.295 ms` (`380.5 Mrd/s`) | `2.484 ms` (`351.6 Mrd/s`) | `EXACT` |
| 19 | `fm_count` | `1025425x2051008x52(v=1)` | `3.010 ms` (`340.7 Mrd/s`) | `3.784 ms` (`271.0 Mrd/s`) | `EXACT` |
| 20 | `fm_count` | `1189843x1823611x45(v=0)` | `3.079 ms` (`386.4 Mrd/s`) | `3.408 ms` (`349.1 Mrd/s`) | `EXACT` |

## 30-Second Sustained Thermal Holds

Continuous back-to-back whole-machine `BM_BIO_HETERO` execution for 30 seconds per workload on M4 Pro (`Mac16,7`):

| Workload | Iterations (30 s) | Min | p05 | Median | Max | First 5 s | Last 5 s | Drift |
|---|---|---|---|---|---|---|---|---|
| `hetero.sw.dna` (`32768 × 256 × 256`) | `3,062` | `155.3` | `207.5` | **`219.1 GCUPS`** | `246.9` | `219.1` | `217.3` | **`-0.83%`** |
| `hetero.myers.ed` (`131072 × 256 × 256`) | `8,594` | `1786.1` | `2227.3` | **`2540.6 GCUPS`** | `2916.0` | `2245.5` | `2549.0` | **`+13.52%`** |
| `hetero.minimizers` (`67M × w=15 × k=21`) | `1,342` | `6.6` | `8.9` | **`9.1 GB/s`** | `9.3` | `9.1` | `9.1` | **`+0.65%`** |
| `hetero.fm_search` (`4.19M × 4M × 64`) | `1,805` | `190.8` | `236.6` | **`258.1 Mrd/s`** | `272.9` | `240.0` | `259.0` | **`+7.94%`** |

Zero thermal degradation across all four 30-second whole-machine holds (`-0.83%` to `+13.52%` drift), with adaptive GPU/CPU rate tracking settling cleanly across thousands of continuous iterations.
