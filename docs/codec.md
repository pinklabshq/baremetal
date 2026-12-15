# Columnar Compression, Bit-Packing, Checksums & Parallel BLAKE3 (`codec`)

Whole-machine baremetal data compression, columnar SIMD bit-packing, hardware checksums, and parallel cryptographic hashing for Apple Silicon, implemented in `include/baremetal/codec.h`, `src/cpu_codec.c`, and `src/gpu_codec.m`. `libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` with zero Apple compute frameworks (`Accelerate`, `vDSP`, `MPS`, `BNNS`, `libcompression`, or `CommonCrypto`).

Measured on **Apple M4 Pro (`Mac16,7`)**: 10 performance cores + 4 efficiency cores, 20-core G16 Metal GPU (`applegpu_g16s`), **24 GiB** LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references), macOS 27.2 (`26B123`), Apple clang 21.

## Scope & Guarantees

1. **Castagnoli CRC32C (`bm_{cpu,gpu}_codec_crc32c`, `bm_codec_crc32c_combine`, `_encode`):**
   - Exact Castagnoli polynomial `0x82F63B78` (reflected), verified against RFC 3720 test vectors (`"123456789"` -> `0xE3069283`) and unaligned lengths.
   - **CPU (`src/cpu_codec.c`):** 10-core 8-way 128-bit NEON PMULL folding (`vmull_p64` + `vmull_high_p64` + `veor3q_u64` with exact `1024/960`-bit and `512/448`-bit Castagnoli folding constants, 128 bytes per iteration), reduced via ARMv8.1 `__crc32cd` and combined across threads via exact `GF(2)` shift-matrix `bm_codec_crc32c_combine`.
   - **GPU (`src/gpu_codec.m`):** Parallel threadgroup slice-by-4 lookup with threadgroup-cached 4 × 256-entry tables and on-device `GF(2)` tree reduction.
   - **`BM_CODEC_HETERO`:** Splits `[0, g)` on GPU and `[g, N)` on 10 performance cores along 128-byte boundaries and combines `crc32c_combine(crc_gpu, crc_cpu, N - g)` bit-identically.

2. **Official BLAKE3-256 (`bm_{cpu,gpu}_codec_blake3`, `_encode`):**
   - Exact official BLAKE3-256 specification: 1024-byte leaf chunks, chaining values, and left-balanced binary Merkle tree, verified bit-for-bit against official KAT vectors (`0, 1, 63, 64, 65, 1024, 1025, 2048, 65536, 102400` bytes) and odd chunk counts across `CPU`, `GPU`, `HETERO`, and `AUTO`.
   - **CPU:** 10-core 4-way NEON SIMD (`uint32x4_t` hashing 4 chunks simultaneously per core with named registers, `vrev32q_u16` for `rot16`, `vqtbl1q_u8` for `rot8`, and `vsriq_n_u32` for `rot12`/`rot7`).
   - **GPU:** 64-chunk threadgroup-reduced leaf kernel (`codec_blake3_leaf64`) and 64-way parent reduction kernel (`codec_blake3_reduce64`) using zero-spill named scalar registers (`v0..v15`, `cv0..cv7`, `m0..m15`) and vectorized `uint4` 16-byte loads.
   - **`BM_CODEC_HETERO`:** Splits 64-chunk super-groups `[0, g_grp)` on GPU and `[g_grp, G)` on CPU into 128-byte-disjoint CV slots (`align_g = 4` super-CVs = 128 B), followed by exact Merkle root reduction.

3. **Standard-Interop Parallel Chunked LZ4-Raw (`bm_{cpu,gpu}_codec_lz4_{compress,decompress}`, `_encode`):**
   - Independent fixed-size chunks (`4 KiB..256 KiB`, default `64 KiB`) where every compressed chunk is a standard LZ4 raw block, verified bidirectionally against Apple `Compression.framework` (`COMPRESSION_LZ4_RAW`).
   - **CPU:** 10-core contiguous-slice encoder (`uint16_t htab[4096]` for `<= 64 KiB` chunks, `uint64_t` match scan via `__builtin_ctzll`, step acceleration on high-entropy spans, NEON wild-copy literals) and call-free NEON decoder (`lz4_wildcopy64` + single-instruction `vqtbl1q_u8` pattern expansion for all offsets `1..15`, strict bounds checks rejecting truncated, zero-offset, out-of-range, and overflowing hostile streams with `BM_ERR_ARG`).
   - **GPU:** 32-thread simdgroup-per-chunk compressor (sentinel `0xFFFF` hash tables in threadgroup memory, coalesced 1-byte loads + `simd_shuffle_down`/`simd_shuffle_up` register match probes, `packed_uchar4` literal copies, incompressible miss-streak acceleration) and 8-simdgroup-per-threadgroup coalesced `packed_uchar4` decompressor with conditional device barrier and atomic error reporting.

4. **Columnar Vertical Bit-Packing, Delta-FOR & Parquet `BYTE_STREAM_SPLIT` (`bm_{cpu,gpu}_codec_{bitpack,delta_for,bss}_{encode,decode}`, `_encode`):**
   - Exact `1..32`-bit vertical 128-element `uint32_t` block bit-packing/unpacking across 10-core NEON, Metal `simd_shuffle` GPU kernels, and `BM_CODEC_HETERO`.
   - Two-pass monotonic/time-series Delta + Frame-of-Reference (`min_delta` + per-block bit-width `0..32`, GPU inclusive scan via `simd_prefix_exclusive_sum`, strict metadata validation on decode).
   - Exact Parquet `BYTE_STREAM_SPLIT` for 4-stream FP32 and 8-stream FP64 using NEON `vld4q_u8`/`vst4q_u8` on CPU, `uint4` coalesced GPU kernels, and 128-byte cache-line-disjoint `BM_CODEC_HETERO` (with 128-element CPU guard seams at `[0, 128)` and `[g - 128, g)` whenever `n_elems % 128 != 0` on encode, keeping both intra-stream and inter-stream boundaries 128-byte disjoint).

## Safety & Unified-Memory Architecture

- **Composable `_encode` scratch pool:** Each `bm_gpu_codec` owns a per-slot `MTLSharedEvent` scratch pool (`BmCodecScratchPool`) that recycles private scratch slots only after `slot.doneEvent.signaledValue >= slot.doneSig`, with zero `[cb addCompletedHandler:...]` callbacks.
- **Shader & dispatch invariants:** Shaders compile at runtime under `MTLMathModeSafe`; dynamic threadgroup sizes clamp against `pso.maxTotalThreadsPerThreadgroup`; fixed-stride kernels (`64`, `128`, `256`) return `BM_ERR_UNSUPPORTED` rather than silently shrinking; synchronous spin waits check `cb.status == MTLCommandBufferStatusError`; no kernel ever writes to a handle-shared dummy buffer.
- **Buffer storage mode matrix:** `MTLStorageModePrivate` buffers are rejected with `BM_ERR_ARG` on every active slot under `BM_CODEC_CPU` and `BM_CODEC_HETERO`, and supported cleanly under `BM_CODEC_GPU`, `BM_CODEC_AUTO` (routes to GPU), and all 10 `bm_gpu_codec_*_encode` functions.
- **Adaptive `BM_CODEC_HETERO` control:** Every heterogeneous op aligns splits via `cacheline_step_u64` + `max_gpu` clamps for strict 128-byte disjointness, calibrates on the first 4 calls per shape key (`tr->key != key || tr->calls < 4u`) using `cb.GPUStartTime`/`GPUEndTime`, and tracks steady-state DVFS shifts via spin-wait early-completion sensing (`event.signaledValue >= sig`) with damped post-oscillation steps. CPU scratch caching is capped at `32 MiB` and released by `__attribute__((destructor))`.

## Design Shootouts

| Component | Candidate | Measured Result (M4 Pro) | Decision |
| --- | --- | --- | --- |
| CPU CRC32C (256 MiB, 10c) | 4-way `__crc32cd` + 16 KiB `gf2_mat_vec` | `99.7 GB/s` (`4.39x` vs `gcd.s8.10c`) | Replaced |
| CPU CRC32C (256 MiB, 10c) | 8-way 128B NEON PMULL (`vmull_p64` + `veor3q_u64`) | **`217.0 GB/s`** (`9.54x`, `94.8%` of 229 GB/s) | **Selected** |
| GPU BLAKE3 (256 MiB, GPU) | Indexed `st[16]` / `m[16]` + `kB3Sched[7][16]` | `~60–82 GB/s` (register spills on G16) | Replaced |
| GPU BLAKE3 (256 MiB, GPU) | Zero-spill named registers + `uint4` 16B loads | **`202.2 GB/s`** GPU / **`177.4 GB/s`** 30s hetero | **Selected** |
| GPU LZ4 Decompress (256 MiB) | 1 thread per chunk (barrier-free) | `12.6 GB/s` (`16.8 ms` at 16 MiB, SIMT divergence) | Rejected |
| GPU LZ4 Decompress (256 MiB) | 4 simdgroups/TG + 4 KiB TG SRAM ring | `13.4 GB/s` (halved occupancy + double writes) | Rejected |
| GPU LZ4 Decompress (256 MiB) | 8 simdgroups/TG, zero TG SRAM, `packed_uchar4` | **`17.5 GB/s`** (`1.93 ms` at 16 MiB) | **Selected** |
| CPU LZ4 Decompress (16 MiB, 1T) | Branchy copy + `_memcpy` on `lit>=15`/`ml>=19` | `6.13 GB/s` (callee-saved spills + call overhead) | Replaced |
| CPU LZ4 Decompress (16 MiB, 1T) | Call-free inline `lz4_wildcopy64` + `vqtbl1q_u8` | **`7.03+ GB/s`** 1T / **`110.7 GB/s`** 10c hot | **Selected** |

## Head-to-Head `bm vs` Results (`--reps 15 --cold`)

Command: `bm vs codec.hetero.blake3 cpu.codec.crc32c codec.hetero.lz4_enc codec.hetero.lz4_dec codec.hetero.bitpack.u32 codec.hetero.bss.f32 --reps 15 --cold`. Every case uses mixed-entropy structured telemetry, JSON logs, and scientific FP32 corpora with preallocated baseline scratch and 100%-byte lossless/exact verification (`12/12` `--corrupt ours|base` return `rc=1`).

| Case | Size | Fastest Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Ours Hot (GB/s) | Cold Ratio | Check |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `codec.hetero.blake3` | `16 MiB` | `cc.sha256.m10` | `1.973` | `0.396` | **4.98x** | `42.34` | `4.40x` | pass |
| `codec.hetero.blake3` | `64 MiB` | `cc.sha256.m10` | `5.747` | `1.129` | **5.09x** | `59.44` | `4.36x` | pass |
| `codec.hetero.blake3` | `128 MiB` | `cc.sha256.m10` | `10.021` | `1.818` | **5.51x** | `73.84` | `4.79x` | pass |
| `codec.hetero.blake3` | `256 MiB` | `cc.sha256.m10` | `18.936` | `2.813` | **6.73x** | `95.43` | `5.12x` | pass |
| `cpu.codec.crc32c` | `16 MiB` | `gcd.s8.10c` | `0.863` | `0.179` | **4.83x** | `93.86` | `4.90x` | pass |
| `cpu.codec.crc32c` | `64 MiB` | `gcd.s8.10c` | `3.060` | `0.374` | **8.18x** | `179.5` | `8.12x` | pass |
| `cpu.codec.crc32c` | `128 MiB` | `gcd.s8.10c` | `5.973` | `0.673` | **8.88x** | `199.5` | `8.85x` | pass |
| `cpu.codec.crc32c` | `256 MiB` | `gcd.s8.10c` | `11.793` | `1.237` | **9.54x** | `217.0` | `9.51x` | pass |
| `codec.hetero.lz4_enc` | `16 MiB` | `apple.lz4.10c` | `1.123` | `0.863` | **1.30x** | `19.43` | `1.21x` | pass (`1.50x` cr) |
| `codec.hetero.lz4_enc` | `64 MiB` | `apple.lz4.10c` | `4.354` | `3.554` | **1.22x** | `18.88` | `1.30x` | pass (`1.50x` cr) |
| `codec.hetero.lz4_enc` | `128 MiB` | `apple.lz4.10c` | `8.696` | `5.556` | **1.57x** | `24.16` | `1.49x` | pass (`1.50x` cr) |
| `codec.hetero.lz4_enc` | `256 MiB` | `apple.lz4.10c` | `17.409` | `10.755` | **1.62x** | `24.96` | `1.59x` | pass (`1.50x` cr) |
| `codec.hetero.lz4_dec` | `16 MiB` | `apple.lz4d.10c` | `0.255` | `0.152` | **1.68x** | `110.7` | `0.99x` | pass |
| `codec.hetero.lz4_dec` | `64 MiB` | `apple.lz4d.10c` | `1.006` | `1.005` | **1.00x** | `66.76` | `0.98x` | pass |
| `codec.hetero.lz4_dec` | `128 MiB` | `apple.lz4d.10c` | `2.008` | `2.022` | `0.99x` | `66.39` | `1.02x` | pass |
| `codec.hetero.lz4_dec` | `256 MiB` | `apple.lz4d.10c` | `4.152` | `3.968` | **1.05x** | `67.64` | `1.00x` | pass |
| `codec.hetero.bitpack.u32` | `16M x 12` | `gcd.bp.10c` | `1.801` | `0.755` | **2.39x** | `244.5` | `2.28x` | pass |
| `codec.hetero.bitpack.u32` | `32M x 10` | `gcd.bp.10c` | `3.656` | `1.533` | **2.38x** | `229.8` | `2.37x` | pass |
| `codec.hetero.bitpack.u32` | `64M x 12` | `gcd.bp.10c` | `7.246` | `3.095` | **2.34x** | `238.5` | `2.22x` | pass |
| `codec.hetero.bitpack.u32` | `64M x 16` | `gcd.bp.10c` | `7.369` | `3.399` | **2.17x** | `236.9` | `2.17x` | pass |
| `codec.hetero.bss.f32` | `16M` | `gcd.bss.10c` | `1.432` | `1.200` | **1.19x** | `223.7` | `1.28x` | pass |
| `codec.hetero.bss.f32` | `32M` | `vimg.10c` | `2.859` | `2.441` | **1.17x** | `220.0` | `1.18x` | pass |
| `codec.hetero.bss.f32` | `64M` | `gcd.bss.10c` | `5.747` | `4.876` | **1.18x** | `220.2` | `1.19x` | pass |
| `codec.hetero.bss.f32` | `128M` | `gcd.bss.10c` | `11.445` | `9.627` | **1.19x** | `223.1` | `1.12x` | pass |

*Note on `codec.hetero.blake3` hot-steady throughput:* In dedicated hot runs without `--cold` GPU sleep/wake alternation, `codec.hetero.blake3` reaches `109.3 GB/s` (`8.88x`) at `64 MiB`, `123.7 GB/s` (`9.45x`) at `128 MiB`, `151.0 GB/s` (`10.61x`) at `256 MiB`, and `177.4 GB/s` sustained during the 30-second thermal hold.

## LZ4 Entropy & Compressibility Sweep (`64 MiB`, `seed=107`)

Comparing `BM_CODEC_HETERO` against 10-core Apple `Compression.framework` (`COMPRESSION_LZ4_RAW`) across 0%–100% incompressible random payloads (`ok=1` bit-exact decode on every point):

| Random Share | Ours CR | Apple CR | Enc Ours (GB/s) | Enc Apple (GB/s) | Enc Ratio | Dec Ours (GB/s) | Dec Apple (GB/s) | Dec Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0%` | `1.70x` | `1.72x` | `19.79` | `13.06` | **1.51x** | `53.57` | `50.85` | **1.05x** |
| `20%` | `1.49x` | `1.50x` | `22.47` | `14.48` | **1.55x** | `66.92` | `63.80` | **1.05x** |
| `50%` | `1.25x` | `1.26x` | `26.28` | `17.24` | **1.52x** | `96.06` | `84.19` | **1.14x** |
| `80%` | `1.08x` | `1.09x` | `56.68` | `20.97` | **2.70x** | `143.42` | `115.98` | **1.24x** |
| `100%` | `1.00x` | `1.00x` | `140.44` | `25.04` | **5.61x** | `128.43` | `122.58` | **1.05x** |

## 20-Shape `seed=107` Random Survey (`--reps 5`)

Generated deterministically with Python `random.Random(107)` over odd unaligned byte lengths, odd element counts, and prime/odd bit widths (`3, 11, 27, 31`). All `20/20` shapes pass exact verification and beat the fastest Apple/10-core GCD baseline:

| # | Case | Shape | Baseline | Base (GB/s) | Ours (GB/s) | Ratio | Check |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | `codec.hetero.blake3` | `70358801` | `cc.sha256.m10` | `12.36` | `60.29` | **4.88x** | pass |
| 2 | `codec.hetero.blake3` | `170572986` | `cc.sha256.m10` | `13.66` | `68.49` | **5.01x** | pass |
| 3 | `codec.hetero.blake3` | `160233131` | `cc.sha256.m10` | `13.61` | `66.64` | **4.90x** | pass |
| 4 | `codec.hetero.blake3` | `199377257` | `cc.sha256.m10` | `13.80` | `71.86` | **5.21x** | pass |
| 5 | `cpu.codec.crc32c` | `180769150` | `gcd.s8.10c` | `22.60` | `210.3` | **9.31x** | pass |
| 6 | `cpu.codec.crc32c` | `118354429` | `gcd.s8.10c` | `22.43` | `198.1` | **8.83x** | pass |
| 7 | `cpu.codec.crc32c` | `133719843` | `gcd.s8.10c` | `22.49` | `201.6` | **8.96x** | pass |
| 8 | `codec.hetero.lz4_enc` | `91330825` | `apple.lz4.10c` | `15.09` | `24.49` | **1.62x** | pass |
| 9 | `codec.hetero.lz4_enc` | `45383469` | `apple.lz4.10c` | `15.30` | `18.91` | **1.24x** | pass |
| 10 | `codec.hetero.lz4_enc` | `122353887` | `apple.lz4.10c` | `15.32` | `23.18` | **1.51x** | pass |
| 11 | `codec.hetero.lz4_dec` | `154412558` | `apple.lz4d.10c` | `66.34` | `66.84` | **1.01x** | pass |
| 12 | `codec.hetero.lz4_dec` | `41655168` | `apple.lz4d.10c` | `64.96` | `67.10` | **1.03x** | pass |
| 13 | `codec.hetero.lz4_dec` | `75528444` | `apple.lz4d.10c` | `65.50` | `66.30` | **1.01x** | pass |
| 14 | `codec.hetero.bitpack.u32` | `29424591x11` | `gcd.bp.10c` | `93.85` | `235.3` | **2.51x** | pass |
| 15 | `codec.hetero.bitpack.u32` | `21162431x27` | `gcd.bp.10c` | `105.2` | `234.2` | **2.23x** | pass |
| 16 | `codec.hetero.bitpack.u32` | `20957197x3` | `gcd.bp.10c` | `106.0` | `252.4` | **2.38x** | pass |
| 17 | `codec.hetero.bitpack.u32` | `47967391x31` | `gcd.bp.10c` | `105.5` | `236.4` | **2.24x** | pass |
| 18 | `codec.hetero.bss.f32` | `34375719` | `gcd.bss.10c` | `186.5` | `215.1` | **1.15x** | pass |
| 19 | `codec.hetero.bss.f32` | `28965455` | `vimg.10c` | `186.1` | `212.2` | **1.14x** | pass |
| 20 | `codec.hetero.bss.f32` | `80141495` | `gcd.bss.10c` | `186.9` | `217.6` | **1.16x** | pass |

## 30-Second Sustained Thermal Holds

Continuous 30.0-second back-to-back execution comparing `0–5 s` mean throughput to `25–30 s` mean throughput:

| Workload | Calls | 0–5 s Mean (GB/s) | 25–30 s Mean (GB/s) | Kept |
| --- | ---: | ---: | ---: | ---: |
| `codec.hetero.blake3` (`256 MiB`) | `19,799` | `176.36` | `177.40` | **100.6%** |
| `cpu.codec.crc32c` (`256 MiB`) | `24,305` | `216.89` | `217.60` | **100.3%** |
| `codec.hetero.lz4_enc` (`128 MiB`) | `5,115` | `22.98` | `22.99` | **100.0%** |
| `codec.hetero.bitpack.u32` (`64M x 12`) | `9,551` | `237.00` | `238.39` | **100.6%** |
