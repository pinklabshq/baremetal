# Baremetal Galois-Field Erasure & Error-Correction Engine (`coding`)

A whole-machine erasure and error-correction engine over GF(2^8) and GF(2^16) on Apple Silicon. It covers systematic Cauchy Reed-Solomon encoding and shard reconstruction, O(n log n) additive-FFT Reed-Solomon over GF(2^16), batched RS(n, k) errors-and-erasures decoding (Berlekamp-Massey, Chien, Forney), and batched GF(2^8) linear solves for random linear network coding. It runs on the 10-core normal-mode ARM64 NEON CPU (`src/cpu_coding.c`), the Metal GPU (`src/gpu_coding.m`, MSL compiled at runtime with `MTLMathModeSafe`), and both at once through unified memory (`BM_CODING_HETERO`). `libbaremetal.dylib` links no Apple compute framework: `nm -u` finds zero `Accelerate`, `vDSP`, `vForce`, `BNNS`, `MPS`, `MPSGraph` or `CoreML` symbols, and `otool -L` lists only `Metal`, `Foundation`, `CoreFoundation`, `IOKit`, `libobjc` and `libSystem`.

Field arithmetic is exact, so every result is bitwise identical across thread counts and across CPU, GPU and HETERO, and the CPU engine is an exact reference for the GPU. The tests check both against arithmetic written from first principles (shift-and-add products, Lagrange interpolation, long division), not against the engine's own tables.

## Hardware & Measurement Baseline

All measurements below were collected on:
- **Machine:** Apple M4 Pro (`Mac16,7`), 10 P-cores + 4 E-cores, 20-core Metal GPU, 24 GiB LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references)
- **Software:** macOS 27.2 (`26B123`), Apple clang 21.0.0, CMake 4.0.3, Command Line Tools only (MSL compiled at runtime with `MTLMathModeSafe`)
- **Build:** Release (`-O3`, `-Wall -Wextra -Werror`, zero warnings), `info = NULL` inside every timed loop, zero `addCompletedHandler` callbacks, per-slot `MTLSharedEvent` scratch recycling

## Architecture Overview

| Pillar | Public API | CPU Engine (`src/cpu_coding.c`) | GPU Engine (`src/gpu_coding.m`) | `BM_CODING_HETERO` |
|---|---|---|---|---|
| **1. Cauchy RS encode** | `bm_{cpu,gpu}_coding_rs_encode_u8` (+ `_encode`) | Parity row $i$ is $\sum_j C_{ij} d_j$ with $C_{ij} = 1/((k+i) \oplus j)$ over GF(2^8) `0x11D`. NEON split-nibble products: two `vqtbl1q_u8` lookups and one `veor3q_u8` per 16 bytes per coefficient, four output rows per pass over column blocks of about 128 KiB of input so the inputs stay cached | Shuffle tables: entry $l$ of a 32-entry table row holds, in byte $r$, coefficient $r$ of a four-row group times nibble value $l$, so two `simd_shuffle` calls multiply one byte by four coefficients; each thread reads one 32-bit word of input | Stripe bytes split on 128-byte boundaries |
| **2. Cauchy RS rebuild** | `bm_{cpu,gpu}_coding_rs_reconstruct_u8` (+ `_encode`) | Takes the first $k$ surviving shards (ascending), inverts their $k \times k$ generator rows by Gauss-Jordan, and multiplies the $n_\text{erased} \times k$ result by the survivors; the last erasure pattern's matrix and tables are cached | Same planner on the CPU, then the shuffle-table product with a row-offset table that gathers the survivors | Stripe bytes |
| **3. Additive-FFT RS** | `bm_{cpu,gpu}_coding_fft_rs_{encode,reconstruct}_u16` (+ `_encode`) | GF(2^16) `0x1100B` in Cantor-basis coordinates, where the subspace polynomials are shifts: $s_i(p) = p \gg i$. Encode runs an IFFT per data chunk at coset $(c+1) m_\text{pow}$, XORs, and runs one FFT at coset 0. Rebuild evaluates the erasure locator by a Walsh-Hadamard transform of discrete logs, multiplies, runs IFFT, formal derivative, FFT, and divides by the locator derivative. Column tiles hold 16 symbols as 16 low bytes then 16 high bytes, so a product is eight `vqtbl1q_u8` lookups | Butterfly layers in passes of up to five, held in registers and exchanged through SIMD-group shuffles; an 8 MiB matrix of GF(2^16) nibble products (row $c$: $c$ times every nibble value) is built once per device on the GPU | Stripe bytes |
| **4. RS(n, k) decode** | `bm_{cpu,gpu}_coding_rs_decode_errors_u8` (+ `_encode`) | 16 codewords transposed per NEON vector: syndromes by Horner steps (`vqtbl1q_u8` + `veor3q_u8`), then per codeword the erasure locator, Berlekamp-Massey, a 16-wide table Chien search, Forney, and a syndrome re-check of the error pattern it found | Step 1: syndromes as a GF(2^8) product over 128 codewords per SIMD group (four per thread) against a per-shape table. Step 2: one thread per codeword runs the same algebra with threadgroup log/exp tables | Batch items in steps that keep both shares 128-byte aligned |
| **5. RLNC solve** | `bm_{cpu,gpu}_coding_rlnc_solve_u8` (+ `_encode`) | Per block, Gauss-Jordan on $[A \mid I]$ with the first nonzero pivot and NEON row operations, then $X = A^{-1} Y$ with split-nibble tables; rank reported per block, singular blocks written as zeros | One threadgroup per block inverts $A$ and writes its shuffle tables (all zero when singular), then the product kernel computes $X$ | Batch blocks in 128-byte-aligned steps |
| **6. Whole-machine HETERO** | `bm_gpu_coding_create(..., BM_CODING_HETERO, ...)`, `bm_gpu_coding_set_split` | Runs its share on the 10 P-cores while the GPU runs the rest | Commits the GPU share in one command buffer before the CPU starts, then spins on an `MTLSharedEvent` (`waitUntilCompleted` on calibration calls) | Shape-keyed calibration from GPU timestamps and CPU wall time |

### Key Implementation Details

- **Cauchy construction.** With $x_i = k + i$ and $y_j = j$, every square submatrix of $C$ is a Cauchy matrix and so nonsingular, which makes $[I; C]$ maximum-distance separable for any $k + m \le 255$: any $k$ of the $k + m$ shards recover the data.
- **Cantor basis.** $b_0 = 1$ and $b_i^2 + b_i = b_{i-1}$, each solved by the half-trace of $b_{i-1}$ in GF(2^16). In these coordinates the subspace vanishing polynomial $s_i$ maps the element with coordinates $p$ to the element with coordinates $p \gg i$, so every butterfly twiddle is one table lookup. Symbol position $p$ is the element with Cantor coordinates $p$; parity $j$ sits at position $j$ and data $i$ at $m_\text{pow} + i$, and the codeword is the unique polynomial of degree below $n - m_\text{pow}$ in the novel basis that matches the data and vanishes on the padding positions.
- **Erasure locator.** Each position's locator value is $\prod_{q \in E} (w_p + w_q)$. Its discrete log at every position is the Walsh-Hadamard transform of the erased-position indicator against the table $\log(w_p)$, taken mod 65535, so the whole locator costs one $n \log n$ transform instead of $|E| \cdot n$ products.
- **Decoder re-check.** After Forney, the decoder recomputes all $n - k$ syndromes of the error pattern it found and declares the codeword uncorrectable when they differ. This catches miscorrections that Berlekamp-Massey and Chien alone would accept: a codeword past $2t + s \le n - k$ is either corrected to a valid codeword or reported as $-1$ with its bytes unchanged.
- **HETERO split.** The CPU and GPU shares never share a 128-byte line: stripe operations split at a multiple of 128 bytes and only when the shard stride is a multiple of 128; the decoder splits at multiples of $\operatorname{lcm}(128/\gcd(n, 128), 32)$ codewords and the solver at multiples of $\operatorname{lcm}(128/\gcd(k \cdot \text{len}, 128), 32)$ blocks. Anything else runs whole on one device. The first four calls of a shape and one call in every 64 wait with `waitUntilCompleted` to read GPU timestamps; the rest spin on a shared event. The share solves $f W/r_g + L = (1-f) W / r_c$ for GPU rate $r_g$, CPU rate $r_c$ and GPU launch latency $L$. The CPU-alone time comes from whole calls the CPU has run, or else from its rate in split calls; when a split saves less than 40% against that estimate, one call in every 64 runs wholly on the CPU to measure it. A share below 0.1, or a measured split call that is not faster than the CPU alone, runs the call on the CPU; while the CPU keeps winning, the GPU re-probe interval doubles up to 4096 calls.
- **Status semantics.** Status priority is fixed, first match wins: `BM_ERR_ARG` for NULL handles or pointers and foreign command buffers, `BM_ERR_RANGE` for shapes, params and byte counts, `BM_ERR_ARG` for private buffers under `CPU`/`HETERO`, short buffers, misaligned offsets and overlap, then `BM_ERR_RANGE` for erased indices out of range or repeated. Every `_encode` validates and reserves scratch before it opens an encoder, so a rejected call leaves the command buffer untouched. Uncorrectable codewords and singular blocks are per-item outcomes (`corrected[b] = -1`, `rank[b] < k`), and become `BM_ERR_RANGE` only when the caller passes no per-item array.

## Algebraic Verification Proofs

`tests/test_coding.m` builds its own reference arithmetic and never reads the engine's tables: GF(2^8) and GF(2^16) products by shift-and-add, inverses by search, logarithms from a generator found by counting element orders, Cantor coordinates as XOR sums of the library's basis (whose recurrence is checked separately), parity by Lagrange interpolation, and RS codewords by long division. `test_coding` (CPU, ~1.2 s) and `coding_hw` (Metal, ~2 s) pass under Release, Debug, ASan + UBSan (`halt_on_error=1`) and TSan.

| Property | What the test does | Result |
|---|---|---|
| GF(2^8) field | All 65,536 products and 255 inverses against shift-and-add; `gf8_invert` at $n \in \{1, 2, 3, 7, 16, 64, 255\}$ checked as $A A^{-1} = A^{-1} A = I$; singular matrices return their rank, `BM_ERR_RANGE` and a zeroed inverse | 0 mismatches |
| Cauchy matrix and MDS | `rs_matrix_u8` equals $1/((k+i) \oplus j)$ for $(k, m) \in \{(1,1), (10,4), (200,55), (1,254), (254,1)\}$; for $(4,4), (6,3), (3,9), (8,5)$ every one of the $\binom{k+m}{k}$ row subsets of $[I; C]$ has full rank | 0 singular subsets |
| Cauchy encode and rebuild | Parity against the reference product at 7 shapes from $(1, 254)$ to $(16, 4, 2^{20} + 37)$, with 1 and 10 threads; every erasure pattern of $(5,3)$, $(4,4)$, $(1,6)$, $(9,1)$ rebuilt; encoder linearity $G(D_1 \oplus D_2) = G D_1 \oplus G D_2$ | Bit-exact |
| GF(2^16) and Cantor basis | $b_0 = 1$, $b_i^2 + b_i = b_{i-1}$ for $i = 1..15$, the 16 elements linearly independent; 200,000 random and 25 edge products in both bases against shift-and-add; `to_poly` and `from_poly` against the reference and inverse to each other over all 65,536 values | 0 mismatches |
| Additive FFT | `gf16_fft` against direct evaluation of $\sum_j c_j X_j(x)$ with $X_j = \prod_{i \in j} s_i$ at 8 sizes and coset bases from $n = 1$ to $n = 256$ at base 65280; $s_i(p) = p \gg i$ for all 16 $i$ at every evaluated position; IFFT then FFT is the identity at $n = 65536$, 4096 and 32 | Bit-exact |
| FFT-code parity | Parity equals Lagrange interpolation through the data and the zero positions, evaluated at the parity positions; every codeword's novel-basis coefficients vanish from degree $n - m_\text{pow}$ up | Bit-exact |
| FFT-code rebuild | Encode-erase-rebuild cycles at 11 small shapes over every erasure count, every erasure pattern of small codes, and the 4096 + 1024, 61440 + 4096 and 2048 + 512 shard stripes with $m$ shards erased | Bit-exact |
| RS(n, k) decode | Encoder against long division for 6 code shapes; 7 batch shapes from RS(2,1) to RS(255,223) with and without erasure masks, at 1 and 10 threads: correctable words restored with the exact changed-byte count, words at $2e + f = n - k$ corrected, every word past the radius either flagged $-1$ with its bytes unchanged or decoded to a valid codeword within distance $t$ (at most 10% of them), $n - k$ erasures alone corrected, $n - k + 1$ erasures rejected | 0 wrong outputs |
| RLNC solve | Every $k$ from 1 to 64 against an independent elimination (rank and solution), including permuted, duplicate-row, identity, zero-row and zero-column systems; rank-deficient blocks zeroed | Exact ranks and solutions |
| Status priority | Every argument class of every entry point, in each priority order, on CPU and Metal | Pass |
| Metal parity | 35 shapes across the six operations, each under `GPU`, `CPU`, `AUTO` and `HETERO` plus fixed 0.01 / 0.5 / 0.99 splits, compared byte for byte with the CPU engine | 0 mismatches |
| Metal encode path | `MTLStorageModePrivate` matrices by mode, six encodes in one command buffer at 4-byte offsets between `0xA5` guard bytes, 12 command buffers in flight on the slot pool, 66 calls through recalibration, whole-device fallback for stripes with no 128-byte-disjoint split | Pass, canaries intact |
| Concurrency | 4 threads sharing the CPU worker pool, and 4 callers sharing one `GPU` and one `HETERO` handle | 0 TSan reports |

To confirm the comparisons are live, a copy of the test with perturbed references (one flipped Cauchy parity byte, one changed Lagrange weight, FFT-rebuild outputs rejected) fails 19 CPU checks and every affected Metal parity and recalibration check.

## Head-to-Head `bm vs` Benchmarks (Hot & Cold)

Apple ships no Galois-field arithmetic: Accelerate has no GF(2^8) or GF(2^16) routine, and no MPS or MPSGraph kernel decodes or solves over a finite field. Each case therefore races the fastest passing baseline built from what Apple does ship. Cauchy encode and rebuild also run as MPSGraph GF(2) bit-matrix products: each byte expands to 8 bits, an fp16 matmul against the 8x8 bit blocks of the coefficient matrix counts at most $8 \cdot 255 = 2040$ ones (exact in fp16), and the low bit of each count is the GF(2) sum (`exL1`, `exL0`, `L1`, `L0`, with the event wait `.ev` tried on the fastest). Beside them run zero-malloc 10-core GCD ports with NEON split-nibble tables. The additive FFT, the decoder and the solver have data-dependent control flow or GF(2^16) products that MPSGraph cannot express, so their baselines are zero-malloc 10-core GCD ports of the same algorithms with log tables.

Before timing, each side is checked against a reference built outside the library: Cauchy parity from a NEON product spot-checked by scalar arithmetic on sampled columns, FFT parity from the scalar baseline cross-checked by Lagrange interpolation on sampled symbol columns, rebuilt shards against the erased originals, decoded words and changed-byte counts against the planted errors, and RLNC solutions and ranks against the planted payload. All runs used `bm vs coding.hetero.<case> --cold --reps 3` under the hardware lock: each side takes 5 warm-up samples and then 3 timed ones, a hot sample being a block of back-to-back calls and a cold sample one call after 100 us asleep, and the tables give the medians. Every timed call passes `info = NULL`. Ratios above 1 mean ours is faster. The checks are live: with `--corrupt ours` or `--corrupt base`, which spoils one output byte of that side, all six cases report `mismatched=1` on the spoiled side and `bm vs` exits 1 (12 of 12 runs).

| Case | Operation | Fastest baseline | Hot ratio | Cold ratio |
|---|---|---|---:|---:|
| `coding.hetero.rs_encode.u8` | Cauchy RS encode | `gcd.10T.neon` | 1.41x to 3.66x | 1.76x to 3.79x |
| `coding.hetero.rs_reconstruct.u8` | Cauchy RS rebuild (m shards erased) | `gcd.10T.neon` | 1.37x to 3.70x | 1.74x to 3.66x |
| `coding.hetero.fft_rs_encode.u16` | Additive-FFT RS encode over GF(2^16) | `gcd.10T.scalar` | 5.32x to 6.99x | 3.61x to 7.13x |
| `coding.hetero.fft_rs_reconstruct.u16` | Additive-FFT RS rebuild (m shards erased) | `gcd.10T.scalar` | 7.45x to 10.48x | 6.80x to 10.96x |
| `coding.hetero.rs_decode_errors.u8` | RS(n, k) errors decode, t byte errors per codeword | `gcd.10T.scalar` | 4.32x to 10.62x | 4.45x to 10.71x |
| `coding.hetero.rlnc_solve.u8` | RLNC solve | `gcd.10T.neon` | 1.67x to 3.02x | 1.67x to 2.76x |

### `coding.hetero.rs_encode.u8`: Cauchy RS encode

Sizes are k x m x shard bytes.

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `16x4x4194304` | `gcd.10T.neon` | 1.007 | 0.714 | **1.412x** | 0.981 | 0.557 | **1.761x** | parity bytes=16777216 mismatched=0 vs NEON reference (scalar-sampled) | pass |
| `16x4x16777216` | `gcd.10T.neon` | 3.870 | 1.816 | **2.131x** | 3.829 | 1.768 | **2.165x** | parity bytes=67108864 mismatched=0 vs NEON reference (scalar-sampled) | pass |
| `32x8x4194304` | `gcd.10T.neon` | 4.966 | 1.448 | **3.430x** | 5.067 | 1.527 | **3.318x** | parity bytes=33554432 mismatched=0 vs NEON reference (scalar-sampled) | pass |
| `64x16x2097152` | `gcd.10T.neon` | 9.193 | 2.512 | **3.660x** | 9.179 | 2.422 | **3.790x** | parity bytes=33554432 mismatched=0 vs NEON reference (scalar-sampled) | pass |

The MPSGraph bit-matrix variants passed their checks but lost to the GCD port at every size (hot, fastest variant): `16x4x4194304` `mpsg.exL0.ev` 33.9 ms (32x slower), `16x4x16777216` `mpsg.L1.ev` 141.4 ms (36x slower), `32x8x4194304` `mpsg.L0.ev` 76.4 ms (15x slower), `64x16x2097152` `mpsg.exL1.ev` 92.2 ms (10x slower).

### `coding.hetero.rs_reconstruct.u8`: Cauchy RS rebuild (m shards erased)

Sizes are k x m x shard bytes.

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `16x4x4194304` | `gcd.10T.neon` | 1.007 | 0.737 | **1.366x** | 0.947 | 0.545 | **1.737x** | 4 erased shards bytes=16777216 mismatched=0 vs originals | pass |
| `16x4x16777216` | `gcd.10T.neon` | 3.953 | 1.796 | **2.201x** | 3.989 | 1.787 | **2.233x** | 4 erased shards bytes=67108864 mismatched=0 vs originals | pass |
| `32x8x4194304` | `gcd.10T.neon` | 4.952 | 1.552 | **3.190x** | 5.004 | 2.176 | **2.300x** | 8 erased shards bytes=33554432 mismatched=0 vs originals | pass |
| `64x16x2097152` | `gcd.10T.neon` | 9.189 | 2.486 | **3.696x** | 9.176 | 2.508 | **3.658x** | 16 erased shards bytes=33554432 mismatched=0 vs originals | pass |

The MPSGraph bit-matrix variants passed their checks but lost to the GCD port at every size (hot, fastest variant): `16x4x4194304` `mpsg.L1.ev` 40.5 ms (40x slower), `16x4x16777216` `mpsg.L1.ev` 160.0 ms (35x slower), `32x8x4194304` `mpsg.exL1.ev` 89.7 ms (18x slower), `64x16x2097152` `mpsg.exL0.ev` 111.8 ms (12x slower).

### `coding.hetero.fft_rs_encode.u16`: Additive-FFT RS encode over GF(2^16)

Sizes are k x m x shard bytes.

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `256x64x65536` | `gcd.10T.scalar` | 2.666 | 0.501 | **5.317x** | 2.652 | 0.524 | **5.057x** | parity bytes=4194304 mismatched=0 vs scalar FFT reference (Lagrange-sampled) | pass |
| `512x128x32768` | `gcd.10T.scalar` | 3.554 | 0.570 | **6.241x** | 3.546 | 0.983 | **3.608x** | parity bytes=4194304 mismatched=0 vs scalar FFT reference (Lagrange-sampled) | pass |
| `1024x256x16384` | `gcd.10T.scalar` | 4.486 | 0.683 | **6.566x** | 4.250 | 0.633 | **6.709x** | parity bytes=4194304 mismatched=0 vs scalar FFT reference (Lagrange-sampled) | pass |
| `2048x512x8192` | `gcd.10T.scalar` | 5.443 | 0.779 | **6.989x** | 5.430 | 0.761 | **7.135x** | parity bytes=4194304 mismatched=0 vs scalar FFT reference (Lagrange-sampled) | pass |

The MPSGraph bit-matrix variants passed their checks but lost to the GCD port at every size (hot, fastest variant): `256x64x65536` gcd.10T.scalar 2.7 ms (nanx slower), `512x128x32768` gcd.10T.scalar 3.2 ms (nanx slower), `1024x256x16384` gcd.10T.scalar 4.5 ms (nanx slower), `2048x512x8192` gcd.10T.scalar 5.4 ms (nanx slower).

### `coding.hetero.fft_rs_reconstruct.u16`: Additive-FFT RS rebuild (m shards erased)

Sizes are k x m x shard bytes.

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `256x64x65536` | `gcd.10T.scalar` | 11.786 | 1.583 | **7.446x** | 11.116 | 1.635 | **6.800x** | 64 erased shards bytes=4194304 mismatched=0 vs originals | pass |
| `512x128x32768` | `gcd.10T.scalar` | 13.733 | 1.757 | **7.814x** | 13.286 | 1.782 | **7.455x** | 128 erased shards bytes=4194304 mismatched=0 vs originals | pass |
| `1024x256x16384` | `gcd.10T.scalar` | 19.155 | 1.905 | **10.055x** | 19.475 | 1.934 | **10.068x** | 256 erased shards bytes=4194304 mismatched=0 vs originals | pass |
| `2048x512x8192` | `gcd.10T.scalar` | 21.354 | 2.037 | **10.481x** | 22.264 | 2.032 | **10.955x** | 512 erased shards bytes=4194304 mismatched=0 vs originals | pass |

The MPSGraph bit-matrix variants passed their checks but lost to the GCD port at every size (hot, fastest variant): `256x64x65536` gcd.10T.scalar 11.3 ms (nanx slower), `512x128x32768` gcd.10T.scalar 13.3 ms (nanx slower), `1024x256x16384` gcd.10T.scalar 19.0 ms (nanx slower), `2048x512x8192` gcd.10T.scalar 21.7 ms (nanx slower).

### `coding.hetero.rs_decode_errors.u8`: RS(n, k) errors decode, t byte errors per codeword

Sizes are codewords x n x k.

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `16384x255x223` | `gcd.10T.scalar` | 12.606 | 2.920 | **4.317x** | 12.611 | 2.834 | **4.450x** | 16384 words t=16 bytes mismatched=0 corrected-count mismatched=0 vs originals | pass |
| `65536x255x223` | `gcd.10T.scalar` | 50.649 | 6.679 | **7.583x** | 49.950 | 5.654 | **8.834x** | 65536 words t=16 bytes mismatched=0 corrected-count mismatched=0 vs originals | pass |
| `262144x255x223` | `gcd.10T.scalar` | 197.304 | 18.588 | **10.615x** | 198.702 | 18.545 | **10.715x** | 262144 words t=16 bytes mismatched=0 corrected-count mismatched=0 vs originals | pass |
| `65536x255x239` | `gcd.10T.scalar` | 28.217 | 3.641 | **7.751x** | 28.649 | 3.676 | **7.794x** | 65536 words t=8 bytes mismatched=0 corrected-count mismatched=0 vs originals | pass |

The MPSGraph bit-matrix variants passed their checks but lost to the GCD port at every size (hot, fastest variant): `16384x255x223` gcd.10T.scalar 12.7 ms (nanx slower), `65536x255x223` gcd.10T.scalar 50.1 ms (nanx slower), `262144x255x223` gcd.10T.scalar 194.9 ms (nanx slower), `65536x255x239` gcd.10T.scalar 27.9 ms (nanx slower).

### `coding.hetero.rlnc_solve.u8`: RLNC solve

Sizes are blocks x k x payload bytes.

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours vs Reference | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `1024x16x4096` | `gcd.10T.neon` | 2.780 | 1.669 | **1.666x** | 2.777 | 1.663 | **1.669x** | 1024 blocks bytes mismatched=0 rank mismatched=0 vs originals | pass |
| `1024x32x4096` | `gcd.10T.neon` | 11.883 | 5.125 | **2.319x** | 11.866 | 5.087 | **2.333x** | 1024 blocks bytes mismatched=0 rank mismatched=0 vs originals | pass |
| `512x32x8192` | `gcd.10T.neon` | 11.876 | 4.250 | **2.794x** | 11.767 | 5.014 | **2.347x** | 512 blocks bytes mismatched=0 rank mismatched=0 vs originals | pass |
| `256x64x4096` | `gcd.10T.neon` | 14.925 | 4.933 | **3.025x** | 14.703 | 5.334 | **2.756x** | 256 blocks bytes mismatched=0 rank mismatched=0 vs originals | pass |

## 20-Shape Random Survey (`seed=153`)

Twenty shapes drawn by `splitmix64(153)`, cycling through the six operations: Cauchy stripes with $k \in [2, 64]$, $m \in [1, 32]$ and shards of 32 KiB to 4 MiB in 128-byte steps (at most 192 MiB per stripe); FFT stripes with $k \in [8, 4096]$, $m \in [2, 2048]$ and shards of 512 B to 128 KiB; RS(n, n - 2t) batches with $n \in [48, 255]$, $t \in [1, 32]$, $2^{12}$ to $2^{17}$ codewords and up to $t$ planted byte errors each; RLNC batches with $k \in [4, 64]$, payloads of 256 B to 8 KiB and up to 96 MiB of data. Rebuilds erase a random number of random shards. Each shape runs through the CPU entry point (median of 5 calls after 2 warm-ups), a `GPU` handle (median of 5 after 3) and a fresh `HETERO` handle (median of 5 after 12 calibration calls). The split column is the GPU/CPU division HETERO settled on, in bytes per shard for stripes and in codewords or blocks for batches. CPU outputs are checked against the erased originals for rebuilds, the planted codewords for the decoder, $AX = Y$ on two full-rank blocks per RLNC shape, and a separate CPU encode for the encoders; GPU and HETERO outputs are compared byte for byte with the CPU output, including the per-item counts and ranks.

| # | Operation | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | HETERO/CPU | split (gpu/cpu items) | Mismatches (CPU vs truth, GPU vs CPU, HETERO vs CPU) | Check |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1 | Cauchy encode | `k=15 m=19 len=1269120` | 0.526 | 1.523 | 0.448 | 1.17x | 401280/867840 | `0, 0, 0` | PASS |
| 2 | Cauchy rebuild | `k=34 m=12 e=6 len=3696256` | 2.203 | 2.460 | 1.414 | 1.56x | 1703040/1993216 | `0, 0, 0` | PASS |
| 3 | FFT encode | `k=456 m=376 len=20864` | 0.619 | 1.979 | 0.561 | 1.10x | 0/20864 | `0, 0, 0` | PASS |
| 4 | FFT rebuild | `k=482 m=283 e=40 len=9088` | 0.524 | 2.415 | 0.527 | 0.99x | 0/9088 | `0, 0, 0` | PASS |
| 5 | BM decode | `RS(224,214) t=5 B=65536` | 2.304 | 1.930 | 0.907 | 2.54x | 42368/23168 | `0, 0, 0` | PASS |
| 6 | RLNC solve | `k=48 len=512 B=3744` | 11.268 | 52.357 | 10.053 | 1.12x | 672/3072 | `0, 0, 0` | PASS |
| 7 | Cauchy encode | `k=53 m=4 len=1797632` | 1.058 | 1.560 | 0.687 | 1.54x | 984832/812800 | `0, 0, 0` | PASS |
| 8 | Cauchy rebuild | `k=27 m=25 e=8 len=2724608` | 1.165 | 2.142 | 0.767 | 1.52x | 1114880/1609728 | `0, 0, 0` | PASS |
| 9 | FFT encode | `k=2289 m=703 len=67200` | 8.953 | 30.315 | 7.240 | 1.24x | 14464/52736 | `0, 0, 0` | PASS |
| 10 | FFT rebuild | `k=572 m=209 e=110 len=81664` | 4.755 | 18.991 | 4.579 | 1.04x | 18304/63360 | `0, 0, 0` | PASS |
| 11 | BM decode | `RS(215,199) t=8 B=8192` | 0.426 | 0.714 | 0.425 | 1.00x | 0/8192 | `0, 0, 0` | PASS |
| 12 | RLNC solve | `k=32 len=7040 B=222` | 2.529 | 4.633 | 2.029 | 1.25x | 64/158 | `0, 0, 0` | PASS |
| 13 | Cauchy encode | `k=45 m=6 len=2827392` | 1.384 | 2.497 | 1.190 | 1.16x | 1278592/1548800 | `0, 0, 0` | PASS |
| 14 | Cauchy rebuild | `k=40 m=30 e=9 len=1301760` | 0.784 | 1.780 | 0.638 | 1.23x | 398208/903552 | `0, 0, 0` | PASS |
| 15 | FFT encode | `k=4008 m=605 len=43520` | 9.530 | 24.149 | 6.993 | 1.36x | 11776/31744 | `0, 0, 0` | PASS |
| 16 | FFT rebuild | `k=2155 m=1713 e=668 len=33664` | 16.538 | 58.634 | 14.314 | 1.16x | 7296/26368 | `0, 0, 0` | PASS |
| 17 | BM decode | `RS(240,228) t=6 B=65536` | 2.664 | 2.063 | 1.069 | 2.49x | 41600/23936 | `0, 0, 0` | PASS |
| 18 | RLNC solve | `k=14 len=640 B=1374` | 0.372 | 1.783 | 0.373 | 1.00x | 0/1374 | `0, 0, 0` | PASS |
| 19 | Cauchy encode | `k=30 m=16 len=2682880` | 1.944 | 2.996 | 1.367 | 1.42x | 1015296/1667584 | `0, 0, 0` | PASS |
| 20 | Cauchy rebuild | `k=7 m=7 e=5 len=132736` | 0.010 | 0.108 | 0.010 | 1.01x | 0/132736 | `0, 0, 0` | PASS |

**20/20 PASS.** Geometric mean over the 20 shapes: GPU alone 0.41x the CPU, HETERO 1.29x the CPU. HETERO was never more than 1% slower than the CPU (shape 4, 0.99x, inside timing noise) and was faster than the GPU alone on every shape. On shapes 3, 4, 11, 18 and 20 it ran the whole call on the CPU (split `0/...`), because calibration found no split that beat the CPU alone.

## 30-Second Sustained Holds

Each workload runs back to back on one `HETERO` handle for 30 seconds after 16 warm-up calls, with `info = NULL`. `w0..w5` are the call rates in consecutive 5-second windows, "kept" is the last window over the first, and `p50`/`p95` are per-call wall times over the whole hold.

| Workload | Shape | Mode | Calls | `w0..w5` (calls/s) | Kept (`w5/w0`) | `p50` (ms) | `p95` (ms) | Errors |
|---|---|---|---:|---|---:|---:|---:|---:|
| Cauchy RS encode | `16x4x4194304` | HETERO | 34426 | `1173.2, 1150.8, 1101.0, 1139.2, 1165.8, 1155.2` | **98.5%** | 0.863 | 0.990 | 0 |
| Additive-FFT RS encode | `1024x256x16384` | HETERO | 45980 | `1534.4, 1524.4, 1529.8, 1527.4, 1543.6, 1536.4` | **100.1%** | 0.644 | 0.678 | 0 |
| Additive-FFT RS rebuild | `1024x256x16384, 256 erased` | HETERO | 16736 | `560.8, 558.6, 558.2, 555.8, 556.4, 557.4` | **99.4%** | 1.828 | 1.961 | 0 |
| RS(255,223) BM decode | `65536 codewords, <=16 errors` | HETERO | 5990 | `193.4, 202.0, 199.8, 200.2, 198.8, 203.8` | **105.4%** | 4.899 | 5.548 | 0 |
| RLNC generation solve | `k=32 len=4096 B=1024` | HETERO | 5666 | `199.4, 192.0, 189.8, 181.6, 185.6, 184.8` | **92.7%** | 5.309 | 5.856 | 0 |

All 108,798 calls returned `BM_OK`. The RLNC solve drifts most, losing 7% over 30 seconds; the other four stay within 7% of their first window throughout. An earlier run with a load average near 12 from other processes saw the RLNC rate fall to 19-28 calls/s for 10 seconds before it recovered; a 40-second rerun of that workload alone held 162-225 calls/s, and the run above, at load 4-9, shows no dip.

## Quick Usage

### Pure C11 CPU API

```c
#include <baremetal/coding.h>

// 10 data shards of 1 MiB, 4 parity shards, stored back to back.
enum { K = 10, M = 4 };
const uint64_t len = 1u << 20;
uint8_t *stripe = malloc((size_t)(K + M) * len);
/* fill stripe[0 .. K * len) with data */
bm_status st = bm_cpu_coding_rs_encode_u8(K, M, len, stripe, stripe + K * len,
                                          NULL);

// Lose any 4 shards, then rebuild them from the 10 that remain.
const uint32_t erased[4] = {0, 3, 7, 12};
uint8_t *rebuilt = malloc(4 * len);
st = bm_cpu_coding_rs_reconstruct_u8(K, M, len, stripe, erased, 4, rebuilt,
                                     NULL);

// Correct up to 16 byte errors in each of 4096 RS(255,223) codewords in place.
int32_t *changed = malloc(4096 * sizeof *changed);
st = bm_cpu_coding_rs_decode_errors_u8(255, 223, 4096, words, NULL, words,
                                       changed, NULL);
// changed[b] >= 0: bytes fixed in word b; -1: uncorrectable, left unchanged.
```

### Single-Command-Buffer GPU Chaining (`FFT encode -> erase -> FFT rebuild`)

```objc
#import <Metal/Metal.h>
#include <baremetal/coding.h>

id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
id<MTLCommandQueue> q = [dev newCommandQueue];
bm_gpu_coding *ctx = NULL;
bm_gpu_coding_create((__bridge void *)dev, (__bridge void *)q,
                     BM_CODING_GPU, &ctx, NULL, 0);

// 1024 data + 256 parity shards of 16 KiB over GF(2^16), in one buffer.
const uint32_t k = 1024, m = 256;
const uint64_t len = 16384;
id<MTLBuffer> stripe = [dev newBufferWithLength:(k + m) * len
                                        options:MTLResourceStorageModeShared];
id<MTLBuffer> out = [dev newBufferWithLength:m * len
                                     options:MTLResourceStorageModeShared];
/* fill the first k * len bytes of stripe with data */
uint32_t erased[256];
for (uint32_t i = 0; i < m; i++) erased[i] = 5 * i;

id<MTLCommandBuffer> cb = [q commandBuffer];
bm_gpu_coding_fft_rs_encode_u16_encode(ctx, (__bridge void *)cb, k, m, len,
                                       (__bridge void *)stripe, 0,
                                       (__bridge void *)stripe, k * len);
bm_gpu_coding_fft_rs_reconstruct_u16_encode(ctx, (__bridge void *)cb, k, m,
                                            len, (__bridge void *)stripe, 0,
                                            erased, m, (__bridge void *)out, 0);
[cb commit];
[cb waitUntilCompleted];
bm_gpu_coding_free(ctx);
```

The `_encode` calls never wait and never install completion handlers: each takes a scratch slot that the command buffer releases through an `MTLSharedEvent` signal, so any number of them can be chained or kept in flight.

## Known Limits

- **Shapes:** Cauchy RS needs $1 \le k$, $1 \le m$, $k + m \le 255$. Additive-FFT RS needs $n = \text{NextPow2}(\text{NextPow2}(m) + k) \le 65536$ and an even shard length; symbols are little-endian `uint16`. The decoder takes $1 \le k < n \le 255$ with roots $\alpha^1 .. \alpha^{n-k}$, so it reads standard narrow-sense codes but not codes built on a different first consecutive root. RLNC blocks are at most $64 \times 64$.
- **Decoding radius:** correction is bounded-distance, $2t + s \le n - k$. A word past the radius is usually reported as $-1$; a small fraction land within distance $t$ of another codeword and are decoded to it, which no bounded-distance decoder can tell apart.
- **Threads:** `params->threads` above 16 returns `BM_ERR_RANGE`; 0 uses every performance core.
- **Private buffers:** accepted by every `_encode` and by `BM_CODING_GPU` / `BM_CODING_AUTO`; rejected with `BM_ERR_ARG` under `BM_CODING_CPU` and `BM_CODING_HETERO`, which read the buffers on the CPU.
- **HETERO granularity:** a stripe splits only when its shard length is a multiple of 128 bytes, and a batch only when it holds more than one split step; anything else runs whole on one device. Calls that take under about 0.5 ms on the CPU usually stay there, because the GPU's fixed submission cost is a large share of the call.
- **Calibration:** split fractions are keyed by operation, shape, thread count and whether `info` was requested. A call with `info != NULL` waits for GPU timestamps and calibrates separately from the `info == NULL` calls of the same shape, so timed loops should pass `NULL`.
- **GPU clocks:** a GPU that only ever receives small shares stays at a low clock, and the rate HETERO measures for it can fall to about a fifth of its warm value. HETERO then settles on the CPU alone for that shape and forgoes a split that a warm GPU would win. It re-probes the GPU at an interval that doubles up to 4096 calls, so the probes cost little once the CPU keeps winning.
- **GPU scratch:** each synchronous call keeps up to 64 MiB of GPU scratch per working array and runs larger jobs in column or batch slices that reuse it.
