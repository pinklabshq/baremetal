# Whole-Machine Baremetal Cryptography, Authenticated Encryption & Post-Quantum NTT (`crypto`)

## Overview & Architecture

`crypto` implements a **100% Apple-compute-free** whole-machine cryptography, authenticated encryption, Merkle hashing, and post-quantum / homomorphic Number Theoretic Transform (NTT) engine across Apple Silicon CPU, Metal GPU, and unified-memory heterogeneous execution (`BM_CRYPTO_HETERO`) in three files:

- **Strict C11 Public Header** (`include/baremetal/crypto.h`): passes `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` with zero Objective-C or Metal header dependencies.
- **10-Core ARMv8.2 Crypto & NEON CPU Engine** (`src/cpu_crypto.c`, compiled with `-mcpu=apple-m4`, verified `0` SVE instructions outside streaming mode):
  - **AES-256-CTR & AES-256-GCM:** FIPS 197 key expansion, 8-block interleaved hardware `vaeseq_u8`/`vaesmcq_u8` CTR, and fused single-pass reflected `vmull_p64` + `veor3q_u64` 8-way Karatsuba GHASH with associative polynomial tree merging across 10 P-cores. Decryption verifies the 128-bit tag in constant time (`bm_crypto_ct_equal`) before writing a single plaintext byte.
  - **ChaCha20 & ChaCha20-Poly1305 AEAD:** 4-block transposed NEON SIMD ChaCha20 (`vrev32q_u16` for 16-bit and `vqtbl1q_u8` for 8-bit rotations) fused with 4-way Horner radix-`2^44` (wrap factor `20`) associative Poly1305 MAC over `2^130 - 5`.
  - **Batched SHA-256 & Binary Merkle Tree:** dual-interleaved ARMv8 `vsha256hq_u32`/`vsha256h2q_u32`/`vsha256su0q_u32`/`vsha256su1q_u32` message compression; complete binary Merkle trees execute L1-stack-resident subtree reductions for root-only queries and populate 0-based heap-order `(2 * n_leaves - 1) * 32`-byte arrays when `nodes_out` is provided.
  - **FIPS 203 ML-KEM Kyber & 32-Bit FHE Negacyclic NTT:** 7-layer NEON `vqrdmulhq_s16` Cooley-Tukey / Gentleman-Sande Kyber NTT (`n = 256, q = 3329`) + degree-2 `basemul`, and general 32-bit FHE negacyclic NTT (`n in {256, 512, 1024, 2048, 4096}`, any odd prime `3 <= q <= 2^31 - 1` with `2n | (q - 1)`) using division-free Shoup modular multiplication (`vqdmulhq_s32` for `q < 2^30`, `vmull_u32` for `q >= 2^30`).
- **20-Core Metal GPU & Adaptive Whole-Machine Engine** (`src/gpu_crypto.m`):
  - Three runtime-compiled `MTLMathModeSafe` shader libraries (`19` compute pipelines) with `clear_crypto_cache()` ARC cleanup on partial init failure and `pso.maxTotalThreadsPerThreadgroup` guards prior to opening any encoder.
  - **Composable `_encode` APIs (`12` functions):** zero host waits, pre-allocate all scratch slots before opening any encoder on the caller's `MTLCommandBuffer`, and recycle scratch via a per-slot `MTLSharedEvent` pool (`BmCryptoScratchPool`) with zero `[cb addCompletedHandler:...]` callbacks.
  - **Gated GPU AEAD Decryption:** `aes256_gcm_dec` and `chacha20_poly1305_dec` verify the tag into `valid_out` before launching the gated stream-cipher pass; forged tags write zero bytes to `pt_buf` (both synchronous and `_encode`).
  - **Coalesced GPU Kernels:** 128-block strided-polynomial AES-256-GCM (Shoup 8-bit `M_{H^128}[256]` + `R_tab[256]` in TG SRAM) and ChaCha20-Poly1305 (radix-`2^26` 4-way Horner + `r^512`, 2-entry power cache in `poly1305_final` and `aes256_gcm_final`); dynamic-TG-sized coalesced `packed_uint4` `sha256_batch_fast` and `merkle_leaf_sub64_fast` (64/128-leaf in-TG subtree reduction); zero-TG/zero-barrier `simd_shuffle_xor` Kyber NTT and `n = 256` 32-bit NTT; XOR-swizzled radix-4 + `simd_shuffle_xor` 32-bit NTT for `n in {512, 1024, 2048, 4096}` with zero integer division in butterflies.
  - **Whole-Machine `BM_CRYPTO_HETERO`:** strict 128-byte cache-line-disjoint partitioning (`cacheline_step_u64` + 4-subtree heap guard gap for Merkle `nodes_out`), shape-key-aware calibration (`cal_wait` with dedicated forward/inverse/decrypt tracking slots), and steady-state `MTLSharedEvent` spin-wait checking `cb.status == MTLCommandBufferStatusError`.
  - **Strict `MTLStorageModePrivate` Discipline:** every active buffer slot rejects `MTLStorageModePrivate` with `BM_ERR_ARG` under `BM_CRYPTO_CPU` and `BM_CRYPTO_HETERO`, while `BM_CRYPTO_GPU`, `BM_CRYPTO_AUTO` (routes to GPU), and all `_encode` APIs support `MTLStorageModePrivate` natively.

### Library Hygiene
- `otool -L build/libbaremetal.dylib`: links **only** `Foundation`, `Metal`, `IOKit`, `libSystem`, `CoreFoundation`, and `libobjc` (zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `Security`, or `CryptoKit`).
- `nm -u build/CMakeFiles/baremetal.dir/src/cpu_crypto.c.o build/CMakeFiles/baremetal.dir/src/gpu_crypto.m.o`: **zero** `CCCrypt*`, `CC_SHA*`, `CCHmac*`, `SecKey*`, or `CryptoKit` symbols.
- `tests/check_streaming.sh`: **0 SVE instructions outside streaming mode** across `libbaremetal.dylib`, `bm`, and `tests/test_crypto`.
- Bounded CPU scratch (`<= 32 MiB`) and immutable 16-slot NTT twiddle cache are reclaimed automatically via `__attribute__((destructor))`.

---

## Hardware Testbed

All measurements below were taken under exclusive hardware lock on:
- **Machine:** Apple M4 Pro (`Mac16,7`), macOS 27.2 (`26B123`)
- **CPU:** 10 P-cores (`128 KiB` L1d / `16 MiB` L2) + 4 E-cores, ARMv8.2 Crypto (`FEAT_AES`, `FEAT_PMULL`, `FEAT_SHA256`), `229 GB/s` CPU streaming reference
- **GPU:** 20-core Apple G16S Metal GPU, `247 GB/s` GPU streaming reference
- **Memory:** **24 GiB** LPDDR5X unified memory (`128 B` cache line, `16 KiB` page)

---

## Official KAT & Algebraic Verification

Every primitive passes 100% bit-exact verification across `CPU`, `GPU`, `HETERO`, `AUTO`, and composable `_encode` paths (`tests/test_crypto.m`):

| Standard / Vector | Scope Verified | Result |
|---|---|---|
| **FIPS 197 + NIST SP 800-38A F.5.5** | AES-256-CTR 64B official KAT + full 128-bit big-endian counter carry across 32-bit/64-bit boundaries | PASS (exact) |
| **NIST SP 800-38D Test Cases 13–16** | AES-256-GCM empty/non-empty PT & AAD + odd sizes `0..262145` + forged-tag `BM_ERR_ARG` with `0xA5` untouched PT (out-of-place & in-place) | PASS (exact) |
| **RFC 8439 §2.4.2 & §2.8.2** | ChaCha20 & ChaCha20-Poly1305 114B official KATs + odd sizes `0..262145` + forged-tag `BM_ERR_ARG` with untouched PT | PASS (exact) |
| **FIPS 180-4 SHA-256 + Merkle** | `""`, `"abc"`, 56B boundary, `1,000,000 x 'a'`, multi-buffer batches (`0..1025 B`), and complete binary Merkle trees (`1..4096` leaves, root-only & full heap `nodes_out`) | PASS (exact) |
| **FIPS 203 ML-KEM Kyber (`n=256, q=3329`)** | Exact schoolbook negacyclic polynomial multiplication `INTT(BaseMul(NTT(a), NTT(b))) == a * b mod (X^256 + 1, 3329)` including `int16_t` extremes and canonical `[0, 3328]` outputs | PASS (exact) |
| **32-Bit FHE Negacyclic NTT (`n=256..4096`)** | Exact schoolbook multiplication `INTT(PointMul(NTT(a), NTT(b))) == a * b mod (X^n + 1, q)` across all `n in {256, 512, 1024, 2048, 4096}` and primes `q in {12289, 65537, 998244353, 2013265921}` (including `q >= 2^30` and unreduced `0xFFFFFFFF` inputs) | PASS (exact) |

---

## Standalone Primitive Throughput (CPU vs GPU vs HETERO)

Measured on 64 MiB working sets (128 MiB read+write DRAM traffic for ciphers and NTTs; 9-sample medians after 5 warm calls):

| Primitive & Shape | 10-Core CPU | 20-Core Metal GPU | Whole-Machine HETERO | Best Metric |
|---|---|---|---|---|
| **AES-256-CTR** (`64 MiB`) | **241.20 GB/s** (`0.56 ms`) | 60.15 GB/s (`2.23 ms`) | 237.05 GB/s (`0.57 ms`) | **120.6 GB/s** plaintext (`105%` of 229 GB/s ref) |
| **AES-256-GCM Enc** (`64 MiB`) | **150.79 GB/s** (`0.89 ms`) | 29.86 GB/s (`4.49 ms`) | 149.71 GB/s (`0.90 ms`) | **75.4 GB/s** authenticated encryption |
| **ChaCha20** (`64 MiB`) | 36.26 GB/s (`3.70 ms`) | 75.36 GB/s (`1.78 ms`) | **152.56 GB/s** (`0.88 ms`) | **76.3 GB/s** stream (`2.02x` GPU, `4.21x` CPU) |
| **ChaCha20-Poly1305 Enc** (`64 MiB`) | 27.75 GB/s (`4.84 ms`) | **136.94 GB/s** (`0.98 ms`) | 119.61 GB/s (`1.12 ms`) | **144.6 GB/s** sustained / **161.3 GB/s** @ 256 MiB |
| **SHA-256 Batch** (`524288 x 128 B`) | 30.05 GB/s (`2.79 ms`) | 65.13 GB/s (`1.29 ms`) | **89.56 GB/s** (`0.94 ms`) | **559.8 M-SHA256/s** (`1.38x` GPU, `2.98x` CPU) |
| **Binary Merkle Tree** (`262144 x 256 B`) | 16.54 GB/s (`4.06 ms`) | 15.45 GB/s (`4.34 ms`) | **31.73 GB/s** (`2.12 ms`) | **99.2% additive** GPU+CPU combining efficiency |
| **Kyber NTT Fwd** (`131072 x 256`) | 76.52 M-NTT/s (78.4 GB/s) | 123.16 M-NTT/s (126.1 GB/s) | **188.72 M-NTT/s** (**193.2 GB/s**) | **94.5% additive** combining efficiency |
| **32-Bit NTT `n=256`** (`B=65536, q=998244353`) | 17.43 M-NTT/s (35.7 GB/s) | 58.08 M-NTT/s (118.9 GB/s) | **82.43 M-NTT/s** (**168.8 GB/s**) | **82.4 M-NTT/s** |
| **32-Bit NTT `n=512`** (`B=32768, q=998244353`) | 8.52 M-NTT/s (34.9 GB/s) | 32.11 M-NTT/s (131.5 GB/s) | **38.81 M-NTT/s** (**158.9 GB/s**) | **38.8 M-NTT/s** |
| **32-Bit NTT `n=1024`** (`B=16384, q=998244353`) | 4.11 M-NTT/s (33.7 GB/s) | 14.89 M-NTT/s (122.0 GB/s) | **17.08 M-NTT/s** (**139.9 GB/s**) | **17.1 M-NTT/s** |
| **32-Bit NTT `n=2048`** (`B=8192, q=998244353`) | 1.94 M-NTT/s (31.7 GB/s) | 7.23 M-NTT/s (118.4 GB/s) | **8.59 M-NTT/s** (**140.7 GB/s**) | **8.59 M-NTT/s** |
| **32-Bit NTT `n=4096`** (`B=4096, q=998244353`) | 0.92 M-NTT/s (30.1 GB/s) | 3.44 M-NTT/s (112.8 GB/s) | **4.16 M-NTT/s** (**136.3 GB/s**) | **4.16 M-NTT/s** |

> Note: On Apple M4 Pro, hardware `FEAT_AES` + `FEAT_PMULL` on 10 P-cores outperforms GPU T-table AES-256 (`151–241 GB/s` vs `30–60 GB/s`), so `BM_CRYPTO_AUTO` keeps AES-256-CTR/GCM on the 10-core CPU engine unless private Metal buffers require GPU execution. Conversely, ChaCha20-Poly1305, batched SHA-256, Merkle trees, and both NTT engines gain massive whole-machine acceleration by combining the 20-core G16 GPU with all 10 P-cores concurrently.

---

## Head-to-Head `bm vs` Shootouts

All 6 cases pre-allocate every input, output, `CCCryptorRef`, and scratch buffer strictly outside timing, verify 100% of output bytes/tags/digests/coefficients bit-for-bit on both sides, and pass **12/12** `--corrupt ours|base` probes (`rc = 1`). Because macOS `CommonCrypto` exposes no public C AES-GCM API, `cc.gcm.10c` / `cc.gcm.1t` use public `CCCryptorCreateWithMode(kCCModeCTR)` paired with parallel 10-core Shoup `GF(2^128)` GHASH producing bit-identical `(ciphertext, 16B tag)`.

### Hot Mode (`bm vs --reps 5`, locked)

| Case | Size | Fastest Base | Base Median (ms) | Ours Median (ms) | Speedup | Base GB/s | Ours GB/s | Check |
|---|---|---|---:|---:|---:|---:|---:|---|
| `cpu.crypto.aes256_gcm` | `1048576` (1 MiB) | `cc.gcm.10c` | 0.226 | **0.016** | **14.60x** | 9.27 | **135.3** | pass (`100%+16B`) |
| `cpu.crypto.aes256_gcm` | `16777216` (16 MiB) | `cc.gcm.10c` | 2.660 | **0.218** | **12.20x** | 12.61 | **153.9** | pass (`100%+16B`) |
| `cpu.crypto.aes256_gcm` | `67108864` (64 MiB) | `cc.gcm.10c` | 10.849 | **0.882** | **12.30x** | 12.37 | **152.2** | pass (`100%+16B`) |
| `cpu.crypto.aes256_gcm` | `268435456` (256 MiB) | `cc.gcm.10c` | 43.364 | **3.507** | **12.37x** | 12.38 | **153.1** | pass (`100%+16B`) |
| `crypto.hetero.chacha20` | `4194304` (4 MiB) | `gcd.ccpoly.10c` | 0.718 | **0.294** | **2.44x** | 11.68 | **28.51** | pass (`100%+16B`) |
| `crypto.hetero.chacha20` | `16777216` (16 MiB) | `gcd.ccpoly.10c` | 2.803 | **1.009** | **2.78x** | 11.97 | **33.26** | pass (`100%+16B`) |
| `crypto.hetero.chacha20` | `67108864` (64 MiB) | `gcd.ccpoly.10c` | 11.186 | **2.145** | **5.21x** | 12.00 | **62.57** | pass (`100%+16B`) |
| `crypto.hetero.chacha20` | `268435456` (256 MiB) | `gcd.ccpoly.10c` | 45.206 | **3.329** | **13.58x** | 11.88 | **161.3** | pass (`100%+16B`) |
| `gpu.crypto.sha256.batch` | `65536x64` | `cc.sha256.10c` | 1.276 | **0.584** | **2.19x** | 4.93 | **10.78** | pass (`100%`) |
| `gpu.crypto.sha256.batch` | `262144x256` | `cc.sha256.10c` | 6.175 | **1.608** | **3.84x** | 12.23 | **46.94** | pass (`100%`) |
| `gpu.crypto.sha256.batch` | `524288x256` | `cc.sha256.10c` | 12.405 | **3.092** | **4.01x** | 12.17 | **48.84** | pass (`100%`) |
| `gpu.crypto.sha256.batch` | `1048576x128` | `cc.sha256.10c` | 21.598 | **2.459** | **8.78x** | 7.77 | **68.22** | pass (`100%`) |
| `crypto.hetero.merkle` | `65536x256` | `cc.merkle.10c` | 3.758 | **0.856** | **4.39x** | 4.47 | **19.61** | pass (`32B_root`) |
| `crypto.hetero.merkle` | `262144x256` | `cc.merkle.10c` | 12.151 | **2.476** | **4.91x** | 5.52 | **27.11** | pass (`32B_root`) |
| `crypto.hetero.merkle` | `1048576x64` | `cc.merkle.10c` | 42.358 | **3.684** | **11.50x** | 1.58 | **18.22** | pass (`32B_root`) |
| `crypto.hetero.merkle` | `1048576x256` | `cc.merkle.10c` | 46.614 | **8.533** | **5.46x** | 5.76 | **31.46** | pass (`32B_root`) |
| `crypto.hetero.ntt.kyber` | `16384` (NTT+INTT) | `gcd.kyber.10c` | 1.194 | **0.426** | **2.80x** | 28.11 | **78.77** | pass (`100%`) |
| `crypto.hetero.ntt.kyber` | `65536` (NTT+INTT) | `gcd.kyber.10c` | 4.964 | **1.267** | **3.92x** | 27.04 | **106.0** | pass (`100%`) |
| `crypto.hetero.ntt.kyber` | `262144` (NTT+INTT) | `gcd.kyber.10c` | 19.128 | **2.894** | **6.61x** | 28.07 | **185.5** | pass (`100%`) |
| `crypto.hetero.ntt.kyber` | `1048576` (NTT+INTT) | `gcd.kyber.10c` | 74.750 | **11.275** | **6.63x** | 28.73 | **190.5** | pass (`100%`) |
| `crypto.hetero.ntt.u32` | `4096x1024` | `gcd.ntt32.10c` | 1.527 | **0.522** | **2.92x** | 21.97 | **64.24** | pass (`100%`) |
| `crypto.hetero.ntt.u32` | `16384x1024` | `gcd.ntt32.10c` | 6.049 | **1.734** | **3.49x** | 22.19 | **77.41** | pass (`100%`) |
| `crypto.hetero.ntt.u32` | `16384x4096` | `gcd.ntt32.10c` | 28.250 | **3.721** | **7.59x** | 19.00 | **144.3** | pass (`100%`) |
| `crypto.hetero.ntt.u32` | `65536x2048` | `gcd.ntt32.10c` | 52.385 | **6.262** | **8.37x** | 20.50 | **171.5** | pass (`100%`) |

### Cold Mode (`bm vs --cold --reps 3`, 100 us idle gap per call)

| Case | Size | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Cold Ours GB/s | Check |
|---|---|---:|---:|---:|---:|---|
| `cpu.crypto.aes256_gcm` | `67108864` | 10.810 | **0.898** | **12.04x** | **149.5** | pass |
| `crypto.hetero.chacha20` | `67108864` | 11.154 | **2.193** | **5.09x** | **61.21** | pass |
| `gpu.crypto.sha256.batch` | `524288x256` | 14.192 | **3.101** | **4.58x** | **48.69** | pass |
| `crypto.hetero.merkle` | `262144x256` | 13.473 | **2.582** | **5.22x** | **25.99** | pass |
| `crypto.hetero.ntt.kyber` | `262144` | 19.127 | **3.315** | **5.77x** | **162.0** | pass |
| `crypto.hetero.ntt.u32` | `16384x4096` | 27.682 | **4.235** | **6.54x** | **126.8** | pass |

---

## 20-Shape Random Survey (`seed=111`)

20 pseudo-random odd/unaligned shapes generated with `splitmix64(111)` across all 6 primitive families, random AAD lengths, odd batch counts, both NTT directions, and multiple 32-bit primes (`65537`, `998244353`, `2013265921`). Every shape passed 100% bit-for-bit parity across `CPU == GPU == HETERO == AUTO` (`20/20 PASS`):

| # | Primitive & Shape | CPU (ms) | GPU (ms) | HETERO (ms) | AUTO (ms) | AUTO GB/s | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| 01 | `aes256_gcm n=8731971 aad=9` | 0.12 | 2.88 | 0.12 | **0.12** | **149.3** | PASS |
| 02 | `chacha_poly n=33111897 aad=246` | 2.34 | 1.80 | 0.62 | **0.61** | **108.4** | PASS |
| 03 | `sha256_batch 81857x128` | 0.43 | 0.29 | 0.22 | **0.25** | **53.0** | PASS |
| 04 | `merkle_sha256 131072x128` | 1.58 | 1.24 | 0.72 | **0.70** | **23.8** | PASS |
| 05 | `ntt_kyber_fwd B=67405` | 0.87 | 0.61 | 0.42 | **0.41** | **170.4** | PASS |
| 06 | `ntt_u32_inv 3243x1024 q=998244353` | 0.70 | 0.33 | 0.27 | **0.28** | **93.4** | PASS |
| 07 | `aes256_gcm n=13121357 aad=117` | 0.19 | 3.26 | 0.18 | **0.18** | **146.8** | PASS |
| 08 | `chacha_poly n=15423191 aad=55` | 1.12 | 1.33 | 0.48 | **0.48** | **64.1** | PASS |
| 09 | `sha256_batch 65565x64` | 0.22 | 0.19 | 0.16 | **0.16** | **39.9** | PASS |
| 10 | `merkle_sha256 131072x128` | 1.59 | 1.25 | 0.72 | **0.71** | **23.5** | PASS |
| 11 | `ntt_kyber_inv B=14159` | 0.20 | 0.23 | 0.16 | **0.17** | **84.4** | PASS |
| 12 | `ntt_u32_fwd 5993x2048 q=2013265921` | 2.43 | 0.85 | 0.66 | **0.68** | **145.0** | PASS |
| 13 | `aes256_gcm n=29956401 aad=178` | 0.39 | 3.40 | 0.41 | **0.40** | **151.6** | PASS |
| 14 | `chacha_poly n=9271387 aad=58` | 0.66 | 1.29 | 0.41 | **0.41** | **44.9** | PASS |
| 15 | `sha256_batch 82497x256` | 0.70 | 0.59 | 0.38 | **0.38** | **62.8** | PASS |
| 16 | `merkle_sha256 65536x100` | 0.69 | 0.66 | 0.38 | **0.38** | **17.2** | PASS |
| 17 | `ntt_kyber_fwd B=33085` | 0.43 | 0.35 | 0.29 | **0.25** | **138.0** | PASS |
| 18 | `ntt_u32_fwd 3141x4096 q=65537` | 2.57 | 0.93 | 0.75 | **0.73** | **140.5** | PASS |
| 19 | `aes256_gcm n=22363235 aad=33` | 0.31 | 3.39 | 0.30 | **0.30** | **148.8** | PASS |
| 20 | `chacha_poly n=24577185 aad=82` | 1.73 | 0.79 | 0.58 | **0.59** | **83.9** | PASS |

---

## 30-Second Sustained Thermal Holds

Continuous back-to-back execution for 30 seconds each under hardware lock (comparing median DRAM GB/s across `0–10 s`, `10–20 s`, and `20–30 s` windows):

| Workload | Iterations (30 s) | 0–10 s Median | 10–20 s Median | 20–30 s Median | Thermal Drift |
|---|---:|---:|---:|---:|---:|
| `cpu.crypto.aes256_gcm` (`64 MiB`) | 31,938 | 155.62 GB/s | 146.91 GB/s | **142.29 GB/s** | -8.57% |
| `crypto.hetero.chacha20` (`64 MiB`) | 28,082 | 142.36 GB/s | 144.59 GB/s | **142.96 GB/s** | +0.42% |
| `crypto.hetero.ntt.u32` (`8192x2048`) | 26,300 | 130.90 GB/s | 133.24 GB/s | **134.58 GB/s** | +2.81% |

---

## Verification & Sanitizer Matrix

| Build Matrix | Compiler / Sanitizer Flags | Targets Verified | Status |
|---|---|---|---|
| **Strict C11 Header** | `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` | `include/baremetal/crypto.h` | PASS (0 warnings) |
| **Release** | `-DCMAKE_BUILD_TYPE=Release -Wall -Wextra -Werror` | Full `baremetal`, `bm`, `test_crypto`, `crypto_hw`, `sme_streaming_only`, `vs_hw`, `12/12` `--corrupt` | PASS (0 warnings) |
| **Debug** | `-DCMAKE_BUILD_TYPE=Debug -Wall -Wextra -Werror` | `test_crypto`, `crypto_hw` | PASS (0 warnings) |
| **ASan + UBSan** | `-DBM_SANITIZE=address,undefined` (`halt_on_error=1`) | `test_crypto`, `crypto_hw`, `bm vs --quick` (all 6 cases) | PASS (0 errors) |
| **TSan** | `-DBM_SANITIZE=thread` (`halt_on_error=1`) | `test_crypto` (4 CPU threads), `crypto_hw` (4 shared-handle GPU/HETERO/`_encode` callers) | PASS (0 data races) |
