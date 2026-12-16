# Whole-Machine Baremetal BN254 Montgomery Field, Pippenger MSM, ZK NTT & Poseidon2 Engine (`zk`)

## Overview & Architecture

`zk` implements a **100% Apple-compute-free and crypto-free** whole-machine Zero-Knowledge and elliptic-curve compute engine for **BN254 (`alt_bn128`)** across Apple Silicon 10-core ARM64 CPU, 20-core Metal GPU, and unified-memory heterogeneous execution (`BM_ZK_HETERO`) in three files:

- **Strict C11 Public Header** (`include/baremetal/zk.h`): passes `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` with zero Objective-C or Metal header dependencies.
- **10-Core ARM64 CPU Engine** (`src/cpu_zk.c`, verified `0` SVE instructions outside streaming mode):
  - **256-Bit BN254 Prime-Field Montgomery Arithmetic (`Fq` & `Fr`):** 4x64-bit spare-bit CIOS Montgomery multiplication using ARM64 `mul`/`umulh` + `adds`/`adcs` inline assembly and dedicated SOS squaring. Both `p < 2^254` and `r < 2^254` satisfy `2p < 2^255`, eliminating final overflow carries.
  - **`O(N)` Montgomery Batch Inversion:** L1D-resident (`1024`-element / `32 KiB`) prefix-product tiles across 10 P-cores with exact zero preservation (`inv(0) = 0`) and in-place support.
  - **Batched & Large-Scale BN254 `Fr` Cyclic NTT / INTT (`N <= 2^20`):** natural-order Cooley-Tukey forward and Gentleman-Sande inverse transforms using primitive `2^28`-th root `omega_28 = 5^((r - 1) / 2^28) mod r`, decomposing `N > 4096` via Four-Step Bailey factorization (`N = N1 * N2`) with cached Montgomery twiddles.
  - **10-Core Signed-Window Batch-Affine Pippenger `G1` MSM:** signed `c`-bit windows (`[-2^(c-1), 2^(c-1)]`) halve bucket count to `2^(c-1)`. Full windows accumulate affine points via `256`-wide batched Montgomery affine additions (reducing `12M` mixed-XYZZ cost to `6M` amortized per point); narrow top windows (`<= 256` active buckets) accumulate directly in L1-resident XYZZ buckets to avoid small-batch inversion collisions, followed by `O(2^(c-1))` running-sum reduction and Horner window fold.
  - **Poseidon2 (`t = 3, d = 5`) & Binary ZK Merkle Trees:** 8 external + 56 internal steps over BN254 `Fr` with 80-bit Grain-LFSR constants, `M_E = J_3 + I`, `M_I = J_3 + diag(1, 1, 2)`, and subtree-parallel Merkle construction (root-only and 0-based heap `nodes_out`).
  - **Bounded Scratch:** global CPU scratch is capped at `<= 32 MiB` and reclaimed automatically via `__attribute__((destructor))`.
- **20-Core Metal GPU & Adaptive Whole-Machine Engine** (`src/gpu_zk.m`):
  - Three runtime-compiled MSL 3.2 `MTLMathModeSafe` shader libraries (`22` compute pipelines) with `clear_zk_cache()` ARC cleanup on partial init failure and `pso.maxTotalThreadsPerThreadgroup` guards (`BM_ERR_UNSUPPORTED`) prior to opening any encoder.
  - **64-Bit Native AGX Carry Chains:** 8x32-bit spare-bit CIOS Montgomery arithmetic uses 64-bit `ulong` multiply-accumulate (`imad` + `iadd`) without branch/compare carry diamonds.
  - **Composable `_encode` APIs (`6` functions):** zero host waits, validate bounds and pre-allocate all scratch slots before opening any encoder on the caller's `MTLCommandBuffer`, and recycle scratch via a per-slot `MTLSharedEvent` pool (`BmZkScratchPool`) with zero `[cb addCompletedHandler:...]` callbacks.
  - **GPU Pippenger `G1` MSM:** signed-window key/value generation -> acyclic 1- or 2-pass `simd_ballot` batched LSD radix sort -> skew-proof fixed-chunk (`32`-point) segmented bucket sum -> recursive `32x`-shrinking carry merge (handles even 100% identical scalars) -> parallel `log2(G)`-step binary-tree weighted running-sum reduction -> host-side `~12 us` ARM64 Horner fold (or GPU `zk_msm_window_fold` for private-buffer `_encode`).
  - **GPU Poseidon2 & Merkle:** `constant uint *` broadcast-cached Grain-LFSR constants (`2.5 KiB`), full-wave `100%`-SIMD level passes for high-parallelism layers, and fused 32-thread `1 KiB` TG-SRAM `sub64` cap reduction.
  - **Whole-Machine `BM_ZK_HETERO`:** strict `128 B` cache-line-disjoint partitioning (`cacheline_step_u64` + aligned `max_gpu` clamps), Two-CB host-assisted top inversion for `fr_inv_batch`, Two-CB Four-Step Bailey decomposition for single large `fr_ntt`, zero-shared-output point-range partitioning (`R_gpu + R_cpu`) for `bn254_msm`, a **4-subtree heap guard gap (`gap_end = g_sub + 4`)** for Merkle `nodes_out`, shape-key-aware `cal_wait` calibration (`tr->key != key || tr->calls < 4`), and steady-state `MTLSharedEvent` spin waits checking `cb.status == MTLCommandBufferStatusError`.
  - **Strict `MTLStorageModePrivate` Discipline:** every active buffer slot rejects `MTLStorageModePrivate` with `BM_ERR_ARG` under `BM_ZK_CPU` and `BM_ZK_HETERO`, while `BM_ZK_GPU`, `BM_ZK_AUTO` (routes to GPU), and all `_encode` APIs execute natively on private buffers.

### Library Hygiene
- `otool -L build/libbaremetal.dylib`: links **only** `Foundation`, `Metal`, `IOKit`, `libSystem`, `CoreFoundation`, and `libobjc` (zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `Security`, or `CryptoKit`).
- `nm -u cpu_zk.c.o gpu_zk.m.o`: **zero** `CCCrypt*`, `CC_SHA*`, `vDSP*`, `vForce*`, `cblas*`, `MPS*`, `BNNS*`, `Sec*`, or `CryptoKit` symbols.
- `tests/check_streaming.sh`: **0 SVE instructions outside streaming mode** across `libbaremetal.dylib`, `bm`, and `tests/test_zk`.

---

## Hardware Testbed

All measurements below were collected under exclusive hardware lock on:
- **Machine:** Apple M4 Pro (`Mac16,7`), macOS 27.2 (`26B123`)
- **CPU:** 10 P-cores + 4 E-cores, ARM64 single-cycle `mul`/`umulh` + `adds`/`adcs`, `229 GB/s` CPU streaming reference
- **GPU:** 20-core Apple G16S Metal GPU, `247 GB/s` GPU streaming reference
- **Memory:** **24 GiB** LPDDR5X unified memory (`128 B` cache line, `16 KiB` page)

---

## Algebraic Proofs & Exactness Verification

Every primitive passes 100% bit-exact verification across `CPU`, `GPU`, `HETERO`, `AUTO`, and single-CB `_encode` chains (`tests/test_zk.m`):

| Domain / Identity | Scope Verified | Result |
|---|---|---|
| **BN254 `Fq` & `Fr` Field Axioms** | Canonical modulus boundaries `{0, 1, 2, p-2, p-1, R}`, add/sub/neg/CIOS mul vs independent bit-by-bit reference, associativity, distributivity, Montgomery conversion identity | PASS (exact) |
| **Fermat vs Batch Inversion** | `bm_zk_fr_inv_mont(a) == a^(r-2) mod r`, `a * inv(a) == R mod r`, `inv(0) == 0`, out-of-place & in-place across odd sizes `1..131073` | PASS (exact) |
| **Cyclic `Fr` NTT / INTT** | Exact schoolbook polynomial multiplication `INTT(PointMul(NTT(a), NTT(b))) == a * b mod (X^N - 1, r)` + Four-Step Bailey parity up to `N = 65536` and `1048576` | PASS (exact) |
| **BN254 `G1` & Pippenger MSM** | Curve equation `y^2 == x^3 + 3` (`(0, 0)` uniquely represents `O` since `-3` is a cubic non-residue mod `p`), generator `G = (1, 2)` order `r * G == O`, independent double-and-add parity across zero scalars, `1`, `r - 1`, duplicate points, `O`, `P + (-P)` cancellation, and `5000` identical `s_i = 1, P_i = G` carry-merge stress | PASS (exact) |
| **Poseidon2 (`t=3, d=5`) & Merkle** | Independent 80-bit Grain-LFSR constant derivation (`8` ext + `56` int steps), algebraic S-box `x^5`, linear layers `M_E`/`M_I`, complete binary Merkle trees (`1..4096` leaves), root-only & full-heap `nodes_out` including 4-subtree `gap_end = g_sub + 4` across `0.01`/`0.99`/adaptive splits | PASS (exact) |
| **Single-CB `_encode` Canaries & Private Matrix** | All 6 `_encode` APIs chained in 1 `MTLCommandBuffer` at unaligned-16 (4B-aligned) offsets with `0xA5` guard canaries at `off + documented_bytes`, plus every-slot `MTLStorageModePrivate` matrix across `CPU`/`HETERO` (`BM_ERR_ARG`) and `GPU`/`AUTO`/`_encode` (`BM_OK`) | PASS (exact) |
| **Sanitizers & Concurrency** | Debug, ASan+UBSan (`halt_on_error=1`), and TSan (`halt_on_error=1`) across 4-thread CPU stress + 4-caller GPU/HETERO stress (`0` warnings, `0` UB, `0` races) | PASS (clean) |

---

## Standalone Primitive Scaling (10-Core CPU vs 20-Core GPU vs Whole-Machine HETERO)

Medians across 5–7 timed calls after warmup, verified 100% bit-exact at every point:

### 1. Batched BN254 `Fr` Montgomery Multiplication (`fr_mul`)

| `N` | 10-Core CPU (ms) | 20-Core GPU (ms) | HETERO (ms) | HETERO M-mul/s | HETERO GB/s | HET vs CPU | HET vs GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `65,536` | **0.080** | 0.207 | 0.171 | 383.7 | 36.8 | 0.47x | 1.21x |
| `262,144` | **0.218** | 0.478 | 0.246 | 1,066.9 | 102.4 | 0.89x | 1.95x |
| `1,048,576` | 0.847 | 1.219 | **0.464** | **2,258.0** | **216.8** | **1.82x** | **2.63x** |
| `4,194,304` | 3.334 | 2.807 | **1.663** | **2,521.6** | **242.1** | **2.00x** | **1.69x** |
| `8,388,608` | 6.693 | 3.494 | **3.357** | **2,499.0** | **239.9** | **1.99x** | **1.04x** |

### 2. Batched BN254 `Fr` Montgomery Inversion (`fr_inv_batch`)

| `N` | 10-Core CPU (ms) | 20-Core GPU (ms) | HETERO (ms) | HETERO M-inv/s | HETERO GB/s | HET vs CPU | HET vs GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `16,384` | **0.064** | 0.256 | **0.064** | 254.3 | 16.3 | 1.00x | 3.97x |
| `65,536` | **0.250** | 0.328 | 0.253 | 258.8 | 16.6 | 0.99x | 1.30x |
| `262,144` | 0.987 | 0.565 | **0.484** | **541.3** | **34.6** | **2.04x** | **1.17x** |
| `1,048,576` | 3.948 | 1.361 | **1.325** | **791.5** | **50.7** | **2.98x** | **1.03x** |
| `4,194,304` | 15.738 | **4.127** | 4.148 | **1,011.2** | **64.7** | **3.79x** | 0.99x |

### 3. BN254 `Fr` Cyclic NTT (`fr_ntt`, Forward)

| Shape (`B x N`) | 10-Core CPU (ms) | 20-Core GPU (ms) | HETERO (ms) | HETERO M-elem/s | HETERO GB/s | HET vs CPU | HET vs GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1 x 16,384` | **0.167** | 0.406 | 0.182 | 90.0 | 5.76 | 0.92x | 2.23x |
| `1 x 65,536` | 0.716 | 1.104 | **0.616** | **106.4** | **6.81** | **1.16x** | **1.79x** |
| `1 x 262,144` | 3.224 | 1.843 | **1.249** | **209.9** | **13.43** | **2.58x** | **1.48x** |
| `1 x 1,048,576` | 14.267 | 4.731 | **3.847** | **272.5** | **17.44** | **3.71x** | **1.23x** |
| `256 x 256` | 0.278 | **0.168** | 0.170 | 385.3 | 24.66 | 1.63x | 0.98x |
| `256 x 1,024` | 1.425 | 0.497 | **0.438** | **599.2** | **38.35** | **3.26x** | **1.14x** |
| `64 x 4,096` | 2.233 | 1.622 | **0.994** | **263.6** | **16.87** | **2.25x** | **1.63x** |

### 4. BN254 `G1` Signed-Window Pippenger MSM (`bn254_msm`)

| `N` Points | 10-Core CPU (ms) | 20-Core GPU (ms) | HETERO (ms) | HETERO M-pts/s | HETERO GB/s | HET vs CPU | HET vs GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `4,096` | 1.905 | 4.524 | **1.900** | **2.16** | 0.207 | **1.00x** | **2.38x** |
| `16,384` | 4.862 | 6.885 | **4.461** | **3.67** | 0.353 | **1.09x** | **1.54x** |
| `65,536` | 16.378 | 14.128 | **9.883** | **6.63** | 0.637 | **1.66x** | **1.43x** |
| `262,144` | 59.472 | 29.540 | **23.232** | **11.28** | 1.083 | **2.56x** | **1.27x** |
| `1,048,576` | 227.545 | 81.568 | **70.183** | **14.94** | **1.434** | **3.24x** | **1.16x** |

### 5. BN254 `Fr` Poseidon2 Batched Hashing (`poseidon2_batch`)

| Batch | 10-Core CPU (ms) | 20-Core GPU (ms) | HETERO (ms) | HETERO M-hash/s | HETERO GB/s | HET vs CPU | HET vs GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `16,384` | 6.475 | 1.524 | **1.296** | **12.64** | 1.213 | **5.00x** | **1.18x** |
| `65,536` | 25.921 | 4.983 | **4.708** | **13.92** | 1.336 | **5.51x** | **1.06x** |
| `262,144` | 103.661 | 18.545 | **17.455** | **15.02** | 1.442 | **5.94x** | **1.06x** |
| `1,048,576` | 414.947 | 73.171 | **68.621** | **15.28** | **1.467** | **6.05x** | **1.07x** |

### 6. BN254 `Fr` Poseidon2 Binary Merkle Tree (`poseidon2_merkle`)

| `N` Leaves | 10-Core CPU (ms) | 20-Core GPU (ms) | HETERO (ms) | HETERO M-hash/s | HETERO GB/s | HET vs CPU | HET vs GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `16,384` | 6.796 | 7.966 | **4.718** | **3.47** | 0.111 | **1.44x** | **1.69x** |
| `65,536` | 27.584 | 11.808 | **7.298** | **8.98** | 0.287 | **3.78x** | **1.62x** |
| `262,144` | 108.510 | 25.950 | **22.183** | **11.82** | 0.378 | **4.89x** | **1.17x** |
| `1,048,576` | 433.166 | **80.720** | 82.122 | **12.77** | **0.409** | **5.27x** | 0.98x |

---

## Head-to-Head `bm vs` Shootouts (Hot & Cold)

All 6 cases race strong zero-malloc 1T and 10-core GCD reference implementations (including 10-core GCD signed-window Pippenger for MSM), pre-allocate every buffer and scratch array outside timing, verify **100%** of output elements / `G1` affine points / Merkle roots bit-for-bit on both sides (`check=pass`), and pass **12/12** `--corrupt ours|base` probes (`rc = 1`).

Command: `bm vs zk.hetero.fr_mul zk.hetero.fr_inv zk.hetero.ntt.bn254 gpu.zk.msm.bn254 zk.hetero.msm.bn254 zk.hetero.poseidon2.merkle --cold --reps 5`

| Case | Size | Fastest Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours GB/s | Check |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `zk.hetero.fr_mul` | `262144` | `gcd.fr_mul.10c` | 0.347 | **0.198** | **1.76x** | 0.318 | **0.255** | **1.25x** | 127.4 | pass |
| `zk.hetero.fr_mul` | `1048576` | `gcd.fr_mul.10c` | 1.334 | **0.624** | **2.14x** | 1.208 | **0.659** | **1.83x** | 161.3 | pass |
| `zk.hetero.fr_mul` | `4194304` | `gcd.fr_mul.10c` | 5.305 | **2.274** | **2.33x** | 4.751 | **2.386** | **1.99x** | 177.1 | pass |
| `zk.hetero.fr_mul` | `8388608` | `gcd.fr_mul.10c` | 9.580 | **3.715** | **2.58x** | 10.062 | **3.865** | **2.60x** | **216.8** | pass |
| `zk.hetero.fr_inv` | `65536` | `gcd.fr_inv.10c` | 0.329 | **0.249** | **1.32x** | 0.328 | **0.268** | **1.23x** | 16.8 | pass |
| `zk.hetero.fr_inv` | `262144` | `gcd.fr_inv.10c` | 1.216 | **0.789** | **1.54x** | 1.205 | **0.834** | **1.44x** | 21.3 | pass |
| `zk.hetero.fr_inv` | `1048576` | `gcd.fr_inv.10c` | 4.795 | **2.657** | **1.80x** | 4.747 | **2.698** | **1.76x** | 25.3 | pass |
| `zk.hetero.fr_inv` | `4194304` | `gcd.fr_inv.10c` | 19.057 | **6.624** | **2.88x** | 19.557 | **6.261** | **3.12x** | **40.5** | pass |
| `zk.hetero.ntt.bn254` | `16384` | `gcd.ntt.10c` | 1.004 | **0.157** | **6.40x** | 0.926 | **0.180** | **5.14x** | 6.69 | pass |
| `zk.hetero.ntt.bn254` | `65536` | `gcd.ntt.10c` | 1.239 | **0.627** | **1.97x** | 1.268 | **0.634** | **2.00x** | 6.69 | pass |
| `zk.hetero.ntt.bn254` | `262144` | `gcd.ntt.10c` | 5.384 | **1.920** | **2.80x** | 5.423 | **2.018** | **2.69x** | 8.74 | pass |
| `zk.hetero.ntt.bn254` | `1048576` | `gcd.ntt.10c` | 27.367 | **4.462** | **6.13x** | 28.673 | **5.832** | **4.92x** | **15.04** | pass |
| `gpu.zk.msm.bn254` | `16384` | `gcd.pipp.10c` | **6.778** | 6.887 | 0.98x | **6.757** | 6.873 | 0.98x | 0.228 | pass |
| `gpu.zk.msm.bn254` | `65536` | `gcd.pipp.10c` | 23.842 | **14.197** | **1.68x** | 23.856 | **14.080** | **1.69x** | 0.443 | pass |
| `gpu.zk.msm.bn254` | `262144` | `gcd.pipp.10c` | 96.809 | **29.461** | **3.29x** | 97.200 | **29.489** | **3.30x** | 0.854 | pass |
| `gpu.zk.msm.bn254` | `1048576` | `gcd.pipp.10c` | 384.564 | **81.427** | **4.72x** | 385.815 | **78.750** | **4.90x** | **1.236** | pass |
| `zk.hetero.msm.bn254` | `16384` | `gcd.pipp.10c` | 6.740 | **4.688** | **1.44x** | 7.027 | **4.730** | **1.49x** | 0.336 | pass |
| `zk.hetero.msm.bn254` | `65536` | `gcd.pipp.10c` | 23.857 | **10.836** | **2.20x** | 23.854 | **10.920** | **2.18x** | 0.581 | pass |
| `zk.hetero.msm.bn254` | `262144` | `gcd.pipp.10c` | 99.642 | **24.461** | **4.07x** | 99.193 | **24.827** | **4.00x** | 1.029 | pass |
| `zk.hetero.msm.bn254` | `1048576` | `gcd.pipp.10c` | 385.369 | **70.535** | **5.46x** | 388.601 | **72.937** | **5.33x** | **1.427** | pass |
| `zk.hetero.poseidon2.merkle` | `16384` | `gcd.p2merkle.10c` | 7.906 | **5.312** | **1.49x** | 7.907 | **5.355** | **1.48x** | 0.099 | pass |
| `zk.hetero.poseidon2.merkle` | `65536` | `gcd.p2merkle.10c` | 30.797 | **7.379** | **4.17x** | 30.810 | **8.401** | **3.67x** | 0.284 | pass |
| `zk.hetero.poseidon2.merkle` | `262144` | `gcd.p2merkle.10c` | 125.249 | **25.535** | **4.90x** | 118.447 | **23.208** | **5.10x** | 0.329 | pass |
| `zk.hetero.poseidon2.merkle` | `1048576` | `gcd.p2merkle.10c` | 483.194 | **77.922** | **6.20x** | 472.043 | **86.029** | **5.49x** | **0.431** | pass |

> Note on `gpu.zk.msm.bn254` at `N = 16,384`: standalone GPU radix-sorted Pippenger (`6.89 ms`) crosses over 10-core GCD Pippenger (`6.78 ms`) near `N = 16K`, while whole-machine `zk.hetero.msm.bn254` already leads by **1.44x** (`4.69 ms`) at `16K` and reaches **5.46x** (`70.5 ms`, **14.87 M-pts/s**) at `1,048,576`.

---

## 20-Shape Random Survey (`seed=114`, `splitmix64`)

All 20 deterministic shapes across all 6 families (including odd lengths, zero-injected inversions, inverse NTTs, and full-heap Merkle trees) passed **20/20** `CPU == GPU == HETERO == AUTO` bit-exact verification:

| # | Family | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | AUTO (ms) | Parity |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | `fr_mul` | `N=643633` | 0.650 | 0.365 | 0.552 | 0.281 | EXACT |
| 2 | `fr_inv_batch` | `N=560035` | 2.216 | 1.010 | 1.026 | 0.999 | EXACT |
| 3 | `fr_ntt_inv` | `45x1024` | 0.395 | 0.202 | 0.229 | 0.179 | EXACT |
| 4 | `bn254_msm` | `N=121115` | 30.537 | 17.804 | 14.080 | 14.489 | EXACT |
| 5 | `poseidon2_batch` | `B=121599` | 48.122 | 8.770 | 7.778 | 7.756 | EXACT |
| 6 | `p2_merkle_root` | `L=65536` | 27.590 | 11.833 | 7.371 | 6.825 | EXACT |
| 7 | `fr_mul` | `N=444119` | 0.472 | 0.284 | 0.242 | 0.200 | EXACT |
| 8 | `fr_inv_batch` | `N=210757` | 0.918 | 0.622 | 0.603 | 0.604 | EXACT |
| 9 | `fr_ntt_inv` | `29x512` | 0.164 | 0.121 | 0.124 | 0.124 | EXACT |
| 10 | `bn254_msm` | `N=122563` | 31.080 | 17.940 | 14.175 | 14.505 | EXACT |
| 11 | `poseidon2_batch` | `B=38711` | 15.395 | 3.092 | 2.621 | 2.638 | EXACT |
| 12 | `p2_merkle_heap` | `L=65536` | 26.749 | 11.827 | 8.074 | 8.650 | EXACT |
| 13 | `fr_mul` | `N=1812659` | 1.548 | 2.487 | 1.063 | 1.087 | EXACT |
| 14 | `fr_inv_batch` | `N=97315` | 0.377 | 0.875 | 0.619 | 0.597 | EXACT |
| 15 | `fr_ntt_inv` | `29x1024` | 0.299 | 0.456 | 0.322 | 0.331 | EXACT |
| 16 | `bn254_msm` | `N=80057` | 22.180 | 14.545 | 12.122 | 12.350 | EXACT |
| 17 | `poseidon2_batch` | `B=113799` | 45.040 | 8.311 | 7.309 | 7.250 | EXACT |
| 18 | `p2_merkle_root` | `L=16384` | 6.823 | 8.035 | 4.698 | 4.710 | EXACT |
| 19 | `fr_mul` | `N=1149371` | 1.042 | 0.571 | 0.685 | 0.622 | EXACT |
| 20 | `fr_inv_batch` | `N=345451` | 1.427 | 0.827 | 0.682 | 0.672 | EXACT |

---

## 30-Second Sustained Thermal Holds (`BM_ZK_HETERO`)

Four continuous 30-second back-to-back whole-machine holds comparing early (`0–5 s`) vs late (`25–30 s`) sustained throughput with bit-exact output check at completion:

| Workload | Calls | Min (ms) | Median (ms) | Max (ms) | Early (`0–5 s`) | Late (`25–30 s`) | Drift | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fr_mul` (`4,194,304`) | 17,300 | 1.636 | 1.719 | 3.305 | 233.1 GB/s | 229.1 GB/s | -1.74% | PASS |
| `fr_ntt` (`1 x 262,144`) | 20,934 | 0.869 | 1.502 | 2.650 | 217.7 M-elem/s | 170.6 M-elem/s | -21.66% | PASS |
| `bn254_msm` (`262,144`) | 1,285 | 23.171 | 23.285 | 27.726 | 11.08 M-pts/s | 11.28 M-pts/s | +1.79% | PASS |
| `poseidon2_merkle` (`262,144`) | 1,408 | 21.043 | 21.240 | 27.146 | 12.32 M-hash/s | 12.25 M-hash/s | -0.59% | PASS |
