# Baremetal Computer Algebra & Fast Polynomial Engine (`poly`)

A whole-machine computer algebra and fast polynomial engine for Apple Silicon covering batched and giant 64-bit Harvey/Montgomery Number Theoretic Transform (NTT) polynomial multiplication, Newton power-series inversion, single-command-buffer Sieveking-Kung Euclidean division and remainder, subproduct-tree Bostan-Lecerf-Schost (BLS) fast multipoint evaluation, single-command-buffer $O(N \log^2 N)$ fast Lagrange interpolation, batched extended polynomial GCD and Half-GCD with exact Bézout cofactors, and overflow-free parallel Aberth-Ehrlich complex polynomial root-finding. It executes on the 10-core normal-mode ARM64 CPU (`src/cpu_poly.c`), the Metal GPU (`src/gpu_poly.m`, MSL compiled at runtime with `MTLMathModeSafe`), and both processors simultaneously across unified memory (`BM_POLY_HETERO`). `libbaremetal.dylib` links no Apple compute framework: `nm -u` finds zero `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `vForce`, `vImage`, `BNNS`, `MPS`, `MPSGraph`, or `CoreML` symbols, and `otool -L` lists only `Foundation`, `Metal`, `IOKit`, `libSystem`, `CoreFoundation`, and `libobjc`.

Every finite-field operation over $\mathbb{F}_p[x]$ produces bit-exact (`memcmp == 0`) agreement across 1-thread CPU, 10-thread CPU, Metal GPU, `BM_POLY_AUTO`, and `BM_POLY_HETERO` for any validated 30-to-60-bit NTT-friendly prime $p = k \cdot 2^s + 1$. The complex root-finder normalizes coefficients by exact powers of two (`frexp`/`ldexp`), evaluates $P(z)/P'(z)$ via reversed reciprocal Horner in $u = 1/z$ whenever $|z| > 1$, polishes ill-conditioned or multiple roots in 48-bit double-float on GPU and `double` on CPU, and sorts every output root set canonically by `(re, im)` with `-0.0f` normalized to `+0.0f`.

## Hardware & Measurement Baseline

All measurements below were collected on:
- **Machine:** Apple M4 Pro (`Mac16,7`), 10 P-cores + 4 E-cores, 20-core Metal GPU, 24 GiB LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references)
- **Software:** macOS (`26B123`), AppleClang 21.0.0 (`21000401`), CMake 4.0.3, Command Line Tools only (MSL compiled at runtime with `MTLMathModeSafe`)
- **Build:** Release (`-O3`, `-Wall -Wextra -Werror`, zero warnings), `info = NULL` inside every timed loop, zero `addCompletedHandler` callbacks, per-slot `MTLSharedEvent` scratch recycling

## Architecture Overview

| Pillar | Public API | CPU Engine (`src/cpu_poly.c`) | GPU Engine (`src/gpu_poly.m`) | `BM_POLY_HETERO` |
|---|---|---|---|---|
| **1A. 64-bit NTT mul** | `bm_{cpu,gpu}_poly_mul_mod_u64` (+ `_encode`) | Deterministic Miller-Rabin prime validation & primitive-root search (`bm_poly_context_create`), radix-2/4 cache-blocked Harvey/Shoup lazy NTT (`< 4p` invariant) + Barrett/Montgomery pointwise product across 10 P-cores up to $N = 2^{22}$ | 1-pass TG-SRAM fused convolution ($N \le 2048$); 2-pass and 3-pass twisted cyclic NTT with fused leaf forward-NTT + Montgomery multiply + inverse-NTT ($4096 \le N \le 2^{22}$) | 128-byte-disjoint batch split when aligned and faster than GPU-alone |
| **1B. Newton power-series inv** | `bm_{cpu,gpu}_poly_inv_mod_u64` (+ `_encode`) | Exact base case + Newton doubling $g_{2m} = g_m - x^m \cdot ((a \cdot g_m)_{\text{hi}} \cdot g_m \bmod x^m)$ with $A(0) \equiv 0 \implies \text{BM\_ERR\_RANGE}$ | Single-TG Newton base up to $n = 1024$ (`poly_inv_up_to_1024_k`) followed by single-CB multi-pass NTT doubling up to $n = 524{,}288$ | 128-byte-disjoint batch split |
| **2. Euclidean DivRem** | `bm_{cpu,gpu}_poly_divrem_mod_u64` (+ `_encode`) | Leading-zero trim, schoolbook fallback for small divisors, and Sieveking-Kung Newton reciprocal $\operatorname{rev}(B)^{-1} \pmod{x^{\deg A - \deg B + 1}}$ | Entire degree detection, reversal, Newton inversion, quotient extraction, and $R = A - QB$ subtraction encoded in one `MTLCommandBuffer` (including `MTLStorageModePrivate` inputs) | 128-byte-disjoint dual-output (`Q`, `R`) batch split; single giant calls run on GPU |
| **3. Fast multipoint eval** | `bm_{cpu,gpu}_poly_eval_mod_u64` (+ `_encode`) | Bottom-up degree-32 leaf subproduct tree $T_{\ell,j}(x) = \prod (x - x_k)$ + Bostan-Lecerf-Schost (BLS) transposed middle-product top-down tree, parallelizing giant top tree levels across all 10 P-cores without nested pool calls | Direct Horner kernel for $M \le 32$ or $N \le 32$; single-CB parallel subproduct tree + root reduction (`len_p > M`) + BLS middle-product descent + 32-point non-recursive leaf evaluator | 128-byte-disjoint batch split with automatic GPU-alone fallback when minimum aligned CPU slice exceeds GPU wall time |
| **4. Fast Lagrange interp** | `bm_{cpu,gpu}_poly_interp_mod_u64` (+ `_encode`) | Subproduct tree + formal derivative $M'(x)$ evaluation + Montgomery batch inversion (`M'(x_i) == 0` $\implies$ `BM_ERR_RANGE`) + bottom-up $R_{\text{par}} = R_L M_R + R_R M_L$ reusing cached tree NTTs | Single-CB direct Lagrange for $N \le 32$; full subproduct tree + BLS $M'(x_i)$ + 32-point block Montgomery batch inversion + duplicate-node status flag + bottom-up NTT combine up to $N = 262{,}144$ | 128-byte-disjoint batch split |
| **5. Extended GCD & Half-GCD** | `bm_{cpu,gpu}_poly_gcd_mod_u64` (+ `_encode`) | Montgomery division-free Euclid for $L \le 128$ and recursive Half-GCD divide-and-conquer ($O(N \log^2 N)$) for high-degree pairs, returning monic $G$ and optional exact Bézout $U, V$ | Three-tier single-CB Montgomery division-free extended Euclid: simdgroup-32 packed (`L <= 256`, `threadExecutionWidth == 32`), TG-SRAM (`L <= 1024`), and device-scratch (`L > 1024`) | 128-byte-disjoint multi-output (`G`, `U`, `V`) batch split across GPU + 10-core CPU |
| **6. Aberth-Ehrlich roots** | `bm_{cpu,gpu}_poly_roots_f32` (+ `_encode`) | Power-of-two coefficient scaling, exact zero-root deflation, Bini upper convex hull starting circles, `double`-precision reciprocal-Horner ($|z| > 1$ in $u = 1/z$) Gauss-Seidel Aberth iteration, canonical `(re, im)` sort | Simdgroup-32 register-shuffle kernel (`deg <= 32`, 4 polys/TG, `simd_shuffle` repulsion + `simd_shuffle_xor` bitonic sort) and TG-SRAM kernel (`deg <= 512`), `float32` FMA Horner with automatic 48-bit double-float polishing (`it >= 16`) | 128-byte-disjoint batch split |

### Key Implementation Details

- **Overflow-free 60-bit modular arithmetic.** Context creation (`bm_poly_context_create`) validates primality via deterministic 64-bit Miller-Rabin (`7` bases exact for all $n < 2^{64}$), verifies $p \in [17, 2^{60})$ and $2^s \ge N_{\max}$, finds the smallest primitive root $g$, and precomputes Barrett (`mu = floor(2^{s+63}/p)`), Montgomery (`p_inv = -p^{-1} mod 2^{64}`, `r2`), and Shoup twiddle tables (`w_shoup = floor(w \cdot 2^{64}/p)`). On GPU, `mul_mont` uses `mulhi` with $< 2p$ lazy output bounds, `mul_shoup_lazy` holds $< 2p$ for inputs $< 4p$, and every final coefficient reduces strictly into $[0, p-1]$.
- **Zero-wait composable single-CB `_encode` atomicity.** Every `bm_gpu_poly_*_encode` call validates all arguments, checks foreign command buffers (`cb.device != ctx->dev`), enforces `UINT32_MAX` per-buffer and `4 GiB` total scratch caps, ensures the LRU prime-context buffer cache (`16` entries, mutex-protected), and borrows/reserves its `MTLSharedEvent`-gated scratch slot *before* calling `[cb computeCommandEncoder]`. Any error leaves the caller's `MTLCommandBuffer` untouched. No `addCompletedHandler` callback is installed anywhere; temporary CPU work buffers are freed before each call returns (zero persistent per-thread state), and device PSO/context caches clean up via `__attribute__((destructor))`.
- **Whole-machine 128-byte-disjoint `BM_POLY_HETERO`.** `align_hetero_split_multi` computes the exact split index $g \in [1, B - 1]$ whose byte offsets are simultaneously 128-byte aligned across up to three output buffers (`G`, `U`, `V`), eliminating false sharing between the 20-core GPU and 10 P-cores. Shape-keyed EMA calibration tracks GPU and CPU rates plus launch overhead, falls back to CPU-only or GPU-only when splitting cannot beat the faster single device, ticks the 64-call recalibration window even on single-device fallback and `info == NULL` steady calls, and always honors explicit `bm_gpu_poly_set_split` overrides.
- **Status priority.** First match wins: `BM_ERR_ARG` (NULL handle/pointer, unknown flags, foreign command buffer, `MTLStorageModePrivate` under `BM_POLY_CPU`/`BM_POLY_HETERO`, short/misaligned/wraparound buffer range, input/output overlap), `BM_ERR_RANGE` (out-of-range prime, degree, batch, or byte cap), `BM_ERR_NONFINITE` (NaN/Inf tolerance or polynomial coefficient; strictly takes precedence over `BM_ERR_RANGE` across batched root inputs), `BM_ERR_RANGE` (runtime algebraic singularity: $A(0) \equiv 0$, zero divisor, duplicate interpolation nodes $M'(x_i) \equiv 0$, or zero leading root coefficient $a_d = 0$).

## Algebraic & Numerical Verification Proofs

`tests/test_poly.m` verifies every algebraic identity, analytical root set, error priority, Metal kernel, single-CB `_encode` contract, and multi-threaded concurrency invariant. `test_poly` (CPU) and `poly_hw` (Metal) pass under Release, Debug, ASan+UBSan (`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1`), and TSan (`TSAN_OPTIONS=halt_on_error=1`) with zero warnings and zero sanitizer reports.

| Property | What the test checks | Result |
|---|---|---|
| Prime validation & generation | Deterministic Miller-Rabin rejection of composites/Carmichael numbers (`561`, `1105`, `1729`, `341550071728321`), 2-adicity bounds, 30-bit (`998244353`, `2013265921`, `469762049`) and 60-bit (`1152921504577486849`) prime generation | Exact |
| NTT mul & Newton inv | Bit-exact `memcmp == 0` vs 128-bit schoolbook convolution across small, non-pow2, and boundary lengths; giant $N = 131{,}072$ Schwarz-Zippel verification; exact $A(x) A^{-1}(x) \equiv 1 \pmod{x^n, p}$ up to $n = 16{,}385$; `1T == 10T == GPU == AUTO == HETERO` | `0` mismatches |
| Euclidean DivRem | Bit-exact vs 128-bit schoolbook long division and exact $A \equiv Q B + R \pmod p$ with $\deg R < \deg B$ for $\deg A < \deg B$, monic/non-monic divisors, trailing zeros, and zero-divisor `BM_ERR_RANGE` rejection | `0` mismatches |
| Multipoint eval & Lagrange interp | Bit-exact vs 128-bit Horner evaluation including duplicate points, $x = 0$, $x = p - 1$, non-pow2 $N, M$, $N \gg M$, and $N \ll M$; exact point recovery $P(x_i) \equiv y_i$ and coefficient uniqueness up to $N = 16{,}384$; duplicate-node `BM_ERR_RANGE` rejection on CPU, GPU, AUTO, HETERO, and `_encode` | `0` mismatches |
| Extended GCD & Half-GCD | Exact divisibility $A \bmod G = 0, B \bmod G = 0$, monic $G$, exact Bézout identity $UA + VB \equiv G \pmod p$, coprimality $\gcd(A/G, B/G) = 1$, modular inverse $UA \equiv 1 \pmod{B, p}$, zero inputs, shared high-degree factors, and Half-GCD crossover parity | `0` mismatches |
| Aberth-Ehrlich complex roots | Roots of unity ($d \le 512$), exact Chebyshev $T_8..T_{18}$ (`< 5e-5`) and $T_{32}$ (`berr < 1e-6`), factored real + complex + zero-deflation + extreme-radius ($10^{-6}, 10^{6}$) + multiplicity-2/3 roots (`(z-1)^3(z+2)^2`), exact Vieta sum/product, `1e-30f`/`1e30f` dynamic-range invariance (`< 1e-5`), and Accelerate `$NEWLAPACK cgeev_` companion-eigenvalue cross-check (`< 1e-4`) | Pass |
| Private-buffer matrix & status priority | All 7 ops $\times$ every buffer slot $\times$ 4 modes: `CPU` and `HETERO` reject `MTLStorageModePrivate` with `BM_ERR_ARG`; `GPU` and `AUTO` accept and match CPU bit-for-bit | Pass |
| HETERO splits & 66-call recalibration | Explicit `0.01 / 0.50 / 0.99` 128B-disjoint splits across all ops + 66 consecutive `info == NULL` calls exercising periodic call-64 recalibration | Pass |
| Single-CB `_encode` chaining | All 7 `_encode` APIs chained in one `MTLCommandBuffer` at 4-byte offsets (`off4 = 4`) surrounded by `0xA5` guard canaries, 12 concurrent in-flight CBs, foreign-CB rejection, and pre-encoder error atomicity | Canaries intact, `0` errors |
| Concurrency | 4 host threads sharing CPU pool; 4 callers concurrently sharing `BM_POLY_GPU` and `BM_POLY_HETERO` handles | `0` TSan reports |

## Head-to-Head `bm vs` Benchmarks (Hot & Cold)

Apple ships no finite-field polynomial algebra engine in Accelerate or MPS. For the five $\mathbb{F}_p[x]$ cases (`mul_mod`, `divrem_mod`, `eval_mod`, `interp_mod`, `gcd_mod`), `bm vs` races zero-malloc 10-core Apple GCD baselines implementing the exact same asymptotic algorithms (Shoup NTT, Newton Sieveking-Kung division, subproduct-tree BLS evaluation and Lagrange interpolation, and extended Euclid). For `poly.hetero.roots.f32`, `bm vs` races three 10-core baselines on every size — Accelerate `$NEWLAPACK sgeev_` and `cgeev_` companion-matrix eigenvalues plus a zero-malloc 10-core GCD double-precision Aberth-Ehrlich solver — and times against the fastest passing candidate.

Every run verifies both sides against exact ground truth (`exact_mism=0` for integer ops; `max_berr <= 1e-4`, `vieta <= 5e-3`, `bad=0` for complex roots) before timing. All numbers below were collected with `bm vs <case> --cold --reps 3` under the hardware lock with `info = NULL` inside every timed loop. Ratios above `1.0x` mean ours is faster. Verification is live: `--corrupt ours` and `--corrupt base` fail verification and exit `1` on **12 of 12** runs.

| Case | Operation | Fastest passing Apple baseline | Hot ratio | Cold ratio |
|---|---|---|---:|---:|
| `poly.hetero.mul_mod.u64` | Batched & giant 64-bit NTT mul | `gcd.10T.ntt` | **2.84x to 13.73x** | **3.18x to 13.66x** |
| `gpu.poly.divrem_mod.u64` | Single-CB Euclidean DivRem | `gcd.10T.divrem` | **2.21x to 7.89x** | **2.20x to 8.58x** |
| `poly.hetero.eval_mod.u64` | Subproduct-tree multipoint eval | `gcd.10T.eval` | **2.13x to 8.86x** | **2.00x to 8.50x** |
| `gpu.poly.interp_mod.u64` | Single-CB $O(N \log^2 N)$ Lagrange interp | `gcd.10T.interp` | **1.53x to 7.81x** | **1.31x to 8.20x** |
| `poly.hetero.gcd_mod.u64` | Batched extended polynomial GCD | `gcd.10T.euclid` | **18.98x to 26.61x** | **13.53x to 37.83x** |
| `poly.hetero.roots.f32` | Batched Aberth-Ehrlich complex roots | `gcd.10T.aberth` (beats `sgeev_`/`cgeev_`) | **1.24x to 4.00x** | **1.08x to 2.80x** |

### `poly.hetero.mul_mod.u64`: 64-bit NTT polynomial multiplication mod $998244353$

Sizes are `len x batch`.

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Throughput (Ours) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `65536x8` | `gcd.10T.ntt` | 3.890 | 1.369 | **2.842x** | 3.948 | 1.243 | **3.176x** | 13.49 GB/s | pass (`exact_mism=0`) |
| `262144x4` | `gcd.10T.ntt` | 21.324 | 2.474 | **8.620x** | 17.095 | 2.472 | **6.915x** | 13.57 GB/s | pass (`exact_mism=0`) |
| `524288x2` | `gcd.10T.ntt` | 34.823 | 2.537 | **13.727x** | 34.769 | 2.545 | **13.662x** | 13.23 GB/s | pass (`exact_mism=0`) |
| `1048576x1` | `gcd.10T.ntt` | 12.074 | 2.622 | **4.605x** | 12.029 | 2.620 | **4.591x** | 12.81 GB/s | pass (`exact_mism=0`) |

### `gpu.poly.divrem_mod.u64`: Single-CB Sieveking-Kung Euclidean division & remainder

Sizes are dividend length $N$ (divisor length $N/2 + 1$).

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `16384` | `gcd.10T.divrem` | 1.338 | 0.606 | **2.207x** | 1.311 | 0.597 | **2.195x** | pass (`exact_mism=0`) |
| `65536` | `gcd.10T.divrem` | 5.839 | 1.643 | **3.554x** | 5.711 | 0.947 | **6.029x** | pass (`exact_mism=0`) |
| `262144` | `gcd.10T.divrem` | 16.797 | 2.129 | **7.890x** | 15.642 | 2.134 | **7.331x** | pass (`exact_mism=0`) |
| `524288` | `gcd.10T.divrem` | 24.276 | 3.736 | **6.498x** | 31.956 | 3.723 | **8.584x** | pass (`exact_mism=0`) |

### `poly.hetero.eval_mod.u64`: Subproduct-tree BLS fast multipoint evaluation

Sizes are `N x batch` ($N$ coefficients evaluated at $N$ points).

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `4096x8` | `gcd.10T.eval` | 2.693 | 1.263 | **2.133x** | 2.746 | 1.375 | **1.997x** | pass (`exact_mism=0`) |
| `16384x4` | `gcd.10T.eval` | 12.443 | 2.348 | **5.298x** | 12.633 | 2.384 | **5.300x** | pass (`exact_mism=0`) |
| `65536x2` | `gcd.10T.eval` | 56.644 | 6.396 | **8.856x** | 56.172 | 6.606 | **8.503x** | pass (`exact_mism=0`) |
| `131072x1` | `gcd.10T.eval` | 38.066 | 5.230 | **7.278x** | 37.393 | 5.206 | **7.183x** | pass (`exact_mism=0`) |

### `gpu.poly.interp_mod.u64`: Single-CB $O(N \log^2 N)$ fast Lagrange interpolation

Sizes are node count $N$.

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `4096` | `gcd.10T.interp` | 2.440 | 1.600 | **1.525x** | 2.076 | 1.590 | **1.305x** | pass (`exact_mism=0`) |
| `16384` | `gcd.10T.interp` | 7.814 | 2.127 | **3.674x** | 8.714 | 2.107 | **4.136x** | pass (`exact_mism=0`) |
| `65536` | `gcd.10T.interp` | 30.833 | 4.115 | **7.493x** | 31.354 | 4.124 | **7.604x** | pass (`exact_mism=0`) |
| `131072` | `gcd.10T.interp` | 57.354 | 7.343 | **7.811x** | 60.693 | 7.404 | **8.197x** | pass (`exact_mism=0`) |

### `poly.hetero.gcd_mod.u64`: Batched extended polynomial GCD & Bézout cofactors

Sizes are `len x batch`.

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `256x4096` | `gcd.10T.euclid` | 1206.319 | 63.566 | **18.977x** | 1168.814 | 63.243 | **18.481x** | pass (`exact_mism=0`) |
| `512x2048` | `gcd.10T.euclid` | 2251.411 | 97.708 | **23.042x** | 2071.729 | 153.086 | **13.533x** | pass (`exact_mism=0`) |
| `1024x1024` | `gcd.10T.euclid` | 2231.380 | 106.822 | **20.889x** | 2453.032 | 113.875 | **21.541x** | pass (`exact_mism=0`) |
| `4096x256` | `gcd.10T.euclid` | 8988.341 | 337.742 | **26.613x** | 8996.164 | 237.827 | **37.826x** | pass (`exact_mism=0`) |

### `poly.hetero.roots.f32`: Batched parallel Aberth-Ehrlich complex root-finder

Sizes are `deg x batch`.

| Size | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours Accuracy | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `32x1024` | `gcd.10T.aberth` | 0.878 | 0.706 | **1.244x** | 0.882 | 0.819 | **1.076x** | `max_berr=1.17e-06 vieta=5.53e-07` | pass |
| `64x512` | `gcd.10T.aberth` | 2.566 | 0.641 | **4.000x** | 2.602 | 1.063 | **2.447x** | `max_berr=1.38e-06 vieta=4.73e-07` | pass |
| `128x256` | `gcd.10T.aberth` | 6.681 | 2.651 | **2.520x** | 6.440 | 2.791 | **2.308x** | `max_berr=2.20e-06 vieta=6.01e-07` | pass |
| `256x128` | `gcd.10T.aberth` | 13.775 | 5.097 | **2.702x** | 12.513 | 4.471 | **2.799x** | `max_berr=3.00e-06 vieta=8.18e-07` | pass |

Accelerate `$NEWLAPACK` companion-matrix eigenvalue trial times (hot): at `32x1024`, `lapack.10T.sgeev` took `5.803 ms` (**8.22x** slower than ours) and `lapack.10T.cgeev` took `18.55 ms` (**26.3x** slower); at `64x512`, `lapack.10T.sgeev` took `12.72 ms` (**19.8x** slower) and `lapack.10T.cgeev` took `49.66 ms` (**77.4x** slower); at `128x256` and `256x128`, single-precision companion QR eigenvalues failed the `max_berr <= 1e-4` / `vieta <= 5e-3` check (`inf` in trials) while Aberth-Ehrlich held `max_berr <= 3.00e-06` and `vieta <= 8.18e-07`.

## 20-Shape Random Survey (`seed=160`)

Twenty non-standard, non-power-of-two shapes drawn by `splitmix64(160)` cycling through all six operations across both 30-bit (`998244353`) and 60-bit (`1152921504577486849`) NTT primes and both real and complex root inputs. Each shape measures the 10-core CPU (`src/cpu_poly.c`) median of 5 calls, `BM_POLY_GPU` median of 5 after 3 warm-ups, and a fresh `BM_POLY_HETERO` handle median of 5 after 10 calibration calls (`info = NULL` in every timed loop), followed by one `info != NULL` call to inspect the converged GPU/CPU split. Every GPU and HETERO output is verified directly against the CPU reference.

| # | Operation | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | HETERO/CPU | split (gpu/cpu) | Check (GPU, HETERO) | Result |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `mul_mod` | `N=67697 B=2 30bit` | 7.415 | 1.172 | 0.800 | **9.27x** | `2/0` | `exact=0/0` | PASS |
| 2 | `divrem_mod` | `A=164535 B=97832 30bit` | 22.297 | 2.134 | 2.105 | **10.59x** | `1/0` | `exact=0/0` | PASS |
| 3 | `eval_mod` | `P=27328 M=28840 B=1 60bit` | 15.646 | 2.043 | 2.015 | **7.76x** | `1/0` | `exact=0/0` | PASS |
| 4 | `interp_mod` | `N=44620 30bit` | 35.527 | 4.179 | 4.235 | **8.39x** | `1/0` | `exact=0/0` | PASS |
| 5 | `gcd_mod` | `L=746 B=873 60bit` | 396.640 | 100.687 | 81.262 | **4.88x** | `688/185` | `exact=0/0` | PASS |
| 6 | `roots_f32` | `d=214 B=473 cpx` | 41.469 | 11.866 | 10.308 | **4.02x** | `384/89` | `dist=1.2e-07/8.4e-08` | PASS |
| 7 | `mul_mod` | `N=189315 B=4 60bit` | 14.594 | 2.466 | 2.463 | **5.92x** | `4/0` | `exact=0/0` | PASS |
| 8 | `divrem_mod` | `A=118615 B=73159 30bit` | 4.130 | 1.510 | 1.464 | **2.82x** | `1/0` | `exact=0/0` | PASS |
| 9 | `eval_mod` | `P=14110 M=15270 B=4 30bit` | 5.759 | 2.407 | 2.357 | **2.44x** | `4/0` | `exact=0/0` | PASS |
| 10 | `interp_mod` | `N=61008 60bit` | 14.049 | 4.178 | 4.186 | **3.36x** | `1/0` | `exact=0/0` | PASS |
| 11 | `gcd_mod` | `L=221 B=813 30bit` | 30.117 | 13.543 | 10.993 | **2.74x** | `560/253` | `exact=0/0` | PASS |
| 12 | `roots_f32` | `d=213 B=427 cpx` | 40.182 | 10.771 | 9.960 | **4.03x** | `336/91` | `dist=1.2e-07/1.2e-07` | PASS |
| 13 | `mul_mod` | `N=147142 B=5 30bit` | 15.363 | 3.134 | 3.110 | **4.94x** | `5/0` | `exact=0/0` | PASS |
| 14 | `divrem_mod` | `A=221149 B=89492 30bit` | 13.744 | 3.080 | 3.034 | **4.53x** | `1/0` | `exact=0/0` | PASS |
| 15 | `eval_mod` | `P=6015 M=7317 B=1 60bit` | 2.269 | 1.269 | 1.238 | **1.83x** | `1/0` | `exact=0/0` | PASS |
| 16 | `interp_mod` | `N=30308 30bit` | 8.397 | 2.811 | 2.773 | **3.03x** | `1/0` | `exact=0/0` | PASS |
| 17 | `gcd_mod` | `L=747 B=959 30bit` | 155.463 | 109.764 | 70.338 | **2.21x** | `576/383` | `exact=0/0` | PASS |
| 18 | `roots_f32` | `d=156 B=103 real` | 4.990 | 2.024 | 1.680 | **2.97x** | `76/27` | `dist=8.4e-08/8.4e-08` | PASS |
| 19 | `mul_mod` | `N=195074 B=2 60bit` | 14.855 | 1.894 | 1.306 | **11.38x** | `2/0` | `exact=0/0` | PASS |
| 20 | `divrem_mod` | `A=49207 B=27313 30bit` | 2.079 | 0.893 | 0.944 | **2.20x** | `1/0` | `exact=0/0` | PASS |

**20/20 PASS.** Geometric mean across all 20 shapes: **GPU alone `3.84x`** vs our 10-core CPU, **`BM_POLY_HETERO` `4.26x`** vs our 10-core CPU (`+11%` faster than GPU alone). `BM_POLY_HETERO` beat the 10-core CPU on 20 of 20 shapes (`1.83x` to `11.38x`), matched or beat GPU alone within 1% on 18 of 20 shapes, automatically selected GPU-alone when batch alignment or CPU latency favored it, and delivered up to `+56%` over GPU alone on high-batch concurrent CPU+GPU workloads (`gcd_mod` shape 17: `70.3 ms` vs `109.8 ms`).

## 30-Second Sustained Thermal Holds

Each workload ran continuously on one context for 30 seconds after 16 warm-up calls with `info = NULL`. `w0..w5` report call throughput in consecutive 5-second windows, `Kept (w5/w0)` measures sustained throughput retention, and `p50`/`p95` report per-call wall latencies across the full 30-second window.

| Workload | Shape | Mode | Calls | `w0..w5` (calls/s) | Kept (`w5/w0`) | `p50` (ms) | `p95` (ms) | Errors |
|---|---|---|---:|---|---:|---:|---:|---:|
| NTT mul mod $p$ | `262144x4` | HETERO | 10983 | `371.4, 350.2, 400.6, 398.8, 378.0, 297.6` | **80.1%** | 2.491 | 2.929 | 0 |
| Euclidean DivRem | `262144` | GPU | 13270 | `413.2, 407.8, 451.6, 460.0, 462.2, 459.2` | **111.1%** | 2.169 | 2.429 | 0 |
| Multipoint eval | `65536x2` | HETERO | 6323 | `210.6, 210.2, 211.8, 210.0, 211.8, 210.2` | **99.8%** | 4.661 | 5.150 | 0 |
| Lagrange interp | `65536` | GPU | 7223 | `241.0, 240.0, 241.4, 240.2, 241.4, 240.6` | **99.8%** | 4.132 | 4.281 | 0 |
| Extended GCD | `512x2048` | HETERO | 426 | `14.2, 14.2, 14.0, 14.2, 14.2, 14.4` | **101.4%** | 70.601 | 71.231 | 0 |
| Aberth-Ehrlich roots | `128x256` | HETERO | 13685 | `456.8, 456.0, 456.0, 455.4, 457.2, 455.6` | **99.7%** | 2.181 | 2.245 | 0 |

All **51,910** sustained calls across three consecutive minutes of combined GPU and 10-core CPU execution returned `BM_OK` with `0` errors.

## Quick Usage

### Pure C11 CPU API

```c
#include <baremetal/poly.h>

// Create a 60-bit NTT context supporting transforms up to 2^18.
uint64_t prime = 0;
bm_poly_generate_prime(60, 1u << 18, &prime);
bm_poly_context *pctx = NULL;
bm_poly_context_create(prime, 1u << 18, &pctx, NULL, 0);

// Multiply, divide with remainder, evaluate, interpolate, and compute extended GCD.
bm_cpu_poly_mul_mod_u64(pctx, a, len_a, b, len_b, prod, 1, NULL, NULL);
bm_cpu_poly_divrem_mod_u64(pctx, a, len_a, b, len_b, q, r, 1, NULL, NULL);
bm_cpu_poly_eval_mod_u64(pctx, poly, n, xs, n, ys, 1, NULL, NULL);
bm_cpu_poly_interp_mod_u64(pctx, xs, ys, n, poly_rec, 1, NULL, NULL);
bm_cpu_poly_gcd_mod_u64(pctx, a, len_a, b, len_b, g, u, v, 1, NULL, NULL);

// Complex roots of a degree-d real polynomial (sorted canonically by (re, im)).
bm_poly_params rp = { .flags = BM_POLY_FLAG_REAL_COEFFS, .max_iters = 256, .tol = 1e-6f };
bm_cpu_poly_roots_f32(coeffs, d, batch, roots_xy, &rp, NULL);
bm_poly_context_free(pctx);
```

### Single-Command-Buffer Metal GPU Chaining (`mul -> divrem -> eval -> interp -> gcd -> roots`)

```objc
#import <Metal/Metal.h>
#include <baremetal/poly.h>

id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
id<MTLCommandQueue> q = [dev newCommandQueue];
bm_gpu_poly *eng = NULL;
bm_gpu_poly_create((__bridge void *)dev, (__bridge void *)q,
                   BM_POLY_GPU, &eng, NULL, 0);

bm_poly_buf no_sum = {NULL, 0};
id<MTLCommandBuffer> cb = [q commandBuffer];
bm_gpu_poly_mul_mod_u64_encode(eng, (__bridge void *)cb, pctx,
    (bm_poly_buf){(__bridge void *)a_buf, 0}, len_a,
    (bm_poly_buf){(__bridge void *)b_buf, 0}, len_b,
    (bm_poly_buf){(__bridge void *)prod_buf, 0}, 1, no_sum);
bm_gpu_poly_divrem_mod_u64_encode(eng, (__bridge void *)cb, pctx,
    (bm_poly_buf){(__bridge void *)prod_buf, 0}, len_a + len_b - 1,
    (bm_poly_buf){(__bridge void *)b_buf, 0}, len_b,
    (bm_poly_buf){(__bridge void *)q_buf, 0},
    (bm_poly_buf){(__bridge void *)r_buf, 0}, 1, no_sum);
bm_gpu_poly_eval_mod_u64_encode(eng, (__bridge void *)cb, pctx,
    (bm_poly_buf){(__bridge void *)q_buf, 0}, len_a,
    (bm_poly_buf){(__bridge void *)x_buf, 0}, len_a,
    (bm_poly_buf){(__bridge void *)y_buf, 0}, 1, no_sum);
bm_gpu_poly_interp_mod_u64_encode(eng, (__bridge void *)cb, pctx,
    (bm_poly_buf){(__bridge void *)x_buf, 0},
    (bm_poly_buf){(__bridge void *)y_buf, 0}, len_a,
    (bm_poly_buf){(__bridge void *)rec_buf, 0}, 1, no_sum);
[cb commit];
[cb waitUntilCompleted];
bm_gpu_poly_free(eng);
```

Each `_encode` call validates all inputs, caches prime twiddles, and reserves its `MTLSharedEvent`-recycled scratch slot before opening a compute command encoder, never waits on the host, and installs no completion handlers.
