# Baremetal Arbitrary-Precision BigInt Algebra Engine (`bigint`)

A whole-machine arbitrary-precision unsigned integer and number-theoretic compute engine for Apple Silicon. It spans the 10-core pure normal-mode ARM64 NEON CPU (`src/cpu_bigint.c`), the 20-core Metal GPU (`src/gpu_bigint.m`, runtime-compiled MSL with `MTLMathModeSafe`), and both concurrently through zero-copy unified memory (`BM_BIGINT_HETERO`). `libbaremetal.dylib` links no Apple compute framework: `otool -L` and `nm -u` find zero `Accelerate`, `cblas_`, `vDSP_`, `vForce`, `LAPACK`, `BNNS`, `MPS`, `MPSGraph`, `CoreML`, or `vImage` symbols.

## Hardware & Measurement Baseline

All measurements below were collected on:
- **Machine:** Apple M4 Pro (`Mac16,7`), 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references)
- **Software:** macOS 27.2 (`26B123`), Apple clang 21.0.0, CMake 4.0.3, Command Line Tools only (MSL compiled at runtime with `MTLMathModeSafe`)
- **Build:** Release (`-O3`, `-Wall -Wextra -Werror`, zero warnings), `info = NULL` inside every timed loop, zero `addCompletedHandler` callbacks, per-slot `MTLSharedEvent` scratch pool

## Architecture Overview

| Pillar | Public API | CPU Engine (`src/cpu_bigint.c`) | GPU Engine (`src/gpu_bigint.m`) | `BM_BIGINT_HETERO` |
|---|---|---|---|---|
| **1. 3-Prime CRT NTT Multiply & Square** | `bm_{cpu,gpu}_bigint_mul_u32` (+ `_encode`) | 10-core ARM64/NEON Shoup butterflies; schoolbook (`<= 48` limbs), Karatsuba, local radix-2/4 NTT (`<= 4096`), Four-Step transposed NTT (`<= 2^22` limbs), parallel Garner CRT + carry scan | Single-CB 3-prime CRT NTT: schoolbook (`<= 64` out), TG-SRAM Stockham NTT (`N <= 4096`), Four-Step fused row DIF/pointwise/DIT NTT (`N <= 2^22`), 3-pass ballot prefix carry scan | 128B cache-line-disjoint batch split; 3-prime single-product split (GPU primes 0–1 concurrent with CPU prime 2) |
| **2. Newton-Raphson Division & Remainder** | `bm_{cpu,gpu}_bigint_divrem_u32` (+ `_encode`) | Knuth Algorithm D (`<= 48` limbs); precision-doubling Newton-Raphson reciprocal lifting backed by 3-prime NTT, chunked quotient evaluation, exact correction | Single-CB Knuth D (`n_a <= 128, n_b <= 64`) or full GPU Newton-Raphson: 128-limb TG-SRAM reciprocal bootstrap (`bg_init_inv2_k`), NTT precision doubling, chunked quotient + 3 unrolled exact corrections | Routes via single-CB GPU for large divisions or CPU below threshold |
| **3. Division-Free Newton Integer Square Root** | `bm_{cpu,gpu}_bigint_isqrt_u32` (+ `_encode`) | Exact restoring bit-by-bit `isqrt` (`<= 64` limbs); division-free Newton inverse-square-root lifting (`y_{k+1} = y_k + y_k (1 - A y_k^2) / 2`) + exact down/up adjustments | Single-CB bit-by-bit (`<= 64` limbs) or full GPU division-free Newton inverse-sqrt + squaring residual + 3 unrolled down/up adjustments | Routes via single-CB GPU for large roots or CPU below threshold |
| **4. Batched 512–4096-Bit Montgomery ModExp** | `bm_{cpu,gpu}_bigint_modexp_u32` (+ `_encode`) | 10-core dynamic-chunk 64-bit CIOS + dedicated SOS squaring with 4/5-bit sliding windows (`512`, `1024`, `2048`, `4096` bits) | Single-CB carry-save simdgroup-cooperative CIOS Montgomery kernels (`16/32` lanes per operand, ballot carry propagation, fixed windows) | Strict 128B cache-line-disjoint batch split with warm-clock EMA + 64-call periodic recalibration |
| **5. Batched 128–1024-Bit Binary-Matrix GCD & ModInv** | `bm_{cpu,gpu}_bigint_gcd_u32` (+ `_encode`) | 10-core dynamic-chunk Pornin binary-matrix Lehmer/Stein GCD with 30-step 64-bit inner matrix loop + odd/even modular inverse | Single-CB TG-SRAM Pornin binary-matrix kernels (`W <= 8` 256-thread TG, `W <= 16` 128-thread TG, extended `W <= 32` + odd/even modular inverse 32-thread TG) | Strict 128B cache-line-disjoint batch split across `g_out` and optional `inv_out` |
| **6. Batched 64–1024-Bit Miller-Rabin & Baillie-PSW Primality** | `bm_{cpu,gpu}_bigint_is_prime_u32` (+ `_encode`) | 10-core wheel trial division + exact Sinclair-7 64-bit deterministic MR + 64-bit CIOS multi-witness MR + optional Selfridge-A Strong Lucas (BPSW) | Single-CB 3-stage compacted indirect-dispatch pipeline: 10-wheel 46-prime division-free Barrett + Granlund-Montgomery trial filter -> zero-$R^2$ base-2 MR (`cios4_sqr` / sub-simdgroup CIOS, `TG=32`) -> multi-witness MR -> optional Strong Lucas BPSW | Strict 128B cache-line-disjoint byte-output batch split (`128`-candidate alignment) |

## Algorithmic & Exactness Proofs

### 1. Exact 3-Prime CRT NTT Multiplication
Operands are convolved directly as 32-bit limbs ($B = 2^{32}$, one `uint32_t` limb per NTT slot) modulo three 31-bit NTT-friendly primes ($v_2(p_i - 1) \ge 25$, supporting transform lengths up to $N = 2^{25}$):
- $p_0 = 2013265921 = 15 \cdot 2^{27} + 1$ (primitive root $g_0 = 31$)
- $p_1 = 1811939329 = 27 \cdot 2^{26} + 1$ (primitive root $g_1 = 13$)
- $p_2 = 2113929217 = 63 \cdot 2^{25} + 1$ (primitive root $g_2 = 5$)

Their product is:
$$P = p_0 p_1 p_2 = 7{,}711{,}421{,}636{,}208{,}670{,}873{,}721{,}241{,}601 > 7.71 \times 10^{27} > 2^{92.6}$$

For any operand lengths up to `BM_BIGINT_MAX_MUL_LIMBS` ($n_a, n_b \le 2^{21}$ 32-bit limbs, $N = \text{next\_pow2}(n_a + n_b) \le 2^{22}$), every linear convolution coefficient satisfies:
$$0 \le c_k \le \min(n_a, n_b) \cdot (2^{32} - 1)^2 \le 2^{21} \cdot (2^{32} - 1)^2 \approx 3.87 \times 10^{25} \ll P$$
giving $> 199\times$ CRT headroom (`c_k < 2^{85} < 2^{92.6}`), so the 3-prime CRT image $(z_0[k], z_1[k], z_2[k])$ determines $c_k \in \mathbb{Z}_{\ge 0}$ uniquely with zero modular wraparound while halving transform length vs 16-bit splitting. Garner reconstruction recovers $c_k$ in exact 96-bit arithmetic (`(w0, w1, w2)`):
$$v_1 = (z_1 - z_0) \cdot p_0^{-1} \bmod p_1, \quad v_2 = \bigl((z_2 - z_0 - v_1 p_0) \bmod p_2\bigr) \cdot (p_0 p_1)^{-1} \bmod p_2, \quad c_k = z_0 + p_0 v_1 + p_0 p_1 v_2$$
followed by a 3-pass parallel block prefix carry scan (`1024` limbs/TG with `simd_ballot` generate/propagate chains) that resolves arbitrarily long `0xFFFFFFFF...` carry chains exactly in a single `MTLCommandBuffer`.

### 2. Newton-Raphson Division and Division-Free Integer Square Root
- **Euclidean Division (`divrem`):** Normalizes divisor $b$ by shifting left $S$ bits so $B = b \cdot 2^S \in [\beta^m / 2, \beta^m)$ ($\beta = 2^{32}$), then lifts the scaled reciprocal $X_k \approx \lfloor \beta^{2k} / B_k \rfloor$ via quadratic precision doubling ($k \leftarrow (k + 2)/2$ in reverse; GPU bootstraps $k \le 128$ in one TG-SRAM kernel `bg_init_inv2_k` before switching to NTT multiplies). Each $m$-limb quotient chunk $q_c = \lfloor W_{[m-1..2m-1]} \cdot X / \beta^{m+1} \rfloor$ underestimates the exact chunk quotient by at most $3$, so three unrolled conditional `(rem >= B) ? (rem -= B, q_c += 1)` passes guarantee $a = q b + r$ with $0 \le r < b$ bit-for-bit identically to Knuth Algorithm D. Division by zero returns `BM_ERR_RANGE` deterministically.
- **Integer Square Root (`isqrt`):** Normalizes $a$ by an even shift $2 S_{\text{half}}$ so $A = a \cdot 2^{2 S_{\text{half}}} \in [\beta^{2m}/4, \beta^{2m})$, lifts the inverse square root $Y_k \approx \beta^{2k} / \sqrt{A_{2k}}$ using division-free Newton steps $Y_{k+1} = Y_k \pm \lfloor Y_k |\beta^{\text{tgt}} - A_{\text{hi}} Y_k^2| / (2 \beta^{\text{sh}}) \rfloor$, forms $s_0 = \lfloor (A_{[m-1..2m-1]} Y / \beta^{m+1}) / 2^{S_{\text{half}}} \rfloor$, computes $P = s_0^2$, and executes three unrolled down-adjustments and three unrolled up-adjustments (`rem = a - s^2`) guaranteeing $s^2 + r = a$ and $0 \le r \le 2s$ identically to restoring bit-by-bit `isqrt`.

### 3. Carry-Save Simdgroup Montgomery ModExp, Pornin GCD, & Compacted Miller-Rabin
- **ModExp:** On CPU, 64-bit limbs use CIOS multiplication with a dedicated SOS squaring routine and 4/5-bit sliding windows. On Metal GPU, 16-thread (`512b`) and 32-thread (`1024/2048/4096b`) simdgroup-cooperative kernels hold 1–4 limbs per thread in registers, using `simd_shuffle` broadcasts and `simd_ballot` carry-save chains with zero threadgroup barriers in the inner CIOS loop. Even or zero moduli anywhere in the batch set a device status word and return `BM_ERR_RANGE`.
- **Binary-Matrix GCD & ModInv:** Each inner iteration extracts the top and bottom bits of $(u, v)$ into 64-bit shadows and executes 30 Pornin binary-matrix steps to produce a signed $2 \times 2$ transition matrix $(f_0, g_0; f_1, g_1)$ applied once to the full multi-limb operands, cutting multi-limb passes by ~15x vs naive Stein subtraction. Optional modular inverse handles both odd and even moduli (splitting $b = 2^t b_{\text{odd}}$ and recombining via CRT when $b$ is even), returning $a^{-1} \bmod b$ iff $\gcd(a, b) = 1$ and $b > 1$ (and $0$ otherwise).
- **Miller-Rabin & Baillie-PSW:** Stage 1 executes a 10-wheel, 46-odd-prime (`3..211`) trial filter using division-free Barrett reduction (`mulhi(x, mu)`, $M < 2^{31}$) and Granlund-Montgomery modular-inverse divisibility checks (`rw * inv <= lim`), eliminating `> 80%` of odd composites with zero integer divisions, while evaluating 64-bit inputs directly via the deterministic Sinclair-7 witness set `{2, 325, 9375, 28178, 450775, 9780504, 1795265022}`. Survivors (`> 64` bits) compact via `simd_prefix_exclusive_sum` into indirect-dispatch queues: Stage 2 runs base-2 strong MR with `TG = 32` skipping $R^2$ computation (using `2R mod m = dbl(R mod m)` directly) and dedicated `cios4_sqr` for 128-bit candidates; Stage 3 runs remaining prime witnesses only on Stage-2 survivors; optional Stage 4 (`BM_BIGINT_FLAG_BPSW`) executes exact Selfridge-A Strong Lucas tests in TG SRAM.

### 4. Whole-Machine `BM_BIGINT_HETERO` & Single-CB Composability
- **Strict 128B Cache-Line Disjointness:** `align_hetero_split` enforces that the GPU/CPU split byte offset in every output buffer (including arbitrary `off` offsets and non-multiple row strides) falls on an exact 128-byte boundary, preventing false sharing between GPU and CPU coherent caches.
- **Warm-Clock Adaptive Split:** Per-shape-key EMA calibration measures GPU timestamps and CPU wall time together during the first 8 calls and every 64th recalibration call, snapping upward when GPU clocks reach boost frequency and falling back to 100% CPU (`frac <= 0.0`) when GPU launch latency exceeds CPU work.
- **Single-CB `_encode` Composability & Private-Buffer Matrix:** All six `_encode` entry points support arbitrary 4-byte-aligned offsets (`off4 = 4u`), write an exact 8-word (32-byte) summary block, recycle per-slot scratch via `MTLSharedEvent` with zero `addCompletedHandler` callbacks, and chain inside one `MTLCommandBuffer`. `BM_BIGINT_CPU` and `BM_BIGINT_HETERO` reject `MTLStorageModePrivate` buffers with `BM_ERR_ARG`; `BM_BIGINT_GPU` and `BM_BIGINT_AUTO` execute them on-device.

## Analytical & Number-Theoretic Verification Proofs

Verified by `tests/test_bigint.m` (`test_bigint` on CPU; `bigint_hw` on GPU, HETERO, and AUTO):
1. **Multiplication & Squaring:** Bit-exact `memcmp == 0` against independent pure-C schoolbook reference across 1–131,072 limbs (both local and Four-Step NTT), commutativity $ab = ba$, distributivity $a(b + c) = ab + ac$, squaring aliasing $a^2$, and `0xFFFFFFFF... * 0xFFFFFFFF...` full-width carry-chain stress.
2. **Division & Integer Square Root:** Bit-exact `memcmp == 0` against independent pure-C Knuth Algorithm D and restoring bit-by-bit `isqrt`, exact Euclidean identity $a = q b + r$ ($0 \le r < b$), exact `isqrt` boundary stress at $(2^k)^2 - 1$, $(2^k)^2$, and $(2^k)^2 + 1$ ($s^2 + r = a$, $0 \le r \le 2s$), padded `b == 1`, and deterministic `BM_ERR_RANGE` on division by zero.
3. **Montgomery ModExp:** Bit-exact `memcmp == 0` against independent pure-C binary square-and-multiply across `512/1024/2048/4096` bits (including `m == 1`, `e == 0`, `m == 3`, and `a >= m`), Fermat's Little Theorem $a^{M_{521}-1} \equiv 1 \pmod{2^{521} - 1}$, RSA encrypt/decrypt cycle $(m^e)^d \equiv m \pmod N$, and `BM_ERR_RANGE` on even or zero moduli in both GPU and CPU slices.
4. **Batch GCD & Modular Inverse:** Bit-exact `memcmp == 0` against pure-C Euclidean GCD across `4..32` limbs, divisibility ($g \mid a, g \mid b, \gcd(a/g, b/g) = 1$), exact $(a \cdot a^{-1}) \bmod b = 1$ for both odd and even moduli, and Fibonacci worst-case pairs.
5. **Miller-Rabin & Baillie-PSW Primality:** Exact prime count $\pi(10^6) = 78{,}498$ bit-for-bit across all $10^6$ integers, exact rejection of Carmichael numbers (`561`, `1105`, `1729`, `41041`, `341550071728321`) and strong pseudoprimes, exact acceptance of Mersenne primes ($2^{61}-1$, $2^{89}-1$, $2^{107}-1$, $2^{127}-1$, $2^{521}-1$), and bit-exact CPU/GPU/HETERO parity for both multi-witness MR and BPSW.
6. **Hardware Matrix, Canaries, & Concurrency:** Strict `MTLStorageModePrivate` matrix across all 4 modes at minimal shapes, extreme `0.01/0.5/0.99` HETERO splits + `off = 4` + 66-call recalibration, single-CB chaining of all six `_encode` APIs at `off4 = 4u` with `0xA5` guard canaries, and 4-thread CPU + 4-caller shared-handle GPU/HETERO TSan stress (`0` races).

## Head-to-Head `bm vs` Benchmarks (Hot & Cold)

Each case races the fastest passing baseline on this Mac: Accelerate `vDSP_fft_zripD` balanced-digit exact FP64 FFT and zero-malloc 10-core GCD baselines (`gcd_ntt_10c`, `gcd_vdsp_newton`, `gcd_ntt_newton`, `gcd_cios512_10c`, `gcd_cios2048_10c`, `gcd_stein_10c`, `gcd_mr_10c`). Every measurement used `bm vs --cold --reps 5` under quiet machine conditions. Our engine wins **48/48 shapes** (**24/24 hot** and **24/24 cold**, `1.53x` to `28.95x`), with **48/48 bit-exact `memcmp == 0`** checks passing and **12/12 `--corrupt ours|base`** checks exiting `1`.

### 1. `gpu.bigint.ntt_mul.u32` (Single-CB 3-Prime CRT Four-Step NTT Multiplication)

| Size (`L` limbs / bits) | Fastest Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | vs `vDSP_fft_zripD` (hot) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `65536` (2.1M bits) | `vDSP_fft_zripD` | 6.280 | 0.857 | **7.328x** | 6.443 | 1.246 | **5.169x** | **7.33x** (`6.28 ms`) | `memcmp=0` |
| `262144` (8.4M bits) | `gcd_ntt_10c` | 24.718 | 2.963 | **8.342x** | 18.920 | 2.960 | **6.392x** | **21.3x** (`63.19 ms`) | `memcmp=0` |
| `1048576` (33.6M bits) | `gcd_ntt_10c` | 50.294 | 11.424 | **4.402x** | 46.763 | 11.424 | **4.094x** | **23.2x** (`264.8 ms`) | `memcmp=0` |
| `2097152` (67.1M bits) | `gcd_ntt_10c` | 88.978 | 23.051 | **3.860x** | 91.678 | 23.014 | **3.984x** | **21.9x** (`504.4 ms`) | `memcmp=0` |

### 2. `gpu.bigint.divrem.u32` (Single-CB Newton-Raphson Exact Division + Remainder, `2L / L`)

| Size (`L` divisor limbs) | Fastest Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `16384` (1.05M / 524K bits) | `gcd_vdsp_newton` | 7.516 | 4.776 | **1.574x** | 7.495 | 4.771 | **1.571x** | `memcmp=0` |
| `65536` (4.19M / 2.10M bits) | `gcd_ntt_newton` | 66.880 | 10.221 | **6.543x** | 64.786 | 10.120 | **6.402x** | `memcmp=0` |
| `262144` (16.8M / 8.39M bits) | `gcd_ntt_newton` | 156.819 | 31.117 | **5.040x** | 171.324 | 31.089 | **5.511x** | `memcmp=0` |
| `524288` (33.6M / 16.8M bits) | `gcd_ntt_newton` | 287.314 | 58.638 | **4.900x** | 287.151 | 58.521 | **4.907x** | `memcmp=0` |

### 3. `bigint.hetero.modexp512.u32` (Whole-Machine 512-Bit Batched Montgomery ModExp)

| Size (`B` items) | Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `4096` | `gcd_cios512_10c` | 21.312 | 5.925 | **3.597x** | 21.328 | 5.844 | **3.649x** | `memcmp=0` |
| `16384` | `gcd_cios512_10c` | 86.240 | 21.963 | **3.927x** | 87.303 | 21.980 | **3.972x** | `memcmp=0` |
| `65536` | `gcd_cios512_10c` | 354.269 | 89.722 | **3.949x** | 366.648 | 89.025 | **4.119x** | `memcmp=0` |
| `131072` | `gcd_cios512_10c` | 721.488 | 179.876 | **4.011x** | 706.091 | 176.193 | **4.007x** | `memcmp=0` |

### 4. `bigint.hetero.modexp2048.u32` (Whole-Machine 2048-Bit RSA-Scale Batched ModExp)

| Size (`B` items) | Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `512` | `gcd_cios2048_10c` | 168.698 | 34.205 | **4.932x** | 168.225 | 34.367 | **4.895x** | `memcmp=0` |
| `2048` | `gcd_cios2048_10c` | 668.565 | 122.603 | **5.453x** | 653.873 | 116.522 | **5.612x** | `memcmp=0` |
| `4096` | `gcd_cios2048_10c` | 1307.543 | 229.267 | **5.703x** | 1306.898 | 229.949 | **5.683x** | `memcmp=0` |
| `8192` | `gcd_cios2048_10c` | 2608.829 | 438.722 | **5.946x** | 2608.078 | 440.062 | **5.927x** | `memcmp=0` |

### 5. `bigint.hetero.batch_gcd.u32` (Whole-Machine 256/512-Bit Batched Binary-Matrix GCD)

| Size (`B x W`) | Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `16384x8` (256b) | `gcd_stein_10c` | 4.314 | 0.565 | **7.634x** | 4.382 | 0.602 | **7.284x** | `memcmp=0` |
| `65536x8` (256b) | `gcd_stein_10c` | 19.227 | 1.439 | **13.362x** | 17.129 | 1.514 | **11.317x** | `memcmp=0` |
| `65536x16` (512b) | `gcd_stein_10c` | 67.294 | 2.324 | **28.954x** | 66.530 | 3.863 | **17.223x** | `memcmp=0` |
| `131072x8` (256b) | `gcd_stein_10c` | 33.652 | 1.238 | **27.193x** | 33.853 | 1.843 | **18.368x** | `memcmp=0` |

### 6. `bigint.hetero.miller_rabin.u32` (Whole-Machine 128/256/512-Bit Compacted Miller-Rabin)

| Size (`B x W`) | Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `16384x4` (128b) | `gcd_mr_10c` | 4.187 | 2.732 | **1.533x** | 3.681 | 1.651 | **2.230x** | `memcmp=0` |
| `65536x4` (128b) | `gcd_mr_10c` | 14.378 | 1.767 | **8.136x** | 14.848 | 1.856 | **7.998x** | `memcmp=0` |
| `32768x8` (256b) | `gcd_mr_10c` | 24.122 | 6.454 | **3.737x** | 24.621 | 6.542 | **3.763x** | `memcmp=0` |
| `16384x16` (512b) | `gcd_mr_10c` | 46.751 | 16.917 | **2.763x** | 46.773 | 17.904 | **2.612x** | `memcmp=0` |

## 20-Shape Deterministic Survey (`seed=154`)

Twenty deterministic shapes spanning all six operations, asymmetric limb counts, batched NTT multiplication, 512/1024/2048/4096-bit ModExp, odd-width GCD with modular inverse (`W = 13+inv`), and Strong Lucas BPSW (`W = 12+BPSW`) were measured across `BM_BIGINT_CPU`, `BM_BIGINT_GPU`, and `BM_BIGINT_HETERO`: **20/20 bit-exact `memcmp == 0` pass**.

| # | Op | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | GPU/CPU | HET/CPU | Split (G/C) | Parity |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `mul` | `L=197198x195772` | 20.67 | 2.92 | 2.90 | **7.08x** | **7.14x** | 1/0 | `memcmp=0` (ok) |
| 2 | `divrem` | `na=50420, nb=25041` | 24.08 | 6.57 | 6.54 | **3.66x** | **3.68x** | 1/0 | `memcmp=0` (ok) |
| 3 | `isqrt` | `na=49574` | 16.79 | 6.95 | 6.95 | **2.42x** | **2.41x** | 1/0 | `memcmp=0` (ok) |
| 4 | `modexp` | `B=9074, 512b` | 49.83 | 16.45 | 12.70 | **3.03x** | **3.92x** | 6812/2262 | `memcmp=0` (ok) |
| 5 | `gcd` | `B=50286, W=6` | 2.92 | 0.30 | 0.33 | **9.73x** | **8.80x** | 45200/5086 | `memcmp=0` (ok) |
| 6 | `is_prime` | `B=45253, W=2` | 2.82 | 0.94 | 0.77 | **3.01x** | **3.67x** | 34432/10821 | `memcmp=0` (ok) |
| 7 | `mul` | `B=1079, L=256x256` | 1.21 | 1.98 | 1.65 | 0.61x | 0.74x | 144/935 | `memcmp=0` (ok) |
| 8 | `divrem` | `na=219369, nb=109458` | 94.50 | 16.38 | 16.38 | **5.77x** | **5.77x** | 1/0 | `memcmp=0` (ok) |
| 9 | `isqrt` | `na=194873` | 45.22 | 14.87 | 14.86 | **3.04x** | **3.04x** | 1/0 | `memcmp=0` (ok) |
| 10 | `modexp` | `B=2236, 1024b` | 81.23 | 25.64 | 22.66 | **3.17x** | **3.59x** | 1737/499 | `memcmp=0` (ok) |
| 11 | `gcd` | `B=33494, W=8` | 2.57 | 0.31 | 0.32 | **8.39x** | **7.93x** | 29984/3510 | `memcmp=0` (ok) |
| 12 | `is_prime` | `B=44790, W=4` | 6.77 | 1.11 | 1.04 | **6.12x** | **6.50x** | 38912/5878 | `memcmp=0` (ok) |
| 13 | `mul` | `L=33172x32965` | 3.39 | 0.82 | 0.82 | **4.12x** | **4.15x** | 1/0 | `memcmp=0` (ok) |
| 14 | `modexp` | `B=860, 2048b` | 254.88 | 63.65 | 49.00 | **4.00x** | **5.20x** | 712/148 | `memcmp=0` (ok) |
| 15 | `gcd` | `B=20174, W=13+inv` | 5.78 | 13.22 | 4.17 | 0.44x | **1.39x** | 5792/14382 | `memcmp=0` (ok) |
| 16 | `is_prime` | `B=21997, W=8` | 9.65 | 4.08 | 3.72 | **2.37x** | **2.59x** | 15232/6765 | `memcmp=0` (ok) |
| 17 | `mul` | `B=516, L=1024x1024` | 1.82 | 6.73 | 6.03 | 0.27x | 0.30x | 27/489 | `memcmp=0` (ok) |
| 18 | `modexp` | `B=218, 4096b` | 557.82 | 141.41 | 118.96 | **3.94x** | **4.69x** | 177/41 | `memcmp=0` (ok) |
| 19 | `gcd` | `B=58023, W=16` | 10.50 | 2.54 | 1.51 | **4.13x** | **6.94x** | 49922/8101 | `memcmp=0` (ok) |
| 20 | `is_prime` | `B=19329, W=12+BPSW` | 17.78 | 63.26 | 55.47 | 0.28x | 0.32x | 1408/17921 | `memcmp=0` (ok) |

## 30-Second Sustained Thermal Holds

Three 30-second back-to-back sustained runs confirm steady throughput with no thermal throttling (`NSProcessInfoThermalStateNominal` throughout) and bit-exact output after the hold:

| Workload | Shape | Duration | Calls | Median (ms) | First 5s (ms) | Last 5s (ms) | Drift | Throughput | Thermal State | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `gpu.bigint.ntt_mul.u32` | `1048576` | 30.0 s | 2,624 | 11.427 | 11.421 | 11.429 | **+0.07%** | 91.8 Mlimbs/s | `nominal -> nominal` | pass |
| `bigint.hetero.modexp512.u32` | `16384` | 30.0 s | 1,305 | 22.887 | 22.520 | 22.946 | **+1.89%** | 715.8 kop/s | `nominal -> nominal` | pass |
| `bigint.hetero.batch_gcd.u32` | `65536x8` | 29.8 s | 65,536 | 0.453 | 0.455 | 0.452 | **-0.68%** | 144.5 Mop/s | `nominal -> nominal` | pass |

## Verification & Hygiene Summary

- **Compiler & Header Strictness:** C11 and C++17 `-Wall -Wextra -Wpedantic -Werror` clean on `include/baremetal/bigint.h` and `include/baremetal/baremetal.h`; `-Wall -Wextra -Werror` (`0` warnings) across Release, Debug, ASan+UBSan, and TSan builds.
- **Sanitizers:** Debug `test_bigint` + `bigint_hw` pass; ASan+UBSan (`halt_on_error=1`) `test_bigint` + `bigint_hw` + 6/6 `bm vs --quick --reps 1` pass; TSan (`halt_on_error=1`) `test_bigint` + `bigint_hw` pass with `0` data races.
- **Binary & ISA Purity:** `otool -L build/libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `libSystem.B.dylib`, `CoreFoundation`, and `libobjc.A.dylib`; `nm -u` contains zero Apple compute symbols; `sme_streaming_only` confirms zero SVE/SME outside streaming kernels; `bm info` is byte-identical to `origin/main`.
- **Corruption & Stability Gates:** `12/12` `bm vs <case> --corrupt ours|base` exit `rc=1`; `3x` `test_bigint hw` stress passes with `0` failures.
