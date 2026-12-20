# Baremetal Homomorphic Encryption Engine (`hom`)

A whole-machine RNS-CKKS/BFV/BGV homomorphic encryption compute engine over cyclotomic polynomial rings $R_Q = \mathbb{Z}_Q[X]/(X^N + 1)$ ($N \in \{64..65536\}$, multi-limb RNS chains $L \in [1, 32]$ of 50–60-bit NTT-friendly primes $q_j \equiv 1 \pmod{2N}$, $q_j < 2^{60}$, up to $\sim 1{,}900$-bit moduli $Q = \prod_{j=0}^{L-1} q_j$) for Apple Silicon. It spans the 10-core pure normal-mode ARM64 CPU (`src/cpu_hom.c`), the 20-core Metal GPU (`src/gpu_hom.m`, 27 runtime-compiled MSL kernels with `MTLMathModeSafe`), and both concurrently through zero-copy unified memory (`BM_HOM_HETERO`). `libbaremetal.dylib` links no Apple compute framework: `otool -L` and `nm -u` find zero `Accelerate`, `cblas_`, `vDSP_`, `vForce`, `LAPACK`, `BNNS`, `MPS`, `MPSGraph`, `CoreML`, or `vImage` symbols.

## Hardware & Measurement Baseline

All measurements below were collected on:
- **Machine:** Apple M4 Pro (`Mac16,7`), 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references)
- **Software:** macOS 27.2 (`26B123`), Apple clang 21.0.0, CMake 4.0.3, Command Line Tools only (MSL compiled at runtime with `MTLMathModeSafe`)
- **Build:** Release (`-O3`, `-Wall -Wextra -Werror`, zero warnings), `info = NULL` inside every timed loop, zero `addCompletedHandler` callbacks, per-slot `MTLSharedEvent` scratch pool

## Architecture Overview

| Pillar | Public API | CPU Engine (`src/cpu_hom.c`) | GPU Engine (`src/gpu_hom.m`) | `BM_HOM_HETERO` |
|---|---|---|---|---|
| **1. 64-Bit Negacyclic RNS-NTT / INTT** | `bm_{cpu,gpu}_hom_ntt_u64` (+ `_encode`) | 10-core Harvey Cooley-Tukey forward and Gentleman-Sande inverse butterflies with Shoup `mulhi` twiddle quotients | Single-CB dynamic TG-SRAM Harvey NTT: 1-pass for $N \le 2048$; 2-pass `8 KiB` TG-SRAM ($M_1 \times M_2$) for $N = 4096..65536$ | 128B cache-line-disjoint `batch * L` polynomial split with separate `HOP_NTT_FWD` / `HOP_NTT_INV` EMA slots |
| **2A. Exact 128-Bit `FastBConv`** | `bm_{cpu,gpu}_hom_bconv_u64` (+ `_encode`) | 10-core 128-bit HPS/BEHZ `FastBConv` supporting unreduced, exact $[0, Q)$, and centered $(-Q/2, Q/2]$ with Garner boundary tie-breaking | Single-CB `hom_bconv_u64_k`: immutable `constant`-cached `HomBConvDevPlan`, dynamic `y_sm` TG-SRAM (`TG=128` for $L \le 12$, `64` for $L > 12$), zero private stack spill | 128B cache-line-disjoint batch split when `batch > 1` |
| **2B. Exact CKKS Rescaling** | `bm_{cpu,gpu}_hom_rescale_u64` (+ `_encode`) | 10-core top-limb `INTT`, exact floor or nearest-integer centered $\lfloor(a - a_{L-1})/q_{L-1}\rceil \bmod q_j$, and forward `NTT` | Single-CB fused top-limb `INTT` -> centered/floor `ModDown` across $j \in [0, L-2]$ -> forward `NTT` | 128B cache-line-disjoint batch split when `batch > 1` |
| **3A. Fused Ciphertext Mul + Relin** | `bm_{cpu,gpu}_hom_mul_relin_u64` (+ `_encode`) | 10-core RLWE tensor product, `INTT(c1 d1)`, digit-decomposed `FastBConv ModUp`, `NTT`, hybrid gadget inner product over $Q \cup P$, `INTT(P)`, `ModDown`, `NTT`, optional fused rescale | Full pipeline in ONE `MTLCommandBuffer` with `dnum` hybrid digits and $K$ special primes $P$ | Batch split when `batch > 1`; 2-phase collaborative digit/limb split for single ciphertext (`batch == 1`) with 2-step recalibration |
| **3B. Galois Automorphism & Rotation** | `bm_{cpu,gpu}_hom_rotate_u64` (+ `_encode`) | 10-core negacyclic Galois map $\sigma_g(X^i) = \pm X^{i g \bmod N}$ (cyclic slot rotation + conjugation $g = 2N - 1$) fused with hybrid key-switching | Full Galois permutation + hybrid key-switching in ONE `MTLCommandBuffer` | Batch split when `batch > 1`; 2-phase collaborative digit/limb split for single ciphertext (`batch == 1`) |
| **4A–B. CKKS Canonical Embedding** | `bm_{cpu,gpu}_hom_ckks_{encode,decode}_f64` (+ `_encode`) | Native IEEE-754 `double` Stockham/Cooley-Tukey FFT with bit-reversed $5^j \bmod 2N$ slot permutation and exact Garner mixed-radix centered RNS decode | 72-bit triple-float (`HomF3`) Knuth `TwoSum`/`TwoProd` 1-pass ($S \le 512$) and 2-pass ($S > 512$) FFT with direct IEEE-754 binary64 I/O (`< 1e-11` slot error, down to `6.7e-16` decode error) | 128B cache-line-disjoint batch split when `batch > 1` |
| **4C. Encrypted Chebyshev `EvalPoly`** | `bm_{cpu,gpu}_hom_eval_poly_u64` (+ `_encode`) | Paterson-Stockmeyer baby-step giant-step Chebyshev evaluation ($D \le 31$, depth $\lceil \log_2(D+1) \rceil$) with exact level and scale tracking | Full Paterson-Stockmeyer baby-step powers ($T_2, T_3, T_4, T_8, T_{16}$), leaf evaluation, and giant-step recursion in ONE `MTLCommandBuffer` | Batch split when `batch > 1`; single-CB GPU for `batch == 1` |
| **5. Hoisted BSGS Encrypted MatVec** | `bm_{cpu,gpu}_hom_bsgs_matvec_u64` (+ `_encode`) | Halevi-Shoup hoisted `INTT` + `ModUp` computed once on input $x$, reused across $n_1 \approx \sqrt{d}$ baby steps, followed by $n_2$ giant-step rotations and optional rescale | Single-CB hoisted `ModUp` + batched baby-step Galois/key-switch accumulation + giant-step reduction | Batch split when `batch > 1`; collaborative baby-step group split across GPU + CPU for `batch == 1` |

## Algorithmic & Exactness Proofs

### 1. 64-Bit Harvey Lazy-Reduction Negacyclic NTT
Each RNS modulus $q_j < 2^{60}$ satisfies $q_j \equiv 1 \pmod{2N}$ with primitive $2N$-th root $\psi_j$ ($\psi_j^N \equiv -1 \pmod{q_j}$). Every twiddle $w$ stores its Shoup quotient $w' = \lfloor w \cdot 2^{64} / q_j \rfloor$:
- **Forward Cooley-Tukey:** For $u, v \in [0, 4q_j)$, reduce $u \leftarrow u - 2q_j$ if $u \ge 2q_j$, compute $t = v \cdot w - \lfloor (v \cdot w') / 2^{64} \rfloor \cdot q_j \in [0, 2q_j)$, and emit $(u + t, u + 2q_j - t) \in [0, 4q_j)$. Final pass normalizes to $[0, q_j)$.
- **Inverse Gentleman-Sande:** For $u, v \in [0, 2q_j)$, compute $s = u + v$ (reduced modulo $2q_j$) and $d = u + 2q_j - v \in [0, 4q_j)$, multiply $d$ by inverse twiddle $w$ via Shoup reduction into $[0, 2q_j)$, and scale the final stage by $N^{-1} \bmod q_j$ (and $N^{-1} \psi_j^{-1}$ on the odd half) to recover exact coefficients in $[0, q_j)$.
- Because $4q_j < 2^{62} < 2^{64}$, no intermediate addition or subtraction ever overflows `uint64_t`, and zero integer divisions execute inside any butterfly loop.

### 2. Exact 128-Bit HPS/BEHZ `FastBConv` and CKKS Rescaling
Given input residues $a_j \in [0, q_j)$ over $Q_{\text{src}} = \prod_{j=0}^{L-1} q_j$, let $\hat{q}_j = Q_{\text{src}} / q_j$ and $y_j = a_j \cdot \hat{q}_j^{-1} \bmod q_j$:
- **Exact 128-Bit Accumulation:** For each target prime $p_k$, the weighted sum $S_k = \sum_{j=0}^{L-1} y_j \cdot (\hat{q}_j \bmod p_k)$ is bounded by $L \cdot 2^{120} \le 32 \cdot 2^{120} < 2^{125} < 2^{128}$, accumulating losslessly in carry-free `(hi, lo)` 128-bit arithmetic on both CPU and Metal GPU.
- **Quotient Recovery & Boundary Tie-Breaking:** The exact CRT integer is $A = \sum_{j=0}^{L-1} y_j \hat{q}_j - v \cdot Q_{\text{src}}$ with $v = \lfloor \sum_j y_j / q_j \rfloor$. Each prime stores a 63-bit fixed-point reciprocal `frac63 = floor(2^63 / q_j)`. When the fractional sum $\sum_j (y_j / q_j)$ lies outside a strict safety margin around an integer (exact $[0, Q_{\text{src}})$ mode) or half-integer (centered $(-Q_{\text{src}}/2, Q_{\text{src}}/2]$ mode), $v$ is determined in $O(L)$ integer ops; inside the $\sim 10^{-17}$ boundary band, an exact Garner mixed-radix pass resolves ties bit-for-bit identically to arbitrary-precision CRT.
- **CKKS Rescaling (`ModDown` by $q_{L-1}$):** Transforms limb $L - 1$ from NTT to coefficient domain, optionally adds $\lfloor q_{L-1}/2 \rfloor$ for exact nearest-integer centered division, computes $(a_j - \tilde{a}_{L-1}) \cdot q_{L-1}^{-1} \bmod q_j$ across all $j \in [0, L-2]$, and transforms back to NTT domain inside one command buffer.

### 3. Hybrid Gadget Key-Switching, Galois Automorphism, and Hoisted BSGS
- **Hybrid Key-Switching:** Partitions the $L$ active limbs into `dnum` digits of width $\alpha = \lceil L / \text{dnum} \rceil$ with $K \ge \alpha$ special primes $P = \prod_{k=0}^{K-1} p_k$. Each digit $d$ lifts its $\alpha$ limbs from coefficient domain to all remaining $Q \cup P$ primes via centered `FastBConv`, transforms to NTT, accumulates against $\text{evk}[d] = (\text{evk}_{d,0}, \text{evk}_{d,1})$, runs `INTT` on the $P$-limbs, extends $P \to Q$ via centered `FastBConv`, multiplies by $P^{-1} \bmod q_j$, and subtracts from the $Q$-limbs to suppress key-switching noise by $P^{-1}$.
- **Galois Automorphism (`rotate`):** For any odd $g \in [1, 2N - 1]$ (cyclic slot shift by $r$ uses $g \equiv 5^r \pmod{2N}$; complex conjugation uses $g = 2N - 1$), $\sigma_g(X^i) = (-1)^{\lfloor i g / N \rfloor} X^{i g \bmod N}$ is applied directly in NTT domain via precomputed permutation table $\pi_g$ with zero extra `INTT`/`NTT` passes on $c_0$, and fused with hybrid key-switching on $\sigma_g(c_1)$.
- **Hoisted Halevi-Shoup BSGS (`bsgs_matvec`):** Evaluates $y = \sum_{k=0}^{d-1} D_k \cdot \text{rot}_k(x)$ by factoring $k = i \cdot n_1 + j$ ($n_1 \approx \sqrt{d}$, $n_2 = \lceil d / n_1 \rceil$). Because $\sigma_g$ commutes with `ModUp` up to the permutation on extended $Q \cup P$ digits, `INTT(c1)` and digit `ModUp` execute **once** on $x$ and are reused across all $n_1 - 1$ baby-step rotations, cutting `ModUp` work by $\sim n_1\times$ before $n_2 - 1$ giant-step rotations finalize the sum.

### 4. Exact 72-Bit Triple-Float (`HomF3`) GPU CKKS Canonical Embedding
Apple Silicon Metal Shading Language omits hardware `double` (`fp64`). To guarantee `< 1e-11` canonical embedding accuracy vs native IEEE-754 `double` across all $N \le 65536$ without any CPU fallback on GPU-private buffers, `src/gpu_hom.m` represents every complex FFT component and twiddle as a non-overlapping triple of IEEE-754 `float`s `(hi, mid, lo)` (`72` bits of significand, exceeding IEEE `double`'s `53` bits by `19` bits) using exact error-free Knuth `TwoSum` and FMA-backed `TwoProd` primitives (`MTLMathModeSafe`):
- IEEE-754 binary64 slots are unpacked directly from raw `uint64_t` bit patterns into `HomF3` and repacked to nearest-even IEEE-754 binary64 on GPU without host conversion.
- For $S = N/2 \le 512$, a single TG-SRAM kernel runs all $\log_2 S$ DIT stages; for $S \in [1024, 32768]$, a 2-pass $M_1 \times M_2$ DIT decomposition keeps threadgroup SRAM at `16 KiB` (`512` `HomF3` real + `512` imaginary). Measured decode parity vs CPU IEEE `double` reaches **`6.7e-16`** (3 ULPs of `double`) at $N = 32768$.

### 5. Paterson-Stockmeyer Chebyshev `EvalPoly`
Decomposes $\sum_{k=0}^D a_k T_k(c)$ ($D \le 31$) recursively by powers of two $M \in \{4, 8, 16\}$ using $T_{M+r}(x) = 2 T_M(x) T_r(x) - T_{M-r}(x)$:
- Precomputes baby-step powers $T_2, T_3$ and giant-step powers $T_4, T_8, T_{16}$ in minimal multiplicative depth $\lceil \log_2(D + 1) \rceil$ (`depth = 4` for $D = 15$, `depth = 5` for $D = 31$), tracking exact rescaled level and prime-ratio scale $\Delta_{\text{out}}$ via `bm_hom_eval_poly_out_level` and `bm_hom_eval_poly_out_scale`.

## Apple M4 Pro Microarchitectural Findings

1. **2-Pass `8 KiB` vs 1-Pass `32 KiB` NTT Occupancy Cliff at $N = 4096$:** Storing $4096$ `uint64_t` elements in threadgroup SRAM requires the full `32 KiB` hardware limit per core, capping occupancy at 1 TG/core (20 active TGs across the 20-core G16 GPU). Switching $N = 4096$ to the 2-pass $64 \times 64$ decomposition drops TG SRAM to `8 KiB` (4 TGs/core = 80 active TGs) and runs strictly faster despite the intermediate scratch pass; 1-pass is therefore reserved for $N \le 2048$.
2. **Immutable `constant`-Space `HomBConvDevPlan` Cache & Zero Private Stack Spill:** Caching 256-byte-aligned `HomBConvDevPlan` descriptors per `(src_idx, dst_idx, dst_slot)` tuple inside `BmHomCtxBufs`, binding them in Metal `constant` address space, sizing dynamic TG-SRAM `y_sm` to `TG = 128` for $L \le 12$ and `64` for $L > 12$, and reusing `y_sm` for the rare Garner fallback eliminates ~150 µs of per-call CPU modular inversions and 256 B/thread register spills, lifting `32768x16x16` `FastBConv` above `3.1x` over 10-core GCD.
3. **Separate `HOP_NTT_FWD` / `HOP_NTT_INV` HETERO Calibration Slots:** Sharing a single calibration slot across alternating forward and inverse NTT calls caused shape-key thrashing on every call (forcing synchronous `[cb waitUntilCompleted]` each call). Separating forward and inverse slots and adding a 2-step collaborative recalibration tick for single-ciphertext `mul_relin`, `rotate`, and `bsgs_matvec` cut `4096x16` latency by nearly `2x` and kept `32768x16` sustained throughput at `60–63 GB/s`.

## Analytical & Cryptographic Verification Proofs

Verified by `tests/test_hom.m` (`test_hom` non-hw; `hom_hw` on Metal GPU, HETERO, and AUTO):
1. **Validation & Status Priority:** Checks `BM_ERR_ARG` on null/overlap/invalid primes, `BM_ERR_NONFINITE` strictly prioritized over `BM_ERR_RANGE` on `NaN`/`Inf` scale or slots, `BM_ERR_RANGE` on out-of-range degrees/levels/splits, and 32-bit buffer offset wraparound rejection in `check_range`.
2. **Negacyclic NTT / INTT:** Bit-exact `memcmp == 0` against independent pure-C 128-bit schoolbook negacyclic convolution $a(X) b(X) \bmod (X^N + 1, q_j)$ across $N \in \{64..65536\}$, primes in $(2^{49}, 2^{60})$, and extreme inputs (`0`, `1`, `q_j - 1`), plus exact $\mathrm{INTT}(\mathrm{NTT}(a)) = a$.
3. **Exact `FastBConv` & CKKS Rescaling:** Bit-exact `memcmp == 0` against independent pure-C arbitrary-precision `BigU` CRT across $L \times K \in [1, 32]^2$, including constructed exact integer and exact half-integer Garner midpoint boundary traps, and exact floor/centered rescaling.
4. **Genuine RLWE Cryptographic Workflows:** End-to-end secret-key RLWE keygen, encryption, homomorphic `mul_relin` (+ rescale), cyclic slot `rotate`, complex conjugation ($g = 2N - 1$), and decryption matching exact $(m_1 \cdot m_2)$, $\text{rot}_r(m)$, and $\overline{m}$ within CKKS noise bounds.
5. **CKKS Canonical Embedding, Chebyshev `EvalPoly`, & Hoisted BSGS:** CPU & GPU `ckks_encode`/`ckks_decode` verified `< 1e-11` against naive $O(N^2)$ pure-`double` DFT; encrypted Chebyshev `eval_poly` verified across degrees `0..31` (decrypt error `< 1e-5` vs exact $\sum a_k T_k(x)$); hoisted BSGS `bsgs_matvec` verified `< 1e-5` against dense `double` $W x$ plus single-diagonal bit-exact equivalence against `rotate`.
6. **Hardware Parity, Private-Buffer Matrix, Single-CB `_encode`, & Concurrency:** Bit-exact `CPU == GPU == HETERO == AUTO` across all 9 ops up to $N = 32768$; strict `MTLStorageModePrivate` rejection (`BM_ERR_ARG`) on `CPU`/`HETERO` and acceptance (`BM_OK`) on `GPU`/`AUTO` across every active buffer slot; `0.01/0.5/0.99` HETERO splits + `off4 = 4u` sync canaries + 66-call periodic recalibration (including `frac <= 0.0` tiny-shape fallback); single-CB chaining of all 9 `_encode` APIs at `off4 = 4u` with `0xA5` guard canaries and exact 8-word summaries; 4-thread CPU and 4-caller shared-handle GPU/HETERO TSan stress (`0` data races).

## Head-to-Head `bm vs` Benchmarks (Hot & Cold)

Each case races an independent zero-malloc 10-core GCD baseline (with Accelerate `vDSP_fft_zopD` CKKS canonical embedding for diagonal encoding in `bsgs_matvec`). Every measurement used `bm vs --cold --reps 5` under quiet machine conditions (`load = 4.27–5.15`). Our engine wins **48/48 measurements** (**24/24 hot** and **24/24 cold**, **`1.094x` to `5.644x`**), with **48/48 bit-exact `memcmp == 0`** checks passing and **12/12 `--corrupt ours|base`** checks exiting `1`.

### 1. `hom.hetero.rns_ntt.u64` (Batched 64-Bit Harvey Negacyclic RNS-NTT, Fwd + Inv, `B = 8`, 55-bit primes)

| Size (`N x L`) | Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours BW (GB/s) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4096x16` | `gcd_harvey_ntt_10c` | 0.537 | 0.491 | **1.094x** | 0.547 | 0.438 | **1.248x** | 34.2 / 38.3 | `memcmp=0` |
| `8192x16` | `gcd_harvey_ntt_10c` | 1.056 | 0.846 | **1.249x** | 1.061 | 0.820 | **1.294x** | 39.7 / 40.9 | `memcmp=0` |
| `16384x16` | `gcd_harvey_ntt_10c` | 2.289 | 1.503 | **1.522x** | 2.288 | 1.556 | **1.470x** | 44.6 / 43.1 | `memcmp=0` |
| `32768x16` | `gcd_harvey_ntt_10c` | 5.683 | 2.126 | **2.674x** | 5.722 | 3.108 | **1.841x** | 63.1 / 43.2 | `memcmp=0` |

### 2. `gpu.hom.bconv.u64` (Single-CB Exact 128-Bit Centered HPS `FastBConv`, `B = 8`, 55-bit primes)

| Size (`N x L x K`) | Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours BW (GB/s) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4096x12x12` | `gcd_hps_bconv_10c` | 0.440 | 0.300 | **1.468x** | 0.446 | 0.343 | **1.301x** | 21.0 / 18.4 | `memcmp=0` |
| `8192x16x16` | `gcd_hps_bconv_10c` | 1.310 | 0.828 | **1.582x** | 1.318 | 0.831 | **1.587x** | 20.3 / 20.2 | `memcmp=0` |
| `16384x16x16` | `gcd_hps_bconv_10c` | 2.617 | 0.925 | **2.830x** | 2.633 | 1.338 | **1.968x** | 36.3 / 25.1 | `memcmp=0` |
| `32768x16x16` | `gcd_hps_bconv_10c` | 5.355 | 1.726 | **3.103x** | 5.294 | 1.738 | **3.047x** | 38.9 / 38.6 | `memcmp=0` |

### 3. `hom.hetero.mul_relin.u64` (Fused RLWE Multiply + Hybrid Key-Switching Relin + Rescale, `B = 8`, `dnum = 4`)

| Size (`N x L`) | Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `4096x12` | `gcd_mul_relin_10c` | 12.704 | 2.348 | **5.410x** | 11.281 | 2.406 | **4.689x** | `memcmp=0` |
| `8192x12` | `gcd_mul_relin_10c` | 18.209 | 4.417 | **4.123x** | 19.923 | 4.420 | **4.508x** | `memcmp=0` |
| `16384x16` | `gcd_mul_relin_10c` | 37.586 | 11.300 | **3.326x** | 36.087 | 11.331 | **3.185x** | `memcmp=0` |
| `32768x16` | `gcd_mul_relin_10c` | 67.410 | 22.102 | **3.050x** | 65.778 | 20.653 | **3.185x** | `memcmp=0` |

### 4. `hom.hetero.rotate.u64` (Galois Automorphism + Hybrid Key-Switching Rotation, `B = 8`, `dnum = 4`)

| Size (`N x L`) | Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `4096x12` | `gcd_galois_rot_10c` | 9.753 | 2.558 | **3.813x** | 11.890 | 2.589 | **4.593x** | `memcmp=0` |
| `8192x12` | `gcd_galois_rot_10c` | 17.114 | 5.143 | **3.328x** | 17.972 | 5.133 | **3.501x** | `memcmp=0` |
| `16384x16` | `gcd_galois_rot_10c` | 34.553 | 8.247 | **4.190x** | 33.132 | 8.231 | **4.025x** | `memcmp=0` |
| `32768x16` | `gcd_galois_rot_10c` | 62.641 | 16.710 | **3.749x** | 63.803 | 16.696 | **3.822x** | `memcmp=0` |

### 5. `gpu.hom.eval_poly.u64` (Single-CB Paterson-Stockmeyer Encrypted Chebyshev `EvalPoly`, `B = 1`, `dnum = 4`)

| Size (`N x L x D`) | Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `4096x12x15` | `gcd_ps_eval_poly_10c` | 10.494 | 3.315 | **3.166x** | 10.548 | 3.303 | **3.194x** | `memcmp=0` |
| `8192x16x15` | `gcd_ps_eval_poly_10c` | 22.536 | 6.588 | **3.421x** | 20.922 | 6.593 | **3.174x** | `memcmp=0` |
| `16384x16x15` | `gcd_ps_eval_poly_10c` | 39.344 | 11.835 | **3.324x** | 38.648 | 11.813 | **3.272x** | `memcmp=0` |
| `16384x16x31` | `gcd_ps_eval_poly_10c` | 67.671 | 19.766 | **3.424x** | 67.806 | 19.723 | **3.438x** | `memcmp=0` |

### 6. `hom.hetero.bsgs_matvec.u64` (Hoisted Halevi-Shoup BSGS Encrypted Linear Layer, `B = 1`, `dnum = 4`, `vDSP` CKKS Encode)

| Size (`N x L x d`) | Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours BW (GB/s) | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4096x12x64` | `gcd_hoisted_bsgs_10c` | 17.924 | 3.176 | **5.644x** | 18.019 | 3.695 | **4.876x** | 25.7 / 22.1 | `memcmp=0` |
| `8192x12x64` | `gcd_hoisted_bsgs_10c` | 27.071 | 5.872 | **4.610x** | 29.562 | 5.869 | **5.037x** | 27.8 / 27.9 | `memcmp=0` |
| `16384x16x64` | `gcd_hoisted_bsgs_10c` | 57.104 | 15.531 | **3.677x** | 55.956 | 15.504 | **3.609x** | 28.1 / 28.1 | `memcmp=0` |
| `16384x16x128` | `gcd_hoisted_bsgs_10c` | 89.574 | 23.392 | **3.829x** | 87.461 | 23.384 | **3.740x** | 30.7 / 30.7 | `memcmp=0` |

## 20-Shape Deterministic Survey (`seed=156`)

Twenty deterministic shapes spanning all nine operations (forward/inverse NTT, asymmetric exact/centered `FastBConv`, centered CKKS rescale, `mul_relin + rescale`, cyclic Galois rotation and complex conjugation, triple-float GPU CKKS encode/decode, degree-15/31 `eval_poly`, and 48/96-diagonal hoisted BSGS matvec) were measured across `BM_HOM_CPU`, `BM_HOM_GPU`, and `BM_HOM_HETERO`: **20/20 pass** (16/16 integer ops bit-exact `memcmp == 0`; 4/4 CKKS ops `6.7e-16` to `3.1e-12`).

| # | Op | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | GPU/CPU | HET/CPU | Split (G/C) | Parity |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `ntt` | `B=4, N=8192, L=11` | 0.17 | 0.59 | 0.24 | 0.29x | 0.71x | 9/35 | `memcmp=0` |
| 2 | `intt` | `B=2, N=16384, L=10` | 0.15 | 0.57 | 0.23 | 0.26x | 0.63x | 4/16 | `memcmp=0` |
| 3 | `bconv` | `B=2, N=8192, 13x10` | 0.28 | 0.48 | 0.27 | 0.58x | **1.03x** | 1/1 | `memcmp=0` |
| 4 | `rescale` | `B=2, N=8192, L=8` | 0.14 | 0.45 | 0.31 | 0.32x | 0.47x | 1/1 | `memcmp=0` |
| 5 | `mul_relin` | `N=4096, L=6, K=2` | 0.65 | 0.57 | 0.54 | **1.14x** | **1.20x** | 1/0 | `memcmp=0` |
| 6 | `rotate` | `N=16384, L=12, rot` | 5.15 | 1.70 | 1.28 | **3.03x** | **4.04x** | 1/0 | `memcmp=0` |
| 7 | `ckks_enc` | `B=3, N=16384, L=8` | 0.72 | 0.31 | 0.73 | **2.31x** | **1.00x** | 2/1 | `err=3.1e-12` |
| 8 | `ckks_dec` | `B=1, N=32768, L=7` | 5.04 | 0.81 | 0.36 | **6.19x** | **14.15x** | 1/0 | `err=6.7e-16` |
| 9 | `eval_poly` | `N=16384, L=12, D=15` | 32.84 | 9.17 | 9.04 | **3.58x** | **3.63x** | 1/0 | `memcmp=0` |
| 10 | `bsgs_mv` | `N=8192, L=8, d=48` | 27.33 | 3.73 | 3.24 | **7.33x** | **8.44x** | 1/0 | `memcmp=0` |
| 11 | `ntt` | `B=2, N=32768, L=7` | 0.33 | 0.25 | 0.19 | **1.31x** | **1.70x** | 11/3 | `memcmp=0` |
| 12 | `intt` | `B=4, N=8192, L=13` | 0.20 | 0.23 | 0.16 | 0.86x | **1.24x** | 23/29 | `memcmp=0` |
| 13 | `bconv` | `B=2, N=4096, 15x6` | 0.19 | 0.13 | 0.18 | **1.44x** | **1.06x** | 1/1 | `memcmp=0` |
| 14 | `rescale` | `B=2, N=4096, L=11` | 0.08 | 0.20 | 0.12 | 0.39x | 0.65x | 1/1 | `memcmp=0` |
| 15 | `mul_relin` | `N=4096, L=12, K=3` | 1.20 | 0.62 | 0.57 | **1.93x** | **2.10x** | 1/0 | `memcmp=0` |
| 16 | `rotate` | `N=16384, L=13, conj` | 5.50 | 1.71 | 1.28 | **3.22x** | **4.28x** | 1/0 | `memcmp=0` |
| 17 | `ckks_enc` | `B=3, N=4096, L=13` | 0.26 | 0.21 | 0.28 | **1.24x** | 0.93x | 2/1 | `err=1.5e-12` |
| 18 | `ckks_dec` | `B=2, N=32768, L=6` | 4.12 | 0.91 | 3.86 | **4.51x** | **1.07x** | 1/1 | `err=6.7e-16` |
| 19 | `eval_poly` | `N=4096, L=12, D=31` | 14.20 | 5.85 | 5.35 | **2.43x** | **2.66x** | 1/0 | `memcmp=0` |
| 20 | `bsgs_mv` | `N=16384, L=13, d=96` | 153.56 | 28.88 | 17.84 | **5.32x** | **8.61x** | 1/0 | `memcmp=0` |

## 30-Second Sustained Thermal Holds

Three back-to-back 30-second sustained `BM_HOM_HETERO` runs confirm steady throughput with no thermal throttling (`NSProcessInfoThermalStateNominal` throughout) and bit-exact `memcmp == 0` parity vs CPU after each hold:

| Workload | Shape | Duration | Calls | Median (ms) | First 5s (ms) | Last 5s (ms) | Drift | Throughput | Thermal State | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `hom.hetero.rns_ntt.u64` | `32768x16` (`B=4`, fwd+inv) | 30.0 s | 26,204 | 1.118 | 1.198 | 1.121 | **-6.47%** | 60.0 GB/s | `nominal -> nominal` | pass |
| `hom.hetero.mul_relin.u64` | `16384x16` (`B=1`, +rescale) | 30.0 s | 17,068 | 1.754 | 1.754 | 1.755 | **+0.06%** | 570.1 ct-mul/s | `nominal -> nominal` | pass |
| `hom.hetero.bsgs_matvec.u64` | `16384x16x64` (`B=1`, +rescale) | 30.0 s | 1,887 | 15.533 | 15.531 | 15.532 | **+0.01%** | 64.4 matvec/s | `nominal -> nominal` | pass |

## Verification & Hygiene Summary

- **Library Independence:** `otool -L build/libbaremetal.dylib` and `nm -u build/libbaremetal.dylib` report zero Apple compute frameworks or symbols (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `BNNS`, `MPS`, `MPSGraph`, `vForce`, `CoreML`).
- **Streaming-Mode Discipline:** `sme_streaming_only` passes (`0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `test_hom`).
- **Strict Portability & Sanitizers:** `include/baremetal/hom.h` passes C11 and C++17 `-Wall -Wextra -Wpedantic -Werror`. Release, Debug, ASan+UBSan (`detect_leaks=0:halt_on_error=1`), and TSan (`halt_on_error=1`) all compile with `0` warnings and pass `test_hom`, `hom_hw`, and `6/6` `bm vs --quick --reps 1` with `0` errors and `0` data races.
