# Baremetal Sequence DP, CTC, Soft-DTW, HMM/CRF & Beam Decoding (`seq`)

Whole-machine baremetal sequence dynamic programming and structured prediction engine (`include/baremetal/seq.h`, `src/cpu_seq.c`, `src/gpu_seq.m`) targeting Apple Silicon with **zero Apple compute framework dependencies** inside `libbaremetal.dylib` (zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML` imports).

**Measured Hardware:** Apple M4 Pro (`Mac16,7`), 10 P-cores + 4 E-cores, 20-core G16 Metal GPU (`applegpu_g16s`), **24 GiB** LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references), macOS 27.2 (`26B123`), Apple clang 21.

---

## 1. Architecture & Mathematical Contracts

The `seq` subsystem exposes pure-C11 host APIs (`bm_cpu_seq_*`), blocking GPU / CPU / AUTO / unified-memory heterogeneous APIs (`bm_gpu_seq_*`), and composable single-command-buffer Metal encoders (`bm_gpu_seq_*_encode`) across four algorithm families:

### 1.1 Exact Log-Domain CTC Loss & Fused Gradient
- **Formulation:** Given batched logits (or pre-normalized log-probabilities) `logits[B x T x V]`, input lengths `in_lens[B]`, targets `targets[B x L_max]` with `target_lens[B]`, and `blank_id`, expands each target into the `S = 2L + 1` interleaved blank/label trellis with mandatory blank separation between consecutive repeated tokens (`targets[l] == targets[l - 1]` forbids the `s - 2 -> s` skip). Computes exact forward `alpha`, backward `beta`, negative log-likelihood `loss[b] = -log_z[b]`, and fused gradient `dlogits[b, t, v] = p[b, t, v] - sum_{s: label(s)=v} exp(alpha[t, s] + beta[t, s] - log_z)` (or `-sum exp(...)` when `input_is_log_probs != 0`).
- **Edge Cases:** Zero-length targets (`L_b = 0`) sum the all-blank path; impossible lengths (`T_b < L_b + repeats`) emit `0.0` loss and zero gradient when `zero_infinity != 0` (`+INFINITY` loss otherwise).
- **GPU & CPU Execution:**
  - **20-core Metal GPU (`MTLMathModeSafe`):** Pass 0 validates per-sequence metadata; Pass 1 fuses `float4` log-softmax + target emission gather + `p` write into `dlogits` using a single-pass register-cached path for `V <= 4096` (1 DRAM read and 1 `exp()` per element) with split `smax_buf[8]`/`ssum_buf[8]` threadgroup reductions; Pass 2 runs TG-SRAM-resident `alpha`/`beta` (`L_max <= 512`) with canonical unique-label chains (`first_pos`/`next_same`) for race-free parallel gradient subtraction, falling back to device-backed `seq_ctc_fb_gen` for arbitrary `L_max > 512`.
  - **10-core NEON CPU (`src/cpu_seq.c`):** Normal-mode ARM64 NEON (`< 1 ULP` polynomial `neon_exp_f32x4`, zero SVE outside streaming) batch-parallel across 10 P-cores over the persistent pool (`<= 32 MiB` global scratch cap with `__attribute__((destructor))` cleanup).
- **Gradient Proof:** Verified in `tests/test_seq.m` against both an independent pure-`double` analytical forward-backward reference (`rel_l2 < 1e-5` on `loss`, `< 1e-4` on `dlogits`) and central finite differences (`h = 1e-6` in pure `double`, `rel_l2 <= 2e-5` across raw logits, pre-normalized log-probs, repeated consecutive labels, zero-length targets, and padded sequences).

### 1.2 Exact Anti-Diagonal Wavefront Soft-DTW & Hard DTW
- **Formulation:** Computes pairwise squared Euclidean costs `C[i, j] = ||X[i] - Y[j]||^2`, forward DP table `R[i, j] = C[i, j] + min_gamma(R[i-1, j], R[i, j-1], R[i-1, j-1])` with `min_gamma(a, b, c) = -gamma * log(exp(-a/gamma) + exp(-b/gamma) + exp(-c/gamma))` for `gamma > 0` (and exact hard `min` with deterministic `(diag, up, left)` tie-breaking when `gamma == 0`), and reverse adjoint alignment matrix `E[i, j] = dR / dC[i, j]` yielding `dX[i, d] = sum_j 2 E[i, j] (X[i, d] - Y[j, d])` and `dY[j, d] = sum_i 2 E[i, j] (Y[j, d] - X[i, d])`.
- **GPU & CPU Execution:**
  - **GPU:** Forward-only (`min(N, M) <= 1024`) keeps a 3-diagonal TG-SRAM ring buffer with **0 DRAM DP traffic**. Forward+backward stores 16x16-tiled costs directly in contiguous anti-diagonal layout `C_diag`, runs forward and reverse wavefronts in the 3-diagonal TG ring buffer writing coalesced `E_diag` over dead `R_diag`, unpacks `E_diag -> E_row`, and computes `dX` and `dY` with coalesced TG-tiled kernels (`seq_sdtw_grad_x`, `seq_sdtw_grad_y`). Arbitrary `min(N, M) > 1024` dispatches to `seq_sdtw_dp_diag_gen`.
  - **CPU:** 4-wide NEON squared-distance + anti-diagonal/row-banded DP and adjoint sweep across 10 P-cores.
- **Gradient Proof:** Verified in `tests/test_seq.m` against pure-`double` forward/adjoint DP (`rel_l2 < 1e-5` on `dist`, `< 1e-4` on `dX`, `dY`), exact `gamma == 0` hard DTW subgradients, and central finite differences on every element of `dX` and `dY` (`h = 1e-6` in pure `double`, `rel_l2 <= 2e-5`).

### 1.3 Exact Batched Linear-Chain CRF / HMM Forward-Backward & Viterbi
- **Formulation:** Given `emit[B x T x K]`, `trans[K x K]`, optional `start_trans[K]`, `end_trans[K]`, and `seq_lens[B]`, computes:
  - **Viterbi:** Maximum-scoring state sequence `path[B x T]` (`int32_t`, `-1` past `seq_lens[b]`) and `best_score[B]` with deterministic lowest-state tie-breaking.
  - **CRF Forward-Backward:** Exact log-partition `log_z[B]`, normalized node marginals `node_marg[B x T x K]` (`sum_k node_marg[b, t, k] == 1`), and edge-transition marginal sums `trans_marg[K x K] = d(sum_b log_z[b]) / d(trans)`.
- **Numerical & GPU Design:**
  - Precomputes column-shifted `a_col`, row-shifted `a_row_t`, and `a_exp_max` once per call (`seq_crf_prep_trans`) with exact log-domain fallback whenever `acc <= 1e-20` or transition dynamic range exceeds `30`.
  - Parenthesizes forward/backward updates (`ma + ((em + col_max) + log(acc))`, `mb + (row_max + log(acc))`) and transition-factor exponents (`((eb + mapv) - log_z) + a_max`) on both CPU and GPU to prevent large-offset precision loss at `T = 512..1024` (cutting `trans_marg` relative error by 50x to `1.5e-6..5.3e-5`, outperforming Accelerate on all four benchmark shapes).
  - Three specialized GPU tiers: `K <= 32` (`seq_crf_fb_tg32` / `seq_viterbi_tg32`: 2 batch items per 64-thread TG, zero time-loop barriers, zero stack spills), `32 < K <= 128` (`seq_crf_fb_b4` / `seq_viterbi_b4`: 4 batch items in lockstep per TG, only 2 barriers per CRF step and 1 per Viterbi step across 4 items, dynamic 16B-aligned TG matrix staging for `K <= 64`), and `K > 128` (`seq_crf_fb_gen` / `seq_viterbi_gen`). Transition marginals use a split-F 32x32 TG-tiled GEMM (`seq_crf_tm_gemm`) followed by exact TwoSum reduction (`seq_crf_tm_reduce`).

### 1.4 Exact Batched CTC Greedy & Prefix Beam Search
- **Formulation:** Performs exact CTC prefix beam search merging blank/non-blank probabilities `(p_b, p_nb)` over identical collapsed prefixes via `logaddexp`, supporting `beam_width` `1..32`, `top_k <= beam_width`, optional `prune_top_m`, and deterministic lexicographic tie-breaking.
- **GPU & CPU Execution:** Pass 1 (`seq_beam_topk_f32`) fuses `float4` log-softmax with an 8-bank per-simdgroup 64-bin quantile histogram for exact top-`M` (`M = min(V - 1, max(2 * beam_width, 16))`) non-blank selection with exact dense-tie fallback. Pass 2 (`seq_beam_expand_f32`) expands and merges prefixes in TG SRAM with a compact parent-pointer trie and TG-cached candidate scores (`cand_sc[1056]`). Verified against an exhaustive brute-force exact CTC prefix summation on small `(T, V)` in `tests/test_seq.m`.

### 1.5 Whole-Machine `BM_SEQ_HETERO`, Private Buffers & Composable `_encode`
- **128B Disjoint Batch Split:** `BM_SEQ_HETERO` splits batch dimension `B` across the 20-core Metal GPU `[0, g)` and 10 NEON P-cores `[g, B)` using `cacheline_step_u64` (`lcm` across every active output stride) and aligned `max_gpu = ((B - step) / step) * step`, eliminating GPU/CPU false sharing on unified memory. Shape-key-aware `cal_wait` (`tr->key != key || tr->calls < 4u`) recalibrates automatically across shape changes; `bm_gpu_seq_set_split()` pins explicit fractions `(0, 1)`.
- **Private-Buffer Safety:** Every active buffer slot is checked for `MTLStorageModePrivate`: strictly rejected (`BM_ERR_ARG`) under `BM_SEQ_CPU` and `BM_SEQ_HETERO`, and fully supported — including `B == 1`, `T == 1`, `N == 1`, `K == 1` with zero CPU shortcutting — under `BM_SEQ_GPU`, `BM_SEQ_AUTO`, and every `_encode` API.
- **Composable `_encode` & `MTLSharedEvent` Scratch Pool:** All five `_encode` APIs pre-validate descriptors, buffer ranges, overlap, `maxTotalThreadsPerThreadgroup`, and pre-allocate all private scratch **before** opening any `MTLComputeCommandEncoder` on the caller's command buffer. Scratch slots are recycled via per-slot `MTLSharedEvent` signaling with **zero `[cb addCompletedHandler:...]`** callbacks.

| `_encode` API | Output Buffer(s) | Exact Documented Bytes Written (0xA5 Canary Immediately After) |
| --- | --- | --- |
| `bm_gpu_seq_ctc_loss_grad_f32_encode` | `loss_buf`, optional `dlogits_buf` | `B * 4`, `B * T * V * 4` |
| `bm_gpu_seq_soft_dtw_f32_encode` | `dist_buf`, optional `dx_buf`, `dy_buf` | `B * 4`, `B * N * D * 4`, `B * M * D * 4` |
| `bm_gpu_seq_viterbi_f32_encode` | `path_buf`, `best_score_buf` | `B * T * 4`, `B * 4` |
| `bm_gpu_seq_crf_f32_encode` | `log_z_buf`, optional `node_marg_buf`, `trans_marg_buf` | `B * 4`, `B * T * K * 4`, `K * K * 4` |
| `bm_gpu_seq_ctc_beam_search_f32_encode` | `out_tokens_buf`, `out_lens_buf`, `out_scores_buf` | `B * top_k * max_out_len * 4`, `B * top_k * 4`, `B * top_k * 4` |

---

## 2. Engine Shootout: `CPU` vs `GPU` vs `HETERO` vs `AUTO`

Measured on M4 Pro (`Mac16,7`) with pre-allocated `MTLResourceStorageModeShared` buffers and median latency across timed repeats after warmup (`HETERO`/`AUTO` calibrated over 6 warmup calls). Note: CRF+Viterbi shootout times two consecutive blocking API calls (`bm_gpu_seq_crf_f32` + `bm_gpu_seq_viterbi_f32`); single-CB `_encode` chaining is timed in Section 3 (`1.48 ms` on `64x512x32`, `12.60 ms` on `64x512x128`).

### 2.1 Fused CTC Loss + Gradient (`B x T x L x V`)

| Shape (`B x T x L x V`) | `CPU` (10P NEON) | `GPU` (20c G16) | `HETERO` | `AUTO` | Best Rate (`GCUPS` / `GB/s`) | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `32x256x64x64` | 0.855 ms | 1.944 ms* | **0.856 ms** | 1.028 ms | 1.23 GCUPS / 4.9 GB/s | 37,392 seq/s |
| `64x512x128x128` | 5.870 ms | 2.027 ms | **1.763 ms** | 1.800 ms | 4.78 GCUPS / 19.0 GB/s | 36,304 seq/s |
| `128x512x128x256` | 11.452 ms | 3.963 ms | **2.811 ms** | 2.813 ms | 5.99 GCUPS / 47.7 GB/s | 45,536 seq/s |
| `32x512x256x1024` | 7.594 ms | 3.023 ms | 2.902 ms | **2.891 ms** | 2.90 GCUPS / 46.2 GB/s | 11,026 seq/s |
| `64x512x128x1024` | 7.758 ms | 3.686 ms | **3.081 ms** | 3.090 ms | 2.73 GCUPS / 87.1 GB/s | 20,771 seq/s |
| `64x256x64x4096` | 6.201 ms | **3.404 ms** | 3.518 ms | 3.527 ms | 0.62 GCUPS / **157.7 GB/s** | 18,800 seq/s |

\*Steady-state `GPU` latency on `32x256x64x64` in 3-sweep `bm vs` below is **0.663 ms** (`6.33 GB/s`, `48,234 seq/s`); the first shootout sample reflected cold GPU clock ramp immediately following sanitizer execution.

### 2.2 Soft-DTW Forward + Backward (`B x N x M x D`, `gamma = 1.0`)

| Shape (`B x N x M x D`) | `CPU` (10P NEON) | `GPU` (20c G16) | `HETERO` | `AUTO` | Best Rate (`GCUPS`) | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `64x256x256x16` | 4.384 ms | 2.803 ms | **1.916 ms** | 1.927 ms | 2.19 GCUPS | 33,396 seq/s |
| `128x256x256x32` | 11.300 ms | 5.723 ms | **4.114 ms** | 4.126 ms | 2.04 GCUPS | 31,114 seq/s |
| `64x512x512x32` | 22.382 ms | 10.646 ms | **7.993 ms** | 8.068 ms | 2.10 GCUPS | 8,007 seq/s |
| `128x512x512x16` | 30.191 ms | 17.592 ms | **11.989 ms** | 12.200 ms | **2.80 GCUPS** | 10,676 seq/s |
| `32x1024x1024x16` | 34.843 ms | 18.451 ms | **16.845 ms** | 16.903 ms | 1.99 GCUPS | 1,900 seq/s |
| `32x1024x1024x32` | 47.753 ms | 21.093 ms | 17.181 ms | **16.728 ms** | 1.95 GCUPS | 1,863 seq/s |

### 2.3 Linear-Chain CRF Marginals + Viterbi (`B x T x K`, Two Blocking Calls)

| Shape (`B x T x K`) | `CPU` (10P NEON) | `GPU` (20c G16) | `HETERO` | `AUTO` | Best Rate (`G-trans/s`) | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `64x512x32` | 2.695 ms | 2.088 ms | **2.048 ms** | 2.049 ms | 16.07 G-trans/s | 30,650 seq/s |
| `128x512x64` | 13.551 ms | 7.869 ms | **7.701 ms** | 7.708 ms | **34.11 G-trans/s** | 16,265 seq/s |
| `64x1024x64` | 14.527 ms | 14.663 ms | **13.673 ms** | 13.740 ms | 18.31 G-trans/s | 4,365 seq/s |
| `64x512x128` | 22.319 ms | 17.552 ms | 16.722 ms | **16.578 ms** | 30.59 G-trans/s | 3,646 seq/s |

### 2.4 CTC Prefix Beam Search (`B x T x V x beam_width`, `top_k = 1`)

| Shape (`B x T x V x W`) | `CPU` (10P NEON) | `GPU` (20c G16) | `HETERO` | `AUTO` | Best Rate (`GB/s`) | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `64x256x1024x8` | 7.055 ms | 5.242 ms | 4.058 ms | **4.021 ms** | 16.5 GB/s | 15,770 seq/s |
| `128x256x2048x8` | 15.213 ms | 8.735 ms | **6.218 ms** | 6.305 ms | 43.2 GB/s | 20,586 seq/s |
| `64x512x4096x8` | 21.783 ms | 12.966 ms | 10.004 ms | **10.002 ms** | **53.7 GB/s** | 6,397 seq/s |
| `64x256x8192x16` | 32.722 ms | 16.591 ms | **13.957 ms** | 14.022 ms | 38.5 GB/s | 4,586 seq/s |

---

## 3. Head-to-Head `bm vs` Benchmarks (M4 Pro, 3-Sweep Hot & `--cold`)

All 6 cases pre-allocate every baremetal, Apple `MPSGraph` (`L1`/`L0`/`exL1`/`exL0` + symmetric `.ev` shared-event wait), `Accelerate` (`vDSP`/`vForce`/`cblas_sgemv`/`cblas_sgemm`) + 10-core `GCD`, plain 10-core `GCD`, and 1-thread baseline buffer strictly outside timing (zero `malloc`/`free` and zero redundant-pass work inside timed loops). Every case verifies **100% of output elements** on both sides with strict `&&` checks against independent pure-`double` references (**24/24 hot + 24/24 cold `check=pass`**) and exits `rc = 1` across **12/12 `--corrupt ours|base`** probes.

On every shape, Apple's `Accelerate + 10-core GCD` (`accel.gcd`) beat `MPSGraph` (whose loop-encoded MLIR graphs incur per-timestep dispatch overhead) and was automatically selected as the fastest passing baseline (`base`). Fastest passing `MPSGraph` trial times are reported alongside `accel.gcd` for full transparency.

| Case | Shape | Fastest Base | Base Hot | Ours Hot | **Hot Ratio** | Sweep Range | Cold Ratio | Fastest `MPSGraph` Trial (vs Ours) | Check |
| --- | --- | --- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `gpu.seq.ctc.f32` | `32x256x64x64` | `accel.gcd` | 1.907 ms | 0.663 ms | **2.88x** | 2.87–2.88x | 2.82x | 35.18 ms (**53.0x**) | pass |
| `gpu.seq.ctc.f32` | `64x512x128x128` | `accel.gcd` | 13.131 ms | 2.047 ms | **6.42x** | 6.41–6.46x | 6.34x | 640.2 ms (**312.8x**) | pass |
| `gpu.seq.ctc.f32` | `32x512x256x1024` | `accel.gcd` | 13.941 ms | 3.039 ms | **4.59x** | 4.58–4.60x | 4.59x | 645.7 ms (**212.5x**) | pass |
| `gpu.seq.ctc.f32` | `64x256x64x4096` | `accel.gcd` | 7.619 ms | 3.393 ms | **2.25x** | 2.23–2.28x | 2.24x | 69.91 ms (**20.6x**) | pass |
| `seq.hetero.ctc.f32` | `64x512x128x128` | `accel.gcd` | 13.263 ms | 1.798 ms | **7.38x** | 7.29–7.67x | 7.45x | 643.2 ms (**357.8x**) | pass |
| `seq.hetero.ctc.f32` | `128x512x128x256` | `accel.gcd` | 25.644 ms | 2.784 ms | **9.21x** | 9.04–9.42x | **9.26x** | 1,373 ms (**493.1x**) | pass |
| `seq.hetero.ctc.f32` | `64x512x128x1024` | `accel.gcd` | 15.264 ms | 3.165 ms | **4.82x** | 4.43–4.93x | 4.70x | 657.3 ms (**207.7x**) | pass |
| `seq.hetero.ctc.f32` | `64x256x64x4096` | `accel.gcd` | 7.904 ms | 3.572 ms | **2.21x** | 2.20–2.23x | 2.14x | 70.16 ms (**19.6x**) | pass |
| `gpu.seq.soft_dtw.f32` | `64x256x256x16` | `accel.gcd` | 12.421 ms | 2.714 ms | **4.58x** | 4.57–4.68x | 4.56x | 560.3 ms (**206.4x**) | pass |
| `gpu.seq.soft_dtw.f32` | `128x256x256x32` | `accel.gcd` | 23.094 ms | 5.706 ms | **4.05x** | 4.04–4.05x | 4.05x | 1,164 ms (**204.0x**) | pass |
| `gpu.seq.soft_dtw.f32` | `64x512x512x32` | `accel.gcd` | 50.510 ms | 10.659 ms | **4.74x** | 4.67–6.45x | 4.72x | 4,720 ms (**442.8x**) | pass |
| `gpu.seq.soft_dtw.f32` | `32x1024x1024x16` | `accel.gcd` | 119.238 ms | 18.470 ms | **6.46x** | 6.30–6.49x | 6.49x | *(>48 MiB DP cap)* | pass |
| `seq.hetero.soft_dtw.f32` | `128x256x256x32` | `accel.gcd` | 23.157 ms | 4.149 ms | **5.58x** | 5.56–5.61x | 5.57x | 1,168 ms (**281.5x**) | pass |
| `seq.hetero.soft_dtw.f32` | `64x512x512x32` | `accel.gcd` | 50.727 ms | 8.073 ms | **6.28x** | 6.28–6.31x | 6.32x | 4,685 ms (**580.3x**) | pass |
| `seq.hetero.soft_dtw.f32` | `128x512x512x16` | `accel.gcd` | 94.513 ms | 12.221 ms | **7.73x** | 7.66–7.79x | 7.80x | *(>48 MiB DP cap)* | pass |
| `seq.hetero.soft_dtw.f32` | `32x1024x1024x32` | `accel.gcd` | 119.805 ms | 17.178 ms | **6.97x** | 6.95–7.08x | 6.96x | *(>48 MiB DP cap)* | pass |
| `gpu.seq.crf_viterbi.f32` | `64x512x32` | `accel.gcd` | 4.036 ms | 1.481 ms | **2.73x** | 2.71–2.73x | 2.69x | 97.20 ms (**65.6x**) | pass |
| `gpu.seq.crf_viterbi.f32` | `128x512x64` | `accel.gcd` | 29.158 ms | 7.597 ms | **3.84x** | 3.83–3.85x | 3.83x | 338.3 ms (**44.5x**) | pass |
| `gpu.seq.crf_viterbi.f32` | `64x1024x64` | `accel.gcd` | 30.831 ms | 10.056 ms | **3.07x** | 3.06–3.07x | 3.06x | *(>tol at T=1024)* | pass |
| `gpu.seq.crf_viterbi.f32` | `64x512x128` | `accel.gcd` | 47.648 ms | 12.604 ms | **3.78x** | 3.77–3.79x | 3.77x | 359.1 ms (**28.5x**) | pass |
| `seq.hetero.ctc_beam.f32` | `64x256x1024x8` | `accel.gcd` | 12.876 ms | 3.860 ms | **3.34x** | 3.32–3.35x | 3.36x | *(no MPSGraph op)* | pass |
| `seq.hetero.ctc_beam.f32` | `128x256x2048x8` | `accel.gcd` | 27.877 ms | 6.364 ms | **4.38x** | 4.36–4.42x | 4.40x | *(no MPSGraph op)* | pass |
| `seq.hetero.ctc_beam.f32` | `64x512x4096x8` | `accel.gcd` | 37.636 ms | 9.465 ms | **3.98x** | 3.98–4.01x | 3.99x | *(no MPSGraph op)* | pass |
| `seq.hetero.ctc_beam.f32` | `64x256x8192x16` | `accel.gcd` | 86.726 ms | 14.193 ms | **6.11x** | 6.08–6.15x | 6.14x | *(no MPSGraph op)* | pass |

**Bandwidth & Accuracy Highlights:**
- `gpu.seq.ctc.f32` at `64x256x64x4096` achieves **159.2 GB/s** (`69.5%` of the 229 GB/s CPU / `64.5%` of the 247 GB/s GPU streaming references) while reducing host CPU time by **20.2x** (`3.45 ms` vs `69.7 ms` CPU-ns).
- `gpu.seq.crf_viterbi.f32` beats Apple `Accelerate` on both speed (**2.73x–3.84x**) and precision across all four shapes (e.g., `128x512x64` `trans_marg` `rel_l2 = 1.53e-6` vs `accel.gcd` `1.63e-5`, with `0` suboptimal Viterbi paths).
- `seq.hetero.ctc_beam.f32` matches pure-`double` decoded lengths and token sequences bit-for-bit (`len_mis = 0`, `tok_mis = 0`) across all 4 shapes while delivering **3.34x–6.14x** speedup over 10-core `Accelerate + GCD`.

---

## 4. 20-Shape `seed=117` Random Survey

Deterministic SplitMix64 (`seed = 117`) survey across 20 irregular shapes covering non-power-of-two batches, odd lengths, padded variable `in_lens`/`target_lens`/`x_lens`/`y_lens`/`seq_lens`, raw logits and pre-normalized log-probs, `gamma = 0.0` hard DTW and `gamma in {0.5, 1.5}` Soft-DTW, all three CRF/Viterbi state tiers (`K = 17..126`), and multi-beam `top_k = 1..3`. **Result: 20/20 PASS** (`0` Viterbi path mismatches, `0` beam token/length mismatches).

| # | Family | Shape & Config | GPU Error (`rel_l2` / exact) | HETERO Error (`rel_l2` / exact) | GPU | HETERO | Status |
| ---: | --- | --- | --- | --- | ---: | ---: | :---: |
| 1 | CTC | `18x62x21x69` (`lp=1`) | `loss 0.00e+00`, `dlog 3.91e-06` | `loss 0.00e+00`, `dlog 3.91e-06` | 2.44 ms | 0.70 ms | PASS |
| 2 | Soft-DTW | `40x75x180x22` (`g=0.5`) | `dist 9.09e-08`, `dX/dY 6.18e-06` | `dX 3.57e-06` | 2.38 ms | 1.73 ms | PASS |
| 3 | CRF+Vit | `52x188x126` | `nm 4.12e-05`, `tm 1.46e-06`, `mis=0` | `tm 5.55e-07`, `mis=0` | 19.97 ms | 7.62 ms | PASS |
| 4 | Beam | `36x81x1039x12` (`k=2`) | `sc 8.55e-08`, `mis=0` | `sc 5.15e-08`, `mis=0` | 2.78 ms | 2.20 ms | PASS |
| 5 | CTC | `34x55x7x172` (`lp=0`) | `loss 5.98e-08`, `dlog 1.42e-05` | `loss 4.30e-08`, `dlog 1.20e-05` | 0.27 ms | 0.30 ms | PASS |
| 6 | Soft-DTW | `8x40x55x26` (`g=1.5`) | `dist 8.12e-08`, `dX/dY 2.92e-06` | `dX 2.76e-06` | 0.28 ms | 0.21 ms | PASS |
| 7 | CRF+Vit | `51x163x54` | `nm 2.56e-05`, `tm 2.07e-06`, `mis=0` | `tm 3.77e-07`, `mis=0` | 2.73 ms | 2.43 ms | PASS |
| 8 | Beam | `18x56x642x2` (`k=2`) | `sc 8.55e-08`, `mis=0` | `sc 6.98e-08`, `mis=0` | 0.56 ms | 0.43 ms | PASS |
| 9 | CTC | `28x99x8x153` (`lp=0`) | `loss 4.48e-08`, `dlog 2.60e-05` | `loss 4.48e-08`, `dlog 2.60e-05` | 0.35 ms | 0.31 ms | PASS |
| 10 | Soft-DTW | `36x76x43x12` (`g=0.5`) | `dist 9.26e-08`, `dX/dY 2.82e-06` | `dX 2.28e-06` | 0.29 ms | 0.30 ms | PASS |
| 11 | CRF+Vit | `22x188x37` | `nm 2.81e-05`, `tm 6.40e-07`, `mis=0` | `tm 1.28e-06`, `mis=0` | 2.06 ms | 2.06 ms | PASS |
| 12 | Beam | `29x53x840x9` (`k=2`) | `sc 7.98e-08`, `mis=0` | `sc 7.98e-08`, `mis=0` | 1.46 ms | 1.04 ms | PASS |
| 13 | CTC | `32x109x35x41` (`lp=0`) | `loss 4.79e-08`, `dlog 1.89e-05` | `loss 4.79e-08`, `dlog 1.89e-05` | 0.39 ms | 0.41 ms | PASS |
| 14 | Soft-DTW | `17x75x146x26` (`g=0.5`) | `dist 1.01e-07`, `dX/dY 4.81e-06` | `dX 4.81e-06` | 0.43 ms | 0.41 ms | PASS |
| 15 | CRF+Vit | `14x86x17` | `nm 1.16e-05`, `tm 3.94e-06`, `mis=0` | `tm 3.94e-06`, `mis=0` | 0.50 ms | 0.52 ms | PASS |
| 16 | Beam | `12x122x1083x6` (`k=1`) | `sc 9.30e-08`, `mis=0` | `sc 9.30e-08`, `mis=0` | 1.63 ms | 1.24 ms | PASS |
| 17 | CTC | `43x171x18x25` (`lp=0`) | `loss 5.12e-08`, `dlog 2.97e-05` | `loss 5.12e-08`, `dlog 2.97e-05` | 0.52 ms | 0.51 ms | PASS |
| 18 | Hard DTW | `18x81x122x21` (`g=0.0`) | `dist 4.78e-08`, `dX/dY 0.00e+00` | `dX 0.00e+00` | 0.31 ms | 0.27 ms | PASS |
| 19 | CRF+Vit | `44x162x52` | `nm 2.48e-05`, `tm 1.40e-06`, `mis=0` | `tm 2.34e-06`, `mis=0` | 2.73 ms | 2.29 ms | PASS |
| 20 | Beam | `38x74x808x9` (`k=3`) | `sc 1.06e-07`, `mis=0` | `sc 5.96e-08`, `mis=0` | 1.95 ms | 1.35 ms | PASS |

---

## 5. 30-Second Sustained Thermal Holds

Continuous back-to-back 30-second holds per family on M4 Pro comparing the first 5 s median against the last 5 s median (`kept = first5 / last5`):

| Workload | Shape | Calls | First 5 s | Last 5 s | Overall Median | Kept | Drift | Sustained Rate (`p05` / `max`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `seq.hetero.ctc.f32` | `64x512x128x1024` | 9,225 | 3.099 ms | 3.136 ms | 3.122 ms | **0.988** | +1.18% | **85.97 GB/s** (73.72 / 88.90) |
| `seq.hetero.soft_dtw.f32` | `64x512x512x32` | 3,838 | 7.604 ms | 7.746 ms | 7.714 ms | **0.982** | +1.86% | **2.18 GCUPS** (2.07 / 2.25) |
| `gpu.seq.crf_viterbi.f32` (1-CB `_encode`) | `64x512x128` | 2,379 | 12.611 ms | 12.603 ms | 12.606 ms | **1.001** | **-0.06%** | **42.59 G-trans/s** (42.44 / 43.15) |
| `seq.hetero.ctc_beam.f32` | `64x256x8192x16` | 1,820 | 15.710 ms | 16.929 ms | 16.520 ms | **0.928** | +7.76% | **32.50 GB/s** (29.05 / 35.52) |

---

## 6. Verification & Hygiene Summary

- **Strict C11 Public Header:** `clang -std=c11 -Wall -Wextra -Werror -pedantic-errors -fsyntax-only -Iinclude -x c include/baremetal/seq.h` exits `0`.
- **100% Apple-Compute-Free Library:** `otool -L build/libbaremetal.dylib` and `nm -u build/libbaremetal.dylib` contain zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML` references.
- **Streaming-Mode SVE Safety:** `tests/check_streaming.sh build/libbaremetal.dylib build/bm build/tests/test_seq` reports `0` SVE instructions outside streaming mode.
- **Zero Warnings & Full Sanitizer Matrix:** Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`, `halt_on_error=1`), and TSan (`-DBM_SANITIZE=thread`, `halt_on_error=1`, `0` data races across 4-thread CPU and 4-caller GPU/HETERO stress) all build with `0` warnings under `-Wall -Wextra -Werror` and pass both `test_seq` and `test_seq hw`.
- **Private-Buffer & Canary Coverage:** `tests/test_seq.m` verifies `BM_ERR_ARG` rejection of `MTLStorageModePrivate` on every active slot under `BM_SEQ_CPU`/`BM_SEQ_HETERO`, full `MTLStorageModePrivate` execution (including `B = 1`, `T = 1`, `N = 1`, `K = 1`) under `BM_SEQ_GPU`/`BM_SEQ_AUTO`, extreme `0.01`/`0.99` odd-batch hetero splits, and single-CB `_encode` chaining with `0xA5` canaries placed immediately at `off + documented_bytes`.
