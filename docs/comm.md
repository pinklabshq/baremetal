# Whole-Machine Baremetal Wireless Baseband & Channel Coding Engine (`comm`)

`comm` is a 100% Apple-compute-free wireless physical-layer baseband and forward error-correction engine for Apple Silicon, written in C11 (`src/cpu_comm.c`) and Objective-C / runtime-compiled Metal (`src/gpu_comm.m`), exposed through [`include/baremetal/comm.h`](../include/baremetal/comm.h).

`libbaremetal.dylib` links only Foundation, Metal, IOKit, CoreFoundation, libobjc, and libSystem. It contains zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML` references (`otool -L` and `nm -u` verified), compiles with `-Wall -Wextra -Werror`, and emits zero SVE instructions outside streaming mode (`tests/check_streaming.sh`).

All measurements below were taken on Apple M4 Pro (`Mac16,7`, 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`; streaming reference ceilings `229 GB/s` CPU / `247 GB/s` GPU).

---

## 1. Architecture Overview

The engine spans five baseband pillars across three execution backends (`BM_COMM_CPU`, `BM_COMM_GPU`, `BM_COMM_HETERO`, plus `BM_COMM_AUTO`) and five composable zero-wait single-command-buffer `_encode` APIs:

| Pillar | CPU (`src/cpu_comm.c`, 10-core normal-mode NEON) | GPU (`src/gpu_comm.m`, `MTLMathModeSafe` Metal) | Whole-Machine `BM_COMM_HETERO` |
| --- | --- | --- | --- |
| **1. 5G NR OFDM RX** | CP removal, NEON radix-4/2 Stockham FFT (`N in {256..4096}`), single-Cholesky Toeplitz Wiener table with 64-entry `dk0` cache, 8-tap NEON Wiener dot product, 1-tap MMSE EQ | Single-Cholesky TG Wiener table (`comm_ofdm_wiener_tab_f32`), fused TG Stockham + pilot LS + EQ (`comm_ofdm_rx_tg_f32` for `N <= 1024`; 5-barrier Radix-16 `comm_ofdm_rx_r16_f32` for `N in {2048, 4096}`) with zero DRAM intermediates | 128B cache-line-disjoint symbol split across GPU + 10-core NEON |
| **2. Gray QAM Log-MAP** | Separable 1D PAM Gray-code Log-MAP & Max-Log-MAP LLR demapper for QPSK (2), 16-QAM (4), 64-QAM (6), 256-QAM (8), 1024-QAM (10) via NEON polynomial `exp`/`log` | Register-resident 1D PAM Gray Log-MAP / Max-Log-MAP kernel (`comm_qam_demap_f32`) with per-symbol or scalar `N0` and exact `log-sum-exp` Jacobian stabilization | 128B-aligned symbol split achieving `both/sum = 0.979–0.998` |
| **3. MIMO MMSE & QR-SIC** | Complex Hermitian Gram `G = H^H H + sigma^2 I`, exact Hermitian Cholesky (`L L^H = G`), `L^{-1}` unbiased post-MMSE SINR, and Householder QR-SIC up to `16x16` | Specialized kernels: thread-private `comm_mimo_mmse_small_f32` (`N_tx <= 4`), zero-TG SIMDgroup-register `comm_mimo_mmse_sg8_f32` (`N_tx <= 8`), compact `16x17` TG parallel-16-column `L^{-1}` `comm_mimo_mmse_sg16_f32` (`N_tx <= 16`), and `comm_mimo_qrsic_f32` | 128B-aligned subcarrier split (`both/sum = 0.860–0.907`) |
| **4. QC-LDPC Min-Sum BP** | 10-core NEON Normalized/Offset Min-Sum (`NMS`/`OMS`) over CSR block-circulant graphs with `<= 32 MiB` pooled scratch (`__attribute__((destructor))`) and `H c^T == 0 mod 2` early exit | Single-CB codeword-parallel `comm_ldpc_tg_f32` (TG-compressed CNU `(min1, min2, idx1, sign)` + edge messages in `<= 32 KiB` TG memory) and general DRAM-backed `comm_ldpc_gen_f32`, exact `uint32_t` iteration & convergence readbacks | 128B-aligned codeword batch split with exact `uint32_t` counter merge |
| **5. 5G NR Polar SC / SCL** | 10-core bit-parallel NEON `f`/`g` polar tree evaluation (`N in {64..1024}`, `L in {1, 2, 4, 8}`), frozen-bit mask, and 3GPP CRC-11 / CRC-24C list selection | Single-SIMDgroup (32-thread) per-codeword `comm_polar_scl_f32` with Rate-0 and Repetition fast-SSC leaf shortcuts, register/TG LLR & partial-sum tree, and exact CRC-11/24C survivor selection | 128B-aligned codeword batch split (`both/sum = 0.961–0.966`) |

### Resource, Concurrency, and Adaptive Split Hygiene

- **Zero completion handlers (`[cb addCompletedHandler:...]`)**: Composable `_encode` calls recycle device scratch strictly via a per-slot `MTLSharedEvent` pool (`BmCommScratchPool`). Synchronous `BM_COMM_GPU` and steady-state `BM_COMM_HETERO` calls wait on `MTLSharedEvent` with `60 s` spin timeout (`COMM_GPU_SPIN_TIMEOUT_NS`).
- **Pre-allocation and strict guards**: All host/GPU scratch allocation, full `M x M` and `M x N` buffer overlap checks, parameter/range/alignment checks, and exact `pso.maxTotalThreadsPerThreadgroup` checks execute before opening any `MTLComputeCommandEncoder`. Every `[cb computeCommandEncoder]` is guarded by `if (enc == nil) return BM_ERR_METAL;`.
- **Private-buffer contract**: `MTLStorageModePrivate` buffers are strictly rejected with `BM_ERR_ARG` on every active slot under `BM_COMM_CPU` and `BM_COMM_HETERO`, and fully supported on every active slot under `BM_COMM_GPU`, `BM_COMM_AUTO` (including minimal 1-item edge shapes), and all five `_encode` APIs.
- **P-state-resilient `BM_COMM_HETERO` calibration**: Each operation maintains a full shape-keyed state (`comm_hetero_state`, hashing every dimension, mode, modulation, flag, and optional-output presence). Calls `0..1` warm the GPU at `init_frac` before calibrating on calls `2..5` so a GPU waking from low-frequency P1 after CPU-only work does not poison `gpu_rate`. Upward P-state transitions snap immediately (`> 1.15x`), downward damping is gentle (`0.20`), idle pauses (`> 20 ms`) defer recalibration by 4 calls, and `hetero_record(..., used_wait_ts = (sig == 0ull))` runs on every `BM_OK` call with periodic recalibration every 64 calls plus imbalance-triggered probes. When `frac <= 0.0`, execution honors pure CPU while advancing call counters so periodic recovery remains live.

---

## 2. Public C11 API Summary

Header: [`include/baremetal/comm.h`](../include/baremetal/comm.h) (re-exported by [`include/baremetal/baremetal.h`](../include/baremetal/baremetal.h)).

- **Helpers & validators**: `bm_comm_ofdm_pilot_count`, `bm_comm_qam_norm_scale`, `bm_comm_{ofdm,qam,mimo,ldpc,polar}_params_check`, `bm_comm_ldpc_graph_{build,free,check}`, `bm_comm_ldpc_make_nr_bg`, `bm_comm_ldpc_encode_bits`, `bm_comm_ldpc_syndrome_weight`, `bm_cpu_comm_ofdm_tx_f32`, `bm_cpu_comm_qam_map_f32`, `bm_comm_polar_encode_bits`, `bm_comm_polar_make_frozen_mask`, `bm_comm_crc_append`, `bm_comm_crc_check`.
- **Direct CPU API**: `bm_cpu_comm_{ofdm_rx,qam_demap,mimo_detect,ldpc_decode,polar_decode}_f32`.
- **GPU / HETERO context & graph management**: `bm_gpu_comm_create`, `bm_gpu_comm_free`, `bm_gpu_comm_set_split`, `bm_gpu_comm_ldpc_graph_create`, `bm_gpu_comm_ldpc_graph_free`.
- **Synchronous GPU / CPU / AUTO / HETERO API**: `bm_gpu_comm_{ofdm_rx,qam_demap,mimo_detect,ldpc_decode,polar_decode}_f32`.
- **Composable zero-wait Metal encoders**: `bm_gpu_comm_{ofdm_rx,qam_demap,mimo_detect,ldpc_decode,polar_decode}_f32_encode` (accepting 4-byte-aligned `off4 = 4u` offsets on float/`uint32_t` buffers, 1-byte offsets on `uint8_t` buffers, and optional 16-byte `summary_buf` encoding `summary_out[3] = 0.0f (BM_OK) | 1.0f (BM_ERR_NONFINITE) | 2.0f (BM_ERR_RANGE)`).

---

## 3. DSP & Coding-Theory Invariants Verified

Every invariant below is asserted automatically in [`tests/test_comm.m`](../tests/test_comm.m) across CPU, GPU, HETERO, and chained `_encode`:

1. **OFDM Parseval Identity & Noiseless TX-to-RX Recovery**:
   - The normalized DFT `X[k] = (1/sqrt(N)) sum_{n=0}^{N-1} x[n] exp(-j 2 pi k n / N)` preserves energy `sum |X[k]|^2 == sum |x[n]|^2` (`rel_err < 1e-5`) across `N in {256, 512, 1024, 2048, 4096}`.
   - Passing arbitrary frequency-domain symbols through `bm_cpu_comm_ofdm_tx_f32` (IFFT + cyclic prefix) and `bm_{cpu,gpu}_comm_ofdm_rx_f32` (`BM_COMM_FLAG_OFDM_RAW_FFT` and flat/smooth channel pilot equalization with `noise_var = 0`) recovers the transmitted constellation with `EVM < 1e-5`.
2. **Exact Separable Gray QAM Log-MAP Equivalence**:
   - Under 3GPP TS 38.211 Gray-coded rectangular QAM with average energy `E[|s|^2] = 1` (scale `c = sqrt(3 / (2 (K^2 - 1)))`, `K = 2^{M/2}`, descending PAM levels `((K - 1) - 2k) c`, interleaved I/Q bits `2b` = Re, `2b + 1` = Im), the 2D constellation likelihood factors identically into independent 1D PAM sums:
     `L(b_{2j}) = log( sum_{a in A_0(j)} exp(-|Re(y) - a|^2 / N0) ) - log( sum_{a in A_1(j)} exp(-|Re(y) - a|^2 / N0) )`
     reducing per-symbol complexity from `O(2^M)` to `O(M * 2^{M/2})` (16x fewer terms for 256-QAM, 32x fewer for 1024-QAM).
   - Verified against brute-force pure-`double` `2^M`-point 2D Log-MAP (`rel_l2 < 1e-4` across QPSK, 16-QAM, 64-QAM, 256-QAM, 1024-QAM) with zero hard-decision errors on noiseless and high-SNR inputs.
3. **MIMO MMSE Normal Equations & Exact Unbiased Post-MMSE SINR**:
   - For Gram `G = H^H H + sigma^2 I` and Cholesky factor `L L^H = G`, the biased MMSE estimate solves `G x_hat = H^H y`, the inverse diagonal `[G^{-1}]_{kk} = ||(L^{-1})_{:,k}||_2^2` gives exact post-detection bias `mu_k = 1 - sigma^2 [G^{-1}]_{kk}`, the unbiased estimate is `x_unbiased,k = x_hat,k / mu_k`, and the exact post-MMSE SINR satisfies:
     `SINR_k = mu_k / (1 - mu_k) = 1 / (sigma^2 [G^{-1}]_{kk}) - 1`.
   - Verified against pure-`double` normal equations (`rel_l2 < 1e-4`), noiseless `H x -> x` recovery (`< 1e-5`), and Householder QR-SIC parity across square and rectangular (`N_rx >= N_tx`) channels up to `16x16`.
4. **QC-LDPC Syndrome Preservation & Belief-Propagation Convergence**:
   - `bm_comm_ldpc_encode_bits` solves the dual-diagonal parity recursion over `GF(2)` so every encoded codeword satisfies exact syndrome weight `w(H c^T mod 2) == 0`.
   - Under AWGN above threshold, Normalized and Offset Min-Sum BP decode to exact zero syndrome (`converged_out[b] == 1`) with non-trivial iterative error correction (`iters > 0`), exact `rel_l2 < 1e-4` LLR parity and `0` hard-bit mismatches vs pure-`double` BP, and exact non-zero syndrome detection on bit-flipped codewords.
5. **Polar `G_N` Involution & CRC-Aided List Selection**:
   - `G_N = F^{\otimes n}` (`F = [[1, 0], [1, 1]]`) is self-inverse over `GF(2)` (`x G_N == u mod 2`). Noiseless Polar TX-to-RX across `N in {64, 128, 256, 512, 1024}` and `L in {1, 2, 4, 8}` yields `0` bit errors.
   - Under AWGN with 3GPP CRC-11 (`0x621`) and CRC-24C (`0xB2B117`), `BM_COMM_POLAR_MINSUM` and `BM_COMM_POLAR_EXACT_F` match pure-`double` CA-SCL with `0` decoded-bit mismatches and exact path-metric parity (`rel_l2 < 1e-4`).

---

## 4. Whole-Machine Shootout (CPU vs GPU vs HETERO) & `gpu_frac` Sweeps

Measured standalone on M4 Pro (`BM_COMM_CPU`, `BM_COMM_GPU`, `BM_COMM_HETERO`; 6 warmup + 15 timed calls, `info = NULL`):

| Workload | 10-Core NEON CPU (ms) | 20-Core G16 GPU (ms) | Whole-Machine HETERO (ms) | HETERO BW (GB/s) | HETERO / Best Single | `both/sum` Efficiency | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ofdm_rx 1024x4096` (Wiener, CP=288) | 2.094 | 1.084 | **0.794** | **87.44** | **1.36x** | **0.899** | 5.28 Gsym/s |
| `ofdm_rx 2048x4096` (Wiener, CP=288) | 4.010 | 1.904 | **1.391** | **99.88** | **1.37x** | **0.928** | 6.03 Gsym/s |
| `qam_logmap 4194304x6` (64-QAM) | 10.205 | 1.948 | **1.671** | **80.32** | **1.17x** | **0.979** | **15.06 Gbps** |
| `qam_logmap 4194304x8` (256-QAM) | 19.786 | 4.724 | **3.823** | **43.89** | **1.24x** | **0.998** | **8.78 Gbps** |
| `mimo_mmse 65536x8x8` (Unbiased+SINR) | 0.886 | 0.882 | **0.514** | **85.71** | **1.72x** | **0.860** | 127.5 Msc/s |
| `mimo_mmse 131072x8x8` (Unbiased+SINR) | 1.780 | 1.656 | **0.968** | **91.02** | **1.71x** | **0.887** | 135.4 Msc/s |
| `mimo_mmse 32768x16x16` (Unbiased+SINR) | 2.875 | 6.173 | **2.164** | **35.86** | **1.33x** | **0.907** | 15.1 Msc/s |
| `mimo_qrsic 16384x8x8` (QR-SIC) | 1.727 | 0.684 | **0.639** | 17.23 | **1.07x** | 0.767 | 25.6 Msc/s |
| `ldpc_nms 1024x128x20` (BG 4x16, EE) | 0.892 | 0.225 | 0.240 | 71.00 | 0.94x | 0.748 | 8.74 Gbps |
| `ldpc_nms 1024x256x20` (BG 4x16, EE) | 1.811 | 0.586 | **0.418** | **81.60** | **1.40x** | **1.060** | **10.04 Gbps** |
| `polar_scl 4096x256x4` (CRC-11) | 14.905 | 17.552 | **8.343** | 0.52 | **1.79x** | **0.966** | 125.7 Mbps |
| `polar_scl 4096x1024x8` (CRC-24C) | 190.194 | 715.591 | **156.353** | 0.11 | **1.22x** | **0.961** | 26.8 Mbps |

*(Note: standalone LDPC shootout uses moderate-SNR AWGN codewords that exit early in 2–3 iterations; `bm vs` below uses harder near-threshold AWGN running deep BP iterations.)*

### `gpu_frac` Split Sweeps (`ofdm_rx 1024x4096` & `mimo_mmse 131072x8x8`)

Adaptive `frac=auto` tracks the manual oracle optimum within 2.7% on OFDM RX and beats every coarse 0.10-step fixed split on MIMO MMSE:

| `gpu_frac` | `ofdm_rx 1024x4096` (ms) | `ofdm_rx` (GB/s) | `mimo_mmse 131072x8x8` (ms) | `mimo_mmse` (GB/s) |
| --- | ---: | ---: | ---: | ---: |
| `0.00` (CPU only) | 2.014 | 34.50 | 1.783 | 49.39 |
| `0.25` | 1.574 | 44.12 | 1.406 | 62.63 |
| `0.50` | 1.064 | 65.30 | 0.952 | 92.57 |
| `0.65` | **0.769** | **90.38** | 1.129 | 78.00 |
| `0.75` | 0.858 | 80.97 | 1.290 | 68.29 |
| `0.85` | 0.957 | 72.59 | 1.428 | 61.68 |
| `0.95` | 1.053 | 65.98 | 1.585 | 55.57 |
| `1.00` (GPU only) | 1.080 | 64.30 | 1.657 | 53.15 |
| **`auto` (adaptive)** | **0.790** | **87.96** | **0.946** | **93.07** |

---

## 5. Head-to-Head `bm vs --cold` Results (6 Cases, 24 Default Sizes)

Every case pre-allocates all buffers/scratch outside timing, passes `info = NULL` inside timed loops, verifies 100% of output elements on both sides against an independent pure-`double` reference (`check=pass`), races Apple `MPSGraph` (`L1/L0/exL1/exL0 + .ev`), `Accelerate` (`vDSP_fft_zipt`, `vForce`, `$NEWLAPACK cpotrf_/cpotrs_/ctrtri_`), and zero-malloc 10-core GCD baselines, and fails cleanly (`rc=1`) on `--corrupt ours|base`.

### 5.1 `comm.hetero.ofdm_rx.f32` (`B x N_fft`, CP + FFT + Wiener-LMMSE + 1-Tap MMSE EQ)

| Size (`B x N_fft`) | Fastest Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours Hot GB/s | vs `MPSGraph` | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `256x1024` | `vDSP_fft_zipt(10c)` | 0.182 | 0.273 | 0.666x | 0.177 | **0.160** | **1.105x** | 15.86 (27.06 cold) | 3.14x (5.39x cold) | pass (`rel=2.14e-07`) |
| `512x2048` | `vDSP_fft_zipt(10c)` | 0.539 | **0.302** | **1.787x** | 0.595 | **0.291** | **2.044x** | **57.36** | 9.45x | pass (`rel=2.21e-07`) |
| `1024x4096` | `vDSP_fft_zipt(10c)` | 2.196 | **0.838** | **2.621x** | 2.176 | **0.837** | **2.600x** | **82.62** | 13.14x | pass (`rel=2.24e-07`) |
| `2048x4096` | `vDSP_fft_zipt(10c)` | 4.203 | **1.705** | **2.466x** | 4.215 | **1.762** | **2.393x** | **81.20** | 12.88x | pass (`rel=2.24e-07`) |

*(Honest note on `256x1024`: in `cold` mode, HETERO beats 10-core `vDSP_fft_zipt` at `159.9 us` = `1.105x`; in `hot` alternating turns against 95 ms CPU-only `vDSP` bursts, this 2 MiB shape has insufficient GPU duty cycle to hold P15 and sits at `272.8 us` = `0.666x` vs `vDSP`, while still `3.14x` faster than `MPSGraph`.)*

### 5.2 `comm.hetero.qam_demap.f32` (`N_sym x bits_per_sym`, Exact Log-MAP 64-QAM & 256-QAM)

| Size (`N x M`) | Fastest Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours Hot GB/s | Soft-Bit Rate | vs `MPSGraph` | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1048576x6` | `vForce+GCD(10c)` | 5.621 | **0.849** | **6.620x** | 5.642 | **1.797** | **3.139x** | 39.52 | 7.41 Gbps | 15.8x | pass (`rel=1.30e-07`) |
| `4194304x6` | `vForce+GCD(10c)` | 23.483 | **2.427** | **9.676x** | 23.329 | **3.243** | **7.193x** | **55.30** | **10.37 Gbps** | 22.0x | pass (`rel=1.30e-07`) |
| `1048576x8` | `vForce+GCD(10c)` | 12.073 | **1.444** | **8.361x** | 11.989 | **2.371** | **5.057x** | 29.05 | 5.81 Gbps | 9.55x | pass (`rel=7.96e-08`) |
| `4194304x8` | `vForce+GCD(10c)` | 48.971 | **4.670** | **10.487x** | 49.227 | **4.683** | **10.512x** | 35.93 | **7.19 Gbps** | 11.9x | pass (`rel=7.96e-08`) |

### 5.3 `gpu.comm.mimo_mmse.f32` (`N_sc x N_rx x N_tx`, Single-CB GPU MMSE + Unbiased SINR)

| Size (`N_sc x Rx x Tx`) | Fastest Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours Hot GB/s | vs `MPSGraph` | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `32768x4x4` | `LAPACK_cpotrf(10c)` | 1.605 | **0.145** | **11.062x** | 1.647 | **0.163** | **10.099x** | 46.96 | 24,980x | pass (`x=9.34e-07`) |
| `16384x8x8` | `LAPACK_cpotrf(10c)` | 1.398 | **0.296** | **4.720x** | 1.412 | **0.309** | **4.566x** | 37.16 | 10,000x | pass (`x=1.12e-06`) |
| `65536x8x8` | `LAPACK_cpotrf(10c)` | 6.030 | **0.880** | **6.850x** | 5.506 | **1.276** | **4.314x** | **50.03** | 13,940x | pass (`x=1.13e-06`) |
| `16384x16x16` | `LAPACK_cpotrf(10c)` | 4.390 | **3.144** | **1.396x** | 4.429 | **3.151** | **1.406x** | 12.34 | 2,040x | pass (`x=1.42e-06`) |

### 5.4 `comm.hetero.mimo_mmse.f32` (`N_sc x N_rx x N_tx`, Whole-Machine MMSE + Unbiased SINR)

| Size (`N_sc x Rx x Tx`) | Fastest Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours Hot GB/s | vs `MPSGraph` | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `65536x4x4` | `LAPACK_cpotrf(10c)` | 3.144 | **0.333** | **9.454x** | 3.165 | **0.276** | **11.488x** | 40.99 (49.48 cold) | 17,870x | pass (`x=9.41e-07`) |
| `32768x8x8` | `LAPACK_cpotrf(10c)` | 2.801 | **0.495** | **5.662x** | 2.779 | **0.305** | **9.118x** | 44.51 (72.25 cold) | 11,940x | pass (`x=1.17e-06`) |
| `131072x8x8` | `LAPACK_cpotrf(10c)` | 11.090 | **1.046** | **10.606x** | 11.072 | **1.207** | **9.175x** | **84.23** | 23,910x | pass (`x=1.17e-06`) |
| `32768x16x16` | `LAPACK_cpotrf(10c)` | 8.751 | **2.199** | **3.979x** | 8.771 | **2.176** | **4.031x** | 35.28 | 5,830x | pass (`x=1.51e-06`) |

### 5.5 `comm.hetero.ldpc_decode.f32` (`B x Z x max_iters`, 5G NR QC-LDPC NMS + Early Exit)

| Size (`B x Z x I`) | Fastest Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Ours Hot GB/s | Code Bitrate | vs `MPSGraph` | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `256x64x15` | `GCD(10c)` | 0.699 | **0.518** | **1.349x** | 0.748 | **0.400** | **1.870x** | 4.11 | 0.51 Gbps | 33.2x | pass (`bad_b=0`) |
| `512x128x15` | `GCD(10c)` | 2.883 | **0.747** | **3.859x** | 3.791 | **0.752** | **5.039x** | 11.40 | 1.40 Gbps | 151.5x | pass (`bad_b=0`) |
| `1024x128x20` | `GCD(10c)` | 5.424 | **1.157** | **4.687x** | 5.547 | **1.467** | **3.782x** | 14.73 | 1.81 Gbps | 262.0x | pass (`bad_b=0`) |
| `1024x256x20` | `GCD(10c)` | 12.038 | **1.847** | **6.517x** | 12.090 | **1.854** | **6.522x** | 18.45 | **2.27 Gbps** | 500.6x | pass (`bad_b=0`) |

### 5.6 `comm.hetero.polar_scl.f32` (`B x N x L`, 5G NR Polar CA-SCL)

| Size (`B x N x L`) | Fastest Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Code Bitrate | vs `MPSGraph` | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1024x256x4` | `GCD(10c)` | 4.357 | **2.463** | **1.769x** | 4.301 | **2.439** | **1.763x** | 106.4 Mbps | 83.1x | pass (`bad_u=0`) |
| `4096x256x4` | `GCD(10c)` | 17.349 | **8.306** | **2.089x** | 17.161 | **8.436** | **2.034x** | 126.2 Mbps | 97.5x | pass (`bad_u=0`) |
| `2048x512x4` | `GCD(10c)` | 30.565 | **13.477** | **2.268x** | 30.904 | **13.462** | **2.296x** | 77.8 Mbps | 91.8x | pass (`bad_u=0`) |
| `4096x1024x8` | `GCD(10c)` | 1056.378 | **156.979** | **6.729x** | 1046.600 | **156.211** | **6.700x** | 26.7 Mbps | 95.2x | pass (`bad_u=0`) |

---

## 6. 20-Shape Random Survey (`SplitMix64`, `seed=133`)

Four randomly drawn shapes per pillar (20 shapes total, spanning odd batches, multi-antenna OFDM, scalar & vector `N0`, rectangular & square MIMO MMSE/QR-SIC, NMS & OMS LDPC, and Min-Sum & Exact-`f` Polar SC/SCL with CRC-NONE/11/24C) verified GPU vs CPU and HETERO vs CPU parity (**20/20 PASS**):

| # | Pillar | Shape | `GPU vs CPU` `rel_l2` | `HETERO vs CPU` `rel_l2` | HETERO (ms) | Status |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | `ofdm_rx` | `B=51 A=1 N=256 cp=32 W` | `2.67e-06` | `2.17e-06` | 0.183 | PASS |
| 2 | `ofdm_rx` | `B=49 A=3 N=2048 cp=184 L` | `3.00e-07` | `2.65e-07` | 0.183 | PASS |
| 3 | `ofdm_rx` | `B=209 A=2 N=2048 cp=191 L` | `2.92e-07` | `2.59e-07` | 0.273 | PASS |
| 4 | `ofdm_rx` | `B=210 A=2 N=1024 cp=118 W` | `2.47e-06` | `2.17e-06` | 0.247 | PASS |
| 5 | `qam_demap` | `N=133476 bps=6 LM+v` | `8.57e-08` | `7.56e-08` | 0.188 | PASS |
| 6 | `qam_demap` | `N=153424 bps=8 LM` | `8.42e-08` | `7.43e-08` | 0.270 | PASS |
| 7 | `qam_demap` | `N=298933 bps=8 LM+v` | `7.93e-08` | `7.01e-08` | 0.525 | PASS |
| 8 | `qam_demap` | `N=254128 bps=2 ML` | `0.00e+00` | `0.00e+00` | 0.110 | PASS |
| 9 | `mimo` | `7228x9x4x2 MMSE` | `2.70e-07` | `2.38e-07` | 0.264 | PASS |
| 10 | `mimo` | `7052x9x2x2 MMSE` | `2.17e-07` | `1.91e-07` | 0.194 | PASS |
| 11 | `mimo` | `7702x16x16x2 MMSE` | `1.30e-06` | `1.15e-06` | 1.385 | PASS |
| 12 | `mimo` | `1369x7x4x2 SIC` | `2.86e-07` | `2.54e-07` | 0.242 | PASS |
| 13 | `ldpc` | `B=64 6x18 Z=24 NMS` (`0` bit err) | `0.00e+00` | `0.00e+00` | 0.119 | PASS |
| 14 | `ldpc` | `B=124 5x11 Z=48 OMS` (`0` bit err) | `0.00e+00` | `0.00e+00` | 0.097 | PASS |
| 15 | `ldpc` | `B=46 6x18 Z=96 NMS` (`0` bit err) | `0.00e+00` | `0.00e+00` | 0.108 | PASS |
| 16 | `ldpc` | `B=191 6x18 Z=192 OMS` (`0` bit err) | `0.00e+00` | `0.00e+00` | 0.179 | PASS |
| 17 | `polar` | `B=209 N=64 L=1 MS` (`0` bit err) | `0.00e+00` | `0.00e+00` | 0.199 | PASS |
| 18 | `polar` | `B=235 N=128 L=2 EX` (`0` bit err) | `3.63e-07` | `3.00e-07` | 0.544 | PASS |
| 19 | `polar` | `B=113 N=256 L=4 MS` (`0` bit err) | `0.00e+00` | `0.00e+00` | 1.228 | PASS |
| 20 | `polar` | `B=221 N=512 L=8 EX` (`0` bit err) | `2.70e-07` | `2.17e-07` | 17.796 | PASS |

---

## 7. 30-Second Continuous Whole-Machine Thermal Holds

Three consecutive 30-second sustained `BM_COMM_HETERO` runs bucketed into six 5-second windows (`51,321` total calls, `0` errors):

### 7.1 `HETERO ofdm_rx 2048x4096` (`kept = 0.940`, `total_errs = 0`)

| Window | Calls | Median (ms) | Effective BW (GB/s) | Equivalent 256-QAM Rate (Gbps) | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0–5s` | 3,447 | 1.402 | 99.07 | 47.85 | 0 |
| `5–10s` | 3,381 | 1.451 | 95.77 | 46.26 | 0 |
| `10–15s` | 3,392 | 1.445 | 96.14 | 46.44 | 0 |
| `15–20s` | 3,331 | 1.485 | 93.57 | 45.19 | 0 |
| `20–25s` | 3,311 | 1.487 | 93.43 | 45.13 | 0 |
| `25–30s` | 3,326 | 1.491 | 93.17 | 45.00 | 0 |

### 7.2 `HETERO qam_demap 4194304x8` (`kept = 0.967`, `total_errs = 0`)

| Window | Calls | Median (ms) | Effective BW (GB/s) | Soft-Bit Rate (Gbps) | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0–5s` | 1,227 | 4.021 | 41.72 | 8.34 | 0 |
| `5–10s` | 1,253 | 3.962 | 42.34 | 8.47 | 0 |
| `10–15s` | 1,252 | 3.966 | 42.30 | 8.46 | 0 |
| `15–20s` | 1,226 | 4.015 | 41.79 | 8.36 | 0 |
| `20–25s` | 1,217 | 4.093 | 40.99 | 8.20 | 0 |
| `25–30s` | 1,195 | 4.158 | 40.34 | 8.07 | 0 |

### 7.3 `HETERO mimo_mmse 131072x8x8` (`kept = 0.941`, `total_errs = 0`)

| Window | Calls | Median (ms) | Effective BW (GB/s) | Layer Bitrate @ 8b (Gbps) | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0–5s` | 4,113 | 1.202 | 73.27 | 6.98 | 0 |
| `5–10s` | 4,021 | 1.242 | 70.91 | 6.75 | 0 |
| `10–15s` | 3,992 | 1.253 | 70.31 | 6.70 | 0 |
| `15–20s` | 3,903 | 1.278 | 68.94 | 6.57 | 0 |
| `20–25s` | 3,865 | 1.285 | 68.55 | 6.53 | 0 |
| `25–30s` | 3,869 | 1.277 | 68.95 | 6.57 | 0 |

---

## 8. Verification & Build Hygiene

- **Compiler warnings**: `0` warnings under `-Wall -Wextra -Werror` across Release, Debug, ASan+UBSan (`-DBM_SANITIZE=address,undefined`), and TSan (`-DBM_SANITIZE=thread`).
- **Sanitizers**: `test_comm` (CPU + `hw`) passes under Debug, ASan+UBSan (`halt_on_error=1`), and TSan (`halt_on_error=1`, `0` data races across 4-thread CPU and 4-caller shared-handle GPU/HETERO stress).
- **Streaming-mode safety**: `tests/check_streaming.sh` reports `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `tests/test_comm`.
- **Negative probes**: All 12 `--corrupt ours` and `--corrupt base` invocations across all 6 `bm vs` cases exit with `rc = 1` and `check=FAIL`.
- **Canaries & private buffers**: Every composable `_encode` output is verified at `off4 = 4u` with `0xA5` trailing guard bytes, and `MTLStorageModePrivate` buffers are verified across minimal 1-item and full-slot matrices on `BM_COMM_GPU`, `BM_COMM_AUTO`, and `_encode`, while cleanly rejected (`BM_ERR_ARG`) on `BM_COMM_CPU` and `BM_COMM_HETERO`.
