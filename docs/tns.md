# Baremetal Tensor Network Engine (`tns`)

A whole-machine tensor network engine for Matrix Product States (MPS), Matrix Product Operators (MPO), Tensor-Train SVD (TT-SVD), Time-Evolving Block Decimation (TEBD), and two-site variational DMRG on Apple Silicon. It runs across the 10-core pure normal-mode ARM64 NEON CPU (`src/cpu_tns.c`), the 20-core Metal GPU (`src/gpu_tns.m`, runtime-compiled MSL with `MTLMathModeSafe`), and both concurrently through zero-copy unified memory (`BM_TNS_HETERO`). `libbaremetal.dylib` links no Apple compute framework: `otool -L` and `nm -u` find zero `Accelerate`, `cblas_`, `vDSP_`, `vForce`, `LAPACK`, `BNNS`, `MPS`, `MPSGraph`, or CoreML symbols.

## Hardware & Measurement Baseline

All measurements below were collected on:
- **Machine:** Apple M4 Pro (`Mac16,7`), 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory (`229 GB/s` CPU / `247 GB/s` GPU streaming references)
- **Software:** macOS 27.2 (`26B123`), Apple clang 21.0.0, CMake 4.0.3, Command Line Tools only (MSL compiled at runtime with `MTLMathModeSafe`)
- **Build:** Release (`-O3`, `-Wall -Wextra -Werror`, zero warnings), `info = NULL` inside every timed loop, zero `addCompletedHandler` callbacks, per-slot `MTLSharedEvent` scratch pool

## Architecture Overview

| Pillar | Public API | CPU Engine (`src/cpu_tns.c`) | GPU Engine (`src/gpu_tns.m`) | `BM_TNS_HETERO` |
|---|---|---|---|---|
| **1. MPS/MPO Contraction** | `bm_{cpu,gpu}_tns_expect_f32` (+ `_encode`) | 10-core GCD over chains; 4x8 NEON FMA panel microkernels (`f32` and interleaved complex), fused overlap/expectation/variance/local/correlator sweeps | Single-CB `simdgroup_float8x8` MMA transfer-matrix contractions for real and complex chains (`d in {2,3,4}`, `chi <= 64`, `D_W <= 16`) | 128B cache-line-disjoint chain split with P-core wave snapping |
| **2. Canonicalization & TT-SVD** | `bm_{cpu,gpu}_tns_canonicalize_f32` (+ `_encode`) | 10-core GCD over chains; NEON Householder QR + bidiagonal Golub-Kahan SVD (`chi_in -> chi_out`, relative cutoff `eps`), von Neumann entropy and exact discarded weight | Single-CB 128-thread threadgroup-SRAM Householder QR + 3-tier Golub-Kahan SVD (`tier1` full SRAM `m,n<=32`, `tier2` SRAM bidiag + coalesced L1 `Vt`, `tier3` device fallback) | 128B chain split with 1-wave GPU floor guard |
| **3. MPO-MPS Zip-Up** | `bm_{cpu,gpu}_tns_mpo_apply_f32` (+ `_encode`) | 10-core GCD over chains; implicit-LQ Householder reflector application (`householder_apply_qt_right_f32`) directly onto top-`rk` singular vectors, avoiding explicit `Q` accumulation and full GEMM | Single-CB 128-thread zip-up contraction, threadgroup-SRAM Householder LQ/QR, and 3-tier Golub-Kahan SVD compression to `chi_out` | 128B chain split with 1-wave GPU floor guard |
| **4. Two-Site TEBD** | `bm_{cpu,gpu}_tns_tebd_f32` (+ `_encode`) | 10-core GCD over chains; 2nd-order Suzuki-Trotter sweeps with fused interior even steps, real or complex gates, NEON two-site contractions + Golub-Kahan SVD (real and complex) | Single-CB multi-step TEBD kernel executing all even/odd half and full Trotter steps in one command buffer with threadgroup-SRAM SVD and optional imaginary-time renormalization | 128B chain split with warm-clock EMA calibration |
| **5. DMRG Effective Hamiltonian** | `bm_{cpu,gpu}_tns_heff_matvec_f32` (+ `_encode`) | 10-core GCD over `(b, wl)` / `(b, s12)` blocks; optimal `O(D_W d^2 chi^3 + D_W^2 d^3 chi^2)` sparse-MPO 4-step contraction with 4x8 NEON GEMM microkernels (`chi <= 128`) | Single-CB fused `simdgroup_float8x8` MMA kernels (`sg32_heff_sram16` for `chi<=32`, tiled MMA for `chi<=128`) with sparse-MPO nonzero skipping | 128B batch split across 20-core GPU and 10-core CPU |
| **6. Two-Site DMRG Sweep** | `bm_{cpu,gpu}_tns_dmrg_sweep_f32` (+ `_encode`) | 10-core GCD over chains; initial right-canonicalization, `L`/`R` environment sweep, full-reorthogonalized Lanczos eigensolver (`double` tridiagonal QR) with Rayleigh-Ritz variational safeguard, two-site SVD split | Single-CB two-site DMRG sweep kernel with 128-thread `simdgroup_float8x8` `H_eff` contractions, full-reorthogonalized Lanczos, 3-tier SRAM Golub-Kahan SVD, and environment updates | 128B chain split; 1-wave floor guard keeps small-batch DMRG on 10-core CPU |

### Key Implementation Details

- **NEON microkernels and implicit-LQ zip-up (`src/cpu_tns.c`).** Dense small-matrix contractions (`chi <= 128`) run on pure normal-mode ARM64 NEON (`vfmaq_f32`) 4x8 register-blocked kernels with zero SVE/SME instructions (verified by `sme_streaming_only`). During MPO-MPS zip-up compression (`bm_cpu_tns_mpo_apply_f32`), applying the stored Householder reflectors directly from the right to `[diag(S) * V^T, 0]` for only the kept `rk <= chi_out` rows skips forming the dense `(chi_in * D_W) x (chi_out * d)` matrix `Q` and its trailing GEMM, cutting LQ work by up to `5.8x`.
- **3-tier 128-thread SRAM Golub-Kahan SVD (`src/gpu_tns.m`).** Every Metal SVD (canonicalization, MPO zip-up, TEBD, and DMRG) executes cooperatively across 128 threads (4 simdgroups) in threadgroup SRAM:
  - *Tier 1* (`m, n <= 32`): full `A`, `U^T`, and `V^T` reside in threadgroup SRAM throughout Householder bidiagonalization and batched-Givens Golub-Kahan implicit QR shifts.
  - *Tier 2* (`m * (n | 1) <= 4608`, covering `chi = 32, d = 2` two-site matrices `64 x 64`): bidiagonalization and `U^T` run in SRAM while `V^T` uses coalesced row-major device updates.
  - *Tier 3* (larger matrices): coalesced device-memory fallback with identical Householder/Golub-Kahan convergence.
- **Single-CB composable `_encode` API & scratch recycling.** All six `_encode` entry points validate descriptors, buffer byte lengths, 4-byte offset alignment (supporting `off4 = 4u` on every buffer slot), aliasing/overlaps, and pipeline threadgroup limits before opening a compute encoder. Per-slot scratch buffers recycle through an `MTLSharedEvent` pool with zero `addCompletedHandler` callbacks, allowing all six operations to chain inside one `MTLCommandBuffer`.
- **Adaptive `BM_TNS_HETERO` placement.** Batched chains split on strict 128-byte cache-line-disjoint boundaries (verified across every input and output stride, including odd sizes such as `L=5, d=3, chi=3` whose 540-byte chains snap to a 32-chain stride). Warm-clock EMA calibration runs per shape key with 64-call periodic recalibration, explicit `gpu_frac` override via `bm_gpu_tns_set_split`, CPU-wave-aware split snapping (avoiding 1-chain spillover onto an extra 10-P-core wave when `gpu_frac == 0.0f`), and a 1-wave GPU latency floor guard that routes small-batch sequential sweeps (`CANON`, `MPO_APPLY`, `DMRG`) to CPU (`0/B`) when GPU single-wave latency exceeds full-CPU time.
- **Overflow-proof summaries & strict error priority.** Every synchronous and `_encode` GPU summary computes a componentwise `L_infinity` pre-scan followed by direct `/ scale` division with threadgroup barriers so RMS and peak summaries remain finite and accurate across `[1e-35f, 1e35f]`. Across CPU, GPU, HETERO, and `_encode` (for both `info == NULL` and `info != NULL`), `BM_ERR_NONFINITE` strictly outranks `BM_ERR_RANGE`. `BM_TNS_CPU` and `BM_TNS_HETERO` reject `MTLStorageModePrivate` buffers with `BM_ERR_ARG`; `BM_TNS_GPU` and `BM_TNS_AUTO` execute them on the device.

## Analytical & Physical Verification Proofs

Verified by `tests/test_tns.m` (`test_tns` on CPU; `tns_hw` on GPU, HETERO, and AUTO):

1. **Exact full-Hilbert-space $d^L$ contraction (`test_exact_dense_expect`).** Real and interleaved-complex random MPS chains ($L = 6, d = 2, \chi = 4$) and the spin-$1/2$ XXZ MPO ($D_W = 5$) are expanded into exact $2^6$ `double` statevectors and $64 \times 64$ dense Hamiltonians. Overlaps $\langle\psi|\psi\rangle$, $\langle\phi|\psi\rangle$, expectations $\langle\psi|H|\psi\rangle$, variances $\langle H^2\rangle - \langle H\rangle^2$, local observables $\langle S_i^z\rangle$, two-point correlators $\langle S_2^z S_j^x\rangle$, and Cauchy-Schwarz $|\langle\phi|\psi\rangle| \le \|\phi\|\|\psi\|$ all pass against the dense `double` reference.
2. **Isometry, Oseledets TT-SVD error bound, and exact entanglement entropy (`test_canonicalize_ttsvd`).**
   - Odd physical dimension ($d = 3, L = 5, \chi = 5$) left- and right-canonicalization preserves the full $3^5$ dense state to `< 1e-4`, normalizes $\|\psi\|_2 = 1$ to `< 1e-5`, and satisfies $\sum_s A_i^{s\dagger} A_i^s = I$ (left) and $\sum_s B_i^s B_i^{s\dagger} = I$ (right) to `< 1e-4`.
   - Truncating $L = 6, \chi_{\text{in}} = 6 \to \chi_{\text{out}} = 3$ satisfies the exact Oseledets Frobenius bound $\|\,|\psi\rangle - |\tilde\psi\rangle\,\|_2 \le \sqrt{\sum_{\text{disc}} s_k^2}$ with strictly positive discarded weight.
   - An $L = 6$ GHZ state $(|000000\rangle + |111111\rangle)/\sqrt{2}$ yields $S_{\text{vN}}(i) = \ln 2 \approx 0.693147$ on all five bonds to `< 1e-5`, while the product state $|000000\rangle$ yields $S_{\text{vN}}(i) < 10^{-6}$.
3. **Exact MPO-MPS dense matrix-vector and identity limits (`test_mpo_apply_exact`).** Applying the $L = 6$ XXZ MPO ($D_W = 5$) matches exact dense $H|\psi\rangle$ in `double` to `rel_l2 < 1e-4`, and applying the identity MPO ($D_W = 1$) preserves $|\psi\rangle$ to `rel_l2 < 1e-5` with discarded weight `< 1e-7`.
4. **TEBD unitary conservation, dense Trotter parity, and imaginary-time cooling (`test_tebd_dynamics`).**
   - Eight 2nd-order Suzuki-Trotter steps ($\Delta t = 0.05$) of a complex Néel state $|010101\rangle$ under the $L = 6$ Heisenberg AFM Hamiltonian match exact dense 2nd-order Trotter evolution in `double` to `< 1e-4`, preserve $\|\psi(t)\|_2 = 1$ to `< 1e-4`, and conserve $\langle H(t)\rangle$ within $O(\Delta t^2)$ (`< 2e-3`).
   - 140 imaginary-time steps ($\Delta\tau = 0.05$) from a random real MPS cool to the exact dense ED ground-state energy of the $L = 6$ Heisenberg AFM chain within `< 1e-2` with normalized $\|\psi\|_2 = 1$ (`< 1e-4`).
5. **Effective-Hamiltonian parity and Hermiticity (`test_heff_matvec_exact`).** $H_{\text{eff}}\Theta$ matches the pure-`double` 4-step reference to `rel_l2 < 1e-5` across odd ($d = 3, \chi = 11$) and medium ($\chi = 64$) shapes, executes finite $\chi = 128$, and satisfies $\langle\Theta_1|H_{\text{eff}}|\Theta_2\rangle = \langle\Theta_2|H_{\text{eff}}|\Theta_1\rangle$ to `< 1e-5`.
6. **DMRG exact ED ground states, monotonic variational descent, and Bethe-ansatz limit (`test_dmrg_physics`).**
   - For both $L = 8$ spin-$1/2$ Heisenberg AFM ($D_W = 5$) and critical Transverse-Field Ising ($J_z = h_x = 1, D_W = 3$), 6 two-site sweeps ($\chi = 16$) converge to the exact dense $2^8 \times 2^8$ ED ground-state energy to `< 1e-4`, exhibit monotonic Rayleigh-Ritz sweep energy descent $E_{k+1} \le E_k$, achieve Hamiltonian variance `< 2e-3`, and produce reflection-symmetric open-boundary entanglement profiles $S(i) = S(L-2-i)$ to `< 2e-3`.
   - On an $L = 32$ open spin-$1/2$ Heisenberg AFM chain ($\chi = 24$, 6 sweeps), DMRG converges to $E_0 \approx -13.9973$ (`|E_0 - (-13.9973)| < 0.02`), the central bulk bond energy $\frac{1}{2}(3\langle S_{15}^z S_{14}^z\rangle + 3\langle S_{15}^z S_{16}^z\rangle)$ matches the Bethe-ansatz thermodynamic limit $\frac{1}{4} - \ln 2 \approx -0.443147$ within `0.015`, and $\langle S_{15}^z S_{16}^z\rangle = \langle S_{15}^x S_{16}^x\rangle$ verifies $SU(2)$ spin-rotation isotropy.
7. **Hardware parity, private-buffer matrix, canaries, splits, and TSan stress (`tns_hw`).** Verifies CPU/GPU/HETERO/AUTO parity on all six operations (including odd $d = 3$, complex, batched MPO, and truncating paths), full private-buffer allow/reject matrix across all 4 modes and every buffer slot, `BM_ERR_NONFINITE > BM_ERR_RANGE` across CPU/GPU boundaries, `[1e-35f, 1e35f]` scaled summaries, single-CB 6-operation `_encode` chaining with `off4 = 4u` and `0xA5` guard canaries, extreme `0.01`/`0.99` HETERO splits + 66-call recalibration + 540-byte odd-chain 128B alignment, and 4-thread CPU + 4-caller shared-handle GPU/HETERO/`_encode` TSan stress (`0` races).

## Head-to-Head `bm vs` Benchmarks (Hot & Cold)

Each case races the fastest passing Apple-framework baseline built from what macOS ships: zero-malloc 10-core GCD drivers calling `Accelerate` (`cblas_sgemm` / `cblas_cgemm`, `$NEWLAPACK` `sgesdd_`, `sgesvd_`, `cgesdd_`, `cgesvd_`, `sgeqrf_`, `ssyevd_`) and `MPSGraph` (`exL1`, `exL0`, `L1`, `L0` with `.ev` on `expect` and `heff_matvec`). Every run used `bm vs <case> --cold --reps 3`. All 48 hot/cold checks pass, and all 12 `--corrupt ours|base` runs exit `1`.

Across the five whole-machine and batched-GPU workloads (`expect`, `canonicalize`, `mpo_apply`, `tebd`, `heff_matvec`), our baremetal engine wins **20/20 hot shapes** (`1.027x` to `2.603x` over fastest Accelerate/MPSGraph) and **19/20 cold shapes** (`1.021x` to `2.589x`, with only sub-millisecond GPU cold wakeup `0.902x` on `heff_matvec 32x5x256`).

### 1. `tns.hetero.expect.f32` (Batched MPS-MPO-MPS Overlap & Expectation Contraction)

| Size (`L x chi x B`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | vs Best MPSGraph (hot) | Ours `ov_rel` / `ex_rel` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `64x32x64` | `acc.cblas.10t` | 6.071 | 3.356 | **1.809x** | 6.745 | 5.106 | **1.321x** | 19.05x (`63.93 ms`) | `2.32e-07 / 3.82e-07` | pass |
| `64x64x32` | `acc.cblas.10t` | 14.248 | 10.764 | **1.324x** | 14.312 | 10.777 | **1.328x** | 4.24x (`45.66 ms`) | `2.21e-07 / 6.39e-07` | pass |
| `128x32x64` | `acc.cblas.10t` | 12.653 | 6.733 | **1.879x** | 12.871 | 6.849 | **1.879x** | 18.80x (`126.6 ms`) | `2.59e-07 / 3.41e-07` | pass |
| `128x64x32` | `acc.cblas.10t` | 29.135 | 21.570 | **1.351x** | 32.474 | 21.694 | **1.497x** | 4.20x (`90.50 ms`) | `3.30e-07 / 6.98e-07` | pass |

### 2. `tns.hetero.canonicalize.f32` (Batched MPS QR + TT-SVD Canonicalization & Entropy)

| Size (`L x chi x B`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `norm` / `ent` / `infid` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `32x16x128` | `acc.sgesvd.10t` | 11.810 | 7.237 | **1.632x** | 11.669 | 7.262 | **1.607x** | `2.35e-06 / 1.19e-06 / 1.38e-05` | pass |
| `32x32x64` | `acc.sgesdd.10t` | 18.261 | 15.731 | **1.161x** | 18.133 | 15.760 | **1.151x** | `5.24e-06 / 1.67e-06 / 2.77e-05` | pass |
| `64x16x128` | `acc.sgesvd.10t` | 26.221 | 16.101 | **1.629x** | 26.432 | 19.031 | **1.389x** | `5.57e-06 / 1.43e-06 / 2.56e-05` | pass |
| `64x32x64` | `acc.sgesdd.10t` | 41.754 | 37.259 | **1.121x** | 41.721 | 37.484 | **1.113x** | `1.12e-05 / 1.67e-06 / 5.75e-05` | pass |

Notice also that our pure-baremetal QR + Golub-Kahan SVD achieves ~5x tighter state-norm preservation (`2.35e-06` to `1.12e-05`) than Apple `$NEWLAPACK` (`1.21e-05` to `5.71e-05`).

### 3. `tns.hetero.mpo_apply.f32` (Batched MPO-MPS Zip-Up Compression, $D_W = 5$)

| Size (`L x chi x B`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `state_rel` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `32x16x64` | `acc.sgesdd.10t` | 17.364 | 12.140 | **1.430x** | 17.764 | 12.210 | **1.455x** | `7.27e-04` | pass |
| `32x32x32` | `acc.sgesdd.10t` | 35.001 | 34.070 | **1.027x** | 35.056 | 34.343 | **1.021x** | `7.91e-04` | pass |
| `64x16x64` | `acc.sgesdd.10t` | 37.616 | 25.257 | **1.489x** | 37.342 | 25.282 | **1.477x** | `6.41e-04` | pass |
| `64x32x32` | `acc.sgesdd.10t` | 76.751 | 71.921 | **1.067x** | 76.999 | 72.259 | **1.066x** | `1.01e-03` | pass |

### 4. `tns.hetero.tebd.f32` (Batched Complex 2nd-Order Suzuki-Trotter Heisenberg XXZ TEBD)

| Size (`L x chi x B x steps`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Ours `ent` / `infid` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `32x16x64x8` | `acc.cgesvd.10t` | 150.774 | 57.934 | **2.603x** | 149.869 | 59.235 | **2.530x** | `6.79e-05 / 1.48e-07` | pass |
| `32x32x32x8` | `acc.cgesdd.10t` | 462.297 | 190.255 | **2.430x** | 464.711 | 187.882 | **2.473x** | `8.34e-04 / 3.36e-06` | pass |
| `64x16x64x8` | `acc.cgesvd.10t` | 326.197 | 126.411 | **2.580x** | 325.742 | 128.892 | **2.527x** | `5.13e-05 / 5.46e-07` | pass |
| `64x32x32x4` | `acc.cgesdd.10t` | 534.028 | 205.301 | **2.601x** | 534.060 | 206.256 | **2.589x** | `5.02e-04 / 3.35e-06` | pass |

### 5. `gpu.tns.heff_matvec.f32` (Single-CB Batched DMRG $H_{\text{eff}}\Theta$ Contraction)

| Size (`chi x Dw x B`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | vs Best MPSGraph (hot) | Ours `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `32x5x256` | `acc.cblas.10t` | 0.736 | 0.484 | **1.519x** | 0.734 | 0.814 | 0.902x | 11.75x (`5.694 ms`) | `2.49e-07` | pass |
| `64x5x128` | `acc.cblas.10t` | 1.408 | 1.187 | **1.186x** | 1.614 | 1.155 | **1.398x** | 3.31x (`3.925 ms`) | `2.64e-07` | pass |
| `64x8x128` | `acc.cblas.10t` | 3.155 | 2.505 | **1.260x** | 3.119 | 2.501 | **1.247x** | 1.81x (`4.525 ms`) | `4.19e-07` | pass |
| `128x5x64` | `acc.cblas.10t` | 4.581 | 3.868 | **1.184x** | 4.585 | 3.850 | **1.191x** | 1.28x (`4.938 ms`) | `3.67e-07` | pass |

### 6. `gpu.tns.dmrg_sweep.f32` (Single-CB Pure-GPU Batched Two-Site DMRG Lanczos Sweep)

| Size (`L x chi x B`) | Fastest Apple Base | Hot Base (ms) | Hot Ours (ms) | **Hot Ratio** | Cold Base (ms) | Cold Ours (ms) | **Cold Ratio** | Base `energy_max_abs` | Ours `energy_max_abs` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `16x16x32` | `acc.sgesdd.10t` | 34.772 | 39.282 | 0.885x | 35.461 | 39.354 | 0.901x | `3.19e-05` | `2.24e-05` | pass |
| `32x16x16` | `acc.sgesdd.10t` | 48.812 | 102.536 | 0.476x | 48.692 | 102.249 | 0.476x | `1.17e-04` | `7.25e-05` | pass |
| `32x32x8` | `acc.sgesdd.10t` | 48.071 | 374.677 | 0.128x | 48.044 | 374.664 | 0.128x | `1.37e-04` | `7.63e-05` | pass |
| `64x16x8` | `acc.sgesdd.10t` | 58.657 | 229.738 | 0.255x | 57.671 | 230.021 | 0.251x | `6.54e-04` | `2.69e-04` | pass |

**Architectural note on pure-GPU DMRG scaling.** Two-site DMRG sweeps contain $2(L-1)$ strictly sequential bond updates per sweep (`124` to `252` dependent steps across 2 sweeps), each executing 12 Lanczos iterations plus a `64x64` (`chi=32`) or `32x32` (`chi=16`) SVD. Because the single-CB GPU kernel maps one 128-thread threadgroup per chain, small batches (`B = 8` or `16`) leave `20%` to `60%` of the 20 GPU cores idle while serializing ~200 threadgroup barriers per bond against 10 performance cores running AMX-accelerated `Accelerate sgesdd_`. At `B = 32` (`16x16x32`), the GPU approaches parity (`0.901x` cold) while delivering `1.4x–2.4x` lower energy error than Accelerate across all four shapes. For small-batch DMRG in production, callers should use `BM_TNS_HETERO` or `BM_TNS_AUTO`, whose 1-wave latency guard automatically dispatches small-batch DMRG to the 10-core NEON CPU (`0/B` split in the survey below, matching or outperforming Accelerate).

## 20-Shape Deterministic Survey (`seed=152`)

Twenty deterministic shapes spanning all six operations, real and complex arithmetic, odd physical dimension ($d = 3$), truncating canonicalization, and 2-sweep DMRG were measured across `BM_TNS_CPU`, `BM_TNS_GPU`, and `BM_TNS_HETERO` (after warm-up): **20/20 pass**, worst GPU/HETERO vs CPU parity `4.84e-06`.

| # | Op | Shape | CPU (ms) | GPU (ms) | HETERO (ms) | GPU/CPU | HET/CPU | Split (G/C) | Parity |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `expect` | `L=16, d=2, chi=8, dw=5, B=96` | 0.25 | 4.46 | 0.71 | 0.06x | 0.35x | 8/88 | `7.14e-08` (ok) |
| 2 | `canon` | `L=24, chi=32->32, B=8` | 1.55 | 16.57 | 1.95 | 0.09x | 0.79x | 0/8 | `0.00e+00` (ok) |
| 3 | `mpo_apply` | `L=12, chi=8, dw=5, B=32` | 0.52 | 2.53 | 0.57 | 0.21x | 0.92x | 0/32 | `0.00e+00` (ok) |
| 4 | `tebd` | `L=32, chi=8, B=24, st=4, cpx` | 3.65 | 15.09 | 3.71 | 0.24x | 0.98x | 4/20 | `1.22e-07` (ok) |
| 5 | `heff` | `chi=32, dw=8, B=256` | 4.35 | 3.34 | 3.44 | **1.30x** | **1.26x** | 146/110 | `3.36e-07` (ok) |
| 6 | `dmrg` | `L=12, chi=12, B=32, sw=2` | 8.79 | 19.42 | 8.89 | 0.45x | 0.99x | 0/32 | `0.00e+00` (ok) |
| 7 | `expect` | `L=96, d=2, chi=8, dw=5, B=16, cpx` | 0.64 | 3.87 | 3.93 | 0.16x | 0.16x | 6/10 | `0.00e+00` (ok) |
| 8 | `canon` | `L=96, chi=24->12, B=16` | 7.01 | 48.69 | 7.45 | 0.14x | 0.94x | 0/16 | `0.00e+00` (ok) |
| 9 | `mpo_apply` | `L=32, chi=32, dw=5, B=16` | 17.18 | 99.16 | 18.48 | 0.17x | 0.93x | 0/16 | `0.00e+00` (ok) |
| 10 | `tebd` | `L=48, chi=24, B=24, st=4, real` | 62.13 | 96.04 | 63.18 | 0.65x | 0.98x | 14/10 | `4.84e-06` (ok) |
| 11 | `heff` | `chi=64, dw=4, B=128` | 4.12 | 1.48 | 4.04 | **2.79x** | **1.02x** | 98/30 | `2.73e-07` (ok) |
| 12 | `dmrg` | `L=16, chi=12, B=64, sw=2` | 27.15 | 62.86 | 27.58 | 0.43x | 0.98x | 0/64 | `0.00e+00` (ok) |
| 13 | `expect` | `L=8, d=3, chi=24, dw=4, B=24` | 0.24 | 0.57 | 0.51 | 0.43x | 0.48x | 4/20 | `1.43e-07` (ok) |
| 14 | `canon` | `L=32, chi=32->32, B=32` | 8.56 | 24.27 | 11.09 | 0.35x | 0.77x | 0/32 | `0.00e+00` (ok) |
| 15 | `mpo_apply` | `L=8, chi=12, dw=5, B=64` | 0.95 | 4.39 | 1.59 | 0.22x | 0.60x | 0/64 | `0.00e+00` (ok) |
| 16 | `tebd` | `L=48, chi=16, B=16, st=4, cpx` | 18.01 | 47.63 | 21.17 | 0.38x | 0.85x | 6/10 | `4.94e-07` (ok) |
| 17 | `heff` | `chi=48, dw=8, B=256` | 11.33 | 3.82 | 6.50 | **2.97x** | **1.74x** | 210/46 | `3.62e-07` (ok) |
| 18 | `dmrg` | `L=24, chi=16, B=32, sw=2` | 50.59 | 71.38 | 48.95 | 0.71x | **1.03x** | 0/32 | `0.00e+00` (ok) |
| 19 | `expect` | `L=96, d=2, chi=12, dw=5, B=16` | 0.23 | 4.89 | 2.63 | 0.05x | 0.09x | 6/10 | `0.00e+00` (ok) |
| 20 | `heff` | `chi=32, dw=5, B=256` | 1.11 | 0.48 | 1.73 | **2.33x** | 0.65x | 176/80 | `2.06e-07` (ok) |

## 30-Second Sustained Thermal Holds

Two 30-second back-to-back thermal holds verify sustained whole-machine and GPU stability without thermal throttling (`NSProcessInfoThermalStateNominal` throughout):

| Workload | Shape | Duration | Calls | Median (ms) | First 5s (ms) | Last 5s (ms) | Drift | Throughput | Thermal State |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `tns.hetero.expect.f32` | `64x32x64` | 30.0 s | 9,060 | 3.295 | 3.298 | 3.295 | **-0.09%** | 10.19 GB/s | `nominal -> nominal` |
| `gpu.tns.heff_matvec.f32` | `64x5x128` | 30.0 s | 26,545 | 1.126 | 1.128 | 1.126 | **-0.18%** | 33.53 GB/s (`2.384 TFLOP/s`) | `nominal -> nominal` |

## Verification & Hygiene Summary

- **Compiler & Header Strictness:** C11 and C++17 `-Wall -Wextra -Wpedantic -Werror` clean on `include/baremetal/tns.h` and `include/baremetal/baremetal.h`; `-Wall -Wextra -Werror` (`0` warnings) across Release, Debug, ASan+UBSan, and TSan builds.
- **Sanitizers:** Debug `test_tns` + `tns_hw` pass; ASan+UBSan (`halt_on_error=1`) `test_tns` + `tns_hw` + 6/6 `bm vs --quick --reps 1` pass; TSan (`halt_on_error=1`) `test_tns` + `tns_hw` pass with `0` data races.
- **Binary & ISA Purity:** `otool -L build/libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `libSystem.B.dylib`, `CoreFoundation`, and `libobjc.A.dylib`; `nm -u` contains zero Apple compute symbols; `sme_streaming_only` confirms zero SVE/SME outside streaming kernels; `bm info` is byte-identical to `origin/main`.
- **Corruption & Stability Gates:** `12/12` `bm vs <case> --corrupt ours|base` exit `rc=1`; `3x` `test_tns hw` stress passes with `0` failures.
