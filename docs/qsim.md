# Quantum Circuit Statevector Simulator and Differentiable Adjoint Engine (`qsim`)

`qsim` is a whole-machine baremetal quantum statevector simulator, multi-term Pauli Hamiltonian expectation engine, exact Born-rule shot sampler, and `O(1)`-memory differentiable adjoint-state gradient engine for Apple silicon.

All core code in `libbaremetal.dylib` is 100% Apple-compute-free (zero links or symbols from `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML`), exposes a strict C11 public API in `include/baremetal/qsim.h`, uses normal-mode ARM64 NEON across 10 performance cores (zero SVE instructions outside streaming mode), and compiles all Metal compute shaders at runtime under `MTLMathModeSafe` with deterministic 48-bit Knuth `TwoSum` reductions.

## Hardware Target and Reference Ceilings

All measurements were collected on a dedicated, idle machine:

- **System:** Apple M4 Pro (`Mac16,7`), macOS 27.2 (`26B123`)
- **CPU:** 10 P-cores + 4 E-cores (`229 GB/s` streaming reference via `bm mem`, 10 threads)
- **GPU:** 20-core Apple G16 Metal GPU (`247 GB/s` streaming reference)
- **Memory:** 24 GiB LPDDR5X unified memory (`24 MiB` SLC, `128 B` cache lines)

For an `n`-qubit complex64 statevector (`N = 2^n` amplitudes, `8 * N` bytes):

- **Single unfused gate bandwidth ceiling:** reading and writing `N` complex64 amplitudes moves `16 * N` bytes. At the `247 GB/s` GPU DRAM ceiling, a single 2-qubit gate on `n = 25` (`536.9 MB` traffic) has a physical lower bound of `2.17 ms`. Our `bm_gpu_qsim_apply_2q_f32` achieves **`2.245 ms` (`241.2 GB/s`, 97.7% of the GPU DRAM ceiling)**.
- **Effective gate bandwidth and throughput for `G`-gate circuits:**
  - Effective gate bandwidth: `GB/s_eff = (2 * 8 * 2^n * G) / t_sec / 1e9`
  - Effective gate throughput: `Ggates/s = (2^n * G) / t_sec / 1e9`
  - For adjoint differentiation (forward statevector + reverse statevector + adjoint co-state sweep): `GB/s_eff = (6 * 8 * 2^n * G) / t_sec / 1e9`
- **Why `k <= 6` fusion breaks the DRAM wall:** fusing `g` gates acting on `k <= 6` qubits into a single register-shuffle / threadgroup-SRAM pass replaces `g` full DRAM sweeps with `1` DRAM sweep, amplifying effective bandwidth by up to `g`x (`23.4x` pass reduction on `22x12` brickwork -> **`4,391 GB/s` GPU**, **`4,703 GB/s` whole-machine HETERO**, **`271.7 Ggates/s`**).
- **Memory bounds on 24 GiB unified memory:** `BM_QSIM_MAX_QUBITS = 30` (`2^30 * 8 B = 8.0 GiB` max single-statevector API bound); all benchmark shapes stay strictly `<= 6 GiB` total RSS (`n <= 25`, `256 MiB` per statevector, harness cap `n <= 28`).

## Architecture (5 Pillars)

### Pillar 1: Core Gate Primitives (`1q`, `2q`, `diag` / `MCPHASE`)

- **CPU (`src/cpu_qsim.c`):** 10-core normal-mode ARM64 NEON (`vld2q_f32` / `vst2q_f32` deinterleaved complex FMA) for contiguous strides (`q >= 2` for 1q, `q_lo >= 2` for 2q), with exact scalar fallback for low-bit strides and in-place / out-of-place parity. Multi-controlled phase (`BM_QSIM_DIAG_MCPHASE`), small-table (`BM_QSIM_DIAG_TABLE`, `<= 12` targets), and full-diagonal (`BM_QSIM_DIAG_FULL`) operators share a unified range executor.
- **GPU (`src/gpu_qsim.m`):** `qsim_apply_1q_f32`, `qsim_apply_2q_f32`, and `qsim_apply_diag_f32` execute directly on Metal buffers with `MTLMathModeSafe`. All complex64 and float buffers enforce strict alignment (`8 B` / `4 B`), range, overlap, and `pso.maxTotalThreadsPerThreadgroup` checks prior to opening any command encoder.

### Pillar 2: DAG Topological Multi-Qubit Fusion (`k <= 6`) and Diagonal Phase Batching

- **DAG topological planner (`bm_qsim_plan_build`):**
  1. Greedily harvests commuting diagonal gates (`Z`, `S`, `SDG`, `T`, `TDG`, `PHASE`, `CZ`, `CPHASE`, `MCPHASE`, `RZ`, `RZZ`) spanning `> max_k` qubits into a single `QSIM_STEP_DIAG_BATCH` step.
  2. Builds maximal `k <= 6` fused sub-circuit blocks (`QSIM_STEP_BLOCK`), preserving exact causal dependencies across blocked qubits, then performs exact `double`-precision algebraic peephole contraction (`1q+1q -> 1q`, `1q+2q -> 2q`, `2q+2q -> 2q` on matching qubits) before emitting `float32` gate matrices.
  3. Pads blocks on `n >= 6` circuits to `k = 6` using the lowest unused qubits so every fused block executes on a uniform `64`-amplitude SIMD-group tile.
- **GPU execution:**
  - `qsim_block6_direct_f32`: 128 threads (`4` SIMD-groups), each 32-thread SIMD-group holds all `64` amplitudes of a `k = 6` block in registers (`a0`, `a1`) and executes `q0..q4` via `simd_shuffle_xor` and `q5` in-register with zero threadgroup barriers.
  - `qsim_block6_coalesced_f32`: when at most `2` of the lowest `4` qubits belong to the block (and `b_count >= 16`), stages `16` consecutive blocks into conflict-free `tg_re[64 * 17]` / `tg_im[64 * 17]` (`8.7 KiB` TG SRAM) to achieve coalesced DRAM loads/stores before running the register-shuffle gate sequence.
  - `qsim_diag_batch_f32`: stages up to `256` `DiagOp` entries into threadgroup SRAM (`s_ops[256]`) and accumulates phase in exact 32-bit unsigned fixed-point turns (`uint32_t`, `2^-32` turns = `1.46e-9 rad` resolution, exact hardware mod-1 wraparound, zero double-float carry overhead), followed by a single `cos` / `sin` per amplitude.
- **CPU execution:** 4-wide NEON (`exec_block_gates_neon4`) for both high-qubit (`qubits[0] >= 2`) and low-qubit (`qubits[0] < 2`) blocks, plus 32-bit fixed-point phase accumulation in `diag_batch_part`.
- **Zero-wait composable encoders (`*_encode`):** every pillar exposes a single-command-buffer Metal encoder backed by an `MTLSharedEvent`-synchronized per-slot scratch pool (`BmQsimScratchPool`, zero `[cb addCompletedHandler:...]`), enabling multi-pillar chaining on `MTLStorageModePrivate` or `MTLStorageModeShared` buffers with arbitrary aligned offsets.

### Pillar 3: Single-Pass Multi-Term Symplectic Pauli Expectation

Each Hamiltonian term `c_m * P_m` is encoded in symplectic `(x_mask, z_mask)` bitmasks (`bit q: (0,0)=I, (1,0)=X, (0,1)=Z, (1,1)=Y`):

- **GPU (`encode_pauli_with_scratch`):**
  - `x_mask == 0` (`I`, `Z`, `ZZ`) and local terms (`x_mask < 256`) execute in `qsim_pauli_expect_part_f32` using `simd_shuffle_xor` (`x_mask < 32`) and `s_psi[256]` TG SRAM (`32 <= x_mask < 256`) in one pass over `psi`.
  - Non-local terms (`x_mask >= 256`) are sorted and grouped on the host by shared `x_mask` (so `XX` and `YY` on `(q, q+1)` share one pair load) and dispatched to `qsim_pauli_high_xm_f32` (`grid = (h_ntg, n_hgroups, 1)`), streaming contiguous `N/2` amplitude pairs `(psi[u], psi[u ^ x_mask])` with `2x` Hermitian pairing and 48-bit Knuth `TwoSum` reduction.
- **CPU (`pauli_part`):** 256-amplitude L1-resident tiles with 4-wide NEON `p_buf` norm-squared, 4-wide NEON `Z`/`ZZ`/`X`/`XX`/`Y`/`YY` sign masks (`sgn4_tbl[zm & 3]`), `O(1)` tile shortcut when `(zm & 255) == 0`, and the exact same `(base & msb) != 0` half-skip predicate as the GPU so any 256-aligned GPU/CPU split partitions every pair `{u, u ^ x_mask}` uniquely without double-counting.

### Pillar 4: Exact Born-Rule Shot Sampler

- Counter-based **Philox4x32-10** PRNG generates identical 48-bit uniform deviates `u_s in [0, 1)` for shot index `s` on CPU, GPU, and HETERO.
- Block probabilities (`256` amplitudes/block) are accumulated in `double` (CPU) or 48-bit Knuth `TwoSum` (GPU), scanned via a 3-level hierarchical exclusive prefix sum (`qsim_born_scan_chunk_f32` / `qsim_born_scan_add_f32`), and inverted via `O(log(N/256))` binary search plus intra-block scan (`qsim_born_shots_f32`).

### Pillar 5: Differentiable Adjoint-State Gradient Engine (`O(1)` Memory)

Computes exact `E(theta) = <psi(theta)| H |psi(theta)>` and `dE/dtheta_p = 2 Re(<lambda_k | (dU_k / dtheta_p) | psi_{k-1}>)` for all 12 parameterized gate kinds (`RX`, `RY`, `RZ`, `PHASE`, `CPHASE`, `CRX`, `CRY`, `CRZ`, `RXX`, `RYY`, `RZZ`, `MCPHASE`) in a single Metal command buffer using only **two** statevectors (`psi_w` and `lam_w`), regardless of circuit depth:

1. Forward fused sweep into `psi_w`.
2. Hamiltonian application `|lam_w> = H |psi_w>` and `E = Re(<psi_w | lam_w>)`.
3. Reversed-DAG fused `k <= 6` backward sweep (`qsim_adj_block6_coalesced_f32` for `qubits[0] >= 3` and `qsim_adj_block6_f32` otherwise):
   - `qsim_adj_block6_coalesced_f32` coalesces `8` blocks (`64 B` full Apple GPU cache sectors) in `s_psi[64][9] + s_lam[64][9] + sg_g[4*64] = 11.0 KiB` TG SRAM (`2` threadgroups / core occupancy, zero bank conflicts).
   - Uncomputes `|psi> <- U_g^dagger |psi>`, accumulates `2 Re(<lam | (dU_g / dtheta) | psi>)` across each SIMD-group via `simd_sum` into per-SIMD-group 48-bit `TwoSum` accumulators (zero global atomics), and backpropagates `|lam> <- U_g^dagger |lam>`.
4. Deterministic per-block reduction (`qsim_adj_accum_grad_f32`) and finalization (`qsim_adj_finalize_f32`).

### Whole-Machine Adaptive `BM_QSIM_HETERO`

- Shape-keyed online calibration measures GPU rate `r_g`, CPU rate `r_c`, and hardware submit-to-start latency `cb.GPUStartTime - cb.kernelStartTime` (isolated from concurrent CPU execution time) to equalize completion time across GPU and 10-core NEON with `128 B` cache-line-disjoint boundaries.
- **SLC-aware multi-step circuit routing:** on M4 Pro (`24 MiB` SLC), multi-step fused circuits with `n < 24` (`<= 64 MiB` statevector) stay in a single Metal command buffer to preserve GPU L2/SLC residency across steps instead of flushing cache lines across the CPU/GPU coherency fabric between steps. At `n >= 24` (`>= 128 MiB`, `>= 5.3x` SLC, strictly LPDDR5X DRAM-bound), `BM_QSIM_HETERO` splits each fused step across the 20-core GPU and 10 P-cores, exceeding pure-GPU throughput (`4,589–4,703 GB/s` effective gate bandwidth).

## Analytical Proofs and Verification Coverage

`tests/test_qsim.m` validates every pillar against independent pure-`double` references across CPU, GPU (`MTLStorageModeShared` and `MTLStorageModePrivate`), AUTO, and HETERO (including extreme `0.01` / `0.99` user splits):

1. **Exact closed-form circuits:** Bell state `(|00> + |11>)/sqrt(2)`, `n`-qubit GHZ state, Toffoli truth-table permutation across all 8 computational inputs, and `MCPHASE` phase flip on `|11...1>`.
2. **Analytical QFT proof:** exact comparison against closed-form `QFT|x>_k = N^{-1/2} exp(2 pi i x k / N)` and exact delta recovery `QFT|f_m> = |m>` on single-frequency plane waves (`rel_l2 < 5e-7`).
3. **Unitarity conservation:** `|<psi|psi> - 1| < 1e-5` across deep random brickwork circuits (`RY`, `RZ`, `CNOT`, `RZZ`, `CPHASE`, `SWAP`, `Toffoli`, `MCPHASE`).
4. **Exact Quantum Parameter-Shift Rule + Central Finite-Difference proof:** for every parameterized gate type (`RX`, `RY`, `RZ`, `PHASE`, `CPHASE`, `RZZ`, `MCPHASE`), adjoint gradients match the exact analytical parameter-shift identity `dE/dtheta = 0.5 * (E(theta + pi/2) - E(theta - pi/2))` (and `4th`-order / central finite differences) to `< 1e-5` relative L2 error, including shared/tied `param_idx` parameters.
5. **Born-rule chi-squared & Philox determinism proof:** Pearson chi-squared goodness-of-fit against exact `|psi_i|^2` probabilities (`p > 0.01`), exact bit-for-bit shot repeatability across CPU, GPU, and HETERO for identical seeds, and distinct streams for distinct seeds.
6. **Negative, boundary, and concurrency checks:** invalid qubit indices, duplicate `q0 == q1`, non-finite / extreme float ratios (`> 1e18`), aliasing / partial buffer overlaps, minimal `n_qubits = 1, 2`, single-CB `_encode` chaining with `0xA5` sentinel canaries immediately at `off + documented_bytes` (including `off = 8`), and 4-thread CPU + 4-caller GPU/HETERO stress verified under Release, Debug, ASan+UBSan (`halt_on_error=1`), and TSan (`0` data races).

## Shootouts and Fusion Ablation

### CPU (10-Core NEON) vs GPU (20-Core G16) vs Whole-Machine HETERO

Brickwork circuits (`RY`, `RZ`, `CNOT`/`RZZ`/`CPHASE`, `depth = 8` for `n <= 24`, `depth = 6` for `n = 25`), median of 5 reps (`3` reps for `n >= 24`):

| `n` | Gates | CPU 10c (ms) | GPU 20c (ms) | HETERO (ms) | GPU / CPU | HETERO / GPU | GPU GB/s | HETERO GB/s | HETERO Ggates/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 236 | 0.083 | 0.442 | 0.458 | 0.19x | 0.97x | 35.0 | 33.8 | 2.1 |
| 14 | 276 | 0.218 | 0.591 | 0.599 | 0.37x | 0.99x | 122.5 | 120.8 | 7.5 |
| 16 | 316 | 2.076 | 0.726 | 0.721 | 2.86x | 1.01x | 456.6 | 459.3 | 28.7 |
| 18 | 356 | 3.290 | 1.926 | 0.716 | 1.71x | 2.69x | 775.3 | 2,084.3 | 130.3 |
| 20 | 396 | 9.681 | 2.428 | 1.691 | 3.99x | 1.44x | 2,736.0 | 3,928.2 | 245.5 |
| 22 | 436 | 35.798 | 7.206 | 7.270 | 4.97x | 0.99x | 4,060.5 | 4,024.5 | 251.5 |
| 24 | 476 | 145.742 | 30.354 | 30.315 | 4.80x | 1.00x | 4,209.5 | 4,215.0 | 263.4 |
| 25 | 372 | 191.487 | 48.056 | 45.937 | 3.98x | **1.05x** | 4,155.9 | **4,347.6** | **271.7** |

CPU wins at `n <= 14` (where statevectors `<= 128 KiB` stay inside P-core L1/L2 without Metal command-buffer dispatch latency), validating `BM_QSIM_AUTO`'s crossover at `n = 14`. Above `n = 14`, GPU beats 10-core NEON by `2.9x–5.0x`, and at `n = 24–25` (`128–256 MiB`, DRAM-bound), whole-machine `BM_QSIM_HETERO` beats pure GPU (`+5%` in this shootout; `+8.0%` at `24x8` in `bm vs` below).

### Fusion Ablation: `BM_QSIM_CIRCUIT_NO_FUSE` vs Fused `k = 6` (GPU)

| Workload | Total Gates | `NO_FUSE` Steps | `NO_FUSE` (ms) | `NO_FUSE` GB/s | `FUSED` Steps (`diag`) | `FUSED` (ms) | `FUSED` GB/s | Pass Reduction | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Brickwork `22x12` | 654 | 654 | 3,538.491 | 12.4 | 28 (0) | 10.254 | 4,280.3 | **23.4x** | **345.09x** |
| QFT `n = 22` | 264 | 264 | 861.195 | 20.6 | 10 (3) | 10.468 | 1,692.5 | **26.4x** | **82.27x** |

## Head-to-Head `bm vs` Benchmarks (`--sweeps 2 --reps 10 --cold`)

Every case races our engine against all applicable Apple frameworks (`MPSGraph` across `L1`, `L0`, `exL1`, `exL0` with `MTLSharedEvent`, `Accelerate` `cblas_cgemm` / `vDSP`) and zero-malloc 10-core GCD / 1T CPU baselines, automatically selecting the fastest verified baseline for each shape. All 24/24 shapes pass strict `&&` 100%-element pure-`double` verification, and all `12/12` `--corrupt ours|base` probes exit `1`.

### 1. `gpu.qsim.gate2q.f32` (Single Arbitrary `U(4)` 2-Qubit Gate)

| Size | Fastest Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours GB/s | vs `MPSGraph` | Ours `rel_l2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `20` | `gcd.10c` | 0.234 | 0.155 | **1.51x** | 0.240 | 0.212 | **1.13x** | 108.7 | 8.1x | `5.05e-08` |
| `22` | `gcd.10c` | 0.478 | 0.317 | **1.51x** | 0.481 | 0.322 | **1.50x** | 215.1 | 6.4x | `5.10e-08` |
| `24` | `gcd.10c` | 1.834 | 1.161 | **1.58x** | 3.374 | 1.179 | **2.86x** | 231.2 | 7.7x | `5.13e-08` |
| `25` | `gcd.10c` | 3.993 | 2.245 | **1.78x** | 6.854 | 2.284 | **3.00x** | **241.2** | **8.1x** | `5.12e-08` |

### 2. `gpu.qsim.circuit.f32` (Fused `k <= 6` Deep Brickwork Circuit, GPU)

| Size | Fastest Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours GB/s | vs `MPSGraph` | Ours `rel_l2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `18x12` | `gcd.10c` | 33.959 | 0.732 | **46.37x** | 30.330 | 1.065 | **28.48x** | 3,064 | **125x** | `6.40e-07` |
| `20x12` | `gcd.10c` | 68.717 | 2.391 | **28.74x** | 73.206 | 2.375 | **30.82x** | 4,170 | **140x** | `6.89e-07` |
| `22x12` | `gcd.10c` | 216.234 | 10.035 | **21.55x** | 215.439 | 10.087 | **21.36x** | **4,391** | **136x** | `7.10e-07` |
| `24x8` | `gcd.10c` | 622.287 | 30.026 | **20.73x** | 681.339 | 30.011 | **22.70x** | 4,257 | **125x** | `6.50e-07` |

### 3. `qsim.hetero.circuit.f32` (Whole-Machine GPU + 10-Core NEON Circuit)

| Size | Fastest Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours GB/s | vs `MPSGraph` | Ours `rel_l2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `20x12` | `gcd.10c` | 67.619 | 2.391 | **28.28x** | 70.528 | 2.381 | **29.63x** | 4,171 | **140x** | `6.99e-07` |
| `22x12` | `gcd.10c` | 214.372 | 10.088 | **21.25x** | 213.935 | 10.037 | **21.31x** | 4,355 | **136x** | `1.03e-06` |
| `24x8` | `gcd.10c` | 635.919 | 28.434 | **22.37x** | 618.948 | 28.044 | **22.07x** | **4,589** | **132x** | `8.69e-07` |
| `25x6` | `gcd.10c` | 902.391 | 43.148 | **20.91x** | 902.841 | 43.353 | **20.83x** | **4,657** | **146x** | `6.49e-07` |

At `24x8` (`128 MiB`), `qsim.hetero.circuit.f32` (`28.04–28.43 ms`, `4,589 GB/s`) outperforms pure-GPU `gpu.qsim.circuit.f32` (`30.01–30.03 ms`, `4,257 GB/s`) in both hot and cold modes.

### 4. `gpu.qsim.qft.f32` (Exact `n`-Qubit Quantum Fourier Transform)

| Size | Fastest Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours GB/s | vs `MPSGraph` | Ours `rel_l2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `18` | `mpsg.l0/exl0.ev` | 4.910 | 0.600 | **8.18x** | 4.917 | 0.616 | **7.99x** | 1,259 | **8.2x** | `3.16e-07` |
| `20` | `gcd.10c` / `mpsg` | 15.079 | 2.342 | **6.44x** | 16.683 | 2.354 | **7.09x** | 1,579 | **7.1x** | `3.80e-07` |
| `22` | `gcd.10c` | 44.834 | 10.430 | **4.30x** | 42.743 | 10.431 | **4.10x** | 1,700 | **6.6x** | `3.96e-07` |
| `24` | `gcd.10c` | 182.116 | 48.713 | **3.74x** | 180.730 | 48.702 | **3.71x** | **1,720** | **5.8x** | `3.97e-07` |

### 5. `qsim.hetero.pauli.f32` (Whole-Machine Single-Pass Multi-Term Pauli Expectation)

| Size | Fastest Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours GB/s | vs `MPSGraph` | Ours `rel` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `18x64` | `gcd.10c` / `vdsp` | 1.125 | 0.366 | **3.07x** | 0.905 | 0.242 | **3.74x** | 8.86 | **46x–69x** | `1.01e-07` |
| `20x64` | `gcd` / `vdsp.10c` | 4.489 | 1.017 | **4.41x** | 4.504 | 1.035 | **4.35x** | 14.62 | **57x** | `2.72e-07` |
| `22x64` | `vdsp.10c` | 13.858 | 3.362 | **4.12x** | 13.859 | 3.660 | **3.79x** | 11.19 | **65x** | `1.55e-06` |
| `24x32` | `gcd.10c` (`vdsp` failed accuracy) | 34.516 | 4.678 | **7.38x** | 34.691 | 4.998 | **6.94x** | **28.70** | **99x** | `1.52e-06` |

Note: at `24x32`, single-precision `vDSP_sve` lost accuracy on the near-zero expectation `E = -0.00048` (`rel > 1e-4`), so `bm vs` disqualified `vdsp.10c` and raced against double-accumulated `gcd.10c` while our 48-bit Knuth `TwoSum` kernel achieved `rel = 1.52e-06`.

### 6. `gpu.qsim.adjoint.f32` (`O(1)`-Memory Differentiable Adjoint-State Gradient)

| Size | Fastest Base | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours GB/s | vs `MPSGraph` | Ours `g_rel` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `16x8` | `cpu.1t` / `gcd.10c` | 46.119 | 5.280 | **8.74x** | 45.092 | 5.294 | **8.52x** | 188.8 | **17.7x** | `2.33e-06` |
| `18x8` | `gcd.10c` | 90.440 | 10.060 | **8.99x** | 86.067 | 10.066 | **8.55x** | 446.9 | **29.8x** | `4.15e-06` |
| `20x8` | `gcd.10c` | 217.561 | 20.901 | **10.41x** | 219.912 | 20.869 | **10.54x** | 955.3 | **56.7x** | `9.36e-06` |
| `22x6` | `gcd.10c` | 482.722 | 47.950 | **10.07x** | 478.309 | 47.986 | **9.97x** | **1,374** | **76.6x** | `2.13e-05` |

## 20-Shape Deterministic Random Survey (`seed=122`)

Twenty non-default shapes sampled deterministically via Python `random.Random(122)` across all 6 cases (`--sweeps 1 --reps 5`). All **20/20** passed pure-`double` verification (`check=pass`):

| # | Case | Shape | Fastest Base | Base (ms) | Ours (ms) | Ratio | Ours GB/s | vs `MPSGraph` | Check |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `gpu.qsim.gate2q.f32` | `23` | `gcd.10c` | 0.908 | 0.639 | **1.42x** | 209.9 | 6.8x | pass |
| 2 | `gpu.qsim.gate2q.f32` | `18` | `gcd.10c` | 0.053 | 0.109 | 0.49x | 38.4 | 4.4x | pass |
| 3 | `gpu.qsim.gate2q.f32` | `19` | `gcd.10c` | 0.137 | 0.144 | 0.95x | 58.2 | 5.4x | pass |
| 4 | `gpu.qsim.circuit.f32` | `16x10` | `cpu.1t` | 11.501 | 0.417 | **27.58x** | 993.3 | 57.6x | pass |
| 5 | `gpu.qsim.circuit.f32` | `17x14` | `gcd.10c` | 26.731 | 0.782 | **34.18x** | 1,577 | 74.6x | pass |
| 6 | `gpu.qsim.circuit.f32` | `23x8` | `gcd.10c` | 298.209 | 14.215 | **20.98x** | 4,305 | 130x | pass |
| 7 | `gpu.qsim.circuit.f32` | `21x8` | `gcd.10c` | 85.697 | 3.146 | **27.24x** | 4,436 | 143x | pass |
| 8 | `qsim.hetero.circuit.f32` | `24x10` | `gcd.10c` | 737.229 | 33.964 | **21.71x** | **4,703** | **138x** | pass |
| 9 | `qsim.hetero.circuit.f32` | `21x9` | `gcd.10c` | 93.525 | 3.501 | **26.72x** | 4,486 | 144x | pass |
| 10 | `qsim.hetero.circuit.f32` | `23x10` | `gcd.10c` | 376.704 | 17.299 | **21.78x** | 4,423 | 133x | pass |
| 11 | `gpu.qsim.qft.f32` | `15` | `cpu.1t` | 0.710 | 0.502 | **1.41x** | 132.7 | 2.6x | pass |
| 12 | `gpu.qsim.qft.f32` | `19` | `mpsg.exl1.ev` | 9.074 | 1.149 | **7.90x** | 1,453 | 7.9x | pass |
| 13 | `gpu.qsim.qft.f32` | `21` | `gcd.10c` | 25.986 | 4.836 | **5.37x** | 1,672 | 7.0x | pass |
| 14 | `qsim.hetero.pauli.f32` | `23x96` | `vdsp.10c` | 47.318 | 5.494 | **8.61x** | 12.22 | **114x** | pass |
| 15 | `qsim.hetero.pauli.f32` | `17x96` | `gcd.10c` | 0.866 | 0.336 | **2.58x** | 3.12 | 36.6x | pass |
| 16 | `qsim.hetero.pauli.f32` | `23x48` | `vdsp.10c` | 21.641 | 3.480 | **6.22x** | 19.28 | 87.3x | pass |
| 17 | `qsim.hetero.pauli.f32` | `21x96` | `vdsp.10c` | 11.677 | 2.742 | **4.26x** | 6.12 | 53.9x | pass |
| 18 | `gpu.qsim.adjoint.f32` | `15x6` | `cpu.1t` | 16.400 | 2.121 | **7.73x** | 164.6 | 25.8x | pass |
| 19 | `gpu.qsim.adjoint.f32` | `21x7` | `gcd.10c` | 326.778 | 29.909 | **10.93x** | 1,225 | **69.7x** | pass |
| 20 | `gpu.qsim.adjoint.f32` | `17x6` | `gcd.10c` | 46.806 | 6.227 | **7.52x** | 254.6 | 20.1x | pass |

For single unfused 2-qubit gates (`gpu.qsim.gate2q.f32`), `n = 18` (`2 MiB`) and `n = 19` (`4 MiB`) sit below the single-dispatch GPU crossover against L2-resident 10-core CPU (`0.49x` and `0.95x`, while still `4.4x–5.4x` ahead of `MPSGraph`). Callers executing isolated small gates should use `BM_QSIM_AUTO` or batch them via `bm_gpu_qsim_run_circuit_f32` / `*_encode`.

## 30-Second Sustained Thermal Holds

Continuous back-to-back execution for 30.0 seconds per workload, comparing median throughput over the first 5 seconds against the last 5 seconds:

| Workload | Mode | Iterations | Elapsed (s) | First 5s (ms) | First 5s GB/s | Last 5s (ms) | Last 5s GB/s | Retention |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Brickwork `22x12` (`654` gates) | `BM_QSIM_GPU` | 2,915 | 30.00 | 10.332 | 4,247.8 | 10.177 | **4,312.5** | **101.5%** |
| Brickwork `24x8` (`476` gates) | `BM_QSIM_HETERO` | 971 | 30.01 | 29.911 | 4,271.9 | 31.076 | **4,111.7** | **96.3%** |
| Pauli `22x64` (`M = 64` terms) | `BM_QSIM_HETERO` | 15,760 | 30.00 | 1.748 | 19.19 | 2.028 | 16.54 | **86.2%** |
| Adjoint `20x8` (`M = 16`, `472` params) | `BM_QSIM_GPU` | 1,439 | 30.01 | 20.841 | 956.4 | 20.841 | **956.4** | **100.0%** |
