# Probabilistic Graphical Models & Variational Inference (`pgm`)

`include/baremetal/pgm.h` provides six batched probabilistic graphical model and variational inference engines for Apple Silicon, implemented without Apple compute frameworks (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML`). Every operation runs across three execution tiers:

- **10-core pure normal-mode ARM64 NEON CPU** (`src/cpu_pgm.c`): zero SVE instructions outside streaming mode, thread-local scratch reuse, and lock-free batch partitioning over performance cores.
- **20-core Metal GPU** (`src/gpu_pgm.m`): runtime-compiled compute MSL (`MTLLanguageVersion3_0`, `MTLMathModeSafe`), `MTLSharedEvent`-synchronized scratch pool with zero completion handlers, and composable single-command-buffer `_encode` variants accepting private `MTLBuffer` storage and arbitrary 4-byte-aligned byte offsets.
- **Unified-memory `BM_PGM_HETERO`**: partitions independent graphs, matrices, documents, and datasets across GPU and CPU on strict 128-byte cache-line-disjoint output boundaries with shape-keyed warm-clock EMA calibration, rate-gated solo probes (`cpu_rate >= 0.35 * gpu_rate` / `gpu_frac < 0.70`), unsplittable-batch solo fallback, 64-call periodic recalibration, and `bm_gpu_pgm_set_split` override.

## Data Shapes & Engines

1. **Exact Tree Belief Propagation (`bm_{cpu,gpu}_pgm_tree_exact_f32`, + `_encode`)**:
   - Inputs: rooted elimination tree `parent[N]` (`BM_PGM_NO_PARENT` for the unique root), unary log-potentials `unary[B, N, K]`, pairwise edge log-potentials `pairwise[B, N, K, K]` indexed `(parent_state, child_state)` with `K in [2, 64]`.
   - Executes BFS level decomposition followed by fused upward log-domain sum-product and max-product passes, downward sum-product marginalization (`node_marg`, optional `edge_marg`, exact `log_z`), and parallel level-by-level max-product backtracking (`map_states`, exact `map_energy`).
   - GPU specializes `K <= 32` (`pgm_tree_batch_k32`) with inline finiteness validation, coalesced per-node message writes, and single-pass online log-sum-exp in the downward pass.

2. **Damped Log-Domain Loopy Belief Propagation (`bm_{cpu,gpu}_pgm_lbp_f32`, + `_encode`)**:
   - Inputs: symmetric undirected sparse-CSR pairwise graph (`row_ptr[N+1]`, `col_idx[2E]`, `rev_idx[2E]`, `edge_id[2E]`, constructed via `bm_pgm_csr_from_edges`), `unary[B, N, K]`, `pairwise[B, E, K, K]` (`K in [2, 32]`).
   - Runs synchronous damped log-domain Sum-Product or Max-Product message passing inside a single Metal command buffer with early convergence exit on `max_delta < tol`, producing `node_belief`, optional `edge_belief`, `map_states`, and exact Bethe free energy `F_Bethe = U_Bethe - H_Bethe`.

3. **Edge-Colored TRW-S / MPLP Dual-Decomposition MAP (`bm_{cpu,gpu}_pgm_trw_map_f32`, + `_encode`)**:
   - Inputs: sparse-CSR graph, `unary[B, N, K]`, `pairwise[B, E, K, K]`, optional edge appearance probabilities `rho[E] in (0, 1]`.
   - Computes deterministic greedy vertex and edge colorings (matching CPU and GPU identically), executes forward (`alpha = 1 - 0.5*rho`) and backward (`alpha = 0.5*rho`) parallel color-disjoint coordinate-ascent sweeps, decodes primal assignments via node argmax plus four vertex-colored ICM sweeps, and reports the dual upper bound `D(mu)`, primal score `P(x)`, and integrality gap `D(mu) - P(x) >= 0`.

4. **Batched Graphical Lasso (`bm_{cpu,gpu}_pgm_glasso_f32`, + `_encode`)**:
   - Inputs: symmetric positive-definite empirical covariances `S[B, P, P]` (`P in [2, 128]`), scalar `lambda > 0` or per-batch `lambda_vec[B]`.
   - Solves `min_{Theta > 0} -logdet(Theta) + tr(S * Theta) + lambda * ||Theta||_{1,off}` via Witten-Friedman-Tibshirani block coordinate descent with isolated-node screening (exact closed-form diagonal collapse when `lambda >= max_{i != j} |S_ij|`), active-set cyclic coordinate descent, Schur-complement precision recovery, and sparse right-looking Cholesky SPD validation.
   - GPU selects `pgm_glasso_sram32` (`P <= 32`, bank-conflict-padded `sW` and `sB` resident in dynamic threadgroup memory with parallel `simd_ballot` KKT screening), `pgm_glasso_sram64` (`33 <= P <= 64`, padded `sW` in SRAM), or `pgm_glasso_l2` (`65 <= P <= 128`).

5. **Batched LDA / Dirichlet-Multinomial Variational CAVI (`bm_{cpu,gpu}_pgm_cavi_f32`, + `_encode`)**:
   - Inputs: sparse-CSR corpus (`doc_ptr[B+1]`, `word_ids[nnz]`, `word_counts[nnz]`), Dirichlet prior `alpha[K]`, topic-word matrix `beta[K, V]` (`K in [1, 128]`).
   - Evaluates exact baremetal `digamma` and `lgamma` via recurrence plus asymptotic series, transposes `log(beta)` to `[V, K]` for coalesced token reads, runs variational E-step CAVI with exact `0*log(0)`-free algebraic ELBO evaluation, and accumulates optional `phi_out` and `sstats_out`.
   - GPU dispatches scalar-register `pgm_cavi_batch_k32` (`K <= 32`) and `pgm_cavi_batch_k64` (`33 <= K <= 64`) with threadgroup caching of up to 128 token IDs and counts per document.

6. **Batched Pairwise Mutual Information & Chow-Liu MST (`bm_{cpu,gpu}_pgm_chow_liu_f32`, + `_encode`)**:
   - Inputs: discrete datasets `data[B, M, N]` with states in `[0, K)` (`K in [2, 16]`) and Dirichlet/Laplace smoothing `smoothing >= 0`.
   - Packs `K - 1` binary indicator bitplanes per variable (64-bit words + 128-bit NEON `vandq_u8`/`vcntq_u8` popcount on CPU; `simd_ballot` + hardware `popcount` on GPU), recovers the final state by exact subtraction, fills symmetric `mi_out[B, N, N]` with marginal entropies on the diagonal, and extracts the canonical Prim maximum-weight spanning tree rooted at vertex 0 with exact total tree MI and BIC score.

## Verification Proofs (`tests/test_pgm.m`)

- **Exact brute-force `K^N` enumeration** (`tree_exact`): node marginals, edge marginals, `log_z`, and `map_energy` agree with pure-`double` brute-force enumeration to `< 1e-5`; sum-to-one, marginal consistency, root-choice invariance, and constant potential shift invariance hold exactly.
- **Tree collapse & Bethe exactness** (`lbp`): damped LBP on arbitrary trees matches `tree_exact` to `< 1e-5` with `F_Bethe == -log_z`; loopy 2D Potts grids match pure-`double` synchronous damped LBP iteration-by-iteration to `< 1e-5`; zero-coupling potentials recover exact softmax marginals.
- **Weak duality, monotonic dual descent, and zero-gap exactness** (`trw_map`): `P(x) <= D(mu) + 1e-5` on every graph, `D(mu^{(t+1)}) <= D(mu^{(t)}) + 1e-5` on every iteration, and `gap < 1e-5` with exact brute-force global MAP recovery on trees and attractive binary Ising grids.
- **KKT stationarity, SPD, and closed-form limits** (`glasso`): `max_{i,j} |W_ij - S_ij + lambda * Gamma_ij| < 1e-4` with `Gamma_ij in partial |Theta_ij|`, `||W * Theta - I||_F < 1e-4`, strict positive definiteness, exact diagonal collapse when `lambda >= max_{i != j} |S_ij|`, and exact analytical `2x2` solution.
- **Monotonic ELBO ascent & analytical posteriors** (`cavi`): `< 1e-5` parity vs pure-`double` `digamma`/`lgamma` reference, strict `ELBO^{(t+1)} >= ELBO^{(t)} - 1e-5` across iterations, and exact closed-form `K = 1` and uniform-`beta` posteriors `gamma_k = alpha_k + N_d / K`.
- **Information-theoretic identities & tree recovery** (`chow_liu`): symmetry `I(X_i; X_j) = I(X_j; X_i)`, `0 <= I(X_i; X_j) <= min(H(X_i), H(X_j))`, `I(X_i; X_i) = H(X_i)`, `I = 0` on exact product distributions, `< 1e-5` parity vs pure-`double`, and 100% ground-truth tree edge recovery on synthetic Markov tree samples.
- **Cross-mode & hardware integrity**: `1T == 10T == GPU == HETERO == AUTO` parity across all six engines, `NONFINITE > RANGE` precedence, strict buffer bounds and overlap rejection, private `MTLBuffer` storage, single-CB 6-pillar `_encode` composition with `off4 = 4` `0xA5` canary guards, 10 in-flight command buffers, 66-call `BM_PGM_HETERO` recalibration, and 4-caller shared-handle concurrency under TSan.

## Apple M4 Pro Benchmarks (`Mac16,7`, 24 GiB, macOS 27.2)

### Hold 1: Default Sizes (`bm vs --cold --reps 3`, 24/24 Hot & Cold Wins)

| Case | Size | Fastest Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | Check |
|---|---|---|---:|---:|---:|---:|---|
| `pgm.hetero.tree_exact.f32` | `256x128x16` | `mpsg.l0.ev` | 2.477 | 1.240 | **2.00x** | 1.52x | pass |
| `pgm.hetero.tree_exact.f32` | `512x128x16` | `mpsg.l0.ev` | 4.184 | 1.601 | **2.61x** | 2.37x | pass |
| `pgm.hetero.tree_exact.f32` | `512x256x16` | `mpsg.exl1` | 8.131 | 3.795 | **2.14x** | 2.39x | pass |
| `pgm.hetero.tree_exact.f32` | `256x128x32` | `mpsg.l0.ev` | 6.757 | 2.726 | **2.48x** | 2.60x | pass |
| `pgm.hetero.lbp.f32` | `64x1024x8` | `mpsg.l1.ev` | 73.698 | 13.942 | **5.29x** | 5.02x | pass |
| `pgm.hetero.lbp.f32` | `128x1024x8` | `mpsg.l1.ev` | 156.296 | 23.051 | **6.78x** | 6.81x | pass |
| `pgm.hetero.lbp.f32` | `128x2048x8` | `mpsg.exl0` | 219.650 | 46.092 | **4.77x** | 4.74x | pass |
| `pgm.hetero.lbp.f32` | `64x1024x16` | `mpsg.exl0` | 133.240 | 95.966 | **1.39x** | 1.45x | pass |
| `pgm.hetero.trw_map.f32` | `64x1024x8` | `gcd.10c` | 91.995 | 22.822 | **4.03x** | 4.10x | pass |
| `pgm.hetero.trw_map.f32` | `128x1024x8` | `gcd.10c` | 174.094 | 32.404 | **5.37x** | 5.76x | pass |
| `pgm.hetero.trw_map.f32` | `128x2048x8` | `gcd.10c` | 372.810 | 85.243 | **4.37x** | 4.54x | pass |
| `pgm.hetero.trw_map.f32` | `64x1024x16` | `gcd.10c` | 351.874 | 92.562 | **3.80x** | 3.88x | pass |
| `pgm.hetero.glasso.f32` | `256x32` | `gcd.10c` | 0.495 | 0.329 | **1.50x** | 1.58x | pass |
| `pgm.hetero.glasso.f32` | `512x32` | `gcd.10c` | 0.903 | 0.707 | **1.28x** | 1.35x | pass |
| `pgm.hetero.glasso.f32` | `256x64` | `gcd.10c` | 1.925 | 1.210 | **1.59x** | 1.75x | pass |
| `pgm.hetero.glasso.f32` | `512x64` | `gcd.10c` | 3.695 | 2.432 | **1.52x** | 1.74x | pass |
| `pgm.hetero.cavi.f32` | `4096x64x32` | `mpsg.exl1` | 10.528 | 3.817 | **2.76x** | 2.81x | pass |
| `pgm.hetero.cavi.f32` | `8192x64x32` | `mpsg.exl1` | 21.688 | 7.749 | **2.80x** | 2.80x | pass |
| `pgm.hetero.cavi.f32` | `8192x64x64` | `mpsg.exl1` | 49.786 | 8.926 | **5.58x** | 5.26x | pass |
| `pgm.hetero.cavi.f32` | `16384x64x32` | `mpsg.exl1` | 45.406 | 16.641 | **2.73x** | 2.75x | pass |
| `pgm.hetero.chow_liu.f32` | `64x4096x64` | `vforce.10c` | 54.934 | 5.255 | **10.45x** | 9.51x | pass |
| `pgm.hetero.chow_liu.f32` | `128x4096x64` | `vforce.10c` | 110.516 | 6.847 | **16.14x** | 16.28x | pass |
| `pgm.hetero.chow_liu.f32` | `64x4096x128` | `gcd.10c` | 200.416 | 15.652 | **12.80x** | 12.91x | pass |
| `pgm.hetero.chow_liu.f32` | `32x8192x128` | `gcd.10c` | 240.043 | 26.732 | **8.98x** | 8.88x | pass |

### Non-Default Prime/Odd Shape Survey (20 Shapes, `--reps 2`)

| Case | Size | Fastest Baseline | Base (ms) | Ours (ms) | Ratio | Check |
|---|---|---|---:|---:|---:|---|
| `pgm.hetero.tree_exact.f32` | `73x97x7` | `vforce.10c` | 0.367 | 0.567 | 0.65x | pass |
| `pgm.hetero.tree_exact.f32` | `131x113x13` | `vforce.10c` | 1.916 | 0.761 | **2.52x** | pass |
| `pgm.hetero.tree_exact.f32` | `199x89x19` | `mpsg.l1.ev` | 1.542 | 1.727 | 0.89x | pass |
| `pgm.hetero.tree_exact.f32` | `101x67x37` | `mpsg.exl1` | 1.922 | 3.070 | 0.63x | pass |
| `pgm.hetero.lbp.f32` | `37x311x5` | `gcd.10c` | 21.506 | 2.838 | **7.58x** | pass |
| `pgm.hetero.lbp.f32` | `53x509x7` | `gcd.10c` | 55.746 | 5.283 | **10.55x** | pass |
| `pgm.hetero.lbp.f32` | `41x401x11` | `vforce.10c` | 49.565 | 9.355 | **5.30x** | pass |
| `pgm.hetero.trw_map.f32` | `37x311x5` | `gcd.10c` | 8.891 | 3.134 | **2.84x** | pass |
| `pgm.hetero.trw_map.f32` | `53x509x7` | `gcd.10c` | 34.093 | 8.136 | **4.19x** | pass |
| `pgm.hetero.trw_map.f32` | `41x401x11` | `gcd.10c` | 51.634 | 13.724 | **3.76x** | pass |
| `pgm.hetero.glasso.f32` | `103x19` | `gcd.10c` | 0.120 | 0.065 | **1.83x** | pass |
| `pgm.hetero.glasso.f32` | `197x29` | `gcd.10c` | 0.400 | 0.228 | **1.75x** | pass |
| `pgm.hetero.glasso.f32` | `137x43` | `acc.10c` | 0.578 | 0.371 | **1.56x** | pass |
| `pgm.hetero.glasso.f32` | `149x71` | `gcd.10c` | 1.771 | 0.878 | **2.02x** | pass |
| `pgm.hetero.cavi.f32` | `1009x37x19` | `mpsg.l0.ev` | 1.497 | 1.049 | **1.43x** | pass |
| `pgm.hetero.cavi.f32` | `2003x53x41` | `mpsg.l1.ev` | 6.299 | 1.901 | **3.31x** | pass |
| `pgm.hetero.cavi.f32` | `1511x47x73` | `mpsg.exl1` | 7.738 | 4.211 | **1.84x** | pass |
| `pgm.hetero.chow_liu.f32` | `37x1009x29` | `vforce.10c` | 1.613 | 0.566 | **2.85x** | pass |
| `pgm.hetero.chow_liu.f32` | `43x1511x53` | `gcd.10c` | 8.723 | 1.190 | **7.33x** | pass |
| `pgm.hetero.chow_liu.f32` | `29x2003x71` | `vforce.10c` | 14.146 | 3.264 | **4.33x** | pass |

### Sustained Thermal Holds (`6 x 30s` Continuous `BM_PGM_HETERO`)

| Engine | Size | Calls (30s) | First 5s (ms) | Last 5s (ms) | Mean (ms) | Kept (`first5s / last5s`) |
|---|---|---:|---:|---:|---:|---:|
| `pgm.hetero.tree_exact` | `512x128x16` | 18,187 | 1.709 | 1.655 | 1.650 | 103.2% |
| `pgm.hetero.lbp` | `64x1024x8` | 2,354 | 12.705 | 12.803 | 12.748 | 99.2% |
| `pgm.hetero.trw_map` | `64x1024x8` | 892 | 33.799 | 33.670 | 33.661 | 100.4% |
| `pgm.hetero.glasso` | `512x32` | 67,945 | 0.392 | 0.486 | 0.442 | 80.8% |
| `pgm.hetero.cavi` | `8192x64x32` | 3,589 | 8.609 | 8.173 | 8.360 | 105.3% |
| `pgm.hetero.chow_liu` | `64x4096x64` | 6,097 | 5.293 | 4.880 | 4.921 | 108.5% |

## Honest Caveats

- **Non-power-of-two `K` in `tree_exact`**: `pgm_tree_batch_k32` assigns power-of-two sub-simdgroup widths `W in {4, 8, 16, 32}`, and `pgm_tree_batch_k64` handles `33 <= K <= 64` with two-pass downward LSE. Prime state counts just above a power of two (`K = 19` in `W = 32`, `K = 37` in `k64`) leave unused execution slots and trail dense `MPSGraph` on small batches (`73x97x7`, `199x89x19`, `101x67x37`).
- **128-byte cache-line split granularity**: when `B <= 32` and a 4-byte-per-batch output (`log_z`, `bethe_fe`, `dual_bound`, `elbo_out`, `tree_mi_out`) is active, no interior 128-byte-aligned split exists; `BM_PGM_HETERO` probes GPU-alone versus CPU-alone and dispatches to the faster processor without false sharing.
- **Dense high-`P` Graphical Lasso**: `P > 64` (`pgm_glasso_l2`) stores `W` and `B` in device memory rather than threadgroup SRAM, and very small `lambda` values that keep all off-diagonal coordinates active increase coordinate-descent sweeps quadratically.
- **Sub-millisecond thermal drift**: during 30-second back-to-back runs at 67,945 calls (`glasso 512x32`, ~0.44 ms/call), sustained P-core + G16 GPU power reduces throughput to 80.8% of the first-5-second burst; multi-millisecond workloads stay between 99.2% and 108.5%.
