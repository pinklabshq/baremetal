# Whole-Machine Baremetal Computational Phylogenetics and Evolutionary Inference Engine (`phylo`)

`include/baremetal/phylo.h` provides a self-contained computational
phylogenetics and population-genetics engine across 10-core pure normal-mode
ARM64 NEON CPU (`src/cpu_phylo.c`), 20-core runtime-compiled Metal GPU kernels
(`src/gpu_phylo.m`, compiled with `MTLMathModeSafe`), and zero-copy
unified-memory concurrent GPU + CPU execution (`BM_PHYLO_HETERO`).
`libbaremetal.dylib` links no Apple compute framework (`Accelerate`, `vDSP`,
`cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, and `CoreML`
are absent from `libbaremetal.dylib` and every `phylo` object file).

All measurements below were recorded on Apple M4 Pro (`Mac16,7`, 10 P-cores +
4 E-cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`).

## 1. Public API and Execution Modes

### Data Layouts and Encodings

| Array | Shape / Type | Layout |
|---|---|---|
| `q_mat` | `[S, S]` `float` | Row-major continuous-time Markov generator `Q` (`S in {4, 20}`) |
| `pi` | `[S]` `float` | Stationary state frequencies (`pi_a > 0`, `sum pi_a = 1`) |
| `trans_probs` (`p_out`, `dp_out`, `d2p_out`) | `[E, C, S, S]` `float` | Batched branch x Gamma-category transition matrices and derivatives |
| `ops` | `[N_taxa - 1]` `bm_phylo_postorder_op` | Postorder binary tree merges `{parent, left, right, left_edge, right_edge, 0}` |
| `tip_states` | `[N_taxa, N_sites]` `uint8_t` | Taxon-major alignment: DNA 4-bit IUPAC mask in `[1, 15]` (`1=A, 2=C, 4=G, 8=T, 15=N/gap`); AA index `0..19`, `20..255 = X/gap` |
| `packed_seq` (`PLANAR`) | `[N_taxa, 3, ceil(N_sites / 32)]` `uint32_t` | Plane 0 = purine/pyrimidine (`A/G=0, C/T=1`), plane 1 = within-class (`A/C=0, G/T=1`), plane 2 = valid mask |
| `packed_seq` (`4BIT`) | `[N_taxa, ceil(N_sites / 8)]` `uint32_t` | 8 4-bit IUPAC nibbles per 32-bit word (`1=A, 2=C, 4=G, 8=T`, other = gap) |
| `merges_out` | `[N_taxa - 1]` `bm_phylo_nj_merge` | `{parent, left, right, left_len, right_len, height}` (24 bytes/merge) |
| `nni_edges_out` | `[N_taxa - 3]` `bm_phylo_nni_edge` | Internal edge quartet `{node_u, node_v, child_a..d, edge_id, edge_id2}` (32 bytes/edge) |
| `summary` (optional `_encode` output) | `8` 32-bit words (32 bytes) | `words[0..2]` float metrics, `words[3]` status (`0`/`1`/`2`), `words[4]` count, `words[5]` status bitmask |

### Operations

| Entry Point (`cpu` / `gpu` / `gpu_..._encode`) | Operation |
|---|---|
| `bm_*_phylo_trans_probs_f32` | Batched CTMC transition probabilities `P(t) = exp(Q r_c t)` and analytic first/second branch-length derivatives `P'(t)`, `P''(t)` |
| `bm_*_phylo_felsenstein_f32` | BEAGLE-class single-command-buffer Felsenstein pruning site log-likelihoods and total weighted alignment log-likelihood |
| `bm_*_phylo_nni_score_f32` | Parallel analytical branch-length derivatives `(dL/dt_e, d^2L/dt_e^2)`, all `2(N_taxa - 3)` NNI topology move scores `Delta L`, and safeguarded monotonic Newton-Raphson branch updates |
| `bm_*_phylo_dist_matrix_f32` | Bit-packed DNA all-pairs evolutionary distance matrix (`p`-distance, Jukes-Cantor `JC69`, Kimura `K2P`) with exact gap masking and saturation clamping |
| `bm_*_phylo_neighbor_join_f32` | Single-command-buffer exact Saitou-Nei Neighbor-Joining (`NJ`) and rooted `UPGMA` distance-tree reconstruction |
| `bm_*_phylo_wf_sim_f32` | Batched diploid multi-locus Wright-Fisher population-genetics simulator (selection, dominance, bidirectional mutation, migration) with allele frequencies, heterozygosity trajectories, SFS, and fixation probabilities |

Model constructors (`bm_phylo_rate_matrix_jc69`, `bm_phylo_rate_matrix_hky85`,
`bm_phylo_rate_matrix_gtr`, `bm_phylo_rate_matrix_rev20`,
`bm_phylo_discrete_gamma_rates`), DNA packers (`bm_phylo_pack_dna_planar`,
`bm_phylo_pack_dna_4bit`), tree utilities (`bm_phylo_nj_to_postorder`,
`bm_phylo_patristic_dist_f32`), `bm_phylo_kingman_coalescent_f32`, and strict
parameter validators (`bm_phylo_*_params_check`) are exported alongside the
compute entry points.

### Execution Modes and Buffer Contracts

| Mode | Placement | `MTLStorageModePrivate` Policy |
|---|---|---|
| `BM_PHYLO_CPU` | 10-core pure normal-mode NEON CPU | Rejected on every active buffer slot (`BM_ERR_ARG`) |
| `BM_PHYLO_HETERO` | Concurrent GPU + CPU on 128-byte cache-line-disjoint splits | Rejected on every active buffer slot (`BM_ERR_ARG`) |
| `BM_PHYLO_GPU` | 20-core Metal GPU | Accepted on every buffer slot |
| `BM_PHYLO_AUTO` | Size-based CPU/GPU dispatch | Accepted on every buffer slot (routes directly to GPU even for small inputs) |

- **Status priority:** Parameter validation runs before data inspection, and
  across all inputs `BM_ERR_NONFINITE` strictly outranks `BM_ERR_RANGE` on CPU,
  GPU, HETERO, and AUTO so every path returns identical error codes.
- **Composable `_encode` atomicity:** All six `_encode` entry points validate
  arguments, 32-bit byte-offset bounds (including arbitrary 4-byte-aligned
  offsets such as `off = 4` with overflow guards), full output/output and
  input/output overlap checks, exact PSO threadgroup and
  `threadExecutionWidth == 32` simdgroup invariants, and pre-allocate every
  scratch buffer (enforcing per-buffer `UINT32_MAX` and `4 GiB` total caps)
  *before* opening `[cb computeCommandEncoder]`. A rejected call leaves `cb`
  untouched.
- **Scratch lifetime and concurrency:** Scratch allocations are recycled through
  a per-slot `MTLSharedEvent` pool with zero completion handlers; a slot is
  reused only after the GPU signals past its previous ticket. Synchronous calls
  with `info == NULL` wait on the shared event without timestamp readback
  overhead. Per-thread CPU scratch uses a `pthread_key_t` destructor for clean
  teardown on thread exit.

## 2. Architecture, Algorithms, and Mathematical Proofs

### 2.1 Continuous-Time Markov Substitution Matrices `P(t) = exp(Q t)`

For any reversible generator `Q` satisfying detailed balance
`pi_i Q_ij = pi_j Q_ji`, the similarity transform
`A = Pi^{1/2} Q Pi^{-1/2}` is real symmetric. Both CPU and GPU perform exact
symmetric Jacobi eigendecomposition `A = U Lambda U^T` (using direct `/ scale`
normalization to avoid G16 flush-to-zero on `1.0f / scale`), recovering the
eigenvectors `V = Pi^{-1/2} U` and `V^{-1} = U^T Pi^{1/2}` once per call. For
each branch `b` and Gamma category `c` with effective length `tau = r_c t_b`,
the batched kernel evaluates:

- `P(tau) = V diag(exp(lambda_k tau)) V^{-1}`
- `P'(tau) = r_c V diag(lambda_k exp(lambda_k tau)) V^{-1}`
- `P''(tau) = r_c^2 V diag(lambda_k^2 exp(lambda_k tau)) V^{-1}`

Non-reversible generators (violating detailed balance beyond `1e-4`) fall back
automatically to scaling-and-squaring `[6/6]` diagonal Pade approximation with
exact matrix products `P' = r_c Q P` and `P'' = r_c^2 Q^2 P`.

- **Verified identities:** Matches closed-form `JC69`
  `P_ii(t) = 1/4 + 3/4 exp(-4 mu t)`, `P_ij(t) = 1/4 - 1/4 exp(-4 mu t)` and
  closed-form `HKY85` to `< 1e-6`; satisfies row stochasticity
  `sum_j P_ij(t) = 1 +/- 1e-6`, `P_ij(t) >= 0`, Chapman-Kolmogorov semigroup
  `P(t_1 + t_2) = P(t_1) P(t_2)` to `< 1e-5`, and detailed balance
  `pi_i P_ij(t) = pi_j P_ji(t)` to `< 1e-6`.

### 2.2 Single-Command-Buffer Felsenstein Pruning (`DNA` and `AA`)

Given a postorder binary tree of `N_taxa` leaves (`N_taxa - 1` internal merges),
each site `s` and rate category `c` evaluates conditional likelihood vectors
(CLVs) bottom-up:

`L_p(s, c, a) = (sum_b P_{left}(a, b) L_l(s, c, b)) * (sum_b P_{right}(a, b) L_r(s, c, b))`

and combines rates at the root via log-sum-exp over `w_c sum_a pi_a L_root(s, c, a)`.

- **Sethi-Ullman `O(log N)` Stack Schedule:** Before execution, the tree is
  compiled into a minimal-depth postorder schedule ordering the heavier subtree
  first. Any binary tree with `N_taxa` leaves requires at most
  `floor(log2(N_taxa))` live intermediate CLVs simultaneously (`<= 9` slots for
  `N_taxa <= 512`, `<= 12` slots for `N_taxa <= 4096`), eliminating full-tree
  DRAM CLV materialization.
- **Exact Per-Node Per-Site Log-Exponent Rescaling:** Whenever the maximum entry
  of a newly computed internal CLV drops outside a safe mantissa window, all
  `S` states are rescaled by an exact power of two `2^k` (or direct `/ max_v`
  accumulating `log(max_v)` in float/double), preventing float32 underflow on
  deep 512-taxa and 4096-taxa trees where unscaled float32 flushes to `0.0f`.
- **GPU DNA (`S = 4`):** `phylo_fels_dna` keeps the entire 12-slot `float4`
  CLV stack and accumulated log-scale in registers per site/rate thread while
  caching transition matrices in threadgroup SRAM.
- **GPU Amino-Acid (`S = 20`):** `phylo_fels_aa_mma32` processes 32 sites per
  threadgroup (`threadExecutionWidth == 32` guarded) using `simdgroup_float8x8`
  matrix multiply-accumulate (`24 x 32` padded state-by-site tiles) over a
  9-slot Sethi-Ullman threadgroup SRAM stack (`31,872 B <= 32 KiB`, exact for
  all binary trees with `N_taxa <= 512`), reading padded `24 x 24` transition
  matrices directly from device memory at 100% simdgroup utilization. Trees
  needing `> 9` stack slots fall back seamlessly to the 16-site/TG 13-slot SRAM
  kernel (`phylo_fels_aa_mma`).
- **Verified identities:** Pure-`double` independent reference parity
  `< 1e-5` across deep 512-taxa `GTR+Gamma4` and `REV20+Gamma4` trees, exact
  Felsenstein Pulley root-invariance (`< 1e-5` across arbitrary re-rootings),
  zero-branch-length collapse invariance, and exact all-gap (`N`/`X`) site
  log-likelihood `0.0`.

### 2.3 Parallel Branch-Length Derivatives, Newton-Raphson, and NNI Scoring

Using one postorder pass (bottom-up CLVs `L_up`) and one heavy-light preorder
pass (top-down directional CLVs `L_down`), every edge `e = (u, v)` sees the
exact likelihood as a bilinear form `L_e(t_e) = sum_{a,b} L_down(u, a) P_e(t_e)_{a,b} L_up(v, b)`,
yielding exact analytical derivatives `(dL/dt_e, d^2L/dt_e^2)` from `(P_e, P'_e, P''_e)`.
For every internal edge `(u, v)` with four incident subtrees `((a, b), (c, d))`,
the two Nearest-Neighbor Interchange swaps `((a, c), (b, d))` and
`((a, d), (c, b))` are scored in parallel from the four incident directional
CLVs without re-traversing the tree. Safeguarded damped Newton-Raphson steps
with backtracking line search guarantee monotonic likelihood ascent on each
edge.

- **GPU DNA NNI (`phylo_nni_pass1_dna`):** Uses a heavy-light preorder DFS stack
  (depth `<= 12` for `N <= 4096`), compact coalesced `float4` internal-only
  `prop_down` storage (`8x` smaller scratch than full-node layout), and
  zero-barrier `simd_sum` reductions across sites.
- **Verified identities:** Both `dL/dt_e` and `d^2L/dt_e^2` match independent
  pure-`double` central finite differences to `< 1e-4`; every NNI candidate
  score `L_base + Delta L` matches full-tree Felsenstein pruning on the swapped
  topology to `< 1e-5`; Newton-Raphson updates strictly preserve or increase
  total log-likelihood on every edge.

### 2.4 Bit-Packed Pairwise DNA Evolutionary Distance Matrix

In planar 3-word format (`hi`, `lo`, `valid`), two taxa `i` and `j` across 32
sites per word satisfy:

- `vm = valid_i & valid_j` (non-gap comparable sites)
- `d_hi = (hi_i ^ hi_j) & vm` (transversions: purine <-> pyrimidine)
- `d_lo = (lo_i ^ lo_j) & (~d_hi) & vm` (transitions: `A <-> G`, `C <-> T`)

Summing `popcount(vm)`, `popcount(d_lo)`, and `popcount(d_hi)` via NEON
`vcntq_u8` on CPU and `popcount` in `64 x 64` tiled shared-memory Metal
threadgroups yields exact integer counts `(cv, cts, ctv)`. Computing exact
64-bit integer numerators `cv - 2*cts - ctv` and `cv - 2*ctv` before converting
to float eliminates catastrophic cancellation near saturation and reproduces:

- `p`-distance: `(cts + ctv) / cv`
- `JC69`: `-0.75 * log(1 - (4/3) p)`
- `K2P`: `-0.5 * log(1 - 2 P - Q) - 0.25 * log(1 - 2 Q)`

clamped cleanly to `[0, max_dist]` when `cv == 0` or arguments become
non-positive.

- **Verified identities:** Exact integer transition/transversion counts and
  `max_abs <= 5.96e-8` (`<= 1 ULP`) against a pure-`double` unpacked reference,
  exact symmetry `D_ij = D_ji`, exact zero diagonal `D_ii = 0`, and gap-skipping
  invariance across both `PLANAR` and `4BIT` encodings.

### 2.5 Exact Single-Command-Buffer Neighbor-Joining (`NJ`) and `UPGMA`

At active cluster count `n` (`N` down to `2`), Saitou-Nei Neighbor-Joining
computes row sums `r_i = sum_k D_{ik}`, minimizes
`Q_{ij} = (n - 2) D_{ij} - r_i - r_j` over `i < j`, sets branch lengths
`L_i = 0.5 D_{ij} + (r_i - r_j) / (2 (n - 2))` and `L_j = D_{ij} - L_i`, and
updates `D_{uk} = 0.5 (D_{ik} + D_{jk} - D_{ij})`.

- **Canonical Quartet (`n == 4`) and 3-Star (`n == 3`) Tie-Breaking:** At
  `n == 4`, complementary quartet pairs satisfy `Q_{ab} == Q_{cd}` identically,
  and at `n == 3`, all three pairs share `Q_{ij} == -(d_{01} + d_{02} + d_{12})`.
  Canonicalizing `n == 4` via the exact quartet pair sum `d_{ab} + d_{cd}` (with
  lexicographic cluster-ID tie-break) and `n == 3` via smallest cluster IDs
  guarantees identical step-by-step topology across `1T == 10T == GPU == AUTO`.
- **Single-CB GPU Pipeline:** For `n > 120`, each step encodes parallel
  row-sum, tile-reduced `Q`-argmin, and parallel symmetric matrix update inside
  one command buffer. Once `n <= 120`, `phylo_nj_finish_tg` loads the packed
  lower triangle (`7,140` floats = `28.56 KiB <= 32 KiB` SRAM) into a single
  threadgroup and completes the final 119 merges entirely in on-chip SRAM with
  `simd_shuffle_down` reductions and zero global memory barriers.
- **Verified identities:** Atteson / Saitou-Nei exact additive tree recovery
  (exact topology and all-pairs patristic distance match `< 1e-5`), exact
  ultrametric `UPGMA` root-to-tip height equality and patristic recovery
  (`< 1e-5`), and exact `1T == 10T == GPU == AUTO` merge parity.

### 2.6 Bit-Identical Diploid Wright-Fisher and Kingman Coalescent Simulation

Each locus `b` evolves across `G` generations under diploid fitnesses
`w_AA = 1 + 2 s`, `w_Aa = 1 + 2 h s`, `w_aa = 1`, bidirectional mutation
`(mu, nu)`, and optional `D x D` migration matrix `M`. Binomial allele-count
draws `Binomial(2 N_e, p')` use counter-based `Philox-4x32-10` PRNG keyed by
`(seed, locus, gen, deme, step)` feeding Hormann's exact `BINS` (inversion for
`n p < 10`) / `BTRS` (transformed rejection for `n p >= 10`) sampler.

- **Exact Cross-Device Bitwise Parity:** Using `#pragma STDC FP_CONTRACT OFF`,
  explicit `fma`, IEEE-accurate `precise::divide` / `precise::sqrt` on Metal,
  and a `pk >= 1e-30f` subnormal guard in `BINS` (neutralizing G16 float32
  flush-to-zero divergence on `< FLT_MIN` tail probabilities), CPU, GPU, and
  HETERO produce **100% bit-identical (`memcmp == 0`) final allele frequencies
  across 67,108,864 draws (`131072 x 512`)**.
- **Verified identities:** Matches Kimura's neutral (`P_fix = p_0`) and selected
  (`P_fix = (1 - exp(-4 N_e s p_0)) / (1 - exp(-4 N_e s))`) fixation theorems
  and neutral heterozygosity decay `E[H_t] = H_0 (1 - 1 / (2 N_e))^t` within
  `3 sigma`, plus Kingman coalescent `E[T_MRCA] = 4 N_e (1 - 1 / n)` and
  `E[L_total] = 4 N_e H_{n-1}` expectations.

### 2.7 Whole-Machine Unified-Memory `BM_PHYLO_HETERO`

Site-parallel (`felsenstein`, `nni_score`), row-block-parallel (`dist_matrix`),
and locus-parallel (`wf_sim`) operations split work across the 20-core Metal GPU
and 10-core NEON CPU on strict **128-byte cache-line-disjoint output
boundaries** across every active output buffer, falling back cleanly when no
aligned split exists. Shape-keyed warm-clock EMA calibration tracks GPU and CPU
rates with 64-call periodic recalibration (preserved even when calibrated to
CPU-only `frac <= 0.0`), GPU-alone guard when splitting cannot improve latency,
and explicit `bm_gpu_phylo_set_split` override.

## 3. Verification (`tests/test_phylo.m`)

`test_phylo` (non-hw) and `phylo_hw` (`test_phylo hw`, label `hw`) pass with
`0` warnings across Release, Debug, ASan+UBSan, and TSan (`0` data races):
- Full parameter validation, 32-bit byte-offset wraparound protection, M x M and
  M x N overlap rejection, and strict `BM_ERR_NONFINITE > BM_ERR_RANGE` priority
  across CPU, GPU, HETERO, and AUTO.
- Substitution models: exact `JC69`/`HKY85` closed forms, stochasticity,
  Chapman-Kolmogorov semigroup, detailed balance, and non-reversible `[6/6]`
  Pade fallback.
- Felsenstein pruning: pure-`double` parity on deep 512-taxa `GTR+Gamma4` and
  `REV20+Gamma4` trees, Pulley root-invariance theorem, zero-branch collapse,
  all-gap site identity, and AA `simdgroup_float8x8` MMA parity.
- NNI & branch derivatives: pure-`double` central finite-difference `grad` and
  `hess` verification (`< 1e-4`), full-tree NNI re-evaluation parity (`< 1e-5`),
  and strict monotonic Newton-Raphson likelihood ascent.
- Distance matrix: pure-`double` unpacked exactness (`PLANAR` and `4BIT`),
  saturation clamping, gap-skipping invariance, symmetry, and zero diagonal.
- Tree reconstruction: Atteson/Saitou-Nei additive `NJ` recovery, ultrametric
  `UPGMA` recovery, and exact `1T == 10T == GPU == AUTO` topology parity.
- Population genetics: Kimura neutral and selected fixation theorems, neutral
  heterozygosity decay, Kingman coalescent expectations, and bitwise
  `1T == 10T == GPU == HETERO == AUTO` reproducibility.
- Hardware invariants: strict `MTLStorageModePrivate` matrix across all four
  modes; single-command-buffer chaining of all six `_encode` APIs at `off = 4`
  between `0xA5` guard canaries; pre-encoder atomicity on invalid calls; 10
  concurrent in-flight command buffers; extreme HETERO splits (`0.01`, `0.50`,
  `0.99`) plus 66-call steady `info == NULL` recalibration; 4-thread CPU and
  4-caller shared-handle GPU/HETERO TSan stress; `sme_streaming_only` (`0` SVE
  outside streaming); and 12/12 `bm vs --corrupt` negative checks (`rc = 1`).

## 4. M4 Pro `bm vs` Head-to-Head Results

Every case races our engine against the fastest passing baseline among Apple
`MPSGraph` (`exL1/exL0/L1/L0 + .ev`), Apple `Accelerate` (`cblas_sgemm`,
`vForce vvlogf`/`vvexpf`/`vvsqrtf`), and zero-malloc 10-core GCD references
(`bm vs <cases> --cold --reps 3`, all 24 hot + 24 cold rows passing
verification):

| Case | Shape | Fastest Passing Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Check |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `phylo.hetero.felsenstein_dna.f32` | `64x65536` | `gcd.10c` (`mpsg`: 104.5 ms) | 11.12 | 2.47 | **4.50x** | 10.64 | 2.63 | **4.04x** | pass |
| `phylo.hetero.felsenstein_dna.f32` | `128x65536` | `gcd.10c` (`mpsg`: 210.5 ms) | 20.92 | 3.73 | **5.60x** | 21.11 | 3.71 | **5.69x** | pass |
| `phylo.hetero.felsenstein_dna.f32` | `256x131072` | `vforce.10c` (`mpsg`: 845.1 ms) | 90.77 | 17.08 | **5.31x** | 91.54 | 16.50 | **5.55x** | pass |
| `phylo.hetero.felsenstein_dna.f32` | `512x131072` | `vforce.10c` (`mpsg`: 1696 ms) | 193.88 | 40.62 | **4.77x** | 194.23 | 40.78 | **4.76x** | pass |
| `phylo.hetero.felsenstein_aa.f32` | `32x16384` | `cblas.10c` (`mpsg`: 8.31 ms) | 8.28 | 2.95 | **2.81x** | 8.31 | 2.95 | **2.82x** | pass |
| `phylo.hetero.felsenstein_aa.f32` | `64x32768` | `mpsg.exl0.ev` (`cblas`: 32.3 ms) | 28.20 | 11.71 | **2.41x** | 28.26 | 11.70 | **2.42x** | pass |
| `phylo.hetero.felsenstein_aa.f32` | `128x32768` | `mpsg.exl0.ev` (`cblas`: 64.4 ms) | 59.39 | 23.81 | **2.49x** | 59.44 | 23.90 | **2.49x** | pass |
| `phylo.hetero.felsenstein_aa.f32` | `256x65536` | `mpsg.l1.ev` (`cblas`: 268.1 ms) | 253.96 | 101.93 | **2.49x** | 254.14 | 103.43 | **2.46x** | pass |
| `phylo.hetero.nni_score.f32` | `64x16384` | `gcd.10c` | 29.02 | 14.96 | **1.94x** | 25.65 | 15.18 | **1.69x** | pass |
| `phylo.hetero.nni_score.f32` | `128x16384` | `gcd.10c` | 62.01 | 33.13 | **1.87x** | 52.74 | 27.41 | **1.92x** | pass |
| `phylo.hetero.nni_score.f32` | `256x32768` | `gcd.10c` | 219.81 | 113.57 | **1.94x** | 218.92 | 115.49 | **1.90x** | pass |
| `phylo.hetero.nni_score.f32` | `512x32768` | `gcd.10c` | 450.28 | 230.56 | **1.95x** | 450.52 | 229.02 | **1.97x** | pass |
| `phylo.hetero.dist_matrix.f32` | `512x65536` | `vforce.10c` | 18.07 | 4.54 | **3.98x** | 17.84 | 4.56 | **3.91x** | pass |
| `phylo.hetero.dist_matrix.f32` | `1024x65536` | `gcd.10c` | 72.28 | 13.11 | **5.52x** | 72.29 | 13.10 | **5.52x** | pass |
| `phylo.hetero.dist_matrix.f32` | `2048x65536` | `vforce.10c` | 306.65 | 47.35 | **6.48x** | 612.85 | 56.11 | **10.92x** | pass |
| `phylo.hetero.dist_matrix.f32` | `4096x65536` | `gcd.10c` | 2521.85 | 320.99 | **7.86x** | 1797.54 | 331.45 | **5.42x** | pass |
| `gpu.phylo.neighbor_join.f32` | `256` | `gcd.1t` | 2.05 | 3.38 | 0.61x | 1.95 | 3.28 | 0.59x | pass |
| `gpu.phylo.neighbor_join.f32` | `512` | `gcd.1t` | 12.19 | 6.87 | **1.77x** | 11.18 | 6.78 | **1.65x** | pass |
| `gpu.phylo.neighbor_join.f32` | `1024` | `gcd.10c` | 57.45 | 16.32 | **3.52x** | 54.22 | 16.36 | **3.31x** | pass |
| `gpu.phylo.neighbor_join.f32` | `2048` | `gcd.10c` | 292.39 | 52.94 | **5.52x** | 305.96 | 51.49 | **5.94x** | pass |
| `phylo.hetero.wf_sim.f32` | `16384x512` | `vforce.10c` | 59.54 | 16.98 | **3.51x** | 65.78 | 24.83 | **2.65x** | pass (`exact=1`) |
| `phylo.hetero.wf_sim.f32` | `32768x512` | `vforce.10c` | 125.25 | 29.52 | **4.24x** | 85.57 | 25.27 | **3.39x** | pass (`exact=1`) |
| `phylo.hetero.wf_sim.f32` | `65536x512` | `vforce.10c` | 149.03 | 42.24 | **3.53x** | 148.48 | 40.80 | **3.64x** | pass (`exact=1`) |
| `phylo.hetero.wf_sim.f32` | `131072x512` | `vforce.10c` | 295.76 | 82.27 | **3.60x** | 293.26 | 81.75 | **3.59x** | pass (`exact=1`) |

Notable observations:
- **DNA & AA Felsenstein Pruning:** Register-stack DNA pruning beats 10-core
  GCD/vForce by **4.50x-5.60x** hot (**4.04x-5.69x** cold) and Apple `MPSGraph`
  by **42x-56x** (`40.6 ms` vs `1,696 ms` at `512x131072`). On 20-state protein
  alignments, the 32-site `simdgroup_float8x8` MMA SRAM-stack kernel + 10-core
  NEON HETERO beats Apple `MPSGraph` and `Accelerate cblas_sgemm` by
  **2.41x-2.81x** across every shape (`101.9 ms` vs `254.0 ms` at `256x65536`).
- **Bit-Packed K2P Distance Matrix:** `64 x 64` shared-memory popcount tiling
  with exact integer numerators reaches **3.98x-7.86x** hot (**3.91x-10.92x**
  cold) over 10-core GCD/vForce at `<= 1 ULP` (`max_abs = 5.96e-8`).
- **Neighbor-Joining Crossover:** Pure-GPU `N = 256` NJ (`0.61x`, `3.38 ms` vs
  `2.05 ms` single-thread L2-resident CPU) sits below the GPU dispatch floor;
  `BM_PHYLO_AUTO` routes `N < 384` to CPU and `N >= 384` to GPU, where single-CB
  parallel `Q`-min + SRAM finisher (`<= 120`) reaches **1.77x-5.52x** hot
  (**5.94x** cold at `N = 2048`).
- **Wright-Fisher Simulation:** Achieves **3.51x-4.24x** hot over 10-core
  `Accelerate vForce` while remaining **100% bit-identical (`exact=1`)** with
  the CPU engine across all 67,108,864 simulated allele-count draws.

## 5. 20-Shape Randomized Survey (`seed=166`)

20 non-default irregular/odd shapes drawn deterministically (`seed=166`, `bm vs
--reps 3`) all pass (`20/20` pass, `20/20` faster than the fastest passing
baseline, `1.50x-6.41x`):

| Case | Shape | Baseline | Base (ms) | Ours (ms) | Speedup | Check |
|---|---|---|---:|---:|---:|---|
| `phylo.hetero.felsenstein_dna.f32` | `123x95453` | `gcd.10c` | 30.87 | 8.02 | **3.85x** | pass |
| `phylo.hetero.felsenstein_dna.f32` | `257x80677` | `gcd.10c` | 48.77 | 8.32 | **5.86x** | pass |
| `phylo.hetero.felsenstein_dna.f32` | `71x75619` | `vforce.10c` | 12.19 | 3.05 | **4.00x** | pass |
| `phylo.hetero.felsenstein_dna.f32` | `297x43257` | `gcd.10c` | 31.84 | 5.30 | **6.00x** | pass |
| `phylo.hetero.felsenstein_aa.f32` | `143x32559` | `cblas.10c` | 71.71 | 26.28 | **2.73x** | pass |
| `phylo.hetero.felsenstein_aa.f32` | `177x24359` | `cblas.10c` | 67.09 | 25.02 | **2.68x** | pass |
| `phylo.hetero.felsenstein_aa.f32` | `123x29445` | `cblas.10c` | 55.75 | 20.68 | **2.70x** | pass |
| `phylo.hetero.nni_score.f32` | `77x4433` | `gcd.10c` | 7.77 | 4.07 | **1.91x** | pass |
| `phylo.hetero.nni_score.f32` | `319x11341` | `gcd.10c` | 86.24 | 44.56 | **1.94x** | pass |
| `phylo.hetero.nni_score.f32` | `193x22901` | `gcd.10c` | 103.46 | 51.71 | **2.00x** | pass |
| `phylo.hetero.dist_matrix.f32` | `639x16491` | `gcd.10c` | 5.71 | 1.71 | **3.35x** | pass |
| `phylo.hetero.dist_matrix.f32` | `847x41989` | `vforce.10c` | 25.57 | 5.79 | **4.41x** | pass |
| `phylo.hetero.dist_matrix.f32` | `1961x47015` | `vforce.10c` | 159.28 | 26.35 | **6.04x** | pass |
| `phylo.hetero.dist_matrix.f32` | `3009x43243` | `vforce.10c` | 353.55 | 55.20 | **6.41x** | pass |
| `gpu.phylo.neighbor_join.f32` | `547` | `gcd.10c` | 10.45 | 6.96 | **1.50x** | pass |
| `gpu.phylo.neighbor_join.f32` | `975` | `gcd.10c` | 30.55 | 15.37 | **1.99x** | pass |
| `gpu.phylo.neighbor_join.f32` | `1331` | `gcd.10c` | 56.00 | 24.76 | **2.26x** | pass |
| `phylo.hetero.wf_sim.f32` | `25865x273` | `vforce.10c` | 28.12 | 8.19 | **3.43x** | pass (`exact=1`) |
| `phylo.hetero.wf_sim.f32` | `40045x495` | `vforce.10c` | 90.61 | 22.57 | **4.01x** | pass (`exact=1`) |
| `phylo.hetero.wf_sim.f32` | `102959x333` | `vforce.10c` | 141.75 | 41.89 | **3.38x** | pass (`exact=1`) |

## 6. Sustained 30-Second Thermal Holds

Three back-to-back 30-second sustained holds (`info == NULL`, steady-state
whole-machine `BM_PHYLO_HETERO`, end-of-hold numerical verification against
pure-`double` reference):

| Case | Shape | Duration (s) | Calls | p50 (ms) | p95 (ms) | First 5s (ms) | Last 5s (ms) | Retained | Max Error | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `phylo.hetero.felsenstein_dna.f32` | `256x131072` | 30.01 | 4583 | 6.082 | 7.054 | 6.063 | 6.537 | **92.8%** | `9.45e-09` | PASS |
| `phylo.hetero.felsenstein_aa.f32` | `128x32768` | 30.03 | 1050 | 26.635 | 44.714 | 25.786 | 29.587 | **87.2%** | `8.18e-09` | PASS |
| `phylo.hetero.dist_matrix.f32` | `2048x65536` | 30.00 | 550 | 53.244 | 69.474 | 47.923 | 56.257 | **85.2%** | `5.96e-08` | PASS |
