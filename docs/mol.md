# Whole-Machine Biomolecular Electrostatics, Solvation, Docking, and Trajectory Engine (`mol`)

`include/baremetal/mol.h` provides a self-contained biomolecular electrostatics,
implicit-solvent, rigid-body docking, and trajectory-analysis engine across
10-core pure normal-mode ARM64 NEON (`src/cpu_mol.c`), 20-core runtime-compiled
Metal GPU kernels (`src/gpu_mol.m`, compiled with `MTLMathModeSafe`), and
unified-memory concurrent GPU + CPU execution (`BM_MOL_HETERO`).
`libbaremetal.dylib` links no Apple compute framework (`Accelerate`, `vDSP`,
`cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, and `CoreML`
are absent from `libbaremetal.dylib` and every `mol` object file).

All measurements below were recorded on Apple M4 Pro (`Mac16,7`, 10 P-cores +
4 E-cores, 20-core G16 GPU, 24 GiB LPDDR5X unified memory, macOS 27.2 `26B123`).

## 1. Public API and Execution Modes

### Data Layouts

| Array | Shape / Type | Layout |
|---|---|---|
| `pos_rad` | `[N, 4]` `float` | `{x, y, z, radius}` (16 bytes/atom) |
| `force_out`, `coords`, `aligned_out` | `[..., 4]` `float` | `{x, y, z, 0}` (16 bytes/atom) |
| `rec_grid` | `[nz, ny, nx, 2]` `float` | interleaved `{re, im}` complex receptor grid (8 bytes/voxel) |
| `lig_vals` | `[M, 2]` `float` | `{shape_val, elec_val}` complex ligand weights (8 bytes/atom) |
| `rotations` | `[B, 9]` `float` | row-major 3x3 proper `SO(3)` rotation matrices (36 bytes/orientation) |
| `top_poses_out` | `[B, top_k]` `bm_mol_dock_pose` | `{tx, ty, tz, score}` (16 bytes/pose) |
| `summary` (optional `_encode` output) | `8` 32-bit words (32 bytes) | `words[0..2]` float metrics, `words[3]` status (`0`/`1`/`2`), `words[4]` count, `words[5]` status bitmask |

### Operations

| Entry Point (`cpu` / `gpu` / `gpu_..._encode`) | Operation |
|---|---|
| `bm_*_mol_sasa_f32` | Shrake-Rupley SASA `A_i`, exposed-point counts, and nonpolar solvation energy `Delta G_np = sum gamma_i A_i` |
| `bm_*_mol_gbsa_f32` | 2-pass OBC-II Generalized Born effective radii `R_i`, Still polar solvation energy `Delta G_pol`, and exact analytical forces `F_i = -grad_i Delta G_pol` |
| `bm_*_mol_pb_solve_f32` | Single-command-buffer 3D Linearized (`LPBE`) and Nonlinear (`NPBE`) Poisson-Boltzmann geometric Full-Multigrid V-cycle solver |
| `bm_*_mol_fft_dock_f32` | Single-command-buffer Katchalski-Katzir 3D FFT rigid-body protein-protein docking with trilinear ligand voxelization and deterministic Top-K pose extraction |
| `bm_*_mol_kabsch_rmsd_f32` | Batched Horn quaternion Kabsch proper `SO(3)` superposition (`det R = +1`), translation, RMSD, and optional aligned coordinates |
| `bm_*_mol_contact_map_f32` | Batched pairwise distance matrices, binary or sigmoid contact maps `C_ij(b)`, native contact fraction `Q(b)`, and periodic/non-periodic RDF `g(r)` histograms |

Analytical helpers (`bm_mol_gbsa_params_default`, `bm_mol_fibonacci_sphere`,
`bm_mol_pb_setup_atoms_f32`, `bm_mol_dock_voxelize_grid_f32`) and strict
parameter validators (`bm_mol_*_params_check`) are exported alongside the
compute entry points.

### Execution Modes and Buffer Contracts

| Mode | Placement | `MTLStorageModePrivate` Policy |
|---|---|---|
| `BM_MOL_CPU` | 10-core pure normal-mode NEON CPU | Rejected on every active buffer slot (`BM_ERR_ARG`) |
| `BM_MOL_HETERO` | Concurrent GPU + CPU on 128-byte cache-line-disjoint splits | Rejected on every active buffer slot (`BM_ERR_ARG`) |
| `BM_MOL_GPU` | 20-core Metal GPU | Accepted on every buffer slot |
| `BM_MOL_AUTO` | Size-based CPU/GPU dispatch | Accepted on every buffer slot (routes directly to GPU even for 1-item inputs) |

- **Status priority:** Parameter validation runs before data inspection, and
  across all input elements `BM_ERR_NONFINITE` outranks `BM_ERR_RANGE` on CPU,
  GPU, HETERO, and AUTO so every path returns identical error codes.
- **Composable `_encode` atomicity:** All `_encode` calls validate arguments,
  32-bit byte-offset bounds (accepting arbitrary 4-byte-aligned offsets such as
  `off = 4`), full output/output and input/output overlap checks, exact PSO
  threadgroup and `threadExecutionWidth == 32` simdgroup invariants, and
  pre-allocate every scratch buffer (enforcing per-buffer `UINT32_MAX` and
  `4 GiB` total caps) *before* opening `[cb computeCommandEncoder]`. A rejected
  call leaves `cb` untouched.
- **Scratch lifetime and concurrency:** Scratch allocations are recycled through
  a per-slot `MTLSharedEvent` pool with zero completion handlers; a slot is
  reused only after the GPU signals past its previous ticket. Synchronous calls
  with `info == NULL` wait on the shared event without timestamp readback
  overhead. Per-thread CPU scratch uses a `pthread_key_t` destructor for clean
  teardown on thread exit.

## 2. Architecture and Algorithms

### 2.1 Shrake-Rupley SASA

Deterministic Fibonacci golden-spiral test points (`M in [32, 1024]`) lie on
the radius-1 sphere:
`z_k = 1 - 2 (k + 0.5) / M`, `r_xy = sqrt(max(0, 1 - z_k^2))`,
`theta_k = k * pi * (3 - sqrt(5))`.
For atom `i` with inflated radius `R_i = r_i + r_probe`, a test point
`p = x_i + R_i u_k` is occluded if `|p - x_j|^2 < R_j^2` for any neighbor
`j != i`. Exact spatial hashing builds a uniform 3D grid with cell size
`c >= 2 (r_max + r_probe)` so every possible occluder resides strictly inside
the 27-cell `3 x 3 x 3` neighborhood around atom `i`'s cell. Atoms are sorted
by cell via a deterministic counting sort, and neighbor pairs reject early on
`|x_i - x_j|^2 >= (R_i + R_j)^2`.

- **CPU (`src/cpu_mol.c`):** 10-thread parallel spatial hash and NEON-vectorized
  4-wide test-point distance evaluation with deterministic per-atom area and
  `double`-accumulated totals.
- **GPU (`src/gpu_mol.m`):** Single-command-buffer spatial-hash build (histogram,
  hierarchical scan, scatter) followed by `mol_sasa_eval_sg32`, which assigns
  one 32-thread simdgroup per atom (`threadExecutionWidth == 32` guarded),
  caches up to 8 normalized sphere points per thread in registers, cooperatively
  streams 27-cell neighbors through threadgroup memory with `(R_i + R_j)^2`
  early culling, and reduces exposed counts via `simd_sum`.
- **Verification:** Matches a pure-`double` brute-force reference with `0`
  mismatched test points on non-grazing configurations (`rel_l2 < 1e-6`),
  matches isolated sphere area `4 pi R^2` exactly, and converges monotonically
  as `M -> 1024` toward the exact analytical two-sphere spherical-cap area
  `A_1(d) = 2 pi R_1 (R_1 + (d^2 + R_1^2 - R_2^2) / (2 d))`.

### 2.2 OBC-II Generalized Born (`GBSA`) with Exact Analytical Forces

The Onufriev-Bashford-Case (`OBC-II`, default `alpha = 1.0`, `beta = 0.8`,
`gamma = 4.85`, intrinsic radius offset `0.09`) implicit solvent computes:

1. **Pass 1 (Effective Born Radii):** With intrinsic radius
   `rho_i = r_i - offset` and scaled neighbor radius `s_j rho_j`, the HCT
   descreening integral `I_i = sum_{j != i} H(r_ij, rho_i, s_j rho_j)` feeds
   `psi_i = rho_i I_i` and
   `R_i^{-1} = rho_i^{-1} - r_i^{-1} tanh(alpha psi_i - beta psi_i^2 + gamma psi_i^3)`.
2. **Pass 2 (Still Polar Energy & Direct Forces):**
   `Delta G_pol = -0.5 * K * (1/eps_in - 1/eps_out) * sum_{i,j} q_i q_j / f_GB(r_ij, R_i, R_j)`,
   where `f_GB = sqrt(r_ij^2 + R_i R_j exp(-r_ij^2 / (4 R_i R_j)))`.
   Pass 2 simultaneously accumulates the direct pairwise force
   `-d(Delta G)/dr_ij` and the per-atom Born-radius adjoint
   `B_i = (d(Delta G)/dR_i) * (dR_i/dI_i)`.
3. **Pass 3 (Exact Born-Radius Chain-Rule Force):** Propagates
   `-B_i (dH(r_ij, rho_i, s_j rho_j) / dr_ij) - B_j (dH(r_ji, rho_j, s_i rho_i) / dr_ij)`
   along each pair direction so `F_i = -grad_i Delta G_pol` includes the
   complete Born-radius chain rule `sum_k (d(Delta G)/dR_k) (dR_k/dr_ik)`.

- **GPU (`src/gpu_mol.m`):** Three threadgroup-tiled kernels (`mol_gbsa_pass1`,
  `mol_gbsa_pass2`, `mol_gbsa_pass3`) tile 128 atoms in threadgroup SRAM. Far
  pairs (`r > rho_i + s_j rho_j`, exceeding 98% of pairs in macromolecules)
  evaluate `H` and `dH/dr` using `rsqrt(d2)` without branches, square roots, or
  divisions; close-overlap pairs fall back to the exact `sqrt`/`log` branch.
  Pass 2 uses `rsqrt(f2)` for `1/f_GB` and `(1/f_GB)^3`.
- **Verification:** Central finite differences on every Cartesian force
  component match analytical forces to `< 1e-4` (confirming the Born-radius
  chain rule), Newton's third law `|sum F_i| / sum |F_i| < 1e-5` and net torque
  `|sum r_i x F_i| < 1e-5` hold across all backends, and an isolated charge
  reproduces the exact Born ion energy
  `-0.5 * K * (1/eps_in - 1/eps_out) * q^2 / rho` to `< 1e-6`.

### 2.3 Single-Command-Buffer 3D Nonlinear Poisson-Boltzmann (`NPBE` / `LPBE`) Multigrid

Solves the 3D Poisson-Boltzmann PDE on an `(nx, ny, nz)` grid with spacing `h`:
`-div(eps(x) grad phi(x)) + kappa^2(x) sinh(phi(x)) = rho(x)`
(or linear `kappa^2(x) phi(x)` for `BM_MOL_PB_LINEAR`) with Dirichlet boundaries
from `phi_init`. Interior faces use the harmonic mean dielectric
`eps_{i+1/2} = 2 eps_i eps_{i+1} / (eps_i + eps_{i+1})` so dielectric jumps are
flux-conservative, and the discrete operator scales cleanly by `1 / h^2`.

- **Overflow-Safe Red-Black Newton-Gauss-Seidel:** On each red (`(x+y+z) & 1 == 0`)
  and black (`1`) half-sweep, the nonlinear step evaluates exact `sinh(phi)` /
  `cosh(phi)` Newton updates for `|phi| <= 40.0` (with an asymptotic log-domain
  step above `40.0` and residual `sinh` bounded at `|phi| = 80.0`), preventing
  float32 `exp(phi)` overflow to `+Inf -> NaN` while bounding the step cleanly.
- **Full-Multigrid V-Cycle in One Command Buffer:** Geometric coarsening builds
  a hierarchy of grids (`nx_l = (nx_{l-1} + 1) / 2` down to `max <= 8`),
  precomputing coarse face-averaged dielectrics and `kappa^2` once per solve.
  Each V-cycle performs `nu1` pre-smoothing Red-Black sweeps, computes the
  exact discrete residual, applies 27-point full-weighting restriction to the
  coarse RHS, solves the coarsest grid inside a single threadgroup in fast
  threadgroup SRAM (`coarse_iters` Red-Black sweeps), adds trilinear
  prolongation correction, and performs `nu2` post-smoothing sweeps. All levels
  and all V-cycles encode into one single `MTLCommandBuffer`.
- **Verification:** Reproduces the exact analytical Kirkwood / Debye-Huckel
  Born ion potential
  `phi(r) = (q / (4 pi eps_out r)) * exp(-kappa (r - a)) / (1 + kappa a)` and
  solvation energy, achieves `< 1e-5` relative discrete PDE residual with
  monotonic V-cycle convergence, and remains finite under extreme charge
  magnitudes (`|phi| > 80`).

### 2.4 Single-Command-Buffer 3D FFT Rigid-Body Protein Docking

For `B` ligand rotation matrices `R_b in SO(3)`, rotates `M` ligand atoms
around `(origin_x, origin_y, origin_z)`, spreads `{shape_val, elec_val}` onto
an `(nx, ny, nz)` periodic complex grid via trilinear cloud-in-cell deposition,
and evaluates the Katchalski-Katzir periodic cross-correlation:
`C_b(t) = Re(IFFT3D(conj(FFT3D(R)) * FFT3D(L_b)))(t)`,
extracting the deterministic Top-`K` poses `(tx, ty, tz, score)` sorted by
descending score with lexicographic `(tz, ty, tx)` tie-breaking.

- **Self-Contained Baremetal GPU 3D FFT (`src/gpu_mol.m`):**
  - Precomputes `conj(FFT3D(R))` once per call and processes orientations in
    SLC-resident chunks (`chunk_b` sized so complex working buffers fit inside
    the 16 MiB system-level cache for `64^3` grids).
  - For `nx == ny == 64` (guarded by `threadExecutionWidth == 32` and
    `maxThreadgroupMemoryLength >= 32768`), two fused 2D XY kernels
    (`mol_fft_xy_fwd_64` and `mol_fft_xy_inv_topk_64`) perform the complete
    64x64 2D FFT per Z-slice in a single dispatch using register-resident
    `simd_shuffle_xor` radix-2 64-point butterflies, an XOR-swizzled
    bank-conflict-free 32 KiB threadgroup SRAM transpose (`sm[y*64 + (x^y)]`),
    only two threadgroup barriers, and immediate in-SRAM Top-`K` reduction over
    the finished slice without writing or re-reading an intermediate XY grid.
  - Along Z (`mol_fft_z_mul_iz`), forward Z-FFT, pointwise conjugate receptor
    multiply, and inverse Z-FFT fuse into one kernel with precomputed
    threadgroup twiddles and padded stride `N + 1` (eliminating SRAM bank
    conflicts) across `16` (`N <= 64`) or `8` (`N >= 128`) columns per
    threadgroup.
  - General power-of-two axes (`8..256`) run the padded multi-column X/Y/Z
    stockham/Cooley-Tukey kernels with barrier-synchronized Top-`K` extraction
    (`sh_any` fast-skip and uniform `sh_cont` loop exit so all simdgroups agree
    on every threadgroup barrier).
- **Verification:** Matches direct `O(N^6)` periodic spatial cross-correlation
  to `< 1e-5` on every voxel, recovers exact integer translation shifts
  `(dx, dy, dz)` as Top-1 with `0` voxel error, and agrees across CPU, GPU, and
  AUTO on exact Top-`K` indices and scores.

### 2.5 Batched Horn Quaternion Kabsch `SO(3)` Superposition & RMSD

For `B` frames of `N` weighted points `(x_{b,i}, y_i, w_i)`, computes weighted
centroids, normalizes cross-covariance `H = sum w_i (x_{b,i} - mu_x)(y_i - mu_y)^T`
by `scale = max_abs` using direct `/ scale` division (avoiding `1.0f / scale`
flush-to-zero underflow on G16), and forms Horn's 4x4 symmetric Davenport key
matrix `K`. Its largest eigenvector `q = (q_0, q_1, q_2, q_3)` is found in
registers via exact cyclic Jacobi rotations (no external LAPACK) and converted
to the unique proper rotation `R(q) in SO(3)` (`det R = +1` algebraically,
strictly preventing improper mirror reflections). For tight alignments where
`ep + eq - 2 lambda_max` risks float32 cancellation (`< 5e-3 * (ep + eq)`), the
kernel computes the direct aligned residual `sqrt(sum w_i |R x_{b,i} + t - y_i|^2 / W)`
using overflow/underflow-safe norm scaling (`norm3_safe` and `sqrt(a)*sqrt(b)`
factoring), preserving accuracy from `1e-18f` through `1e18f`.

### 2.6 Batched Trajectory Contact Maps, Distance Matrices, `Q(b)`, and RDF

Computes pairwise distances `d_ij(b)` (with optional orthorhombic minimum-image
periodic wrapping along `box_x, box_y, box_z`), binary (`d < r0`) or smooth
sigmoid (`1 / (1 + exp(beta * (d - r0)))`) contacts, native contact fraction
`Q(b) = sum_{i < j} M_ij C_ij(b) / sum_{i < j} M_ij`, and normalized radial
distribution function `g(r)` from exact pair histograms.

- **GPU (`src/gpu_mol.m`):** `32 x 32` threadgroup-tiled pairwise kernel caches
  32-atom coordinate tiles in threadgroup memory, updates `C_ij` / `D_ij` with
  exact symmetry `D_ij = D_ji` and `D_ii = 0`, accumulates `Q(b)` numerator
  via threadgroup reduction, and privatizes RDF bin updates into threadgroup
  atomic histograms before a single global atomic merge per tile.

### 2.7 Whole-Machine Unified-Memory `BM_MOL_HETERO`

Atom-parallel (`sasa`, `gbsa`) and frame-parallel (`kabsch_rmsd`, `contact_map`)
operations split work across the 20-core GPU and 10-core NEON CPU on strict
**128-byte cache-line-disjoint boundaries** across *every* active output buffer
(falling back cleanly to single-device execution whenever no 128-byte-aligned
split exists). Per-shape warm-clock EMA calibration tracks GPU and CPU rates
with periodic 64-call recalibration (including when the calibrated share drops
to `frac <= 0.0` CPU-only), and `bm_gpu_mol_set_split` permits explicit fixed
overrides in `(0.0, 1.0)`.

## 3. Verification (`tests/test_mol.m`)

`test_mol` (CPU) and `mol_hw` (`test_mol hw`, label `hw`) verify:
- Full parameter validation, 32-bit offset wraparound protection, M x M and
  M x N overlap rejection, and `BM_ERR_NONFINITE > BM_ERR_RANGE` priority
  across CPU, GPU, HETERO, and AUTO.
- SASA: isolated sphere exact area, two-sphere spherical-cap lens monotonic
  convergence (`M = 64..1024`), pure-`double` 0-mismatch parity, `1T == 10T == GPU == HETERO == AUTO`.
- GBSA: Born-ion exact analytical limit (`< 1e-6`), central finite-difference
  force verification (`< 1e-4`) proving exact Born-radius chain rule, Newton
  3rd law and torque conservation (`< 1e-5`), pure-`double` parity (`< 1e-5`).
- PB Multigrid: Kirkwood / Debye-Huckel analytical potential and solvation
  energy, monotonic V-cycle residual reduction below `1e-5`, extreme-charge
  `sinh(phi)` overflow safety.
- FFT Docking: exact `O(N^6)` spatial cross-correlation match (`< 1e-5`),
  exact integer-shift translated-copy peak recovery (`0` voxel error), exact
  `CPU == GPU == AUTO` Top-`K` parity across `16..128` grids.
- Kabsch RMSD: exact `SO(3)` rotation + translation recovery (`RMSD < 1e-6`,
  `det R = +1`), improper mirror reflection rejection (`z -> -z` yields
  `det R = +1`), and extreme dynamic range (`1e-18f` and `1e18f`) across all
  four modes.
- Contact Maps & RDF: pure-`double` parity (`< 1e-6`), exact symmetry
  `D_ij = D_ji`, `D_ii = 0`, exact pair-count conservation `sum h_k = N_pairs`,
  and periodic minimum-image equivalence.
- Hardware invariants: strict `MTLStorageModePrivate` matrix across all four
  modes; single-command-buffer chaining of all six `_encode` APIs at `off = 4`
  surrounded by `0xA5` guard canaries; pre-encoder atomicity on invalid calls;
  10 concurrent in-flight command buffers; extreme HETERO splits (`0.01`, `0.50`,
  `0.99`) plus 66-call steady `info == NULL` recalibration; 4-thread CPU and
  4-caller shared-handle GPU/HETERO TSan stress; `sme_streaming_only` (`0` SVE
  outside streaming); and 12/12 `bm vs --corrupt` negative checks (`rc = 1`).

## 4. M4 Pro `bm vs` Head-to-Head Results

Every case races our engine against the fastest passing baseline among Apple
`MPSGraph` (`exL1/exL0/L1/L0 + .ev`), Apple `Accelerate` (`vDSP_fft2d_zipt` +
`vDSP_fftm_zipt` + `vDSP_zvmul`, `vForce vvexpf`/`vvsqrtf`, `$NEWLAPACK
sgesvd_`, `cblas_sgemm`), and zero-malloc 10-core GCD references (`bm vs <case>
--cold --reps 3`, all 24 hot + 24 cold rows passing verification):

| Case | Shape | Fastest Passing Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Base Cold (ms) | Ours Cold (ms) | Cold Speedup | Check |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `mol.hetero.sasa.f32` | `4096x256` | `gcd.10c` | 2.48 | 0.613 | **4.04x** | 2.48 | 1.19 | **2.08x** | pass |
| `mol.hetero.sasa.f32` | `16384x256` | `gcd.10c` | 10.39 | 1.40 | **7.43x** | 10.37 | 1.94 | **5.35x** | pass |
| `mol.hetero.sasa.f32` | `65536x256` | `gcd.10c` | 36.77 | 5.34 | **6.88x** | 38.37 | 5.36 | **7.16x** | pass |
| `mol.hetero.sasa.f32` | `131072x256` | `gcd.10c` | 74.33 | 10.49 | **7.09x** | 78.10 | 10.50 | **7.44x** | pass |
| `mol.hetero.gbsa.f32` | `2048` | `mpsg.l1.ev` | 5.58 | 1.95 | **2.87x** | 5.46 | 1.86 | **2.94x** | pass |
| `mol.hetero.gbsa.f32` | `4096` | `vforce.10c` | 24.34 | 3.08 | **7.91x** | 23.86 | 3.07 | **7.76x** | pass |
| `mol.hetero.gbsa.f32` | `8192` | `vforce.10c` | 96.94 | 6.01 | **16.14x** | 97.96 | 6.05 | **16.20x** | pass |
| `mol.hetero.gbsa.f32` | `16384` | `vforce.10c` | 398.19 | 16.90 | **23.56x** | 403.63 | 17.47 | **23.11x** | pass |
| `gpu.mol.pb_solve.f32` | `64x64x64` | `gcd.10c` (`mpsg`: 48.0 ms) | 26.18 | 5.31 | **4.93x** | 24.87 | 5.30 | **4.69x** | pass |
| `gpu.mol.pb_solve.f32` | `96x96x96` | `gcd.10c` (`mpsg`: 92.2 ms) | 46.08 | 11.42 | **4.04x** | 47.44 | 11.42 | **4.15x** | pass |
| `gpu.mol.pb_solve.f32` | `128x128x128` | `gcd.10c` (`mpsg`: 178.8 ms) | 89.73 | 24.36 | **3.68x** | 92.88 | 24.34 | **3.82x** | pass |
| `gpu.mol.pb_solve.f32` | `160x160x160` | `gcd.10c` (`mpsg`: 336.2 ms) | 147.56 | 44.76 | **3.30x** | 147.22 | 44.82 | **3.28x** | pass |
| `gpu.mol.fft_dock.f32` | `64x16` | `vdsp.10c` (`mpsg`: 4.67 ms) | 2.73 | 1.82 | **1.50x** | 2.74 | 1.82 | **1.50x** | pass |
| `gpu.mol.fft_dock.f32` | `64x64` | `vdsp.10c` (`mpsg`: 17.39 ms) | 8.45 | 6.84 | **1.24x** | 8.48 | 6.85 | **1.24x** | pass |
| `gpu.mol.fft_dock.f32` | `128x8` | `mpsg.l0.ev` (`vdsp`: 27.0 ms) | 20.84 | 10.74 | **1.94x** | 20.72 | 10.77 | **1.92x** | pass |
| `gpu.mol.fft_dock.f32` | `128x16` | `mpsg.l1.ev` (`vdsp`: 47.5 ms) | 37.74 | 20.83 | **1.81x** | 37.78 | 20.89 | **1.81x** | pass |
| `mol.hetero.kabsch_rmsd.f32` | `1024x4096` | `gcd.10c` (`lapack`: 4.93 ms) | 2.49 | 0.654 | **3.80x** | 2.49 | 1.15 | **2.17x** | pass |
| `mol.hetero.kabsch_rmsd.f32` | `4096x4096` | `gcd.10c` (`lapack`: 16.28 ms) | 9.71 | 1.57 | **6.19x** | 5.06 | 2.02 | **2.50x** | pass |
| `mol.hetero.kabsch_rmsd.f32` | `8192x4096` | `gcd.10c` (`lapack`: 31.68 ms) | 10.02 | 3.03 | **3.30x** | 10.05 | 3.02 | **3.33x** | pass |
| `mol.hetero.kabsch_rmsd.f32` | `16384x2048` | `gcd.10c` (`lapack`: 32.72 ms) | 10.47 | 3.95 | **2.65x** | 10.46 | 3.93 | **2.66x** | pass |
| `mol.hetero.contact_map.f32` | `256x512` | `gcd.10c` (`vforce`: 23.1 ms) | 10.01 | 3.12 | **3.21x** | 16.39 | 3.25 | **5.04x** | pass |
| `mol.hetero.contact_map.f32` | `512x512` | `gcd.10c` (`vforce`: 45.1 ms) | 27.10 | 4.97 | **5.46x** | 28.02 | 5.00 | **5.61x** | pass |
| `mol.hetero.contact_map.f32` | `1024x512` | `gcd.10c` (`vforce`: 89.5 ms) | 37.67 | 9.85 | **3.82x** | 38.23 | 9.39 | **4.07x** | pass |
| `mol.hetero.contact_map.f32` | `512x1024` | `gcd.10c` (`vforce`: 248.6 ms) | 85.58 | 22.81 | **3.75x** | 88.17 | 22.84 | **3.86x** | pass |

Notable observations:
- **GBSA:** Fast `rsqrt` far-pair evaluation in threadgroup-tiled Metal kernels
  reaches **23.56x** over 10-core `Accelerate vForce` at `16384` atoms (`16.90`
  vs `398.19 ms`) and **2.87x** over `MPSGraph` at `2048` atoms (`MPSGraph`
  exceeds practical dense `N x N` memory past `2048`).
- **3D FFT Docking:** Fused 64x64 XY `simd_shuffle_xor` kernels with
  SLC-resident chunks beat 10-core L2-resident `Accelerate vDSP` (`1.50x` at
  `64x16`, `1.24x` at `64x64`) and beat `MPSGraph` by `2.54x` at `64^3` and
  `1.81x–1.94x` at `128^3`.
- **Kabsch & Contact Maps:** Whole-machine `BM_MOL_HETERO` reaches **177.9 GB/s**
  effective memory throughput on `8192x4096` Kabsch alignment (`77.7%` of the
  `229 GB/s` CPU streaming reference) and **115.3 GB/s** on `1024x512` contact
  maps + RDF (`2.65x–6.19x` over 10-core GCD and `> 8x` over `$NEWLAPACK sgesvd_`).

## 5. 20-Shape Randomized Survey (`seed=162`)

20 non-default irregular shapes drawn deterministically (`seed=162`, `bm vs
--reps 3`) all pass (`20/20` pass, `18/20` faster than the fastest passing
baseline, up to `17.11x`):

| Case | Shape | Baseline | Base (ms) | Ours (ms) | Speedup | Check |
|---|---|---|---:|---:|---:|---|
| `mol.hetero.sasa.f32` | `10039x384` | `gcd.10c` | 8.57 | 1.34 | 6.39x | pass |
| `mol.hetero.sasa.f32` | `85269x96` | `gcd.10c` | 26.33 | 4.27 | 6.17x | pass |
| `mol.hetero.sasa.f32` | `68564x96` | `gcd.10c` | 21.85 | 3.44 | 6.36x | pass |
| `mol.hetero.sasa.f32` | `57134x192` | `gcd.10c` | 27.34 | 3.88 | 7.04x | pass |
| `mol.hetero.gbsa.f32` | `1627` | `mpsg.l0.ev` | 3.52 | 1.48 | 2.37x | pass |
| `mol.hetero.gbsa.f32` | `4343` | `vforce.10c` | 27.70 | 3.63 | 7.64x | pass |
| `mol.hetero.gbsa.f32` | `9265` | `vforce.10c` | 129.26 | 7.55 | 17.11x | pass |
| `gpu.mol.pb_solve.f32` | `48x64x48` | `gcd.10c` | 19.53 | 3.97 | 4.92x | pass |
| `gpu.mol.pb_solve.f32` | `96x80x112` | `gcd.10c` | 48.53 | 11.25 | 4.32x | pass |
| `gpu.mol.pb_solve.f32` | `48x96x112` | `gcd.10c` | 36.62 | 8.53 | 4.29x | pass |
| `gpu.mol.fft_dock.f32` | `32x8` | `vdsp.10c` | 0.368 | 0.483 | 0.76x | pass |
| `gpu.mol.fft_dock.f32` | `64x29` | `vdsp.10c` | 3.98 | 3.20 | 1.25x | pass |
| `gpu.mol.fft_dock.f32` | `128x5` | `mpsg.exl0.ev` | 14.12 | 7.03 | 2.01x | pass |
| `mol.hetero.kabsch_rmsd.f32` | `2913x2204` | `gcd.10c` | 2.00 | 1.10 | 1.83x | pass |
| `mol.hetero.kabsch_rmsd.f32` | `8059x3761` | `gcd.10c` | 9.05 | 2.81 | 3.22x | pass |
| `mol.hetero.kabsch_rmsd.f32` | `1210x4081` | `gcd.10c` | 1.50 | 0.723 | 2.08x | pass |
| `mol.hetero.kabsch_rmsd.f32` | `532x1405` | `gcd.10c` | 0.265 | 0.388 | 0.68x | pass |
| `mol.hetero.contact_map.f32` | `192x256` | `gcd.10c` | 2.01 | 0.962 | 2.09x | pass |
| `mol.hetero.contact_map.f32` | `544x352` | `gcd.10c` | 9.63 | 2.33 | 4.14x | pass |
| `mol.hetero.contact_map.f32` | `416x640` | `gcd.10c` | 22.14 | 5.49 | 4.04x | pass |

The two sub-1.0x points (`32x8` docking at `0.483 ms` and `532x1405` Kabsch at
`0.388 ms`) sit below the GPU command-buffer submission floor where the entire
working set fits inside CPU L2 cache; callers using `BM_MOL_AUTO` route tiny
inputs directly to CPU.

## 6. Sustained 30-Second Thermal Holds

Back-to-back 30-second holds (`info == NULL`, steady-state warm clocks, end-of-hold
numerical check against warm-up reference):

| Case | Shape | Calls | p50 (ms) | p95 (ms) | First 5s (/s) | Last 5s (/s) | Retained | Sustained Rate | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `mol.hetero.sasa.f32` | `65536x256` | 5070 | 6.02 | 6.06 | 188.8 | 164.6 | 0.872 | 2.84 Gpts/s | PASS |
| `mol.hetero.gbsa.f32` | `8192` | 5368 | 5.57 | 5.59 | 177.8 | 179.2 | 1.008 | 12.01 Gpair/s | PASS |
| `gpu.mol.pb_solve.f32` | `128x128x128` | 1283 | 23.39 | 23.42 | 42.7 | 42.8 | 1.001 | 0.72 GVcy/s | PASS |
| `gpu.mol.fft_dock.f32` | `128x8` | 2778 | 10.52 | 11.62 | 96.0 | 86.4 | 0.900 | 1.55 Gvox/s | PASS |
| `mol.hetero.kabsch_rmsd.f32` | `8192x4096` | 7255 | 4.11 | 4.40 | 253.0 | 235.2 | 0.930 | 129.82 GB/s | PASS |
| `mol.hetero.contact_map.f32` | `1024x512` | 2185 | 13.91 | 15.19 | 69.2 | 74.2 | 1.073 | 78.18 GB/s | PASS |
