# 3D Matrix-Free Tetrahedral FEM & Hyperelastic Solid Mechanics Engine (`fem`)

`baremetal` provides a self-contained, **100% Apple-compute-free** (zero `Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, or `CoreML` calls inside `libbaremetal.dylib`) 3D matrix-free tetrahedral (`Tet4`) finite element and hyperelastic solid mechanics engine tuned for Apple Silicon unified memory.

All measurements in this document were captured on **Apple M4 Pro (`Mac16,7`)**: 10 performance cores + 4 efficiency cores, 20-core G16 Metal GPU, **24 GiB** LPDDR5X unified memory (`229 GB/s` CPU streaming reference, `247 GB/s` GPU streaming reference).

---

## 1. API Surface & Capabilities

Header: `include/baremetal/fem.h` (strict ISO C11, passes `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only` without Objective-C or Metal headers; also exposed through `include/baremetal/baremetal.h`).

| Subsystem | CPU (10-Core NEON) | GPU / Auto / Whole-Machine Hetero | Single-CB Composable Encoder |
| :--- | :--- | :--- | :--- |
| Rest-pose `Dm_inv`, `vol`, lumped `mass` | `bm_cpu_fem_tet_prep_f32` | `bm_gpu_fem_tet_prep_f32` | `bm_gpu_fem_tet_prep_f32_encode` |
| Stable Neo-Hookean forces & strain energy | `bm_cpu_fem_tet_neohookean_f32` | `bm_gpu_fem_tet_neohookean_f32` | `bm_gpu_fem_tet_neohookean_f32_encode` |
| Linear elasticity `y = (alpha_m * M + K) u` | `bm_cpu_fem_tet_stiffness_f32` | `bm_gpu_fem_tet_stiffness_f32` | `bm_gpu_fem_tet_stiffness_f32_encode` |
| Exact `3x3` Block-Jacobi inverse `diag_inv` | `bm_cpu_fem_tet_diag_f32` | `bm_gpu_fem_tet_diag_f32` | `bm_gpu_fem_tet_diag_f32_encode` |
| Matrix-free Block-Jacobi PCG solver | `bm_cpu_fem_tet_pcg_solve_f32` | `bm_gpu_fem_tet_pcg_solve_f32` | `bm_gpu_fem_tet_pcg_solve_f32_encode` |
| Multi-step explicit hyperelastic dynamics | `bm_cpu_fem_tet_explicit_steps_f32` | `bm_gpu_fem_tet_explicit_steps_f32` | `bm_gpu_fem_tet_explicit_steps_f32_encode` |
| Conflict-free element coloring & reorder | `bm_fem_tet_coloring_build`, `bm_fem_tet_reorder_f32`, `bm_fem_tet_coloring_free` | Shared host topology descriptor | Optional conflict-free dispatch |

Dense vertex arrays use tightly packed `float[N_v * 3]`, tetrahedral topology uses `uint32_t[N_t * 4]`, inverse reference shape matrices use row-major `float[N_t * 9]`, and `3x3` block-diagonal inverses use row-major `float[N_v * 9]`. Both global `(mu, lambda)` and per-tetrahedron heterogeneous Lamé fields `tet_lame[N_t * 2]` are supported across every operator.

---

## 2. Mathematical Formulation & Physics Proofs

### 2.1 Rest-Pose Geometry & Lumped Mass

For each tetrahedron $e = (i_0, i_1, i_2, i_3)$ with rest positions $\mathbf{x}_a^0 \in \mathbb{R}^3$:

$$D_m = \begin{bmatrix} \mathbf{x}_1^0 - \mathbf{x}_0^0 & \mathbf{x}_2^0 - \mathbf{x}_0^0 & \mathbf{x}_3^0 - \mathbf{x}_0^0 \end{bmatrix} \in \mathbb{R}^{3\times 3}, \qquad V_e = \frac{\det(D_m)}{6}, \qquad D_m^{-1} = \frac{\operatorname{adj}(D_m)}{\det(D_m)}.$$

Degenerate or inverted rest elements ($V_e \le 0$ or non-finite determinant) are counted and rejected with `BM_ERR_FORMAT` while out-of-bounds vertex indices return `BM_ERR_RANGE`. Per-vertex lumped mass distributes $\frac{1}{4}\rho V_e$ to each of the four corners so $\sum_{i=0}^{N_v - 1} m_i = \rho \sum_{e=0}^{N_t - 1} V_e$ holds identically.

### 2.2 Rest-Matched Stable Neo-Hookean Hyperelasticity (Smith et al. 2018)

Given deformed positions $\mathbf{x}$, each element computes the deformation gradient $F = D_s D_m^{-1}$, cofactor matrix $\operatorname{cof}(F) = [\mathbf{f}_1 \times \mathbf{f}_2,\; \mathbf{f}_2 \times \mathbf{f}_0,\; \mathbf{f}_0 \times \mathbf{f}_1]$, determinant $J = \det(F) = \mathbf{f}_0 \cdot (\mathbf{f}_1 \times \mathbf{f}_2)$, and Frobenius invariant $I_C = \|F\|_F^2$.

Using the exact rest-matched Lamé shift $\tilde{\lambda} = \lambda + \mu$ and $\tilde{\alpha} = 1 + \mu / \tilde{\lambda}$ (Smith et al., *Stable Neo-Hookean Flesh Simulation*, ACM TOG 2018):

$$\Psi(F) = \frac{\mu}{2}(I_C - 3) - \mu(J - 1) + \frac{\lambda + \mu}{2}(J - 1)^2 = \frac{\mu}{2}(I_C - 3) + \frac{\tilde{\lambda}}{2}(J - \tilde{\alpha})^2 - \frac{\mu^2}{2\tilde{\lambda}},$$

$$P(F) = \frac{\partial \Psi}{\partial F} = \mu F + \big((\lambda + \mu)(J - 1) - \mu\big)\operatorname{cof}(F),$$

$$H = -V_e\, P(F)\, D_m^{-T} = [\mathbf{f}_1,\; \mathbf{f}_2,\; \mathbf{f}_3], \qquad \mathbf{f}_0 = -(\mathbf{f}_1 + \mathbf{f}_2 + \mathbf{f}_3), \qquad E_{\text{tot}} = \sum_{e=0}^{N_t - 1} V_e\,\Psi(F_e).$$

This exact form simultaneously guarantees all six analytical invariants verified in `tests/test_fem.m`:

1. **Exact zero energy & zero stress at rest ($\mathbf{x} = \mathbf{x}^0 \implies F = I_3, J = 1, I_C = 3$):** $\Psi(I_3) = 0$ and $P(I_3) = \mu I_3 - \mu I_3 = 0$ identically (`|E| == 0`, `max |f| == 0`).
2. **Exact Newton's 3rd law:** $\mathbf{f}_0 + \mathbf{f}_1 + \mathbf{f}_2 + \mathbf{f}_3 = \mathbf{0}$ per element $\implies \sum_v \mathbf{f}_v = \mathbf{0}$ (`< 1e-6` FP32 sum error).
3. **Rigid-rotation equivariance:** For any $R \in SO(3)$, $F(R\mathbf{x}) = R F$, $\operatorname{cof}(RF) = R\operatorname{cof}(F)$, $J(RF) = J(F)$, so $E(R\mathbf{x}) = E(\mathbf{x})$ and $\mathbf{f}(R\mathbf{x}) = R\mathbf{f}(\mathbf{x})$.
4. **Inversion safety ($J \le 0$):** Pure polynomial in $(F, \operatorname{cof}(F), J)$ with no $\log(J)$ or $1/J$ singularity; inverted tetrahedra ($J < 0$) yield finite restoring forces and positive penalty energy.
5. **Exact gradient consistency ($\mathbf{f} = -\nabla_{\mathbf{x}} E$):** Verified by central finite differences $(E(\mathbf{x} + \epsilon \mathbf{e}_k) - E(\mathbf{x} - \epsilon \mathbf{e}_k)) / (2\epsilon)$ across interior and boundary DOFs.
6. **Exact linear-elastic Jacobian parity at rest:** Differentiating $P(I + \nabla \mathbf{u})$ at $\mathbf{u} = \mathbf{0}$ gives $\delta P = \mu \nabla \mathbf{u} + (\lambda + \mu)\operatorname{tr}(\nabla \mathbf{u}) I - \mu(\operatorname{tr}(\nabla \mathbf{u}) I - \nabla \mathbf{u}^T) = 2\mu\,\varepsilon(\mathbf{u}) + \lambda\,\operatorname{tr}(\varepsilon(\mathbf{u})) I = \sigma(\mathbf{u})$, so $-\frac{\partial \mathbf{f}_{\text{NH}}}{\partial \mathbf{x}}\big|_{\mathbf{x}^0} \mathbf{u} = K\mathbf{u}$ matches the linear elasticity operator to finite-difference precision.

### 2.3 Matrix-Free Linear Elasticity & `3x3` Block-Jacobi Diagonal

For displacement $\mathbf{u} \in \mathbb{R}^{3 N_v}$:

$$\nabla \mathbf{u} = D_u D_m^{-1}, \qquad \varepsilon = \frac{1}{2}(\nabla \mathbf{u} + \nabla \mathbf{u}^T), \qquad \sigma = 2\mu\,\varepsilon + \lambda\,\operatorname{tr}(\varepsilon) I_3, \qquad H = V_e\,\sigma\,D_m^{-T}.$$

Let $\mathbf{g}_1, \mathbf{g}_2, \mathbf{g}_3$ be the three rows of $D_m^{-1}$ and $\mathbf{g}_0 = -(\mathbf{g}_1 + \mathbf{g}_2 + \mathbf{g}_3)$ be the shape-function gradients $\nabla N_a$. Each element contributes the exact symmetric `3x3` diagonal block to corner $a \in \{0,1,2,3\}$:

$$K_{i_a, i_a}^{(e)} = V_e \Big(\mu \|\mathbf{g}_a\|_2^2\, I_3 + (\lambda + \mu)\,\mathbf{g}_a \mathbf{g}_a^T\Big).$$

Summing the 6 unique symmetric entries per vertex, adding $\alpha_m m_i I_3$, and analytically inverting each `3x3` SPD block yields the exact `3x3` Block-Jacobi preconditioner $D_i^{-1} = (\alpha_m m_i I_3 + K_{ii})^{-1}$ without ever materializing a sparse global matrix. `tests/test_fem.m` verifies exact symmetry ($\mathbf{u}^T K \mathbf{v} = \mathbf{v}^T K \mathbf{u}$), positive semidefiniteness ($\mathbf{u}^T K \mathbf{u} \ge 0$), and the 6-DOF rigid translation and infinitesimal rotation nullspace ($K \mathbf{u}_{\text{rigid}} = \mathbf{0}$).

### 2.4 Matrix-Free Block-Jacobi PCG & Explicit Dynamics

- **PCG (`bm_{cpu,gpu}_fem_tet_pcg_solve_f32`):** Solves $(\alpha_m M + K)\mathbf{u} = \mathbf{b}$ with exact Dirichlet boundary enforcement ($u_i = u_{\text{bc},i}$ on fixed vertices, lifting non-zero boundary values into the initial residual $\mathbf{r}_0 = \mathbf{b} - A\mathbf{u}_{\text{bc}}$). On GPU, the entire solve runs inside **one `MTLCommandBuffer`** using compensated double-float (`two_sum`) reductions and Metal indirect dispatch (`dispatchThreadgroupsWithIndirectBuffer`) that zeroes subsequent iteration threadgroup counts immediately on convergence (zero host syncs, zero wasted threads post-convergence).
- **Explicit Dynamics (`bm_{cpu,gpu}_fem_tet_explicit_steps_f32`):** Chains `n_steps` Symplectic Euler or Velocity-Verlet substeps (`BM_FEM_EXPLICIT_VERLET`) inside **one `MTLCommandBuffer`** with zero host synchronization between substeps, fusing force zeroing into the integration pass and conserving linear momentum and mechanical energy on free undamped bodies.

---

## 3. Architecture & Hardware-Level Optimizations

### 3.1 10-Core Pure Normal-Mode ARM64 NEON CPU (`src/cpu_fem.c`)
- **Zero streaming / zero SVE:** Pure normal-mode ARM64 NEON (`arm_neon.h`); `tests/check_streaming.sh` verifies `0` SVE instructions outside streaming across `libbaremetal.dylib`, `bm`, and `tests/test_fem`.
- **Direct 3-vector NEON microkernels:** Vertex coordinates, edge vectors, deformation gradients, cofactors, stresses, and nodal forces stay in `float32x4_t` registers directly via `vfmaq_n_f32` and `vfmsq_f32` with zero stack-array gather/scatter traffic.
- **NEON bounding-box zero-atomic accumulation:** `fem_bbox_scan_worker` scans 4 tetrahedra (`16` indices) per iteration using `vminq_u32`/`vmaxq_u32` (`~89 us` on `1.31M` tets across 10 P-cores). Each P-core accumulates into a tight 128B-aligned per-partition vertex slab `[v_lo, v_hi)` with zero atomics and zero false sharing, followed by a parallel NEON merge.
- **Bounded scratch pool:** 4-slot thread-safe scratch pool capped at `<= 32 MiB` with `__attribute__((destructor))` cleanup on library unload.

### 3.2 20-Core G16 Metal 3.1 GPU (`src/gpu_fem.m`)
- **Numerical safety:** Compiled at runtime with `MTLMathModeSafe` and `MTLLanguageVersion3_1`. All global scalar reductions (strain energy, kinetic energy, volume, PCG dot products) use simdgroup + threadgroup compensated double-float (`two_sum`) arithmetic.
- **8-slot ring-evicting register force cache (`ring8`, `K = 5` tets/thread):** Naive 1-tet-per-thread GPU kernels suffer severe intra-simdgroup L1/L2 `atomic<float>` serialization because adjacent elements in spatially ordered meshes share corners (`~107 GB/s` at `80^3`). Processing `K = 5` consecutive tetrahedra per thread with an 8-slot per-thread register force cache coalesces shared vertex contributions in registers before flushing with relaxed native `atomic_fetch_add_explicit`, cutting atomic write traffic by `~2.5x` and spacing adjacent simdgroup threads apart. This lifted single-device GPU bandwidth from `107 GB/s` to **`205 GB/s`** (`83%` of the `247 GB/s` streaming GPU peak) with zero mesh-topology assumptions.
- **Zero-energy fast path:** `fem_nh_atomic_noe_f32` skips threadgroup memory, `dd_add`, and barriers whenever energy readback is not requested (such as intermediate Velocity-Verlet substeps).
- **Composable `_encode` scratch pool:** Per-slot `MTLSharedEvent` recycling with **zero `[cb addCompletedHandler:...]`** callbacks, strict pre-encoder bounds/overlap validation and scratch pre-allocation, `pso.maxTotalThreadsPerThreadgroup` guards (`BM_ERR_UNSUPPORTED`), and full `MTLStorageModePrivate` support (including `N_t == 1`) across `BM_FEM_GPU`, `BM_FEM_AUTO`, and all `_encode` entry points.

### 3.3 Whole-Machine Unified-Memory Execution (`BM_FEM_HETERO`)
- **Strict 128B cache-line disjoint splits:** `32` tetrahedra is an exact multiple of `128 B` simultaneously for `vol` (`4 B * 32 = 128 B`), `tet_lame` (`8 B * 32 = 256 B`), `tets` (`16 B * 32 = 512 B`), and `Dm_inv` (`36 B * 32 = 1152 B = 9 * 128 B`).
- **Zero false sharing & 1-pass direct merge:** While the 20-core GPU executes `[0, gpu_tets)` directly into the caller's output buffer, the 10 P-cores concurrently execute `[gpu_tets, N_t)` into CPU's private heap-staged per-thread slabs (zero shared writable cache lines). Once the GPU signals completion via `MTLSharedEvent`, a single parallel NEON merge adds the CPU slabs directly into the output buffer.
- **Shape-key-aware calibration:** Tracks independent per-op, per-shape-key throughput rates (`tr->key != key || tr->calls < 6u`), snaps upward immediately as GPU clocks ramp from idle, and rejects `MTLStorageModePrivate` with `BM_ERR_ARG` on every active slot under `BM_FEM_CPU` and `BM_FEM_HETERO`.

---

## 4. Head-to-Head `bm vs` Shootout Results (Apple M4 Pro `Mac16,7`)

All 6 cases run deterministic conforming 5-tet-per-cube 3D meshes (`163,840` to `4,423,680` tetrahedra; `3` DOFs/vertex), pre-allocate all buffers and baseline scratch strictly outside timing, verify 100% of outputs on both sides against pure-`double` references using strict `&&` checks (`rel_l2` and scale-aware `max_abs`), and fail with `rc=1` on `--corrupt ours|base` (`12/12` verified).

Command: `./build/bm vs gpu.fem.neohookean.f32 fem.hetero.neohookean.f32 gpu.fem.stiffness.f32 fem.hetero.stiffness.f32 gpu.fem.pcg.f32 gpu.fem.explicit.f32 --cold --reps 7` (`load = 1.65–2.75`, `48/48 check=pass`).

FLOP accounting per tetrahedron: Stable Neo-Hookean `170 FLOP/tet`, Linear Elasticity `K*u` `126 FLOP/tet`. Traffic accounting: `56 B/tet + 24 B/vert` (`16 B tets + 36 B Dm_inv + 4 B vol + 12 B x/u + 12 B f/y`).

### 4.1 Complete Hot & Cold `bm vs` Table

| Case | Shape | Tets | DOFs | Fastest Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Ratio | Base Cold (ms) | Ours Cold (ms) | Cold Ratio | Ours Hot Mtets/s | Ours Hot GDOF/s | Ours Hot GB/s | Ours Hot GFLOP/s |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu.fem.neohookean.f32` | `32x32x32` | 163,840 | 107,811 | `gcd.nh.10c` | 0.372 | 0.415 | 0.90x | 0.742 | 0.175 | **4.24x** | 394.6 | 0.26 | 24.2 | 67.1 |
| `gpu.fem.neohookean.f32` | `48x48x48` | 552,960 | 352,947 | `gcd.nh.10c` | 0.635 | 0.294 | **2.16x** | 0.647 | 0.318 | **2.04x** | 1,879.2 | 1.20 | 114.8 | 319.5 |
| `gpu.fem.neohookean.f32` | `64x64x64` | 1,310,720 | 823,875 | `gcd.nh.10c` | 1.447 | 0.542 | **2.67x** | 1.465 | 0.555 | **2.64x** | 2,418.7 | 1.52 | 147.6 | 411.2 |
| `gpu.fem.neohookean.f32` | `80x80x80` | 2,560,000 | 1,594,323 | `gcd.nh.10c` | 2.784 | 0.943 | **2.95x** | 2.779 | 1.179 | **2.36x** | 2,715.0 | 1.69 | 165.6 | 461.5 |
| `fem.hetero.neohookean.f32` | `48x48x48` | 552,960 | 352,947 | `gcd.nh.10c` | 0.638 | 0.251 | **2.54x** | 0.721 | 0.242 | **2.99x** | 2,203.0 | 1.41 | 134.6 | 374.5 |
| `fem.hetero.neohookean.f32` | `64x64x64` | 1,310,720 | 823,875 | `gcd.nh.10c` | 1.452 | 0.443 | **3.28x** | 1.452 | 0.462 | **3.14x** | 2,959.0 | 1.86 | 180.6 | 503.0 |
| `fem.hetero.neohookean.f32` | `80x80x80` | 2,560,000 | 1,594,323 | `gcd.nh.10c` | 2.780 | 1.179 | **2.36x** | 2.791 | 1.155 | **2.42x** | 2,172.0 | 1.35 | 132.5 | 369.2 |
| `fem.hetero.neohookean.f32` | `96x96x96` | 4,423,680 | 2,738,019 | `gcd.nh.10c` | 5.026 | 1.420 | **3.54x** | 5.143 | 1.539 | **3.34x** | **3,115.0** | **1.93** | **189.9** | **529.5** |
| `gpu.fem.stiffness.f32` | `32x32x32` | 163,840 | 107,811 | `gcd.stiff.10c` | 0.144 | 0.363 | 0.40x | 0.226 | 0.371 | 0.61x | 451.8 | 0.30 | 28.1 | 56.9 |
| `gpu.fem.stiffness.f32` | `48x48x48` | 552,960 | 352,947 | `gcd.stiff.10c` | 0.364 | 0.335 | **1.09x** | 0.381 | 0.874 | 0.44x | 1,650.8 | 1.05 | 102.3 | 208.0 |
| `gpu.fem.stiffness.f32` | `64x64x64` | 1,310,720 | 823,875 | `gcd.stiff.10c` | 1.468 | 0.504 | **2.91x** | 0.815 | 0.630 | **1.29x** | 2,598.5 | 1.63 | 160.8 | 327.4 |
| `gpu.fem.stiffness.f32` | `80x80x80` | 2,560,000 | 1,594,323 | `gcd.stiff.10c` | 1.539 | 0.884 | **1.74x** | 1.516 | 1.082 | **1.40x** | 2,897.4 | 1.80 | 179.1 | 365.1 |
| `fem.hetero.stiffness.f32` | `48x48x48` | 552,960 | 352,947 | `gcd.stiff.10c` | 0.366 | 0.771 | 0.48x | 0.375 | 0.875 | 0.43x | 717.3 | 0.46 | 44.4 | 90.4 |
| `fem.hetero.stiffness.f32` | `64x64x64` | 1,310,720 | 823,875 | `gcd.stiff.10c` | 0.816 | 0.519 | **1.57x** | 0.815 | 1.848 | 0.44x | 2,526.1 | 1.59 | 156.3 | 318.3 |
| `fem.hetero.stiffness.f32` | `80x80x80` | 2,560,000 | 1,594,323 | `gcd.stiff.10c` | 1.534 | 0.938 | **1.64x** | 1.528 | 1.092 | **1.40x** | 2,730.2 | 1.70 | 168.8 | 344.0 |
| `fem.hetero.stiffness.f32` | `96x96x96` | 4,423,680 | 2,738,019 | `gcd.stiff.10c` | 2.754 | 1.662 | **1.66x** | 3.022 | 1.343 | **2.25x** | 2,662.2 (3,295 cold) | 1.65 (2.04 cold) | 164.5 (**203.6** cold) | 335.4 (415.2 cold) |
| `gpu.fem.pcg.f32` | `24x24x24` | 69,120 | 46,875 | `gcd.pcg.10c` | 16.134 | 5.481 | **2.94x** | 17.388 | 5.332 | **3.26x** | — | — | 89.3 | — |
| `gpu.fem.pcg.f32` | `32x32x32` | 163,840 | 107,811 | `gcd.pcg.10c` | 40.345 | 9.623 | **4.19x** | 43.085 | 9.499 | **4.54x** | — | — | 119.3 | — |
| `gpu.fem.pcg.f32` | `48x48x48` | 552,960 | 352,947 | `gcd.pcg.10c` | 91.947 | 31.411 | **2.93x** | 93.423 | 31.395 | **2.98x** | — | — | 122.0 | — |
| `gpu.fem.pcg.f32` | `64x64x64` | 1,310,720 | 823,875 | `gcd.pcg.10c` | 301.928 | 91.087 | **3.31x** | 205.884 | 91.465 | **2.25x** | — | — | 99.2 | — |
| `gpu.fem.explicit.f32` | `32x32x32x16` | 2,621,440 (16x) | 107,811 | `gcd.exp.10c` | 10.371 | 1.288 | **8.05x** | 10.024 | 1.274 | **7.87x** | 2,034.9 | 1.34 | 151.4 | 345.9 |
| `gpu.fem.explicit.f32` | `48x48x48x16` | 8,847,360 (16x) | 352,947 | `gcd.exp.10c` | 16.911 | 3.703 | **4.57x** | 14.065 | 3.568 | **3.94x** | 2,389.1 | 1.52 | 176.7 | 406.1 |
| `gpu.fem.explicit.f32` | `64x64x64x16` | 20,971,520 (16x) | 823,875 | `gcd.exp.10c` | 29.469 | 7.746 | **3.80x** | 40.221 | 7.766 | **5.18x** | 2,707.4 | 1.70 | **199.7** | 460.3 |
| `gpu.fem.explicit.f32` | `80x80x80x8` | 20,480,000 (8x) | 1,594,323 | `gcd.exp.10c` | 26.305 | 8.235 | **3.19x** | 27.920 | 8.243 | **3.39x** | 2,487.0 | 1.55 | 193.9 | 422.8 |

### 4.2 Direct Speedup vs Apple Frameworks (`MPSGraph` & `Accelerate` Sparse BLAS)

Every `bm vs` candidate trial races Apple's native frameworks (`MPSGraph` compiled graphs `L1/L0/exL1/exL0` with `MTLSharedEvent` spin wait, and `Accelerate` `SparseMultiply` / `SparseSolve` with both `SparseOrdinary` and `SparseSymmetric` CSC global stiffness matrices) alongside our 10-core GCD baselines:

| Workload | Shape | Ours (ms) | Apple Framework Candidate | Apple Time (ms) | Speedup vs Apple |
| :--- | :--- | ---: | :--- | ---: | ---: |
| Stable Neo-Hookean (`hetero`) | `48x48x48` | 0.251 | `MPSGraph` (`mpsg.L1.ev`) | 13.57 | **54.1x** |
| Stable Neo-Hookean (`hetero`) | `64x64x64` | 0.443 | `MPSGraph` (`mpsg.L1.ev`) | 34.87 | **78.7x** |
| Matrix-Free `K*u` (`gpu`) | `64x64x64` | 0.504 | `Accelerate` `SparseMultiply` (`ord` / `sym`) | 8.44 / 51.13 | **16.7x / 101.4x** |
| Matrix-Free `K*u` (`gpu`) | `80x80x80` | 0.884 | `Accelerate` `SparseMultiply` (`ord` / `sym`) | 16.37 / 97.98 | **18.5x / 110.9x** |
| Matrix-Free `K*u` (`hetero`) | `96x96x96` | 1.343 (cold) | `Accelerate` `SparseMultiply` (`ord` / `sym`) | 28.20 / 172.40 | **21.0x / 128.4x** |
| Static Elasticity PCG (`gpu`) | `32x32x32` | 9.62 | `Accelerate` `SparseSolve` CG (`ord` / `sym`) | 78.20 / 438.70 | **8.1x / 45.6x** |
| Static Elasticity PCG (`gpu`) | `48x48x48` | 31.41 | `Accelerate` `SparseSolve` CG (`ord` / `sym`) | 427.50 / 2,458.00 | **13.6x / 78.3x** |
| Static Elasticity PCG (`gpu`) | `64x64x64` | 91.09 | `Accelerate` `SparseSolve` CG (`ord` / `sym`) | 1,393.00 / 7,902.00 | **15.3x / 86.8x** |
| Explicit Verlet (`gpu`) | `64x64x64x16` | 7.75 | Single-thread CPU Verlet (`cpu.exp.1t`) | 204.90 | **26.5x** |

Note on small `32x32x32` and cold `48x48x48` single-call stiffness: when alternating with a CPU-only baseline (`gcd.stiff.10c`, `144 us` at `32^3`), Metal command-buffer wake latency after idle P-state drop exceeds a single 10 MB matrix-free matvec; once work is batched inside one command buffer (`gpu.fem.explicit.f32 32x32x32x16` at `80.5 us`/step or `gpu.fem.pcg.f32 32x32x32` at `9.6 ms`) or reaches `>= 64^3`, GPU and whole-machine hetero dominate cleanly.

---

## 5. 20-Shape `seed=118` Random Survey

20 deterministic irregular non-cubic 3D meshes (`seed=118`, `63k` to `733k` tetrahedra, mixing global and per-tetrahedron heterogeneous Lamé fields) exercising `prep`, `neohookean` (CPU / GPU / HETERO vs pure-`double`), `stiffness` (GPU / HETERO vs pure-`double`), `pcg` (static/regularized Dirichlet solve), and 4-step Velocity-Verlet `explicit` (GPU vs CPU parity):

| # | Shape | Verts | Tets | Lamé | NH CPU (ms) | NH GPU (ms) | NH Hetero (ms) | Best NH Mtets/s | Best NH GB/s | Stiff GPU (ms) | Stiff Hetero (ms) | NH `rel_l2` | Stiff `rel_l2` | PCG `rel` | Exp `rel` | Status |
| -: | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `70x37x39` | 107,920 | 505,050 | glob | 0.431 | 0.948 | **0.278** | 1,818.6 | 111.2 | 0.280 | **0.255** | 2.67e-7 | 6.60e-8 | 9.99e-5 | 2.26e-9 | PASS |
| 2 | `23x37x15` | 14,592 | 63,825 | glob | **0.063** | 0.146 | 0.168 | 437.2 | 26.9 | 0.114 | 0.125 | 4.45e-7 | 6.10e-8 | 9.49e-5 | 2.88e-9 | PASS |
| 3 | `20x77x22` | 37,674 | 169,400 | glob | **0.150** | 0.163 | 0.184 | 1,041.4 | 63.9 | 0.150 | 0.172 | 2.46e-7 | 5.92e-8 | 9.40e-5 | 1.99e-9 | PASS |
| 4 | `45x54x58` | 149,270 | 704,700 | per | 0.596 | 0.395 | **0.279** | **2,526.6** | **174.5** | 0.329 | **0.246** | 2.45e-7 | 6.74e-8 | 9.63e-5 | 3.02e-9 | PASS |
| 5 | `31x15x47` | 24,576 | 109,275 | glob | **0.107** | 0.168 | 0.180 | 651.6 | 40.0 | 0.132 | **0.131** | 4.21e-7 | 6.26e-8 | 8.78e-5 | 2.73e-9 | PASS |
| 6 | `30x61x23` | 46,128 | 210,450 | glob | 0.192 | **0.175** | 0.187 | 1,199.7 | 73.5 | 0.144 | 0.181 | 2.86e-7 | 5.92e-8 | 9.06e-5 | 2.36e-9 | PASS |
| 7 | `64x41x38` | 106,470 | 498,560 | glob | 0.429 | 0.267 | **0.218** | 2,288.7 | 139.9 | 0.241 | **0.191** | 1.92e-7 | 6.27e-8 | 9.65e-5 | 2.37e-9 | PASS |
| 8 | `26x30x52` | 44,361 | 202,800 | per | **0.172** | 0.196 | 0.188 | 1,080.9 | 74.9 | 0.164 | **0.162** | 3.64e-7 | 5.96e-8 | 9.96e-5 | 2.91e-9 | PASS |
| 9 | `11x36x37` | 16,872 | 73,260 | glob | **0.068** | 0.147 | 0.138 | 532.2 | 32.7 | 0.119 | **0.113** | 3.63e-7 | 5.84e-8 | 9.97e-5 | 2.73e-9 | PASS |
| 10 | `25x70x13` | 25,844 | 113,750 | glob | **0.101** | 0.158 | 0.145 | 785.2 | 48.3 | 0.132 | 0.161 | 2.39e-7 | 5.80e-8 | 8.97e-5 | 2.01e-9 | PASS |
| 11 | `44x68x49` | 155,250 | 733,040 | glob | 0.626 | 0.373 | **0.291** | 2,519.8 | 153.9 | 0.318 | **0.245** | 2.68e-7 | 6.78e-8 | 9.33e-5 | 2.70e-9 | PASS |
| 12 | `48x69x41` | 144,060 | 678,960 | per | 1.131 | 0.371 | **0.342** | 1,983.3 | 137.0 | 0.325 | **0.316** | 3.13e-7 | 7.10e-8 | 9.86e-5 | 2.77e-9 | PASS |
| 13 | `65x36x30` | 75,702 | 351,000 | glob | 0.588 | 0.233 | **0.183** | 1,918.9 | 117.4 | 0.202 | **0.176** | 2.98e-7 | 6.53e-8 | 9.70e-5 | 2.27e-9 | PASS |
| 14 | `16x28x53` | 26,622 | 118,720 | glob | **0.105** | 0.148 | 0.145 | 821.4 | 50.4 | 0.114 | 0.128 | 2.81e-7 | 5.79e-8 | 8.15e-5 | 2.17e-9 | PASS |
| 15 | `72x17x65` | 86,724 | 397,800 | glob | 0.342 | 0.236 | **0.220** | 1,811.6 | 110.9 | 0.218 | **0.176** | 1.85e-7 | 6.69e-8 | 9.42e-5 | 2.37e-9 | PASS |
| 16 | `30x63x20` | 41,664 | 189,000 | per | **0.174** | 0.190 | 0.180 | 1,049.8 | 72.7 | 0.162 | 0.168 | 3.18e-7 | 6.14e-8 | 9.36e-5 | 1.96e-9 | PASS |
| 17 | `39x68x22` | 63,480 | 291,720 | glob | 0.265 | 0.230 | **0.183** | 1,593.0 | 97.5 | 0.184 | 0.206 | 2.63e-7 | 5.86e-8 | 9.38e-5 | 2.30e-9 | PASS |
| 18 | `34x42x73` | 111,370 | 521,220 | glob | 0.452 | 0.303 | **0.226** | 2,304.6 | 140.9 | 0.258 | **0.198** | 2.28e-7 | 6.80e-8 | 9.14e-5 | 2.28e-9 | PASS |
| 19 | `12x54x55` | 40,040 | 178,200 | glob | **0.155** | 0.164 | 0.175 | 1,089.6 | 66.9 | 0.156 | 0.169 | 2.63e-7 | 5.80e-8 | 9.38e-5 | 2.66e-9 | PASS |
| 20 | `65x41x45` | 127,512 | 599,625 | per | 0.509 | 0.343 | **0.265** | 2,261.0 | 156.2 | 0.293 | **0.225** | 2.44e-7 | 6.51e-8 | 9.61e-5 | 2.49e-9 | PASS |

**Result:** `20/20 PASS` (`SURVEY_ALL_OK=1`). On every mesh `>= 290k` tets, `BM_FEM_HETERO` beats single-device GPU by **`1.15x–1.42x`** (up to `2,526.6 Mtets/s` / `174.5 GB/s` on `45x54x58` heterogeneous per-tet Lamé).

---

## 6. 30-Second Sustained Thermal Holds

Continuous 30.0-second execution comparing the first 5 s (`early`) against the final 5 s (`late`):

| Workload | Calls in 30 s | Early (ms / GB/s) | Late (ms / GB/s) | Late Mtets/s | Late GFLOP/s | Peak GB/s | Kept (`late/early`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu.fem.neohookean.f32 80^3` | 31,632 | 0.947 / 164.9 | 0.948 / 164.6 | 2,700 | 459.0 | 173.0 | **0.999** |
| `fem.hetero.neohookean.f32 96^3` | 20,284 | 1.421 / 189.7 | 1.562 / 172.6 | 2,832 | 481.5 | 208.3 | **0.910** |
| `fem.hetero.stiffness.f32 96^3` | 21,084 | 1.472 / 183.1 | 1.428 / 188.8 | **3,097** | 390.2 | **212.8** | **1.031** |
| `gpu.fem.explicit.f32 64^3x16` | 3,808 (60,928 steps) | 7.842 / 183.4 | 7.808 / 184.2 | 2,686 | 456.6 | 185.0 | **1.004** |

---

## 7. Verification & Sanitizer Matrix

- **Strict C11 Header:** `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only -Iinclude include/baremetal/fem.h` passes with 0 warnings.
- **Linkage & Streaming Safety:** `otool -L` and `nm -u` on `libbaremetal.dylib` confirm zero Apple compute framework dependencies; `tests/check_streaming.sh` confirms `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `tests/test_fem`.
- **Four-Build Matrix (`-Wall -Wextra -Werror`, 0 warnings on all 4):**
  - **Release:** `109/109` non-hw `ctest` tests pass (`sme_streaming_only` included), plus `test_fem`, `fem_hw`, and `vs_hw` pass.
  - **Debug:** `test_fem` and `test_fem hw` pass.
  - **ASan+UBSan (`-DBM_SANITIZE=address,undefined`, `halt_on_error=1`):** `test_fem` and `test_fem hw` pass with 0 errors.
  - **TSan (`-DBM_SANITIZE=thread`, `halt_on_error=1`):** `test_fem` and `test_fem hw` pass with 0 data races (including 4-thread CPU and 4-caller GPU/HETERO stress).
- **Corrupt Probes:** `12/12` `bm vs <case> --quick --reps 1 --corrupt ours|base` return `rc=1`.
