# Computational Condensed Matter Physics Engine (`condmat`)

`condmat` provides six self-contained computational condensed matter and quantum solid-state physics solvers across 10-core normal-mode ARM64 NEON CPU (`src/cpu_condmat.c`), 20-core runtime-compiled Metal GPU (`src/gpu_condmat.m`, `MTLMathModeSafe`), and zero-copy unified-memory `BM_CONDMAT_HETERO` for Apple Silicon. `libbaremetal.dylib` links zero Apple compute frameworks (`Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, and `CoreML` are completely absent).

## Architecture

- **CPU path (`src/cpu_condmat.c`):** Pure C11 with normal-mode ARM64 NEON FP64 (`vfmaq_f64` / `vfmsq_f64`) vectorization and zero SME/SVE instructions. Hermitian and real-symmetric eigensolvers use stride-1 transposed eigenvector layouts (`qt[state * m + row]`), lower-triangle fused AXPY+dot tridiagonalization, and 4-way unrolled Givens implicit QL (`tql2`). Complex LU inversion solves all $W$ right-hand-side columns simultaneously row-by-row with one complex division per pivot row. Work dispatches across the shared persistent P-core thread pool (`bm_sme_pool_run`) with a lock-protected thread-local scratch arena (`cm_scratch_alloc`) to keep pthread stacks well below the 512 KiB macOS limit.
- **GPU path (`src/gpu_condmat.m`):** Runtime-compiled MSL 3.0 compute shaders under `MTLMathModeSafe`. Small dense matrix batches ($M \le 32$, $W \le 16$) execute inside sub-simdgroups (`sg8` / `sg16` / `sg32`) and 64-thread threadgroups (`tg64`) directly in on-chip threadgroup SRAM with bank-conflict-free odd strides (`M + 1`). Every Metal kernel guards early exit uniformly (`simd_broadcast` for single-simdgroup kernels, `tid == 0` into `threadgroup uint tg_skip` + `threadgroup_barrier` for multi-simdgroup kernels) and pools scratch buffers with per-slot `MTLSharedEvent` synchronization (zero `addCompletedHandler`).
- **Whole-machine `BM_CONDMAT_HETERO`:** Partitions independent batched sweeps ($\mathbf{k}$-meshes, Chern phase sweeps, NEGF energy grids, phonon $\mathbf{q}$-meshes, and BdG $(T, U, \mu, B_z)$ phase diagrams) across GPU `[0, split)` and CPU `[split, B)` strictly on **128-byte cache-line-disjoint output boundaries** across all active output buffers simultaneously, falling back cleanly when no aligned split exists. Shape-keyed warm-clock EMA calibration tracks independent GPU/CPU rates, probes solo GPU/CPU paths with hysteresis and rate-gating (`cpu_rate >= 0.35 * gpu_rate`), recalibrates every 64 calls, and honors explicit `bm_gpu_condmat_set_split` overrides under `ctx->cal_lock`.
- **Composable single-CB `_encode` APIs:** All six pillars provide `bm_gpu_condmat_*_f32_encode` accepting an external `MTLCommandBuffer`, arbitrary 4-byte-aligned sub-buffer offsets (`bm_condmat_buf{buf, off}`), and an optional 48-byte `summary` device buffer.
- **Numerical & IEEE-754 parity:** Positive physical parameters and derived products enforce `v >= FLT_MIN` (`1.17549435e-38f`) and `isfinite(a * b)` identically on CPU and GPU, closing Apple G16 FP32 subnormal flush-to-zero divergence. Divisions use direct `/ x` rather than reciprocal products, complex norms rescale by max component before squaring, and error precedence is strictly `BM_ERR_NONFINITE > BM_ERR_RANGE`.

## Six Physics Pillars & Analytical Verification

### 1. Batched Tight-Binding Bloch Bands & Hellmann-Feynman Velocities
- **APIs:** `bm_{cpu,gpu}_condmat_bands_f32`, `bm_gpu_condmat_bands_f32_encode`
- **Formulation:** Assembles $H(\mathbf{k}) = \sum_{\mathbf{R}} e^{i\mathbf{k}\cdot\mathbf{R}} H(\mathbf{R})$ (enforcing exact Hermiticity $\frac{1}{2}(H + H^\dagger)$) and $\nabla_{\mathbf{k}} H(\mathbf{k}) = \sum_{\mathbf{R}} i \mathbf{R} e^{i\mathbf{k}\cdot\mathbf{R}} H(\mathbf{R})$ for $M \le 32$ orbitals, diagonalizes sorted eigenvalues $E_n(\mathbf{k})$ and canonical-phase eigenstates $|u_{n\mathbf{k}}\rangle$, and evaluates Hellmann-Feynman group velocities $\mathbf{v}_n(\mathbf{k}) = \operatorname{Re}\langle u_{n\mathbf{k}} | \nabla_{\mathbf{k}} H(\mathbf{k}) | u_{n\mathbf{k}} \rangle$.
- **Verified identities (`tests/test_condmat.m`):** Exact honeycomb graphene Dirac dispersion $E_\pm(\mathbf{k}) = \pm t\sqrt{3 + 2\cos(\mathbf{k}\cdot\mathbf{a}_1) + 2\cos(\mathbf{k}\cdot\mathbf{a}_2) + 2\cos(\mathbf{k}\cdot(\mathbf{a}_1-\mathbf{a}_2))}$ and Dirac cone velocity $|v_F| = \frac{\sqrt{3}}{2}at$ (`< 1e-5`), exact 3D simple-cubic dispersion, Hermitian orthonormality $U^\dagger U = I$ (`< 1e-5`), Hellmann-Feynman vs centered finite-difference velocity parity (`< 1e-4`), and CPU/GPU/HETERO/AUTO parity.

### 2. Batched Fukui-Hatsugai-Suzuki Berry Curvature, Wilson Loops & Quantized Chern Numbers
- **APIs:** `bm_{cpu,gpu}_condmat_chern_f32`, `bm_gpu_condmat_chern_f32_encode`
- **Formulation:** Diagonalizes batched 2D Brillouin-zone tori $N_x \times N_y$ ($M \le 16$, with a fast closed-form analytical 2-band kernel `k_chern_diag_m2` plus `sg8`/`sg16` multi-band kernels), computes normalized $U(N_{\text{occ}})$ link determinants $U_\mu(\mathbf{k}) = \det\langle u(\mathbf{k}) | u(\mathbf{k}+\hat{\mu})\rangle / |\det|$, discrete plaquette Berry flux $F_{xy}(\mathbf{k}) = \operatorname{Im}\ln(U_x(\mathbf{k}) U_y(\mathbf{k}+\hat{x}) U_x^*(\mathbf{k}+\hat{y}) U_y^*(\mathbf{k})) \in (-\pi, \pi]$, Wilson-loop Zak phases $\theta(k_y) = \operatorname{Im}\ln\prod_{k_x} U_x(\mathbf{k})$, and quantized Chern numbers $C = \frac{1}{2\pi}\sum_{\mathbf{k}} F_{xy}(\mathbf{k})$.
- **Verified identities:** Qi-Wu-Zhang (`QWZ`) topological phase diagram ($C = +1$ for $0 < m < 2$, $C = -1$ for $-2 < m < 0$, $C = 0$ for $|m| > 2$ to `< 1e-6`), Haldane honeycomb phase boundary $|M/t_2| = 3\sqrt{3}|\sin\phi|$, exact gauge invariance under random $U(1)$ state phase rotations (`< 1e-6`), and total-band sum rule $\sum_n C_n = 0$.

### 3. Single-CB Kernel Polynomial Method (KPM) Chebyshev DOS & Kubo Conductivity
- **APIs:** `bm_{cpu,gpu}_condmat_kpm_f32`, `bm_gpu_condmat_kpm_f32_encode`
- **Formulation:** Generates deterministic Philox-4x32 Rademacher random vectors $|v_r\rangle$ (`CPU == GPU` for any `seed`), executes the double-step Chebyshev recurrence $|t_{n+1}\rangle = 2\tilde{H}|t_n\rangle - |t_{n-1}\rangle$ (`k_kpm_step4` float4-vectorized when `n_rand_vecs % 4 == 0`, scalar `k_kpm_step` otherwise) inside a single `MTLCommandBuffer` using compensated `df2` dot-product reductions and exact double-angle moments $\mu_{2n} = 2\langle t_n | t_n \rangle - \mu_0$, $\mu_{2n+1} = 2\langle t_{n+1} | t_n \rangle - \mu_1$, and reconstructs Jackson- or Lorentz-damped DOS $\rho(E)$ and Kubo conductivity $\sigma(E)$ via Clenshaw recurrence.
- **Verified identities:** Exact 1D tight-binding Van Hove DOS $\rho(E) = (\pi\sqrt{4t^2 - E^2})^{-1}$, exact 2D square-lattice complete elliptic integral DOS, total spectral normalization $\int \rho(E)\,dE = 1$ (`< 1e-3`), finite disordered-lattice exact-diagonalization (`ED`) parity, and deterministic CPU/GPU seed reproducibility.

### 4. Batched Landauer-Büttiker NEGF & Sancho-Rubio Quantum Ballistic Transport
- **APIs:** `bm_{cpu,gpu}_condmat_negf_f32`, `bm_gpu_condmat_negf_f32_encode`
- **Formulation:** Evaluates lead surface Green's functions $g_{L,R}^r(E)$ via quadratically convergent Sancho-Rubio decimation, self-energies $\Sigma_{L,R}^r = V_{L,R} g_{L,R}^r V_{L,R}^\dagger$, broadening $\Gamma_{L,R} = i(\Sigma_{L,R}^r - \Sigma_{L,R}^a)$, forward/backward recursive Green's function (RGF) sweeps over block-tridiagonal $L$-layer devices with per-energy/layer/channel disorder, Landauer transmission $T(E) = \operatorname{Re}\operatorname{Tr}[\Gamma_R G_{N-1,0}^r \Gamma_L G_{N-1,0}^a]$, layer LDOS $-\frac{1}{\pi}\operatorname{Im}\operatorname{Tr} G_{l,l}^r$, and Fisher-Lee reflection $R(E)$. On GPU, a 3-stage hybrid pipeline runs high-occupancy 3-matrix FP32 Sancho-Rubio with up to 8 FP32 damped-Dyson polish steps (`k_negf_sr_sg{8,16}`), escalates only the ~6% of near-Van-Hove energies whose retarded Dyson residual exceeds `fb_thr` to a 48-bit `df2` (`frexp`/`ldexp`-scaled) + warm-start damped-Dyson fallback (`k_negf_fb_sg{8,16}`, zero-cost early return when unflagged), and runs a 2-matrix (`8.7 KiB/TG`) RGF kernel (`k_negf_rgf_sg{8,16}`).
- **Verified identities:** Quantized ballistic conductance plateaus $T(E) = N_{\text{open}}(E) \in \{0, 1, \dots, W\}$ (`< 1e-5`), double-barrier Breit-Wigner unity resonance $T(0) = 1.00000$ (`< 1e-5`), exact current conservation $T(E) + R(E) = N_{\text{ch}}$ and $0 \le T \le N_{\text{ch}}$, and Onsager reciprocity $T_{LR}(E) = T_{RL}(E)$ (`< 1e-6`).

### 5. Batched Harmonic Phonon Dynamics & Bose-Einstein Thermodynamics
- **APIs:** `bm_{cpu,gpu}_condmat_phonon_f32`, `bm_gpu_condmat_phonon_f32_encode`
- **Formulation:** Builds the static $\mathbf{q} = \mathbf{0}$ force-constant sum with optional acoustic sum-rule (ASR) projection, assembles mass-weighted dynamical matrices $D(\mathbf{q}) = M^{-1/2}(\Phi_{\mathbf{q}=\mathbf{0}} + \sum_{\mathbf{R}} \Phi(\mathbf{R})(-2\sin^2(\frac{\mathbf{q}\cdot\mathbf{R}}{2}) + i\sin(\mathbf{q}\cdot\mathbf{R}))) M^{-1/2}$ to preserve $\Gamma$-point acoustic precision in FP32, diagonalizes signed frequencies $\omega_\nu(\mathbf{q})$ (with dedicated eigenvalue-only `_noq` Metal kernels that omit `Q` SRAM and run barrier-free tridiagonal QL when `pol_out == NULL`), and integrates Bose-Einstein free energy $F(T)$, entropy $S(T)$, heat capacity $C_V(T)$, and internal energy $U(T)$ using asymptotic Taylor/exponential branches for $x = \hbar\omega/(k_B T) < 10^{-2}$ and $x \ge 40$.
- **Verified identities:** Exact 1D diatomic chain acoustic & optical branches $\omega_\pm^2(q) = K(\frac{1}{M_1}+\frac{1}{M_2}) \pm K\sqrt{(\frac{1}{M_1}+\frac{1}{M_2})^2 - \frac{4\sin^2(qa/2)}{M_1 M_2}}$ (`< 1e-5`), exact Goldstone zero mode $\omega_{\text{ac}}(\mathbf{0}) = 0$ (`< 1e-6`), high-$T$ Dulong-Petit limit $C_V \to 3 N_{\text{atoms}} k_B$ (`< 1e-4`), low-$T$ Debye $T^3$ scaling, and $S = -\partial F / \partial T$.

### 6. Batched Self-Consistent Bogoliubov-de Gennes (BdG) Superconductivity
- **APIs:** `bm_{cpu,gpu}_condmat_bdg_f32`, `bm_gpu_condmat_bdg_f32_encode`
- **Formulation:** Solves batched $2N \times 2N$ real-symmetric Nambu eigenproblems ($N \le 32$) with self-consistent Fermi-Dirac gap closure $\Delta_i = \frac{1}{2} U_i \sum_n u_{ni} v_{ni} \cdot \frac{1}{2}(\tanh\frac{E_n - B_z}{2 k_B T} + \tanh\frac{E_n + B_z}{2 k_B T})$ and difference-form Anderson Type-II DIIS acceleration (normal equations over $\Delta r_a = r_L - r_a$ with Tikhonov regularization `1e-5 * tr / md + 1e-16`, $\ell_1$ weight bound $\le 10$, and positivity saddle guard). Mid-SCF iterations skip eigenpair sorting and hoist thermal factors `th[n]` out of the site inner loop (`N`x fewer `tanh` calls), sorting once at completion when `evals_out` or `evecs_out` is requested.
- **Verified identities:** Universal weak-coupling BCS ratio $2\Delta_0 / (k_B T_c) = 3.528$ (`< 1e-2`), Nambu particle-hole symmetry $E_{-n} = -E_n$ (`< 1e-5`), normal-state transition $\Delta(T > T_c) = 0$ (`< 1e-6`), Bogoliubov coherence normalization $\sum_i (|u_{ni}|^2 + |v_{ni}|^2) = 1$ (`< 1e-5`), and strict fixed-point residual $\|\Delta^{(k+1)} - \Delta^{(k)}\|_\infty \le \text{tol}$.

## M4 Pro Benchmark Results (`Mac16,7`, 24 GiB, macOS 27.2)

### Hold 1: Head-to-Head `bm vs --cold --reps 3` (All 6 Cases, 24 Default Sizes)

Every Apple baseline in `tools/bm/vs_condmat.m` is 100% independent of `libbaremetal` (`Accelerate` `$NEWLAPACK` `cheevd_` / `cgesv_` / `ssyevd_`, `vDSP`, Apple `MPSGraph` across `exL1/exL0/L1/L0 + .ev`, and zero-malloc 10-core GCD). `ratio = base_ns / ours_ns` (> 1 means `baremetal` is faster). All 24 default sizes (48/48 hot + cold) pass verification, and all `12/12` `--corrupt base/ours` checks fail with `rc = 1`.

| Case | Size | Fastest Passing Base | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Base (ms) | Cold Ours (ms) | Cold Ratio | Ours Accuracy vs Ref |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `condmat.hetero.bands.f32` | `4096x8` | `gcd.10c` | 2.202 | 1.100 | **2.00x** | 2.505 | 0.779 | **3.22x** | `max_E=3.10e-6`, `rel_v=4.41e-7` |
| `condmat.hetero.bands.f32` | `8192x8` | `gcd.10c` | 4.431 | 0.945 | **4.69x** | 4.376 | 1.372 | **3.19x** | `max_E=4.77e-6`, `rel_v=4.41e-7` |
| `condmat.hetero.bands.f32` | `4096x16` | `gcd.10c` | 11.156 | 3.441 | **3.24x** | 11.354 | 3.476 | **3.27x** | `max_E=3.10e-6`, `rel_v=6.58e-7` |
| `condmat.hetero.bands.f32` | `8192x16` | `gcd.10c` | 21.958 | 5.822 | **3.77x** | 27.928 | 7.181 | **3.89x** | `max_E=3.34e-6`, `rel_v=6.17e-7` |
| `condmat.hetero.chern.f32` | `64x32` | `gcd.10c` | 6.389 | 1.332 | **4.80x** | 7.101 | 3.769 | **1.88x** | `max_C=1.19e-7`, `rel_F=1.13e-6` |
| `condmat.hetero.chern.f32` | `128x32` | `gcd.10c` | 12.724 | 2.540 | **5.01x** | 11.403 | 3.691 | **3.09x** | `max_C=1.19e-7`, `rel_F=1.54e-6` |
| `condmat.hetero.chern.f32` | `64x64` | `gcd.10c` | 23.818 | 4.951 | **4.81x** | 23.247 | 4.907 | **4.74x** | `max_C=1.19e-7`, `rel_F=3.65e-6` |
| `condmat.hetero.chern.f32` | `128x64` | `gcd.10c` | 46.094 | 9.722 | **4.74x** | 42.819 | 9.724 | **4.40x** | `max_C=3.58e-7`, `rel_F=4.74e-6` |
| `gpu.condmat.kpm.f32` | `16384x128x16` | `mpsg.l1.ev` / `exl1` | 5.095 | 0.924 | **5.51x** | 5.359 | 0.988 | **5.42x** | `max_mu=5.96e-8`, `rel_dos=1.52e-7` (`218.6 GB/s`) |
| `gpu.condmat.kpm.f32` | `32768x128x16` | `mpsg.l0.ev` / `l1.ev` | 8.377 | 1.386 | **6.04x** | 8.374 | 1.403 | **5.97x** | `max_mu=9.17e-8`, `rel_dos=1.74e-7` (`291.6 GB/s`) |
| `gpu.condmat.kpm.f32` | `65536x128x16` | `mpsg.l0.ev` / `l1.ev` | 18.348 | 2.810 | **6.53x** | 18.637 | 2.777 | **6.71x** | `max_mu=6.54e-8`, `rel_dos=1.63e-7` (`287.6 GB/s`) |
| `gpu.condmat.kpm.f32` | `65536x256x16` | `mpsg.exl0` / `exl1` | 37.758 | 5.432 | **6.95x** | 36.606 | 5.398 | **6.78x** | `max_mu=6.54e-8`, `rel_dos=1.93e-7` (`297.0 GB/s`, `1.30x` of 229 GB/s) |
| `condmat.hetero.negf.f32` | `1024x8x16` | `gcd.10c` | 13.796 | 4.675 | **2.95x** | 13.874 | 4.717 | **2.94x** | `rel_T=2.75e-6`, `rel_LDOS=1.69e-5` |
| `condmat.hetero.negf.f32` | `2048x8x16` | `gcd.10c` | 25.590 | 6.343 | **4.03x** | 23.378 | 7.268 | **3.22x** | `rel_T=2.63e-6`, `rel_LDOS=2.49e-5` |
| `condmat.hetero.negf.f32` | `1024x16x16` | `gcd.10c` | 66.947 | 20.536 | **3.26x** | 67.563 | 19.920 | **3.39x** | `rel_T=1.85e-6`, `rel_LDOS=1.61e-5` |
| `condmat.hetero.negf.f32` | `2048x16x16` | `gcd.10c` | 184.250 | 39.627 | **4.65x** | 169.051 | 42.731 | **3.96x** | `rel_T=2.50e-6`, `rel_LDOS=1.81e-5` |
| `condmat.hetero.phonon.f32` | `4096x12` | `gcd.10c` | 2.367 | 0.922 | **2.57x** | 2.277 | 1.074 | **2.12x** | `max_w=5.87e-6`, `rel_th=1.28e-7` |
| `condmat.hetero.phonon.f32` | `8192x12` | `gcd.10c` | 4.553 | 1.816 | **2.51x** | 4.812 | 1.543 | **3.12x** | `max_w=5.87e-6`, `rel_th=6.00e-8` |
| `condmat.hetero.phonon.f32` | `4096x24` | `lapack.10c` | 9.707 | 4.465 | **2.17x** | 9.264 | 5.010 | **1.85x** | `max_w=1.00e-5`, `rel_th=5.46e-8` |
| `condmat.hetero.phonon.f32` | `8192x24` | `lapack.10c` | 17.684 | 8.649 | **2.04x** | 17.545 | 9.050 | **1.94x** | `max_w=1.01e-5`, `rel_th=5.46e-8` |
| `condmat.hetero.bdg.f32` | `256x16x32` | `gcd.10c` | 16.984 | 6.398 | **2.65x** | 17.504 | 6.373 | **2.75x** | `max_D=6.64e-5`, `max_E=7.64e-5` |
| `condmat.hetero.bdg.f32` | `512x16x32` | `lapack.10c` | 30.166 | 10.195 | **2.96x** | 26.953 | 10.981 | **2.45x** | `max_D=6.64e-5`, `max_E=7.64e-5` |
| `condmat.hetero.bdg.f32` | `256x32x24` | `lapack.10c` | 60.225 | 30.608 | **1.97x** | 62.783 | 30.835 | **2.04x** | `max_D=6.55e-5`, `max_E=7.50e-5` |
| `condmat.hetero.bdg.f32` | `512x32x24` | `lapack.10c` | 122.743 | 55.500 | **2.21x** | 121.269 | 52.427 | **2.31x** | `max_D=6.55e-5`, `max_E=7.50e-5` |

### 20-Shape Non-Default Prime/Odd Survey (`seed=191`, `--reps 2`)

All 20 prime/odd shapes passed verification (`20/20 pass`):

| Case | Shape | Base | Base (ms) | Ours (ms) | Ratio | Check |
|---|---:|---|---:|---:|---:|---|
| `bands` | `1531x5` | `gcd.10c` | 0.380 | 0.452 | 0.84x | pass |
| `bands` | `2777x11` | `gcd.10c` | 3.151 | 1.277 | **2.47x** | pass |
| `bands` | `3331x19` | `gcd.10c` | 14.380 | 16.775 | 0.86x | pass |
| `bands` | `5003x27` | `gcd.10c` | 47.642 | 22.632 | **2.11x** | pass |
| `chern` | `37x29` | `gcd.10c` | 3.656 | 0.601 | **6.08x** | pass |
| `chern` | `53x41` | `gcd.10c` | 8.422 | 1.779 | **4.74x** | pass |
| `chern` | `79x53` | `gcd.10c` | 18.076 | 4.166 | **4.34x** | pass |
| `kpm` | `12289x96x7` | `mpsg.exl0` | 4.036 | 0.920 | **4.39x** | pass |
| `kpm` | `24593x160x13` | `mpsg.l0.ev` | 7.601 | 1.962 | **3.87x** | pass |
| `kpm` | `49157x192x15` | `mpsg.exl1` | 17.269 | 4.517 | **3.82x** | pass |
| `negf` | `509x5x11` | `gcd.10c` | 1.630 | 1.291 | **1.26x** | pass |
| `negf` | `769x11x13` | `gcd.10c` | 21.337 | 7.937 | **2.69x** | pass |
| `negf` | `1277x13x19` | `gcd.10c` | 63.026 | 20.266 | **3.11x** | pass |
| `phonon` | `1543x9` | `gcd.10c` | 0.558 | 0.491 | **1.14x** | pass |
| `phonon` | `2557x15` | `gcd.10c` | 2.195 | 1.032 | **2.13x** | pass |
| `phonon` | `3571x21` | `lapack.10c` | 6.182 | 4.251 | **1.45x** | pass |
| `phonon` | `5113x27` | `lapack.10c` | 14.339 | 9.366 | **1.53x** | pass |
| `bdg` | `131x11x24` | `gcd.10c` | 4.001 | 3.998 | **1.00x** | pass |
| `bdg` | `197x19x20` | `gcd.10c` | 26.429 | 12.758 | **2.07x** | pass |
| `bdg` | `307x27x20` | `lapack.10c` | 51.423 | 27.609 | **1.86x** | pass |

### Sustained Thermal Holds (`6 x 30s`, `info == NULL`)

Total sustained calls: **79,968** across 180 seconds with **0 errors**.

| Engine | Shape | Duration (s) | Calls | Rate (calls/s) | First-5s (ms) | Last-5s (ms) | Drift | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bands` (`HETERO`) | `8192x16` | 30.00 | 5,657 | 188.56 | 6.142 | 5.248 | -14.56% | 0 |
| `chern` (`HETERO`) | `128x64` (`M=2` QWZ) | 30.00 | 62,885 | 2,096.15 | 0.429 | 0.490 | +14.43% | 0 |
| `kpm` (`GPU`) | `65536x256x16` | 30.00 | 5,839 | 194.60 | 5.137 | 5.140 | +0.05% | 0 |
| `negf` (`HETERO`) | `2048x16x16` | 30.04 | 827 | 27.53 | 35.941 | 36.317 | +1.05% | 0 |
| `phonon` (`HETERO`) | `8192x24` | 30.01 | 4,307 | 143.54 | 6.793 | 6.671 | -1.79% | 0 |
| `bdg` (`HETERO`) | `512x32x24` | 30.01 | 453 | 15.09 | 63.350 | 64.652 | +2.06% | 0 |

## Scope & Caveats

- **Small or prime `M > 16` band-structure shapes:** For sub-millisecond meshes (`1531x5`) Metal command-buffer dispatch overhead exceeds 10-core CPU compute time (`0.84x`), and for small prime `M = 19` (`3331x19`) crossing into the 32-thread `k_bands_sg32` kernel leaves 13/32 SIMD threads idle while odd stride limits 128B cache-line split granularity (`0.86x` before recovering to `2.11x` at `5003x27`). Callers targeting very small meshes should prefer `BM_CONDMAT_AUTO` or `BM_CONDMAT_CPU`.
- **NEGF FP32 `cgesv_` baseline:** Pure single-precision `cgesv_` Sancho-Rubio decimation loses retarded-branch digits near subband Van Hove singularities at $\eta = 10^{-3}$ (reported as `lapack.10c=inf`), so NEGF benchmarks compare against the passing FP64 10-core GCD baseline (`gcd.10c`). Our Metal solver preserves `< 2.5e-5` LDOS and `< 3e-6` transmission parity via its hybrid FP32+Dyson-polish / 48-bit `df2` fallback pipeline.
- **Matrix-size caps:** Public parameter checks bound `bands` and `phonon` to $M \le 32$, `chern` and `negf` to $M, W \le 16$, `bdg` to $N_{\text{sites}} \le 32$ ($2N \le 64$ Nambu dimension), and `kpm` to $M_{\text{mom}} \le 1024$ and $R \le 64$ random vectors.
