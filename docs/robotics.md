# Whole-Machine Baremetal Articulated Rigid-Body Dynamics, Contact LCP Physics & Trajectory Optimization (`robotics`)

Whole-machine baremetal articulated rigid-body dynamics (FK/Jacobian, RNEA, CRBA, ABA), multi-step contact friction-cone LCP physics rollout, and batched nonlinear box-constrained trajectory optimization (iLQR) engine for Apple Silicon (`Mac16,7` / Apple M4 Pro: 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory, `229 GB/s` CPU / `247 GB/s` GPU streaming references, macOS 27.2 `26B123`).

The shared library (`libbaremetal.dylib`) is 100% free of Apple compute frameworks (`Accelerate`, `MPS`, `MPSGraph`, `BNNS`, `vDSP`, `vForce`, `BLAS`, `LAPACK`), compiles its Metal shader library at runtime under strict `MTLMathModeSafe`, executes pure normal-mode ARM64 NEON on the CPU (`0` SVE outside streaming mode), exposes zero-wait composable single-command-buffer `_encode` entry points backed by a callback-free `MTLSharedEvent` scratch pool, and verifies 100% of output elements against pure-`double` references.

---

## 1. Public C11 API & Five-Pillar Engine Architecture

Header: `include/baremetal/robotics.h` (included from `include/baremetal/baremetal.h`; compiles cleanly as standalone strict C11 via `clang -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only -Iinclude -x c include/baremetal/robotics.h` with zero Objective-C or Metal header dependencies).

### Five Pillars & Contracts

| Pillar | Operations & Mathematical Formulation | Supported Topologies & Contracts |
|---|---|---|
| **1. Kinematics & Jacobian** | Batched Forward Kinematics (world link positions `pos[B, L, 3]`, world orientations `rot[B, L, 9]`, optional body spatial velocities `vel[B, L, 6]`) and world-frame `6 x N_dof` end-effector geometric Jacobian `jac[B, 6, N_dof]` at `(ee_link, ee_offset)` | General kinematic trees up to `64` links / `64` DOFs: `REVOLUTE_{X,Y,Z}`, `PRISMATIC_{X,Y,Z}`, `FIXED`, and `6`-DOF `FREE` floating base (`so(3)` exponential/logarithmic maps on `SE(3)`) |
| **2. Inverse Dynamics (RNEA)** | Batched `O(N)` Featherstone Recursive Newton-Euler Algorithm: `tau = M(q) qdd + C(q, qd) qd + g(q) + damp * qd - J_ext^T f_ext` | General branching trees (humanoids, quadrupeds, manipulators, chains); optional body-frame external wrenches `f_ext[B, L, 6]`; `BM_ROBOTICS_CPU`, `GPU`, `AUTO`, `HETERO`, `_encode` |
| **3. Mass Matrix & Forward Dynamics (CRBA / ABA)** | Batched `O(N^2)` Composite Rigid-Body Algorithm assembling symmetric positive-definite `M(q) + diag(armature)` (`[B, N_dof, N_dof]`), and `O(N)` Featherstone Articulated-Body Algorithm solving `qdd = M(q)^{-1} (tau - C(q,qd)qd - g(q) - damp*qd + J_ext^T f_ext)` including `6x6` Cholesky root solves for floating bases | Strict validation of positive masses, triangle-inequality SPD inertia tensors, non-negative armature/damping, and finite state bounds; analytical identities `RNEA(ABA(tau)) == tau` and `M * ABA + RNEA(0) == tau` |
| **4. Multi-Step Contact LCP Physics** | Batched `n_steps` semi-implicit Euler rollout with sphere-vs-plane and bilinear-interpolated heightfield collision detection, exact `SO(3)` exponential pose integration for floating bases, Delassus operator `W = J_c M^{-1} J_c^T + cfm * I` via single in-place Cholesky factorization `M = L L^T` (`Y = L^{-1} J_c^T`, `W = Y^T Y + cfm * I`), and Projected Gauss-Seidel (PGS) Signorini + isotropic 3D Coulomb friction-cone solver (`lambda_n >= 0`, `||lambda_t||_2 <= mu * lambda_n`) with Baumgarte ERP and velocity restitution | Up to `16` contact spheres (`<= 8` fast path, `> 8` general fallback), arbitrary `n_steps`, optional impulse `lam_out[B, S, 3]` and active-count `active_out[B]` outputs, exact in-place `(q_out == q_in, qd_out == qd_in)` support |
| **5. Batched Trajectory Optimization (iLQR)** | Batched finite-horizon (`T` steps, `n_x <= 32`, `n_u <= 16`) linear and nonlinear (`x_{t+1} = A x_t + B u_t + d + g_nl sin(x_p) + c_nl tanh(x_t)`) iterative LQR with backward Riccati recursion, active-set projected box constraints (`u_min <= u <= u_max`), Levenberg-Marquardt regularization (`reg_init`, `reg_min`, `reg_max`), Joseph-form covariance update, and 6-level Armijo backtracking line search | Per-trajectory `A, B, d, x0, x_ref, u_init`; shared diagonal stage/terminal costs `q_diag, r_diag, qf_diag` and control bounds `u_min, u_max`; exact in-place `u_out == u_init` support |

### Execution Modes, Safety, & Memory Hygiene

- **Execution modes:** `BM_ROBOTICS_AUTO`, `BM_ROBOTICS_GPU`, `BM_ROBOTICS_CPU`, `BM_ROBOTICS_HETERO`, plus zero-wait composable single-command-buffer `bm_gpu_robotics_*_encode` APIs supporting 4-byte-aligned byte offsets (`off = 4u`, `16u`, ...).
- **Private buffer matrix:** `MTLStorageModePrivate` buffers are strictly rejected (`BM_ERR_ARG`) on every active slot under `BM_ROBOTICS_CPU` and `BM_ROBOTICS_HETERO`, and supported natively (including minimal `B = 1` with no CPU shortcut) under `BM_ROBOTICS_GPU`, `BM_ROBOTICS_AUTO` (routes automatically to GPU), and all `_encode` APIs.
- **Full overlap & error discipline:** Every entry point checks full `M x M` output-output and `M x N` output-input aliasing (allowing only documented exact in-place slots), validates `pso.maxTotalThreadsPerThreadgroup` (`BM_ERR_UNSUPPORTED`), pre-allocates all host/GPU scratch before creating or encoding any `MTLCommandBuffer`, and distinguishes non-finite inputs/outputs (`summary_out[3] == 1.0f` -> `BM_ERR_NONFINITE`) from range/conditioning/Cholesky failures (`summary_out[3] == 2.0f` -> `BM_ERR_RANGE`).
- **Callback-free `MTLSharedEvent` scratch pool:** Composable `_encode` APIs borrow per-slot scratch containers synchronized via `encodeSignalEvent:` (`0` completion handlers, `0` TSan data races), recycled only once `doneEvent.signaledValue >= doneSig`.

---

## 2. Apple Silicon Kernel Engineering & Performance Architecture

### 10-Core Normal-Mode ARM64 NEON CPU Engine (`src/cpu_robotics.c`)
- **Pure normal-mode ARM64 NEON (`<arm_neon.h>`):** Verified by `tests/check_streaming.sh` to execute `0` SVE instructions outside streaming mode across `libbaremetal.dylib`, `bm`, and `tests/test_robotics`. Parallelized across all 10 P-cores via `bm_sme_pool_run` with lock-free per-worker partitioning.
- **4-wide batched dynamics microkernels (`rnea_4x_neon`, `aba_4x_neon`):** Processes 4 articulated robots simultaneously in 128-bit `float32x4_t` SIMD registers with `< 1 ULP` Cody-Waite degree-9/8 vectorized `neon_sincos4`, pre-flagged identity parent-rotation fast paths (`rot_is_id[i]`), and exact scalar tail handling for `B % 4 != 0` or exceptional inputs.
- **Zero-malloc hot paths:** Pre-computed kinematic tree metadata (`rob_prep_model`) and stack-resident link workspaces eliminate dynamic allocation on every call.

### 20-Core Metal G16 GPU Engine (`src/gpu_robotics.m`, `MTLMathModeSafe`)
Every GPU kernel was shaped directly by M4 Pro G16 silicon profiling:

1. **Identity-rotation fast path & upper-triangle spatial transforms:** Link models pre-pack bitmasks `rot_id_lo` / `rot_id_hi` indicating identity `parent_rot`, skipping `3x3` matrix multiplies on standard joints. Spatial symmetric `6x6` inertia transforms (`xform_sym6_out`) compute only the 21 upper-triangular entries directly via `R I R^T` and skew-symmetric cross-product updates instead of dense `6x6` multiplications.
2. **Eliminating G16 private-stack spilling & power-of-2 cache-set aliasing (`AoSoA-32`):**
   - On Apple G16, dynamically indexed thread-local arrays exceeding register capacity spill to non-coalesced AoS stack memory (`2x–6x` slowdown), while naive batch-strided SoA (`idx * B + gid`) with power-of-2 `B` (`4096..32768`, i.e., `16–128 KiB` stride) maps consecutive link/matrix fields onto the exact same L1/L2 cache set.
   - **CRBA (`rob_crba_sg32_16_f32` / `rob_crba_sg32_f32`):** Keeps the entire composite-inertia tree inside `13.8 KiB` threadgroup SRAM (`4` robots/TG at `nl <= 16`, `2` robots/TG at `16 < nl <= 32`) with parallel depth-level sweeps and zero thread-local spilling, reaching **`52.7 GB/s`** at `16384x28`.
   - **RNEA (`rob_rnea_t1_32_f32`):** Compact 1-thread-per-robot path with cached `cos/sin` (`link_rel_pose_cs`) and single-encoder dispatch (`rob_zero_u32` + compute + `rob_finalize_summary_f32` in one `MTLComputeCommandEncoder`).
   - **ABA (`rob_aba_t1_32_f32`) & Contact Rollout (`rob_step_contact_t1_f32`):** Uses **AoSoA-32** device workspaces indexed as `ws_all + (gid >> 5) * per_env * 32 + field * 32 + (gid & 31)`. Every 32-thread simdgroup issues 100% coalesced 128-byte transactions while keeping consecutive fields `128 bytes` apart (zero cache-set conflict, active working set resident in M4 Pro's 24 MiB L2 cache with zero chunking).
   - **FK-first contact rollout:** Performs world FK and contact detection *before* dynamics; contact-free environments take the fast `O(N)` ABA branch without forming `M(q)`, Cholesky `L`, or Delassus `W`, while active-contact environments fuse `RNEA(0)` + `CRBA` + immediate Jacobian assembly + in-place Cholesky storing `1 / L_ii` on the diagonal (eliminating ~500 float divisions per environment per step).
3. **Hardware `simdgroup_float8x8` Riccati iLQR (`rob_ilqr_sgm16_f32`, `rob_ilqr_sgm24_f32`):**
   - Replaces scalar triple loops with Apple G16's native `simdgroup_float8x8` matrix instructions (`simdgroup_multiply_accumulate`, native `transpose_matrix = true` hardware loads, fused `mQK = mQuu * mKt + mQux`, precomputed `1 / L_ii` in Cholesky, and coalesced 32-thread `K_seq` staging).
   - **Dual register-budget specialization:** For `n_x <= 16` (`T8 = 2`), `mVxx[2][2]`, `mB`, `mBt`, `mQdiag`, `mQfdiag`, and `mRdiag` live permanently in hardware matrix registers (`4.8 KiB` TG SRAM, up to 12 concurrent TGs/core). For `16 < n_x <= 24` (`T8 = 3`), `STAGE_VXX = true` stages `Qxx` through a `2.3 KiB` `s_Vxx` TG tile (`10.6 KiB` total TG SRAM), dropping live register pressure from `~80` to `~32` float registers/thread and slashing `2048x24x8x40` runtime from **`224 ms -> 45.6 ms` (`4.9x` speedup)**!
   - **Barrier minimization:** Cuts backward Riccati synchronization from `11 -> 4` barriers/step and forward backtracking line search from `4 -> 2` barriers/step via 3-buffer pointer swapping (`px`, `pxn`, `s_dx`).

### Whole-Machine Unified-Memory Engine (`BM_ROBOTICS_HETERO`)
- **Strict 128-byte cache-line disjointness:** Output batch splits compute `cacheline_step = 128 / gcd(item_bytes & 127, 128)` across all active outputs so GPU writes `[0, g)` and 10-core NEON CPU writes `[g, B)` never touch a shared 128-byte cache line even under pinned `0.01` / `0.99` splits.
- **Turnaround-accurate adaptive calibration:** Measures true end-to-end GPU turnaround latency (`wall - gpu_ns` whenever GPU is the critical path) alongside steady-state `gpu_rate` and `cpu_rate` EMAs per shape key `(B, n_links, n_dof, aux)`, automatically shifting tiny latency-bound batches (`4096x12` RNEA) toward 10-core NEON CPU while splitting large batches (`32768x28` RNEA/ABA, `16384x28` CRBA) optimally across all 10 P-cores + 20 GPU cores simultaneously.

---

## 3. Analytical & Physical Invariant Verification (`tests/test_robotics.m`)

All invariants pass across Release, Debug, ASan+UBSan (`halt_on_error=1`), and TSan (`halt_on_error=1`, `0` data races):

| Verification Check | Scope & Conditions | Acceptance Bound | Status |
|---|---|---|---|
| Closed-Form Pendulum Inverse Dynamics | Exact `tau = m g L sin(q) + I qdd + damp * qd` across arbitrary `(q, qd, qdd)` | `rel_l2 < 1e-6` | Pass |
| End-Effector Geometric Jacobian vs Central FD | Single pendulum, 18-DOF quadruped, 28-DOF humanoid, 40-DOF serial chain (`h = 1e-6` pure `double`) | `rel_l2 < 1e-5` | Pass |
| Dynamics Closure `RNEA(q, qd, ABA(q, qd, tau)) == tau` | CPU (scalar + 4-wide NEON), GPU (`sg32`, `t1_32`, `t1`), HETERO (`0.01..0.99`), Private `B = 1 / 33` | `rel_l2 < 1e-5` | Pass |
| Mass-Matrix Identity `M(q) * ABA + RNEA(0) == tau` & SPD Check | Symmetry `\|M - M^T\| < 1e-6`, exact `double` Cholesky SPD factorization, pure-`double` parity | `rel_l2 < 1e-5` | Pass |
| Signorini Complementarity & Coulomb Friction Cone | Tilted plane (`theta = 0.12 rad`), `mu in {0.0, 0.3, 0.6, 0.8}`: `lambda_n >= 0`, `v_n >= -1e-3`, `\|lambda_n * v_n\| < 2e-3`, `\|\|lambda_t\|\| <= mu * lambda_n + 1e-4` | Exact per sphere | Pass |
| Zero-Gravity Free-Body Conservation | 100-step `SO(3)` exponential rollout (`dt = 1e-3`, zero torque/gravity): kinetic energy `\|dE/E\|`, world angular momentum `\|dL/L\|`, world linear momentum `\|dP/P\|` | `< 5e-4` | Pass |
| Finite-Horizon LQR Optimality & Pontryagin KKT | Exact `double` Riccati parity on `(x, u, cost)` and KKT gradient `\|\|grad_u J\|\| / (\|\|u\|\| + 1)` | `< 1e-5` | Pass |
| Nonlinear Box-Constrained iLQR Parity | CPU vs GPU across `nx=1,nu=1 (B=1)`, `sgm16 (12x4)`, `sgm24 (20x6)`, and `full (28x12)`; monotonic cost decrease & strict box feasibility | `rel_l2 < 1e-4` | Pass |
| GPU/CPU Full Kernel Parity & Partial-Simdgroup Tails | Prime/odd `B = 1, 7, 11, 15, 33, 97, 193, 129, 257, 513` across plane + heightfield + `10`-sphere `contact_gen` + `AoSoA-32` `contact_t1` | `rel_l2 < 1e-5..1e-4` | Pass |
| Single-CB 6-Encoder Chaining & `0xA5` Canaries | All 6 `_encode` ops chained in ONE `MTLCommandBuffer` (including `ABA -> RNEA`) at both `off = 4u` and `off = 16u`, verifying intact `0xA5` bytes at `off + documented_bytes` | `0` corrupt bytes | Pass |
| Distinct Error Status & Negative Matrix | `NaN` alongside finite -> `BM_ERR_NONFINITE`, extreme state / singular mass -> `BM_ERR_RANGE`, `MTLStorageModePrivate` rejected on every CPU/HETERO slot, unaligned `off = 2u` & overlaps rejected (`BM_ERR_ARG`) | `100%` exact status | Pass |
| Multi-Threaded Concurrency (TSan) | 4 concurrent pthreads invoking CPU APIs and shared `BM_ROBOTICS_HETERO` sync + `_encode` APIs | `0` data races | Pass |

---

## 4. Whole-Machine Shootout (`CPU` vs `GPU` vs `HETERO` on M4 Pro)

Measured on Apple M4 Pro (`Mac16,7`, 10 P-cores NEON CPU vs 20-core G16 GPU vs whole-machine adaptive `BM_ROBOTICS_HETERO`, median of 10 runs after warmup):

| Operation | Shape | 10c NEON CPU (`ms`) | 20c G16 GPU (`ms`) | Whole-Machine HETERO (`ms`) | GPU / CPU | HETERO / Best Single | HETERO Throughput | Adaptive `gpu_frac` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rnea.f32` | `16384x18` | `0.196` | `0.533` | `0.256` | `0.37x` | `0.77x` | `64.05 M-envs/s` | `0.22` |
| `rnea.f32` | `32768x28` | `0.672` | `0.861` | **`0.382`** | `0.78x` | **`1.76x`** | **`85.74 M-envs/s`** | `0.55` |
| `crba.f32` | `16384x18` | `0.858` | `0.419` | **`0.357`** | `2.05x` | **`1.17x`** | **`45.89 M-envs/s`** | `0.78` |
| `crba.f32` | `16384x28` | `1.752` | `0.828` | **`0.662`** | `2.12x` | **`1.25x`** | **`24.77 M-envs/s`** | `0.72` |
| `aba.f32` | `32768x18` | `0.853` | `1.274` | **`0.606`** | `0.67x` | **`1.41x`** | **`54.04 M-envs/s`** | `0.42` |
| `aba.f32` | `32768x28` | `1.454` | `2.310` | **`1.070`** | `0.63x` | **`1.36x`** | **`30.62 M-envs/s`** | `0.39` |
| `contact.f32` | `4096x12x20` | `8.138` | `2.994` | **`2.665`** | `2.72x` | **`1.12x`** | **`30.73 M env-steps/s`** | `0.70` |
| `contact.f32` | `16384x18x16` | `58.154` | `23.614` | **`20.403`** | `2.46x` | **`1.16x`** | **`12.85 M env-steps/s`** | `0.69` |
| `ilqr.f32` | `1024x16x6x50` | `82.931` | `27.682` | **`23.579`** | `3.00x` | **`1.17x`** | **`43.4 K traj/s`** | `0.75` |
| `ilqr.f32` | `2048x24x8x40` | `372.977` | `87.813` | **`73.067`** | `4.25x` | **`1.20x`** | **`28.0 K traj/s`** | `0.81` |

Every large workload (`rnea 32768x28`, `crba`, `aba`, `contact`, `ilqr`) runs **`1.12x–1.76x` faster in `BM_ROBOTICS_HETERO` than the faster of 10-core NEON CPU or 20-core G16 GPU alone**, peaking at **`85.74 M-envs/s`** on 28-DOF humanoid RNEA and **`54.04 M-envs/s`** on 18-DOF quadruped ABA.

---

## 5. Head-to-Head `bm vs` Benchmarks (All 6 Cases, 24 Default Shapes, Hot + Cold)

Executed on Apple M4 Pro (`Mac16,7`, macOS 27.2 `26B123`) via `./build/bm vs <case> --sweeps 2 --reps 10 --cold`. Every baseline candidate (`gcd.10c`, `accel.10c` / `accel.lapack.10c` using Apple `Accelerate $NEWLAPACK`/`cblas` AMX/SME2, `cpu.1t`, and Apple `MPSGraph` `L1/L0/exL1/exL0 + .ev`) uses zero-malloc pre-allocated scratch and passes 100%-element pure-`double` verification; `bm vs` automatically pits `ours` against the **fastest passing baseline** on every shape.

### 5.1 `robotics.hetero.rnea.f32` (Whole-Machine RNEA Inverse Dynamics)

| Shape (`B x N_dof`) | Fastest Base | Hot Base (`us`) | Hot Ours (`us`) | Hot Ratio | Cold Base (`us`) | Cold Ours (`us`) | Cold Ratio | Best `MPSGraph` (`us`) | Ours vs `MPSGraph` | Ours `M-envs/s` | Ours `GB/s` | Ours `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `4096x12` | `gcd.10c` | `156.0` | **`151.2`** | **`1.03x`** | `155.9` | **`68.7`** | **`2.27x`** | `4,576` | **`30.3x` (66.6x cold)** | `27.1` (`59.6` cold) | `5.2` (`11.5` cold) | `1.00e-7` | Pass |
| `16384x18` | `gcd.10c` | `705.9` | **`187.9`** | **`3.76x`** | `708.6` | **`179.4`** | **`3.95x`** | `11,650` | **`62.0x`** | **`87.2`** | `25.1` | `8.83e-8` | Pass |
| `32768x18` | `gcd.10c` | `1,389.4` | **`270.6`** | **`5.13x`** | `1,380.9` | **`258.2`** | **`5.35x`** | `20,640` | **`76.3x`** | **`121.1`** | `34.9` | `8.82e-8` | Pass |
| `32768x28` | `gcd.10c` | `2,461.0` | **`432.8`** | **`5.69x`** | `2,453.6` | **`400.8`** | **`6.12x`** | `36,670` | **`84.7x` (91.5x cold)** | **`75.7` (`81.8` cold)** | `33.9` (`36.6` cold) | `9.62e-8` | Pass |

### 5.2 `gpu.robotics.crba.f32` (GPU Composite Rigid-Body Mass Matrix `M(q)`)

| Shape (`B x N_dof`) | Fastest Base | Hot Base (`us`) | Hot Ours (`us`) | Hot Ratio | Cold Base (`us`) | Cold Ours (`us`) | Cold Ratio | Best `MPSGraph` (`us`) | Ours vs `MPSGraph` | Ours `M-envs/s` | Ours `GB/s` | Ours `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `2048x12` | `gcd.10c` | `87.5` | `171.4` | `0.51x` | `86.9` | `132.9` | `0.65x` | `1,928` | `11.3x` | `12.0` | `7.5` | `7.83e-8` | Pass |
| `8192x18` | `gcd.10c` | `392.0` | **`270.1`** | **`1.45x`** | `397.5` | **`280.0`** | **`1.42x`** | `8,343` | **`30.9x`** | **`30.3`** | **`41.5`** | `6.15e-8` | Pass |
| `16384x18` | `gcd.10c` | `756.5` | **`438.3`** | **`1.73x`** | `762.8` | **`449.0`** | **`1.70x`** | `15,150` | **`34.6x`** | **`37.4`** | **`51.1`** | `6.15e-8` | Pass |
| `16384x28` | `gcd.10c` | `1,519.3` | **`1,009.8`** | **`1.51x`** | `1,523.3` | **`1,014.2`** | **`1.50x`** | `32,400` | **`32.1x`** | **`16.2`** | **`52.7`** | `8.26e-8` | Pass |

*(At `2048x12`, total output is `1.18 MiB`, where CPU 10-core L2 execution at `87.5 us` sits below Metal command-buffer dispatch latency; at `>= 8192x18`, GPU CRBA wins cleanly at `1.45x–1.73x` over `gcd.10c` and `31x–35x` over `MPSGraph`.)*

### 5.3 `gpu.robotics.aba.f32` (GPU Articulated-Body Forward Dynamics)

| Shape (`B x N_dof`) | Fastest Base | Hot Base (`us`) | Hot Ours (`us`) | Hot Ratio | Cold Base (`us`) | Cold Ours (`us`) | Cold Ratio | `accel.lapack.10c` (`us`) | Best `MPSGraph` (`us`) | Ours vs `MPSGraph` | Ours `M-envs/s` | Ours `GB/s` | Ours `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `4096x12` | `gcd.10c` | `233.8` | `367.8` | `0.64x` | `247.7` | **`206.7`** | **`1.20x`** | `697.5` | `6,864` | **`18.7x` (`33.2x` cold)** | `11.1` (`19.8` cold) | `2.1` (`3.8` cold) | `9.65e-8` | Pass |
| `16384x18` | `gcd.10c` | `1,442.5` | **`644.4`** | **`2.24x`** | `1,441.7` | **`654.2`** | **`2.20x`** | `4,005` | `26,170` | **`40.6x`** | **`25.4`** | `7.3` | `1.01e-7` | Pass |
| `32768x18` | `gcd.10c` | `2,861.7` | **`1,269.0`** | **`2.26x`** | `2,873.0` | **`1,273.7`** | **`2.26x`** | `7,969` | `49,010` | **`38.6x`** | **`25.8`** | `7.4` | `1.01e-7` | Pass |
| `32768x28` | `gcd.10c` | `4,989.4` | **`2,311.1`** | **`2.16x`** | `4,981.2` | **`2,315.1`** | **`2.15x`** | `15,410` | `87,150` | **`37.7x`** | **`14.2`** | `6.4` | `1.27e-7` | Pass |

### 5.4 `robotics.hetero.aba.f32` (Whole-Machine Articulated-Body Forward Dynamics)

| Shape (`B x N_dof`) | Fastest Base | Hot Base (`us`) | Hot Ours (`us`) | Hot Ratio | Cold Base (`us`) | Cold Ours (`us`) | Cold Ratio | `accel.lapack.10c` (`us`) | Best `MPSGraph` (`us`) | Ours vs `MPSGraph` | Ours `M-envs/s` | Ours `GB/s` | Ours `rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `8192x18` | `gcd.10c` | `728.5` | **`422.8`** | **`1.72x`** | `734.6` | **`219.7`** | **`3.34x`** | `2,035` | `14,760` | **`34.9x` (`67.2x` cold)** | `19.4` (`37.3` cold) | `5.6` (`10.7` cold) | `1.04e-7` | Pass |
| `16384x18` | `gcd.10c` | `1,440.7` | **`298.4`** | **`4.83x`** | `1,437.8` | **`292.5`** | **`4.92x`** | `4,029` | `26,160` | **`87.7x`** | **`54.9`** | `15.8` | `1.04e-7` | Pass |
| `32768x18` | `gcd.10c` | `2,865.2` | **`596.1`** | **`4.81x`** | `2,868.4` | **`610.9`** | **`4.70x`** | `8,082` | `49,050` | **`82.3x`** | **`55.0`** | `15.8` | `1.04e-7` | Pass |
| `32768x28` | `gcd.10c` | `4,993.0` | **`1,149.8`** | **`4.34x`** | `4,985.0` | **`1,429.3`** | **`3.49x`** | `15,340` | `87,340` | **`76.0x`** | **`28.5`** | `12.8` | `1.25e-7` | Pass |

### 5.5 `gpu.robotics.contact_rollout.f32` (GPU Multi-Step Contact LCP Physics Rollout)

| Shape (`B x N_dof x Steps`) | Fastest Base | Hot Base (`ms`) | Hot Ours (`ms`) | Hot Ratio | Cold Base (`ms`) | Cold Ours (`ms`) | Cold Ratio | `cpu.1t` (`ms`) | Ours vs `cpu.1t` | Ours `M env-steps/s` | Ours `q / qd rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1024x12x20` | `gcd.10c` | `2.316` | `3.828` | `0.61x` | `2.324` | `3.876` | `0.60x` | `21.66` | `5.7x` | `5.35` | `2.98e-5 / 2.07e-5` | Pass |
| `4096x12x20` | `gcd.10c` | `9.157` | **`6.419`** | **`1.43x`** | `9.152` | **`6.529`** | **`1.40x`** | `86.62` | **`13.5x`** | **`12.76`** | `3.58e-5 / 1.45e-4` | Pass |
| `8192x18x16` | `accel.10c` | `25.219` | **`18.394`** | **`1.37x`** | `25.217` | **`18.313`** | **`1.38x`** | `278.2` | **`15.1x`** | **`7.13`** | `1.03e-6 / 1.31e-6` | Pass |
| `16384x18x16` | `accel.10c` | `50.235` | **`33.970`** | **`1.48x`** | `50.460` | **`33.849`** | **`1.49x`** | `556.6` | **`16.4x`** | **`7.72`** | `1.04e-6 / 1.31e-6` | Pass |

*(At `1024x12x20`, only 16 threadgroups of 64 threads launch across 20 G16 GPU cores, under-filling the GPU relative to 10 P-cores; from `4096` environments upward, AoSoA-32 FK-first contact rollout saturates all 20 cores and outperforms 10-core `Accelerate` LAPACK/BLAS by `1.37x–1.49x`.)*

### 5.6 `gpu.robotics.ilqr.f32` (GPU Hardware `simdgroup_float8x8` Nonlinear Box-Constrained iLQR)

| Shape (`B x nx x nu x T`) | Fastest Base | Hot Base (`ms`) | Hot Ours (`ms`) | Hot Ratio | Cold Base (`ms`) | Cold Ours (`ms`) | Cold Ratio | Best `MPSGraph` (`ms`) | Ours vs `MPSGraph` | Ours `K traj/s` | Base `x / u rel_l2` | Ours `x / u rel_l2` | Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `256x12x4x40` | `accel.10c` | `3.509` | `6.555` | `0.54x` | `3.499` | `6.564` | `0.53x` | `155.6` | **`23.7x`** | `39.1` | `1.45e-4 / 2.65e-4` | **`2.52e-6 / 4.35e-6`** | Pass |
| `512x16x6x50` | `accel.10c` | `23.239` | **`12.870`** | **`1.81x`** | `24.072` | **`12.865`** | **`1.87x`** | `437.1` | **`34.0x`** | **`39.8`** | `3.58e-4 / 6.30e-4` | **`3.68e-5 / 6.79e-5`** | Pass |
| `1024x16x6x50` | `accel.10c` | `43.425` | **`17.998`** | **`2.41x`** | `43.392` | **`18.032`** | **`2.41x`** | `438.0` | **`24.3x`** | **`56.9`** | `3.47e-4 / 5.98e-4` | **`3.62e-5 / 6.53e-5`** | Pass |
| `2048x24x8x40` | `accel.10c` | `97.549` | **`45.659`** | **`2.14x`** | `97.601` | **`45.856`** | **`2.13x`** | `553.6` | **`12.1x`** | **`44.9`** | `3.95e-4 / 8.76e-4` | **`4.22e-5 / 9.53e-5`** | Pass |

*(At `256x12x4x40`, only 12.8 simdgroups per GPU core run against 10-core Apple AMX/SME2 `cblas_sgemm`; at `>= 512` trajectories, our hardware `simdgroup_float8x8` Riccati engine beats 10-core AMX/SME2 `accel.10c` by **`1.81x–2.41x`** and Apple `MPSGraph` by **`12.1x–34.0x`** while achieving **`10x–60x` tighter numerical accuracy** vs pure `double`.)*

### 5.7 Verifier Integrity (`--corrupt ours|base` Probes)

All **`12 / 12`** corruption probes across all 6 `bm vs` cases (`ours` and `base` on each case) were tripped by the pure-`double` 100%-element verifier and exited with `rc = 1`:

| Case | Probe Shape | `--corrupt ours` | `--corrupt base` |
|---|---|---|---|
| `robotics.hetero.rnea.f32` | `4096x12` | `rc = 1` (caught) | `rc = 1` (caught) |
| `gpu.robotics.crba.f32` | `2048x12` | `rc = 1` (caught) | `rc = 1` (caught) |
| `gpu.robotics.aba.f32` | `4096x12` | `rc = 1` (caught) | `rc = 1` (caught) |
| `robotics.hetero.aba.f32` | `8192x18` | `rc = 1` (caught) | `rc = 1` (caught) |
| `gpu.robotics.contact_rollout.f32` | `1024x12x20` | `rc = 1` (caught) | `rc = 1` (caught) |
| `gpu.robotics.ilqr.f32` | `256x12x4x40` | `rc = 1` (caught) | `rc = 1` (caught) |

---

## 6. 20-Shape Deterministic Random Survey (`seed = 124`)

Generated via `random.Random(124)` across all 6 `bm vs` cases covering non-power-of-2 / prime batches, branching topologies from `6` to `36` DOFs (including `nl > 32` fallback), variable contact rollout horizons (`8..14` steps), and iLQR dimensions spanning `sgm16`, `sgm24`, and `full` (`nx = 28 > 24`): **`20 / 20` passed (`check=pass`)** under `--sweeps 1 --reps 5`.

| # | Case | Random Shape | Fastest Base | Base (`us`) | Ours (`us`) | Ratio | Ours `rel_l2` | Check |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `robotics.hetero.rnea.f32` | `7777x25` | `gcd.10c` | `519.5` | `320.4` | `1.62x` | `8.83e-8` | Pass |
| 2 | `robotics.hetero.rnea.f32` | `333x11` | `gcd.10c` | `31.8` | `5.0` | `6.37x` | `1.09e-7` | Pass |
| 3 | `robotics.hetero.rnea.f32` | `2967x21` | `gcd.10c` | `202.5` | `282.5` | `0.72x` | `8.73e-8` | Pass |
| 4 | `robotics.hetero.rnea.f32` | `10182x36` | `gcd.10c` | `1,087.7` | `423.2` | `2.57x` | `1.02e-7` | Pass |
| 5 | `gpu.robotics.crba.f32` | `6479x6` | `gcd.10c` | `126.3` | `468.2` | `0.27x` | `9.09e-8` | Pass |
| 6 | `gpu.robotics.crba.f32` | `5703x10` | `gcd.10c` | `161.2` | `438.5` | `0.37x` | `8.83e-8` | Pass |
| 7 | `gpu.robotics.crba.f32` | `7024x14` | `gcd.10c` | `232.0` | `647.8` | `0.36x` | `5.11e-8` | Pass |
| 8 | `gpu.robotics.aba.f32` | `14825x8` | `gcd.10c` | `577.0` | `384.3` | `1.50x` | `7.91e-8` | Pass |
| 9 | `gpu.robotics.aba.f32` | `18819x22` | `gcd.10c` | `2,081.7` | `1,039.1` | `2.00x` | `8.60e-8` | Pass |
| 10 | `gpu.robotics.aba.f32` | `14970x8` | `gcd.10c` | `639.3` | `377.2` | `1.69x` | `7.91e-8` | Pass |
| 11 | `robotics.hetero.aba.f32` | `8535x13` | `gcd.10c` | `516.7` | `438.3` | `1.18x` | `6.91e-8` | Pass |
| 12 | `robotics.hetero.aba.f32` | `4344x22` | `gcd.10c` | `519.6` | `289.1` | `1.80x` | `8.46e-8` | Pass |
| 13 | `robotics.hetero.aba.f32` | `11381x13` | `gcd.10c` | `681.8` | `447.5` | `1.52x` | `6.92e-8` | Pass |
| 14 | `gpu.robotics.contact_rollout.f32` | `1418x22x9` | `accel.10c` | `3,555.5` | `6,603.8` | `0.54x` | `9.44e-7 / 1.20e-6` | Pass |
| 15 | `gpu.robotics.contact_rollout.f32` | `5573x18x14` | `accel.10c` | `15,865.1` | `14,112.3` | `1.12x` | `1.00e-6 / 1.30e-6` | Pass |
| 16 | `gpu.robotics.contact_rollout.f32` | `2676x22x8` | `accel.10c` | `6,204.5` | `7,387.9` | `0.84x` | `8.99e-7 / 1.14e-6` | Pass |
| 17 | `gpu.robotics.ilqr.f32` | `92x11x6x34` | `gcd.10c` | `2,072.8` | `2,262.0` | `0.92x` | `3.29e-6 / 4.53e-6` | Pass |
| 18 | `gpu.robotics.ilqr.f32` | `468x18x7x38` | `accel.10c` | `26,731.1` | `15,865.8` | `1.68x` | `4.87e-5 / 1.01e-4` | Pass |
| 19 | `gpu.robotics.ilqr.f32` | `201x28x6x29` | `accel.10c` | `9,747.7` | `51,638.6` | `0.19x` | `7.10e-5 / 1.76e-4` | Pass |
| 20 | `gpu.robotics.ilqr.f32` | `349x10x8x37` | `accel.10c` | `7,151.3` | `10,567.5` | `0.68x` | `1.84e-6 / 1.92e-6` | Pass |

---

## 7. 30-Second Sustained Thermal Holds (M4 Pro `Mac16,7`)

Continuous 30-second back-to-back execution comparing mean latency over the first 5 seconds against the final 5 seconds (`kept_pct = 100 * first5_ms / last5_ms`):

| Workload | Shape | 30 s Calls | First-5 s Mean (`ms`) | Last-5 s Mean (`ms`) | Kept Ratio | Drift | Sustained Throughput | Sustained `GB/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `robotics.hetero.aba.f32` | `32768x28` | `27,728` | `1.076` | `1.093` | **`98.4%`** | `-1.6%` | **`29.98 M-envs/s`** | `13.43 GB/s` |
| `gpu.robotics.contact_rollout.f32` | `16384x18x16` | `1,162` | `25.611` | `25.888` | **`98.9%`** | `-1.1%` | **`10.13 M env-steps/s`** | `0.228 GB/s` |
| `gpu.robotics.ilqr.f32` | `2048x24x8x40` | `371` | `80.724` | `81.096` | **`99.5%`** | `-0.5%` | **`25.3 K traj/s`** | `0.344 GB/s` |

All three sustained workloads hold `>= 98.4%` of peak throughput across 30 seconds with zero thermal cliff and zero memory growth.
