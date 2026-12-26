# Computational Neuroscience Engine (`neuro`)

`neuro` is an Apple-compute-free C11, Objective-C, and Metal 3.1 computational neuroscience engine targeting Apple Silicon unified memory. It executes across 10-core ARM64 NEON CPU (`src/cpu_neuro.c`, with isolated streaming SME2 GEMM helpers for dense inner products), 20-core Metal GPU (`src/gpu_neuro.m`, runtime-compiled compute MSL under `MTLMathModeSafe`), and whole-machine `BM_NEURO_HETERO` execution.

`libbaremetal.dylib` links only `Foundation`, `Metal`, `IOKit`, `CoreFoundation`, `libobjc`, and `libSystem` — zero `Accelerate`, `vDSP`, `cblas`, `LAPACK`, `MPS`, `MPSGraph`, `BNNS`, `vForce`, `vImage`, or `CoreML` symbols.

---

## Biophysical Pillars and Verification Theorems

### 1. Hodgkin-Huxley and `AdEx` Spiking Neural Network Stepper
- **APIs:** `bm_cpu_neuro_snn_step_f32`, `bm_gpu_neuro_snn_step_f32`, `bm_gpu_neuro_snn_step_f32_encode`
- **Physics:** Integrates $N$ conductance-based neurons over $T$ timesteps coupled by a sparse CSR connectome (`row_ptr`, `col_idx`, `weight`, `is_inhib`) with refractory countdowns, per-neuron spike counts, and optional per-step bitmasks.
  - **Hodgkin-Huxley (`BM_NEURO_SNN_HH`):** Gating variables $(m, h, n)$ advance via Rush-Larsen exponential Euler:
    $$x^{t+1} = x_\infty(V) + \bigl(x^t - x_\infty(V)\bigr) e^{-\Delta t / \tau_x(V)}$$
    Rate singularities at $V = -40\text{ mV}$ ($\alpha_m$) and $V = -55\text{ mV}$ ($\alpha_n$) use an analytic Taylor/L'Hôpital guard for $u / (1 - e^{-u})$ when $|u| < 10^{-2}$ and overflow clamping for $|u| > 80$.
  - **Adaptive Exponential Integrate-and-Fire (`BM_NEURO_SNN_ADEX`):** Advances membrane voltage $V$ (with bounded exponential spike-initiation slope $\Delta_T e^{(V - V_T)/\Delta_T}$) and subthreshold/spike-triggered adaptation current $w$.
  - **Synaptic Propagation:** Excitatory and inhibitory conductances decay exponentially ($g_E \leftarrow g_E e^{-\Delta t / \tau_E}$, $g_I \leftarrow g_I e^{-\Delta t / \tau_I}$). Emitted spikes compact into a per-step active-spike list and drive sparse CSR conductance updates in a single command buffer via indirect dispatch.
- **Verification:** Resting-potential equilibrium invariance ($I_{\mathrm{ext}} = 0$), `< 1e-4` voltage RMS parity and exact spike-tick match against a `double`-precision Rush-Larsen reference, excitatory/inhibitory synaptic current conservation, and `1T == 10T == GPU` parity.

### 2. Batched Branched-Tree Dendritic Cable Solver (Hines Algorithm)
- **APIs:** `bm_cpu_neuro_hines_f32`, `bm_gpu_neuro_hines_f32`, `bm_gpu_neuro_hines_f32_encode`
- **Physics:** Solves $B$ independent multi-compartment branched dendritic trees of $C$ compartments over $T$ Backward-Euler ($\theta = 1$) or Crank-Nicolson ($\theta = \tfrac{1}{2}$) steps:
  $$\left(\frac{C_{m,i}}{\theta \Delta t} + g_{L,i} + g_{\mathrm{syn},i} + \sum_{j \in \mathcal{N}(i)} g_{\mathrm{ax},ij}\right) V_i^{t+1} - \sum_{j \in \mathcal{N}(i)} g_{\mathrm{ax},ij} V_j^{t+1} = b_i^t$$
  Given topological parent ordering (`parent[0] = -1`, `0 <= parent[i] < i`), leaf-to-root Gaussian elimination and root-to-leaf back-substitution solve every branched tree in exact $O(B C T)$ time with zero fill-in.
- **Execution:** CPU vectorizes 4 trees concurrently in 128-bit NEON registers inside L1 data cache; GPU runs 32 trees per simdgroup (`k_hines_sg32`, guarded by `threadExecutionWidth == 32`) with coalesced SoA scratch.
- **Verification:** Exact per-step linear residual $\|A V^{t+1} - b\|_\infty / (\|b\|_\infty + 1) < 10^{-5}$ against dense `double` matrix assembly, analytical Rall finite uniform cable attenuation $V(x) = V_0 \cosh((L - x)/\lambda)/\cosh(L/\lambda)$, and `1T == 10T == GPU == HETERO == AUTO` parity.

### 3. Pair-Based `STDP` Plasticity and Tsodyks-Markram Synaptic Dynamics
- **APIs:** `bm_cpu_neuro_stdp_f32`, `bm_gpu_neuro_stdp_f32`, `bm_gpu_neuro_stdp_f32_encode`
- **Physics:** Updates $E$ sparse CSR synapses across $T$ timesteps from bit-packed pre/post spike trains and exponential eligibility traces $(x_{\mathrm{pre}}, y_{\mathrm{post}})$:
  $$x_{\mathrm{pre}}^{t+1} = e^{-\Delta t / \tau_+} x_{\mathrm{pre}}^t + s_{\mathrm{pre}}^t, \qquad y_{\mathrm{post}}^{t+1} = e^{-\Delta t / \tau_-} y_{\mathrm{post}}^t + s_{\mathrm{post}}^t$$
  Causal post-spikes apply LTP ($w \leftarrow \mathrm{clamp}(w + A_+ x_{\mathrm{pre}}, w_{\min}, w_{\max})$), acausal pre-spikes apply LTD ($w \leftarrow \mathrm{clamp}(w - A_- y_{\mathrm{post}}, w_{\min}, w_{\max})$), and optional Tsodyks-Markram (`BM_NEURO_STDP_TM`) updates short-term facilitation/depression states $(u, x)$ with closed-form multi-step exponential fast-forwarding on silent synapses and $T \le 32$ bitmask `ctz` skipping.
- **Execution:** GPU threadgroups bound CSR row ranges once in shared memory (`s_rlo`, `s_rhi`) before per-edge binary search; `HETERO` splits edges across 128-byte-aligned boundaries after building traces once.
- **Verification:** `< 1e-6` match to closed-form $\Delta w(\Delta t) = A_+ e^{-\Delta t / \tau_+}$ ($\Delta t > 0$) and $-A_- e^{\Delta t / \tau_-}$ ($\Delta t < 0$), exact $[w_{\min}, w_{\max}]$ clamping, Tsodyks-Markram steady-state depression $x_\infty(f) = 1 / (1 + U f \tau_{\mathrm{rec}})$, and cross-mode parity.

### 4. Multi-Channel Neural Probe Spatio-Temporal Spike Template Matching
- **APIs:** `bm_cpu_neuro_spike_match_f32`, `bm_gpu_neuro_spike_match_f32`, `bm_gpu_neuro_spike_match_f32_encode`
- **Physics:** Computes 2D spatio-temporal cross-correlation between continuous recording $X \in \mathbb{R}^{C \times T}$ and $K$ templates $\Phi \in \mathbb{R}^{K \times C \times W}$:
  $$S[t, k] = \frac{1}{\|\Phi_k\|_F} \sum_{c=0}^{C-1} \sum_{\tau=0}^{W-1} X[c, t + \tau] \, \Phi[k, c, \tau], \qquad t \in [0, T - W]$$
  followed by optional refractory greedy non-maximum suppression (`nms_radius`, `threshold`, `max_spikes`) emitting `(time, template_id, amplitude)` detections.
- **Execution:** GPU transposes $X$ to $(T \times C)$ while validating finiteness inline, packs templates to $(W \times C \times K)$, and computes score tiles with a 256-thread double-buffered `simdgroup_matrix` MMA kernel (`BM = 64, BN = 64, BK = 16`, $\tau$-chunk `32`, `float4` coalesced stores when 16-byte aligned, 16 KB threadgroup footprint). CPU runs an L2-resident batched-lag streaming SME2 kernel (`w_blk = clamp(512 / K, 1, W)`, `8` at `K = 64`, `t_blk <= 2048`) with `pthread_key_t`-managed per-thread scratch.
- **Verification:** `< 1e-5` relative score-map error vs `double` reference, 100% precision and recall on noiseless injected multi-channel waveforms, and cross-mode parity.

### 5. EEG/MEG Inverse Source Localization (`MNE`, `dSPM`, `sLORETA`, `LCMV`)
- **APIs:** `bm_cpu_neuro_source_loc_f32`, `bm_gpu_neuro_source_loc_f32`, `bm_gpu_neuro_source_loc_f32_encode`
- **Physics:** Given lead-field $L \in \mathbb{R}^{M \times D}$, SPD covariance $C \in \mathbb{R}^{M \times M}$, regularization $\lambda > 0$, and sensor data $Y \in \mathbb{R}^{M \times B}$, factors $A = L L^T + \lambda C$ (or $C + \lambda I$ for `LCMV`) via `double`-precision Cholesky:
  - **`MNE`:** $J = L^T A^{-1} Y$
  - **`dSPM`:** $J_d = (L^T A^{-1} Y)_d / \sqrt{(L^T A^{-1} C A^{-1} L)_{dd}}$
  - **`sLORETA`:** $J_d = (L^T A^{-1} Y)_d / \sqrt{(L^T A^{-1} L)_{dd}}$
  - **`LCMV`:** $J_d = (L^T (C + \lambda I)^{-1} Y)_d / (L^T (C + \lambda I)^{-1} L)_{dd}$
- **Execution:** For large sensor arrays ($M \ge 96$, $M^2 D \ge 2^{25}$), `HETERO` overlaps GPU Split-K symmetric Gram accumulation ($L L^T$ with inline finiteness checks) against CPU parallel right-looking blocked Cholesky (`NB = 32`) of $C$, then runs an L1-blocked 16-column NEON `double` TRSM for $X = A^{-1} Y$ and splits dipoles $D$ across GPU and CPU. On GPU, `k_sloc_vnorm_mma` fuses $L^T N L$ diagonal normalization without materializing the $M \times D$ intermediate matrix in DRAM.
- **Verification:** Exact `sLORETA` zero dipole-localization bias (`argmax_d |sLORETA(L_{:,d*})_d| == d*` for every dipole $d^* \in \{0, \dots, D-1\}$), `< 1e-5` parity against `double` reference across all four methods, and cross-mode parity.

### 6. Whole-Brain Coupled Connectome and BOLD Hemodynamic Simulator
- **APIs:** `bm_cpu_neuro_connectome_f32`, `bm_gpu_neuro_connectome_f32`, `bm_gpu_neuro_connectome_f32_encode`
- **Physics:** Integrates $B$ realizations of $N$ coupled cortical regions with coupling matrix $W \in \mathbb{R}^{N \times N}$ over $T$ RK4 steps:
  - **Kuramoto (`BM_NEURO_CONN_KURAMOTO`):** $\dot{\theta}_i = \omega_i + \frac{K}{N} \sum_j W_{ij} \sin(\theta_j - \theta_i)$, recording instantaneous order parameter $R(t) = \left|\frac{1}{N} \sum_j e^{i \theta_j(t)}\right|$.
  - **Wilson-Cowan + Balloon-Windkessel BOLD (`BM_NEURO_CONN_WILSON_COWAN`, `BM_NEURO_CONN_BOLD`):** Integrates coupled excitatory/inhibitory populations $(E_i, I_i)$ and four-state hemodynamic BOLD readout $(s, f, v, q)$.
- **Execution:** For Kuramoto with $N \le 256$, GPU transposes $W$ once and runs 4 realizations per threadgroup (`k_conn_kura_tg4`), keeping all phases and $\sin/\cos$ tables in threadgroup memory across all $T$ RK4 steps with direct `/ scale` normalization (avoiding G16 FTZ reciprocal underflow).
- **Verification:** `< 1e-5` RK4 trajectory parity vs `double` reference, exact mean-phase conservation $\bar{\theta}(t) = \bar{\theta}_0 + \bar{\omega} t$ for symmetric $W = W^T$, supercritical synchronization $R(t) \to 1$ for $K > K_c$, and cross-mode parity.

---

## API Contracts, Safety, and `BM_NEURO_HETERO`

- **Modes:** `BM_NEURO_AUTO`, `BM_NEURO_CPU`, `BM_NEURO_GPU`, `BM_NEURO_HETERO`.
- **`MTLStorageModePrivate` matrix:** `BM_NEURO_CPU` and `BM_NEURO_HETERO` reject private buffers with `BM_ERR_ARG`; `BM_NEURO_GPU` and `BM_NEURO_AUTO` accept private buffers and compute optional `bm_neuro_info` summaries on-device.
- **Buffer bounds and aliasing:** All required and active optional Metal buffers are verified for non-nil, device ownership (`buf.device == ctx->dev`, `cb.device == ctx->dev`), 4-byte offset alignment, non-overlapping input/output byte ranges, and 32-bit offset wraparound before dispatching to CPU or GPU.
- **Status priority:** Structural/descriptor contract violations return `BM_ERR_ARG`; among numeric data and parameter errors, `BM_ERR_NONFINITE` takes strict precedence over `BM_ERR_RANGE`.
- **Composable `_encode` atomicity:** All six `*_encode` entry points validate arguments, borrow a slot from an `MTLSharedEvent`-synchronized scratch pool (zero `addCompletedHandler`), pre-allocate every scratch buffer enforcing `UINT32_MAX` per-buffer and `4 GiB` total caps, and only then open `[cb computeCommandEncoder]`.
- **Adaptive `BM_NEURO_HETERO`:** Splits independent output slices on strict 128-byte cache-line-disjoint boundaries (falling back cleanly when no aligned split exists). Each operation starts from an empirically tuned split prior, calibrates across warm-up calls `1..5` using paired GPU/CPU timestamps, runs zero-overhead `MTLSharedEvent` spin synchronization in steady state (`info == NULL`), performs a 32-call solo guard probe, and recalibrates every 64 calls. Callers can override the split with `bm_gpu_neuro_set_split(ctx, frac)` (`0.0f` restores adaptive mode).

---

## Apple M4 Pro Benchmarks

Measured on Apple M4 Pro (`Mac16,7`, 10 P + 4 E cores, 20-core G16 GPU, 24 GiB unified memory, macOS 27.2) via:

```sh
./build/bm vs \
  gpu.neuro.snn_step.f32 \
  neuro.hetero.hines.f32 \
  neuro.hetero.stdp.f32 \
  neuro.hetero.spike_match.f32 \
  neuro.hetero.source_loc.f32 \
  neuro.hetero.connectome.f32 \
  --cold --reps 3
```

Every baseline selects the fastest verified candidate among independent zero-malloc 10-core GCD, Accelerate (`cblas_sgemm`, `$NEWLAPACK spotrf_/spotrs_`, `vForce`), and Apple `MPSGraph` (`ex1`/`ex0`/`l1`/`l0`, with and without `MTLSharedEvent` spin). All 24 shapes (48 hot + cold measurements) passed accuracy verification (`check=pass`).

| Benchmark | Shape | Fastest Baseline | Base Hot (ms) | Ours Hot (ms) | Hot Speedup | Cold Speedup |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `gpu.neuro.snn_step.f32` | `16384x64x32` | `gcd10` | 3.619 | 0.513 | **7.05×** | **2.80×** |
| `gpu.neuro.snn_step.f32` | `32768x64x32` | `vf+gcd10` | 4.078 | 0.736 | **5.54×** | **2.01×** |
| `gpu.neuro.snn_step.f32` | `65536x64x32` | `gcd10` | 6.901 | 0.788 | **8.76×** | **4.06×** |
| `gpu.neuro.snn_step.f32` | `65536x128x16` | `gcd10` | 2.390 | 0.722 | **3.31×** | **1.39×** |
| `neuro.hetero.hines.f32` | `1024x128x64` | `gcd10` | 2.689 | 0.799 | **3.36×** | **2.59×** |
| `neuro.hetero.hines.f32` | `2048x128x64` | `gcd10` | 4.163 | 1.617 | **2.57×** | **2.55×** |
| `neuro.hetero.hines.f32` | `4096x128x64` | `gcd10` | 8.295 | 3.219 | **2.58×** | **2.65×** |
| `neuro.hetero.hines.f32` | `2048x256x64` | `gcd10` | 6.337 | 2.884 | **2.20×** | **2.24×** |
| `neuro.hetero.stdp.f32` | `16384x1048576x16` | `gcd10` | 1.728 | 0.943 | **1.83×** | **2.09×** |
| `neuro.hetero.stdp.f32` | `32768x2097152x16` | `gcd10` | 3.618 | 1.973 | **1.83×** | **2.05×** |
| `neuro.hetero.stdp.f32` | `65536x4194304x16` | `gcd10` | 7.173 | 4.166 | **1.72×** | **1.73×** |
| `neuro.hetero.stdp.f32` | `65536x8388608x8` | `gcd10` | 7.283 | 4.556 | **1.60×** | **1.50×** |
| `neuro.hetero.spike_match.f32` | `64x32768x64x32` | `MPSGraph (l1.ev)` | 1.742 | 1.904 | 0.92× | 0.94× |
| `neuro.hetero.spike_match.f32` | `64x65536x64x32` | `MPSGraph (ex0.ev)` | 3.237 | 3.112 | **1.04×** | **1.05×** |
| `neuro.hetero.spike_match.f32` | `128x32768x64x32` | `MPSGraph (ex0.ev)` | 3.079 | 3.032 | **1.02×** | 0.96× |
| `neuro.hetero.spike_match.f32` | `128x65536x64x32` | `MPSGraph (ex1.ev)` | 5.881 | 5.450 | **1.08×** | **1.11×** |
| `neuro.hetero.source_loc.f32` | `64x4096x1024` | `lap+blas` | 0.626 | 0.532 | **1.18×** | **1.05×** |
| `neuro.hetero.source_loc.f32` | `128x8192x1024` | `lap+blas` | 1.961 | 1.491 | **1.32×** | **1.54×** |
| `neuro.hetero.source_loc.f32` | `256x8192x1024` | `lap+blas` | 3.613 | 5.186 | 0.70× | 0.87× |
| `neuro.hetero.source_loc.f32` | `256x16384x1024` | `MPSGraph (l0.ev)` | 5.524 | 3.761 | **1.47×** | **1.51×** |
| `neuro.hetero.connectome.f32` | `64x128x64` | `MPSGraph (ex1.ev)` | 3.326 | 1.104 | **3.01×** | **3.02×** |
| `neuro.hetero.connectome.f32` | `128x128x64` | `MPSGraph (ex1.ev)` | 5.821 | 1.313 | **4.43×** | **4.52×** |
| `neuro.hetero.connectome.f32` | `256x128x64` | `MPSGraph (ex1.ev)` | 4.098 | 2.048 | **2.00×** | 0.77× |
| `neuro.hetero.connectome.f32` | `128x256x64` | `MPSGraph (ex1.ev)` | 5.215 | 4.084 | **1.28×** | **1.27×** |

### Performance Notes
- On `spike_match`, `64x32768x64x32` sits just below the `HETERO` crossover against `MPSGraph` (`0.92×`–`0.94×`) due to CPU/GPU dispatch and NMS overhead; at `64x65536`, `128x32768`, and `128x65536`, whole-machine MMA + SME2 execution surpasses `MPSGraph` (`1.02×`–`1.11×`).
- On `source_loc`, `256x8192x1024` is dominated by the $256 \times 256$ Cholesky + 1024-column TRSM sensor solve where Apple `$NEWLAPACK` uses AMX; once dipole count grows to `D = 16384` (and at `M = 64, 128`), the overlapped Split-K Gram and fused zero-DRAM-`V` MMA solver surpasses both `lap+blas` and `MPSGraph` (`1.18×`–`1.54×`).

---

## Building and Testing

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j "$(sysctl -n hw.ncpu)"
./build/tests/test_neuro        # CPU mathematical & TSan tests
./build/tests/test_neuro hw     # Metal GPU, private-buffer, composable _encode & HETERO tests
```
