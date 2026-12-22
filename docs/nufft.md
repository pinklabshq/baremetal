# Non-Uniform FFT, Chirp-Z & Toeplitz CG-NUFFT Reconstruction Engine (`nufft`)

100% Apple-compute-free baremetal Non-Uniform FFT (Type-1, Type-2, Type-3 in 1D/2D/3D), batched arbitrary-length Chirp-Z / Bluestein Zoom FFT, and single-command-buffer Pipe-Menon density compensation + Toeplitz-embedded Conjugate Gradient 2D non-Cartesian inverse reconstruction for Apple Silicon (`Mac16,7` M4 Pro: 10 P-cores + 4 E-cores, 20-core G16 Metal GPU, 24 GiB LPDDR5X unified memory).

Public API: `include/baremetal/nufft.h` (included from `include/baremetal/baremetal.h`).

## Operations & API Surface

| Family | Synchronous CPU | Synchronous GPU / AUTO / HETERO | Composable Single-CB Encoder |
|---|---|---|---|
| Type-1 1D/2D/3D | `bm_cpu_nufft_type1_{1d,2d,3d}_c32` | `bm_gpu_nufft_type1_{1d,2d,3d}_c32` | `bm_gpu_nufft_type1_{1d,2d,3d}_c32_encode` |
| Type-2 1D/2D/3D | `bm_cpu_nufft_type2_{1d,2d,3d}_c32` | `bm_gpu_nufft_type2_{1d,2d,3d}_c32` | `bm_gpu_nufft_type2_{1d,2d,3d}_c32_encode` |
| Type-3 1D/2D | `bm_cpu_nufft_type3_{1d,2d}_c32` | `bm_gpu_nufft_type3_{1d,2d}_c32` | `bm_gpu_nufft_type3_{1d,2d}_c32_encode` |
| Chirp-Z / Bluestein | `bm_cpu_nufft_czt_c32` | `bm_gpu_nufft_czt_c32` | `bm_gpu_nufft_czt_c32_encode` |
| Pipe-Menon + Toeplitz CG 2D | `bm_cpu_nufft_recon_2d_c32` | `bm_gpu_nufft_recon_2d_c32` | `bm_gpu_nufft_recon_2d_c32_encode` |

All synchronous GPU/AUTO/HETERO entry points share one runtime-compiled Metal handle (`bm_gpu_nufft_create`, `bm_gpu_nufft_free`, `bm_gpu_nufft_set_split`). Passing `info == NULL` executes the steady-state `MTLSharedEvent` spin-wait path with zero `addCompletedHandler` allocations.

## Architecture

### 1. 10-Core Normal-Mode ARM64 NEON CPU (`src/cpu_nufft.c`)
- **Spreading & Interpolation:** Barnett's Exponential-of-Semicircle (ES) kernel evaluated via degree-`w+2` piecewise Chebyshev-fitted Horner polynomials in 4-wide NEON (`w in {4, 6, 8, 10, 12}`, upsampling $\sigma = 2$). Type-1 spreading partitions particles into 2-color non-overlapping coordinate slabs across all 10 P-cores so adjacent threads write strictly disjoint grid bands with zero atomics. Type-2 interpolation is gather-only across particle chunks.
- **Self-Contained NEON FFT:** Pure normal-mode ARM64 NEON radix-8/4/2 Stockham FFT with contiguous per-stage twiddle tables (`tw[(q-1)*m + r]`), vectorized stage-0 (`m == 1`) butterflies using `vtrn1q_f32`/`vtrn2q_f32` 4×4 transposes, and a 4-step parallel Bailey decomposition for lengths above 4096. Zero streaming SVE instructions (`sme_streaming_only` reports 0 SVE outside streaming mode).
- **Fused L1-Resident 4-Column Bailey CZT:** For convolution lengths $4096 \le L \le 262144$, `cpu_czt_entry` (16-entry thread-safe ref-counted LRU cache) factors $L = n_1 \cdot n_2$ ($n_1 \in \{64, 128\}$) and runs three cache-local passes per signal: (1) 4-column simultaneous NEON pre-chirp + forward FFT($n_1$) + 16-row anchored Bailey twiddle (`4-8 KiB` L1D working set, zero L1D set aliasing), (2) zero-`memcpy` row forward FFT($n_2$) + split-complex spectral multiply by $H_{\text{bailey}}/L$ + inverse FFT($n_2$), and (3) 4-column NEON inverse Bailey twiddle + inverse FFT($n_1$) + post-chirp store with branchless IEEE-754 finiteness accumulation (`x * 0.0f`).

### 2. 20-Core Metal GPU (`src/gpu_nufft.m`)
- **Runtime-Compiled Pure Compute MSL (`MTLMathModeSafe`):** Compiled once per `MTLDevice` into a shared cache; zero Xcode or offline compiler dependencies, and zero Accelerate/MPS/MPSGraph/BNNS symbols in `libbaremetal.dylib`.
- **Contention-Free Binned/Tiled Spreading:** Non-uniform samples are histogram-binned (`nufft_bin_count_k`), prefix-summed via a 3-level Blelloch scan (`nufft_scan_blk_k` / `nufft_scan_add_k` supporting $> 65536$ bins such as $256^3 / 4^3 = 262144$ bins for $N = 128$ 3D grids), scattered into spatial order, and spread into threadgroup SRAM (`threadgroup atomic_uint` CAS helper) by simdgroup-32 warps (`threadExecutionWidth == 32u` verified at PSO creation) before flushing nonzero cells to device memory.
- **Zero-Transpose & Pruned FFTs:** 2D Type-1/2 eliminate one full-grid transpose by fusing transposed layout into `nufft_deconv_crop_k` and `nufft_pre_deconv_pad_k`. 3D grids use coalesced X-tiled pencil FFTs with `N + 1` bank-conflict-free TG-SRAM strides. For CZT with $L > 4096$, three fused kernels (`nufft_czt_col_fwd_k` -> `nufft_czt_mid_k` -> `nufft_czt_col_inv_k`) execute Bailey convolution with zero transposes, zero bit-reversal in the middle kernel (DIF forward -> pre-bit-reversed $H_{\text{bailey}}/L$ -> DIT inverse), and `n1 <= 128` (`xt = 16`) for 100% 128-byte cache-line coalescing up to $L = 524288$.
- **Single-Command-Buffer Pipe-Menon + Pruned Toeplitz CG-NUFFT 2D:** Every stage (Pipe-Menon self-gridding iterations, doubled-grid $2N \times 2N$ Toeplitz PSF Type-1 NUFFT, RHS $\mathbf{b} = \mathcal{A}^H(W\mathbf{y})$, and all $K$ CG iterations) encodes into one `MTLCommandBuffer` using a pruned/fused 5-pass Toeplitz matvec with zero non-uniform spreading or interpolation inside the CG loop, guarded by indirect dispatch suppression on early convergence or non-finite status.
- **Per-Slot `MTLSharedEvent` Scratch Pool & Pre-Encoder Atomicity:** All `_encode` functions validate arguments, resolve/build plan buffers, check `UINT32_MAX` per-buffer and `4 GiB` total scratch caps, and reserve a free event-signaled scratch slot before opening `[cb computeCommandEncoder]`.

### 3. Adaptive Unified-Memory `BM_NUFFT_HETERO`
- Splits batched Type-1/2/3, CZT, and Recon calls — plus single-batch (`B = 1`) Type-2 interpolation over query points $M$ — across 20-core Metal GPU + 10-core NEON CPU strictly on **128-byte cache-line-disjoint** output boundaries (`align_hetero_split_multi`).
- Warm-clock EMA calibration runs on initial calls (`0..3`), post-boost P-state checkpoints (`8, 16, 32`), and every 64 calls (`NUFFT_HETERO_WINDOW = 64`, even while running steady `info == NULL` calls or fallback paths).
- Symmetric fallback selector (`hetero_pick_fallback`) compares estimated split time against both GPU-only and CPU-only completions (`min(T_gpu, T_cpu) < 0.99 * T_split`), falling back cleanly when quantization or launch latency makes either single device faster. Explicit overrides (`bm_gpu_nufft_set_split`) bypass calibration.

## Mathematical Formulation & Precision Guarantees

1. **Exponential-of-Semicircle Kernel & Deconvolution:**
   $$\psi(z) = \exp\!\left(\beta \left(\sqrt{1 - z^2} - 1\right)\right), \quad |z| \le 1, \quad \beta = 2.30\,w$$
   Oversampling factor $\sigma = 2$ maps $N_d$ modes onto $n_{f,d} = \operatorname{pow2}(\ge \max(2 N_d, 2 w + 4))$. Exact 24-point Gauss-Legendre quadrature computes $\hat{\psi}(k)^{-1}$ on discrete modes (Type-1/2) and a continuous Chebyshev LUT for Type-3 post-deconvolution.
2. **Exact Adjointness:**
   Because Type-1 and Type-2 share identical discrete ES weights, identical fine-grid FFT lengths, and identical $\hat{\psi}(k)^{-1}$ scaling factors,
   $$\langle \mathcal{T}_1(c), f \rangle = \langle c, \mathcal{T}_2(f) \rangle$$
   holds to `< 1e-5` in float32 across 1D, 2D, and 3D (`< 1e-6` at $w \ge 8$).
3. **48-Bit Range Reduction (`wrap_turns_dd`):**
   Single-float `(x / 2pi) * nf` loses ~10 bits of phase at $n_f = 8192$ or $|x| \gg 2\pi$. Coordinates are reduced into $[0, n_f)$ using double-float $1/(2\pi) = c_{\text{hi}} + c_{\text{lo}}$ with `fma` two-product splitting, preserving $< 3 \times 10^{-8}$ grid-cell precision across all grid sizes and wrapped coordinates.
4. **Chirp-Z Contour & Overflow Guard:**
   Bluestein's identity $nk = \frac{1}{2}(n^2 + k^2 - (k - n)^2)$ converts $y_k = \sum_{n=0}^{N-1} x_n A^{-n} W^{nk}$ into a power-of-two linear convolution of length $L = \operatorname{pow2}(N + M - 1)$. Spiral parameters within $0.5\,\varepsilon_{f32}$ (`6e-8`) of modulus 1 are snapped to exact modulus 1 so float32 `(cos, sin)` quantization never amplifies $|W|^{N^2/2}$ on large prime lengths ($N \ge 16381$), while genuine spiral contours are checked against $\exp(\pm 80)$ before execution.
5. **Toeplitz-Embedded Normal Equations:**
   For 2D forward operator $\mathcal{A}$ (`Type-2`) and diagonal density weights $W = \operatorname{diag}(w_j)$, the Gram matrix $\mathcal{A}^H W \mathcal{A}$ is Block-Toeplitz with Toeplitz Blocks (BTTB) indexed by $(\Delta k_x, \Delta k_y) \in [-(N_x-1), N_x-1] \times [-(N_y-1), N_y-1]$. One Type-1 NUFFT of $w_j$ onto the doubled grid $(2N_x, 2N_y)$ gives the PSF $T[\Delta k_x, \Delta k_y]$; embedding into $(P_x, P_y) = (\operatorname{pow2}(2N_x), \operatorname{pow2}(2N_y))$ yields exact application $(\mathcal{A}^H W \mathcal{A} + \lambda I)\mathbf{x} = \mathcal{Z}^* \mathcal{F}_{P}^{-1}(\hat{T} \odot \mathcal{F}_{P}(\mathcal{Z}\mathbf{x})) + \lambda \mathbf{x}$.
6. **Numerics & Status Invariants:**
   - **Direct division (`/ scale`)** everywhere (no `1.0f / scale` underflow to zero under G16 FTZ at `1e-18f` / `1e18f`).
   - **`BM_ERR_NONFINITE` strictly prioritized over `BM_ERR_RANGE`** on CPU, synchronous GPU, and on-device `summary[2]` (`1 = NONFINITE`, `2 = RANGE`).
   - **Private-buffer contract:** `BM_NUFFT_CPU` and `BM_NUFFT_HETERO` reject `MTLStorageModePrivate` buffers with `BM_ERR_ARG`; `BM_NUFFT_GPU` and `BM_NUFFT_AUTO` accept them across all 10 ops and `_encode` APIs.
   - **Composability:** All 10 `_encode` APIs chain inside a single `MTLCommandBuffer` at non-zero byte offsets (`off4 = 4u`) with zero guard-band overwrites.

## Head-to-Head Benchmark Results (`bm vs --cold --reps 3`, Apple M4 Pro)

Every benchmark verifies full output parity against a golden CPU reference plus independent pure-`double` direct $O(MN)$/$O(MK)$/$O(N)$ spot-checks (and rejects 12/12 `--corrupt ours|base` probes with exit code `1`). Baselines race zero-malloc 10-core GCD + Accelerate `vDSP` FFT and compiled Apple `MPSGraph` (`OptimizationLevel1` & `OptimizationLevel0`) and keep the fastest passing candidate.

| Case | Size | Fastest Passing Apple Baseline | Hot Base (ms) | Hot Ours (ms) | Hot Ratio | Cold Ratio | Ours `rel_l2` | Direct Spot |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `nufft.hetero.type1_2d.c32` | `256x262144x4` | `GCD10+vDSP_fft2d_zip.t1` | 18.970 | 3.503 | **5.415x** | **5.529x** | `1.68e-7` | `1.68e-7` |
| `nufft.hetero.type1_2d.c32` | `512x524288x2` | `GCD10+vDSP_fft2d_zip.t1` | 24.954 | 5.518 | **4.522x** | **4.422x** | `1.31e-7` | `3.42e-7` |
| `nufft.hetero.type1_2d.c32` | `512x1048576x2` | `GCD10+vDSP_fft2d_zip.t1` | 44.337 | 9.493 | **4.670x** | **4.762x** | `1.39e-7` | `1.38e-7` |
| `nufft.hetero.type1_2d.c32` | `1024x1048576x1` | `GCD10+vDSP_fft2d_zip.t1` | 46.933 | 6.206 | **7.562x** | **7.565x** | `1.90e-7` | `2.37e-7` |
| `nufft.hetero.type2_2d.c32` | `256x262144x4` | `GCD10+vDSP_fft2d_zip.t2` | 11.325 | 1.632 | **6.940x** | **6.968x** | `1.51e-7` | `2.53e-7` |
| `nufft.hetero.type2_2d.c32` | `512x524288x2` | `GCD10+vDSP_fft2d_zip.t2` | 13.953 | 2.203 | **6.332x** | **5.469x** | `1.27e-7` | `2.34e-7` |
| `nufft.hetero.type2_2d.c32` | `512x1048576x2` | `GCD10+vDSP_fft2d_zip.t2` | 18.864 | 3.825 | **4.932x** | **4.839x** | `1.27e-7` | `1.69e-7` |
| `nufft.hetero.type2_2d.c32` | `1024x1048576x1` | `GCD10+vDSP_fft2d_zip.t2` | 27.336 | 4.089 | **6.686x** | **5.725x** | `1.89e-7` | `2.61e-7` |
| `gpu.nufft.type1_3d.c32` | `64x262144` | `GCD10+vDSP_fft3d.t1` | 40.534 | 9.231 | **4.391x** | **4.240x** | `1.94e-7` | `2.87e-7` |
| `gpu.nufft.type1_3d.c32` | `64x1048576` | `GCD10+vDSP_fft3d.t1` | 120.649 | 27.862 | **4.330x** | **4.364x** | `2.45e-7` | `1.87e-7` |
| `gpu.nufft.type1_3d.c32` | `128x524288` | `GCD10+vDSP_fft3d.t1` | 261.231 | 35.316 | **7.397x** | **7.388x** | `1.91e-7` | `2.75e-7` |
| `gpu.nufft.type1_3d.c32` | `128x2097152` | `GCD10+vDSP_fft3d.t1` | 749.578 | 75.342 | **9.949x** | **10.014x** | `2.08e-7` | `2.81e-7` |
| `gpu.nufft.type3_2d.c32` | `16384x16384` | `GCD10+vDSP_fft2d_zip.t3` | 3.533 | 1.301 | **2.715x** | **2.780x** | `3.86e-6` | `4.22e-6` |
| `gpu.nufft.type3_2d.c32` | `65536x65536` | `GCD10+vDSP_fft2d_zip.t3` | 11.847 | 1.237 | **9.581x** | **3.855x** | `2.69e-6` | `1.86e-6` |
| `gpu.nufft.type3_2d.c32` | `131072x131072` | `GCD10+vDSP_fft2d_zip.t3` | 29.924 | 2.227 | **13.439x** | **11.110x** | `3.64e-6` | `2.88e-6` |
| `gpu.nufft.type3_2d.c32` | `262144x262144` | `GCD10+vDSP_fft2d_zip.t3` | 45.899 | 3.841 | **11.949x** | **12.058x** | `3.91e-6` | `2.15e-6` |
| `nufft.hetero.czt.c32` | `4099x64` | `GCD10+vDSP_fft_zip.czt` | 0.541 | 0.381 | **1.420x** | **1.364x** | `2.80e-7` | `1.96e-7` |
| `nufft.hetero.czt.c32` | `16381x32` | `GCD10+vDSP_fft_zip.czt` | 0.585 | 0.513 | **1.141x** | **1.056x** | `2.82e-7` | `2.85e-7` |
| `nufft.hetero.czt.c32` | `65537x16` | `MPSGraph.exL0.czt.ev` | 1.612 | 1.139 | **1.415x** | **1.288x** | `3.47e-7` | `1.88e-7` |
| `nufft.hetero.czt.c32` | `131071x8` | `MPSGraph.exL0.czt.ev` | 0.827 | 0.797 | **1.038x** | **1.117x** | `4.23e-7` | `3.04e-7` |
| `gpu.nufft.recon_2d.c32` | `128x65536x16` | `GCD10+vDSP_fft2d.cg` | 22.698 | 5.636 | **4.027x** | **3.751x** | `9.47e-7` | — |
| `gpu.nufft.recon_2d.c32` | `256x131072x16` | `MPSGraph.exL0.fft_cg.ev` | 39.130 | 10.179 | **3.844x** | **3.822x** | `3.14e-6` | — |
| `gpu.nufft.recon_2d.c32` | `256x262144x20` | `MPSGraph.exL1.fft_cg.ev` | 74.382 | 17.033 | **4.367x** | **4.328x** | `1.12e-6` | — |
| `gpu.nufft.recon_2d.c32` | `512x524288x16` | `MPSGraph.exL0.fft_cg.ev` | 175.223 | 34.730 | **5.045x** | **5.052x** | `6.51e-6` | — |

All 24/24 hot measurements and 24/24 cold measurements win against the fastest passing Apple baseline.

## 20-Shape Randomized Non-Default Survey (`seed=163`, `--reps 1`)

20 unique non-default shapes (including non-power-of-two grids `96`, `160`, `192`, `320`, `384`, `448`, `640`, `80`, `96`, and arbitrary primes `4093`, `8191`, `49999`) were verified with `bm vs <case> --size <shape> --reps 1`: **20/20 pass**, **18/20 wins**.

| Case | Shape | Baseline | Base (ms) | Ours (ms) | Ratio | Ours `rel_l2` |
|---|---|---|---:|---:|---:|---:|
| `nufft.hetero.type1_2d.c32` | `384x393216x2` | `GCD10+vDSP_fft2d_zip.t1` | 20.535 | 6.401 | 3.208x | `9.86e-8` |
| `nufft.hetero.type1_2d.c32` | `320x196608x2` | `GCD10+vDSP_fft2d_zip.t1` | 13.903 | 2.516 | 5.525x | `8.96e-8` |
| `nufft.hetero.type1_2d.c32` | `192x131072x3` | `GCD10+vDSP_fft2d_zip.t1` | 8.938 | 1.505 | 5.939x | `1.14e-7` |
| `nufft.hetero.type1_2d.c32` | `640x131072x2` | `GCD10+vDSP_fft2d_zip.t1` | 36.494 | 3.833 | 9.520x | `9.35e-8` |
| `nufft.hetero.type2_2d.c32` | `160x65536x1` | `GCD10+vDSP_fft2d_zip.t2` | 1.323 | 0.665 | 1.989x | `1.19e-7` |
| `nufft.hetero.type2_2d.c32` | `192x131072x1` | `GCD10+vDSP_fft2d_zip.t2` | 1.798 | 0.854 | 2.105x | `1.32e-7` |
| `nufft.hetero.type2_2d.c32` | `448x65536x4` | `GCD10+vDSP_fft2d_zip.t2` | 15.131 | 1.709 | 8.855x | `1.32e-7` |
| `nufft.hetero.type2_2d.c32` | `384x65536x3` | `GCD10+vDSP_fft2d_zip.t2` | 11.138 | 1.341 | 8.304x | `1.12e-7` |
| `gpu.nufft.type1_3d.c32` | `96x131072` | `GCD10+vDSP_fft3d.t1` | 140.184 | 17.620 | 7.956x | `1.40e-7` |
| `gpu.nufft.type1_3d.c32` | `80x131072` | `GCD10+vDSP_fft3d.t1` | 146.213 | 17.672 | 8.274x | `1.30e-7` |
| `gpu.nufft.type1_3d.c32` | `32x262144` | `GCD10+vDSP_fft3d.t1` | 27.513 | 6.702 | 4.105x | `2.92e-7` |
| `gpu.nufft.type3_2d.c32` | `49152x98304` | `GCD10+vDSP_fft2d_zip.t3` | 24.697 | 1.360 | 18.154x | `3.56e-6` |
| `gpu.nufft.type3_2d.c32` | `98304x49152` | `GCD10+vDSP_fft2d_zip.t3` | 15.847 | 1.530 | 10.358x | `3.76e-6` |
| `gpu.nufft.type3_2d.c32` | `24576x24576` | `GCD10+vDSP_fft2d_zip.t3` | 7.323 | 0.697 | 10.507x | `3.50e-6` |
| `nufft.hetero.czt.c32` | `49999x8` | `GCD10+vDSP_fft_zip.czt` | 0.767 | 0.546 | 1.404x | `3.81e-7` |
| `nufft.hetero.czt.c32` | `8191x8` | `GCD10+vDSP_fft_zip.czt` | 0.100 | 0.280 | 0.358x | `3.86e-7` |
| `nufft.hetero.czt.c32` | `4093x16` | `GCD10+vDSP_fft_zip.czt` | 0.107 | 0.268 | 0.400x | `3.76e-7` |
| `gpu.nufft.recon_2d.c32` | `96x32768x12` | `GCD10+vDSP_fft2d.cg` | 13.569 | 3.463 | 3.919x | `8.07e-7` |
| `gpu.nufft.recon_2d.c32` | `96x32768x24` | `GCD10+vDSP_fft2d.cg` | 16.506 | 3.928 | 4.202x | `1.94e-6` |
| `gpu.nufft.recon_2d.c32` | `192x32768x18` | `MPSGraph.exL0.fft_cg.ev` | 21.164 | 5.325 | 3.974x | `1.25e-5` |

On the two smallest odd-length CZT shapes (`8191x8`, `4093x16`, total $B \cdot L = 131072$ complex elements), 128-byte cache-line alignment requires a batch multiple of 16 to split an odd output stride, so `BM_NUFFT_HETERO` falls back unsplit to GPU where Metal submission latency (~268 us) exceeds L2-resident 10-core CPU execution (~100 us); callers targeting small odd-length batches can use `BM_NUFFT_CPU` directly.

## 30-Second Sustained Thermal Holds (`6 × 30s`)

Each of the 6 operations was run continuously for 30 seconds after a 1.5 s warmup (`info == NULL`), comparing mean latency over the first 5 s against the final 5 s (`kept = first5s / last5s`) and checking final output accuracy against CPU reference:

| Case | Shape | Iterations | First 5s (ms) | Last 5s (ms) | `kept` | Min (ms) | Final `rel_l2` | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `nufft.hetero.type1_2d.c32` | `512x1048576x2` | 3,024 | 9.428 | 10.803 | 0.873 | 9.255 | `1.39e-7` | pass |
| `nufft.hetero.type2_2d.c32` | `512x1048576x2` | 7,669 | 3.920 | 3.916 | 1.001 | 3.773 | `1.79e-7` | pass |
| `gpu.nufft.type1_3d.c32` | `128x2097152` | 393 | 75.463 | 78.610 | 0.960 | 75.306 | `2.08e-7` | pass |
| `gpu.nufft.type3_2d.c32` | `262144x262144` | 7,164 | 4.145 | 4.178 | 0.992 | 2.684 | `3.79e-6` | pass |
| `nufft.hetero.czt.c32` | `65537x16` | 20,983 | 1.485 | 1.380 | 1.076 | 1.291 | `3.47e-7` | pass |
| `gpu.nufft.recon_2d.c32` | `512x524288x16` | 708 | 42.814 | 42.033 | 1.019 | 41.773 | `2.47e-6` | pass |
