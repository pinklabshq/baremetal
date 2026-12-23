// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_PHOTONICS_H
#define BAREMETAL_PHOTONICS_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Integrated Photonics & Fiber Optics
// Engine across 10-core pure normal-mode ARM64 NEON CPU (src/cpu_photonics.c),
// 20-core runtime-compiled Metal GPU kernels (src/gpu_photonics.m,
// MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (BM_PHOTONICS_HETERO), with zero Apple compute framework
// dependencies:
//
//   1. Batched Multilayer Optical Transfer-Matrix / Scattering-Matrix Method
//      (bm_{cpu,gpu}_photonics_tmm_f32):
//      Evaluates complex reflection/transmission amplitudes (r, t), power
//      reflectance R, transmittance T, absorption A = 1 - R - T, reflection
//      phase, and exact analytical optical-path group delay across thousands
//      of (wavelength, angle, TE/TM polarization) sweeps through arbitrary
//      stratified dielectric/metallic stacks via overflow-safe Redheffer
//      star-product scattering matrix composition.
//
//   2. Single-CB 2D Semi-Vectorial FDFD Dielectric Waveguide Eigenmode Solver
//      (bm_{cpu,gpu}_photonics_mode_f32):
//      Solves the 2D waveguide Helmholtz eigenproblem
//      (nabla_perp^2 + k0^2 n^2(x, y)) E = beta^2 E (with exact symmetric
//      TE / TM_X / TM_Y dielectric interface discontinuity matching and
//      optional boundary damping layers) inside a single Metal command buffer
//      via preconditioned shift-invert Rayleigh-Ritz subspace iteration,
//      extracting top-K guided effective indices n_eff = beta / k0,
//      confinement factors Gamma, effective mode areas A_eff, residuals, and
//      orthonormal transverse mode profiles E_m(x, y).
//
//   3. Single-CB 2D Wide-Angle Pade(1,1) Crank-Nicolson Beam Propagation
//      (bm_{cpu,gpu}_photonics_bpm_f32):
//      Propagates paraxial and wide-angle Pade(1,1) optical envelopes
//      psi(x, z) through z-varying refractive index profiles n(x, z) with
//      Dirichlet, Hadley Transparent Boundary Conditions (TBC), or PML inside
//      a single Metal command buffer using exact complex tridiagonal
//      Crank-Nicolson steps (persistent simdgroup-32 register/SRAM solver for
//      nx <= 512, TG-SRAM solver up to nx <= 1024, plus global fallback).
//
//   4. Batched Split-Step Fourier Generalized Nonlinear Schrodinger Equation
//      (SSFM-GNLSE, bm_{cpu,gpu}_photonics_nlse_f32):
//      Propagates batched optical fiber pulses / WDM channels with group-
//      velocity dispersion (beta2, beta3), attenuation alpha, Kerr self-phase
//      modulation gamma, delayed Blow-Wood Raman response, and optional
//      self-steepening via half-step-merged symmetric Strang split-step
//      Fourier integration (baremetal radix-2/4 Stockham FFT in TG-SRAM +
//      exact exponential / RK4 nonlinear operator).
//
//   5. Batched 2D Photonic-Crystal Plane-Wave Expansion (PWE) Bloch Bands
//      (bm_{cpu,gpu}_photonics_pwe_f32):
//      Computes TE (H_z) and TM (E_z) normalized photonic band structures
//      omega_n(k) * a / (2*pi*c) across dense reciprocal-space k-paths from
//      the Hermitian inverse-dielectric Toeplitz-Fourier matrix via batched
//      complex Hermitian Householder tridiagonalization and compensated
//      implicit Wilkinson-shift QR eigensolves.
//
//   6. Batched Silicon Photonic Integrated Circuit (PIC) S-Matrix, Clements
//      MZI Mesh & Temporal Coupled-Mode Theory (TCMT) Ring-Resonator Engine
//      (bm_{cpu,gpu}_photonics_circuit_f32):
//      Evaluates wavelength-swept transfer functions of all-pass / add-drop
//      microring resonators, programmable N x N Clements Mach-Zehnder
//      Interferometer (MZI) unitary meshes, hybrid MZI + microring filter
//      banks, and nonlinear Kerr optical bistability cavity dynamics via
//      4-stage RK4 TCMT integration.
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid enum
//     or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE, across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.

#define BM_PHOTONICS_MAX_THREADS 16u
#define BM_PHOTONICS_SUMMARY_WORDS 8u

// Pillar 1 limits (Multilayer Optical TMM / Scattering-Matrix Stacks)
#define BM_PHOTONICS_TMM_MAX_SWEEPS 262144u
#define BM_PHOTONICS_TMM_MAX_LAYERS 512u
#define BM_PHOTONICS_TMM_SWEEP_STRIDE 4u
#define BM_PHOTONICS_TMM_FLAG_SHARED_STACK 1u
#define BM_PHOTONICS_TMM_FLAG_PER_SWEEP_THICK 2u

// Pillar 2 limits (2D Semi-Vectorial FDFD Waveguide Eigenmodes)
#define BM_PHOTONICS_MODE_MIN_NX 8u
#define BM_PHOTONICS_MODE_MAX_N 512u
#define BM_PHOTONICS_MODE_MAX_MODES 16u
#define BM_PHOTONICS_MODE_MAX_ITERS 64u
#define BM_PHOTONICS_MODE_MAX_CG 256u
#define BM_PHOTONICS_MODE_FLAG_NEUMANN_X 1u
#define BM_PHOTONICS_MODE_FLAG_NEUMANN_Y 2u
#define BM_PHOTONICS_MODE_FLAG_FIXED_ITERS 4u

// Pillar 3 limits (2D Wide-Angle Pade(1,1) Crank-Nicolson BPM)
#define BM_PHOTONICS_BPM_MAX_BATCH 16384u
#define BM_PHOTONICS_BPM_MIN_NX 16u
#define BM_PHOTONICS_BPM_MAX_NX 4096u
#define BM_PHOTONICS_BPM_MAX_STEPS 4096u
#define BM_PHOTONICS_BPM_FLAG_Z_INVARIANT 1u
#define BM_PHOTONICS_BPM_FLAG_SHARED_INDEX 2u

// Pillar 4 limits (Batched Split-Step Fourier GNLSE Fiber Optics)
#define BM_PHOTONICS_NLSE_MAX_BATCH 16384u
#define BM_PHOTONICS_NLSE_MIN_NFFT 16u
#define BM_PHOTONICS_NLSE_MAX_NFFT 4096u
#define BM_PHOTONICS_NLSE_MAX_STEPS 4096u
#define BM_PHOTONICS_NLSE_FIBER_STRIDE 6u
#define BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER 1u

// Pillar 5 limits (2D Photonic-Crystal Plane-Wave Expansion Bands)
#define BM_PHOTONICS_PWE_MAX_KPTS 32768u
#define BM_PHOTONICS_PWE_MIN_NPW 2u
#define BM_PHOTONICS_PWE_MAX_NPW 81u
#define BM_PHOTONICS_PWE_FLAG_REAL_SYM 1u

// Pillar 6 limits (Silicon PIC S-Matrix, Clements MZI Mesh & Kerr TCMT)
#define BM_PHOTONICS_CIRCUIT_MAX_SWEEPS 65536u
#define BM_PHOTONICS_CIRCUIT_MIN_PORTS 1u
#define BM_PHOTONICS_CIRCUIT_MAX_PORTS 64u
#define BM_PHOTONICS_CIRCUIT_MAX_STEPS 16384u
#define BM_PHOTONICS_CIRCUIT_FLAG_SHARED_MESH 1u
#define BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS 2u
#define BM_PHOTONICS_CIRCUIT_FLAG_CASCADE_RINGS 4u

// Execution placement for bm_gpu_photonics.
typedef enum bm_photonics_mode {
    BM_PHOTONICS_AUTO = 0,
    BM_PHOTONICS_GPU = 1,
    BM_PHOTONICS_CPU = 2,
    BM_PHOTONICS_HETERO = 3
} bm_photonics_mode;

// Polarization formulation for Pillar 2 FDFD waveguide eigenmodes.
typedef enum bm_photonics_mode_pol {
    BM_PHOTONICS_MODE_TE = 0,
    BM_PHOTONICS_MODE_TM_X = 1,
    BM_PHOTONICS_MODE_TM_Y = 2
} bm_photonics_mode_pol;

// Transverse boundary condition for Pillar 3 Padé-BPM.
typedef enum bm_photonics_bpm_bc {
    BM_PHOTONICS_BPM_BC_DIRICHLET = 0,
    BM_PHOTONICS_BPM_BC_TBC = 1,
    BM_PHOTONICS_BPM_BC_PML = 2
} bm_photonics_bpm_bc;

// Polarization formulation for Pillar 5 PWE photonic-crystal bands.
typedef enum bm_photonics_pwe_pol {
    BM_PHOTONICS_PWE_TE = 0,
    BM_PHOTONICS_PWE_TM = 1
} bm_photonics_pwe_pol;

// Circuit formulation for Pillar 6 photonic integrated circuits.
typedef enum bm_photonics_circuit_kind {
    BM_PHOTONICS_CIRCUIT_RING = 0,
    BM_PHOTONICS_CIRCUIT_MZI = 1,
    BM_PHOTONICS_CIRCUIT_KERR_TCMT = 2,
    BM_PHOTONICS_CIRCUIT_MZI_RING = 3
} bm_photonics_circuit_kind;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_photonics_buf {
    void *buf;
    size_t off;
} bm_photonics_buf;

// 1. Batched Multilayer Optical TMM / Scattering-Matrix Stacks.
// sweep_in:        [n_sweeps * 4] = {lambda (>0), theta_rad ([0, pi/2)),
//                                    pol (0.0f = TE, 1.0f = TM), n_inc (>0)}
// layer_nk_in:     [(SHARED_STACK ? 1 : n_sweeps) * n_layers * 2] = {n_j, k_j}
// layer_d_in:      [(PER_SWEEP_THICK ? n_sweeps : 1) * n_layers]  = {d_j}
//                  (layer_nk_in and layer_d_in may be NULL when n_layers == 0)
// rta_out:         [n_sweeps * 4] = {R, T, A, phase_r_rad}
// amp_out (opt):   [n_sweeps * 4] = {Re(r), Im(r), Re(t), Im(t)}
// group_delay_out (opt): [n_sweeps * 2] = {c * tau_g_r, c * tau_g_t}
//                  (exact d(phi)/d(k_vac) in the same length coordinates as
//                   lambda and d_j)
typedef struct bm_photonics_tmm_params {
    uint32_t n_sweeps; // [1, 262144]
    uint32_t n_layers; // [0, 512]
    float n_sub;       // substrate real refractive index > 0
    float k_sub;       // substrate extinction coefficient >= 0
    uint32_t threads;  // 0 = auto, <= BM_PHOTONICS_MAX_THREADS
    uint32_t flags;    // bitmask of BM_PHOTONICS_TMM_FLAG_*
} bm_photonics_tmm_params;

// 2. Single-CB 2D Semi-Vectorial FDFD Dielectric Waveguide Eigenmode Solver.
// n_in:              [ny * nx] refractive index n(x, y) > 0
// neff_out:          [n_modes] guided effective indices sorted descending
// modes_out:         [n_modes * ny * nx] orthonormal transverse profiles E_m
// metrics_out (opt): [n_modes * 4] = {beta2, confinement_gamma, a_eff, resid}
typedef struct bm_photonics_mode_params {
    uint32_t nx;               // [8, 512]
    uint32_t ny;               // [1, 512] (1 = 1D slab, >= 8 typical 2D)
    uint32_t n_modes;          // [1, 16], nx * ny >= 2 * n_modes + 4
    float dx;                  // grid spacing in x > 0
    float dy;                  // grid spacing in y > 0
    float wavelength;          // free-space wavelength > 0
    float n_core_thresh;       // 0 = auto 0.5*(n_min + n_max), else > 0
    bm_photonics_mode_pol pol; // TE, TM_X, or TM_Y
    uint32_t pml_layers;       // 0 = none, <= min(nx, ny > 1 ? ny : nx) / 4
    float pml_sigma;           // >= 0 boundary damping strength
    uint32_t max_iters;        // 0 -> 12, [1, 64]
    uint32_t cg_iters;         // 0 -> 24, [1, 256]
    float tol;                 // 0 -> 1e-5f, >= 0
    uint32_t threads;          // 0 = auto, <= BM_PHOTONICS_MAX_THREADS
    uint32_t flags;            // bitmask of BM_PHOTONICS_MODE_FLAG_*
} bm_photonics_mode_params;

// 3. Single-CB 2D Wide-Angle Pade(1,1) Crank-Nicolson Beam Propagation.
// psi_in, psi_out: [batch * nx * 2] interleaved complex envelope {re, im}
// n_in:            [(SHARED_INDEX ? 1 : batch) * (Z_INVARIANT ? 1 : n_steps) *
//                   nx] real refractive index n(x, z) > 0
// power_out (opt): [batch * n_steps] Poynting power dx * sum |psi|^2 per step
// waist_out (opt): [batch * 4] = {final_power, centroid_x, rms_width, peak_I}
typedef struct bm_photonics_bpm_params {
    uint32_t batch;          // [1, 16384]
    uint32_t nx;             // [16, 4096]
    uint32_t n_steps;        // [1, 4096]
    float dx;                // transverse spacing > 0
    float dz;                // propagation step > 0
    float wavelength;        // free-space wavelength > 0
    float n_ref;             // reference refractive index > 0
    uint32_t pade_order;     // 0 = paraxial Fresnel, 1 = wide-angle Pade(1,1)
    bm_photonics_bpm_bc bc;  // DIRICHLET, TBC, or PML
    uint32_t pml_cells;      // [0, nx / 4] when bc == PML
    float pml_sigma;         // >= 0 absorbing delta(n^2) peak when bc == PML
    uint32_t threads;        // 0 = auto, <= BM_PHOTONICS_MAX_THREADS
    uint32_t flags;          // bitmask of BM_PHOTONICS_BPM_FLAG_*
} bm_photonics_bpm_params;

// 4. Batched Split-Step Fourier GNLSE Optical Fiber Engine.
// field_in, field_out: [batch * n_fft * 2] interleaved complex A(z, t)
// fiber_in:            [(SHARED_FIBER ? 1 : batch) * 6] =
//                      {beta2, beta3, alpha (>=0), gamma, f_raman ([0,1]),
//                       tau_shock (>=0)}
// spec_out (opt):      [batch * n_fft * 2] complex DFT spectrum A_tilde(L, w)
// metrics_out (opt):   [batch * 4] = {energy, rms_t, rms_w, peak_power}
typedef struct bm_photonics_nlse_params {
    uint32_t batch;   // [1, 16384]
    uint32_t n_fft;   // power of 2 in [16, 4096]
    uint32_t n_steps; // [1, 4096]
    float dt;         // temporal sample spacing > 0
    float dz;         // longitudinal step > 0
    float raman_tau1; // 0 -> 12.2e-15f, else > 0
    float raman_tau2; // 0 -> 32.0e-15f, else > 0
    uint32_t threads; // 0 = auto, <= BM_PHOTONICS_MAX_THREADS
    uint32_t flags;   // bitmask of BM_PHOTONICS_NLSE_FLAG_*
} bm_photonics_nlse_params;

// 5. Batched 2D Photonic-Crystal Plane-Wave Expansion (PWE) Band Structure.
// k_pts_in:         [n_kpts * 2] reciprocal-space points {kx, ky}
// g_vecs_in:        [n_pw * 2] reciprocal lattice vectors {Gx, Gy}
// eps_inv_in:       [n_pw * n_pw * 2] complex Hermitian Toeplitz-Fourier
//                   inverse dielectric matrix eta_{mn} = FT(1/eps)(G_m - G_n)
// freq_out:         [n_kpts * n_bands] normalized frequencies w*a/(2*pi*c)
// eigval_out (opt): [n_kpts * n_bands] raw eigenvalues (w/c)^2
// modes_out (opt):  [n_kpts * n_bands * n_pw * 2] complex Bloch eigenvectors
typedef struct bm_photonics_pwe_params {
    uint32_t n_kpts;          // [1, 32768]
    uint32_t n_pw;            // [2, 81]
    uint32_t n_bands;         // 0 -> n_pw, [1, n_pw]
    float lattice_a;          // lattice period a > 0
    bm_photonics_pwe_pol pol; // TE (H_z) or TM (E_z)
    uint32_t threads;         // 0 = auto, <= BM_PHOTONICS_MAX_THREADS
    uint32_t flags;           // bitmask of BM_PHOTONICS_PWE_FLAG_*
} bm_photonics_pwe_params;

// 6. Batched Silicon PIC S-Matrix, Clements MZI Mesh & Kerr Cavity TCMT.
// sweep_in:
//   RING / MZI / MZI_RING: [n_sweeps] wavelengths > 0
//   KERR_TCMT:             [n_sweeps * 4] = {delta, gamma (>0), kappa (>=0),
//                                            g_kerr}
// mzi_in (MZI / MZI_RING; NULL otherwise):
//   [(SHARED_MESH ? 1 : n_sweeps) * (n_ports*(n_ports-1)/2) * 4] =
//   {theta0, phi0, disp_theta, eta in (0, 1]}
// drive_in:
//   MZI / MZI_RING (opt):  [(SHARED_MESH ? 1 : n_sweeps) * n_ports] out phases
//   KERR_TCMT (req):       [n_sweeps * n_ports * 4] =
//                          {Re(a0), Im(a0), Re(s_in), Im(s_in)}
//   RING:                  NULL
// ring_in (RING / MZI_RING; NULL otherwise):
//   [(SHARED_RINGS ? 1 : n_sweeps) * n_ports * 4] =
//   {r1 in (0, 1), r2 in (0, 1], a_loop in (0, 1], opd >= 0}
//   (r2 == 1.0f selects all-pass; r2 < 1.0f selects add-drop)
// smat_out (req):
//   MZI / MZI_RING: [n_sweeps * n_ports * n_ports * 2] complex S-matrix
//   RING:           [n_sweeps * n_ports * 4] = {Re(t_th), Im(t_th),
//                                               Re(t_dr), Im(t_dr)}
//   KERR_TCMT:      [n_sweeps * n_ports * 4] = {Re(a_T), Im(a_T),
//                                               Re(s_out), Im(s_out)}
// power_out (opt):  [n_sweeps * n_ports * 2]
//   MZI / MZI_RING: {col_norm2[p], ring_T_drop[p]}
//   RING:           {T_thru, T_drop}
//   KERR_TCMT:      {|a_T|^2, |s_out|^2}
typedef struct bm_photonics_circuit_params {
    uint32_t n_sweeps;              // [1, 65536]
    uint32_t n_ports;               // [1, 64] ([2, 64] for MZI / MZI_RING)
    uint32_t n_steps;               // [1, 16384] for KERR_TCMT; 0 otherwise
    float dt;                       // > 0 for KERR_TCMT; >= 0 otherwise
    float lambda_ref;               // > 0 for MZI / MZI_RING; >= 0 otherwise
    bm_photonics_circuit_kind kind; // RING, MZI, KERR_TCMT, or MZI_RING
    uint32_t threads;               // 0 = auto, <= BM_PHOTONICS_MAX_THREADS
    uint32_t flags;                 // bitmask of BM_PHOTONICS_CIRCUIT_FLAG_*
} bm_photonics_circuit_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback overhead.
typedef struct bm_photonics_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_photonics_info;

// ---------------------------------------------------------------------------
// Parameter Validators
// ---------------------------------------------------------------------------

bm_status bm_photonics_tmm_params_check(const bm_photonics_tmm_params *p);
bm_status bm_photonics_mode_params_check(const bm_photonics_mode_params *p);
bm_status bm_photonics_bpm_params_check(const bm_photonics_bpm_params *p);
bm_status bm_photonics_nlse_params_check(const bm_photonics_nlse_params *p);
bm_status bm_photonics_pwe_params_check(const bm_photonics_pwe_params *p);
bm_status bm_photonics_circuit_params_check(
    const bm_photonics_circuit_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_photonics_tmm_f32(
    const float *sweep_in, const float *layer_nk_in, const float *layer_d_in,
    float *rta_out, float *amp_out, float *group_delay_out,
    const bm_photonics_tmm_params *params, bm_photonics_info *info);

bm_status bm_cpu_photonics_mode_f32(
    const float *n_in, float *neff_out, float *modes_out, float *metrics_out,
    const bm_photonics_mode_params *params, bm_photonics_info *info);

bm_status bm_cpu_photonics_bpm_f32(
    const float *psi_in, const float *n_in, float *psi_out, float *power_out,
    float *waist_out, const bm_photonics_bpm_params *params,
    bm_photonics_info *info);

bm_status bm_cpu_photonics_nlse_f32(
    const float *field_in, const float *fiber_in, float *field_out,
    float *spec_out, float *metrics_out, const bm_photonics_nlse_params *params,
    bm_photonics_info *info);

bm_status bm_cpu_photonics_pwe_f32(
    const float *k_pts_in, const float *g_vecs_in, const float *eps_inv_in,
    float *freq_out, float *eigval_out, float *modes_out,
    const bm_photonics_pwe_params *params, bm_photonics_info *info);

bm_status bm_cpu_photonics_circuit_f32(
    const float *sweep_in, const float *mzi_in, const float *drive_in,
    const float *ring_in, float *smat_out, float *power_out,
    const bm_photonics_circuit_params *params, bm_photonics_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_photonics bm_gpu_photonics;

bm_status bm_gpu_photonics_create(void *device, void *queue,
                                  bm_photonics_mode mode,
                                  bm_gpu_photonics **out, char *message,
                                  size_t message_size);
void bm_gpu_photonics_free(bm_gpu_photonics *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_PHOTONICS_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_photonics_set_split(bm_gpu_photonics *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every slot, guarded against 32-bit offset
// wraparound). Pre-allocate ALL scratch (UINT32_MAX per-buffer, 4 GiB total)
// and validate ALL bounds, device matches, full overlaps, and exact PSO
// threadgroup / simdgroup limits BEFORE opening any compute encoder on cb.
//
// Optional summary buffer (BM_PHOTONICS_SUMMARY_WORDS 32-bit words = 32 bytes):
//   words[0..2] (float):    operation metrics (total / RMS / peak)
//   words[3]    (float):    status code: 0.0f = BM_OK,
//                           1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4]    (uint32_t): exact processed item count
//   words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//   words[6]    (uint32_t): max iterations used
//   words[7]    (uint32_t): auxiliary count

bm_status bm_gpu_photonics_tmm_f32_encode(
    bm_gpu_photonics *ctx, void *cb, bm_photonics_buf sweep_in,
    bm_photonics_buf layer_nk_in, bm_photonics_buf layer_d_in,
    bm_photonics_buf rta_out, bm_photonics_buf amp_out,
    bm_photonics_buf group_delay_out, bm_photonics_buf summary,
    const bm_photonics_tmm_params *params);

bm_status bm_gpu_photonics_mode_f32_encode(
    bm_gpu_photonics *ctx, void *cb, bm_photonics_buf n_in,
    bm_photonics_buf neff_out, bm_photonics_buf modes_out,
    bm_photonics_buf metrics_out, bm_photonics_buf summary,
    const bm_photonics_mode_params *params);

bm_status bm_gpu_photonics_bpm_f32_encode(
    bm_gpu_photonics *ctx, void *cb, bm_photonics_buf psi_in,
    bm_photonics_buf n_in, bm_photonics_buf psi_out,
    bm_photonics_buf power_out, bm_photonics_buf waist_out,
    bm_photonics_buf summary, const bm_photonics_bpm_params *params);

bm_status bm_gpu_photonics_nlse_f32_encode(
    bm_gpu_photonics *ctx, void *cb, bm_photonics_buf field_in,
    bm_photonics_buf fiber_in, bm_photonics_buf field_out,
    bm_photonics_buf spec_out, bm_photonics_buf metrics_out,
    bm_photonics_buf summary, const bm_photonics_nlse_params *params);

bm_status bm_gpu_photonics_pwe_f32_encode(
    bm_gpu_photonics *ctx, void *cb, bm_photonics_buf k_pts_in,
    bm_photonics_buf g_vecs_in, bm_photonics_buf eps_inv_in,
    bm_photonics_buf freq_out, bm_photonics_buf eigval_out,
    bm_photonics_buf modes_out, bm_photonics_buf summary,
    const bm_photonics_pwe_params *params);

bm_status bm_gpu_photonics_circuit_f32_encode(
    bm_gpu_photonics *ctx, void *cb, bm_photonics_buf sweep_in,
    bm_photonics_buf mzi_in, bm_photonics_buf drive_in,
    bm_photonics_buf ring_in, bm_photonics_buf smat_out,
    bm_photonics_buf power_out, bm_photonics_buf summary,
    const bm_photonics_circuit_params *params);

// Synchronous operations honoring ctx's configured bm_photonics_mode (AUTO,
// GPU, CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_PHOTONICS_CPU and BM_PHOTONICS_HETERO with BM_ERR_ARG;
// accept MTLStorageModePrivate cleanly under BM_PHOTONICS_GPU and
// BM_PHOTONICS_AUTO. Safe for concurrent callers sharing ctx.

bm_status bm_gpu_photonics_tmm_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf sweep_in,
    bm_photonics_buf layer_nk_in, bm_photonics_buf layer_d_in,
    bm_photonics_buf rta_out, bm_photonics_buf amp_out,
    bm_photonics_buf group_delay_out, const bm_photonics_tmm_params *params,
    bm_photonics_info *info);

bm_status bm_gpu_photonics_mode_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf n_in, bm_photonics_buf neff_out,
    bm_photonics_buf modes_out, bm_photonics_buf metrics_out,
    const bm_photonics_mode_params *params, bm_photonics_info *info);

bm_status bm_gpu_photonics_bpm_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf psi_in, bm_photonics_buf n_in,
    bm_photonics_buf psi_out, bm_photonics_buf power_out,
    bm_photonics_buf waist_out, const bm_photonics_bpm_params *params,
    bm_photonics_info *info);

bm_status bm_gpu_photonics_nlse_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf field_in, bm_photonics_buf fiber_in,
    bm_photonics_buf field_out, bm_photonics_buf spec_out,
    bm_photonics_buf metrics_out, const bm_photonics_nlse_params *params,
    bm_photonics_info *info);

bm_status bm_gpu_photonics_pwe_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf k_pts_in,
    bm_photonics_buf g_vecs_in, bm_photonics_buf eps_inv_in,
    bm_photonics_buf freq_out, bm_photonics_buf eigval_out,
    bm_photonics_buf modes_out, const bm_photonics_pwe_params *params,
    bm_photonics_info *info);

bm_status bm_gpu_photonics_circuit_f32(
    bm_gpu_photonics *ctx, bm_photonics_buf sweep_in, bm_photonics_buf mzi_in,
    bm_photonics_buf drive_in, bm_photonics_buf ring_in,
    bm_photonics_buf smat_out, bm_photonics_buf power_out,
    const bm_photonics_circuit_params *params, bm_photonics_info *info);

#ifdef __cplusplus
}
#endif

#endif
