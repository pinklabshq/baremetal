// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SEMI_H
#define BAREMETAL_SEMI_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Semiconductor TCAD Device Physics, Quantum Transport
// & Computational Lithography Engine across 10-core pure normal-mode ARM64
// NEON CPU (src/cpu_semi.c), 20-core runtime-compiled Metal GPU kernels
// (src/gpu_semi.m, MTLMathModeSafe), and zero-copy unified-memory concurrent
// GPU + CPU execution (BM_SEMI_HETERO), with zero Apple compute framework
// dependencies:
//
//   1. Single-CB 2D Scharfetter-Gummel Nonlinear Drift-Diffusion (DD) Poisson
//      + Electron/Hole Continuity Solver (bm_{cpu,gpu}_semi_drift_diff_f32):
//      Solves coupled 2D semiconductor Poisson and carrier continuity equations
//      with singularity-guarded Bernoulli fluxes B(x) = x / (exp(x) - 1),
//      Shockley-Read-Hall (SRH) and Auger recombination, Caughey-Thomas
//      field-dependent mobility, and Bank-Rose damped Gummel Red-Black SOR
//      iterations inside a single Metal command buffer.
//
//   2. Batched Self-Consistent 1D Schrodinger-Poisson Quantum-Well / MOS
//      Inversion Subband Solver (bm_{cpu,gpu}_semi_schrodinger_poisson_f32):
//      Solves B independent 1D effective-mass heterostructure / MOS gate-stack
//      devices simultaneously via symmetric tridiagonal Sturm bisection +
//      shifted inverse iteration + Modified Gram-Schmidt for the lowest K
//      subband eigenpairs (E_k, phi_k), exact 2D Fermi-Dirac subband sheet
//      densities, and under-relaxed exact O(Nz) Thomas 1D Poisson iteration.
//
//   3. Batched Non-Equilibrium Green's Function (NEGF) Ballistic Quantum
//      Transport via Recursive Green's Function (bm_{cpu,gpu}_semi_negf_rgf_f32):
//      Evaluates ballistic transmission T(E), local density of states
//      LDOS(z, E), electron density n(z), and Landauer-Buttiker drain current
//      I_ds over B devices and NE energy points using exact closed-form
//      semi-infinite lead surface self-energies Sigma_L(E), Sigma_R(E) and
//      O(Nz) checkpointed complex tridiagonal RGF sweeps.
//
//   4. Single-CB 2D/3D Nonlinear Fickian Dopant Diffusion & Ion-Implantation
//      Process TCAD Solver (bm_{cpu,gpu}_semi_dopant_diff_f32):
//      Evaluates multi-energy Lindhard-Scharff-Schiott (LSS) joined-half-
//      Gaussian ion implantation profiles and advances conservative finite-
//      volume concentration-dependent diffusion d_t C = div(D(C) grad C) with
//      Fermi-level-enhanced diffusivity D(C) = D0 (1 + beta*(C/ni) +
//      gamma*(C/ni)^2) and reflecting, oxide-segregation, or constant-surface
//      boundary conditions over T steps inside a single Metal command buffer.
//
//   5. Whole-Machine Bit-Identical Philox4x32-10 Ensemble Monte Carlo (EMC)
//      Hot-Carrier Boltzmann Transport (bm_{cpu,gpu}_semi_emc_f32):
//      Simulates Np carriers over T time steps in non-parabolic alpha-Kane
//      silicon valleys under uniform or tabular electric field with acoustic,
//      two-mode detailed-balance optical intervalley phonon emission and
//      absorption, and Brooks-Herring ionized-impurity scattering via Rees
//      self-scattering rejection, producing bit-identical outputs across CPU
//      1T, 10T, Metal GPU, and BM_SEMI_HETERO.
//
//   6. Single-CB Hopkins Partially Coherent EUV/DUV Photolithography Aerial-
//      Image Simulation & Adjoint Inverse OPC (bm_{cpu,gpu}_semi_litho_opc_f32):
//      Evaluates K-mode Sum-of-Coherent-Systems (SOCS) aerial image intensity
//      I = sum_k mu_k |IFFT(H_k * FFT(M))|^2, sigmoid resist contour
//      R = sigma(alpha * (I - t_r)), and S steps of exact adjoint gradient-
//      descent Inverse Lithography / Optical Proximity Correction (OPC) mask
//      optimization inside a single Metal command buffer.
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid enum
//     or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE, across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.

#define BM_SEMI_MAX_THREADS 16u
#define BM_SEMI_SUMMARY_WORDS 8u

// Pillar 1 limits (2D Scharfetter-Gummel Drift-Diffusion)
#define BM_SEMI_DD_MIN_DIM 4u
#define BM_SEMI_DD_MAX_DIM 4096u
#define BM_SEMI_DD_MAX_CELLS 4194304u
#define BM_SEMI_DD_MAX_GUMMEL 512u
#define BM_SEMI_DD_MAX_SWEEPS 256u
#define BM_SEMI_DD_FLAG_CONST_MOB 1u

// Pillar 2 limits (1D Schrodinger-Poisson)
#define BM_SEMI_SP_MAX_BATCH 65536u
#define BM_SEMI_SP_MIN_NZ 8u
#define BM_SEMI_SP_MAX_NZ 256u
#define BM_SEMI_SP_MAX_SUBBANDS 32u
#define BM_SEMI_SP_MAX_ITERS 200u

// Pillar 3 limits (NEGF Recursive Green's Function)
#define BM_SEMI_NEGF_MAX_BATCH 16384u
#define BM_SEMI_NEGF_MAX_NE 4096u
#define BM_SEMI_NEGF_MIN_NZ 4u
#define BM_SEMI_NEGF_MAX_NZ 256u

// Pillar 4 limits (2D/3D Nonlinear Fickian Dopant Diffusion & Ion Implantation)
#define BM_SEMI_DIFF_MIN_DIM 4u
#define BM_SEMI_DIFF_MAX_XY 1024u
#define BM_SEMI_DIFF_MAX_Z 512u
#define BM_SEMI_DIFF_MAX_VOXELS 16777216u
#define BM_SEMI_DIFF_MAX_STEPS 4096u
#define BM_SEMI_DIFF_MAX_IMPLANTS 64u
#define BM_SEMI_IMPLANT_STRIDE 8u

// Pillar 5 limits (Bit-Identical Philox4x32-10 Ensemble Monte Carlo)
#define BM_SEMI_EMC_MAX_PARTICLES 4194304u
#define BM_SEMI_EMC_MAX_STEPS 4096u
#define BM_SEMI_EMC_MAX_FIELD_BINS 4096u

// Pillar 6 limits (Hopkins SOCS Photolithography & Adjoint OPC)
#define BM_SEMI_LITHO_MIN_N 16u
#define BM_SEMI_LITHO_MAX_N 2048u
#define BM_SEMI_LITHO_MAX_MODES 32u
#define BM_SEMI_LITHO_MAX_STEPS 256u
#define BM_SEMI_LITHO_FLAG_UNCLAMPED 1u

// Execution placement for bm_gpu_semi.
typedef enum bm_semi_mode {
    BM_SEMI_AUTO = 0,
    BM_SEMI_GPU = 1,
    BM_SEMI_CPU = 2,
    BM_SEMI_HETERO = 3
} bm_semi_mode;

// Boundary condition mode for Pillar 4 dopant diffusion.
typedef enum bm_semi_diff_bc {
    BM_SEMI_DIFF_BC_NEUMANN = 0,
    BM_SEMI_DIFF_BC_SEGREGATION = 1,
    BM_SEMI_DIFF_BC_DIRICHLET_Z0 = 2
} bm_semi_diff_bc;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_semi_buf {
    void *buf;
    size_t off;
} bm_semi_buf;

// 1. 2D Scharfetter-Gummel Nonlinear Drift-Diffusion parameters.
// Physical units: length in cm, potential in V, density in cm^-3, mobility in
// cm^2/(V*s), velocity in cm/s, time in s, permittivity in F/cm, charge in C.
// Zero fields use standard 300 K Silicon defaults where indicated.
typedef struct bm_semi_dd_params {
    uint32_t nx;               // [4, 4096]
    uint32_t ny;               // [4, 4096], nx * ny <= 4194304
    uint32_t n_gummel;         // [1, 512]
    uint32_t n_poisson_sweeps; // 0 -> 8, <= 256
    uint32_t n_cont_sweeps;    // 0 -> 4, <= 256
    float dx;                  // > 0 (cm)
    float dy;                  // > 0 (cm)
    float v_thermal;           // 0 -> 0.02585199f (V)
    float ni;                  // > 0 (cm^-3)
    float n_ref;               // 0 -> ni, > 0 (density normalization scale)
    float eps_si;              // 0 -> 1.03594e-12f (F/cm)
    float q_charge;            // 0 -> 1.602176634e-19f (C)
    float mu_n0;               // > 0 (cm^2/(V*s))
    float mu_p0;               // > 0 (cm^2/(V*s))
    float v_sat_n;             // 0 -> 1.07e7f (cm/s)
    float v_sat_p;             // 0 -> 8.37e6f (cm/s)
    float tau_n;               // >= 0 (s; 0 disables SRH)
    float tau_p;               // >= 0 (s; 0 disables SRH)
    float c_auger_n;           // >= 0 (cm^6/s)
    float c_auger_p;           // >= 0 (cm^6/s)
    float v_left;              // left Ohmic contact bias (V)
    float v_right;             // right Ohmic contact bias (V)
    float omega_p;             // 0 -> 1.5f, in (0, 1.95]
    float omega_c;             // 0 -> 1.0f, in (0, 1.9]
    float damp_max_vt;         // 0 -> 2.0f, in (0, 20.0]
    uint32_t threads;          // 0 = auto, <= BM_SEMI_MAX_THREADS
    uint32_t flags;            // 0 or BM_SEMI_DD_FLAG_CONST_MOB
} bm_semi_dd_params;

// 2. Batched Self-Consistent 1D Schrodinger-Poisson parameters.
// Units: z spacing in nm, energies in eV, potential psi in V, doping and
// electron density in cm^-3, subband sheet density in cm^-2.
typedef struct bm_semi_sp_params {
    uint32_t batch;      // B in [1, BM_SEMI_SP_MAX_BATCH]
    uint32_t nz;         // Nz in [8, BM_SEMI_SP_MAX_NZ]
    uint32_t n_subbands; // K in [1, min(nz, BM_SEMI_SP_MAX_SUBBANDS)]
    uint32_t n_iters;    // 0 = Schrodinger only, <= BM_SEMI_SP_MAX_ITERS
    float dz_nm;         // > 0 (nm)
    float m_eff;         // > 0 (m* / m0)
    float m_dos;         // 0 -> m_eff, > 0 (m_dos / m0)
    float g_valley;      // 0 -> 1.0f, > 0
    float eps_r;         // 0 -> 11.7f, > 0
    float temp_k;        // 0 -> 300.0f, > 0 (K)
    float e_fermi_ev;    // Fermi level (eV)
    float mix_alpha;     // 0 -> 0.35f, in (0, 1.0]
    float tol_ev;        // 0 -> 1e-6f, >= 0 (V/eV self-consistency tol)
    uint32_t threads;    // 0 = auto, <= BM_SEMI_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_semi_sp_params;

// 3. Batched NEGF Ballistic Quantum Transport (RGF) parameters.
// Units: dz_nm in nm, u_in/e_grid/mu_lr/eta_ev in eV, LDOS in eV^-1,
// density_out in nm^-1, current_out in A.
typedef struct bm_semi_negf_params {
    uint32_t batch;   // B in [1, BM_SEMI_NEGF_MAX_BATCH]
    uint32_t n_e;     // NE in [1, BM_SEMI_NEGF_MAX_NE]
    uint32_t nz;      // Nz in [4, BM_SEMI_NEGF_MAX_NZ]
    float dz_nm;      // > 0 (nm)
    float m_eff;      // > 0 (m* / m0)
    float temp_k;     // 0 -> 300.0f, > 0 (K)
    float eta_ev;     // >= 0, <= 1.0f (eV retarded broadening)
    float g_spin;     // 0 -> 2.0f, > 0 (spin * valley degeneracy)
    uint32_t threads; // 0 = auto, <= BM_SEMI_MAX_THREADS
    uint32_t flags;   // must be 0
} bm_semi_negf_params;

// 4. 2D/3D Nonlinear Fickian Dopant Diffusion & Ion Implantation parameters.
// Implants record layout (BM_SEMI_IMPLANT_STRIDE = 8 floats each):
//   [0]=dose, [1]=rp, [2]=sigma1, [3]=sigma2,
//   [4]=x_lo, [5]=x_hi, [6]=y_lo, [7]=y_hi.
// When x_hi <= x_lo (or y_hi <= y_lo), the implant spans the full axis.
typedef struct bm_semi_dopant_params {
    uint32_t nx;             // [4, 1024]
    uint32_t ny;             // [4, 1024]
    uint32_t nz;             // 1 (2D) or [2, 512] (3D)
    uint32_t n_steps;        // [0, 4096]
    uint32_t n_implants;     // [0, 64]
    bm_semi_diff_bc bc_mode; // NEUMANN, SEGREGATION, or DIRICHLET_Z0
    float dx;                // > 0
    float dy;                // > 0
    float dz;                // > 0
    float dt;                // > 0
    float d0;                // > 0 (intrinsic diffusivity)
    float beta;              // >= 0 (linear Fermi enhancement)
    float gamma;             // >= 0 (quadratic Fermi enhancement)
    float ni;                // > 0 (intrinsic density at anneal T)
    float seg_h;             // >= 0 (surface segregation transfer rate)
    float seg_m;             // 0 -> 1.0f, > 0 (segregation coefficient)
    float c_surface;         // >= 0 (surface / ambient concentration)
    uint32_t threads;        // 0 = auto, <= BM_SEMI_MAX_THREADS
    uint32_t flags;          // must be 0
} bm_semi_dopant_params;

// 5. Bit-Identical Philox4x32-10 Ensemble Monte Carlo (EMC) parameters.
// Natural semiconductor units: position in nm, wavevector k in nm^-1, time in
// fs, energy in eV, electric field in V/nm (1 kV/cm = 1e-4 V/nm), velocity in
// nm/fs (1 nm/fs = 1e6 m/s = 1e8 cm/s), scattering rates in fs^-1.
typedef struct bm_semi_emc_params {
    uint32_t n_particles;  // Np in [1, BM_SEMI_EMC_MAX_PARTICLES]
    uint32_t n_steps;      // T in [1, BM_SEMI_EMC_MAX_STEPS]
    uint32_t n_field_bins; // 0 = uniform field, else [2, 4096] tabular E_x(x)
    float dt_fs;           // > 0 (fs)
    float temp_k;          // > 0 (K)
    float m_eff;           // > 0 (m* / m0, Si ~ 0.26f)
    float alpha_kane;      // >= 0 (eV^-1, Si ~ 0.5f, 0 = parabolic)
    float efield_x;        // uniform E_x (V/nm)
    float efield_y;        // uniform E_y (V/nm)
    float efield_z;        // uniform E_z (V/nm)
    float field_len_nm;    // > 0 when n_field_bins > 0 (nm)
    float c_ac;            // >= 0 (acoustic rate prefactor fs^-1 K^-1 eV^-1/2)
    float c_op1;           // >= 0 (optical mode 1 prefactor fs^-1 eV^-1/2)
    float hw_op1_ev;       // > 0 when c_op1 > 0 (eV, default 0.019f)
    float c_op2;           // >= 0 (optical mode 2 prefactor fs^-1 eV^-1/2)
    float hw_op2_ev;       // > 0 when c_op2 > 0 (eV, default 0.063f)
    float c_imp;           // >= 0 (Brooks-Herring impurity prefactor)
    float beta_bh_nm;      // > 0 when c_imp > 0 (inverse Debye length nm^-1)
    float gamma0_fs;       // > 0 (Rees self-scattering rate ceiling fs^-1)
    uint32_t seed_lo;      // Philox4x32-10 key word 0
    uint32_t seed_hi;      // Philox4x32-10 key word 1
    uint32_t threads;      // 0 = auto, <= BM_SEMI_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_semi_emc_params;

// 6. Hopkins SOCS Photolithography & Adjoint Inverse OPC parameters.
// kernels_in layout: [n_modes * n * n * 2] interleaved complex (re, im)
// frequency-domain coherent transfer functions H_k(fy, fx).
typedef struct bm_semi_litho_params {
    uint32_t n;          // power of two in [16, 2048]
    uint32_t n_modes;    // K in [1, 32]
    uint32_t n_steps;    // S in [0, 256]
    float resist_alpha;  // > 0 (sigmoid steepness)
    float resist_thresh; // finite (resist threshold)
    float step_size;     // >= 0 (> 0 when n_steps > 0)
    float reg_lambda;    // >= 0 (Laplacian smoothness weight)
    uint32_t threads;    // 0 = auto, <= BM_SEMI_MAX_THREADS
    uint32_t flags;      // 0 (clamp [0,1]) or BM_SEMI_LITHO_FLAG_UNCLAMPED
} bm_semi_litho_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback overhead.
typedef struct bm_semi_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_semi_info;

// ---------------------------------------------------------------------------
// Parameter Validators
// ---------------------------------------------------------------------------

bm_status bm_semi_dd_params_check(const bm_semi_dd_params *p);
bm_status bm_semi_sp_params_check(const bm_semi_sp_params *p);
bm_status bm_semi_negf_params_check(const bm_semi_negf_params *p);
bm_status bm_semi_dopant_params_check(const bm_semi_dopant_params *p);
bm_status bm_semi_emc_params_check(const bm_semi_emc_params *p);
bm_status bm_semi_litho_params_check(const bm_semi_litho_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_semi_drift_diff_f32(
    const float *doping_in, const float *psi_init, const float *n_init,
    const float *p_init, const float *eps_r_in, const uint32_t *bc_mask,
    const float *bc_volt, float *psi_out, float *n_out, float *p_out,
    float *jn_out, float *jp_out, float *term_j_out,
    const bm_semi_dd_params *params, bm_semi_info *info);

bm_status bm_cpu_semi_schrodinger_poisson_f32(
    const float *v0_in, const float *doping_in, const float *bc_psi_in,
    float *eigvals_out, float *eigvecs_out, float *psi_out, float *density_out,
    float *subband_n_out, float *res_out, const bm_semi_sp_params *params,
    bm_semi_info *info);

bm_status bm_cpu_semi_negf_rgf_f32(
    const float *u_in, const float *e_grid, const float *e_weights,
    const float *mu_lr, float *trans_out, float *ldos_out, float *density_out,
    float *current_out, const bm_semi_negf_params *params, bm_semi_info *info);

bm_status bm_cpu_semi_dopant_diff_f32(
    const float *c_in, const float *implants_in, float *c_out, float *dose_out,
    const bm_semi_dopant_params *params, bm_semi_info *info);

bm_status bm_cpu_semi_emc_f32(
    const float *pos_in, const float *k_in, const float *field_tab,
    float *pos_out, float *k_out, float *vel_out, float *energy_out,
    uint32_t *scatter_out, const bm_semi_emc_params *params,
    bm_semi_info *info);

bm_status bm_cpu_semi_litho_opc_f32(
    const float *mask_in, const float *target_in, const float *kernels_in,
    const float *weights_in, float *mask_out, float *aerial_out,
    float *resist_out, float *grad_out, float *loss_out,
    const bm_semi_litho_params *params, bm_semi_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_semi bm_gpu_semi;

bm_status bm_gpu_semi_create(void *device, void *queue, bm_semi_mode mode,
                             bm_gpu_semi **out, char *message,
                             size_t message_size);
void bm_gpu_semi_free(bm_gpu_semi *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_SEMI_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_semi_set_split(bm_gpu_semi *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every slot, guarded against 32-bit offset
// wraparound). Pre-allocate ALL scratch (UINT32_MAX per-buffer, 4 GiB total)
// and validate ALL bounds, device matches, full M x M and M x N overlaps, and
// exact PSO threadgroup / simdgroup limits BEFORE opening any compute encoder
// on cb. Recycle scratch via a per-slot MTLSharedEvent pool with zero
// completion handlers.
//
// Optional summary buffer (BM_SEMI_SUMMARY_WORDS 32-bit words = 32 bytes):
//   words[0..2] (float):    operation metrics (total / RMS / peak)
//   words[3]    (float):    status code: 0.0f = BM_OK,
//                           1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4]    (uint32_t): exact processed item count
//   words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//   words[6]    (uint32_t): max iterations used
//   words[7]    (uint32_t): auxiliary count

bm_status bm_gpu_semi_drift_diff_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf doping_in, bm_semi_buf psi_init,
    bm_semi_buf n_init, bm_semi_buf p_init, bm_semi_buf eps_r_in,
    bm_semi_buf bc_mask, bm_semi_buf bc_volt, bm_semi_buf psi_out,
    bm_semi_buf n_out, bm_semi_buf p_out, bm_semi_buf jn_out,
    bm_semi_buf jp_out, bm_semi_buf term_j_out, bm_semi_buf summary,
    const bm_semi_dd_params *params);

bm_status bm_gpu_semi_schrodinger_poisson_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf v0_in, bm_semi_buf doping_in,
    bm_semi_buf bc_psi_in, bm_semi_buf eigvals_out, bm_semi_buf eigvecs_out,
    bm_semi_buf psi_out, bm_semi_buf density_out, bm_semi_buf subband_n_out,
    bm_semi_buf res_out, bm_semi_buf summary, const bm_semi_sp_params *params);

bm_status bm_gpu_semi_negf_rgf_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf u_in, bm_semi_buf e_grid,
    bm_semi_buf e_weights, bm_semi_buf mu_lr, bm_semi_buf trans_out,
    bm_semi_buf ldos_out, bm_semi_buf density_out, bm_semi_buf current_out,
    bm_semi_buf summary, const bm_semi_negf_params *params);

bm_status bm_gpu_semi_dopant_diff_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf c_in, bm_semi_buf implants_in,
    bm_semi_buf c_out, bm_semi_buf dose_out, bm_semi_buf summary,
    const bm_semi_dopant_params *params);

bm_status bm_gpu_semi_emc_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf pos_in, bm_semi_buf k_in,
    bm_semi_buf field_tab, bm_semi_buf pos_out, bm_semi_buf k_out,
    bm_semi_buf vel_out, bm_semi_buf energy_out, bm_semi_buf scatter_out,
    bm_semi_buf summary, const bm_semi_emc_params *params);

bm_status bm_gpu_semi_litho_opc_f32_encode(
    bm_gpu_semi *ctx, void *cb, bm_semi_buf mask_in, bm_semi_buf target_in,
    bm_semi_buf kernels_in, bm_semi_buf weights_in, bm_semi_buf mask_out,
    bm_semi_buf aerial_out, bm_semi_buf resist_out, bm_semi_buf grad_out,
    bm_semi_buf loss_out, bm_semi_buf summary,
    const bm_semi_litho_params *params);

// Synchronous operations honoring ctx's configured bm_semi_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_SEMI_CPU and BM_SEMI_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_SEMI_GPU and BM_SEMI_AUTO (routing
// directly to GPU even for 1-item inputs). Safe for concurrent callers sharing
// ctx.

bm_status bm_gpu_semi_drift_diff_f32(
    bm_gpu_semi *ctx, bm_semi_buf doping_in, bm_semi_buf psi_init,
    bm_semi_buf n_init, bm_semi_buf p_init, bm_semi_buf eps_r_in,
    bm_semi_buf bc_mask, bm_semi_buf bc_volt, bm_semi_buf psi_out,
    bm_semi_buf n_out, bm_semi_buf p_out, bm_semi_buf jn_out,
    bm_semi_buf jp_out, bm_semi_buf term_j_out,
    const bm_semi_dd_params *params, bm_semi_info *info);

bm_status bm_gpu_semi_schrodinger_poisson_f32(
    bm_gpu_semi *ctx, bm_semi_buf v0_in, bm_semi_buf doping_in,
    bm_semi_buf bc_psi_in, bm_semi_buf eigvals_out, bm_semi_buf eigvecs_out,
    bm_semi_buf psi_out, bm_semi_buf density_out, bm_semi_buf subband_n_out,
    bm_semi_buf res_out, const bm_semi_sp_params *params, bm_semi_info *info);

bm_status bm_gpu_semi_negf_rgf_f32(
    bm_gpu_semi *ctx, bm_semi_buf u_in, bm_semi_buf e_grid,
    bm_semi_buf e_weights, bm_semi_buf mu_lr, bm_semi_buf trans_out,
    bm_semi_buf ldos_out, bm_semi_buf density_out, bm_semi_buf current_out,
    const bm_semi_negf_params *params, bm_semi_info *info);

bm_status bm_gpu_semi_dopant_diff_f32(
    bm_gpu_semi *ctx, bm_semi_buf c_in, bm_semi_buf implants_in,
    bm_semi_buf c_out, bm_semi_buf dose_out,
    const bm_semi_dopant_params *params, bm_semi_info *info);

bm_status bm_gpu_semi_emc_f32(
    bm_gpu_semi *ctx, bm_semi_buf pos_in, bm_semi_buf k_in,
    bm_semi_buf field_tab, bm_semi_buf pos_out, bm_semi_buf k_out,
    bm_semi_buf vel_out, bm_semi_buf energy_out, bm_semi_buf scatter_out,
    const bm_semi_emc_params *params, bm_semi_info *info);

bm_status bm_gpu_semi_litho_opc_f32(
    bm_gpu_semi *ctx, bm_semi_buf mask_in, bm_semi_buf target_in,
    bm_semi_buf kernels_in, bm_semi_buf weights_in, bm_semi_buf mask_out,
    bm_semi_buf aerial_out, bm_semi_buf resist_out, bm_semi_buf grad_out,
    bm_semi_buf loss_out, const bm_semi_litho_params *params,
    bm_semi_info *info);

#ifdef __cplusplus
}
#endif

#endif
