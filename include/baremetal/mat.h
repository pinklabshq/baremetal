// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_MAT_H
#define BAREMETAL_MAT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal computational materials science and microstructure
// physics engine across 10-core pure normal-mode ARM64 NEON CPU, runtime-
// compiled Metal 3.1 GPU (MTLMathModeSafe), and unified-memory concurrent
// execution (BM_MAT_HETERO), with zero Apple compute framework dependencies:
//
//   1. Semi-Implicit Spectral Cahn-Hilliard Spinodal Decomposition
//      (bm_{cpu,gpu}_mat_cahn_hilliard_f32):
//      Evolves 2D/3D periodic binary-alloy concentration fields c(x, t) under
//      d_t c = M lap(f'(c) - kappa lap(c)) with double-well free energy
//      f(c) = (W/4) c^2 (1 - c)^2 (BM_MAT_CH_ASYM_01) or (W/4) (c^2 - 1)^2
//      (BM_MAT_CH_SYM_11) over S Eyre/Fourier semi-implicit steps inside a
//      single MTLCommandBuffer, preserving exact discrete mean concentration.
//
//   2. Multi-Order-Parameter Allen-Cahn Grain Growth
//      (bm_{cpu,gpu}_mat_allen_cahn_f32):
//      Evolves P non-conserved crystal orientation order parameters eta[P, nz,
//      ny, nx] on a 2D/3D periodic grid under
//      d_t eta_p = -L (-kappa lap(eta_p) - alpha eta_p + beta eta_p^3
//                      + 2 gamma eta_p sum_{q != p} eta_q^2)
//      over S explicit finite-difference steps inside a single
//      MTLCommandBuffer.
//
//   3. Single-CB FFT-Based Lippmann-Schwinger Elastic Homogenization
//      (bm_{cpu,gpu}_mat_fft_homog_f32):
//      Solves periodic mechanical equilibrium div(sigma) = 0 on a 2D plane-
//      strain (3 symmetric tensor components: xx, yy, xy) or 3D (6 components:
//      xx, yy, zz, yz, xz, xy) heterogeneous isotropic composite with voxel
//      Lame moduli (lambda(x), mu(x)) and prescribed macroscopic strain E_bar
//      via Moulinec-Suquet fixed-point (BM_MAT_HOMOG_BASIC) or preconditioned
//      Conjugate-Gradient FFT (BM_MAT_HOMOG_CG) inside a single
//      MTLCommandBuffer.
//
//   4. Batched Rate-Dependent Crystal Plasticity
//      (bm_{cpu,gpu}_mat_crystal_plast_f32):
//      Integrates B independent FCC ({111}<110>) or BCC ({110}<111>) crystal
//      grains with orientation matrices R_b in SO(3), 12 slip-system critical
//      resolved shear stresses g_b^alpha, optional initial Cauchy stress, and
//      prescribed velocity gradient L_b over S sub-steps using corotational
//      Hookean elasticity, power-law viscoplastic slip, Taylor-Voce latent
//      hardening, and exact Rodrigues SO(3) lattice rotation.
//
//   5. Embedded-Atom Method (EAM) Many-Body Metallic Potentials
//      (bm_{cpu,gpu}_mat_eam_f32):
//      Evaluates exact 2-pass spatial-cell-list periodic many-body EAM energy
//      E = sum_i F(rho_i) + (1/2) sum_{i != j} phi(r_ij) with C^1 cubic-
//      Hermite tabulated pair phi(r), electron density f(r), and embedding
//      F(rho) functions, analytic forces F_i = -grad_i E, and exact virial
//      stress tensor W_ab = (1/2) sum_{i != j} r_{ij,a} F_{ij,b}.
//
//   6. Isotropic Debye Scattering Powder X-Ray Diffraction (XRD)
//      (bm_{cpu,gpu}_mat_debye_xrd_f32):
//      Computes isotropic powder diffraction intensity
//      I(q) = sum_i f_i(q)^2 + 2 sum_{i < j} f_i(q) f_j(q) sinc(q r_ij)
//      across Q scattering wavevectors via exact direct pairwise sinc sum
//      (BM_MAT_XRD_DIRECT) or linear-interpolated pair-distance histogram plus
//      exact Fourier sinc transform (BM_MAT_XRD_HIST).
//
// Status priority:
//   - Structural / NULL / alignment / bounds / overlap / invalid enum or flag
//     errors return BM_ERR_ARG.
//   - Descriptor non-finite floats return BM_ERR_NONFINITE before checking
//     descriptor range bounds (BM_ERR_RANGE).
//   - Buffer data validation strictly prioritizes BM_ERR_NONFINITE over
//     BM_ERR_RANGE across all modes and whether info is NULL or non-NULL.

#define BM_MAT_MAX_THREADS 16u
#define BM_MAT_MAX_STEPS 8192u
#define BM_MAT_MAX_BATCH 4096u
#define BM_MAT_MIN_FFT_2D 16u
#define BM_MAT_MAX_FFT_2D 4096u
#define BM_MAT_MIN_FFT_3D 8u
#define BM_MAT_MAX_FFT_3D 256u
#define BM_MAT_MIN_AC_DIM 4u
#define BM_MAT_MAX_AC_DIM 4096u
#define BM_MAT_MAX_ORDERS 64u
#define BM_MAT_MAX_HOMOG_ITERS 1024u
#define BM_MAT_MAX_GRAINS 1048576u
#define BM_MAT_MAX_ATOMS 1048576u
#define BM_MAT_MIN_SPLINE_KNOTS 4u
#define BM_MAT_MAX_SPLINE_KNOTS 4096u
#define BM_MAT_MAX_XRD_ATOMS 262144u
#define BM_MAT_MAX_XRD_SPECIES 16u
#define BM_MAT_MAX_XRD_Q 16384u
#define BM_MAT_MIN_XRD_BINS 64u
#define BM_MAT_MAX_XRD_BINS 65536u
#define BM_MAT_SLIP_SYSTEMS 12u
#define BM_MAT_SUMMARY_FLOATS 4u

// Crystal plasticity flag: when set, vel_grad has shape [n_grains, n_steps, 9]
// giving a per-substep velocity-gradient history; when clear, vel_grad has
// shape [n_grains, 9] (constant over all sub-steps).
#define BM_MAT_CP_VEL_GRAD_PER_STEP (1u << 0)

typedef enum bm_mat_mode {
    BM_MAT_AUTO = 0,
    BM_MAT_GPU = 1,
    BM_MAT_CPU = 2,
    BM_MAT_HETERO = 3
} bm_mat_mode;

typedef enum bm_mat_ch_potential {
    BM_MAT_CH_ASYM_01 = 0,
    BM_MAT_CH_SYM_11 = 1
} bm_mat_ch_potential;

typedef enum bm_mat_homog_solver {
    BM_MAT_HOMOG_BASIC = 0,
    BM_MAT_HOMOG_CG = 1
} bm_mat_homog_solver;

typedef enum bm_mat_cp_lattice {
    BM_MAT_CP_FCC = 0,
    BM_MAT_CP_BCC = 1
} bm_mat_cp_lattice;

typedef enum bm_mat_xrd_method {
    BM_MAT_XRD_DIRECT = 0,
    BM_MAT_XRD_HIST = 1
} bm_mat_xrd_method;

// Threads (0 = every performance core; > BM_MAT_MAX_THREADS -> BM_ERR_RANGE)
// and flags (must be 0 -> else BM_ERR_ARG). Passing NULL selects defaults.
typedef struct bm_mat_params {
    uint32_t threads;
    uint32_t flags;
} bm_mat_params;

// Synchronous diagnostics filled when info != NULL. Pass NULL in timed loops
// to avoid synchronous GPU timestamp waits.
typedef struct bm_mat_info {
    uint64_t gpu_items;
    uint64_t cpu_items;
    double gpu_ns;
    double output_rms;
    double output_peak;
    double mean_conc;
    double free_energy;
    double mean_order;
    double grain_area_frac;
    double macro_stress[6];
    double eq_residual;
    double mean_equiv_stress;
    double mean_crss;
    double max_rot_orth_err;
    double total_energy;
    double virial[6];
    double max_force;
    double peak_intensity;
    double zero_q_intensity;
} bm_mat_info;

// 1. Semi-implicit spectral Cahn-Hilliard descriptor.
typedef struct bm_mat_ch_desc {
    uint32_t batch;
    uint32_t nz; // 1 for 2D; power of two in [8, 256] for 3D
    uint32_t ny; // power of two in [16, 4096] (2D) or [8, 256] (3D)
    uint32_t nx; // power of two in [16, 4096] (2D) or [8, 256] (3D)
    uint32_t n_steps;
    bm_mat_ch_potential potential;
    float dt;
    float mobility;
    float kappa;
    float well_w;
    float s_stab;
    float dx;
    float dy;
    float dz;
    uint32_t flags;
} bm_mat_ch_desc;

// 2. Multi-order-parameter Allen-Cahn grain growth descriptor.
// Field layout: [n_orders, nz, ny, nx] row-major float32.
typedef struct bm_mat_ac_desc {
    uint32_t nz; // 1 for 2D; >= 4 for 3D
    uint32_t ny;
    uint32_t nx;
    uint32_t n_orders;
    uint32_t n_steps;
    float dt;
    float mobility;
    float kappa;
    float alpha;
    float beta;
    float gamma;
    float dx;
    float dy;
    float dz;
    uint32_t flags;
} bm_mat_ac_desc;

// 3. Periodic FFT Lippmann-Schwinger elastic homogenization descriptor.
// Symmetric tensor layout:
//   2D (nz == 1): 3 planes [3, ny, nx] ordered (xx, yy, xy)
//   3D (nz > 1):  6 planes [6, nz, ny, nx] ordered (xx, yy, zz, yz, xz, xy)
// macro_strain uses symmetric tensor shear components (not engineering 2*xy).
// Setting lambda0 == 0.0f and mu0 == 0.0f selects automatic midpoint reference
// moduli 0.5 * (min + max) for optimal spectral contraction.
typedef struct bm_mat_homog_desc {
    uint32_t nz;
    uint32_t ny;
    uint32_t nx;
    uint32_t n_iters;
    bm_mat_homog_solver solver;
    float macro_strain[6];
    float lambda0;
    float mu0;
    float dx;
    float dy;
    float dz;
    uint32_t flags;
} bm_mat_homog_desc;

// 4. Batched rate-dependent crystal plasticity descriptor.
typedef struct bm_mat_cp_desc {
    uint32_t n_grains;
    uint32_t n_steps;
    bm_mat_cp_lattice lattice;
    float dt;
    float young_e;
    float poisson_nu;
    float gamma0_dot;
    float rate_sens_m;
    float h0;
    float g_sat;
    float voce_a;
    float latent_q;
    float max_slip_inc;
    uint32_t flags;
} bm_mat_cp_desc;

// 5. Embedded-Atom Method (EAM) periodic many-body interatomic descriptor.
// Tabulated uniform-grid knot arrays:
//   phi_tab[n_r]   on r in [0, r_cut]
//   rho_tab[n_r]   on r in [0, r_cut]
//   emb_tab[n_rho] on rho in [0, rho_max]
// Minimum-image periodic convention requires 2 * r_cut <= min(box_x, box_y,
// box_z).
typedef struct bm_mat_eam_desc {
    uint32_t n_atoms;
    uint32_t n_r;
    uint32_t n_rho;
    float box_x;
    float box_y;
    float box_z;
    float r_cut;
    float rho_max;
    uint32_t flags;
} bm_mat_eam_desc;

// 6. Isotropic Debye scattering powder XRD descriptor.
typedef struct bm_mat_xrd_desc {
    uint32_t n_atoms;
    uint32_t n_species;
    uint32_t n_q;
    uint32_t n_bins; // used for BM_MAT_XRD_HIST (0 = default 4096)
    bm_mat_xrd_method method;
    float r_max; // required > 0 for BM_MAT_XRD_HIST; must be finite >= 0 for
                 // DIRECT
    uint32_t flags;
} bm_mat_xrd_desc;

// ---------------------------------------------------------------------------
// Descriptor Defaults and Validation Helpers
// ---------------------------------------------------------------------------

bm_mat_ch_desc bm_mat_ch_desc_default(uint32_t batch, uint32_t nz, uint32_t ny,
                                      uint32_t nx, uint32_t n_steps,
                                      bm_mat_ch_potential potential);

bm_mat_ac_desc bm_mat_ac_desc_default(uint32_t nz, uint32_t ny, uint32_t nx,
                                      uint32_t n_orders, uint32_t n_steps);

bm_mat_homog_desc bm_mat_homog_desc_default(uint32_t nz, uint32_t ny,
                                            uint32_t nx, uint32_t n_iters,
                                            bm_mat_homog_solver solver);

bm_mat_cp_desc bm_mat_cp_desc_default(uint32_t n_grains, uint32_t n_steps,
                                      bm_mat_cp_lattice lattice);

bm_mat_eam_desc bm_mat_eam_desc_default(uint32_t n_atoms, uint32_t n_r,
                                        uint32_t n_rho, float box_len,
                                        float r_cut, float rho_max);

bm_mat_xrd_desc bm_mat_xrd_desc_default(uint32_t n_atoms, uint32_t n_species,
                                        uint32_t n_q, bm_mat_xrd_method method);

bm_status bm_mat_params_check(const bm_mat_params *params);
bm_status bm_mat_ch_desc_check(const bm_mat_ch_desc *desc);
bm_status bm_mat_ac_desc_check(const bm_mat_ac_desc *desc);
bm_status bm_mat_homog_desc_check(const bm_mat_homog_desc *desc);
bm_status bm_mat_cp_desc_check(const bm_mat_cp_desc *desc);
bm_status bm_mat_eam_desc_check(const bm_mat_eam_desc *desc);
bm_status bm_mat_xrd_desc_check(const bm_mat_xrd_desc *desc);

// ---------------------------------------------------------------------------
// CPU Engine (10-Core Pure Normal-Mode ARM64 NEON)
// ---------------------------------------------------------------------------

// Evolves c_in[batch, nz, ny, nx] -> c_out[batch, nz, ny, nx] over n_steps.
bm_status bm_cpu_mat_cahn_hilliard_f32(const bm_mat_ch_desc *desc,
                                       const float *c_in, float *c_out,
                                       const bm_mat_params *params,
                                       bm_mat_info *info);

// Evolves eta_in[n_orders, nz, ny, nx] -> eta_out[n_orders, nz, ny, nx].
bm_status bm_cpu_mat_allen_cahn_f32(const bm_mat_ac_desc *desc,
                                    const float *eta_in, float *eta_out,
                                    const bm_mat_params *params,
                                    bm_mat_info *info);

// Solves periodic Lippmann-Schwinger elastic homogenization on lambda_in and
// mu_in [nz, ny, nx], writing local strain eps_out[n_comp, nz, ny, nx],
// optional local stress sig_out[n_comp, nz, ny, nx] (NULL to omit), and
// homogenized macroscopic stress macro_sig_out[6] (trailing entries 0 in 2D).
bm_status bm_cpu_mat_fft_homog_f32(const bm_mat_homog_desc *desc,
                                   const float *lambda_in, const float *mu_in,
                                   float *eps_out, float *sig_out,
                                   float *macro_sig_out,
                                   const bm_mat_params *params,
                                   bm_mat_info *info);

// Integrates B crystal grains:
//   r_in / r_out: [B * 9] row-major SO(3) matrices
//   g_in / g_out: [B * 12] positive slip-system CRSS values
//   stress_in:    optional [B * 6] initial lab Cauchy stress (NULL = zero)
//   vel_grad:     [B * 9] or [B * S * 9] (when BM_MAT_CP_VEL_GRAD_PER_STEP)
//   stress_out:   [B * 6] final lab Cauchy stress (xx, yy, zz, yz, xz, xy)
//   dp_out:       optional [B * 6] final lab plastic stretching D^p (NULL)
bm_status bm_cpu_mat_crystal_plast_f32(
    const bm_mat_cp_desc *desc, const float *r_in, const float *g_in,
    const float *stress_in, const float *vel_grad, float *r_out, float *g_out,
    float *stress_out, float *dp_out, const bm_mat_params *params,
    bm_mat_info *info);

// Evaluates periodic 3D many-body EAM forces, per-atom energies, and optional
// virial stress tensor:
//   pos:        [N * 3] atomic coordinates (wrapped periodically into box)
//   phi_tab:    [n_r] pair potential knots on [0, r_cut]
//   rho_tab:    [n_r] atomic electron density knots on [0, r_cut]
//   emb_tab:    [n_rho] embedding energy knots on [0, rho_max]
//   force_out:  [N * 3] analytic forces (fx, fy, fz)
//   energy_out: [N] per-atom energies E_i = F(rho_i) + 0.5 sum_{j!=i} phi(r_ij)
//   virial_out: optional [6] virial tensor (Wxx, Wyy, Wzz, Wxy, Wxz, Wyz)
bm_status bm_cpu_mat_eam_f32(const bm_mat_eam_desc *desc, const float *pos,
                             const float *phi_tab, const float *rho_tab,
                             const float *emb_tab, float *force_out,
                             float *energy_out, float *virial_out,
                             const bm_mat_params *params, bm_mat_info *info);

// Computes isotropic Debye scattering powder XRD intensity I(q):
//   pos:           [N * 3] atomic coordinates
//   species:       [N] uint32_t species indices in [0, n_species - 1]
//                  (optional NULL iff n_species == 1)
//   form_factors:  [n_species * Q] scattering form factors f_s(q)
//   q_vals:        [Q] non-negative scattering wavevector magnitudes
//   intensity_out: [Q] diffraction intensity I(q)
bm_status bm_cpu_mat_debye_xrd_f32(const bm_mat_xrd_desc *desc,
                                   const float *pos, const uint32_t *species,
                                   const float *form_factors,
                                   const float *q_vals, float *intensity_out,
                                   const bm_mat_params *params,
                                   bm_mat_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and Whole-Machine HETERO Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
// id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------
//
// Buffer semantics:
//   - BM_MAT_CPU and BM_MAT_HETERO require MTLStorageModeShared buffers and
//     reject MTLStorageModePrivate buffers with BM_ERR_ARG.
//   - BM_MAT_GPU, BM_MAT_AUTO, and all composable _encode APIs accept both
//     MTLStorageModeShared and MTLStorageModePrivate buffers.
//   - All _encode byte offsets must be multiples of 4 and satisfy 32-bit range
//     bounds; all scratch is validated and reserved before opening any compute
//     encoder so a failed call leaves the caller's command buffer untouched.
//   - Optional 16-byte summary_buf on _encode receives 4 float32 values:
//     {rms, peak, primary_metric, status_code} where status_code is 0.0f
//     (BM_OK), 1.0f (BM_ERR_NONFINITE), or 2.0f (BM_ERR_RANGE).

typedef struct bm_gpu_mat bm_gpu_mat;

bm_status bm_gpu_mat_create(void *device, void *queue, bm_mat_mode mode,
                            bm_gpu_mat **out, char *message,
                            size_t message_size);
void bm_gpu_mat_free(bm_gpu_mat *ctx);

// Fixes the GPU fraction of BM_MAT_HETERO calls at gpu_frac in (0, 1), or
// restores adaptive warm-clock calibration when gpu_frac == 0.0f.
bm_status bm_gpu_mat_set_split(bm_gpu_mat *ctx, float gpu_frac);

// Synchronous GPU / AUTO / CPU / HETERO entry points (buffers at offset 0).
bm_status bm_gpu_mat_cahn_hilliard_f32(bm_gpu_mat *ctx,
                                       const bm_mat_ch_desc *desc,
                                       void *c_in_buf, void *c_out_buf,
                                       const bm_mat_params *params,
                                       bm_mat_info *info);

bm_status bm_gpu_mat_allen_cahn_f32(bm_gpu_mat *ctx, const bm_mat_ac_desc *desc,
                                    void *eta_in_buf, void *eta_out_buf,
                                    const bm_mat_params *params,
                                    bm_mat_info *info);

bm_status bm_gpu_mat_fft_homog_f32(bm_gpu_mat *ctx,
                                   const bm_mat_homog_desc *desc,
                                   void *lambda_buf, void *mu_buf,
                                   void *eps_out_buf, void *sig_out_buf,
                                   void *macro_sig_out_buf,
                                   const bm_mat_params *params,
                                   bm_mat_info *info);

bm_status bm_gpu_mat_crystal_plast_f32(
    bm_gpu_mat *ctx, const bm_mat_cp_desc *desc, void *r_in_buf, void *g_in_buf,
    void *stress_in_buf, void *vel_grad_buf, void *r_out_buf, void *g_out_buf,
    void *stress_out_buf, void *dp_out_buf, const bm_mat_params *params,
    bm_mat_info *info);

bm_status bm_gpu_mat_eam_f32(bm_gpu_mat *ctx, const bm_mat_eam_desc *desc,
                             void *pos_buf, void *phi_buf, void *rho_buf,
                             void *emb_buf, void *force_out_buf,
                             void *energy_out_buf, void *virial_out_buf,
                             const bm_mat_params *params, bm_mat_info *info);

bm_status bm_gpu_mat_debye_xrd_f32(bm_gpu_mat *ctx, const bm_mat_xrd_desc *desc,
                                   void *pos_buf, void *species_buf,
                                   void *form_factors_buf, void *q_vals_buf,
                                   void *intensity_out_buf,
                                   const bm_mat_params *params,
                                   bm_mat_info *info);

// Single-command-buffer composable encoders (zero host waits, zero completion
// handlers, per-slot MTLSharedEvent scratch recycling, pre-encoder atomicity).
bm_status bm_gpu_mat_cahn_hilliard_f32_encode(
    bm_gpu_mat *ctx, void *cb, const bm_mat_ch_desc *desc, void *c_in_buf,
    size_t c_in_off, void *c_out_buf, size_t c_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_mat_allen_cahn_f32_encode(
    bm_gpu_mat *ctx, void *cb, const bm_mat_ac_desc *desc, void *eta_in_buf,
    size_t eta_in_off, void *eta_out_buf, size_t eta_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_mat_fft_homog_f32_encode(
    bm_gpu_mat *ctx, void *cb, const bm_mat_homog_desc *desc, void *lambda_buf,
    size_t lambda_off, void *mu_buf, size_t mu_off, void *eps_out_buf,
    size_t eps_out_off, void *sig_out_buf, size_t sig_out_off,
    void *macro_sig_out_buf, size_t macro_sig_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_mat_crystal_plast_f32_encode(
    bm_gpu_mat *ctx, void *cb, const bm_mat_cp_desc *desc, void *r_in_buf,
    size_t r_in_off, void *g_in_buf, size_t g_in_off, void *stress_in_buf,
    size_t stress_in_off, void *vel_grad_buf, size_t vel_grad_off,
    void *r_out_buf, size_t r_out_off, void *g_out_buf, size_t g_out_off,
    void *stress_out_buf, size_t stress_out_off, void *dp_out_buf,
    size_t dp_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_mat_eam_f32_encode(
    bm_gpu_mat *ctx, void *cb, const bm_mat_eam_desc *desc, void *pos_buf,
    size_t pos_off, void *phi_buf, size_t phi_off, void *rho_buf,
    size_t rho_off, void *emb_buf, size_t emb_off, void *force_out_buf,
    size_t force_out_off, void *energy_out_buf, size_t energy_out_off,
    void *virial_out_buf, size_t virial_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_mat_debye_xrd_f32_encode(
    bm_gpu_mat *ctx, void *cb, const bm_mat_xrd_desc *desc, void *pos_buf,
    size_t pos_off, void *species_buf, size_t species_off,
    void *form_factors_buf, size_t form_factors_off, void *q_vals_buf,
    size_t q_vals_off, void *intensity_out_buf, size_t intensity_out_off,
    void *summary_buf, size_t summary_off);

#ifdef __cplusplus
}
#endif

#endif
