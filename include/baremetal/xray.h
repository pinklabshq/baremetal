// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_XRAY_H
#define BAREMETAL_XRAY_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Crystallography, X-Ray/Neutron
// Diffraction, Debye Total-Scattering PDF, Powder Rietveld Refinement, 3D
// Coherent Diffraction Imaging (CDI) Phase Retrieval, Dynamical Electron
// Diffraction (Bloch-Wave), and SAXS/SANS Engine across 10-core pure
// normal-mode ARM64 NEON CPU (src/cpu_xray.c), 20-core runtime-compiled Metal
// GPU kernels (src/gpu_xray.m, MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution (BM_XRAY_HETERO), with zero Apple compute
// framework dependencies:
//
//   1. Batched Bragg Structure-Factor & Anomalous Scattering Engine
//      (bm_{cpu,gpu}_xray_sfac_f32):
//      Evaluates complex crystallographic structure factors F(h) using
//      4-Gaussian Cromer-Mann atomic form factors, anomalous dispersion
//      (f' + i f''), isotropic/anisotropic Debye-Waller attenuation, general
//      triclinic reciprocal metric tensor G*, intensity |F|^2, phase, and
//      optional crystallographic R-factor against observed |F_obs|.
//
//   2. Batched Debye Total-Scattering Equation I(Q) & Reduced PDF G(r) Engine
//      (bm_{cpu,gpu}_xray_debye_f32):
//      Evaluates isotropic Debye total scattering I(Q) with Cromer-Mann
//      scattering factors and thermal pair broadening sigma_ij via tiled
//      pair-distance summation, normalized structure function S(Q), and
//      sine Fourier transform G(r) with optional Lorch damping.
//
//   3. Batched Powder XRD Profile Synthesis & Weighted Nonlinear Least-Squares
//      Rietveld Refinement Engine (bm_{cpu,gpu}_xray_rietveld_f32):
//      Synthesizes powder diffraction profiles with exact Lorentz-polarization
//      L_p(2theta), Caglioti FWHM H^2 = U tan^2(theta) + V tan(theta) + W,
//      normalized pseudo-Voigt profiles, and Chebyshev background, plus
//      analytical-Jacobian Levenberg-Marquardt refinement of scale, zero-
//      shift, (U, V, W), mixing eta, lattice parameter, and background,
//      reporting y_calc, R_wp, chi^2, and optional analytical Jacobian.
//
//   4. Single-CB 3D Coherent Diffraction Imaging (CDI) Phase Retrieval Engine
//      (bm_{cpu,gpu}_xray_cdi3d_f32):
//      Reconstructs complex 3D object density rho(r) from far-field
//      diffraction amplitudes M(q) and binary support mask S(r) inside a
//      single MTLCommandBuffer via custom Apple-free 3D C2C FFT with ER,
//      Fienup HIO, and Luke RAAR projections, tracking Fourier error E_F and
//      support energy error E_S per iteration.
//
//   5. Batched N-Beam Dynamical Electron Diffraction (Bloch-Wave) Engine
//      (bm_{cpu,gpu}_xray_bloch_f32):
//      Solves batched N-beam Hermitian dynamical structure-matrix eigenproblems
//      A(k) C = 2 K gamma C across incident beam tilts / CBED rocking-curve
//      pixels and propagates complex diffracted amplitudes psi_g(t) and
//      Pendellosung thickness fringes |psi_g(t)|^2 to crystal thickness t.
//
//   6. Batched Small-Angle X-Ray / Neutron Scattering (SAXS / SANS) Engine
//      (bm_{cpu,gpu}_xray_saxs_f32):
//      Evaluates batched analytical intensities I(q) across monodisperse and
//      polydisperse (Schultz-Zimm, Log-Normal) spheres, core-shell spheres,
//      orientational-averaged cylinders (Gauss-Legendre), and triaxial
//      ellipsoids with exact Wertheim-Thiele Percus-Yevick hard-sphere
//      structure factor S_PY(q), Guinier R_g, and optional experimental chi^2.
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid enum
//     or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.
//
// Optional _encode summary buffer (BM_XRAY_SUMMARY_WORDS = 12 words = 48 B):
//   words[0..2]  (float):    {total_value, aux_value, output_peak}
//   words[3]     (float):    status code: 0.0f = BM_OK,
//                            1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                            3.0f = BM_ERR_MEMORY
//   words[4..7]  (uint32_t): {items_processed, aux_count, iters_used, 0}
//   words[8..9]  (float):    scaled sum-of-squares pair {ssq_sc, ssq_ss}
//   words[10]    (float):    output_rms
//   words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                            4 = MEMORY)

#define BM_XRAY_MAX_THREADS 16u
#define BM_XRAY_SUMMARY_WORDS 12u

// Pillar 1 (Bragg Structure-Factor & Anomalous Scattering)
#define BM_XRAY_SFAC_MAX_REFL 1048576u
#define BM_XRAY_SFAC_MAX_ATOMS 65536u
#define BM_XRAY_SFAC_MAX_TYPES 64u
#define BM_XRAY_SFAC_CM_STRIDE 12u
#define BM_XRAY_SFAC_ATOM_STRIDE 8u
#define BM_XRAY_SFAC_ANISO_STRIDE 8u
#define BM_XRAY_SFAC_OUT_STRIDE 4u

// Pillar 2 (Debye Total-Scattering I(Q) & Reduced PDF G(r))
#define BM_XRAY_DEBYE_MAX_ATOMS 32768u
#define BM_XRAY_DEBYE_MAX_TYPES 64u
#define BM_XRAY_DEBYE_MAX_Q 8192u
#define BM_XRAY_DEBYE_MAX_R 8192u
#define BM_XRAY_DEBYE_FLAG_LORCH 1u

// Pillar 3 (Powder XRD Profile Synthesis & Rietveld LM Refinement)
#define BM_XRAY_RIETVELD_MAX_SCANS 16384u
#define BM_XRAY_RIETVELD_MAX_PTS 16384u
#define BM_XRAY_RIETVELD_MAX_PEAKS 256u
#define BM_XRAY_RIETVELD_MAX_BG 6u
#define BM_XRAY_RIETVELD_MAX_ITERS 64u
#define BM_XRAY_RIETVELD_PARAM_STRIDE 16u
#define BM_XRAY_RIETVELD_PEAK_STRIDE 4u
#define BM_XRAY_RIETVELD_METRICS_STRIDE 4u
#define BM_XRAY_RIETVELD_FLAG_FIXED_ITERS 1u

// Pillar 4 (3D Coherent Diffraction Imaging Phase Retrieval)
#define BM_XRAY_CDI_MIN_N 4u
#define BM_XRAY_CDI_MAX_N 256u
#define BM_XRAY_CDI_MAX_VOL 16777216u
#define BM_XRAY_CDI_MAX_ITERS 512u
#define BM_XRAY_CDI_FLAG_REAL_POS 1u

// Pillar 5 (N-Beam Dynamical Electron Diffraction Bloch-Wave)
#define BM_XRAY_BLOCH_MAX_TILTS 131072u
#define BM_XRAY_BLOCH_MIN_BEAMS 2u
#define BM_XRAY_BLOCH_MAX_BEAMS 64u
#define BM_XRAY_BLOCH_MAX_THICK 64u

// Pillar 6 (Small-Angle X-Ray / Neutron Scattering SAXS / SANS)
#define BM_XRAY_SAXS_MAX_MODELS 131072u
#define BM_XRAY_SAXS_MAX_Q 8192u
#define BM_XRAY_SAXS_MAX_PD_PTS 32u
#define BM_XRAY_SAXS_MODEL_STRIDE 12u
#define BM_XRAY_SAXS_METRICS_STRIDE 4u

// Execution placement for bm_gpu_xray.
typedef enum bm_xray_mode {
    BM_XRAY_AUTO = 0,
    BM_XRAY_GPU = 1,
    BM_XRAY_CPU = 2,
    BM_XRAY_HETERO = 3
} bm_xray_mode;

// Iterative phase-retrieval projection algorithm for 3D CDI.
typedef enum bm_xray_cdi_algo {
    BM_XRAY_CDI_ER = 0,
    BM_XRAY_CDI_HIO = 1,
    BM_XRAY_CDI_RAAR = 2
} bm_xray_cdi_algo;

// Form-factor geometry for SAXS / SANS.
typedef enum bm_xray_saxs_shape {
    BM_XRAY_SAXS_SPHERE = 0,
    BM_XRAY_SAXS_CORE_SHELL = 1,
    BM_XRAY_SAXS_CYLINDER = 2,
    BM_XRAY_SAXS_ELLIPSOID = 3
} bm_xray_saxs_shape;

// Size polydispersity distribution for SAXS / SANS.
typedef enum bm_xray_saxs_pd {
    BM_XRAY_SAXS_PD_NONE = 0,
    BM_XRAY_SAXS_PD_SCHULTZ = 1,
    BM_XRAY_SAXS_PD_LOGNORMAL = 2
} bm_xray_saxs_pd;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_xray_buf {
    void *buf;
    size_t off;
} bm_xray_buf;

// 1. Batched Bragg Structure-Factor & Anomalous Scattering.
//    hkl_in:        [n_refl, 4] float {h, k, l, pad}
//    atoms_in:      [n_atoms, 8] float {x, y, z, occ (>=0), B_iso (>=0), 0,0,0}
//    atom_types_in: [n_atoms] uint32_t species indices (< n_types)
//    cm_in:         [n_types, 12] float {a1..a4, b1..b4 (>=0), c, f', f'', 0}
//    aniso_in (opt):[n_atoms, 8] float {b11, b22, b33, b12, b13, b23, 0, 0}
//                   anisotropic reciprocal Debye-Waller tensor added to B*s^2
//    f_obs_in (opt):[n_refl] float observed |F_obs| >= 0 for R-factor
//    f_out:         [n_refl, 4] float {Re(F), Im(F), |F|^2, phase_rad}
typedef struct bm_xray_sfac_params {
    uint32_t n_refl;   // [1, 1048576]
    uint32_t n_atoms;  // [1, 65536]
    uint32_t n_types;  // [1, 64]
    float g_star[6];   // SPD reciprocal metric {G*11,G*22,G*33,G*12,G*13,G*23}
    float f_scale;     // > 0 when f_obs_in != NULL (0 -> 1.0f)
    uint32_t threads;  // 0 = auto, <= BM_XRAY_MAX_THREADS
    uint32_t flags;    // reserved (must be 0)
} bm_xray_sfac_params;

// 2. Batched Debye Total-Scattering Equation I(Q) & Reduced PDF G(r).
//    atoms_in:      [n_atoms, 4] float {x, y, z, sigma_i (>=0)}
//    atom_types_in: [n_atoms] uint32_t species indices (< n_types)
//    cm_in:         [n_types, 12] float Cromer-Mann coefficients (s = Q/(4pi))
//    q_in:          [n_q] float Q >= 0 (strictly increasing when gr_out != NULL)
//    r_in (opt):    [n_r] float r >= 0 (required when gr_out != NULL)
//    iq_out:        [n_q] float isotropic Debye intensity I(Q)
//    sq_out (opt):  [n_q] float structure function S(Q)
//    gr_out (opt):  [n_r] float reduced pair distribution function G(r)
typedef struct bm_xray_debye_params {
    uint32_t n_atoms;  // [1, 32768]
    uint32_t n_types;  // [1, 64]
    uint32_t n_q;      // [1, 8192]
    uint32_t n_r;      // [0, 8192]
    uint32_t threads;  // 0 = auto, <= BM_XRAY_MAX_THREADS
    uint32_t flags;    // bitmask of BM_XRAY_DEBYE_FLAG_*
} bm_xray_debye_params;

// 3. Batched Powder XRD Profile Synthesis & Rietveld LM Refinement.
//    two_theta_in:   [n_pts] float 2theta grid in degrees in (0, 180)
//    peaks_in:       [n_peaks, 4] float {q2_ref (>0), mult_f2 (>=0), 0, 0}
//                    where d_k = a_lat / sqrt(q2_ref)
//    init_params_in: [n_scans, 16] float {S (>0), z0, U, V, W, eta in [0,1],
//                    a_lat (>0), bg0..bg5, 0, 0, 0}
//    y_obs_in (opt): [n_scans, n_pts] float observed counts (req if max_iters>0)
//    weights_in(opt):[n_scans, n_pts] float positive weights (>0); if NULL,
//                    uses 1 / max(y_obs, 1.0f)
//    y_calc_out:     [n_scans, n_pts] float synthesized / refined profile
//    params_out:     [n_scans, 16] float final parameters
//    metrics_out(opt):[n_scans, 4] float {R_wp, chi2, iters_used, converged}
//    jac_out (opt):  [n_scans, n_pts, 16] float analytical dy_calc/dp_m
typedef struct bm_xray_rietveld_params {
    uint32_t n_scans;     // [1, 16384]
    uint32_t n_pts;       // [1, 16384]
    uint32_t n_peaks;     // [1, 256]
    uint32_t n_bg;        // [0, 6]
    uint32_t max_iters;   // [0, 64] (0 = synthesis only)
    uint32_t refine_mask; // bitmask of refined params in [0, 7 + n_bg)
    float wavelength;     // > 0 (Angstrom, e.g. 1.5406f)
    float damping;        // >= 0 (0 -> 1e-3f)
    float tol;            // >= 0 (0 -> 1e-6f)
    uint32_t threads;     // 0 = auto, <= BM_XRAY_MAX_THREADS
    uint32_t flags;       // bitmask of BM_XRAY_RIETVELD_FLAG_*
} bm_xray_rietveld_params;

// 4. Single-CB 3D Coherent Diffraction Imaging (CDI) Phase Retrieval.
//    amp_in:          [nz * ny * nx] float diffraction amplitudes M(q) >= 0
//    support_in:      [nz * ny * nx] uint32_t binary support S(r) in {0, 1}
//    rho_in:          [nz * ny * nx, 2] float initial complex object rho^(0)
//    rho_out:         [nz * ny * nx, 2] float reconstructed complex object
//    errors_out (opt):[n_iters, 2] float per-iteration {E_F, E_S}
typedef struct bm_xray_cdi3d_params {
    uint32_t nx;           // power of 2 in [4, 256]
    uint32_t ny;           // power of 2 in [4, 256]
    uint32_t nz;           // power of 2 in [4, 256], nx*ny*nz <= 16777216
    uint32_t n_iters;      // [1, 512]
    bm_xray_cdi_algo algo; // ER, HIO, or RAAR
    float beta;            // feedback parameter in (0, 1] (default 0.9f)
    uint32_t threads;      // 0 = auto, <= BM_XRAY_MAX_THREADS
    uint32_t flags;        // bitmask of BM_XRAY_CDI_FLAG_*
} bm_xray_cdi3d_params;

// 5. Batched N-Beam Dynamical Electron Diffraction (Bloch-Wave).
//    sg_in:              [n_tilts, n_beams] float excitation errors s_g
//    u_mat_in:           [n_beams, n_beams, 2] complex Hermitian potential U_mn
//    thick_in:           [n_thick] float crystal thicknesses t >= 0
//    psi_out:            [n_tilts, n_thick, n_beams, 2] complex psi_g(t)
//    intensity_out (opt):[n_tilts, n_thick, n_beams] float |psi_g(t)|^2
//    gamma_out (opt):    [n_tilts, n_beams] float sorted eigenvalues gamma_j
typedef struct bm_xray_bloch_params {
    uint32_t n_tilts;       // [1, 131072]
    uint32_t n_beams;       // [2, 64]
    uint32_t n_thick;       // [1, 64]
    uint32_t incident_beam; // < n_beams (default 0)
    float k_mag;            // > 0 relativistic wavevector K = 1/lambda_rel
    uint32_t threads;       // 0 = auto, <= BM_XRAY_MAX_THREADS
    uint32_t flags;         // reserved (must be 0)
} bm_xray_bloch_params;

// 6. Batched Small-Angle X-Ray / Neutron Scattering (SAXS / SANS).
//    q_in:              [n_q] float q >= 0
//    models_in:         [n_models, 12] float {phi (>=0), delta_rho, r1 (>0),
//                       r2, r3, sld_shell, pd_sigma in [0, 0.8],
//                       eta_hs in [0, 0.68], r_hs, i_bg, 0, 0}
//    i_exp_in (opt):    [n_q] float experimental I_exp(q)
//    sigma_exp_in (opt):[n_q] float positive experimental errors (> 0)
//    iq_out:            [n_models, n_q] float I_m(q_k)
//    metrics_out (opt): [n_models, 4] float {R_g, volume_mean, S_PY(0), chi2}
typedef struct bm_xray_saxs_params {
    uint32_t n_models;        // [1, 131072]
    uint32_t n_q;             // [1, 8192]
    bm_xray_saxs_shape shape; // SPHERE, CORE_SHELL, CYLINDER, ELLIPSOID
    bm_xray_saxs_pd pd_dist;  // NONE, SCHULTZ, LOGNORMAL
    uint32_t pd_pts;          // 0 -> 15 when pd_dist != NONE, [1, 32]
    uint32_t threads;         // 0 = auto, <= BM_XRAY_MAX_THREADS
    uint32_t flags;           // reserved (must be 0)
} bm_xray_saxs_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback and extra reduction passes.
typedef struct bm_xray_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_xray_info;

// ---------------------------------------------------------------------------
// Default Constructors & Strict Parameter Validators (ARG > NONFINITE > RANGE)
// ---------------------------------------------------------------------------

bm_xray_sfac_params bm_xray_sfac_params_default(uint32_t n_refl,
                                                uint32_t n_atoms,
                                                uint32_t n_types,
                                                float a_cubic);

bm_xray_debye_params bm_xray_debye_params_default(uint32_t n_atoms,
                                                  uint32_t n_types,
                                                  uint32_t n_q, uint32_t n_r);

bm_xray_rietveld_params bm_xray_rietveld_params_default(uint32_t n_scans,
                                                        uint32_t n_pts,
                                                        uint32_t n_peaks,
                                                        uint32_t max_iters);

bm_xray_cdi3d_params bm_xray_cdi3d_params_default(uint32_t nx, uint32_t ny,
                                                  uint32_t nz, uint32_t n_iters,
                                                  bm_xray_cdi_algo algo,
                                                  float beta);

bm_xray_bloch_params bm_xray_bloch_params_default(uint32_t n_tilts,
                                                  uint32_t n_beams,
                                                  uint32_t n_thick,
                                                  float k_mag);

bm_xray_saxs_params bm_xray_saxs_params_default(uint32_t n_models, uint32_t n_q,
                                                bm_xray_saxs_shape shape,
                                                bm_xray_saxs_pd pd_dist);

bm_status bm_xray_sfac_params_check(const bm_xray_sfac_params *p);
bm_status bm_xray_debye_params_check(const bm_xray_debye_params *p);
bm_status bm_xray_rietveld_params_check(const bm_xray_rietveld_params *p);
bm_status bm_xray_cdi3d_params_check(const bm_xray_cdi3d_params *p);
bm_status bm_xray_bloch_params_check(const bm_xray_bloch_params *p);
bm_status bm_xray_saxs_params_check(const bm_xray_saxs_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_xray_sfac_f32(const float *hkl_in, const float *atoms_in,
                               const uint32_t *atom_types_in,
                               const float *cm_in, const float *aniso_in,
                               const float *f_obs_in, float *f_out,
                               const bm_xray_sfac_params *params,
                               bm_xray_info *info);

bm_status bm_cpu_xray_debye_f32(const float *atoms_in,
                                const uint32_t *atom_types_in,
                                const float *cm_in, const float *q_in,
                                const float *r_in, float *iq_out, float *sq_out,
                                float *gr_out,
                                const bm_xray_debye_params *params,
                                bm_xray_info *info);

bm_status bm_cpu_xray_rietveld_f32(const float *two_theta_in,
                                   const float *peaks_in,
                                   const float *init_params_in,
                                   const float *y_obs_in,
                                   const float *weights_in, float *y_calc_out,
                                   float *params_out, float *metrics_out,
                                   float *jac_out,
                                   const bm_xray_rietveld_params *params,
                                   bm_xray_info *info);

bm_status bm_cpu_xray_cdi3d_f32(const float *amp_in, const uint32_t *support_in,
                                const float *rho_in, float *rho_out,
                                float *errors_out,
                                const bm_xray_cdi3d_params *params,
                                bm_xray_info *info);

bm_status bm_cpu_xray_bloch_f32(const float *sg_in, const float *u_mat_in,
                                const float *thick_in, float *psi_out,
                                float *intensity_out, float *gamma_out,
                                const bm_xray_bloch_params *params,
                                bm_xray_info *info);

bm_status bm_cpu_xray_saxs_f32(const float *q_in, const float *models_in,
                               const float *i_exp_in, const float *sigma_exp_in,
                               float *iq_out, float *metrics_out,
                               const bm_xray_saxs_params *params,
                               bm_xray_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Crystallography
// Engine (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//         id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_xray bm_gpu_xray;

bm_status bm_gpu_xray_create(void *device, void *queue, bm_xray_mode mode,
                             bm_gpu_xray **out, char *message,
                             size_t message_size);
void bm_gpu_xray_free(bm_gpu_xray *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_XRAY_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_xray_set_split(bm_gpu_xray *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every slot, guarded against 32-bit offset
// wraparound). Never inspect shared input contents on CPU so upstream GPU
// kernels in the same command buffer may safely produce inputs. Validate ALL
// arguments, device ownership, bounds, pairwise overlaps, PSO invariants, and
// pre-allocate ALL scratch BEFORE opening [cb computeCommandEncoder].

bm_status bm_gpu_xray_sfac_f32_encode(bm_gpu_xray *ctx, void *cb,
                                      bm_xray_buf hkl_in, bm_xray_buf atoms_in,
                                      bm_xray_buf atom_types_in,
                                      bm_xray_buf cm_in, bm_xray_buf aniso_in,
                                      bm_xray_buf f_obs_in, bm_xray_buf f_out,
                                      bm_xray_buf summary,
                                      const bm_xray_sfac_params *params);

bm_status bm_gpu_xray_debye_f32_encode(bm_gpu_xray *ctx, void *cb,
                                       bm_xray_buf atoms_in,
                                       bm_xray_buf atom_types_in,
                                       bm_xray_buf cm_in, bm_xray_buf q_in,
                                       bm_xray_buf r_in, bm_xray_buf iq_out,
                                       bm_xray_buf sq_out, bm_xray_buf gr_out,
                                       bm_xray_buf summary,
                                       const bm_xray_debye_params *params);

bm_status bm_gpu_xray_rietveld_f32_encode(
    bm_gpu_xray *ctx, void *cb, bm_xray_buf two_theta_in, bm_xray_buf peaks_in,
    bm_xray_buf init_params_in, bm_xray_buf y_obs_in, bm_xray_buf weights_in,
    bm_xray_buf y_calc_out, bm_xray_buf params_out, bm_xray_buf metrics_out,
    bm_xray_buf jac_out, bm_xray_buf summary,
    const bm_xray_rietveld_params *params);

bm_status bm_gpu_xray_cdi3d_f32_encode(bm_gpu_xray *ctx, void *cb,
                                       bm_xray_buf amp_in,
                                       bm_xray_buf support_in,
                                       bm_xray_buf rho_in, bm_xray_buf rho_out,
                                       bm_xray_buf errors_out,
                                       bm_xray_buf summary,
                                       const bm_xray_cdi3d_params *params);

bm_status bm_gpu_xray_bloch_f32_encode(bm_gpu_xray *ctx, void *cb,
                                       bm_xray_buf sg_in, bm_xray_buf u_mat_in,
                                       bm_xray_buf thick_in,
                                       bm_xray_buf psi_out,
                                       bm_xray_buf intensity_out,
                                       bm_xray_buf gamma_out,
                                       bm_xray_buf summary,
                                       const bm_xray_bloch_params *params);

bm_status bm_gpu_xray_saxs_f32_encode(bm_gpu_xray *ctx, void *cb,
                                      bm_xray_buf q_in, bm_xray_buf models_in,
                                      bm_xray_buf i_exp_in,
                                      bm_xray_buf sigma_exp_in,
                                      bm_xray_buf iq_out,
                                      bm_xray_buf metrics_out,
                                      bm_xray_buf summary,
                                      const bm_xray_saxs_params *params);

// Synchronous operations honoring ctx's configured bm_xray_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_XRAY_CPU and BM_XRAY_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_XRAY_GPU and BM_XRAY_AUTO (routing to
// GPU whenever any buffer is private). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_xray_sfac_f32(bm_gpu_xray *ctx, bm_xray_buf hkl_in,
                               bm_xray_buf atoms_in, bm_xray_buf atom_types_in,
                               bm_xray_buf cm_in, bm_xray_buf aniso_in,
                               bm_xray_buf f_obs_in, bm_xray_buf f_out,
                               const bm_xray_sfac_params *params,
                               bm_xray_info *info);

bm_status bm_gpu_xray_debye_f32(bm_gpu_xray *ctx, bm_xray_buf atoms_in,
                                bm_xray_buf atom_types_in, bm_xray_buf cm_in,
                                bm_xray_buf q_in, bm_xray_buf r_in,
                                bm_xray_buf iq_out, bm_xray_buf sq_out,
                                bm_xray_buf gr_out,
                                const bm_xray_debye_params *params,
                                bm_xray_info *info);

bm_status bm_gpu_xray_rietveld_f32(
    bm_gpu_xray *ctx, bm_xray_buf two_theta_in, bm_xray_buf peaks_in,
    bm_xray_buf init_params_in, bm_xray_buf y_obs_in, bm_xray_buf weights_in,
    bm_xray_buf y_calc_out, bm_xray_buf params_out, bm_xray_buf metrics_out,
    bm_xray_buf jac_out, const bm_xray_rietveld_params *params,
    bm_xray_info *info);

bm_status bm_gpu_xray_cdi3d_f32(bm_gpu_xray *ctx, bm_xray_buf amp_in,
                                bm_xray_buf support_in, bm_xray_buf rho_in,
                                bm_xray_buf rho_out, bm_xray_buf errors_out,
                                const bm_xray_cdi3d_params *params,
                                bm_xray_info *info);

bm_status bm_gpu_xray_bloch_f32(bm_gpu_xray *ctx, bm_xray_buf sg_in,
                                bm_xray_buf u_mat_in, bm_xray_buf thick_in,
                                bm_xray_buf psi_out, bm_xray_buf intensity_out,
                                bm_xray_buf gamma_out,
                                const bm_xray_bloch_params *params,
                                bm_xray_info *info);

bm_status bm_gpu_xray_saxs_f32(bm_gpu_xray *ctx, bm_xray_buf q_in,
                               bm_xray_buf models_in, bm_xray_buf i_exp_in,
                               bm_xray_buf sigma_exp_in, bm_xray_buf iq_out,
                               bm_xray_buf metrics_out,
                               const bm_xray_saxs_params *params,
                               bm_xray_info *info);

#ifdef __cplusplus
}
#endif

#endif
