// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_COSMO_H
#define BAREMETAL_COSMO_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Cosmology & Astrophysics engine across
// 10-core pure normal-mode ARM64 NEON CPU (src/cpu_cosmo.c), 20-core runtime-
// compiled Metal GPU (src/gpu_cosmo.m, MTLMathModeSafe), and zero-copy
// unified-memory concurrent GPU + CPU execution (BM_COSMO_HETERO), with zero
// Apple compute framework dependencies:
//   1. Batched Curved w0-waCDM FLRW Background Cosmology, Distance-Redshift
//      Integrals (H, chi, d_M, d_L, d_A, t_L, dV/dz/dOmega) & Exact RK4 Linear
//      Structure Growth Factor D_+(z) and Growth Rate f(z) = d ln D_+ / d ln a.
//   2. Batched Mandel-Agol (2002) Quadratic Limb-Darkening Exoplanet Transit
//      Light Curves via Carlson Symmetric Elliptic Integrals (R_F, R_D, R_J),
//      Eccentric Keplerian Radial Velocity & Optional Photometric Chi-Squared.
//   3. Single-CB 3D Particle-Mesh (PM) Cosmological N-Body Gravity with
//      Periodic Cloud-in-Cell (CIC) Deposition, Custom 3D R2C/C2R FFT
//      Gravitational Poisson Solver, 2nd/4th-Order FD Force Interpolation, and
//      Symplectic Comoving Kick-Drift-Kick (KDK) Leapfrog Integration.
//   4. Batched Gravitational Lensing Deflection, Convergence, Shear, Inverse
//      Jacobian Determinant & Microlensing Magnification Maps supporting
//      Arbitrary Superpositions of Point-Mass / Binary Lenses, Singular
//      Isothermal Ellipsoids (SIE), and Analytical NFW Halos + External Shear.
//   5. Batched Eisenstein-Hu (1998) Baryonic+CDM BAO Matter Power Spectrum
//      P(k, z) Normalized to sigma_8, Limber Tomographic Cosmic-Shear /
//      Galaxy-Clustering Angular Power Spectra C_ell^{ij}, and Spherical-Bessel
//      j_0 / j_2 2-Point Correlation Functions xi_0(r), xi_2(r).
//   6. Batched Stellar Structure Polytropes (n in [0, 5]) &
//      Relativistic Chandrasekhar White-Dwarf Hydrostatic ODEs (RK4 + Hermite/
//      Newton Surface Polishing) and Gray Milne-Eddington / Feautrier
//      Radiative Transfer Atmospheres I(tau = 0, mu).
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_COSMO_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): iterations / steps
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_COSMO_MAX_THREADS 16u
#define BM_COSMO_SUMMARY_WORDS 12u

#define BM_COSMO_C_KMS 299792.458
#define BM_COSMO_TH100_GYR 9.777922216807891
#define BM_COSMO_MCH0_MSUN 5.836

#define BM_COSMO_MAX_FLRW_Z 2048u
#define BM_COSMO_MAX_TRANSIT_TIMES 16384u
#define BM_COSMO_MIN_PM3D_N 8u
#define BM_COSMO_MAX_PM3D_N 128u
#define BM_COSMO_MAX_PM3D_STEPS 4096u
#define BM_COSMO_MAX_LENSES 1024u
#define BM_COSMO_MIN_PK_K 8u
#define BM_COSMO_MAX_PK_K 4096u
#define BM_COSMO_MAX_PK_ELL 1024u
#define BM_COSMO_MAX_PK_BINS 8u
#define BM_COSMO_MAX_PK_Z 256u
#define BM_COSMO_MAX_PK_R 1024u
#define BM_COSMO_MIN_STELLAR_STEPS 16u
#define BM_COSMO_MAX_STELLAR_STEPS 4096u
#define BM_COSMO_MAX_STELLAR_MU 256u
#define BM_COSMO_MIN_STELLAR_TAU 8u
#define BM_COSMO_MAX_STELLAR_TAU 128u

// Execution placement for bm_gpu_cosmo.
typedef enum bm_cosmo_mode {
    BM_COSMO_AUTO = 0,
    BM_COSMO_GPU = 1,
    BM_COSMO_CPU = 2,
    BM_COSMO_HETERO = 3
} bm_cosmo_mode;

// Gravitational lens component types encoded in lenses_in[l * 8 + 0].
typedef enum bm_cosmo_lens_type {
    BM_COSMO_LENS_POINT = 0, // Point-mass / Schwarzschild / binary microlens
    BM_COSMO_LENS_SIE = 1,   // Singular Isothermal Ellipsoid (KSB / Keeton)
    BM_COSMO_LENS_NFW = 2    // Analytical spherical NFW dark-matter halo
} bm_cosmo_lens_type;

// Stellar hydrostatic model types encoded in models_in[m * 8 + 0].
typedef enum bm_cosmo_stellar_type {
    BM_COSMO_STELLAR_LANE_EMDEN = 0,    // Classical Emden polytrope
    BM_COSMO_STELLAR_CHANDRASEKHAR = 1  // Relativistic Chandrasekhar white dwarf
} bm_cosmo_stellar_type;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_cosmo_buf {
    void *buf;
    size_t off;
} bm_cosmo_buf;

// 1. Batched Curved w0-waCDM FLRW Background Cosmology & Linear Structure Growth.
//    models_in:       [n_models, 6] float {omega_m, omega_de, omega_r, w0, wa, h}
//                     with omega_m >= 0, omega_r >= 0, h > 0, E^2(z) > 0.
//    z_grid_in:       [n_z] float ascending redshifts 0 <= z_0 <= ... <= z_{Nz-1}.
//    dist_out:        [n_models, n_z, 8] float:
//                       0: H(z) [km/s/Mpc]
//                       1: chi(z) comoving radial distance [Mpc]
//                       2: d_M(z) transverse comoving distance [Mpc]
//                       3: d_L(z) luminosity distance [Mpc] = (1+z) d_M(z)
//                       4: d_A(z) angular diameter distance [Mpc] = d_M(z)/(1+z)
//                       5: t_L(z) lookback time [Gyr]
//                       6: dV/(dz dOmega) comoving volume element [Mpc^3/sr]
//                       7: D_+(z) normalized linear growth factor (D_+(0) = 1)
//    growth_rate_out (optional): [n_models, n_z] float f(z) = d ln D_+ / d ln a.
typedef struct bm_cosmo_flrw_params {
    uint32_t n_models; // B >= 1
    uint32_t n_z;      // N_z in [1, BM_COSMO_MAX_FLRW_Z]
    uint32_t threads;  // 0 = auto, <= BM_COSMO_MAX_THREADS
    uint32_t flags;    // must be 0
} bm_cosmo_flrw_params;

// 2. Batched Mandel-Agol Quadratic Limb-Darkening Exoplanet Transit & Keplerian RV.
//    models_in:    [n_models, 12] float:
//                    0: t0 (mid-transit epoch)
//                    1: period P > 0
//                    2: rp_rs = R_p / R_* > 0
//                    3: a_rs = a / R_* > 0
//                    4: inc_rad in [0, pi]
//                    5: ecc in [0, 0.99]
//                    6: omega_rad (argument of periastron)
//                    7: u1 (linear quadratic limb-darkening coeff)
//                    8: u2 (quadratic limb-darkening coeff; 1 - u1/3 - u2/6 > 0)
//                    9: k_rv (RV semi-amplitude)
//                   10: gamma_rv (systemic RV)
//                   11: f0_base (out-of-transit baseline flux > 0)
//    times_in:     [n_times] float observation cadences.
//    obs_flux_in (optional, required if chi2_out != NULL):  [n_times] float.
//    obs_sigma_in (optional, required if chi2_out != NULL): [n_times] float > 0.
//    flux_out:     [n_models, n_times] float transit light curve F(t).
//    rv_out (optional):   [n_models, n_times] float Keplerian RV v_r(t).
//    chi2_out (optional): [n_models] float photometric chi-squared.
typedef struct bm_cosmo_transit_params {
    uint32_t n_models; // B >= 1
    uint32_t n_times;  // N_t in [1, BM_COSMO_MAX_TRANSIT_TIMES]
    uint32_t threads;  // 0 = auto, <= BM_COSMO_MAX_THREADS
    uint32_t flags;    // must be 0
} bm_cosmo_transit_params;

// 3. Single-CB 3D Particle-Mesh (PM) Cosmological N-Body Gravity & KDK Leapfrog.
//    pos_mass_in:  [n_particles, 4] float {x, y, z, mass} with mass > 0.
//    vel_in:       [n_particles, 3] float canonical momentum p = a^2 dx/dt.
//    pos_mass_out: [n_particles, 4] float updated {x, y, z, mass} in [0, L)^3.
//    vel_out:      [n_particles, 3] float updated canonical momentum p.
//    rho_out (optional): [grid_n, grid_n, grid_n] float final cell density rho.
//    phi_out (optional): [grid_n, grid_n, grid_n] float final potential Phi.
typedef struct bm_cosmo_pm3d_params {
    uint32_t grid_n;      // power of 2 in [8, 128]
    uint32_t n_particles; // N_p >= 1
    uint32_t n_steps;     // KDK steps in [1, BM_COSMO_MAX_PM3D_STEPS]
    uint32_t fd_order;    // force FD order: 2 or 4 (default 4)
    float box_size;       // periodic box length L > 0
    float a_start;        // initial scale factor a_0 > 0
    float a_end;          // final scale factor a_1 > a_0
    float omega_m;        // matter density parameter Omega_m > 0
    float omega_de;       // dark energy density parameter Omega_de >= 0
    float h0;             // Hubble constant H_0 > 0 in consistent code dimensions
    uint32_t threads;     // 0 = auto, <= BM_COSMO_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_cosmo_pm3d_params;

// 4. Batched Gravitational Lensing Deflection, Shear, Convergence & Magnification.
//    theta_in:    [n_pixels, 2] float image-plane coordinates (theta_1, theta_2).
//    lenses_in:   [n_lenses, 8] float per lens component:
//                   0: type (0 = POINT, 1 = SIE, 2 = NFW)
//                   1: x0 center
//                   2: y0 center
//                   3: strength (> 0: theta_E for POINT/SIE, kappa_s for NFW)
//                   4: scale (r_c >= 0 for POINT; q in [1e-4, 1] for SIE;
//                             theta_s > 0 for NFW)
//                   5: phi_rad orientation angle (SIE)
//                   6: core_rad >= 0 core softening radius (SIE)
//                   7: reserved (finite)
//    alpha_out:   [n_pixels, 2] float deflection vector (alpha_1, alpha_2).
//    lensing_out: [n_pixels, 4] float {kappa, gamma1, gamma2, mu}.
//    det_a_out (optional): [n_pixels] float inverse magnification Jacobian
//                          det(A) = (1 - kappa)^2 - gamma1^2 - gamma2^2.
typedef struct bm_cosmo_lensing_params {
    uint32_t n_pixels;  // N_px >= 1
    uint32_t n_lenses;  // N_L in [1, BM_COSMO_MAX_LENSES]
    float gamma_ext1;   // external shear component 1
    float gamma_ext2;   // external shear component 2
    float kappa_ext;    // external convergence sheet
    float eps_reg;      // singularity floor >= 0 (default 1e-12)
    float crit_thresh;  // critical-curve threshold > 0 for |det A| (default 0.05)
    uint32_t threads;   // 0 = auto, <= BM_COSMO_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_cosmo_lensing_params;

// 5. Batched Eisenstein-Hu BAO Power Spectrum P(k), Limber C_ell & xi_0/xi_2(r).
//    models_in:  [n_models, 8] float:
//                  {omega_m, omega_b, h, n_s, sigma_8, t_cmb, z_eval, omega_de}
//                with omega_m > omega_b > 0, h > 0, sigma_8 > 0, t_cmb > 0,
//                z_eval >= 0, omega_de >= 0.
//    k_grid_in:  [n_k] float strictly increasing positive k [h/Mpc].
//    ell_grid_in (optional, required if cl_out != NULL): [n_ell] float > 0.
//    z_chi_in    (optional, required if cl_out != NULL): [n_z_limber] float > 0,
//                strictly increasing.
//    w_kern_in   (optional, required if cl_out != NULL): [n_bins, n_z_limber].
//    r_grid_in   (optional, required if xi_out != NULL): [n_r] float > 0 [Mpc/h].
//    pk_out:     [n_models, n_k] float normalized P(k, z_eval) [(Mpc/h)^3].
//    tk_out (optional): [n_models, n_k] float Eisenstein-Hu T(k).
//    cl_out (optional): [n_models, n_pairs, n_ell] float upper-triangular C_ell^{ij}
//                       where n_pairs = n_bins * (n_bins + 1) / 2.
//    xi_out (optional): [n_models, 2, n_r] float {xi_0(r), xi_2(r)}.
typedef struct bm_cosmo_pk_cl_params {
    uint32_t n_models;     // B >= 1
    uint32_t n_k;          // N_k in [8, BM_COSMO_MAX_PK_K]
    uint32_t n_ell;        // N_ell in [0, BM_COSMO_MAX_PK_ELL]
    uint32_t n_bins;       // N_bins in [0, BM_COSMO_MAX_PK_BINS]
    uint32_t n_z_limber;   // N_z in [0, BM_COSMO_MAX_PK_Z] (>= 2 if cl_out != NULL)
    uint32_t n_r;          // N_r in [0, BM_COSMO_MAX_PK_R]
    float r8_mpc_h;        // top-hat normalization radius > 0 (default 8.0)
    float damping_alpha;   // optional exp(-alpha * k) UV damping >= 0 for xi(r)
    uint32_t threads;      // 0 = auto, <= BM_COSMO_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_cosmo_pk_cl_params;

// 6. Batched Stellar Structure Emden / Chandrasekhar Polytropes & Gray
//    Milne-Eddington / Feautrier Radiative Transfer Atmospheres.
//    models_in:  [n_models, 8] float:
//                  0: mode (0 = LANE_EMDEN, 1 = CHANDRASEKHAR)
//                  1: n_poly in [0, 5] (used when mode == 0)
//                  2: y0_rel > 1 (central relativistic parameter when mode == 1)
//                  3: mu_e > 0 (mean molecular weight per electron)
//                  4: xi_max > 0 (integration domain upper bound)
//                  5: source_scale > 0 (surface source amplitude B_0)
//                  6: albedo_omega in [0, 1) (coherent scattering albedo)
//                  7: b_grad >= 0 (linear thermal gradient beta; 1.5 = Eddington)
//    mu_grid_in (optional, required if intensity_out != NULL):
//                [n_mu] float emergent cosines mu in (0, 1].
//    struct_out: [n_models, 8] float:
//                  0: xi_1 (surface radius, or xi_max if unbounded)
//                  1: theta_end (0 at surface, or theta(xi_max) for n = 5)
//                  2: dtheta_1 (surface derivative theta'(xi_1))
//                  3: mass_dimless (-xi_1^2 theta'(xi_1))
//                  4: rho_c_over_bar (-xi_1 / (3 theta'(xi_1)))
//                  5: binding_coeff (-Omega_grav / (G M^2 / R) = 3/(5-n))
//                  6: mass_phys_msun (Chandrasekhar M_WD in M_sun, prop mu_e^-2)
//                  7: hydro_resid (interior hydrostatic equilibrium residual)
//    profile_out   (optional): [n_models, n_steps + 1] float radial theta(xi_k).
//    intensity_out (optional): [n_models, n_mu] float emergent I(tau = 0, mu).
typedef struct bm_cosmo_stellar_params {
    uint32_t n_models; // B >= 1
    uint32_t n_steps;  // RK4 steps in [16, BM_COSMO_MAX_STELLAR_STEPS]
    uint32_t n_mu;     // N_mu in [0, BM_COSMO_MAX_STELLAR_MU]
    uint32_t n_tau;    // optical-depth grid in [8, 128] (default 32)
    float tau_max;     // maximum atmosphere optical depth > 0 (default 20.0)
    uint32_t threads;  // 0 = auto, <= BM_COSMO_MAX_THREADS
    uint32_t flags;    // must be 0
} bm_cosmo_stellar_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback and extra reduction passes.
typedef struct bm_cosmo_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_cosmo_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_cosmo_flrw_params bm_cosmo_flrw_params_default(uint32_t n_models,
                                                  uint32_t n_z);

bm_cosmo_transit_params bm_cosmo_transit_params_default(uint32_t n_models,
                                                        uint32_t n_times);

bm_cosmo_pm3d_params bm_cosmo_pm3d_params_default(uint32_t grid_n,
                                                  uint32_t n_particles,
                                                  uint32_t n_steps,
                                                  float box_size, float a_start,
                                                  float a_end);

bm_cosmo_lensing_params bm_cosmo_lensing_params_default(uint32_t n_pixels,
                                                        uint32_t n_lenses);

bm_cosmo_pk_cl_params bm_cosmo_pk_cl_params_default(uint32_t n_models,
                                                    uint32_t n_k,
                                                    uint32_t n_ell,
                                                    uint32_t n_bins,
                                                    uint32_t n_z_limber,
                                                    uint32_t n_r);

bm_cosmo_stellar_params bm_cosmo_stellar_params_default(uint32_t n_models,
                                                        uint32_t n_steps,
                                                        uint32_t n_mu);

bm_status bm_cosmo_flrw_params_check(const bm_cosmo_flrw_params *p);
bm_status bm_cosmo_transit_params_check(const bm_cosmo_transit_params *p);
bm_status bm_cosmo_pm3d_params_check(const bm_cosmo_pm3d_params *p);
bm_status bm_cosmo_lensing_params_check(const bm_cosmo_lensing_params *p);
bm_status bm_cosmo_pk_cl_params_check(const bm_cosmo_pk_cl_params *p);
bm_status bm_cosmo_stellar_params_check(const bm_cosmo_stellar_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_cosmo_flrw_f32(const float *models_in, const float *z_grid_in,
                                float *dist_out, float *growth_rate_out,
                                const bm_cosmo_flrw_params *params,
                                bm_cosmo_info *info);

bm_status bm_cpu_cosmo_transit_f32(const float *models_in,
                                   const float *times_in,
                                   const float *obs_flux_in,
                                   const float *obs_sigma_in, float *flux_out,
                                   float *rv_out, float *chi2_out,
                                   const bm_cosmo_transit_params *params,
                                   bm_cosmo_info *info);

bm_status bm_cpu_cosmo_pm3d_f32(const float *pos_mass_in, const float *vel_in,
                                float *pos_mass_out, float *vel_out,
                                float *rho_out, float *phi_out,
                                const bm_cosmo_pm3d_params *params,
                                bm_cosmo_info *info);

bm_status bm_cpu_cosmo_lensing_f32(const float *theta_in,
                                   const float *lenses_in, float *alpha_out,
                                   float *lensing_out, float *det_a_out,
                                   const bm_cosmo_lensing_params *params,
                                   bm_cosmo_info *info);

bm_status bm_cpu_cosmo_pk_cl_f32(const float *models_in, const float *k_grid_in,
                                 const float *ell_grid_in,
                                 const float *z_chi_in, const float *w_kern_in,
                                 const float *r_grid_in, float *pk_out,
                                 float *tk_out, float *cl_out, float *xi_out,
                                 const bm_cosmo_pk_cl_params *params,
                                 bm_cosmo_info *info);

bm_status bm_cpu_cosmo_stellar_f32(const float *models_in,
                                   const float *mu_grid_in, float *struct_out,
                                   float *profile_out, float *intensity_out,
                                   const bm_cosmo_stellar_params *params,
                                   bm_cosmo_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Cosmology Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_cosmo bm_gpu_cosmo;

bm_status bm_gpu_cosmo_create(void *device, void *queue, bm_cosmo_mode mode,
                              bm_gpu_cosmo **out, char *message,
                              size_t message_size);
void bm_gpu_cosmo_free(bm_gpu_cosmo *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_COSMO_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f.
bm_status bm_gpu_cosmo_set_split(bm_gpu_cosmo *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// overlaps, PSO invariants, and pre-allocate ALL scratch buffers BEFORE
// opening a compute encoder.

bm_status bm_gpu_cosmo_flrw_f32_encode(bm_gpu_cosmo *ctx, void *cb,
                                       bm_cosmo_buf models_in,
                                       bm_cosmo_buf z_grid_in,
                                       bm_cosmo_buf dist_out,
                                       bm_cosmo_buf growth_rate_out,
                                       bm_cosmo_buf summary,
                                       const bm_cosmo_flrw_params *params);

bm_status bm_gpu_cosmo_transit_f32_encode(
    bm_gpu_cosmo *ctx, void *cb, bm_cosmo_buf models_in, bm_cosmo_buf times_in,
    bm_cosmo_buf obs_flux_in, bm_cosmo_buf obs_sigma_in, bm_cosmo_buf flux_out,
    bm_cosmo_buf rv_out, bm_cosmo_buf chi2_out, bm_cosmo_buf summary,
    const bm_cosmo_transit_params *params);

bm_status bm_gpu_cosmo_pm3d_f32_encode(bm_gpu_cosmo *ctx, void *cb,
                                       bm_cosmo_buf pos_mass_in,
                                       bm_cosmo_buf vel_in,
                                       bm_cosmo_buf pos_mass_out,
                                       bm_cosmo_buf vel_out,
                                       bm_cosmo_buf rho_out,
                                       bm_cosmo_buf phi_out,
                                       bm_cosmo_buf summary,
                                       const bm_cosmo_pm3d_params *params);

bm_status bm_gpu_cosmo_lensing_f32_encode(
    bm_gpu_cosmo *ctx, void *cb, bm_cosmo_buf theta_in, bm_cosmo_buf lenses_in,
    bm_cosmo_buf alpha_out, bm_cosmo_buf lensing_out, bm_cosmo_buf det_a_out,
    bm_cosmo_buf summary, const bm_cosmo_lensing_params *params);

bm_status bm_gpu_cosmo_pk_cl_f32_encode(
    bm_gpu_cosmo *ctx, void *cb, bm_cosmo_buf models_in, bm_cosmo_buf k_grid_in,
    bm_cosmo_buf ell_grid_in, bm_cosmo_buf z_chi_in, bm_cosmo_buf w_kern_in,
    bm_cosmo_buf r_grid_in, bm_cosmo_buf pk_out, bm_cosmo_buf tk_out,
    bm_cosmo_buf cl_out, bm_cosmo_buf xi_out, bm_cosmo_buf summary,
    const bm_cosmo_pk_cl_params *params);

bm_status bm_gpu_cosmo_stellar_f32_encode(
    bm_gpu_cosmo *ctx, void *cb, bm_cosmo_buf models_in,
    bm_cosmo_buf mu_grid_in, bm_cosmo_buf struct_out, bm_cosmo_buf profile_out,
    bm_cosmo_buf intensity_out, bm_cosmo_buf summary,
    const bm_cosmo_stellar_params *params);

// Synchronous operations honoring ctx's configured bm_cosmo_mode. Strictly
// reject MTLStorageModePrivate on EVERY active buffer slot under CPU and
// HETERO modes with BM_ERR_ARG; accept private buffers under GPU and AUTO.

bm_status bm_gpu_cosmo_flrw_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf models_in,
                                bm_cosmo_buf z_grid_in, bm_cosmo_buf dist_out,
                                bm_cosmo_buf growth_rate_out,
                                const bm_cosmo_flrw_params *params,
                                bm_cosmo_info *info);

bm_status bm_gpu_cosmo_transit_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf models_in,
                                   bm_cosmo_buf times_in,
                                   bm_cosmo_buf obs_flux_in,
                                   bm_cosmo_buf obs_sigma_in,
                                   bm_cosmo_buf flux_out, bm_cosmo_buf rv_out,
                                   bm_cosmo_buf chi2_out,
                                   const bm_cosmo_transit_params *params,
                                   bm_cosmo_info *info);

bm_status bm_gpu_cosmo_pm3d_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf pos_mass_in,
                                bm_cosmo_buf vel_in, bm_cosmo_buf pos_mass_out,
                                bm_cosmo_buf vel_out, bm_cosmo_buf rho_out,
                                bm_cosmo_buf phi_out,
                                const bm_cosmo_pm3d_params *params,
                                bm_cosmo_info *info);

bm_status bm_gpu_cosmo_lensing_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf theta_in,
                                   bm_cosmo_buf lenses_in,
                                   bm_cosmo_buf alpha_out,
                                   bm_cosmo_buf lensing_out,
                                   bm_cosmo_buf det_a_out,
                                   const bm_cosmo_lensing_params *params,
                                   bm_cosmo_info *info);

bm_status bm_gpu_cosmo_pk_cl_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf models_in,
                                 bm_cosmo_buf k_grid_in,
                                 bm_cosmo_buf ell_grid_in,
                                 bm_cosmo_buf z_chi_in, bm_cosmo_buf w_kern_in,
                                 bm_cosmo_buf r_grid_in, bm_cosmo_buf pk_out,
                                 bm_cosmo_buf tk_out, bm_cosmo_buf cl_out,
                                 bm_cosmo_buf xi_out,
                                 const bm_cosmo_pk_cl_params *params,
                                 bm_cosmo_info *info);

bm_status bm_gpu_cosmo_stellar_f32(bm_gpu_cosmo *ctx, bm_cosmo_buf models_in,
                                   bm_cosmo_buf mu_grid_in,
                                   bm_cosmo_buf struct_out,
                                   bm_cosmo_buf profile_out,
                                   bm_cosmo_buf intensity_out,
                                   const bm_cosmo_stellar_params *params,
                                   bm_cosmo_info *info);

#ifdef __cplusplus
}
#endif

#endif
