// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GR_H
#define BAREMETAL_GR_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Numerical Relativity & Gravitational-Wave
// Astrophysics engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_gr.c), 20-core runtime-compiled Metal GPU (src/gpu_gr.m,
// MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (BM_GR_HETERO), with zero Apple compute framework dependencies:
//   1. Whole-Machine Kerr Black-Hole Null Geodesic Ray-Tracing & Novikov-
//      Thorne Relativistic Accretion-Disk Imaging (Boyer-Lindquist Mino-time
//      RK4 Hamiltonian integration preserving H = 0, L_z, and Carter Q,
//      horizon capture, equatorial disk crossings, redshift g, and I_obs).
//   2. Single-CB 3D 3+1 BSSNOK Vacuum Einstein Evolution & Hamiltonian /
//      Momentum Constraints (24 conformal-traceless + 1+log Bona-Masso +
//      hyperbolic Gamma-driver fields, 4th-order centered FD, 4th-order
//      Kreiss-Oliger dissipation, RK4, algebraic det(g_tilde) = 1 and
//      tr(A_tilde) = 0 enforcement, and H / M_i constraint evaluation).
//   3. Whole-Machine 3.5PN TaylorT4 Binary Inspiral & Gravitational-Wave
//      Strain Template Bank (RK4 integration of orbital velocity x(t) and
//      phase Phi(t) up to ISCO with aligned-spin corrections and PN
//      amplitude harmonics h_+(t), h_x(t)).
//   4. Single-CB Batched LIGO/Virgo Gravitational-Wave Matched-Filter Complex
//      SNR & p-Bin Allen Chi-Squared Veto Search (baremetal power-of-2
//      Stockham FFTs, optimal template normalization sigma_k, peak SNR and
//      coalescence index detection, and exact discrete-band Allen chi^2_r).
//   5. Whole-Machine Tolman-Oppenheimer-Volkoff (TOV) Relativistic Neutron-
//      Star Structure & Tidal Deformability k_2 / Lambda EOS Sweep (coupled
//      dP/dr, dm/dr, dnu/dr, and Hinderer dy/dr ODEs for incompressible and
//      polytropic / piecewise-polytropic equations of state).
//   6. Single-CB 1D/2D Valencia General-Relativistic Hydrodynamics (GRHD)
//      Finite-Volume Solver (ideal-gas Gamma-law EOS, MUSCL-Hancock minmod
//      reconstruction, exact relativistic characteristic wave speeds, HLLE
//      Riemann fluxes, SSP-RK2 stepping, and safeguarded bracketed Newton-
//      Raphson conservative-to-primitive recovery up to Lorentz factor W = 50).
//
// All physical quantities use geometric scaling (G = c = 1).
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_GR_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): iterations / steps
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_GR_MAX_THREADS 16u
#define BM_GR_BSSN_FIELDS 24u
#define BM_GR_MAX_BSSN_DIM 256u
#define BM_GR_MAX_KERR_STEPS 16384u
#define BM_GR_MAX_PN_ORDER 7u
#define BM_GR_MAX_PN_SUBSTEPS 32u
#define BM_GR_MAX_MF_NFFT 65536u
#define BM_GR_MAX_MF_CHISQ_BINS 64u
#define BM_GR_MAX_TOV_EOS_SEGS 8u
#define BM_GR_MAX_TOV_STEPS 65536u
#define BM_GR_MAX_HYDRO_DIM 2048u
#define BM_GR_SUMMARY_WORDS 12u

// Execution placement for bm_gpu_gr.
typedef enum bm_gr_mode {
    BM_GR_AUTO = 0,
    BM_GR_GPU = 1,
    BM_GR_CPU = 2,
    BM_GR_HETERO = 3
} bm_gr_mode;

// Ray termination classification for Kerr null geodesic tracing.
typedef enum bm_gr_ray_status {
    BM_GR_RAY_ESCAPED = 0,
    BM_GR_RAY_CAPTURED = 1,
    BM_GR_RAY_DISK = 2,
    BM_GR_RAY_MAXSTEPS = 3
} bm_gr_ray_status;

// Boundary condition for 3D BSSNOK vacuum evolution.
typedef enum bm_gr_bssn_bc {
    BM_GR_BSSN_BC_PERIODIC = 0,
    BM_GR_BSSN_BC_SOMMERFELD = 1
} bm_gr_bssn_bc;

// Equation of state family for TOV neutron-star structure.
typedef enum bm_gr_tov_eos {
    BM_GR_EOS_POLYTROPE = 0,     // 1..8 piecewise polytrope segments P = K_i rho^Gamma_i
    BM_GR_EOS_INCOMPRESSIBLE = 1 // constant energy density eps = eos_k[0]
} bm_gr_tov_eos;

// Boundary condition for 1D/2D Valencia GRHD finite-volume evolution.
typedef enum bm_gr_hydro_bc {
    BM_GR_HYDRO_BC_OUTFLOW = 0,
    BM_GR_HYDRO_BC_PERIODIC = 1,
    BM_GR_HYDRO_BC_REFLECT = 2
} bm_gr_hydro_bc;

// Operation mode for GRHD solver.
typedef enum bm_gr_hydro_op {
    BM_GR_HYDRO_EVOLVE = 0,  // full SSP-RK2 MUSCL-HLLE evolution + C2P
    BM_GR_HYDRO_C2P_ONLY = 1 // pure conservative-to-primitive recovery
} bm_gr_hydro_op;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_gr_buf {
    void *buf;
    size_t off;
} bm_gr_buf;

// 1. Kerr Black-Hole Null Geodesic Ray-Tracing & Disk Imaging parameters.
//    rays_in layout: [n_rays, 2] celestial impact parameters (alpha, beta).
//    ray_out layout: [n_rays, 8] {r_end, mu_end, phi_end, redshift_g,
//                                 intensity, ham_err, carter_q, lz}.
typedef struct bm_gr_kerr_ray_params {
    uint32_t n_rays;      // N >= 1
    uint32_t n_steps;     // max RK4 steps in [1, 16384]
    float mass;           // black-hole mass M > 0
    float spin;           // Kerr spin a in [0, 0.998 * M]
    float r_obs;          // observer Boyer-Lindquist radius > 1.1 * r_+
    float theta_obs;      // observer inclination in [0.01, pi - 0.01] rad
    float r_disk_in;      // 0 = auto exact r_ISCO(M, a, retrograde), else >= r_ISCO
    float r_disk_out;     // 0 = vacuum (no disk), else > effective r_disk_in
    float r_escape;       // escape sphere radius >= r_obs
    float step_size;      // dimensionless relative Mino step > 0 (default 0.05)
    uint32_t retrograde;  // 0 = prograde Keplerian disk, 1 = retrograde
    uint32_t threads;     // 0 = auto, <= BM_GR_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_gr_kerr_ray_params;

// 2. 3+1 BSSNOK Vacuum Einstein Evolution & Constraint parameters.
//    state layout: SoA [24, nz, ny, nx] (nx fastest):
//      [0]: phi, [1..6]: g_tilde (xx,xy,xz,yy,yz,zz), [7]: K,
//      [8..13]: A_tilde (xx,xy,xz,yy,yz,zz), [14..16]: Gamma_tilde (x,y,z),
//      [17]: alpha, [18..20]: beta (x,y,z), [21..23]: B (x,y,z).
//    constraints_out (optional): SoA [4, nz, ny, nx] {H, M_x, M_y, M_z}.
typedef struct bm_gr_bssn_params {
    uint32_t nx;         // in [8, 256]
    uint32_t ny;         // in [8, 256]
    uint32_t nz;         // in [8, 256]
    uint32_t n_steps;    // RK4 steps in [1, 1000]
    bm_gr_bssn_bc bc;
    float dx;            // grid spacing > 0
    float dy;            // grid spacing > 0
    float dz;            // grid spacing > 0
    float dt;            // time step > 0
    float eta;           // Gamma-driver damping >= 0 (default 1.0)
    float ko_sigma;      // 4th-order Kreiss-Oliger coeff in [0, 1] (default 0.02)
    uint32_t threads;    // 0 = auto, <= BM_GR_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_gr_bssn_params;

// 3. 3.5PN TaylorT4 Binary Inspiral & GW Strain Template Bank parameters.
//    binaries_in layout: [n_templates, 8]
//      {m1, m2, chi1, chi2, dist_l, incl, x0, phi0}.
//    h_plus_out, h_cross_out layout: [n_templates, n_samples].
//    x_out, phase_out (optional) layout: [n_templates, n_samples].
typedef struct bm_gr_pn_waveform_params {
    uint32_t n_templates; // B >= 1
    uint32_t n_samples;   // T >= 2
    uint32_t pn_order;    // half-PN order in [0, 7] (0 = 0PN, 7 = 3.5PN)
    uint32_t n_substeps;  // RK4 substeps per sample in [1, 32]
    float dt;             // sample interval > 0 (geometric time)
    float x_isco;         // termination velocity in (0, 0.5] (default 1/6)
    uint32_t threads;     // 0 = auto, <= BM_GR_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_gr_pn_waveform_params;

// 4. Batched LIGO/Virgo Matched-Filter Complex SNR & Allen Chi^2 parameters.
//    strain_fd layout:    [n_fft/2 + 1, 2] complex (re, im).
//    templates_fd layout: [n_templates, n_fft/2 + 1, 2] complex (re, im).
//    psd layout:          [n_fft/2 + 1] positive one-sided PSD S_n(f).
//    triggers_out layout: [n_templates, 4] {sigma_k, peak_snr, peak_phase, chisq_r}.
//    peak_idx_out layout: [n_templates] uint32 sample index in [0, n_fft - 1].
//    snr_ts_out (opt):    [n_templates, n_fft, 2] complex SNR time series z_k(t).
typedef struct bm_gr_matched_filter_params {
    uint32_t n_templates;  // K >= 1
    uint32_t n_fft;        // power of 2 in [64, 65536]
    uint32_t k_min;        // lower active bin >= 1
    uint32_t k_max;        // upper active bin in [k_min, n_fft/2 - 1]
    uint32_t n_chisq_bins; // 0 = skip chi^2, or in [2, 64]
    float df;              // frequency bin spacing > 0
    uint32_t threads;      // 0 = auto, <= BM_GR_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_gr_matched_filter_params;

// 5. TOV Relativistic Neutron-Star Structure & Tidal Deformability parameters.
//    stars_in layout: [n_stars] central rest-mass density rho_c > 0
//      (or central pressure P_c > 0 for BM_GR_EOS_INCOMPRESSIBLE).
//    tov_out layout:  [n_stars, 8] {M, R, C, k2, Lambda, nu_R, nu_0, y_R}.
typedef struct bm_gr_tov_params {
    uint32_t n_stars;                           // N >= 1
    uint32_t n_steps;                           // max radial RK4 steps in [16, 65536]
    bm_gr_tov_eos eos_mode;
    uint32_t n_eos_segs;                        // in [1, 8] for polytrope, 1 for incomp
    float dr;                                   // radial step > 0
    float eos_k[BM_GR_MAX_TOV_EOS_SEGS];        // K_i > 0 (or constant rho_0 in [0])
    float eos_gamma[BM_GR_MAX_TOV_EOS_SEGS];    // Gamma_i in (1.05, 6.0]
    float eos_rho_div[BM_GR_MAX_TOV_EOS_SEGS];  // segment lower density bounds (strictly increasing for i >= 1)
    uint32_t threads;                           // 0 = auto, <= BM_GR_MAX_THREADS
    uint32_t flags;                             // must be 0
} bm_gr_tov_params;

// 6. 1D/2D Valencia GRHD Finite-Volume & C2P Recovery parameters.
//    cons_in, cons_out layout: SoA [4, ny, nx] {D, S_x, S_y, tau}.
//    metric_in (optional):     SoA [2, ny, nx] {alpha, psi4} (NULL = Minkowski).
//    prim_out layout:          SoA [5, ny, nx] {rho, v_x, v_y, p, W}.
typedef struct bm_gr_hydro_params {
    uint32_t nx;         // in [4, 2048]
    uint32_t ny;         // 1 (1D) or in [4, 2048] (2D)
    uint32_t n_steps;    // >= 1 for EVOLVE (<= 10000), 0 allowed for C2P_ONLY
    bm_gr_hydro_op op;
    bm_gr_hydro_bc bc;
    float dx;            // cell spacing > 0
    float dy;            // cell spacing > 0
    float dt;            // time step > 0
    float gamma_eos;     // adiabatic index in (1.0, 3.0]
    float rho_floor;     // density floor > 0
    float p_floor;       // pressure floor > 0
    uint32_t threads;    // 0 = auto, <= BM_GR_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_gr_hydro_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback and extra reduction passes.
typedef struct bm_gr_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_gr_info;

// ---------------------------------------------------------------------------
// Analytical Helpers, Default Constructors & Parameter Validators
// (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

// Exact Bardeen-Press-Teukolsky equatorial ISCO radius for Kerr mass M and
// spin a in [0, 0.998 * M].
double bm_gr_kerr_isco(double mass, double spin, uint32_t retrograde);

bm_gr_kerr_ray_params bm_gr_kerr_ray_params_default(
    uint32_t n_rays, uint32_t n_steps, float mass, float spin, float r_obs,
    float theta_obs);

bm_gr_bssn_params bm_gr_bssn_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dx,
    float dt);

bm_gr_pn_waveform_params bm_gr_pn_waveform_params_default(
    uint32_t n_templates, uint32_t n_samples, float dt);

bm_gr_matched_filter_params bm_gr_matched_filter_params_default(
    uint32_t n_templates, uint32_t n_fft, uint32_t k_min, uint32_t k_max,
    uint32_t n_chisq_bins, float df);

bm_gr_tov_params bm_gr_tov_params_default(
    uint32_t n_stars, uint32_t n_steps, float dr, float eos_k, float eos_gamma);

bm_gr_hydro_params bm_gr_hydro_params_default(
    uint32_t nx, uint32_t ny, uint32_t n_steps, float dx, float dt,
    float gamma_eos);

bm_status bm_gr_kerr_ray_params_check(const bm_gr_kerr_ray_params *p);
bm_status bm_gr_bssn_params_check(const bm_gr_bssn_params *p);
bm_status bm_gr_pn_waveform_params_check(const bm_gr_pn_waveform_params *p);
bm_status bm_gr_matched_filter_params_check(
    const bm_gr_matched_filter_params *p);
bm_status bm_gr_tov_params_check(const bm_gr_tov_params *p);
bm_status bm_gr_hydro_params_check(const bm_gr_hydro_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_gr_kerr_ray_f32(
    const float *rays_in, float *ray_out, uint32_t *status_out,
    const bm_gr_kerr_ray_params *params, bm_gr_info *info);

bm_status bm_cpu_gr_bssn_f32(
    const float *state_in, float *state_out, float *constraints_out,
    const bm_gr_bssn_params *params, bm_gr_info *info);

bm_status bm_cpu_gr_pn_waveform_f32(
    const float *binaries_in, float *h_plus_out, float *h_cross_out,
    float *x_out, float *phase_out, const bm_gr_pn_waveform_params *params,
    bm_gr_info *info);

bm_status bm_cpu_gr_matched_filter_f32(
    const float *strain_fd, const float *templates_fd, const float *psd,
    float *triggers_out, uint32_t *peak_idx_out, float *snr_ts_out,
    const bm_gr_matched_filter_params *params, bm_gr_info *info);

bm_status bm_cpu_gr_tov_f32(
    const float *stars_in, float *tov_out, const bm_gr_tov_params *params,
    bm_gr_info *info);

bm_status bm_cpu_gr_hydro_f32(
    const float *cons_in, const float *metric_in, float *cons_out,
    float *prim_out, const bm_gr_hydro_params *params, bm_gr_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) GR Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_gr bm_gpu_gr;

bm_status bm_gpu_gr_create(void *device, void *queue, bm_gr_mode mode,
                           bm_gpu_gr **out, char *message, size_t message_size);
void bm_gpu_gr_free(bm_gpu_gr *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_GR_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f.
bm_status bm_gpu_gr_set_split(bm_gpu_gr *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// overlaps, PSO invariants, and pre-allocate ALL scratch buffers (enforcing
// UINT32_MAX per-buffer & 4 GiB total caps) BEFORE opening a compute encoder.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries):
//   - kerr_ray_f32_encode:       ray_out (N_rays*32 B),
//                                status_out (N_rays*4 B, opt), summary (48 B, opt)
//   - bssn_f32_encode:           state_out (24*nx*ny*nz*4 B),
//                                constraints_out (4*nx*ny*nz*4 B, opt),
//                                summary (48 B, opt)
//   - pn_waveform_f32_encode:    h_plus_out (B*T*4 B), h_cross_out (B*T*4 B),
//                                x_out (B*T*4 B, opt), phase_out (B*T*4 B, opt),
//                                summary (48 B, opt)
//   - matched_filter_f32_encode: triggers_out (K*16 B), peak_idx_out (K*4 B),
//                                snr_ts_out (K*n_fft*8 B, opt),
//                                summary (48 B, opt)
//   - tov_f32_encode:            tov_out (N_stars*32 B), summary (48 B, opt)
//   - hydro_f32_encode:          cons_out (4*nx*ny*4 B),
//                                prim_out (5*nx*ny*4 B), summary (48 B, opt)

bm_status bm_gpu_gr_kerr_ray_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf rays_in, bm_gr_buf ray_out,
    bm_gr_buf status_out, bm_gr_buf summary,
    const bm_gr_kerr_ray_params *params);

bm_status bm_gpu_gr_bssn_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf state_in, bm_gr_buf state_out,
    bm_gr_buf constraints_out, bm_gr_buf summary,
    const bm_gr_bssn_params *params);

bm_status bm_gpu_gr_pn_waveform_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf binaries_in, bm_gr_buf h_plus_out,
    bm_gr_buf h_cross_out, bm_gr_buf x_out, bm_gr_buf phase_out,
    bm_gr_buf summary, const bm_gr_pn_waveform_params *params);

bm_status bm_gpu_gr_matched_filter_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf strain_fd, bm_gr_buf templates_fd,
    bm_gr_buf psd, bm_gr_buf triggers_out, bm_gr_buf peak_idx_out,
    bm_gr_buf snr_ts_out, bm_gr_buf summary,
    const bm_gr_matched_filter_params *params);

bm_status bm_gpu_gr_tov_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf stars_in, bm_gr_buf tov_out,
    bm_gr_buf summary, const bm_gr_tov_params *params);

bm_status bm_gpu_gr_hydro_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf cons_in, bm_gr_buf metric_in,
    bm_gr_buf cons_out, bm_gr_buf prim_out, bm_gr_buf summary,
    const bm_gr_hydro_params *params);

// Synchronous operations honoring ctx's configured bm_gr_mode. Strictly
// reject MTLStorageModePrivate on EVERY active buffer slot under CPU and
// HETERO modes with BM_ERR_ARG; accept private buffers under GPU and AUTO.

bm_status bm_gpu_gr_kerr_ray_f32(
    bm_gpu_gr *ctx, bm_gr_buf rays_in, bm_gr_buf ray_out, bm_gr_buf status_out,
    const bm_gr_kerr_ray_params *params, bm_gr_info *info);

bm_status bm_gpu_gr_bssn_f32(
    bm_gpu_gr *ctx, bm_gr_buf state_in, bm_gr_buf state_out,
    bm_gr_buf constraints_out, const bm_gr_bssn_params *params,
    bm_gr_info *info);

bm_status bm_gpu_gr_pn_waveform_f32(
    bm_gpu_gr *ctx, bm_gr_buf binaries_in, bm_gr_buf h_plus_out,
    bm_gr_buf h_cross_out, bm_gr_buf x_out, bm_gr_buf phase_out,
    const bm_gr_pn_waveform_params *params, bm_gr_info *info);

bm_status bm_gpu_gr_matched_filter_f32(
    bm_gpu_gr *ctx, bm_gr_buf strain_fd, bm_gr_buf templates_fd, bm_gr_buf psd,
    bm_gr_buf triggers_out, bm_gr_buf peak_idx_out, bm_gr_buf snr_ts_out,
    const bm_gr_matched_filter_params *params, bm_gr_info *info);

bm_status bm_gpu_gr_tov_f32(
    bm_gpu_gr *ctx, bm_gr_buf stars_in, bm_gr_buf tov_out,
    const bm_gr_tov_params *params, bm_gr_info *info);

bm_status bm_gpu_gr_hydro_f32(
    bm_gpu_gr *ctx, bm_gr_buf cons_in, bm_gr_buf metric_in, bm_gr_buf cons_out,
    bm_gr_buf prim_out, const bm_gr_hydro_params *params, bm_gr_info *info);

#ifdef __cplusplus
}
#endif

#endif
