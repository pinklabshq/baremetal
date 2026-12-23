// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_MAG_H
#define BAREMETAL_MAG_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Micromagnetics & Spintronics engine
// across 10-core pure normal-mode ARM64 NEON CPU (src/cpu_mag.c), 20-core
// runtime-compiled Metal GPU (src/gpu_mag.m, MTLMathModeSafe), and zero-copy
// unified-memory concurrent GPU + CPU execution (BM_MAG_HETERO), with zero
// Apple compute framework dependencies:
//   1. Single-CB 2D/3D Landau-Lifshitz-Gilbert (LLG) + Slonczewski
//      Spin-Transfer Torque (STT) Dynamics with 6-neighbor Heisenberg exchange,
//      uniaxial anisotropy, external Zeeman field, and RK4 / Heun integration
//      with exact S^2 renormalization (|m| = 1).
//   2. Single-CB 2D/3D FFT Magnetostatic Demagnetizing Field using exact
//      analytical Newell-Williams-Dunlop rectangular-prism tensors (with
//      27-point far-field Gauss quadrature) and zero-padded radix-2/4 FFT
//      convolution (zero wrap-around aliasing).
//   3. Single-CB 2D Chiral DMI Skyrmion Relaxation, Spin-Orbit Torque (SOT)
//      and Zhang-Li STT Motion, exact discrete Berg-Luscher spherical-triangle
//      topological charge Q, and guiding-center tracking (X_c, Y_c).
//   4. Whole-Machine Batched Stoner-Wohlfarth Single-Domain & Macrospin
//      Hysteresis Loops sweeping +H_max -> -H_max -> +H_max with safeguarded
//      Newton-Raphson on S^1, coercivity H_c, remanence M_r/M_s, hysteresis
//      energy loss, and bisected astroid switching field H_sw.
//   5. Whole-Machine Batched Climbing-Image Geodesic Nudged Elastic Band
//      (CI-GNEB) Minimum-Energy Path & Saddle-Point Barrier Solver on the
//      Riemannian manifold (S^2)^N using Henkelman-Jonsson geodesic tangents
//      and damped FIRE Velocity-Verlet with exact exponential maps.
//   6. Whole-Machine Batched Stochastic Thermal Brown-LLG (sLLG) Ensemble
//      using Stratonovich Heun midpoint integration on S^2 and deterministic
//      counter-based Philox-4x32-10 Box-Muller Gaussian thermal fields.
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_MAG_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): iterations / steps
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_MAG_MAX_THREADS 16u
#define BM_MAG_MU0 1.25663706212e-6f
#define BM_MAG_GAMMA0 2.212761569e5f
#define BM_MAG_KB 1.380649e-23f
#define BM_MAG_MAX_LLG_XY 512u
#define BM_MAG_MAX_LLG_Z 256u
#define BM_MAG_MAX_LLG_STEPS 10000u
#define BM_MAG_MAX_DEMAG_XY 512u
#define BM_MAG_MAX_DEMAG_Z 64u
#define BM_MAG_MAX_SKYRMION_XY 1024u
#define BM_MAG_MAX_SKYRMION_STEPS 10000u
#define BM_MAG_MAX_HYST_STEPS 4096u
#define BM_MAG_MAX_GNEB_IMAGES 64u
#define BM_MAG_MAX_GNEB_SPINS 8u
#define BM_MAG_MAX_GNEB_ITERS 4096u
#define BM_MAG_MAX_THERMAL_STEPS 65536u
#define BM_MAG_SUMMARY_WORDS 12u

// Execution placement for bm_gpu_mag.
typedef enum bm_mag_mode {
    BM_MAG_AUTO = 0,
    BM_MAG_GPU = 1,
    BM_MAG_CPU = 2,
    BM_MAG_HETERO = 3
} bm_mag_mode;

// Spatial boundary condition for exchange and chiral DMI grids.
typedef enum bm_mag_bc {
    BM_MAG_BC_NEUMANN = 0,
    BM_MAG_BC_PERIODIC = 1
} bm_mag_bc;

// Explicit S^2 time-stepping integrator for LLG and chiral skyrmion dynamics.
typedef enum bm_mag_integrator {
    BM_MAG_INT_RK4 = 0,
    BM_MAG_INT_HEUN = 1
} bm_mag_integrator;

// Chiral Dzyaloshinskii-Moriya interaction symmetry class.
typedef enum bm_mag_dmi_type {
    BM_MAG_DMI_INTERFACIAL = 0,
    BM_MAG_DMI_BULK = 1
} bm_mag_dmi_type;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_mag_buf {
    void *buf;
    size_t off;
} bm_mag_buf;

// 1. 2D/3D Landau-Lifshitz-Gilbert (LLG) + Slonczewski STT Dynamics.
//    m_in, m_out: [3, nz, ny, nx] SoA magnetization {mx, my, mz} (nx fastest).
//    h_ext_in (optional, NULL = uniform h_ext): [3, nz, ny, nx] SoA (A/m).
//    p_spin_in (optional, NULL = uniform p_spin): [3, nz, ny, nx] SoA.
//    heff_out (optional): [3, nz, ny, nx] SoA final H_eff (A/m).
//    energy_out (optional): [nz, ny, nx] local energy density (J/m^3).
typedef struct bm_mag_llg_params {
    uint32_t nx;         // in [1, 512]
    uint32_t ny;         // in [1, 512]
    uint32_t nz;         // in [1, 256] (1 = 2D, >= 2 = 3D)
    uint32_t n_steps;    // in [1, 10000]
    bm_mag_bc bc;
    bm_mag_integrator integrator;
    float dx;            // cell spacing > 0 (m)
    float dy;            // cell spacing > 0 (m)
    float dz;            // cell spacing > 0 (m)
    float dt;            // time step > 0 (s)
    float mu0;           // vacuum permeability > 0 (default BM_MAG_MU0)
    float gamma;         // gyromagnetic ratio > 0 (default BM_MAG_GAMMA0)
    float alpha;         // Gilbert damping >= 0 (default 0.05)
    float m_s;           // saturation magnetization > 0 (A/m, default 8e5)
    float a_ex;          // Heisenberg exchange >= 0 (J/m, default 1.3e-11)
    float k_u;           // uniaxial anisotropy (J/m^3, default 0.0)
    float u_ani[3];      // easy-axis direction (nonzero norm when k_u != 0)
    float h_ext[3];      // uniform external Zeeman field (A/m)
    float stt_dl;        // Slonczewski damping-like field H_DL (A/m)
    float stt_fl;        // Slonczewski field-like field H_FL (A/m)
    float p_spin[3];     // spin polarization (nonzero norm when stt != 0)
    uint32_t threads;    // 0 = auto, <= BM_MAG_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_mag_llg_params;

// 2. 2D/3D FFT Newell-Williams-Dunlop Magnetostatic Demagnetizing Field.
//    m_in:   [3, nz, ny, nx] SoA magnetization (linear operator in m).
//    hd_out: [3, nz, ny, nx] SoA demagnetizing field H_d (A/m).
//    energy_out (optional): [nz, ny, nx] local energy density (J/m^3).
typedef struct bm_mag_demag_params {
    uint32_t nx;         // in [1, 512]
    uint32_t ny;         // in [1, 512]
    uint32_t nz;         // in [1, 64] (1 = 2D thin film, >= 2 = 3D)
    float dx;            // prism width > 0 (m)
    float dy;            // prism depth > 0 (m)
    float dz;            // prism thickness > 0 (m)
    float mu0;           // vacuum permeability > 0 (default BM_MAG_MU0)
    float m_s;           // saturation magnetization > 0 (A/m, default 8e5)
    uint32_t threads;    // 0 = auto, <= BM_MAG_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_mag_demag_params;

// 3. 2D Chiral DMI Skyrmion Relaxation, SOT / Zhang-Li Motion & Berg-Luscher Q.
//    m_in, m_out: [3, ny, nx] SoA magnetization (nx fastest).
//    q_density_out (optional): [ny, nx] plaquette Berg-Luscher charge q_ij.
//    energy_out (optional): [ny, nx] local energy density (J/m^3).
//    metrics_out (optional): [4] {Q, X_c, Y_c, E_tot}.
typedef struct bm_mag_skyrmion_params {
    uint32_t nx;         // in [4, 1024]
    uint32_t ny;         // in [4, 1024]
    uint32_t n_steps;    // in [1, 10000]
    bm_mag_dmi_type dmi_type;
    bm_mag_bc bc;
    bm_mag_integrator integrator;
    float dx;            // grid spacing > 0 (m)
    float dy;            // grid spacing > 0 (m)
    float thickness;     // film thickness dz > 0 (m)
    float dt;            // time step > 0 (s)
    float mu0;           // vacuum permeability > 0 (default BM_MAG_MU0)
    float gamma;         // gyromagnetic ratio > 0 (default BM_MAG_GAMMA0)
    float alpha;         // Gilbert damping >= 0 (default 0.3)
    float m_s;           // saturation magnetization > 0 (A/m)
    float a_ex;          // Heisenberg exchange >= 0 (J/m)
    float k_u;           // perpendicular uniaxial PMA along +z (J/m^3)
    float d_dmi;         // DMI constant D (J/m^2)
    float h_ext[3];      // external bias field (A/m)
    float sot_dl;        // SOT damping-like field H_DL (A/m)
    float sot_fl;        // SOT field-like field H_FL (A/m)
    float j_dir[2];      // in-plane current direction (Jx, Jy)
    float u_zl[2];       // Zhang-Li spin-drift velocity (ux, uy) (m/s)
    float beta_zl;       // Zhang-Li non-adiabaticity beta
    uint32_t threads;    // 0 = auto, <= BM_MAG_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_mag_skyrmion_params;

// 4. Batched Stoner-Wohlfarth Single-Domain & Macrospin Hysteresis Loops.
//    grains_in:   [n_grains, 4] {psi_rad, k_u, m_s, k_c}.
//    loop_out:    [n_grains, 2 * n_field_steps] projected m_parallel(H):
//                 [0 .. n_field_steps-1] = down branch (+h_max -> -h_max),
//                 [n_field_steps .. 2*n_field_steps-1] = up branch.
//    metrics_out: [n_grains, 4] {H_c, M_r_ratio, energy_loss, H_sw}.
//    theta_out (optional): [n_grains, 2 * n_field_steps] equilibrium angle.
typedef struct bm_mag_hysteresis_params {
    uint32_t n_grains;      // B >= 1
    uint32_t n_field_steps; // per branch, in [4, 4096]
    uint32_t max_iters;     // solver iterations per field step, in [8, 256]
    float h_max;            // peak sweep field > 0 (A/m)
    float mu0;              // vacuum permeability > 0 (default BM_MAG_MU0)
    float tol;              // angular torque tolerance > 0 (default 1e-6)
    uint32_t threads;       // 0 = auto, <= BM_MAG_MAX_THREADS
    uint32_t flags;         // must be 0
} bm_mag_hysteresis_params;

// 5. Batched Geodesic Nudged Elastic Band (CI-GNEB) MEP & Barrier Solver.
//    systems_in:   [n_systems, 10]
//                  {u_x, u_y, u_z, k_u, m_s, vol, h_x, h_y, h_z, j_ex}.
//    path_in:      [n_systems, n_images, n_spins, 3] initial path on (S^2)^N.
//    path_out:     [n_systems, n_images, n_spins, 3] relaxed MEP on (S^2)^N.
//    energies_out: [n_systems, n_images] image energies E_k (J).
//    barriers_out: [n_systems, 4] {dE_fwd, dE_rev, ci_grad_norm, saddle_idx}.
//    tangents_out (optional): [n_systems, n_images, n_spins, 3] normalized
//                             geodesic tangents tau_k (orthogonal to m_k).
typedef struct bm_mag_gneb_params {
    uint32_t n_systems;      // B >= 1
    uint32_t n_images;       // P in [3, 64]
    uint32_t n_spins;        // N_s in [1, 8]
    uint32_t n_iters;        // optimization iterations in [1, 4096]
    uint32_t climbing_image; // 0 = regular GNEB, 1 = CI-GNEB (default 1)
    float mu0;               // vacuum permeability > 0 (default BM_MAG_MU0)
    float spring_k;          // dimensionless geodesic spring constant > 0
    float step_size;         // FIRE Velocity-Verlet step size in (0, 1]
    float damping;           // velocity blend damping in (0, 1]
    float tol;               // normalized saddle force tolerance >= 0
    uint32_t threads;        // 0 = auto, <= BM_MAG_MAX_THREADS
    uint32_t flags;          // must be 0
} bm_mag_gneb_params;

// 6. Batched Stochastic Thermal Brown-LLG (Stratonovich Heun + Philox-4x32-10).
//    m_in:  [n_spins, 3] initial magnetization vectors.
//    spins_in (optional, NULL = uniform params):
//           [n_spins, 8] {k_u, m_s, vol, alpha, h_x, h_y, h_z, temp_k}.
//    m_out: [n_spins, 3] final normalized magnetization vectors.
//    avg_out (optional): [n_spins, 4] {mean_mx, mean_my, mean_mz, E_final}.
typedef struct bm_mag_thermal_params {
    uint32_t n_spins;   // B >= 1
    uint32_t n_steps;   // in [1, 65536]
    uint64_t seed;      // 64-bit deterministic Philox-4x32-10 key
    float dt;           // time step > 0 (s)
    float mu0;          // vacuum permeability > 0 (default BM_MAG_MU0)
    float gamma;        // gyromagnetic ratio > 0 (default BM_MAG_GAMMA0)
    float k_b;          // Boltzmann constant > 0 (default BM_MAG_KB)
    float alpha;        // default Gilbert damping >= 0
    float k_u;          // default uniaxial anisotropy (J/m^3)
    float m_s;          // default saturation magnetization > 0 (A/m)
    float vol;          // default nanomagnet volume > 0 (m^3)
    float temp_k;       // default temperature >= 0 (K)
    float u_ani[3];     // uniaxial easy axis (nonzero norm)
    float h_ext[3];     // default external Zeeman field (A/m)
    uint32_t threads;   // 0 = auto, <= BM_MAG_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_mag_thermal_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback and extra reduction passes.
typedef struct bm_mag_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_mag_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_mag_llg_params bm_mag_llg_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dx,
    float dt);

bm_mag_demag_params bm_mag_demag_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, float dx, float dy, float dz);

bm_mag_skyrmion_params bm_mag_skyrmion_params_default(
    uint32_t nx, uint32_t ny, uint32_t n_steps, float dx, float dt);

bm_mag_hysteresis_params bm_mag_hysteresis_params_default(
    uint32_t n_grains, uint32_t n_field_steps, float h_max);

bm_mag_gneb_params bm_mag_gneb_params_default(
    uint32_t n_systems, uint32_t n_images, uint32_t n_spins, uint32_t n_iters);

bm_mag_thermal_params bm_mag_thermal_params_default(
    uint32_t n_spins, uint32_t n_steps, float dt, uint64_t seed);

bm_status bm_mag_llg_params_check(const bm_mag_llg_params *p);
bm_status bm_mag_demag_params_check(const bm_mag_demag_params *p);
bm_status bm_mag_skyrmion_params_check(const bm_mag_skyrmion_params *p);
bm_status bm_mag_hysteresis_params_check(const bm_mag_hysteresis_params *p);
bm_status bm_mag_gneb_params_check(const bm_mag_gneb_params *p);
bm_status bm_mag_thermal_params_check(const bm_mag_thermal_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_mag_llg_f32(
    const float *m_in, const float *h_ext_in, const float *p_spin_in,
    float *m_out, float *heff_out, float *energy_out,
    const bm_mag_llg_params *params, bm_mag_info *info);

bm_status bm_cpu_mag_demag_f32(
    const float *m_in, float *hd_out, float *energy_out,
    const bm_mag_demag_params *params, bm_mag_info *info);

bm_status bm_cpu_mag_skyrmion_f32(
    const float *m_in, float *m_out, float *q_density_out, float *energy_out,
    float *metrics_out, const bm_mag_skyrmion_params *params,
    bm_mag_info *info);

bm_status bm_cpu_mag_hysteresis_f32(
    const float *grains_in, float *loop_out, float *metrics_out,
    float *theta_out, const bm_mag_hysteresis_params *params,
    bm_mag_info *info);

bm_status bm_cpu_mag_gneb_f32(
    const float *systems_in, const float *path_in, float *path_out,
    float *energies_out, float *barriers_out, float *tangents_out,
    const bm_mag_gneb_params *params, bm_mag_info *info);

bm_status bm_cpu_mag_thermal_f32(
    const float *m_in, const float *spins_in, float *m_out, float *avg_out,
    const bm_mag_thermal_params *params, bm_mag_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Micromagnetics Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_mag bm_gpu_mag;

bm_status bm_gpu_mag_create(void *device, void *queue, bm_mag_mode mode,
                            bm_gpu_mag **out, char *message,
                            size_t message_size);
void bm_gpu_mag_free(bm_gpu_mag *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_MAG_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f.
bm_status bm_gpu_mag_set_split(bm_gpu_mag *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// overlaps, PSO invariants, and pre-allocate ALL scratch buffers BEFORE
// opening a compute encoder.

bm_status bm_gpu_mag_llg_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf m_in, bm_mag_buf h_ext_in,
    bm_mag_buf p_spin_in, bm_mag_buf m_out, bm_mag_buf heff_out,
    bm_mag_buf energy_out, bm_mag_buf summary, const bm_mag_llg_params *params);

bm_status bm_gpu_mag_demag_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf m_in, bm_mag_buf hd_out,
    bm_mag_buf energy_out, bm_mag_buf summary,
    const bm_mag_demag_params *params);

bm_status bm_gpu_mag_skyrmion_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf m_in, bm_mag_buf m_out,
    bm_mag_buf q_density_out, bm_mag_buf energy_out, bm_mag_buf metrics_out,
    bm_mag_buf summary, const bm_mag_skyrmion_params *params);

bm_status bm_gpu_mag_hysteresis_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf grains_in, bm_mag_buf loop_out,
    bm_mag_buf metrics_out, bm_mag_buf theta_out, bm_mag_buf summary,
    const bm_mag_hysteresis_params *params);

bm_status bm_gpu_mag_gneb_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf systems_in, bm_mag_buf path_in,
    bm_mag_buf path_out, bm_mag_buf energies_out, bm_mag_buf barriers_out,
    bm_mag_buf tangents_out, bm_mag_buf summary,
    const bm_mag_gneb_params *params);

bm_status bm_gpu_mag_thermal_f32_encode(
    bm_gpu_mag *ctx, void *cb, bm_mag_buf m_in, bm_mag_buf spins_in,
    bm_mag_buf m_out, bm_mag_buf avg_out, bm_mag_buf summary,
    const bm_mag_thermal_params *params);

// Synchronous operations honoring ctx's configured bm_mag_mode. Strictly
// reject MTLStorageModePrivate on EVERY active buffer slot under CPU and
// HETERO modes with BM_ERR_ARG; accept private buffers under GPU and AUTO.

bm_status bm_gpu_mag_llg_f32(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf h_ext_in,
    bm_mag_buf p_spin_in, bm_mag_buf m_out, bm_mag_buf heff_out,
    bm_mag_buf energy_out, const bm_mag_llg_params *params, bm_mag_info *info);

bm_status bm_gpu_mag_demag_f32(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf hd_out, bm_mag_buf energy_out,
    const bm_mag_demag_params *params, bm_mag_info *info);

bm_status bm_gpu_mag_skyrmion_f32(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf m_out,
    bm_mag_buf q_density_out, bm_mag_buf energy_out, bm_mag_buf metrics_out,
    const bm_mag_skyrmion_params *params, bm_mag_info *info);

bm_status bm_gpu_mag_hysteresis_f32(
    bm_gpu_mag *ctx, bm_mag_buf grains_in, bm_mag_buf loop_out,
    bm_mag_buf metrics_out, bm_mag_buf theta_out,
    const bm_mag_hysteresis_params *params, bm_mag_info *info);

bm_status bm_gpu_mag_gneb_f32(
    bm_gpu_mag *ctx, bm_mag_buf systems_in, bm_mag_buf path_in,
    bm_mag_buf path_out, bm_mag_buf energies_out, bm_mag_buf barriers_out,
    bm_mag_buf tangents_out, const bm_mag_gneb_params *params,
    bm_mag_info *info);

bm_status bm_gpu_mag_thermal_f32(
    bm_gpu_mag *ctx, bm_mag_buf m_in, bm_mag_buf spins_in, bm_mag_buf m_out,
    bm_mag_buf avg_out, const bm_mag_thermal_params *params, bm_mag_info *info);

#ifdef __cplusplus
}
#endif

#endif
