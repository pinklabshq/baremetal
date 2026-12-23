// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CONDMAT_H
#define BAREMETAL_CONDMAT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Condensed Matter & Quantum Solid-State
// Physics engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_condmat.c), 20-core runtime-compiled Metal GPU (src/gpu_condmat.m,
// MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (BM_CONDMAT_HETERO), with zero Apple compute framework
// dependencies:
//   1. Batched Tight-Binding Bloch Band Structure, Eigenstates &
//      Hellmann-Feynman Group Velocities across 1D/2D/3D Brillouin-zone
//      k-meshes (M <= 32 orbitals) via Hermitian Householder-tridiagonal QL.
//   2. Batched Fukui-Hatsugai-Suzuki Discrete Berry Curvature, Wilson-Loop
//      Zak Phase & Quantized Integer Chern Number across topological
//      Hamiltonian parameter sweeps (Abelian U(1) and non-Abelian U(N_occ)).
//   3. Single-CB Kernel Polynomial Method (KPM) Chebyshev Moments, Jackson &
//      Lorentz-Damped Electronic Density of States & Kubo-Greenwood Optical/DC
//      Conductivity on large sparse CSR tight-binding lattices with
//      deterministic Philox-4x32-10 Rademacher vectors.
//   4. Batched Landauer-Buttiker Non-Equilibrium Green's Function (NEGF) &
//      Sancho-Rubio Decimated Surface Green's Function + Recursive Block-
//      Tridiagonal Quantum Ballistic Transport across energy/disorder batches.
//   5. Batched Harmonic Lattice Dynamics, Acoustic Sum-Rule Mass-Weighted
//      Dynamical Matrices, Phonon Dispersion & Exact Bose-Einstein Helmholtz
//      Free Energy F(T), Entropy S(T), Heat Capacity C_V(T), and U(T).
//   6. Batched Self-Consistent Bogoliubov-de Gennes (BdG) Superconductivity &
//      BCS Gap Solver with Nambu Particle-Hole Eigensolver & Anderson/DIIS
//      Fixed-Point Acceleration across (T, U, mu, B) phase diagrams.
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_CONDMAT_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): iterations / steps
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_CONDMAT_MAX_THREADS 16u
#define BM_CONDMAT_SUMMARY_WORDS 12u
#define BM_CONDMAT_MAX_BANDS_ORB 32u
#define BM_CONDMAT_MAX_BANDS_RVECS 128u
#define BM_CONDMAT_MAX_CHERN_ORB 16u
#define BM_CONDMAT_MAX_CHERN_OCC 8u
#define BM_CONDMAT_MAX_CHERN_RVECS 64u
#define BM_CONDMAT_MAX_CHERN_GRID 256u
#define BM_CONDMAT_MAX_KPM_MOMENTS 2048u
#define BM_CONDMAT_MAX_KPM_VECS 64u
#define BM_CONDMAT_MAX_NEGF_CH 16u
#define BM_CONDMAT_MAX_NEGF_LAYERS 64u
#define BM_CONDMAT_MAX_NEGF_SR_ITERS 64u
#define BM_CONDMAT_MAX_PHONON_MODES 32u
#define BM_CONDMAT_MAX_PHONON_RVECS 128u
#define BM_CONDMAT_MAX_PHONON_TEMPS 1024u
#define BM_CONDMAT_MAX_BDG_SITES 32u
#define BM_CONDMAT_MAX_BDG_ITERS 512u
#define BM_CONDMAT_MAX_BDG_ANDERSON 4u

// Execution placement for bm_gpu_condmat.
typedef enum bm_condmat_mode {
    BM_CONDMAT_AUTO = 0,
    BM_CONDMAT_GPU = 1,
    BM_CONDMAT_CPU = 2,
    BM_CONDMAT_HETERO = 3
} bm_condmat_mode;

// Chebyshev kernel damping filter for KPM spectral reconstruction.
typedef enum bm_condmat_kpm_kernel {
    BM_CONDMAT_KPM_JACKSON = 0,
    BM_CONDMAT_KPM_LORENTZ = 1
} bm_condmat_kpm_kernel;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_condmat_buf {
    void *buf;
    size_t off;
} bm_condmat_buf;

// 1. Batched Tight-Binding Bloch Band Structure & Hellmann-Feynman Velocities.
//    kpts_in:   [n_kpts, 3] crystal momentum vectors (kx, ky, kz).
//    rvecs_in:  [n_rvecs, 3] real-space hopping displacements (Rx, Ry, Rz).
//    h_r_in:    [n_rvecs, n_orb, n_orb, 2] interleaved complex H(R).
//    evals_out: [n_kpts, n_orb] sorted band energies E_n(k).
//    vel_out (optional):   [n_kpts, n_orb, 3] Hellmann-Feynman v_n(k).
//    evecs_out (optional): [n_kpts, n_orb, n_orb, 2] band-major U(k)
//                          indexed as [k, band n, orb p, {re, im}].
typedef struct bm_condmat_bands_params {
    uint32_t n_kpts;     // B >= 1
    uint32_t n_orb;      // M in [1, 32]
    uint32_t n_rvecs;    // N_R in [1, 128]
    float fermi_energy;  // reference Fermi level for summary counts
    uint32_t threads;    // 0 = auto, <= BM_CONDMAT_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_condmat_bands_params;

// 2. Batched Fukui-Hatsugai-Suzuki Discrete Berry Curvature & Chern Number.
//    rvecs_in:  [n_rvecs, 2] 2D lattice displacements (Rx, Ry) on BZ [0, 2pi)^2.
//    h_r_in:    [n_sweeps, n_rvecs, n_orb, n_orb, 2] interleaved complex H_s(R).
//    gauge_in (optional): [n_sweeps, ny, nx, n_occ] U(1) eigenstate phase
//                         rotations applied before link computation.
//    chern_out:  [n_sweeps] quantized Chern number C_s = sum F_xy / (2 pi).
//    berry_out (optional):  [n_sweeps, ny, nx] plaquette flux F_xy in (-pi, pi].
//    wilson_out (optional): [n_sweeps, ny] Wilson-loop Zak phase along kx.
typedef struct bm_condmat_chern_params {
    uint32_t n_sweeps;   // B >= 1
    uint32_t nx;         // BZ grid along kx, in [2, 256]
    uint32_t ny;         // BZ grid along ky, in [2, 256]
    uint32_t n_orb;      // M in [2, 16]
    uint32_t n_rvecs;    // N_R in [1, 64]
    uint32_t band_start; // first occupied band index, < n_orb
    uint32_t n_occ;      // occupied subspace rank in [1, 8], start + occ <= M
    uint32_t threads;    // 0 = auto, <= BM_CONDMAT_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_condmat_chern_params;

// 3. Single-CB Kernel Polynomial Method (KPM) Chebyshev DOS & Kubo-Greenwood.
//    row_ptr_in: [n_sites + 1] uint32_t CSR row offsets (0 .. nnz).
//    col_idx_in: [nnz] uint32_t CSR column indices (< n_sites).
//    vals_in:    [nnz] float real symmetric Hamiltonian values.
//    v_vals_in (optional, required if cond_out != NULL):
//                [nnz] float skew-symmetric velocity operator V_ij = (xj-xi)H_ij
//                sharing the same CSR pattern as vals_in.
//    energies_in (optional, required if dos_out != NULL || cond_out != NULL):
//                [n_energies] float query energies inside (e_center +/- e_scale).
//    moments_out: [n_moments] float Chebyshev moments mu_0 .. mu_{M-1}.
//    dos_out (optional):  [n_energies] float normalized DOS rho(E).
//    cond_out (optional): [n_energies] float Kubo-Greenwood sigma_xx(E_F, E).
typedef struct bm_condmat_kpm_params {
    uint32_t n_sites;        // N >= 1
    uint32_t nnz;            // nonzeros in CSR Hamiltonian
    uint32_t n_moments;      // M in [2, 2048]
    uint32_t n_rand_vecs;    // R in [1, 64]
    uint32_t n_energies;     // query energy count (0 if no DOS/Kubo output)
    bm_condmat_kpm_kernel kernel;
    uint64_t seed;           // 64-bit deterministic Philox-4x32-10 key
    float e_scale;           // spectral half-width a > 0
    float e_center;          // spectral center b
    float lorentz_lambda;    // Lorentz kernel parameter > 0 (default 4.0)
    float e_fermi;           // Fermi energy inside (b - a, b + a) for Kubo
    uint32_t threads;        // 0 = auto, <= BM_CONDMAT_MAX_THREADS
    uint32_t flags;          // must be 0
} bm_condmat_kpm_params;

// 4. Batched Landauer-Buttiker NEGF & Sancho-Rubio Recursive Quantum Transport.
//    energies_in: [n_energies] float energy points E_k.
//    h0_l_in:     [n_ch, n_ch, 2] complex left lead principal-layer H_{0,L}.
//    v_l_in:      [n_ch, n_ch, 2] complex left lead outward hopping V_L.
//    h0_r_in:     [n_ch, n_ch, 2] complex right lead principal-layer H_{0,R}.
//    v_r_in:      [n_ch, n_ch, 2] complex right lead outward hopping V_R.
//    h_dev_in:    [n_layers, n_ch, n_ch, 2] complex device layer H_l.
//    v_dev_in (optional if n_layers == 1):
//                 [n_layers - 1, n_ch, n_ch, 2] complex hopping layer l -> l+1.
//    disorder_in (optional): [n_energies, n_layers, n_ch] real on-site shifts.
//    trans_out:   [n_energies] float Landauer transmission T(E_k).
//    ldos_out (optional): [n_energies, n_layers] float layer-resolved LDOS.
//    refl_out (optional): [n_energies] float reflection R(E_k) = N_ch - T(E_k).
typedef struct bm_condmat_negf_params {
    uint32_t n_energies;    // B >= 1
    uint32_t n_ch;          // W in [1, 16]
    uint32_t n_layers;      // L in [1, 64]
    uint32_t max_sr_iters;  // Sancho-Rubio decimation cap in [1, 64]
    float eta;              // retarded broadening > 0 (default 1e-5)
    float sr_tol;           // Sancho-Rubio convergence tolerance >= 0
    uint32_t threads;       // 0 = auto, <= BM_CONDMAT_MAX_THREADS
    uint32_t flags;         // must be 0
} bm_condmat_negf_params;

// 5. Batched Harmonic Lattice Dynamics, Phonon Dispersion & Bose-Einstein
//    Thermodynamics.
//    qpts_in:   [n_qpts, 3] phonon wavevectors q.
//    rvecs_in:  [n_rvecs, 3] real-space lattice translations R.
//    fc_in:     [n_rvecs, n_modes, n_modes] real force-constant matrices Phi(R),
//               where n_modes = n_atoms * dof.
//    masses_in: [n_atoms] positive atomic masses M_alpha > 0.
//    temps_in (optional, required if thermo_out != NULL): [n_temps] T > 0.
//    omega_out: [n_qpts, n_modes] sorted vibrational frequencies omega_nu(q).
//    pol_out (optional):    [n_qpts, n_modes, n_modes, 2] mode-major
//                           polarization eigenvectors [q, mode, comp, {re,im}].
//    thermo_out (optional): [n_temps, 4] harmonic {F(T), S(T), C_V(T), U(T)}
//                           per cell averaged over the q-mesh.
typedef struct bm_condmat_phonon_params {
    uint32_t n_qpts;       // B >= 1
    uint32_t n_atoms;      // in [1, 32]
    uint32_t dof;          // degrees of freedom per atom in [1, 3]
    uint32_t n_rvecs;      // N_R in [1, 128]
    uint32_t n_temps;      // in [0, 1024]
    uint32_t enforce_asr;  // 0 = off, 1 = acoustic sum rule (default 1)
    float hbar;            // reduced Planck constant > 0 (default 1.0)
    float k_b;             // Boltzmann constant > 0 (default 1.0)
    uint32_t threads;      // 0 = auto, <= BM_CONDMAT_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_condmat_phonon_params;

// 6. Batched Self-Consistent Bogoliubov-de Gennes (BdG) Superconductivity &
//    BCS Gap Solver.
//    h0_in:     [n_sites, n_sites] real symmetric normal-state Hamiltonian H_0.
//    sweeps_in: [n_sweeps, 4] {temp_k, u_pair, mu, b_zeeman} per sweep.
//    u_site_in (optional): [n_sites] non-negative site pairing weights w_i.
//    delta_init_in (optional): [n_sweeps, n_sites] initial gap guess Delta^(0).
//    delta_out: [n_sweeps, n_sites] converged local pairing gap Delta_i.
//    evals_out (optional): [n_sweeps, 2 * n_sites] sorted Nambu eigenvalues E_n.
//    evecs_out (optional): [n_sweeps, 2 * n_sites, 2 * n_sites] eigenstate-major
//                          Nambu eigenvectors [u_n; v_n].
//    metrics_out (optional): [n_sweeps, 4] {mean_abs_delta, resid_inf,
//                            iters_used, converged_flag}.
typedef struct bm_condmat_bdg_params {
    uint32_t n_sweeps;    // B >= 1
    uint32_t n_sites;     // N in [1, 32] (Nambu matrix size = 2 * N)
    uint32_t max_iters;   // self-consistency iteration cap in [1, 512]
    uint32_t anderson_m;  // DIIS history depth in [0, 4] (0 = linear mix)
    float k_b;            // Boltzmann constant > 0 (default 1.0)
    float mix_beta;       // fixed-point damping in (0, 1] (default 0.7)
    float tol;            // gap convergence tolerance >= 0 (default 1e-5)
    float delta_init;     // uniform initial gap > 0 when delta_init_in == NULL
    uint32_t threads;     // 0 = auto, <= BM_CONDMAT_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_condmat_bdg_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback and extra reduction passes.
typedef struct bm_condmat_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_condmat_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_condmat_bands_params bm_condmat_bands_params_default(
    uint32_t n_kpts, uint32_t n_orb, uint32_t n_rvecs);

bm_condmat_chern_params bm_condmat_chern_params_default(
    uint32_t n_sweeps, uint32_t nx, uint32_t ny, uint32_t n_orb,
    uint32_t n_rvecs, uint32_t n_occ);

bm_condmat_kpm_params bm_condmat_kpm_params_default(
    uint32_t n_sites, uint32_t nnz, uint32_t n_moments, uint32_t n_rand_vecs,
    uint32_t n_energies, float e_scale, float e_center, uint64_t seed);

bm_condmat_negf_params bm_condmat_negf_params_default(
    uint32_t n_energies, uint32_t n_ch, uint32_t n_layers, float eta);

bm_condmat_phonon_params bm_condmat_phonon_params_default(
    uint32_t n_qpts, uint32_t n_atoms, uint32_t dof, uint32_t n_rvecs,
    uint32_t n_temps);

bm_condmat_bdg_params bm_condmat_bdg_params_default(
    uint32_t n_sweeps, uint32_t n_sites, uint32_t max_iters);

bm_status bm_condmat_bands_params_check(const bm_condmat_bands_params *p);
bm_status bm_condmat_chern_params_check(const bm_condmat_chern_params *p);
bm_status bm_condmat_kpm_params_check(const bm_condmat_kpm_params *p);
bm_status bm_condmat_negf_params_check(const bm_condmat_negf_params *p);
bm_status bm_condmat_phonon_params_check(const bm_condmat_phonon_params *p);
bm_status bm_condmat_bdg_params_check(const bm_condmat_bdg_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_condmat_bands_f32(
    const float *kpts_in, const float *rvecs_in, const float *h_r_in,
    float *evals_out, float *vel_out, float *evecs_out,
    const bm_condmat_bands_params *params, bm_condmat_info *info);

bm_status bm_cpu_condmat_chern_f32(
    const float *rvecs_in, const float *h_r_in, const float *gauge_in,
    float *chern_out, float *berry_out, float *wilson_out,
    const bm_condmat_chern_params *params, bm_condmat_info *info);

bm_status bm_cpu_condmat_kpm_f32(
    const uint32_t *row_ptr_in, const uint32_t *col_idx_in,
    const float *vals_in, const float *v_vals_in, const float *energies_in,
    float *moments_out, float *dos_out, float *cond_out,
    const bm_condmat_kpm_params *params, bm_condmat_info *info);

bm_status bm_cpu_condmat_negf_f32(
    const float *energies_in, const float *h0_l_in, const float *v_l_in,
    const float *h0_r_in, const float *v_r_in, const float *h_dev_in,
    const float *v_dev_in, const float *disorder_in, float *trans_out,
    float *ldos_out, float *refl_out, const bm_condmat_negf_params *params,
    bm_condmat_info *info);

bm_status bm_cpu_condmat_phonon_f32(
    const float *qpts_in, const float *rvecs_in, const float *fc_in,
    const float *masses_in, const float *temps_in, float *omega_out,
    float *pol_out, float *thermo_out, const bm_condmat_phonon_params *params,
    bm_condmat_info *info);

bm_status bm_cpu_condmat_bdg_f32(
    const float *h0_in, const float *sweeps_in, const float *u_site_in,
    const float *delta_init_in, float *delta_out, float *evals_out,
    float *evecs_out, float *metrics_out, const bm_condmat_bdg_params *params,
    bm_condmat_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Condensed Matter Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_condmat bm_gpu_condmat;

bm_status bm_gpu_condmat_create(void *device, void *queue, bm_condmat_mode mode,
                                bm_gpu_condmat **out, char *message,
                                size_t message_size);
void bm_gpu_condmat_free(bm_gpu_condmat *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_CONDMAT_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f.
bm_status bm_gpu_condmat_set_split(bm_gpu_condmat *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// overlaps, PSO invariants, and pre-allocate ALL scratch buffers BEFORE
// opening a compute encoder.

bm_status bm_gpu_condmat_bands_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf kpts_in,
    bm_condmat_buf rvecs_in, bm_condmat_buf h_r_in, bm_condmat_buf evals_out,
    bm_condmat_buf vel_out, bm_condmat_buf evecs_out, bm_condmat_buf summary,
    const bm_condmat_bands_params *params);

bm_status bm_gpu_condmat_chern_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf rvecs_in,
    bm_condmat_buf h_r_in, bm_condmat_buf gauge_in, bm_condmat_buf chern_out,
    bm_condmat_buf berry_out, bm_condmat_buf wilson_out, bm_condmat_buf summary,
    const bm_condmat_chern_params *params);

bm_status bm_gpu_condmat_kpm_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf row_ptr_in,
    bm_condmat_buf col_idx_in, bm_condmat_buf vals_in, bm_condmat_buf v_vals_in,
    bm_condmat_buf energies_in, bm_condmat_buf moments_out,
    bm_condmat_buf dos_out, bm_condmat_buf cond_out, bm_condmat_buf summary,
    const bm_condmat_kpm_params *params);

bm_status bm_gpu_condmat_negf_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf energies_in,
    bm_condmat_buf h0_l_in, bm_condmat_buf v_l_in, bm_condmat_buf h0_r_in,
    bm_condmat_buf v_r_in, bm_condmat_buf h_dev_in, bm_condmat_buf v_dev_in,
    bm_condmat_buf disorder_in, bm_condmat_buf trans_out,
    bm_condmat_buf ldos_out, bm_condmat_buf refl_out, bm_condmat_buf summary,
    const bm_condmat_negf_params *params);

bm_status bm_gpu_condmat_phonon_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf qpts_in,
    bm_condmat_buf rvecs_in, bm_condmat_buf fc_in, bm_condmat_buf masses_in,
    bm_condmat_buf temps_in, bm_condmat_buf omega_out, bm_condmat_buf pol_out,
    bm_condmat_buf thermo_out, bm_condmat_buf summary,
    const bm_condmat_phonon_params *params);

bm_status bm_gpu_condmat_bdg_f32_encode(
    bm_gpu_condmat *ctx, void *cb, bm_condmat_buf h0_in,
    bm_condmat_buf sweeps_in, bm_condmat_buf u_site_in,
    bm_condmat_buf delta_init_in, bm_condmat_buf delta_out,
    bm_condmat_buf evals_out, bm_condmat_buf evecs_out,
    bm_condmat_buf metrics_out, bm_condmat_buf summary,
    const bm_condmat_bdg_params *params);

// Synchronous operations honoring ctx's configured bm_condmat_mode. Strictly
// reject MTLStorageModePrivate on EVERY active buffer slot under CPU and
// HETERO modes with BM_ERR_ARG; accept private buffers under GPU and AUTO.

bm_status bm_gpu_condmat_bands_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf kpts_in, bm_condmat_buf rvecs_in,
    bm_condmat_buf h_r_in, bm_condmat_buf evals_out, bm_condmat_buf vel_out,
    bm_condmat_buf evecs_out, const bm_condmat_bands_params *params,
    bm_condmat_info *info);

bm_status bm_gpu_condmat_chern_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf rvecs_in, bm_condmat_buf h_r_in,
    bm_condmat_buf gauge_in, bm_condmat_buf chern_out, bm_condmat_buf berry_out,
    bm_condmat_buf wilson_out, const bm_condmat_chern_params *params,
    bm_condmat_info *info);

bm_status bm_gpu_condmat_kpm_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf row_ptr_in, bm_condmat_buf col_idx_in,
    bm_condmat_buf vals_in, bm_condmat_buf v_vals_in,
    bm_condmat_buf energies_in, bm_condmat_buf moments_out,
    bm_condmat_buf dos_out, bm_condmat_buf cond_out,
    const bm_condmat_kpm_params *params, bm_condmat_info *info);

bm_status bm_gpu_condmat_negf_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf energies_in, bm_condmat_buf h0_l_in,
    bm_condmat_buf v_l_in, bm_condmat_buf h0_r_in, bm_condmat_buf v_r_in,
    bm_condmat_buf h_dev_in, bm_condmat_buf v_dev_in,
    bm_condmat_buf disorder_in, bm_condmat_buf trans_out,
    bm_condmat_buf ldos_out, bm_condmat_buf refl_out,
    const bm_condmat_negf_params *params, bm_condmat_info *info);

bm_status bm_gpu_condmat_phonon_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf qpts_in, bm_condmat_buf rvecs_in,
    bm_condmat_buf fc_in, bm_condmat_buf masses_in, bm_condmat_buf temps_in,
    bm_condmat_buf omega_out, bm_condmat_buf pol_out,
    bm_condmat_buf thermo_out, const bm_condmat_phonon_params *params,
    bm_condmat_info *info);

bm_status bm_gpu_condmat_bdg_f32(
    bm_gpu_condmat *ctx, bm_condmat_buf h0_in, bm_condmat_buf sweeps_in,
    bm_condmat_buf u_site_in, bm_condmat_buf delta_init_in,
    bm_condmat_buf delta_out, bm_condmat_buf evals_out,
    bm_condmat_buf evecs_out, bm_condmat_buf metrics_out,
    const bm_condmat_bdg_params *params, bm_condmat_info *info);

#ifdef __cplusplus
}
#endif

#endif
