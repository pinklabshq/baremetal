// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CHEM_H
#define BAREMETAL_CHEM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Quantum Chemistry, Analytical Gaussian Molecular
// Integrals, Direct RHF-SCF + Pulay DIIS, and Molecular DFT Becke-Grid XC
// Engine across 10-core normal-mode ARM64 NEON / Dual-SME2 CPU, runtime-
// compiled Metal GPU (MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution (zero Apple compute framework dependencies):
//   1. High-Accuracy Vectorized Boys Function F_m(T) (m <= 8, < 2 ULP across
//      T in [0, inf)) & Analytical 1-Electron Molecular Integrals: contracted
//      Cartesian Gaussian (s, p, d shells, L <= 2) Overlap S, Kinetic Energy
//      T, and Nuclear-Electron Attraction V via McMurchie-Davidson / Obara-
//      Saika recurrences.
//   2. Batched 4-Center Cartesian Gaussian Two-Electron Repulsion Integrals
//      (ERI) (mu nu | lam sig) with exact Schwarz inequality screening
//      |(mu nu | lam sig)| <= Q_{mu nu} Q_{lam sig} and axis-collapsed
//      Hermite recurrence.
//   3. Direct Schwarz-Screened Coulomb (J) and Exact Hartree-Fock Exchange
//      (K) Fock Matrix Construction on the fly (zero O(N^4) ERI tensor
//      storage) with 48-bit Knuth TwoSum compensated reductions.
//   4. Single-Command-Buffer Direct Closed-Shell RHF Self-Consistent Field
//      (SCF) Solver with symmetric Lowdin orthogonalization X = S^(-1/2),
//      on-the-fly direct J/K Fock builds, Pulay DIIS commutator error
//      e = X^T (F P S - S P F) X extrapolation, baremetal symmetric
//      eigensolve, and GPU indirect-dispatch early convergence.
//   5. Molecular DFT Becke-Grid Exchange-Correlation Potential & Energy
//      Assembly supporting Slater + VWN5 LDA and PBE GGA (with PW92
//      correlation), exact GTO values and gradients on quadrature grids,
//      and symmetric V^xc_{mu nu} = dE_xc / dP_{mu nu}.
//   6. Whole-Machine Unified-Memory BM_CHEM_HETERO across 128B cache-line-
//      disjoint row / quartet / grid boundaries with P-state-resilient
//      adaptive calibration and 64-call periodic recalibration.
//
// Basis & buffer conventions (strictly flat, pointer-free, private-buffer and
// 4-byte-offset off4 = 4u safe on every buffer slot):
//   - Cartesian angular momentum ordering per shell of degree L in {0, 1, 2}:
//       L = 0 (s, 1 func):  (0,0,0)
//       L = 1 (p, 3 funcs): (1,0,0), (0,1,0), (0,0,1)
//       L = 2 (d, 6 funcs): (2,0,0), (1,1,0), (1,0,1), (0,2,0), (0,1,1), (0,0,2)
//   - Cartesian normalization factor n_cart(lx, ly, lz) =
//       1 / sqrt((2*lx-1)!! * (2*ly-1)!! * (2*lz-1)!!) is applied
//       automatically by all integral and grid-evaluation routines (1 for s, p,
//       dxy/dxz/dyz; 1/sqrt(3) for dxx/dyy/dzz).
//   - prim_data stores 2 floats per primitive: {alpha, eff_coeff}, where
//     alpha > 0 and eff_coeff = c_shell * d_p * (2*alpha/pi)^(3/4) *
//     (4*alpha)^(L/2) (produced by bm_chem_shell_normalize_f32 so S_{mm} = 1).
//   - shell_geom stores 4 floats per shell: {Ax, Ay, Az, 0.0f} (Bohr).
//   - shell_meta stores 4 uint32_t per shell: {L, prim_offset, n_prim,
//     bf_offset}, with contiguous non-overlapping bf_offset starting at 0 and
//     summing to n_bf.
//   - atom_xyzq stores 4 floats per atom: {x, y, z, Z} (Bohr, Z >= 0).
//   - quartets stores 4 uint32_t per quartet: {mu, nu, lam, sig} in [0, n_bf).
//   - grid_xyzw stores 4 floats per quadrature point: {x, y, z, weight} with
//     weight >= 0.
//   - Every _encode API accepts an optional summary_buf (16 bytes, 4 floats)
//     reporting distinct status codes in summary_out[3]:
//       0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.
//     BM_ERR_NONFINITE (1.0f) takes strict priority over BM_ERR_RANGE (2.0f).

#define BM_CHEM_MAX_THREADS 16u
#define BM_CHEM_SUMMARY_FLOATS 4u
#define BM_CHEM_MAX_L 2u
#define BM_CHEM_MAX_BOYS_M 8u
#define BM_CHEM_MAX_PRIM 16u
#define BM_CHEM_MAX_SHELLS 8192u
#define BM_CHEM_MAX_BF 4096u
#define BM_CHEM_MAX_ATOMS 4096u
#define BM_CHEM_MAX_SCF_BF 512u
#define BM_CHEM_MAX_SCF_ITERS 256u
#define BM_CHEM_MAX_DIIS 12u

// Operation flag bits (validated per operation; unknown bits return BM_ERR_ARG).
#define BM_CHEM_FLAG_SCF_NO_DIIS (1u << 0)
#define BM_CHEM_FLAG_SCF_FIXED_ITERS (1u << 1)

// Execution placement for bm_gpu_chem.
typedef enum bm_chem_mode {
    BM_CHEM_AUTO = 0,
    BM_CHEM_GPU = 1,
    BM_CHEM_CPU = 2,
    BM_CHEM_HETERO = 3
} bm_chem_mode;

// Exchange-correlation functional for molecular DFT grid assembly.
//   BM_CHEM_XC_LDA: Slater exchange + VWN5 paramagnetic correlation.
//   BM_CHEM_XC_PBE: Perdew-Burke-Ernzerhof GGA exchange + PW92/PBE correlation.
typedef enum bm_chem_xc_functional {
    BM_CHEM_XC_LDA = 0,
    BM_CHEM_XC_PBE = 1
} bm_chem_xc_functional;

// Flat basis-set and molecular geometry counts.
typedef struct bm_chem_basis_desc {
    uint32_t n_atoms;  // >= 1 for 1e and RHF-SCF; may be 0 for ERI/Fock/DFT
    uint32_t n_shells; // 1 .. BM_CHEM_MAX_SHELLS
    uint32_t n_bf;     // 1 .. BM_CHEM_MAX_BF, == sum_s n_cart(L_s)
    uint32_t n_prims;  // >= n_shells
} bm_chem_basis_desc;

// 1. Analytical 1-electron molecular integrals (S, T, V).
typedef struct bm_chem_one_electron_params {
    bm_chem_basis_desc basis;
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_chem_one_electron_params;

// 2. Batched 4-center Cartesian Gaussian ERI evaluation with Schwarz screening.
typedef struct bm_chem_eri_params {
    bm_chem_basis_desc basis;
    uint32_t n_quartets;
    float schwarz_tol; // >= 0.0f; 0.0f evaluates all quartets unscreened
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_chem_eri_params;

// 3. Direct Schwarz-screened Coulomb (J) & Exact HF Exchange (K) Fock build.
typedef struct bm_chem_fock_params {
    bm_chem_basis_desc basis;
    float schwarz_tol; // >= 0.0f; 0.0f evaluates all shell quartets
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_chem_fock_params;

// 4. Direct closed-shell RHF-SCF + Pulay DIIS solver.
typedef struct bm_chem_rhf_scf_params {
    bm_chem_basis_desc basis;
    uint32_t n_electrons; // even, >= 2, n_electrons / 2 <= n_bf
    uint32_t max_iter;    // 1 .. BM_CHEM_MAX_SCF_ITERS
    uint32_t diis_max;    // 0 -> default 8u; else 2 .. BM_CHEM_MAX_DIIS
    float energy_tol;     // >= 0.0f; 0.0f -> default 1e-6f Ha
    float comm_tol;       // >= 0.0f; 0.0f -> default 1e-5f
    float schwarz_tol;    // >= 0.0f; 0.0f -> default 1e-10f
    uint32_t threads;
    uint32_t flags; // 0 | BM_CHEM_FLAG_SCF_NO_DIIS | BM_CHEM_FLAG_SCF_FIXED_ITERS
} bm_chem_rhf_scf_params;

// 5. Molecular DFT Becke-grid XC potential & energy assembly.
typedef struct bm_chem_dft_xc_params {
    bm_chem_basis_desc basis;
    uint32_t n_grid;
    bm_chem_xc_functional functional;
    float rho_tol; // >= 0.0f; 0.0f -> default 1e-12f
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_chem_dft_xc_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep steady-state MTLSharedEvent spin-wait without GPU
// timestamp readback.
typedef struct bm_chem_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t scf_iters;
    int scf_converged;
    double e_nuc;
    double e_elec;
    double e_tot;
    double comm_norm;
    double e_xc;
    double n_elec_grid;
    double gpu_ns;
} bm_chem_info;

// ---------------------------------------------------------------------------
// Pure Helpers & Parameter Validators
// ---------------------------------------------------------------------------

// Returns the number of Cartesian components for angular momentum L (0->1,
// 1->3, 2->6; 0 for L > BM_CHEM_MAX_L).
uint32_t bm_chem_shell_ncart(uint32_t L);

// Evaluates Boys functions F_0(T) .. F_{m_max}(T) for m_max <= BM_CHEM_MAX_BOYS_M
// and finite T >= 0 to < 2 ULP across T in [0, inf). Returns BM_ERR_ARG on
// NULL out, BM_ERR_NONFINITE on non-finite T, and BM_ERR_RANGE on m_max > 8
// or T < 0.
bm_status bm_chem_boys_f32(uint32_t m_max, float T, float *out);
bm_status bm_chem_boys_f64(uint32_t m_max, double T, double *out);

// Converts raw Gaussian exponents alphas[0..n_prim-1] (> 0) and contraction
// coefficients raw_coeffs[0..n_prim-1] of a shell with angular momentum L <= 2
// into primitive-normalized effective coefficients eff_coeffs_out[0..n_prim-1]
// so the contracted shell has exact self-overlap S_{mu mu} = 1.0.
bm_status bm_chem_shell_normalize_f32(uint32_t L, uint32_t n_prim,
                                      const float *alphas,
                                      const float *raw_coeffs,
                                      float *eff_coeffs_out);

bm_status bm_chem_basis_desc_check(const bm_chem_basis_desc *basis,
                                   int require_atoms);
bm_status bm_chem_one_electron_params_check(
    const bm_chem_one_electron_params *p);
bm_status bm_chem_eri_params_check(const bm_chem_eri_params *p);
bm_status bm_chem_fock_params_check(const bm_chem_fock_params *p);
bm_status bm_chem_rhf_scf_params_check(const bm_chem_rhf_scf_params *p);
bm_status bm_chem_dft_xc_params_check(const bm_chem_dft_xc_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON + Dual-SME2 Helpers)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_chem_one_electron_f32(
    const float *atom_xyzq, const float *shell_geom, const uint32_t *shell_meta,
    const float *prim_data, float *s_out, float *t_out, float *v_out,
    const bm_chem_one_electron_params *params, bm_chem_info *info);

bm_status bm_cpu_chem_eri_f32(const float *shell_geom,
                              const uint32_t *shell_meta,
                              const float *prim_data, const uint32_t *quartets,
                              float *eri_out, const bm_chem_eri_params *params,
                              bm_chem_info *info);

bm_status bm_cpu_chem_fock_build_f32(const float *shell_geom,
                                     const uint32_t *shell_meta,
                                     const float *prim_data,
                                     const float *density, float *j_out,
                                     float *k_out,
                                     const bm_chem_fock_params *params,
                                     bm_chem_info *info);

bm_status bm_cpu_chem_rhf_scf_f32(
    const float *atom_xyzq, const float *shell_geom, const uint32_t *shell_meta,
    const float *prim_data, float *density_out, float *fock_out, float *eps_out,
    float *coeff_out, float *energies_out,
    const bm_chem_rhf_scf_params *params, bm_chem_info *info);

bm_status bm_cpu_chem_dft_xc_f32(const float *shell_geom,
                                 const uint32_t *shell_meta,
                                 const float *prim_data, const float *grid_xyzw,
                                 const float *density, float *vxc_out,
                                 float *exc_ne_out,
                                 const bm_chem_dft_xc_params *params,
                                 bm_chem_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON / Dual-SME2) Chem Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_chem bm_gpu_chem;

bm_status bm_gpu_chem_create(void *device, void *queue, bm_chem_mode mode,
                             bm_gpu_chem **out, char *message,
                             size_t message_size);
void bm_gpu_chem_free(bm_gpu_chem *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_CHEM_HETERO splits, or restores
// adaptive shape-keyed calibration when gpu_frac == 0.0f.
bm_status bm_gpu_chem_set_split(bm_gpu_chem *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off4 = 4u supported on every buffer slot). Pre-allocate ALL
// scratch and validate ALL bounds, full M x M and M x N overlaps, and exact
// PSO threadgroup limits BEFORE opening any compute encoder on cb. Recycle
// scratch via a per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - one_electron_f32_encode: s_out, t_out, v_out (n_bf * n_bf * 4 B each),
//                              optional summary (16 B)
//   - eri_f32_encode:          eri_out (n_quartets * 4 B),
//                              optional summary (16 B)
//   - fock_build_f32_encode:   j_out (n_bf * n_bf * 4 B),
//                              k_out (n_bf * n_bf * 4 B),
//                              optional summary (16 B)
//   - rhf_scf_f32_encode:      density_out (n_bf * n_bf * 4 B),
//                              optional fock_out (n_bf * n_bf * 4 B),
//                              eps_out (n_bf * 4 B),
//                              optional coeff_out (n_bf * n_bf * 4 B),
//                              optional energies_out (16 B: E_tot, E_elec,
//                              E_nuc, comm_norm),
//                              optional summary (16 B)
//   - dft_xc_f32_encode:       vxc_out (n_bf * n_bf * 4 B),
//                              optional exc_ne_out (8 B: E_xc, N_e_grid),
//                              optional summary (16 B)

bm_status bm_gpu_chem_one_electron_f32_encode(
    bm_gpu_chem *ctx, void *cb, void *atom_xyzq_buf, size_t atom_xyzq_off,
    void *shell_geom_buf, size_t shell_geom_off, void *shell_meta_buf,
    size_t shell_meta_off, void *prim_data_buf, size_t prim_data_off,
    void *s_out_buf, size_t s_out_off, void *t_out_buf, size_t t_out_off,
    void *v_out_buf, size_t v_out_off, void *summary_buf, size_t summary_off,
    const bm_chem_one_electron_params *params);

bm_status bm_gpu_chem_eri_f32_encode(
    bm_gpu_chem *ctx, void *cb, void *shell_geom_buf, size_t shell_geom_off,
    void *shell_meta_buf, size_t shell_meta_off, void *prim_data_buf,
    size_t prim_data_off, void *quartets_buf, size_t quartets_off,
    void *eri_out_buf, size_t eri_out_off, void *summary_buf,
    size_t summary_off, const bm_chem_eri_params *params);

bm_status bm_gpu_chem_fock_build_f32_encode(
    bm_gpu_chem *ctx, void *cb, void *shell_geom_buf, size_t shell_geom_off,
    void *shell_meta_buf, size_t shell_meta_off, void *prim_data_buf,
    size_t prim_data_off, void *density_buf, size_t density_off,
    void *j_out_buf, size_t j_out_off, void *k_out_buf, size_t k_out_off,
    void *summary_buf, size_t summary_off, const bm_chem_fock_params *params);

bm_status bm_gpu_chem_rhf_scf_f32_encode(
    bm_gpu_chem *ctx, void *cb, void *atom_xyzq_buf, size_t atom_xyzq_off,
    void *shell_geom_buf, size_t shell_geom_off, void *shell_meta_buf,
    size_t shell_meta_off, void *prim_data_buf, size_t prim_data_off,
    void *density_out_buf, size_t density_out_off, void *fock_out_buf,
    size_t fock_out_off, void *eps_out_buf, size_t eps_out_off,
    void *coeff_out_buf, size_t coeff_out_off, void *energies_out_buf,
    size_t energies_out_off, void *summary_buf, size_t summary_off,
    const bm_chem_rhf_scf_params *params);

bm_status bm_gpu_chem_dft_xc_f32_encode(
    bm_gpu_chem *ctx, void *cb, void *shell_geom_buf, size_t shell_geom_off,
    void *shell_meta_buf, size_t shell_meta_off, void *prim_data_buf,
    size_t prim_data_off, void *grid_xyzw_buf, size_t grid_xyzw_off,
    void *density_buf, size_t density_off, void *vxc_out_buf,
    size_t vxc_out_off, void *exc_ne_out_buf, size_t exc_ne_out_off,
    void *summary_buf, size_t summary_off,
    const bm_chem_dft_xc_params *params);

// Synchronous operations honoring ctx's configured bm_chem_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_CHEM_CPU and BM_CHEM_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_CHEM_GPU and BM_CHEM_AUTO (including
// minimal edge cases). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_chem_one_electron_f32(
    bm_gpu_chem *ctx, void *atom_xyzq_buf, void *shell_geom_buf,
    void *shell_meta_buf, void *prim_data_buf, void *s_out_buf, void *t_out_buf,
    void *v_out_buf, const bm_chem_one_electron_params *params,
    bm_chem_info *info);

bm_status bm_gpu_chem_eri_f32(bm_gpu_chem *ctx, void *shell_geom_buf,
                              void *shell_meta_buf, void *prim_data_buf,
                              void *quartets_buf, void *eri_out_buf,
                              const bm_chem_eri_params *params,
                              bm_chem_info *info);

bm_status bm_gpu_chem_fock_build_f32(bm_gpu_chem *ctx, void *shell_geom_buf,
                                     void *shell_meta_buf, void *prim_data_buf,
                                     void *density_buf, void *j_out_buf,
                                     void *k_out_buf,
                                     const bm_chem_fock_params *params,
                                     bm_chem_info *info);

bm_status bm_gpu_chem_rhf_scf_f32(bm_gpu_chem *ctx, void *atom_xyzq_buf,
                                  void *shell_geom_buf, void *shell_meta_buf,
                                  void *prim_data_buf, void *density_out_buf,
                                  void *fock_out_buf, void *eps_out_buf,
                                  void *coeff_out_buf, void *energies_out_buf,
                                  const bm_chem_rhf_scf_params *params,
                                  bm_chem_info *info);

bm_status bm_gpu_chem_dft_xc_f32(bm_gpu_chem *ctx, void *shell_geom_buf,
                                 void *shell_meta_buf, void *prim_data_buf,
                                 void *grid_xyzw_buf, void *density_buf,
                                 void *vxc_out_buf, void *exc_ne_out_buf,
                                 const bm_chem_dft_xc_params *params,
                                 bm_chem_info *info);

#ifdef __cplusplus
}
#endif

#endif
