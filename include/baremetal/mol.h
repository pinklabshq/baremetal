// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_MOL_H
#define BAREMETAL_MOL_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal biomolecular electrostatics, solvation, docking, and
// structural trajectory engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_mol.c), 20-core runtime-compiled Metal GPU (src/gpu_mol.m,
// MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (BM_MOL_HETERO), with zero Apple compute framework dependencies:
//   1. Shrake-Rupley Solvent-Accessible Surface Area (SASA) & Nonpolar
//      Solvation Energy over deterministic Fibonacci golden-spiral test spheres
//      (M in [32, 1024]) accelerated by exact 3D spatial-hash culling with
//      cell_size >= 2 * (r_max + r_probe).
//   2. Onufriev-Bashford-Case (OBC-II) Generalized Born (GBSA) Effective Born
//      Radii, Still Polar Solvation Energy, and Exact Analytical Forces
//      combining direct pairwise terms with the complete Born-radius chain rule.
//   3. Single-Command-Buffer 3D Linearized & Nonlinear Poisson-Boltzmann
//      (LPBE / NPBE) Geometric Full-Multigrid V-Cycle Solver using 3D Red-Black
//      Newton-Gauss-Seidel smoothing, harmonic face dielectrics, overflow-safe
//      sinh/cosh updates, and threadgroup-SRAM coarse solves.
//   4. Single-Command-Buffer 3D FFT Rigid-Body Protein-Protein Docking
//      (Katchalski-Katzir shape complementarity + electrostatics) with
//      trilinear ligand voxelization, self-contained baremetal 3D complex FFT
//      and fused Z-spectral conjugate multiply, and deterministic Top-K pose
//      extraction.
//   5. Batched Horn Quaternion Kabsch Optimal Proper SO(3) Superposition
//      (det R = +1 exact, strictly reflection-free), Translation, Aligned
//      Coordinates, and Overflow/Underflow-Safe RMSD over MD trajectories.
//   6. Batched Trajectory All-Pairs Distance Matrices, Binary / Smooth-Sigmoid
//      Contact Maps, Native Contact Fraction Q(b), and Periodic / Non-Periodic
//      Radial Distribution Function g(r) Histograms.
//
// Buffer & composable Metal _encode conventions:
//   - pos_rad arrays store 4 float32 values per atom: {x, y, z, radius}
//     (16 bytes per atom).
//   - force_out, coords, and aligned_out arrays store 4 float32 values per
//     atom: {x, y, z, 0} (16 bytes per atom).
//   - rec_grid stores interleaved complex float32 pairs {re, im} in row-major
//     [nz, ny, nx] order (8 bytes per voxel).
//   - lig_vals stores 2 float32 values per ligand atom: {shape_val, elec_val}
//     (8 bytes per atom).
//   - rotations stores 9 float32 values per orientation (row-major 3x3 SO(3)
//     matrix, 36 bytes per orientation).
//   - top_poses_out stores bm_mol_dock_pose records (16 bytes each).
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off4 = 4u is supported on every buffer slot).
//   - Every _encode API accepts an optional summary buffer (BM_MOL_SUMMARY_WORDS
//     32-bit words = 32 bytes):
//       words[0..2] (float):    operation metrics (total / aux / peak or RMS)
//       words[3]    (float):    status code: 0.0f = BM_OK,
//                               1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//       words[4]    (uint32_t): exact count (points, iterations, poses, frames)
//       words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//       words[6..7] (uint32_t): auxiliary / reserved (0)

#define BM_MOL_MAX_THREADS 16u
#define BM_MOL_SASA_MIN_PTS 32u
#define BM_MOL_SASA_MAX_PTS 1024u
#define BM_MOL_PB_MIN_AXIS 4u
#define BM_MOL_PB_MAX_AXIS 512u
#define BM_MOL_PB_MAX_VCYCLES 64u
#define BM_MOL_PB_MAX_SWEEPS 16u
#define BM_MOL_PB_MAX_COARSE_ITERS 128u
#define BM_MOL_DOCK_MIN_AXIS 8u
#define BM_MOL_DOCK_MAX_AXIS 256u
#define BM_MOL_DOCK_MAX_TOPK 64u
#define BM_MOL_RDF_MAX_BINS 1024u
#define BM_MOL_SUMMARY_WORDS 8u

// Execution placement for bm_gpu_mol.
typedef enum bm_mol_mode {
    BM_MOL_AUTO = 0,
    BM_MOL_GPU = 1,
    BM_MOL_CPU = 2,
    BM_MOL_HETERO = 3
} bm_mol_mode;

// Poisson-Boltzmann equation formulation.
typedef enum bm_mol_pb_eq {
    BM_MOL_PB_LINEAR = 0,
    BM_MOL_PB_NONLINEAR = 1
} bm_mol_pb_eq;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_mol_buf {
    void *buf;
    size_t off;
} bm_mol_buf;

// Top-K rigid-body docking translational pose (16 bytes).
typedef struct bm_mol_dock_pose {
    uint32_t tx;
    uint32_t ty;
    uint32_t tz;
    float score;
} bm_mol_dock_pose;

// 1. Shrake-Rupley SASA & nonpolar solvation parameters.
typedef struct bm_mol_sasa_params {
    uint32_t n;            // >= 1 atoms
    uint32_t n_sphere_pts; // M in [BM_MOL_SASA_MIN_PTS, BM_MOL_SASA_MAX_PTS]
    float probe_radius;    // >= 0 (typical 1.4f Angstroms)
    uint32_t threads;      // 0 = auto, <= BM_MOL_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_mol_sasa_params;

// 2. OBC-II Generalized Born (GBSA) parameters.
typedef struct bm_mol_gbsa_params {
    uint32_t n;          // >= 1 atoms
    float eps_in;        // > 0 solute dielectric (typical 1.0f)
    float eps_out;       // > 0 solvent dielectric (typical 78.5f)
    float coulomb_const; // > 0 prefactor (1.0f reduced or 332.0637f kcal*A/mol)
    float radius_offset; // >= 0 intrinsic offset (0.09f OBC-II; 0.0f allowed)
    float obc_alpha;     // OBC-II alpha (default 1.0f)
    float obc_beta;      // OBC-II beta  (default 0.8f)
    float obc_gamma;     // OBC-II gamma (default 4.85f)
    uint32_t threads;    // 0 = auto, <= BM_MOL_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_mol_gbsa_params;

// 3. 3D Linearized / Nonlinear Poisson-Boltzmann Multigrid solver parameters.
typedef struct bm_mol_pb_params {
    uint32_t nx;          // in [BM_MOL_PB_MIN_AXIS, BM_MOL_PB_MAX_AXIS]
    uint32_t ny;          // in [BM_MOL_PB_MIN_AXIS, BM_MOL_PB_MAX_AXIS]
    uint32_t nz;          // in [BM_MOL_PB_MIN_AXIS, BM_MOL_PB_MAX_AXIS]
    float h;              // uniform grid spacing > 0
    bm_mol_pb_eq eq_type; // BM_MOL_PB_LINEAR or BM_MOL_PB_NONLINEAR
    uint32_t n_vcycles;   // in [1, BM_MOL_PB_MAX_VCYCLES]
    uint32_t nu1;         // pre-smoothing sweeps (0 -> 2, max 16)
    uint32_t nu2;         // post-smoothing sweeps (0 -> 2, max 16)
    uint32_t coarse_iters;// coarsest-grid sweeps (0 -> 32, max 128)
    float tol;            // optional relative residual tolerance >= 0
    uint32_t threads;     // 0 = auto, <= BM_MOL_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_mol_pb_params;

// 4. 3D FFT rigid-body protein-protein docking parameters.
// Cross-correlation convention:
//   C_b(t) = Re(IFFT3D(conj(FFT3D(R)) * FFT3D(L_b)))(t)
//          = sum_x (R_re(x) * L_b_re(x + t) + R_im(x) * L_b_im(x + t))
// where indices wrap modulo (nx, ny, nz).
typedef struct bm_mol_fft_dock_params {
    uint32_t nx;             // power of two in [8, 256]
    uint32_t ny;             // power of two in [8, 256]
    uint32_t nz;             // power of two in [8, 256]
    uint32_t n_lig_atoms;    // >= 1 ligand atoms
    uint32_t n_orientations; // >= 1 rotational orientations
    uint32_t top_k;          // in [1, min(BM_MOL_DOCK_MAX_TOPK, nx*ny*nz)]
    float h;                 // voxel spacing > 0
    float origin_x;          // ligand voxelization center offset X
    float origin_y;          // ligand voxelization center offset Y
    float origin_z;          // ligand voxelization center offset Z
    uint32_t threads;        // 0 = auto, <= BM_MOL_MAX_THREADS
    uint32_t flags;          // must be 0
} bm_mol_fft_dock_params;

// 5. Batched Horn quaternion Kabsch SO(3) superposition & RMSD parameters.
typedef struct bm_mol_kabsch_params {
    uint32_t batch;   // B >= 1 trajectory frames
    uint32_t n_atoms; // N >= 1 atoms per frame
    uint32_t threads; // 0 = auto, <= BM_MOL_MAX_THREADS
    uint32_t flags;   // must be 0
} bm_mol_kabsch_params;

// 6. Batched trajectory contact map, distance matrix, Q(b) & RDF parameters.
typedef struct bm_mol_contact_params {
    uint32_t batch;   // B >= 1 trajectory frames
    uint32_t n_atoms; // N >= 2 atoms/residues per frame
    float r0;         // contact cutoff distance > 0
    float beta;       // >= 0: 0 = binary (d < r0), > 0 = sigmoid(beta*(r0-d))
    float rdf_r_max;  // > 0 when n_bins > 0, else >= 0
    uint32_t n_bins;  // in [0, BM_MOL_RDF_MAX_BINS]
    float box_x;      // > 0 for periodic minimum-image X, 0 = non-periodic
    float box_y;      // > 0 for periodic minimum-image Y, 0 = non-periodic
    float box_z;      // > 0 for periodic minimum-image Z, 0 = non-periodic
    uint32_t threads; // 0 = auto, <= BM_MOL_MAX_THREADS
    uint32_t flags;   // must be 0
} bm_mol_contact_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep steady-state MTLSharedEvent spin waits without timestamp
// readback overhead.
typedef struct bm_mol_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t converged;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_mol_info;

// ---------------------------------------------------------------------------
// Pure Helpers, Analytical Constructors & Parameter Validators
// ---------------------------------------------------------------------------

bm_mol_gbsa_params bm_mol_gbsa_params_default(uint32_t n);

// Writes m deterministic radius-1 Fibonacci golden-spiral test points into
// pts_xyz4 ([m, 4] float32: {ux, uy, uz, 0.0f}).
bm_status bm_mol_fibonacci_sphere(uint32_t m, float *pts_xyz4);

// Constructs spatially varying dielectric map eps_out, ionic screening map
// kappa2_out, trilinear-spread charge density rho_out, and Debye-Huckel
// Dirichlet boundary condition phi_init_out on [nz, ny, nx] from n_atoms
// spheres pos_rad ({x, y, z, r_i}) and charges q_i.
bm_status bm_mol_pb_setup_atoms_f32(
    const float *pos_rad, const float *charges, uint32_t n_atoms, uint32_t nx,
    uint32_t ny, uint32_t nz, float h, float origin_x, float origin_y,
    float origin_z, float eps_in, float eps_out, float kappa_solvent,
    float ion_radius, float *eps_map_out, float *kappa2_map_out, float *rho_out,
    float *phi_init_out);

// Voxelizes n_atoms coordinates ({x, y, z, r}) and complex values ({re, im})
// into an interleaved complex [nz, ny, nx, 2] grid via periodic trilinear
// cloud-in-cell spreading.
bm_status bm_mol_dock_voxelize_grid_f32(const float *pos_rad,
                                        const float *vals_re_im,
                                        uint32_t n_atoms, uint32_t nx,
                                        uint32_t ny, uint32_t nz, float h,
                                        float origin_x, float origin_y,
                                        float origin_z, float *grid_out);

bm_status bm_mol_sasa_params_check(const bm_mol_sasa_params *p);
bm_status bm_mol_gbsa_params_check(const bm_mol_gbsa_params *p);
bm_status bm_mol_pb_params_check(const bm_mol_pb_params *p);
bm_status bm_mol_fft_dock_params_check(const bm_mol_fft_dock_params *p);
bm_status bm_mol_kabsch_params_check(const bm_mol_kabsch_params *p);
bm_status bm_mol_contact_params_check(const bm_mol_contact_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_mol_sasa_f32(const float *pos_rad, const float *gamma,
                              float *area_out, uint32_t *exposed_out,
                              double *total_area_out, double *total_energy_out,
                              const bm_mol_sasa_params *params,
                              bm_mol_info *info);

bm_status bm_cpu_mol_gbsa_f32(const float *pos_rad, const float *charges,
                              const float *scales, float *born_rad_out,
                              float *force_out, double *energy_out,
                              const bm_mol_gbsa_params *params,
                              bm_mol_info *info);

bm_status bm_cpu_mol_pb_solve_f32(const float *eps_map, const float *kappa2_map,
                                  const float *rho, const float *phi_init,
                                  float *phi_out, double *rel_resid_out,
                                  const bm_mol_pb_params *params,
                                  bm_mol_info *info);

bm_status bm_cpu_mol_fft_dock_f32(const float *rec_grid, const float *lig_pos,
                                  const float *lig_vals, const float *rotations,
                                  bm_mol_dock_pose *top_poses_out,
                                  float *corr_out,
                                  const bm_mol_fft_dock_params *params,
                                  bm_mol_info *info);

bm_status bm_cpu_mol_kabsch_rmsd_f32(const float *mobile, const float *ref,
                                     const float *weights, float *rot_out,
                                     float *trans_out, float *rmsd_out,
                                     float *aligned_out,
                                     const bm_mol_kabsch_params *params,
                                     bm_mol_info *info);

bm_status bm_cpu_mol_contact_map_f32(const float *coords,
                                     const float *native_mask, float *dist_out,
                                     float *contact_out, float *q_out,
                                     uint32_t *rdf_counts_out,
                                     float *rdf_gr_out,
                                     const bm_mol_contact_params *params,
                                     bm_mol_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Mol Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_mol bm_gpu_mol;

bm_status bm_gpu_mol_create(void *device, void *queue, bm_mol_mode mode,
                            bm_gpu_mol **out, char *message,
                            size_t message_size);
void bm_gpu_mol_free(bm_gpu_mol *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_MOL_HETERO splits, or restores
// adaptive shape-keyed calibration when gpu_frac == 0.0f. Values outside
// [0.0f, 1.0f) return BM_ERR_RANGE.
bm_status bm_gpu_mol_set_split(bm_gpu_mol *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off4 = 4u supported on every buffer slot, guarded against
// 32-bit offset wraparound). Pre-allocate ALL scratch and validate ALL bounds,
// full M x M and M x N overlaps, and exact PSO threadgroup / simdgroup limits
// BEFORE opening any compute encoder on cb. Recycle scratch via a per-slot
// MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - sasa_f32_encode:        area_out (N * 4 B),
//                             exposed_out (N * 4 B, optional),
//                             summary (32 B, optional)
//   - gbsa_f32_encode:        born_rad_out (N * 4 B),
//                             force_out (N * 16 B, optional),
//                             summary (32 B, optional)
//   - pb_solve_f32_encode:    phi_out (nx * ny * nz * 4 B),
//                             summary (32 B, optional)
//   - fft_dock_f32_encode:    top_poses_out (B * top_k * 16 B),
//                             corr_out (B * nx * ny * nz * 4 B, optional),
//                             summary (32 B, optional)
//   - kabsch_rmsd_f32_encode: rot_out (B * 36 B),
//                             trans_out (B * 16 B),
//                             rmsd_out (B * 4 B),
//                             aligned_out (B * N * 16 B, optional),
//                             summary (32 B, optional)
//   - contact_map_f32_encode: dist_out (B * N * N * 4 B, optional),
//                             contact_out (B * N * N * 4 B, optional),
//                             q_out (B * 4 B, optional),
//                             rdf_counts_out (n_bins * 4 B, optional),
//                             rdf_gr_out (n_bins * 4 B, optional),
//                             summary (32 B, optional)

bm_status bm_gpu_mol_sasa_f32_encode(bm_gpu_mol *ctx, void *cb,
                                     bm_mol_buf pos_rad, bm_mol_buf gamma,
                                     bm_mol_buf area_out,
                                     bm_mol_buf exposed_out, bm_mol_buf summary,
                                     const bm_mol_sasa_params *params);

bm_status bm_gpu_mol_gbsa_f32_encode(bm_gpu_mol *ctx, void *cb,
                                     bm_mol_buf pos_rad, bm_mol_buf charges,
                                     bm_mol_buf scales, bm_mol_buf born_rad_out,
                                     bm_mol_buf force_out, bm_mol_buf summary,
                                     const bm_mol_gbsa_params *params);

bm_status bm_gpu_mol_pb_solve_f32_encode(bm_gpu_mol *ctx, void *cb,
                                         bm_mol_buf eps_map,
                                         bm_mol_buf kappa2_map, bm_mol_buf rho,
                                         bm_mol_buf phi_init,
                                         bm_mol_buf phi_out, bm_mol_buf summary,
                                         const bm_mol_pb_params *params);

bm_status bm_gpu_mol_fft_dock_f32_encode(
    bm_gpu_mol *ctx, void *cb, bm_mol_buf rec_grid, bm_mol_buf lig_pos,
    bm_mol_buf lig_vals, bm_mol_buf rotations, bm_mol_buf top_poses_out,
    bm_mol_buf corr_out, bm_mol_buf summary,
    const bm_mol_fft_dock_params *params);

bm_status bm_gpu_mol_kabsch_rmsd_f32_encode(
    bm_gpu_mol *ctx, void *cb, bm_mol_buf mobile, bm_mol_buf ref,
    bm_mol_buf weights, bm_mol_buf rot_out, bm_mol_buf trans_out,
    bm_mol_buf rmsd_out, bm_mol_buf aligned_out, bm_mol_buf summary,
    const bm_mol_kabsch_params *params);

bm_status bm_gpu_mol_contact_map_f32_encode(
    bm_gpu_mol *ctx, void *cb, bm_mol_buf coords, bm_mol_buf native_mask,
    bm_mol_buf dist_out, bm_mol_buf contact_out, bm_mol_buf q_out,
    bm_mol_buf rdf_counts_out, bm_mol_buf rdf_gr_out, bm_mol_buf summary,
    const bm_mol_contact_params *params);

// Synchronous operations honoring ctx's configured bm_mol_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_MOL_CPU and BM_MOL_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_MOL_GPU and BM_MOL_AUTO (routing to
// GPU even for 1-item inputs). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_mol_sasa_f32(bm_gpu_mol *ctx, bm_mol_buf pos_rad,
                              bm_mol_buf gamma, bm_mol_buf area_out,
                              bm_mol_buf exposed_out, double *total_area_out,
                              double *total_energy_out,
                              const bm_mol_sasa_params *params,
                              bm_mol_info *info);

bm_status bm_gpu_mol_gbsa_f32(bm_gpu_mol *ctx, bm_mol_buf pos_rad,
                              bm_mol_buf charges, bm_mol_buf scales,
                              bm_mol_buf born_rad_out, bm_mol_buf force_out,
                              double *energy_out,
                              const bm_mol_gbsa_params *params,
                              bm_mol_info *info);

bm_status bm_gpu_mol_pb_solve_f32(bm_gpu_mol *ctx, bm_mol_buf eps_map,
                                  bm_mol_buf kappa2_map, bm_mol_buf rho,
                                  bm_mol_buf phi_init, bm_mol_buf phi_out,
                                  double *rel_resid_out,
                                  const bm_mol_pb_params *params,
                                  bm_mol_info *info);

bm_status bm_gpu_mol_fft_dock_f32(bm_gpu_mol *ctx, bm_mol_buf rec_grid,
                                  bm_mol_buf lig_pos, bm_mol_buf lig_vals,
                                  bm_mol_buf rotations,
                                  bm_mol_buf top_poses_out, bm_mol_buf corr_out,
                                  const bm_mol_fft_dock_params *params,
                                  bm_mol_info *info);

bm_status bm_gpu_mol_kabsch_rmsd_f32(bm_gpu_mol *ctx, bm_mol_buf mobile,
                                     bm_mol_buf ref, bm_mol_buf weights,
                                     bm_mol_buf rot_out, bm_mol_buf trans_out,
                                     bm_mol_buf rmsd_out,
                                     bm_mol_buf aligned_out,
                                     const bm_mol_kabsch_params *params,
                                     bm_mol_info *info);

bm_status bm_gpu_mol_contact_map_f32(bm_gpu_mol *ctx, bm_mol_buf coords,
                                     bm_mol_buf native_mask,
                                     bm_mol_buf dist_out,
                                     bm_mol_buf contact_out, bm_mol_buf q_out,
                                     bm_mol_buf rdf_counts_out,
                                     bm_mol_buf rdf_gr_out,
                                     const bm_mol_contact_params *params,
                                     bm_mol_info *info);

#ifdef __cplusplus
}
#endif

#endif
