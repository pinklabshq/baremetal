// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_DEM_H
#define BAREMETAL_DEM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Discrete Element Method (DEM) granular physics,
// Hertz-Mindlin-Tsuji frictional contact, persistent tangential history, and
// multi-sphere rigid clump engine across 10-core pure normal-mode ARM64 NEON
// CPU (src/cpu_dem.c), 20-core runtime-compiled Metal GPU (src/gpu_dem.m,
// MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (BM_DEM_HETERO), with zero Apple compute framework dependencies:
//   1. Deterministic 3D Periodic & Bounded Spatial-Hash Broad-Phase & Contact
//      Pair List: counting-sort CSR cell offsets, ascending particle IDs per
//      cell, and lexicographically sorted (i, j) pairs with i < j within
//      cutoff r_i + r_j + skin (1T == 10T == GPU == HETERO bit-for-bit).
//   2. Hertz-Mindlin-Tsuji Nonlinear Viscoelastic Normal + Mindlin-Deresiewicz
//      Coulomb Tangential History + Rolling-Resistance (CDT / EPSD) Contact
//      Force & Torque Kernel with particle-particle and particle-wall (moving
//      planes, rotating drum cylinders, hopper cones, triangle-mesh facets)
//      interactions, optional linear/JKR cohesion, exact Newton 3rd-law force
//      balance, and exact angular momentum conservation.
//   3. Single-Command-Buffer Multi-Substep Granular Velocity-Verlet &
//      Persistent Contact-History Time-Stepper supporting single and batched
//      independent granular ensembles (B >= 1) in one MTLCommandBuffer.
//   4. Multi-Sphere Rigid Clump Assembly & Symplectic Quaternion Dynamics
//      Engine (Dullweber-Leimkuhler-McLachlan free-rigid-body splitting) with
//      intra-clump collision exclusion, exact versor normalization, and
//      asymmetric-top energy / angular momentum conservation.
//   5. Micro-Macro Granular Continuum Diagnostics: Love-Weber contact +
//      kinetic Cauchy stress tensor, contact fabric tensor, coordination
//      number, packing fraction, and granular kinetic temperature using
//      overflow/underflow-proof compensated double / scaled GPU reductions.
//
// Buffer & composable Metal _encode conventions:
//   - pos_rad arrays store 4 float32 values per sphere: {x, y, z, radius}
//     (16 bytes per sphere).
//   - vel_mass arrays store 4 float32 values per sphere: {vx, vy, vz, mass}
//     (16 bytes per sphere).
//   - omega, force, and torque arrays store 4 float32 values per item:
//     {x, y, z, 0} (16 bytes per item).
//   - Clump state arrays store 4 float32 values per clump:
//     pos_mass {x, y, z, M}, quat {qw, qx, qy, qz}, vel {vx, vy, vz, 0},
//     omega_body {wx, wy, wz, 0}, inertia {I1, I2, I3, 0}.
//   - local_spheres stores 4 float32 values per constituent sphere:
//     {lx, ly, lz, radius} in the parent clump's principal body frame.
//   - Persistent contact history stores hist_slots bm_dem_contact_slot records
//     (16 bytes each) per sphere; empty slots hold partner_id = BM_DEM_HIST_EMPTY.
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off4 = 4u is supported on every buffer slot).
//   - Every _encode API accepts an optional summary buffer (BM_DEM_SUMMARY_WORDS
//     32-bit words = 32 bytes):
//       words[0..2] (float):    operation metrics (RMS / peak / auxiliary)
//       words[3]    (float):    status code: 0.0f = BM_OK,
//                               1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//       words[4]    (uint32_t): exact count (pairs, contacts, or items)
//       words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//       words[6..7] (uint32_t): reserved (0)

#define BM_DEM_MAX_THREADS 16u
#define BM_DEM_MAX_GRID_AXIS 1024u
#define BM_DEM_MAX_CELLS (1u << 24)
#define BM_DEM_MAX_MATERIALS 8u
#define BM_DEM_MAX_WALLS 256u
#define BM_DEM_MAX_HIST_SLOTS 16u
#define BM_DEM_MAX_SUBSTEPS 256u
#define BM_DEM_MAX_CLUMP_SPHERES 32u
#define BM_DEM_SUMMARY_WORDS 8u
#define BM_DEM_DIAG_FLOATS 32u

#define BM_DEM_HIST_EMPTY 0xFFFFFFFFu
#define BM_DEM_HIST_WALL_BASE 0x80000000u

// Periodic boundary axis bitmask for bm_dem_grid_desc.periodic.
#define BM_DEM_PERIODIC_NONE 0u
#define BM_DEM_PERIODIC_X (1u << 0)
#define BM_DEM_PERIODIC_Y (1u << 1)
#define BM_DEM_PERIODIC_Z (1u << 2)
#define BM_DEM_PERIODIC_ALL 7u

// Operation flags (unknown bits return BM_ERR_ARG).
#define BM_DEM_FLAG_NONE 0u
// Keeps plane wall base points fixed across substeps even when vel . n != 0.
#define BM_DEM_FLAG_NO_WALL_MOVE (1u << 0)

// Execution placement for bm_gpu_dem.
typedef enum bm_dem_mode {
    BM_DEM_AUTO = 0,
    BM_DEM_GPU = 1,
    BM_DEM_CPU = 2,
    BM_DEM_HETERO = 3
} bm_dem_mode;

// Rolling resistance torque model.
typedef enum bm_dem_rolling_model {
    BM_DEM_ROLL_NONE = 0,
    BM_DEM_ROLL_CDT = 1,
    BM_DEM_ROLL_EPSD = 2
} bm_dem_rolling_model;

// Normal cohesion model.
typedef enum bm_dem_cohesion_model {
    BM_DEM_COH_NONE = 0,
    BM_DEM_COH_LINEAR = 1,
    BM_DEM_COH_JKR = 2
} bm_dem_cohesion_model;

// Analytical / facet wall geometry type.
typedef enum bm_dem_wall_type {
    BM_DEM_WALL_PLANE = 0,
    BM_DEM_WALL_CYLINDER = 1,
    BM_DEM_WALL_CONE = 2,
    BM_DEM_WALL_TRIANGLE = 3
} bm_dem_wall_type;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_dem_buf {
    void *buf;
    size_t off;
} bm_dem_buf;

// 3D uniform spatial grid descriptor. cell_size must satisfy
// 2 * r_max + skin <= cell_size for guaranteed 100% 27-cell recall.
typedef struct bm_dem_grid_desc {
    float origin_x;
    float origin_y;
    float origin_z;
    float cell_size;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t periodic; // bitmask of BM_DEM_PERIODIC_{X,Y,Z}
} bm_dem_grid_desc;

// Granular contact material properties (32 bytes).
typedef struct bm_dem_material {
    float youngs_modulus;    // E > 0
    float poisson_ratio;     // nu in (-1, 0.5)
    float restitution;       // e in (0, 1]
    float friction_s;        // Coulomb sliding friction coefficient mu_s >= 0
    float friction_r;        // rolling resistance coefficient mu_r >= 0
    float cohesion;          // surface energy density / cohesion strength >= 0
    uint32_t rolling_model;  // bm_dem_rolling_model
    uint32_t cohesion_model; // bm_dem_cohesion_model
} bm_dem_material;

// Analytical or triangle-mesh wall primitive (64 bytes).
//   BM_DEM_WALL_PLANE:    a = p0, b = inward normalized normal, c = vel,
//                         d = omega about p0
//   BM_DEM_WALL_CYLINDER: a = center p0, b = normalized axis, c = vel,
//                         d = {radius, half_len (0 = infinite), omega_axis}
//   BM_DEM_WALL_CONE:     a = base center p0, b = normalized axis, c = vel,
//                         d = {r0 at z_min, r1 at z_max, z_min},
//                         e = {z_max, omega_axis}
//   BM_DEM_WALL_TRIANGLE: a = v0, b = v1, c = v2, d = linear velocity
typedef struct bm_dem_wall {
    uint32_t type;
    uint32_t mat_id;
    float a[3];
    float b[3];
    float c[3];
    float d[3];
    float e[2];
} bm_dem_wall;

// Persistent tangential contact history slot (16 bytes).
typedef struct bm_dem_contact_slot {
    uint32_t partner_id; // particle j in [0, N-1], wall w as WALL_BASE | w,
                         // or BM_DEM_HIST_EMPTY when unused
    float dt_x;
    float dt_y;
    float dt_z;
} bm_dem_contact_slot;

// 1. Spatial-hash broad-phase and candidate pair list parameters.
typedef struct bm_dem_broadphase_params {
    uint32_t n;
    bm_dem_grid_desc grid;
    float skin;         // >= 0; cutoff for pair (i, j) is r_i + r_j + skin
    uint32_t max_pairs; // capacity of pairs_out (in pairs, 8 bytes per pair)
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_dem_broadphase_params;

// 2. Hertz-Mindlin-Tsuji contact force, torque, and history update parameters.
typedef struct bm_dem_forces_params {
    uint32_t n;
    bm_dem_grid_desc grid;
    bm_dem_material materials[BM_DEM_MAX_MATERIALS];
    uint32_t n_materials; // in [1, BM_DEM_MAX_MATERIALS]
    const bm_dem_wall *walls;
    uint32_t n_walls; // in [0, BM_DEM_MAX_WALLS]
    float dt;         // >= 0; shear increment step size
    float gx;
    float gy;
    float gz;
    float skin;          // >= 0; used for cell-size check (2 * r + skin <= h)
    uint32_t hist_slots; // in [0, BM_DEM_MAX_HIST_SLOTS]
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_dem_forces_params;

// 3. Multi-substep Velocity-Verlet granular time-stepper parameters
// (supports single ensemble batch == 1 and batched ensembles batch > 1).
typedef struct bm_dem_step_params {
    uint32_t n;          // spheres per ensemble
    uint32_t batch;      // independent ensembles (0 -> 1)
    uint32_t n_substeps; // K in [1, BM_DEM_MAX_SUBSTEPS]
    bm_dem_grid_desc grid;
    bm_dem_material materials[BM_DEM_MAX_MATERIALS];
    uint32_t n_materials; // in [1, BM_DEM_MAX_MATERIALS]
    const bm_dem_wall *walls;
    uint32_t n_walls; // in [0, BM_DEM_MAX_WALLS]
    float dt;         // > 0
    float gx;
    float gy;
    float gz;
    float skin;          // >= 0
    float linear_damp;   // >= 0; optional global viscous damping rate (1/s)
    float angular_damp;  // >= 0; optional global rotational damping rate (1/s)
    uint32_t hist_slots; // in [0, BM_DEM_MAX_HIST_SLOTS]
    uint32_t threads;
    uint32_t flags; // 0 or BM_DEM_FLAG_NO_WALL_MOVE
} bm_dem_step_params;

// 4. Multi-sphere rigid clump symplectic quaternion dynamics parameters.
typedef struct bm_dem_clump_step_params {
    uint32_t n_clumps;          // rigid clumps per ensemble
    uint32_t spheres_per_clump; // S_c in [1, BM_DEM_MAX_CLUMP_SPHERES]
    uint32_t batch;             // independent ensembles (0 -> 1)
    uint32_t n_substeps;        // K in [1, BM_DEM_MAX_SUBSTEPS]
    bm_dem_grid_desc grid;
    bm_dem_material materials[BM_DEM_MAX_MATERIALS];
    uint32_t n_materials; // in [1, BM_DEM_MAX_MATERIALS]
    const bm_dem_wall *walls;
    uint32_t n_walls; // in [0, BM_DEM_MAX_WALLS]
    float dt;         // > 0
    float gx;
    float gy;
    float gz;
    float skin;          // >= 0
    float linear_damp;   // >= 0
    float angular_damp;  // >= 0
    uint32_t hist_slots; // in [0, BM_DEM_MAX_HIST_SLOTS]
    uint32_t threads;
    uint32_t flags; // 0 or BM_DEM_FLAG_NO_WALL_MOVE
} bm_dem_clump_step_params;

// 5. Micro-macro granular continuum diagnostics parameters.
typedef struct bm_dem_diagnostics_params {
    uint32_t n;
    bm_dem_grid_desc grid;
    bm_dem_material materials[BM_DEM_MAX_MATERIALS];
    uint32_t n_materials; // in [1, BM_DEM_MAX_MATERIALS]
    float dt;             // >= 0
    float volume;         // > 0, or 0.0f to use nx * ny * nz * cell_size^3
    float skin;           // >= 0
    uint32_t hist_slots;  // in [0, BM_DEM_MAX_HIST_SLOTS]
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_dem_diagnostics_params;

// Global continuum diagnostics output (compensated double precision).
typedef struct bm_dem_diagnostics_out {
    double stress[9];           // Cauchy stress tensor (row-major 3x3)
    double fabric[9];           // contact fabric tensor (row-major 3x3)
    double pressure;            // hydrostatic pressure (1/3) tr(stress)
    double coordination_number; // Z = 2 * contact_count / n
    double packing_fraction;    // phi = (1/V) sum (4/3) pi r_i^3
    double granular_temp;       // (1 / (3 * total_mass)) sum m_i |v_i - v_bar|^2
    double kinetic_energy;      // 0.5 sum (m_i |v_i|^2 + I_i |omega_i|^2)
    double total_mass;          // sum m_i
    double mean_vel[3];         // mass-weighted mean velocity
    uint64_t contact_count;     // exact active inter-particle contact count
} bm_dem_diagnostics_out;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep steady-state MTLSharedEvent spin waits without timestamp
// readback overhead.
typedef struct bm_dem_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t pair_count;
    uint32_t contact_count;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_dem_info;

// ---------------------------------------------------------------------------
// Pure Helpers & Parameter Validators
// ---------------------------------------------------------------------------

bm_dem_material bm_dem_material_default(float youngs_modulus,
                                        float poisson_ratio, float restitution,
                                        float friction_s, float friction_r);

bm_dem_wall bm_dem_wall_plane(float px, float py, float pz, float nx, float ny,
                              float nz, float vx, float vy, float vz,
                              uint32_t mat_id);

bm_dem_wall bm_dem_wall_cylinder(float px, float py, float pz, float ax,
                                 float ay, float az, float radius,
                                 float half_len, float omega_axis,
                                 uint32_t mat_id);

bm_dem_wall bm_dem_wall_cone(float px, float py, float pz, float ax, float ay,
                             float az, float r0, float r1, float z_min,
                             float z_max, float omega_axis, uint32_t mat_id);

bm_dem_wall bm_dem_wall_triangle(const float v0[3], const float v1[3],
                                 const float v2[3], const float vel[3],
                                 uint32_t mat_id);

float bm_dem_hertz_beta(float restitution);
bm_status bm_dem_pair_params(const bm_dem_material *a, const bm_dem_material *b,
                             float *e_star, float *g_star, float *beta);

bm_status bm_dem_grid_desc_check(const bm_dem_grid_desc *grid);
bm_status bm_dem_material_check(const bm_dem_material *mat);
bm_status bm_dem_wall_check(const bm_dem_wall *wall, uint32_t n_materials);
bm_status bm_dem_broadphase_params_check(const bm_dem_broadphase_params *p);
bm_status bm_dem_forces_params_check(const bm_dem_forces_params *p);
bm_status bm_dem_step_params_check(const bm_dem_step_params *p);
bm_status bm_dem_clump_step_params_check(const bm_dem_clump_step_params *p);
bm_status bm_dem_diagnostics_params_check(const bm_dem_diagnostics_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_dem_broadphase_f32(const float *pos_rad,
                                    uint32_t *cell_offsets_out,
                                    uint32_t *cell_particles_out,
                                    uint32_t *pairs_out,
                                    uint32_t *pair_count_out,
                                    const bm_dem_broadphase_params *params,
                                    bm_dem_info *info);

bm_status bm_cpu_dem_forces_f32(const float *pos_rad, const float *vel_mass,
                                const float *omega, const uint32_t *mat_ids,
                                const uint32_t *cell_offsets,
                                const uint32_t *cell_particles,
                                const bm_dem_contact_slot *hist_in,
                                float *force_out, float *torque_out,
                                bm_dem_contact_slot *hist_out,
                                const bm_dem_forces_params *params,
                                bm_dem_info *info);

bm_status bm_cpu_dem_step_f32(const float *pos_rad_in, const float *vel_mass_in,
                              const float *omega_in, const uint32_t *mat_ids,
                              const bm_dem_contact_slot *hist_in,
                              float *pos_rad_out, float *vel_mass_out,
                              float *omega_out, bm_dem_contact_slot *hist_out,
                              const bm_dem_step_params *params,
                              bm_dem_info *info);

bm_status bm_cpu_dem_clump_step_f32(
    const float *clump_pos_mass_in, const float *clump_quat_in,
    const float *clump_vel_in, const float *clump_omega_body_in,
    const float *clump_inertia, const float *local_spheres,
    const uint32_t *clump_mat_ids, const bm_dem_contact_slot *hist_in,
    float *clump_pos_mass_out, float *clump_quat_out, float *clump_vel_out,
    float *clump_omega_body_out, bm_dem_contact_slot *hist_out,
    const bm_dem_clump_step_params *params, bm_dem_info *info);

bm_status bm_cpu_dem_diagnostics_f32(
    const float *pos_rad, const float *vel_mass, const float *omega,
    const uint32_t *mat_ids, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, const bm_dem_contact_slot *hist_in,
    float *particle_stress_out, uint32_t *particle_coord_out,
    bm_dem_diagnostics_out *diag_out, const bm_dem_diagnostics_params *params,
    bm_dem_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) DEM Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_dem bm_gpu_dem;

bm_status bm_gpu_dem_create(void *device, void *queue, bm_dem_mode mode,
                            bm_gpu_dem **out, char *message,
                            size_t message_size);
void bm_gpu_dem_free(bm_gpu_dem *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_DEM_HETERO splits, or restores
// adaptive shape-keyed calibration when gpu_frac == 0.0f. Values outside
// [0.0f, 1.0f) return BM_ERR_RANGE.
bm_status bm_gpu_dem_set_split(bm_gpu_dem *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off4 = 4u supported on every buffer slot, guarded against
// 32-bit offset wraparound). Pre-allocate ALL scratch and validate ALL bounds,
// full M x M and M x N overlaps, and exact PSO threadgroup limits BEFORE
// opening any compute encoder on cb. Recycle scratch via a per-slot
// MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - broadphase_f32_encode:  cell_offsets_out ((n_cells + 1) * 4 B),
//                             cell_particles_out (N * 4 B),
//                             pairs_out (max_pairs * 8 B, optional if max_pairs == 0),
//                             pair_count_out (4 B, optional),
//                             summary (32 B, optional)
//   - forces_f32_encode:      force_out (N * 16 B),
//                             torque_out (N * 16 B),
//                             hist_out (N * hist_slots * 16 B, optional),
//                             summary (32 B, optional)
//   - step_f32_encode:        pos_rad_out (B * N * 16 B),
//                             vel_mass_out (B * N * 16 B),
//                             omega_out (B * N * 16 B),
//                             hist_out (B * N * hist_slots * 16 B, optional),
//                             summary (32 B, optional)
//   - clump_step_f32_encode:  clump_pos_mass_out (B * N_c * 16 B),
//                             clump_quat_out (B * N_c * 16 B),
//                             clump_vel_out (B * N_c * 16 B),
//                             clump_omega_body_out (B * N_c * 16 B),
//                             hist_out (B * N_c * S_c * hist_slots * 16 B, optional),
//                             summary (32 B, optional)
//   - diagnostics_f32_encode: particle_stress_out (N * 36 B, optional),
//                             particle_coord_out (N * 4 B, optional),
//                             diag_out (128 B = BM_DEM_DIAG_FLOATS * 4 B),
//                             summary (32 B, optional)

bm_status bm_gpu_dem_broadphase_f32_encode(
    bm_gpu_dem *ctx, void *cb, bm_dem_buf pos_rad, bm_dem_buf cell_offsets_out,
    bm_dem_buf cell_particles_out, bm_dem_buf pairs_out,
    bm_dem_buf pair_count_out, bm_dem_buf summary,
    const bm_dem_broadphase_params *params);

bm_status bm_gpu_dem_forces_f32_encode(
    bm_gpu_dem *ctx, void *cb, bm_dem_buf pos_rad, bm_dem_buf vel_mass,
    bm_dem_buf omega, bm_dem_buf mat_ids, bm_dem_buf cell_offsets,
    bm_dem_buf cell_particles, bm_dem_buf hist_in, bm_dem_buf force_out,
    bm_dem_buf torque_out, bm_dem_buf hist_out, bm_dem_buf summary,
    const bm_dem_forces_params *params);

bm_status bm_gpu_dem_step_f32_encode(
    bm_gpu_dem *ctx, void *cb, bm_dem_buf pos_rad_in, bm_dem_buf vel_mass_in,
    bm_dem_buf omega_in, bm_dem_buf mat_ids, bm_dem_buf hist_in,
    bm_dem_buf pos_rad_out, bm_dem_buf vel_mass_out, bm_dem_buf omega_out,
    bm_dem_buf hist_out, bm_dem_buf summary, const bm_dem_step_params *params);

bm_status bm_gpu_dem_clump_step_f32_encode(
    bm_gpu_dem *ctx, void *cb, bm_dem_buf clump_pos_mass_in,
    bm_dem_buf clump_quat_in, bm_dem_buf clump_vel_in,
    bm_dem_buf clump_omega_body_in, bm_dem_buf clump_inertia,
    bm_dem_buf local_spheres, bm_dem_buf clump_mat_ids, bm_dem_buf hist_in,
    bm_dem_buf clump_pos_mass_out, bm_dem_buf clump_quat_out,
    bm_dem_buf clump_vel_out, bm_dem_buf clump_omega_body_out,
    bm_dem_buf hist_out, bm_dem_buf summary,
    const bm_dem_clump_step_params *params);

bm_status bm_gpu_dem_diagnostics_f32_encode(
    bm_gpu_dem *ctx, void *cb, bm_dem_buf pos_rad, bm_dem_buf vel_mass,
    bm_dem_buf omega, bm_dem_buf mat_ids, bm_dem_buf cell_offsets,
    bm_dem_buf cell_particles, bm_dem_buf hist_in,
    bm_dem_buf particle_stress_out, bm_dem_buf particle_coord_out,
    bm_dem_buf diag_out, bm_dem_buf summary,
    const bm_dem_diagnostics_params *params);

// Synchronous operations honoring ctx's configured bm_dem_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_DEM_CPU and BM_DEM_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_DEM_GPU and BM_DEM_AUTO (routing to
// GPU even for 1-particle inputs). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_dem_broadphase_f32(bm_gpu_dem *ctx, bm_dem_buf pos_rad,
                                    bm_dem_buf cell_offsets_out,
                                    bm_dem_buf cell_particles_out,
                                    bm_dem_buf pairs_out,
                                    bm_dem_buf pair_count_out,
                                    const bm_dem_broadphase_params *params,
                                    bm_dem_info *info);

bm_status bm_gpu_dem_forces_f32(bm_gpu_dem *ctx, bm_dem_buf pos_rad,
                                bm_dem_buf vel_mass, bm_dem_buf omega,
                                bm_dem_buf mat_ids, bm_dem_buf cell_offsets,
                                bm_dem_buf cell_particles, bm_dem_buf hist_in,
                                bm_dem_buf force_out, bm_dem_buf torque_out,
                                bm_dem_buf hist_out,
                                const bm_dem_forces_params *params,
                                bm_dem_info *info);

bm_status bm_gpu_dem_step_f32(bm_gpu_dem *ctx, bm_dem_buf pos_rad_in,
                              bm_dem_buf vel_mass_in, bm_dem_buf omega_in,
                              bm_dem_buf mat_ids, bm_dem_buf hist_in,
                              bm_dem_buf pos_rad_out, bm_dem_buf vel_mass_out,
                              bm_dem_buf omega_out, bm_dem_buf hist_out,
                              const bm_dem_step_params *params,
                              bm_dem_info *info);

bm_status bm_gpu_dem_clump_step_f32(
    bm_gpu_dem *ctx, bm_dem_buf clump_pos_mass_in, bm_dem_buf clump_quat_in,
    bm_dem_buf clump_vel_in, bm_dem_buf clump_omega_body_in,
    bm_dem_buf clump_inertia, bm_dem_buf local_spheres,
    bm_dem_buf clump_mat_ids, bm_dem_buf hist_in,
    bm_dem_buf clump_pos_mass_out, bm_dem_buf clump_quat_out,
    bm_dem_buf clump_vel_out, bm_dem_buf clump_omega_body_out,
    bm_dem_buf hist_out, const bm_dem_clump_step_params *params,
    bm_dem_info *info);

bm_status bm_gpu_dem_diagnostics_f32(
    bm_gpu_dem *ctx, bm_dem_buf pos_rad, bm_dem_buf vel_mass, bm_dem_buf omega,
    bm_dem_buf mat_ids, bm_dem_buf cell_offsets, bm_dem_buf cell_particles,
    bm_dem_buf hist_in, bm_dem_buf particle_stress_out,
    bm_dem_buf particle_coord_out, bm_dem_buf diag_buf,
    bm_dem_diagnostics_out *diag_out, const bm_dem_diagnostics_params *params,
    bm_dem_info *info);

#ifdef __cplusplus
}
#endif

#endif
