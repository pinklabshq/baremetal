// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_ROBOTICS_H
#define BAREMETAL_ROBOTICS_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal articulated rigid-body dynamics (Featherstone 6D
// Plucker spatial algebra FK, geometric Jacobians, RNEA, CRBA, O(N) ABA),
// multi-step symplectic articulated physics rollout with Delassus / Projected
// Gauss-Seidel (PGS) Coulomb friction-cone contact LCP solver, and batched
// finite-horizon iterative Linear-Quadratic Regulator (iLQR) trajectory
// optimization engine across 10-core normal-mode ARM64 NEON CPU, 20-core Metal
// GPU (MTLMathModeSafe), and unified-memory heterogeneous execution.
//
// Spatial algebra & layout conventions:
//   - Kinematic trees have 1..64 links ordered topologically (parent < index,
//     parent == -1 for root links) and 1..64 total degrees of freedom.
//   - Motion vectors are 6D [angular(3); linear(3)]; force vectors are 6D
//     [moment(3); force(3)]. Rotations are 3x3 row-major SO(3) matrices.
//   - BM_ROBOTICS_JOINT_FREE (6 DOF, allowed on root links) stores pose as
//     q = [rx, ry, rz, px, py, pz] (SO(3) rotation vector + world position)
//     and velocity as body-frame spatial velocity qd = [wx, wy, wz, vx, vy, vz].
//   - All composable Metal _encode APIs require 4-byte-aligned byte offsets on
//     float and uint32_t buffers and emit distinct error codes in
//     summary_out[3]: 0.0f = OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.

#define BM_ROBOTICS_MAX_LINKS 64u
#define BM_ROBOTICS_MAX_DOF 64u
#define BM_ROBOTICS_MAX_CONTACTS 16u
#define BM_ROBOTICS_MAX_THREADS 16u
#define BM_ROBOTICS_ILQR_MAX_NX 32u
#define BM_ROBOTICS_ILQR_MAX_NU 16u
#define BM_ROBOTICS_ILQR_MAX_HORIZON 256u
#define BM_ROBOTICS_SUMMARY_FLOATS 4u

// Execution placement for bm_gpu_robotics.
typedef enum bm_robotics_mode {
    BM_ROBOTICS_AUTO = 0,
    BM_ROBOTICS_GPU = 1,
    BM_ROBOTICS_CPU = 2,
    BM_ROBOTICS_HETERO = 3
} bm_robotics_mode;

// Articulated joint kinematics types.
typedef enum bm_robotics_joint_type {
    BM_ROBOTICS_JOINT_REVOLUTE_X = 0,
    BM_ROBOTICS_JOINT_REVOLUTE_Y = 1,
    BM_ROBOTICS_JOINT_REVOLUTE_Z = 2,
    BM_ROBOTICS_JOINT_PRISMATIC_X = 3,
    BM_ROBOTICS_JOINT_PRISMATIC_Y = 4,
    BM_ROBOTICS_JOINT_PRISMATIC_Z = 5,
    BM_ROBOTICS_JOINT_FIXED = 6,
    BM_ROBOTICS_JOINT_FREE = 7
} bm_robotics_joint_type;

// Ground terrain surface kinds for contact detection.
typedef enum bm_robotics_terrain_type {
    BM_ROBOTICS_TERRAIN_PLANE = 0,
    BM_ROBOTICS_TERRAIN_HEIGHTFIELD = 1
} bm_robotics_terrain_type;

// Discrete dynamics models for batched iLQR trajectory optimization.
typedef enum bm_robotics_ilqr_dyn_type {
    BM_ROBOTICS_ILQR_DYN_LINEAR = 0,
    BM_ROBOTICS_ILQR_DYN_NONLINEAR = 1
} bm_robotics_ilqr_dyn_type;

// Single rigid link and inbound joint specification.
typedef struct bm_robotics_link {
    int32_t parent;
    bm_robotics_joint_type joint;
    float parent_rot[9];
    float parent_pos[3];
    float mass;
    float com[3];
    float inertia_com[6]; // symmetric 3x3 SPD about COM: [Ixx,Iyy,Izz,Ixy,Ixz,Iyz]
    float armature;
    float damping;
} bm_robotics_link;

// Articulated rigid-body tree model shared across a batch of B environments.
typedef struct bm_robotics_model {
    uint32_t n_links;
    uint32_t n_dof;
    float gravity[3];
    bm_robotics_link links[BM_ROBOTICS_MAX_LINKS];
} bm_robotics_model;

typedef struct bm_robotics_fk_jac_params {
    uint32_t batch;
    uint32_t ee_link;
    float ee_offset[3];
    uint32_t threads;
    uint32_t flags;
} bm_robotics_fk_jac_params;

typedef struct bm_robotics_rnea_params {
    uint32_t batch;
    uint32_t threads;
    uint32_t flags;
} bm_robotics_rnea_params;

typedef struct bm_robotics_crba_params {
    uint32_t batch;
    uint32_t threads;
    uint32_t flags;
} bm_robotics_crba_params;

typedef struct bm_robotics_aba_params {
    uint32_t batch;
    uint32_t threads;
    uint32_t flags;
} bm_robotics_aba_params;

// Rigid contact sphere rigidly attached to link_idx.
typedef struct bm_robotics_contact_sphere {
    uint32_t link_idx;
    float local_pos[3];
    float radius;
    float mu;
    float restitution;
} bm_robotics_contact_sphere;

typedef struct bm_robotics_contact_params {
    uint32_t batch;
    uint32_t n_steps;
    uint32_t pgs_iters;
    uint32_t n_spheres;
    bm_robotics_contact_sphere spheres[BM_ROBOTICS_MAX_CONTACTS];
    bm_robotics_terrain_type terrain;
    float plane_normal[3];
    float plane_offset;
    uint32_t hf_nx;
    uint32_t hf_ny;
    float hf_x0;
    float hf_y0;
    float hf_dx;
    float hf_dy;
    float dt;
    float erp;
    float cfm;
    float contact_margin;
    float restitution_thresh;
    uint32_t threads;
    uint32_t flags;
} bm_robotics_contact_params;

typedef struct bm_robotics_ilqr_params {
    uint32_t batch;
    uint32_t n_x;
    uint32_t n_u;
    uint32_t horizon;
    uint32_t max_iters;
    bm_robotics_ilqr_dyn_type dyn_type;
    float g_nl;
    float c_nl;
    float reg_init;
    float reg_min;
    float reg_max;
    float tol;
    uint32_t threads;
    uint32_t flags;
} bm_robotics_ilqr_params;

// Optional execution diagnostics returned by synchronous CPU/GPU calls.
typedef struct bm_robotics_info {
    uint32_t gpu_batch;
    uint32_t cpu_batch;
    uint32_t active_contacts_total;
    uint32_t converged_count;
    double mean_cost;
    double gpu_ns;
} bm_robotics_info;

// Pure validators for articulated models and operation parameter structs.
bm_status bm_robotics_model_dof_count(const bm_robotics_model *model,
                                      uint32_t *n_dof_out);
bm_status bm_robotics_model_check(const bm_robotics_model *model);
bm_status bm_robotics_fk_jac_params_check(const bm_robotics_model *model,
                                          const bm_robotics_fk_jac_params *p);
bm_status bm_robotics_rnea_params_check(const bm_robotics_model *model,
                                        const bm_robotics_rnea_params *p);
bm_status bm_robotics_crba_params_check(const bm_robotics_model *model,
                                        const bm_robotics_crba_params *p);
bm_status bm_robotics_aba_params_check(const bm_robotics_model *model,
                                       const bm_robotics_aba_params *p);
bm_status bm_robotics_contact_params_check(const bm_robotics_model *model,
                                           const bm_robotics_contact_params *p);
bm_status bm_robotics_ilqr_params_check(const bm_robotics_ilqr_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// Batched forward kinematics, optional body-frame spatial velocities, and 6xN
// world-frame end-effector geometric Jacobian at (ee_link, ee_offset).
// Outputs: pos_out[B*n_links*3], rot_out[B*n_links*9], optional
// vel_out[B*n_links*6] (requires qd != NULL when vel_out != NULL),
// jac_out[B*6*n_dof]. info is optional.
bm_status bm_cpu_robotics_fk_jac_f32(const bm_robotics_model *model,
                                     const float *q, const float *qd,
                                     float *pos_out, float *rot_out,
                                     float *vel_out, float *jac_out,
                                     const bm_robotics_fk_jac_params *params,
                                     bm_robotics_info *info);

// Batched Recursive Newton-Euler Algorithm (RNEA) inverse dynamics:
// tau_out = M(q) * qdd + C(q, qd) * qd + g(q) - J_ext^T * f_ext.
// f_ext[B*n_links*6] (body-frame external wrenches) and info are optional.
bm_status bm_cpu_robotics_rnea_f32(const bm_robotics_model *model,
                                   const float *q, const float *qd,
                                   const float *qdd, const float *f_ext,
                                   float *tau_out,
                                   const bm_robotics_rnea_params *params,
                                   bm_robotics_info *info);

// Batched Composite Rigid-Body Algorithm (CRBA) symmetric positive-definite
// joint-space inertia matrix M(q) of shape [B, n_dof, n_dof]. info is optional.
bm_status bm_cpu_robotics_crba_f32(const bm_robotics_model *model,
                                   const float *q, float *m_out,
                                   const bm_robotics_crba_params *params,
                                   bm_robotics_info *info);

// Batched Featherstone O(N) Articulated-Body Algorithm (ABA) forward dynamics:
// qdd_out = M(q)^{-1} * (tau - C(q, qd) * qd - g(q) + J_ext^T * f_ext).
// f_ext[B*n_links*6] and info are optional.
bm_status bm_cpu_robotics_aba_f32(const bm_robotics_model *model,
                                  const float *q, const float *qd,
                                  const float *tau, const float *f_ext,
                                  float *qdd_out,
                                  const bm_robotics_aba_params *params,
                                  bm_robotics_info *info);

// Batched multi-step symplectic semi-implicit articulated physics rollout with
// Delassus W = J M^{-1} J^T + Projected Gauss-Seidel (PGS) Coulomb
// friction-cone contact LCP solver. Supports exact in-place q_out == q_in and
// qd_out == qd_in. hf_heights is required iff terrain == HEIGHTFIELD.
// lambda_out[B*n_spheres*3], active_count_out[B], and info are optional.
bm_status bm_cpu_robotics_step_contact_f32(
    const bm_robotics_model *model, const float *q_in, const float *qd_in,
    const float *tau, const float *hf_heights, float *q_out, float *qd_out,
    float *lambda_out, uint32_t *active_count_out,
    const bm_robotics_contact_params *params, bm_robotics_info *info);

// Batched finite-horizon iterative Linear-Quadratic Regulator (iLQR) with
// regularized Riccati backward pass, active-set box control bounds, and
// backtracking line-search forward rollout. d_vec, x_ref, u_min/u_max (both
// NULL or both non-NULL), cost_out, and info are optional. Supports exact
// in-place u_out == u_init.
bm_status bm_cpu_robotics_ilqr_f32(
    const float *a_mat, const float *b_mat, const float *d_vec,
    const float *q_diag, const float *r_diag, const float *qf_diag,
    const float *x0, const float *x_ref, const float *u_init,
    const float *u_min, const float *u_max, float *x_out, float *u_out,
    float *cost_out, const bm_robotics_ilqr_params *params,
    bm_robotics_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Robotics Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_robotics bm_gpu_robotics;

// Creates a thread-safe Metal GPU / whole-machine articulated dynamics engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles all Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_robotics_create(void *device, void *queue,
                                 bm_robotics_mode mode, bm_gpu_robotics **out,
                                 char *message, size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_robotics_free(bm_gpu_robotics *ctx);

// Overrides the GPU workload fraction in (0.0f, 1.0f) for BM_ROBOTICS_HETERO
// splits, or restores shape-key-aware adaptive calibration when
// gpu_frac == 0.0f.
bm_status bm_gpu_robotics_set_split(bm_gpu_robotics *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers. Validate all
// dimensions, 4-byte offset alignments, bounds, full output-output and
// output-input byte overlaps, and pipeline threadgroup limits, and pre-allocate
// ALL scratch BEFORE opening any compute encoder on cb. Recycle scratch via a
// per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented output byte lengths (for canary / range verification):
//   - fk_jac_f32_encode:       pos_out (B*n_links*12 B),
//                              rot_out (B*n_links*36 B),
//                              optional vel_out (B*n_links*24 B),
//                              jac_out (B*6*n_dof*4 B),
//                              optional summary_out (16 B)
//   - rnea_f32_encode:         tau_out (B*n_dof*4 B),
//                              optional summary_out (16 B)
//   - crba_f32_encode:         m_out (B*n_dof*n_dof*4 B),
//                              optional summary_out (16 B)
//   - aba_f32_encode:          qdd_out (B*n_dof*4 B),
//                              optional summary_out (16 B)
//   - step_contact_f32_encode: q_out (B*n_dof*4 B), qd_out (B*n_dof*4 B),
//                              optional lambda_out (B*n_spheres*12 B),
//                              optional active_count_out (B*4 B),
//                              optional summary_out (16 B)
//   - ilqr_f32_encode:         x_out (B*(T+1)*n_x*4 B), u_out (B*T*n_u*4 B),
//                              optional cost_out (B*4 B),
//                              optional summary_out (16 B)

bm_status bm_gpu_robotics_fk_jac_f32_encode(
    bm_gpu_robotics *ctx, void *cb, const bm_robotics_model *model,
    void *q_buf, size_t q_off, void *qd_buf, size_t qd_off, void *pos_buf,
    size_t pos_off, void *rot_buf, size_t rot_off, void *vel_buf,
    size_t vel_off, void *jac_buf, size_t jac_off, void *summary_buf,
    size_t summary_off, const bm_robotics_fk_jac_params *params);

bm_status bm_gpu_robotics_rnea_f32_encode(
    bm_gpu_robotics *ctx, void *cb, const bm_robotics_model *model,
    void *q_buf, size_t q_off, void *qd_buf, size_t qd_off, void *qdd_buf,
    size_t qdd_off, void *f_ext_buf, size_t f_ext_off, void *tau_buf,
    size_t tau_off, void *summary_buf, size_t summary_off,
    const bm_robotics_rnea_params *params);

bm_status bm_gpu_robotics_crba_f32_encode(
    bm_gpu_robotics *ctx, void *cb, const bm_robotics_model *model,
    void *q_buf, size_t q_off, void *m_buf, size_t m_off, void *summary_buf,
    size_t summary_off, const bm_robotics_crba_params *params);

bm_status bm_gpu_robotics_aba_f32_encode(
    bm_gpu_robotics *ctx, void *cb, const bm_robotics_model *model,
    void *q_buf, size_t q_off, void *qd_buf, size_t qd_off, void *tau_buf,
    size_t tau_off, void *f_ext_buf, size_t f_ext_off, void *qdd_buf,
    size_t qdd_off, void *summary_buf, size_t summary_off,
    const bm_robotics_aba_params *params);

bm_status bm_gpu_robotics_step_contact_f32_encode(
    bm_gpu_robotics *ctx, void *cb, const bm_robotics_model *model,
    void *q_in_buf, size_t q_in_off, void *qd_in_buf, size_t qd_in_off,
    void *tau_buf, size_t tau_off, void *hf_buf, size_t hf_off,
    void *q_out_buf, size_t q_out_off, void *qd_out_buf, size_t qd_out_off,
    void *lambda_buf, size_t lambda_off, void *active_count_buf,
    size_t active_count_off, void *summary_buf, size_t summary_off,
    const bm_robotics_contact_params *params);

bm_status bm_gpu_robotics_ilqr_f32_encode(
    bm_gpu_robotics *ctx, void *cb, void *a_buf, size_t a_off, void *b_buf,
    size_t b_off, void *d_buf, size_t d_off, void *q_diag_buf,
    size_t q_diag_off, void *r_diag_buf, size_t r_diag_off, void *qf_diag_buf,
    size_t qf_diag_off, void *x0_buf, size_t x0_off, void *x_ref_buf,
    size_t x_ref_off, void *u_init_buf, size_t u_init_off, void *u_min_buf,
    size_t u_min_off, void *u_max_buf, size_t u_max_off, void *x_out_buf,
    size_t x_out_off, void *u_out_buf, size_t u_out_off, void *cost_out_buf,
    size_t cost_out_off, void *summary_buf, size_t summary_off,
    const bm_robotics_ilqr_params *params);

// Synchronous operations honoring ctx's configured bm_robotics_mode (AUTO,
// GPU, CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_ROBOTICS_CPU and BM_ROBOTICS_HETERO with BM_ERR_ARG;
// support MTLStorageModePrivate cleanly under BM_ROBOTICS_GPU and
// BM_ROBOTICS_AUTO (including minimal batch = 1). Thread-safe for concurrent
// callers sharing ctx.

bm_status bm_gpu_robotics_fk_jac_f32(bm_gpu_robotics *ctx,
                                     const bm_robotics_model *model,
                                     void *q_buf, void *qd_buf, void *pos_buf,
                                     void *rot_buf, void *vel_buf,
                                     void *jac_buf,
                                     const bm_robotics_fk_jac_params *params,
                                     bm_robotics_info *info);

bm_status bm_gpu_robotics_rnea_f32(bm_gpu_robotics *ctx,
                                   const bm_robotics_model *model, void *q_buf,
                                   void *qd_buf, void *qdd_buf,
                                   void *f_ext_buf, void *tau_buf,
                                   const bm_robotics_rnea_params *params,
                                   bm_robotics_info *info);

bm_status bm_gpu_robotics_crba_f32(bm_gpu_robotics *ctx,
                                   const bm_robotics_model *model, void *q_buf,
                                   void *m_buf,
                                   const bm_robotics_crba_params *params,
                                   bm_robotics_info *info);

bm_status bm_gpu_robotics_aba_f32(bm_gpu_robotics *ctx,
                                  const bm_robotics_model *model, void *q_buf,
                                  void *qd_buf, void *tau_buf, void *f_ext_buf,
                                  void *qdd_buf,
                                  const bm_robotics_aba_params *params,
                                  bm_robotics_info *info);

bm_status bm_gpu_robotics_step_contact_f32(
    bm_gpu_robotics *ctx, const bm_robotics_model *model, void *q_in_buf,
    void *qd_in_buf, void *tau_buf, void *hf_buf, void *q_out_buf,
    void *qd_out_buf, void *lambda_buf, void *active_count_buf,
    const bm_robotics_contact_params *params, bm_robotics_info *info);

bm_status bm_gpu_robotics_ilqr_f32(
    bm_gpu_robotics *ctx, void *a_buf, void *b_buf, void *d_buf,
    void *q_diag_buf, void *r_diag_buf, void *qf_diag_buf, void *x0_buf,
    void *x_ref_buf, void *u_init_buf, void *u_min_buf, void *u_max_buf,
    void *x_out_buf, void *u_out_buf, void *cost_out_buf,
    const bm_robotics_ilqr_params *params, bm_robotics_info *info);

#ifdef __cplusplus
}
#endif

#endif
