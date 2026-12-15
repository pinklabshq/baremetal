// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_NBODY_H
#define BAREMETAL_NBODY_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal classical particle physics, N-Body, and molecular
// dynamics engine across 10-core normal-mode ARM64 NEON CPU, Metal GPU
// (MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution:
//   1. Direct All-Pairs O(N^2) Plummer-softened Gravitational / Coulomb N-Body
//      (FP32 on CPU/GPU/HETERO, FP64 on CPU) with optional potential energy.
//   2. Multi-step symplectic Velocity-Verlet N-Body integrator (single Metal
//      command buffer on GPU, single persistent thread-pool epoch on CPU).
//   3. O(N) periodic orthorhombic 3D cell-list short-range Lennard-Jones 12-6
//      molecular dynamics (forces, per-particle and total potential energy,
//      symmetric 6-component virial pressure tensor, and multi-step
//      Velocity-Verlet with neighbor-skin rebuild).
//   4. Fused 3D pairwise kernel density estimation and SPH density evaluation
//      (Gaussian RBF, Epanechnikov, and Monaghan M4 cubic spline) via tiled
//      all-pairs or periodic cell-list cutoff.
//
// All FP32 GPU paths execute under strict MTLMathModeSafe.

#define BM_NBODY_MAX_THREADS 16u

typedef enum bm_nbody_mode {
    BM_NBODY_AUTO = 0,
    BM_NBODY_GPU = 1,
    BM_NBODY_CPU = 2,
    BM_NBODY_HETERO = 3
} bm_nbody_mode;

typedef enum bm_nbody_lj_shift {
    BM_NBODY_LJ_SHIFT_NONE = 0,      // Raw truncated LJ 12-6
    BM_NBODY_LJ_SHIFT_POTENTIAL = 1, // Potential shifted to 0 at r_c
    BM_NBODY_LJ_SHIFT_FORCE = 2      // Potential and force shifted to 0 at r_c
} bm_nbody_lj_shift;

typedef enum bm_nbody_kde_kernel {
    BM_NBODY_KDE_GAUSSIAN = 0,     // 3D Gaussian RBF, infinite support
    BM_NBODY_KDE_EPANECHNIKOV = 1, // 3D Epanechnikov, compact cutoff r_c = h
    BM_NBODY_KDE_SPH_CUBIC = 2     // 3D Monaghan M4 spline, cutoff r_c = 2 * h
} bm_nbody_kde_kernel;

// 16-byte packed FP32 particle vector:
//   pos_mass: (x, y, z, mass)
//   vel:      (vx, vy, vz, 0)
//   acc_pot:  (ax, ay, az, U_i)   or   force_pot: (fx, fy, fz, u_i)
typedef struct bm_nbody_vec4f {
    float x;
    float y;
    float z;
    float w;
} bm_nbody_vec4f;

// 32-byte packed FP64 particle vector (CPU FP64 paths).
typedef struct bm_nbody_vec4d {
    double x;
    double y;
    double z;
    double w;
} bm_nbody_vec4d;

// ---------------------------------------------------------------------------
// 1. Direct All-Pairs O(N^2) Plummer-Softened N-Body
// ---------------------------------------------------------------------------
// Pairwise gravitational / Coulomb acceleration and optional potential:
//   a_i = G * sum_{j=0}^{N-1} m_j * (r_j - r_i) / (||r_j - r_i||^2 + eps^2)^(3/2)
//   U_i = -G * sum_{j != i}   m_j / sqrt(||r_j - r_i||^2 + eps^2)
// When compute_potential == 0, acc_pot[i].w is set to 0.
// Requires n >= 1, finite G, finite eps > 0.

typedef struct bm_nbody_direct_desc {
    uint32_t n;
    double G;
    double eps;
    uint32_t compute_potential;
} bm_nbody_direct_desc;

bm_status bm_nbody_direct_desc_check(const bm_nbody_direct_desc *desc);

// ---------------------------------------------------------------------------
// 2. Multi-Step Symplectic Velocity-Verlet N-Body Integrator
// ---------------------------------------------------------------------------
// Runs n_steps full Velocity-Verlet steps from (pos_mass_in, vel_in):
//   if acc_in != NULL: a = acc_in; else: a = F(pos_mass_in)
//   for step in 0 .. n_steps - 1:
//     v_half = v + 0.5 * dt * a
//     r      = r + dt * v_half
//     a      = F(r)
//     v      = v_half + 0.5 * dt * a
// Preserves mass in pos_mass_out[i].w and sets vel_out[i].w = 0.
// Exact in-place aliasing (pos_out == pos_in, vel_out == vel_in,
// acc_out == acc_in) is supported; partial overlap returns BM_ERR_ARG.

typedef struct bm_nbody_verlet_desc {
    uint32_t n;
    uint32_t n_steps;
    double G;
    double eps;
    double dt;
    uint32_t compute_potential;
} bm_nbody_verlet_desc;

bm_status bm_nbody_verlet_desc_check(const bm_nbody_verlet_desc *desc);

// ---------------------------------------------------------------------------
// 3. O(N) Periodic Cell-List Short-Range Lennard-Jones 12-6 Molecular Dynamics
// ---------------------------------------------------------------------------
// Periodic orthorhombic box [Lx, Ly, Lz] with minimum-image convention and
// cutoff r_c (r_c == 0 selects default 2.5 * sigma; requires L_axis >= 2 * r_c
// for exact single-image interaction).
// For pair displacement r_vec = min_image(r_i - r_j), 0 < r < r_c:
//   sr2 = (sigma / r)^2, sr6 = sr2^3, sr12 = sr6^2
//   V_LJ(r) = 4 * eps * (sr12 - sr6)
//   F_LJ    = 24 * eps * (2 * sr12 - sr6) * (r_vec / r^2)
// Under BM_NBODY_LJ_SHIFT_FORCE (with V_c = V_LJ(r_c), f_c = -V_LJ'(r_c)):
//   V_sf(r) = V_LJ(r) - V_c + f_c * (r - r_c)
//   F_sf    = (24 * eps * (2 * sr12 - sr6) / r^2 - f_c / r) * r_vec
// Per-particle potential energy force_pot[i].w = 0.5 * sum_{j != i} V(r_ij),
// so sum_i force_pot[i].w == total potential_energy.
// Symmetric 6-component virial tensor:
//   virial = {W_xx, W_yy, W_zz, W_xy, W_xz, W_yz}
//   W_ab   = 0.5 * sum_i sum_{j != i} (r_i - r_j)_a * F_{ij, b}.

typedef struct bm_nbody_lj_desc {
    uint32_t n;
    float lx;
    float ly;
    float lz;
    float sigma;
    float eps;
    float r_cut; // 0.0f selects default 2.5f * sigma
    bm_nbody_lj_shift shift_mode;
} bm_nbody_lj_desc;

typedef struct bm_nbody_lj_verlet_desc {
    bm_nbody_lj_desc lj;
    uint32_t n_steps;
    float dt;
    float skin; // Neighbor-skin margin >= 0; 0 rebuilds cell list each step
} bm_nbody_lj_verlet_desc;

typedef struct bm_nbody_lj_thermo {
    double potential_energy;
    double virial[6]; // {xx, yy, zz, xy, xz, yz}
} bm_nbody_lj_thermo;

// GPU thermo buffer layout for bm_gpu_nbody_lj_forces_encode (8 floats = 32 B):
//   [0]=potential_energy, [1..6]=virial{xx,yy,zz,xy,xz,yz}, [7]=0.0f.
#define BM_NBODY_LJ_THERMO_FLOATS 8u

bm_status bm_nbody_lj_desc_check(const bm_nbody_lj_desc *desc);
bm_status bm_nbody_lj_verlet_desc_check(const bm_nbody_lj_verlet_desc *desc);

// ---------------------------------------------------------------------------
// 4. Fused 3D Pairwise Kernel Density Estimation & SPH Density
// ---------------------------------------------------------------------------
// Evaluates rho_i = sum_{j=0}^{N-1} m_j * W(||r_i - r_j||, h) for every
// particle i in [0, N), including the self-contribution j == i.
// When lx == ly == lz == 0.0f, evaluates in open space. When lx, ly, lz > 0
// (compact kernels only, requiring L_axis >= 2 * r_c where r_c = h for
// Epanechnikov and r_c = 2 * h for SPH cubic), evaluates under periodic
// minimum-image boundary conditions using an O(N) cell list.

typedef struct bm_nbody_kde_desc {
    uint32_t n;
    float h;
    bm_nbody_kde_kernel kernel;
    float lx;
    float ly;
    float lz;
} bm_nbody_kde_desc;

bm_status bm_nbody_kde_desc_check(const bm_nbody_kde_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// threads == 0 selects automatic sizing; threads > BM_NBODY_MAX_THREADS
// returns BM_ERR_RANGE. Safe for concurrent callers.
// ---------------------------------------------------------------------------

bm_status bm_cpu_nbody_direct(const bm_nbody_direct_desc *desc,
                              const bm_nbody_vec4f *pos_mass,
                              bm_nbody_vec4f *acc_pot, uint32_t threads);

bm_status bm_cpu_nbody_direct_f64(const bm_nbody_direct_desc *desc,
                                  const bm_nbody_vec4d *pos_mass,
                                  bm_nbody_vec4d *acc_pot, uint32_t threads);

bm_status bm_cpu_nbody_verlet_steps(const bm_nbody_verlet_desc *desc,
                                    const bm_nbody_vec4f *pos_mass_in,
                                    const bm_nbody_vec4f *vel_in,
                                    const bm_nbody_vec4f *acc_in,
                                    bm_nbody_vec4f *pos_mass_out,
                                    bm_nbody_vec4f *vel_out,
                                    bm_nbody_vec4f *acc_out, uint32_t threads);

bm_status bm_cpu_nbody_verlet_steps_f64(const bm_nbody_verlet_desc *desc,
                                        const bm_nbody_vec4d *pos_mass_in,
                                        const bm_nbody_vec4d *vel_in,
                                        const bm_nbody_vec4d *acc_in,
                                        bm_nbody_vec4d *pos_mass_out,
                                        bm_nbody_vec4d *vel_out,
                                        bm_nbody_vec4d *acc_out,
                                        uint32_t threads);

bm_status bm_cpu_nbody_lj_forces(const bm_nbody_lj_desc *desc,
                                 const bm_nbody_vec4f *pos_mass,
                                 bm_nbody_vec4f *force_pot,
                                 bm_nbody_lj_thermo *thermo_out,
                                 uint32_t threads);

bm_status bm_cpu_nbody_lj_verlet_steps(const bm_nbody_lj_verlet_desc *desc,
                                       const bm_nbody_vec4f *pos_mass_in,
                                       const bm_nbody_vec4f *vel_in,
                                       const bm_nbody_vec4f *force_in,
                                       bm_nbody_vec4f *pos_mass_out,
                                       bm_nbody_vec4f *vel_out,
                                       bm_nbody_vec4f *force_out,
                                       bm_nbody_lj_thermo *thermo_out,
                                       uint32_t threads);

bm_status bm_cpu_nbody_kde(const bm_nbody_kde_desc *desc,
                           const bm_nbody_vec4f *pos_mass, float *rho_out,
                           uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) N-Body Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_nbody bm_gpu_nbody;

// Creates a thread-safe Metal GPU and whole-machine particle physics engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device (else BM_ERR_ARG). Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_nbody_create(void *device, void *queue, bm_nbody_mode mode,
                              bm_gpu_nbody **out, char *message,
                              size_t message_size);

// Releases all Metal resources and scratch pools owned by eng. Accepts NULL.
void bm_gpu_nbody_free(bm_gpu_nbody *eng);

// Configures the GPU work fraction for BM_NBODY_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores automatic
// adaptive balancing, and any non-finite or out-of-range value returns
// BM_ERR_ARG.
bm_status bm_gpu_nbody_set_split(bm_gpu_nbody *eng, float gpu_frac);

// Composable single-command-buffer GPU encoders (zero host waits). Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with 16-byte-aligned
// byte offsets (4-byte-aligned for scalar float outputs such as rho_out and
// thermo_buf). Recycle temporary scratch via a per-slot MTLSharedEvent pool.
bm_status bm_gpu_nbody_direct_encode(bm_gpu_nbody *eng, void *command_buffer,
                                     const bm_nbody_direct_desc *desc,
                                     void *pos_mass_buf, size_t pos_mass_off,
                                     void *acc_pot_buf, size_t acc_pot_off);

bm_status bm_gpu_nbody_verlet_steps_encode(
    bm_gpu_nbody *eng, void *command_buffer, const bm_nbody_verlet_desc *desc,
    void *pos_in_buf, size_t pos_in_off, void *vel_in_buf, size_t vel_in_off,
    void *acc_in_buf, size_t acc_in_off, void *pos_out_buf, size_t pos_out_off,
    void *vel_out_buf, size_t vel_out_off, void *acc_out_buf,
    size_t acc_out_off);

bm_status bm_gpu_nbody_lj_forces_encode(
    bm_gpu_nbody *eng, void *command_buffer, const bm_nbody_lj_desc *desc,
    void *pos_mass_buf, size_t pos_mass_off, void *force_pot_buf,
    size_t force_pot_off, void *thermo_buf, size_t thermo_off);

bm_status bm_gpu_nbody_lj_verlet_steps_encode(
    bm_gpu_nbody *eng, void *command_buffer,
    const bm_nbody_lj_verlet_desc *desc, void *pos_in_buf, size_t pos_in_off,
    void *vel_in_buf, size_t vel_in_off, void *force_in_buf,
    size_t force_in_off, void *pos_out_buf, size_t pos_out_off,
    void *vel_out_buf, size_t vel_out_off, void *force_out_buf,
    size_t force_out_off, void *thermo_buf, size_t thermo_off);

bm_status bm_gpu_nbody_kde_encode(bm_gpu_nbody *eng, void *command_buffer,
                                  const bm_nbody_kde_desc *desc,
                                  void *pos_mass_buf, size_t pos_mass_off,
                                  void *rho_out_buf, size_t rho_out_off);

// Blocking execution APIs honoring the mode chosen at bm_gpu_nbody_create.
// Strictly reject MTLStorageModePrivate buffers (BM_ERR_ARG) on every active
// buffer slot when mode is BM_NBODY_CPU or BM_NBODY_HETERO; BM_NBODY_AUTO
// routes private buffers to GPU. Safe for concurrent callers sharing eng.
// When gpu_ns_out is non-NULL and GPU execution occurred, writes pure GPU
// timestamp duration in nanoseconds (0.0 on pure CPU runs).
bm_status bm_gpu_nbody_direct(bm_gpu_nbody *eng,
                              const bm_nbody_direct_desc *desc,
                              void *pos_mass_buf, void *acc_pot_buf,
                              double *gpu_ns_out);

bm_status bm_gpu_nbody_verlet_steps(bm_gpu_nbody *eng,
                                    const bm_nbody_verlet_desc *desc,
                                    void *pos_in_buf, void *vel_in_buf,
                                    void *acc_in_buf, void *pos_out_buf,
                                    void *vel_out_buf, void *acc_out_buf,
                                    double *gpu_ns_out);

bm_status bm_gpu_nbody_lj_forces(bm_gpu_nbody *eng,
                                 const bm_nbody_lj_desc *desc,
                                 void *pos_mass_buf, void *force_pot_buf,
                                 bm_nbody_lj_thermo *thermo_out,
                                 double *gpu_ns_out);

bm_status bm_gpu_nbody_lj_verlet_steps(bm_gpu_nbody *eng,
                                       const bm_nbody_lj_verlet_desc *desc,
                                       void *pos_in_buf, void *vel_in_buf,
                                       void *force_in_buf, void *pos_out_buf,
                                       void *vel_out_buf, void *force_out_buf,
                                       bm_nbody_lj_thermo *thermo_out,
                                       double *gpu_ns_out);

bm_status bm_gpu_nbody_kde(bm_gpu_nbody *eng, const bm_nbody_kde_desc *desc,
                           void *pos_mass_buf, void *rho_out_buf,
                           double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
