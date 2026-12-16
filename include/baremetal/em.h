// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_EM_H
#define BAREMETAL_EM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal 3D Yee Maxwell FDTD Electromagnetics, Uniaxial
// Convolutional Perfectly Matched Layer (CPML), Drude-Lorentz Auxiliary
// Differential Equation (ADE) dispersion, and on-the-fly running DFT /
// Poynting flux engine across 10-core normal-mode ARM64 NEON CPU, runtime-
// compiled Metal GPU (MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution (zero Apple compute framework dependencies):
//   1. 3D Yee staggered-grid Maxwell curl leapfrog (H and E updates) with
//      uniform, spatially varying isotropic, or anisotropic permittivity and
//      conductivity (Ca/Cb, Da/Db), PEC or periodic outer boundaries, soft or
//      hard current sources (Jx, Jy, Jz), and multi-step single-command-buffer
//      GPU chaining.
//   2. Roden-Gedney uniaxial CPML absorbing boundaries on all 6 faces with
//      polynomial grading and face-compact O(L_pml * N^2) auxiliary psi arrays
//      fused directly into the H and E leapfrog passes.
//   3. Multi-pole Drude and Lorentz dispersive media (Crank-Nicolson / Tustin
//      second-order ADE) over active dispersive subregions and optional voxel
//      masks, coupled directly into the E-field leapfrog.
//   4. On-the-fly multi-frequency planar running DFT accumulation and complex
//      time-averaged Poynting vector S = 0.5 * Re(E x H*) + integrated flux.
//
// Indexing convention across all 3D fields:
//   N_cells = nx * ny * nz
//   idx(x, y, z) = (z * ny + y) * nx + x    (x fastest, z outermost)
// Multi-component SoA layouts (float32):
//   - E field:        [3, nz, ny, nx] (Ex at 0*N, Ey at 1*N, Ez at 2*N)
//   - H field:        [3, nz, ny, nx] (Hx at 0*N, Hy at 1*N, Hz at 2*N)
//   - J source:       [3, nz, ny, nx] (Jx at 0*N, Jy at 1*N, Jz at 2*N)
//   - mat isotropic:  [2, nz, ny, nx] (Ca/Da at 0*N, Cb/Db at 1*N)
//   - mat anisotropic:[6, nz, ny, nx] (a_x, a_y, a_z, b_x, b_y, b_z)
//   - DFT complex:    [6, F, height, width] for Re and Im separately
//                     (0:Ex, 1:Ey, 2:Ez, 3:Hx, 4:Hy, 5:Hz)
//   - Poynting S:     [3, F, height, width] (Sx, Sy, Sz)
//   - Power flux:     [F] float32

#define BM_EM_MAX_THREADS 16u
#define BM_EM_ADE_MAX_POLES 8u
#define BM_EM_MAX_FREQS 4096u
#define BM_EM_F32_BYTES 4u

typedef enum bm_em_mode {
    BM_EM_AUTO = 0,
    BM_EM_GPU = 1,
    BM_EM_CPU = 2,
    BM_EM_HETERO = 3
} bm_em_mode;

typedef enum bm_em_bc {
    BM_EM_BC_PEC = 0,
    BM_EM_BC_PERIODIC = 1,
    BM_EM_BC_CPML = 2
} bm_em_bc;

typedef enum bm_em_mat_mode {
    BM_EM_MAT_UNIFORM = 0,
    BM_EM_MAT_ISOTROPIC = 1,
    BM_EM_MAT_ANISOTROPIC = 2
} bm_em_mat_mode;

typedef enum bm_em_src_mode {
    BM_EM_SRC_SOFT = 0,
    BM_EM_SRC_HARD = 1
} bm_em_src_mode;

typedef enum bm_em_pole_kind {
    BM_EM_POLE_DRUDE = 0,
    BM_EM_POLE_LORENTZ = 1
} bm_em_pole_kind;

typedef enum bm_em_axis {
    BM_EM_AXIS_X = 0,
    BM_EM_AXIS_Y = 1,
    BM_EM_AXIS_Z = 2
} bm_em_axis;

// Per-call CPU threading / flags controls. Passing NULL selects defaults
// (threads = 0 = all performance cores, flags = 0). threads > BM_EM_MAX_THREADS
// returns BM_ERR_RANGE.
typedef struct bm_em_params {
    uint32_t threads;
    uint32_t flags;
} bm_em_params;

// Optional diagnostics populated by synchronous bm_gpu_em_* calls when
// info != NULL. Pass NULL on hot GPU paths to keep steady-state shared-event
// spin waits without timestamp readbacks.
typedef struct bm_em_info {
    double gpu_ns;
    uint64_t bytes_in;
    uint64_t bytes_out;
} bm_em_info;

// ---------------------------------------------------------------------------
// 1. 3D Yee Maxwell Curl Leapfrog Descriptor
// ---------------------------------------------------------------------------
// Staggered Yee positions on [0, nx) x [0, ny) x [0, nz):
//   Ex(i,j,k) at (i+0.5, j, k),      Hx(i,j,k) at (i, j+0.5, k+0.5)
//   Ey(i,j,k) at (i, j+0.5, k),      Hy(i,j,k) at (i+0.5, j, k+0.5)
//   Ez(i,j,k) at (i, j, k+0.5),      Hz(i,j,k) at (i+0.5, j+0.5, k)
//
// Each step performs:
//   H^{n+1/2} = Da * H^{n-1/2} - Db * curl_fwd(E^n)
//   E^{n+1}   = Ca * E^n       + Cb * (curl_bwd(H^{n+1/2}) - J)
// Under BM_EM_BC_PEC, tangential E components on the six outer PEC faces
// (Ex at j==0 or k==0, Ey at i==0 or k==0, Ez at i==0 or j==0, plus zero
// ghosts at i==nx, j==ny, k==nz) are strictly zero.
// Under BM_EM_SRC_HARD (when j_src != NULL), non-zero J entries overwrite E
// (respecting PEC walls); zero entries evolve normally via Yee curl.

typedef struct bm_em_fdtd_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_steps;
    float dx;
    float dy;
    float dz;
    float dt;
    bm_em_bc bc;
    bm_em_mat_mode e_mat_mode;
    bm_em_mat_mode h_mat_mode;
    bm_em_src_mode src_mode;
    float ca;
    float cb;
    float da;
    float db;
} bm_em_fdtd_desc;

// ---------------------------------------------------------------------------
// 2. Uniaxial Convolutional Perfectly Matched Layer (CPML) Descriptor
// ---------------------------------------------------------------------------
// fdtd.bc must be BM_EM_BC_CPML. Outer faces carry PEC backing with Roden &
// Gedney recursive convolution across thicknesses (pml_x, pml_y, pml_z) where
// 2 * pml_a <= n_a and pml_x + pml_y + pml_z > 0.
// Compact packed psi buffer (size = bm_em_cpml_psi_bytes(desc)) stores three
// 128-byte-aligned face slabs:
//   - X slab: [4, nz, ny, 2 * pml_x]  (psi_Hy_x, psi_Hz_x, psi_Ey_x, psi_Ez_x)
//   - Y slab: [4, nz, 2 * pml_y, nx]  (psi_Hx_y, psi_Hz_y, psi_Ex_y, psi_Ez_y)
//   - Z slab: [4, 2 * pml_z, ny, nx]  (psi_Hx_z, psi_Hy_z, psi_Ex_z, psi_Ey_z)
// 1D coefficient buffer (size = bm_em_cpml_coeffs_bytes(desc)) is populated by
// bm_em_cpml_init_coeffs_f32 and holds [b_e, c_e, inv_k_e, b_h, c_h, inv_k_h]
// (6 * 2 * pml_a floats) consecutively for X, Y, and Z.

typedef struct bm_em_cpml_desc {
    bm_em_fdtd_desc fdtd;
    uint32_t pml_x;
    uint32_t pml_y;
    uint32_t pml_z;
    float poly_m;
    float poly_ma;
    float kappa_max;
    float sigma_max_x;
    float sigma_max_y;
    float sigma_max_z;
    float alpha_max;
    float eps0;
} bm_em_cpml_desc;

// ---------------------------------------------------------------------------
// 3. Drude-Lorentz Dispersive ADE Descriptor
// ---------------------------------------------------------------------------
// fdtd.bc must be BM_EM_BC_PEC or BM_EM_BC_PERIODIC.
// Active dispersive cells lie within [x0, x1) x [y0, y1) x [z0, z1) (and
// optionally satisfy disp_mask[local_idx] != 0 when disp_mask != NULL).
// Each pole obeys the second-order Crank-Nicolson / Tustin ADE:
//   BM_EM_POLE_DRUDE:   dJ_p/dt + gamma*J_p = eps0 * omega_p^2 * E
//   BM_EM_POLE_LORENTZ: d^2P_p/dt^2 + gamma*dP_p/dt + omega_0^2*P_p =
//                       eps0 * delta_eps * omega_0^2 * E
// Compact state buffer (size = bm_em_ade_state_bytes(desc)) packs per pole
// across the subregion box [bz, by, bx]: 3 planes (Jpx, Jpy, Jpz) per Drude
// pole and 6 planes (Jpx, Jpy, Jpz, Ppx, Ppy, Ppz) per Lorentz pole.

typedef struct bm_em_ade_pole {
    bm_em_pole_kind kind;
    float omega_p;
    float delta_eps;
    float omega_0;
    float gamma;
} bm_em_ade_pole;

typedef struct bm_em_ade_desc {
    bm_em_fdtd_desc fdtd;
    float eps0;
    float eps_inf;
    float sigma_e;
    uint32_t n_poles;
    bm_em_ade_pole poles[BM_EM_ADE_MAX_POLES];
    uint32_t x0;
    uint32_t x1;
    uint32_t y0;
    uint32_t y1;
    uint32_t z0;
    uint32_t z1;
} bm_em_ade_desc;

// ---------------------------------------------------------------------------
// 4. On-the-Fly Running DFT Monitor & Complex Poynting Flux Descriptors
// ---------------------------------------------------------------------------
// Running DFT accumulates for each frequency freqs[f] (cycles per time scale)
// and step s in [0, n_steps):
//   E_hat[c, f, v, u] += dt * E[c, ...] * exp(-j * 2*pi * freqs[f] * t_e)
//   H_hat[c, f, v, u] += dt * H[c, ...] * exp(-j * 2*pi * freqs[f] * t_h)
// with t_e = (step_start + s) * dt, t_h = (step_start + s + h_time_shift) * dt.
// When n_steps == 1, extracts the 2D planar slice at (normal_axis, slice_idx)
// over [u0, u0 + width) x [v0, v0 + height) from the 3D volume (nx, ny, nz):
//   BM_EM_AXIS_Z: u = x, v = y, normal = z
//   BM_EM_AXIS_Y: u = x, v = z, normal = y
//   BM_EM_AXIS_X: u = y, v = z, normal = x
// When n_steps > 1, requires normal_axis == BM_EM_AXIS_Z and
// slice_idx + n_steps <= nz, reading consecutive Z-slices z = slice_idx + s.
// When zero_init != 0, overwrites dft_re / dft_im instead of accumulating.

typedef struct bm_em_dft_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    bm_em_axis normal_axis;
    uint32_t slice_idx;
    uint32_t u0;
    uint32_t v0;
    uint32_t width;
    uint32_t height;
    uint32_t n_freqs;
    uint32_t step_start;
    uint32_t n_steps;
    float dt;
    float h_time_shift;
    uint32_t zero_init;
} bm_em_dft_desc;

// Complex time-averaged Poynting vector and integrated monitor power flux:
//   S = 0.5 * Re(E_hat x conj(H_hat))   -> s_out[3, n_freqs, height, width]
//   flux_out[f] = normal_sign * cell_area * sum_{v, u} S_{normal_axis}[f, v, u]

typedef struct bm_em_poynting_desc {
    uint32_t width;
    uint32_t height;
    uint32_t n_freqs;
    bm_em_axis normal_axis;
    float normal_sign;
    float cell_area;
} bm_em_poynting_desc;

// Pure descriptor, sizing, CFL, and material-coefficient helpers.
bm_status bm_em_params_check(const bm_em_params *params);
bm_status bm_em_fdtd_desc_check(const bm_em_fdtd_desc *desc);
bm_status bm_em_cpml_desc_check(const bm_em_cpml_desc *desc);
bm_status bm_em_ade_desc_check(const bm_em_ade_desc *desc);
bm_status bm_em_dft_desc_check(const bm_em_dft_desc *desc);
bm_status bm_em_poynting_desc_check(const bm_em_poynting_desc *desc);

size_t bm_em_field_bytes(uint32_t nx, uint32_t ny, uint32_t nz);
size_t bm_em_mat_bytes(uint32_t nx, uint32_t ny, uint32_t nz,
                       bm_em_mat_mode mode);
size_t bm_em_cpml_psi_bytes(const bm_em_cpml_desc *desc);
size_t bm_em_cpml_coeffs_bytes(const bm_em_cpml_desc *desc);
bm_status bm_em_cpml_init_coeffs_f32(const bm_em_cpml_desc *desc,
                                     float *coeffs_out);
uint32_t bm_em_ade_state_planes(const bm_em_ade_desc *desc);
size_t bm_em_ade_state_bytes(const bm_em_ade_desc *desc);
size_t bm_em_dft_bytes(const bm_em_dft_desc *desc);
size_t bm_em_poynting_vec_bytes(const bm_em_poynting_desc *desc);

float bm_em_cfl_dt(float dx, float dy, float dz, float c_max);
bm_status bm_em_material_e_coeffs(float eps, float sigma_e, float dt,
                                  float *ca_out, float *cb_out);
bm_status bm_em_material_h_coeffs(float mu, float sigma_m, float dt,
                                  float *da_out, float *db_out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Safe for concurrent callers sharing no mutable output ranges.
// ---------------------------------------------------------------------------

// Advances 3D Yee fields (E_io, H_io) by desc->n_steps curl leapfrog steps.
// mat_e must be NULL when e_mat_mode == BM_EM_MAT_UNIFORM and non-NULL
// otherwise (likewise mat_h for h_mat_mode). j_src may be NULL.
bm_status bm_cpu_em_fdtd_step_f32(const bm_em_fdtd_desc *desc, float *e_io,
                                  float *h_io, const float *mat_e,
                                  const float *mat_h, const float *j_src,
                                  const bm_em_params *params);

// Advances 3D Yee fields with fused 6-face uniaxial CPML absorbing boundaries
// by desc->fdtd.n_steps steps, updating E_io, H_io, and packed cpml_psi_io.
bm_status bm_cpu_em_cpml_step_f32(const bm_em_cpml_desc *desc, float *e_io,
                                  float *h_io, const float *mat_e,
                                  const float *mat_h, const float *j_src,
                                  float *cpml_psi_io, const float *cpml_coeffs,
                                  const bm_em_params *params);

// Advances 3D Yee fields coupled with multi-pole Drude-Lorentz ADE dispersion
// by desc->fdtd.n_steps steps, updating E_io, H_io, and compact ade_state_io.
// disp_mask may be NULL (all subregion cells active) or [bz * by * bx] uint8_t.
bm_status bm_cpu_em_ade_step_f32(const bm_em_ade_desc *desc, float *e_io,
                                 float *h_io, const float *mat_e,
                                 const float *mat_h, const float *j_src,
                                 float *ade_state_io, const uint8_t *disp_mask,
                                 const bm_em_params *params);

// Accumulates (or overwrites when zero_init != 0) running frequency-domain DFT
// monitors dft_re_io[6, F, H, W] and dft_im_io[6, F, H, W] from E and H.
bm_status bm_cpu_em_dft_accum_f32(const bm_em_dft_desc *desc, const float *e,
                                  const float *h, const float *freqs,
                                  float *dft_re_io, float *dft_im_io,
                                  const bm_em_params *params);

// Computes complex time-averaged Poynting vector s_out[3, F, H, W] and total
// integrated monitor power flux flux_out[F] from frequency-domain DFT fields.
bm_status bm_cpu_em_poynting_f32(const bm_em_poynting_desc *desc,
                                 const float *dft_re, const float *dft_im,
                                 float *s_out, float *flux_out,
                                 const bm_em_params *params);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) EM Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_em bm_gpu_em;

// Creates a thread-safe Metal GPU / whole-machine electromagnetics engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Shaders compile at runtime under MTLMathModeSafe
// into a per-device cached MTLLibrary.
bm_status bm_gpu_em_create(void *device, void *queue, bm_em_mode mode,
                           bm_gpu_em **out, char *message,
                           size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. Accepts NULL.
void bm_gpu_em_free(bm_gpu_em *ctx);

// Configures the GPU work fraction for BM_EM_HETERO: gpu_frac in (0.0f, 1.0f)
// pins the split ratio, gpu_frac == 0.0f restores automatic adaptive balancing,
// and any non-finite or out-of-range value returns BM_ERR_ARG.
bm_status bm_gpu_em_set_split(bm_gpu_em *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets for float32 buffers and 1-byte-aligned offsets for uint8_t masks.
// Validate all bounds, overlaps, threadgroup limits, and pre-allocate all
// scratch BEFORE opening any compute encoder; recycle temporary scratch via a
// per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - fdtd_step_f32_encode: 3 * N * 4 at e_off and h_off
//   - cpml_step_f32_encode: 3 * N * 4 at e_off and h_off,
//                           bm_em_cpml_psi_bytes(desc) at psi_off
//   - ade_step_f32_encode:  3 * N * 4 at e_off and h_off,
//                           bm_em_ade_state_bytes(desc) at ade_state_off
//   - dft_accum_f32_encode: bm_em_dft_bytes(desc) at dft_re_off and dft_im_off
//   - poynting_f32_encode:  bm_em_poynting_vec_bytes(desc) at s_out_off,
//                           desc->n_freqs * 4 at flux_out_off

bm_status bm_gpu_em_fdtd_step_f32_encode(
    bm_gpu_em *ctx, void *cb, const bm_em_fdtd_desc *desc, void *e_buf,
    size_t e_off, void *h_buf, size_t h_off, void *mat_e_buf, size_t mat_e_off,
    void *mat_h_buf, size_t mat_h_off, void *j_buf, size_t j_off);

bm_status bm_gpu_em_cpml_step_f32_encode(
    bm_gpu_em *ctx, void *cb, const bm_em_cpml_desc *desc, void *e_buf,
    size_t e_off, void *h_buf, size_t h_off, void *mat_e_buf, size_t mat_e_off,
    void *mat_h_buf, size_t mat_h_off, void *j_buf, size_t j_off,
    void *cpml_psi_buf, size_t cpml_psi_off, void *cpml_coeffs_buf,
    size_t cpml_coeffs_off);

bm_status bm_gpu_em_ade_step_f32_encode(
    bm_gpu_em *ctx, void *cb, const bm_em_ade_desc *desc, void *e_buf,
    size_t e_off, void *h_buf, size_t h_off, void *mat_e_buf, size_t mat_e_off,
    void *mat_h_buf, size_t mat_h_off, void *j_buf, size_t j_off,
    void *ade_state_buf, size_t ade_state_off, void *disp_mask_buf,
    size_t disp_mask_off);

bm_status bm_gpu_em_dft_accum_f32_encode(
    bm_gpu_em *ctx, void *cb, const bm_em_dft_desc *desc, void *e_buf,
    size_t e_off, void *h_buf, size_t h_off, void *freqs_buf, size_t freqs_off,
    void *dft_re_buf, size_t dft_re_off, void *dft_im_buf, size_t dft_im_off);

bm_status bm_gpu_em_poynting_f32_encode(
    bm_gpu_em *ctx, void *cb, const bm_em_poynting_desc *desc, void *dft_re_buf,
    size_t dft_re_off, void *dft_im_buf, size_t dft_im_off, void *s_out_buf,
    size_t s_out_off, void *flux_out_buf, size_t flux_out_off);

// Synchronous operations honoring ctx's configured bm_em_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_EM_CPU and BM_EM_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_EM_GPU and BM_EM_AUTO (including
// minimal grids). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_em_fdtd_step_f32(bm_gpu_em *ctx, const bm_em_fdtd_desc *desc,
                                  void *e_buf, void *h_buf, void *mat_e_buf,
                                  void *mat_h_buf, void *j_buf,
                                  const bm_em_params *params,
                                  bm_em_info *info);

bm_status bm_gpu_em_cpml_step_f32(bm_gpu_em *ctx, const bm_em_cpml_desc *desc,
                                  void *e_buf, void *h_buf, void *mat_e_buf,
                                  void *mat_h_buf, void *j_buf,
                                  void *cpml_psi_buf, void *cpml_coeffs_buf,
                                  const bm_em_params *params,
                                  bm_em_info *info);

bm_status bm_gpu_em_ade_step_f32(bm_gpu_em *ctx, const bm_em_ade_desc *desc,
                                 void *e_buf, void *h_buf, void *mat_e_buf,
                                 void *mat_h_buf, void *j_buf,
                                 void *ade_state_buf, void *disp_mask_buf,
                                 const bm_em_params *params, bm_em_info *info);

bm_status bm_gpu_em_dft_accum_f32(bm_gpu_em *ctx, const bm_em_dft_desc *desc,
                                  void *e_buf, void *h_buf, void *freqs_buf,
                                  void *dft_re_buf, void *dft_im_buf,
                                  const bm_em_params *params,
                                  bm_em_info *info);

bm_status bm_gpu_em_poynting_f32(bm_gpu_em *ctx,
                                 const bm_em_poynting_desc *desc,
                                 void *dft_re_buf, void *dft_im_buf,
                                 void *s_out_buf, void *flux_out_buf,
                                 const bm_em_params *params, bm_em_info *info);

#ifdef __cplusplus
}
#endif

#endif
