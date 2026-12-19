// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_OPTICS_H
#define BAREMETAL_OPTICS_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Diffractive Optics, Phase Retrieval,
// Ptychography, Sequential Aspheric Ray-Tracing & Zernike Wavefront Engine
// across 10-core normal-mode ARM64 NEON CPU, runtime-compiled Metal GPU
// (MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (zero Apple compute framework dependencies):
//
//   1. Scalar Diffraction Propagator (bm_{cpu,gpu}_optics_propagate_f32, + _encode):
//        - Propagates complex 2D wavefields U(x, y; 0) in C^{B x H x W} across
//          distance z at wavelength lambda (or per-batch lambdas[b]) using:
//            * BM_OPTICS_PROP_ASM: Band-limited Angular Spectrum Method with
//              evanescent cutoff and Matsushima-Shimobaba Nyquist anti-aliasing
//              (optional BM_OPTICS_PROP_NO_BANDLIMIT keeps evanescent cutoff).
//            * BM_OPTICS_PROP_FRESNEL_TF: Exact unitary two-step Fresnel
//              transfer function propagation.
//            * BM_OPTICS_PROP_FRESNEL_SINGLE: Single-FFT impulse-response
//              Fresnel propagation (requires z != 0; output pitch dx' =
//              lambda * |z| / (W * dx), dy' = lambda * |z| / (H * dy)).
//        - Executes inside one MTLCommandBuffer using baremetal radix-2/4 NEON
//          CPU and radix-4/8/16 Metal GPU Stockham 2D FFT kernels with 48-bit
//          phase range reduction.
//
//   2. Iterative Holographic Phase Retrieval
//      (bm_{cpu,gpu}_optics_phase_retrieve_f32, + _encode):
//        - Reconstructs complex phase from measured Fourier/Fresnel amplitude
//          M(u, v) = sqrt(I_meas) and object amplitude/support constraints over
//          n_iters inside one MTLCommandBuffer (batched across B fields):
//            * BM_OPTICS_PR_GS: Gerchberg-Saxton alternating projections with
//              monotonic L2 Fourier amplitude error reduction.
//            * BM_OPTICS_PR_HIO: Fienup Hybrid Input-Output with feedback beta
//              and optional real non-negativity (BM_OPTICS_PR_REAL_NONNEG).
//            * BM_OPTICS_PR_WIRTINGER: Amplitude Wirtinger-Flow gradient steps.
//
//   3. Extended Ptychographic Iterative Engine (ePIE)
//      (bm_{cpu,gpu}_optics_epie_f32, + _encode):
//        - Jointly reconstructs complex transmission object O(y, x) and
//          illumination probe P(y, x) from K overlapping far-field diffraction
//          intensity patterns I_k(u, v) at scan offsets (x_k, y_k) over n_epochs
//          inside one MTLCommandBuffer with deterministic parallel/mini-batch
//          rPIE-stabilized updates.
//
//   4. Sequential Multi-Surface Aspheric Ray-Tracing & OPD
//      (bm_{cpu,gpu}_optics_raytrace_f32, + _encode):
//        - Traces N skew 3D rays through S spherical, conic, and even-asphere
//          (A4..A10) refractive, reflective, or stop surfaces using analytical
//          conic roots + Newton-Raphson refinement, exact vector Snell's law,
//          TIR/vignette/miss status flags, cumulative OPL, exit-pupil OPD, and
//          RMS spot radius inside one MTLCommandBuffer.
//
//   5. Noll-Ordered Zernike Wavefront, Fraunhofer PSF & 2D MTF
//      (bm_{cpu,gpu}_optics_zernike_psf_f32, + _encode):
//        - Evaluates Noll-indexed Zernike modes Z_1..Z_J (J <= 66) on an H x W
//          circular pupil via exact Kintner polynomial recurrence, performs
//          exact discrete least-squares modal decomposition (Cholesky Gram
//          solve) or synthesis, and computes normalized Fraunhofer PSF, Strehl
//          ratio, and 2D MTF inside one MTLCommandBuffer.
//
//   6. Whole-Machine Unified-Memory BM_OPTICS_HETERO:
//        - Splits independent batches/rays across 20-core Metal GPU and 10-core
//          NEON CPU on 128-byte cache-line-disjoint boundaries with adaptive
//          EMA calibration, CPU fallback when frac <= 0.0, and 64-call
//          periodic recalibration.
//
// Buffer & status conventions:
//   - Complex float32 arrays use interleaved {re, im} float32 pairs (8 B/elem).
//   - Every _encode buffer offset must be 4-byte aligned (off = 4u supported
//     on every buffer slot).
//   - Optional 16-byte summary_buf (4 floats) reports status at summary[3]:
//       0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.
//   - BM_ERR_NONFINITE strictly outranks BM_ERR_RANGE on every execution path.

#define BM_OPTICS_MAX_THREADS 16u
#define BM_OPTICS_MIN_FFT 16u
#define BM_OPTICS_MAX_FFT_2D 2048u
#define BM_OPTICS_MAX_EPIE_PROBE 512u
#define BM_OPTICS_MAX_EPIE_OBJ 4096u
#define BM_OPTICS_MAX_BATCH 65536u
#define BM_OPTICS_MAX_ITERS 4096u
#define BM_OPTICS_MAX_EPOCHS 1024u
#define BM_OPTICS_MAX_POSITIONS 4096u
#define BM_OPTICS_MAX_SURFACES 64u
#define BM_OPTICS_MAX_RAYS (1u << 25)
#define BM_OPTICS_MAX_ZERNIKE 66u
#define BM_OPTICS_SUMMARY_FLOATS 4u
#define BM_OPTICS_CHIEF_NONE UINT32_MAX

// Execution placement for bm_gpu_optics.
typedef enum bm_optics_mode {
    BM_OPTICS_AUTO = 0,
    BM_OPTICS_GPU = 1,
    BM_OPTICS_CPU = 2,
    BM_OPTICS_HETERO = 3
} bm_optics_mode;

// Scalar diffraction propagation method.
typedef enum bm_optics_prop_method {
    BM_OPTICS_PROP_ASM = 0,
    BM_OPTICS_PROP_FRESNEL_TF = 1,
    BM_OPTICS_PROP_FRESNEL_SINGLE = 2
} bm_optics_prop_method;

// Iterative phase retrieval algorithm.
typedef enum bm_optics_pr_method {
    BM_OPTICS_PR_GS = 0,
    BM_OPTICS_PR_HIO = 1,
    BM_OPTICS_PR_WIRTINGER = 2
} bm_optics_pr_method;

// Sequential optical surface interaction type.
typedef enum bm_optics_surf_type {
    BM_OPTICS_SURF_REFRACT = 0,
    BM_OPTICS_SURF_REFLECT = 1,
    BM_OPTICS_SURF_STOP = 2
} bm_optics_surf_type;

// Per-ray terminal trace status.
typedef enum bm_optics_ray_status {
    BM_OPTICS_RAY_VALID = 0,
    BM_OPTICS_RAY_VIGNETTED = 1,
    BM_OPTICS_RAY_TIR = 2,
    BM_OPTICS_RAY_MISSED = 3
} bm_optics_ray_status;

// Zernike wavefront engine mode.
typedef enum bm_optics_zernike_mode {
    BM_OPTICS_ZERNIKE_SYNTH_PSF = 0,
    BM_OPTICS_ZERNIKE_FIT = 1,
    BM_OPTICS_ZERNIKE_SYNTH_ONLY = 2
} bm_optics_zernike_mode;

// Operation flags (validated per descriptor; unknown bits return BM_ERR_ARG).
enum {
    // propagate (ASM only): disable Matsushima-Shimobaba band-limit while
    // keeping exact evanescent cutoff (fx^2 + fy^2 <= 1 / lambda^2).
    BM_OPTICS_PROP_NO_BANDLIMIT = 1u << 0,

    // phase_retrieve (HIO/WIRTINGER): enforce real non-negative object values.
    BM_OPTICS_PR_REAL_NONNEG = 1u << 0,
    // phase_retrieve: propagate with Fresnel TF (z, lambda, dx, dy) instead of
    // Fraunhofer Fourier transform.
    BM_OPTICS_PR_FRESNEL = 1u << 1,

    // epie: hold probe fixed and reconstruct object only.
    BM_OPTICS_EPIE_NO_PROBE_UPDATE = 1u << 0,
    // epie: deterministic coprime-stride scan ordering across mini-batches.
    BM_OPTICS_EPIE_SHUFFLE = 1u << 1,

    // zernike_psf: keep PSF DC at (0, 0) instead of centering at (ny/2, nx/2).
    BM_OPTICS_ZERNIKE_UNCENTERED_PSF = 1u << 0
};

// Per-call threading controls. NULL selects defaults (threads = 0 uses all
// performance cores, flags = 0).
typedef struct bm_optics_params {
    uint32_t threads;
    uint32_t flags;
} bm_optics_params;

// ---------------------------------------------------------------------------
// Operation Descriptors & Surface Prescription
// ---------------------------------------------------------------------------

// 1. Scalar diffraction propagation descriptor.
typedef struct bm_optics_propagate_desc {
    uint32_t batch; // 1 .. BM_OPTICS_MAX_BATCH
    uint32_t ny;    // power of two in [16, 2048]
    uint32_t nx;    // power of two in [16, 2048]
    bm_optics_prop_method method;
    float dx;       // pixel pitch along x (finite > 0)
    float dy;       // pixel pitch along y (finite > 0)
    float lambda;   // wavelength (finite > 0; default when lambdas == NULL)
    float z;        // propagation distance (finite; != 0 for FRESNEL_SINGLE)
    uint32_t flags; // 0 or BM_OPTICS_PROP_NO_BANDLIMIT (ASM only)
} bm_optics_propagate_desc;

// 2. Iterative holographic phase retrieval descriptor.
typedef struct bm_optics_phase_retrieve_desc {
    uint32_t batch;   // 1 .. BM_OPTICS_MAX_BATCH
    uint32_t ny;      // power of two in [16, 2048]
    uint32_t nx;      // power of two in [16, 2048]
    uint32_t n_iters; // 1 .. BM_OPTICS_MAX_ITERS
    bm_optics_pr_method method;
    float beta;       // HIO feedback / WF step: 0 -> default (0.7 / 0.5), else (0, 2]
    float dx;         // > 0 when BM_OPTICS_PR_FRESNEL set
    float dy;         // > 0 when BM_OPTICS_PR_FRESNEL set
    float lambda;     // > 0 when BM_OPTICS_PR_FRESNEL set
    float z;          // finite (used when BM_OPTICS_PR_FRESNEL set)
    uint32_t flags;   // BM_OPTICS_PR_REAL_NONNEG (HIO/WF) | BM_OPTICS_PR_FRESNEL
} bm_optics_phase_retrieve_desc;

// 3. Extended Ptychographic Iterative Engine (ePIE) descriptor.
typedef struct bm_optics_epie_desc {
    uint32_t obj_ny;     // >= probe_ny, <= BM_OPTICS_MAX_EPIE_OBJ
    uint32_t obj_nx;     // >= probe_nx, <= BM_OPTICS_MAX_EPIE_OBJ
    uint32_t probe_ny;   // power of two in [16, 512]
    uint32_t probe_nx;   // power of two in [16, 512]
    uint32_t n_pos;      // 1 .. BM_OPTICS_MAX_POSITIONS
    uint32_t n_epochs;   // 1 .. BM_OPTICS_MAX_EPOCHS
    uint32_t mini_batch; // 0 -> n_pos (parallel epoch), else 1..n_pos
    float alpha;         // object step: 0 -> 1.0f, else (0, 2]
    float beta;          // probe step: 0 -> 1.0f (or 0 with NO_PROBE_UPDATE), else (0, 2]
    float reg_obj;       // object rPIE gamma_O: 0 -> 0.15f, else (0, 1]
    float reg_probe;     // probe rPIE gamma_P: 0 -> 0.15f, else (0, 1]
    float eps;           // stabilizer floor: 0 -> 1e-6f, else > 0
    uint32_t flags;      // BM_OPTICS_EPIE_NO_PROBE_UPDATE | BM_OPTICS_EPIE_SHUFFLE
} bm_optics_epie_desc;

// 4. Sequential optical surface prescription (48 bytes, flat, 4-byte aligned).
// Sag in local vertex coordinates:
//   z(r) = c*r^2 / (1 + sqrt(1 - (1 + conic)*c^2*r^2))
//          + a4*r^4 + a6*r^6 + a8*r^8 + a10*r^10.
typedef struct bm_optics_surface {
    float curvature; // c = 1/R (0 = flat plane)
    float conic;     // kappa (0 = sphere, -1 = paraboloid)
    float a4;        // even asphere 4th-order coefficient
    float a6;        // even asphere 6th-order coefficient
    float a8;        // even asphere 8th-order coefficient
    float a10;       // even asphere 10th-order coefficient
    float thickness; // axial shift to next surface vertex (may be < 0 after reflection)
    float n_after;   // refractive index after surface (finite > 0)
    float semi_ap;   // clear semi-aperture (>= 0; 0 = unbounded)
    uint32_t type;   // bm_optics_surf_type (0=REFRACT, 1=REFLECT, 2=STOP)
    uint32_t flags;  // must be 0
    float pad0;      // explicit padding (set to 0.0f)
} bm_optics_surface;

typedef struct bm_optics_raytrace_desc {
    uint32_t n_rays;        // 1 .. BM_OPTICS_MAX_RAYS
    uint32_t n_surfaces;    // 1 .. BM_OPTICS_MAX_SURFACES
    uint32_t chief_ray_idx; // < n_rays for OPD reference, or BM_OPTICS_CHIEF_NONE
    float n_init;           // initial object-space refractive index (finite > 0)
    float lambda;           // OPD reference wavelength (> 0 -> waves; 0 -> path length)
    uint32_t flags;         // must be 0
} bm_optics_raytrace_desc;

// 5. Noll-ordered Zernike wavefront, PSF & MTF descriptor.
typedef struct bm_optics_zernike_desc {
    uint32_t batch;     // 1 .. BM_OPTICS_MAX_BATCH
    uint32_t ny;        // power of two in [16, 2048]
    uint32_t nx;        // power of two in [16, 2048]
    uint32_t n_modes;   // Noll modes J in [1, BM_OPTICS_MAX_ZERNIKE]
    bm_optics_zernike_mode mode;
    float pupil_radius; // normalized circular pupil radius: 0 -> 0.5f, else (0, 1]
    uint32_t flags;     // 0 or BM_OPTICS_ZERNIKE_UNCENTERED_PSF
} bm_optics_zernike_desc;

// ---------------------------------------------------------------------------
// Optional Diagnostics (pass NULL inside timed loops to avoid timestamp sync)
// ---------------------------------------------------------------------------

typedef struct bm_optics_propagate_info {
    double power_in;
    double power_out;
    double max_abs;
    double gpu_ns;
} bm_optics_propagate_info;

typedef struct bm_optics_phase_retrieve_info {
    double initial_residual;
    double final_residual;
    double max_abs;
    double gpu_ns;
} bm_optics_phase_retrieve_info;

typedef struct bm_optics_epie_info {
    double initial_residual;
    double final_residual;
    double obj_max_abs;
    double probe_max_abs;
    double gpu_ns;
} bm_optics_epie_info;

typedef struct bm_optics_raytrace_info {
    uint32_t n_valid;
    uint32_t n_vignetted;
    uint32_t n_tir;
    uint32_t n_missed;
    double centroid_x;
    double centroid_y;
    double rms_spot_radius;
    double rms_opd;
    double gpu_ns;
} bm_optics_raytrace_info;

typedef struct bm_optics_zernike_info {
    double strehl_ratio;
    double rms_wfe;
    double psf_sum;
    double gpu_ns;
} bm_optics_zernike_info;

// ---------------------------------------------------------------------------
// Pure Validators & Noll Zernike Helpers
// ---------------------------------------------------------------------------

bm_status bm_optics_params_check(const bm_optics_params *params);
bm_status bm_optics_propagate_desc_check(const bm_optics_propagate_desc *desc);
bm_status bm_optics_phase_retrieve_desc_check(
    const bm_optics_phase_retrieve_desc *desc);
bm_status bm_optics_epie_desc_check(const bm_optics_epie_desc *desc);
bm_status bm_optics_surface_check(const bm_optics_surface *surf);
bm_status bm_optics_raytrace_desc_check(const bm_optics_raytrace_desc *desc);
bm_status bm_optics_zernike_desc_check(const bm_optics_zernike_desc *desc);

// Maps 1-based Noll index j in [1, BM_OPTICS_MAX_ZERNIKE] to radial order
// n >= 0 and signed azimuthal order m (> 0 for cos(m*theta) [even j],
// < 0 for sin(|m|*theta) [odd j], 0 for axisymmetric modes).
bm_status bm_optics_noll_to_nm(uint32_t j, uint32_t *n_out, int32_t *m_out);

// Evaluates Noll-normalized Zernike mode Z_j(x, y) on the normalized pupil
// disk (returns 0.0 if j is out of range or x^2 + y^2 > 1).
float bm_optics_zernike_eval_f32(uint32_t j, float x, float y);
double bm_optics_zernike_eval_f64(uint32_t j, double x, double y);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// 1. Scalar diffraction propagation.
// - u_in, u_out: [batch * ny * nx * 2] interleaved {re, im} float32 (disjoint).
// - lambdas:     optional [batch] float32 per-field wavelengths (NULL -> desc->lambda).
bm_status bm_cpu_optics_propagate_f32(const bm_optics_propagate_desc *desc,
                                      const float *u_in, const float *lambdas,
                                      float *u_out,
                                      const bm_optics_params *params,
                                      bm_optics_propagate_info *info);

// 2. Iterative holographic phase retrieval (GS / HIO / Wirtinger-Flow).
// - u_init, u_out:     [batch * ny * nx * 2] complex float32 (disjoint).
// - target_amp:        [batch * ny * nx] float32 >= 0 (unshifted unitary FFT order).
// - object_constraint: optional [batch * ny * nx] float32 >= 0 (GS amplitude or
//                      HIO/WF binary support mask > 0.5; NULL uses defaults).
// - residuals_out:     optional [batch * n_iters] float32 per-iteration L2 residual.
bm_status bm_cpu_optics_phase_retrieve_f32(
    const bm_optics_phase_retrieve_desc *desc, const float *u_init,
    const float *target_amp, const float *object_constraint, float *u_out,
    float *residuals_out, const bm_optics_params *params,
    bm_optics_phase_retrieve_info *info);

// 3. Extended Ptychographic Iterative Engine (ePIE).
// - diff_intensity: [n_pos * probe_ny * probe_nx] float32 >= 0 (far-field |F(P*O_k)|^2).
// - pos_xy:         [n_pos * 2] uint32_t {x_k, y_k} top-left scan offsets.
// - obj_init/out:   [obj_ny * obj_nx * 2] complex float32 (disjoint).
// - probe_init/out: [probe_ny * probe_nx * 2] complex float32 (disjoint).
// - residuals_out:  optional [n_epochs] float32 relative Fourier amplitude residual.
bm_status bm_cpu_optics_epie_f32(const bm_optics_epie_desc *desc,
                                 const float *diff_intensity,
                                 const uint32_t *pos_xy, const float *obj_init,
                                 const float *probe_init, float *obj_out,
                                 float *probe_out, float *residuals_out,
                                 const bm_optics_params *params,
                                 bm_optics_epie_info *info);

// 4. Sequential multi-surface aspheric optical ray-tracing & OPD.
// - surfaces:   [n_surfaces] bm_optics_surface.
// - rays_in:    [n_rays * 6] float32 {x, y, z, dx, dy, dz}.
// - rays_out:   [n_rays * 8] float32 {x, y, z, dx, dy, dz, opl, opd}.
// - status_out: [n_rays] uint32_t (bm_optics_ray_status).
bm_status bm_cpu_optics_raytrace_f32(const bm_optics_raytrace_desc *desc,
                                     const bm_optics_surface *surfaces,
                                     const float *rays_in, float *rays_out,
                                     uint32_t *status_out,
                                     const bm_optics_params *params,
                                     bm_optics_raytrace_info *info);

// 5. Noll-ordered Zernike wavefront fit/synthesis, Fraunhofer PSF & 2D MTF.
// - coeffs_in:     [batch * n_modes] float32 (SYNTH_PSF / SYNTH_ONLY; NULL for FIT).
// - wavefront_in:  [batch * ny * nx] float32 (FIT; NULL for SYNTH_*).
// - pupil_amp:     optional [ny * nx] float32 >= 0 (NULL -> uniform circular pupil).
// - coeffs_out:    [batch * n_modes] float32 (FIT; NULL for SYNTH_*).
// - wavefront_out: [batch * ny * nx] float32 (required SYNTH_ONLY; opt SYNTH_PSF; NULL FIT).
// - psf_out:       [batch * ny * nx] float32 (required SYNTH_PSF; opt FIT; NULL SYNTH_ONLY).
// - mtf_out:       optional [batch * ny * nx] float32 (SYNTH_PSF / FIT; NULL SYNTH_ONLY).
bm_status bm_cpu_optics_zernike_psf_f32(
    const bm_optics_zernike_desc *desc, const float *coeffs_in,
    const float *wavefront_in, const float *pupil_amp, float *coeffs_out,
    float *wavefront_out, float *psf_out, float *mtf_out,
    const bm_optics_params *params, bm_optics_zernike_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_optics bm_gpu_optics;

bm_status bm_gpu_optics_create(void *device, void *queue, bm_optics_mode mode,
                               bm_gpu_optics **out, char *message,
                               size_t message_size);
void bm_gpu_optics_free(bm_gpu_optics *ctx);

// Fixes the GPU workload fraction for BM_OPTICS_HETERO to gpu_frac in (0, 1),
// or restores shape-keyed adaptive calibration when gpu_frac == 0.0f.
bm_status bm_gpu_optics_set_split(bm_gpu_optics *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with any 4-byte-
// aligned offset (including off = 4u). Validate bounds, overlaps, descriptors,
// and pipeline limits and pre-allocate scratch BEFORE opening any compute
// encoder on cb. Scratch is recycled through a per-slot MTLSharedEvent pool
// (zero completion handlers).
//
// Exact output byte lengths (verified with 0xA5 guard canaries):
//   - propagate_f32_encode:      u_out (batch*ny*nx*8), summary (16)
//   - phase_retrieve_f32_encode: u_out (batch*ny*nx*8),
//                                residuals_out (opt: batch*n_iters*4), summary (16)
//   - epie_f32_encode:           obj_out (obj_ny*obj_nx*8),
//                                probe_out (probe_ny*probe_nx*8),
//                                residuals_out (opt: n_epochs*4), summary (16)
//   - raytrace_f32_encode:       rays_out (n_rays*32), status_out (n_rays*4),
//                                summary (16)
//   - zernike_psf_f32_encode:    coeffs_out (batch*n_modes*4),
//                                wavefront_out/psf_out/mtf_out (batch*ny*nx*4),
//                                summary (16)

bm_status bm_gpu_optics_propagate_f32_encode(
    bm_gpu_optics *ctx, void *cb, const bm_optics_propagate_desc *desc,
    void *u_in_buf, size_t u_in_off, void *lambdas_buf, size_t lambdas_off,
    void *u_out_buf, size_t u_out_off, void *summary_buf, size_t summary_off,
    const bm_optics_params *params);

bm_status bm_gpu_optics_phase_retrieve_f32_encode(
    bm_gpu_optics *ctx, void *cb, const bm_optics_phase_retrieve_desc *desc,
    void *u_init_buf, size_t u_init_off, void *target_amp_buf,
    size_t target_amp_off, void *object_constraint_buf,
    size_t object_constraint_off, void *u_out_buf, size_t u_out_off,
    void *residuals_out_buf, size_t residuals_out_off, void *summary_buf,
    size_t summary_off, const bm_optics_params *params);

bm_status bm_gpu_optics_epie_f32_encode(
    bm_gpu_optics *ctx, void *cb, const bm_optics_epie_desc *desc,
    void *diff_intensity_buf, size_t diff_intensity_off, void *pos_xy_buf,
    size_t pos_xy_off, void *obj_init_buf, size_t obj_init_off,
    void *probe_init_buf, size_t probe_init_off, void *obj_out_buf,
    size_t obj_out_off, void *probe_out_buf, size_t probe_out_off,
    void *residuals_out_buf, size_t residuals_out_off, void *summary_buf,
    size_t summary_off, const bm_optics_params *params);

bm_status bm_gpu_optics_raytrace_f32_encode(
    bm_gpu_optics *ctx, void *cb, const bm_optics_raytrace_desc *desc,
    void *surfaces_buf, size_t surfaces_off, void *rays_in_buf,
    size_t rays_in_off, void *rays_out_buf, size_t rays_out_off,
    void *status_out_buf, size_t status_out_off, void *summary_buf,
    size_t summary_off, const bm_optics_params *params);

bm_status bm_gpu_optics_zernike_psf_f32_encode(
    bm_gpu_optics *ctx, void *cb, const bm_optics_zernike_desc *desc,
    void *coeffs_in_buf, size_t coeffs_in_off, void *wavefront_in_buf,
    size_t wavefront_in_off, void *pupil_amp_buf, size_t pupil_amp_off,
    void *coeffs_out_buf, size_t coeffs_out_off, void *wavefront_out_buf,
    size_t wavefront_out_off, void *psf_out_buf, size_t psf_out_off,
    void *mtf_out_buf, size_t mtf_out_off, void *summary_buf,
    size_t summary_off, const bm_optics_params *params);

// Synchronous operations honoring ctx's configured bm_optics_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_OPTICS_CPU and BM_OPTICS_HETERO with BM_ERR_ARG; execute
// MTLStorageModePrivate buffers cleanly on-device under BM_OPTICS_GPU and
// BM_OPTICS_AUTO (including minimal 1-item shapes). Safe for concurrent callers
// sharing ctx.

bm_status bm_gpu_optics_propagate_f32(bm_gpu_optics *ctx,
                                      const bm_optics_propagate_desc *desc,
                                      void *u_in_buf, void *lambdas_buf,
                                      void *u_out_buf,
                                      const bm_optics_params *params,
                                      bm_optics_propagate_info *info);

bm_status bm_gpu_optics_phase_retrieve_f32(
    bm_gpu_optics *ctx, const bm_optics_phase_retrieve_desc *desc,
    void *u_init_buf, void *target_amp_buf, void *object_constraint_buf,
    void *u_out_buf, void *residuals_out_buf, const bm_optics_params *params,
    bm_optics_phase_retrieve_info *info);

bm_status bm_gpu_optics_epie_f32(bm_gpu_optics *ctx,
                                 const bm_optics_epie_desc *desc,
                                 void *diff_intensity_buf, void *pos_xy_buf,
                                 void *obj_init_buf, void *probe_init_buf,
                                 void *obj_out_buf, void *probe_out_buf,
                                 void *residuals_out_buf,
                                 const bm_optics_params *params,
                                 bm_optics_epie_info *info);

bm_status bm_gpu_optics_raytrace_f32(bm_gpu_optics *ctx,
                                     const bm_optics_raytrace_desc *desc,
                                     void *surfaces_buf, void *rays_in_buf,
                                     void *rays_out_buf, void *status_out_buf,
                                     const bm_optics_params *params,
                                     bm_optics_raytrace_info *info);

bm_status bm_gpu_optics_zernike_psf_f32(
    bm_gpu_optics *ctx, const bm_optics_zernike_desc *desc, void *coeffs_in_buf,
    void *wavefront_in_buf, void *pupil_amp_buf, void *coeffs_out_buf,
    void *wavefront_out_buf, void *psf_out_buf, void *mtf_out_buf,
    const bm_optics_params *params, bm_optics_zernike_info *info);

#ifdef __cplusplus
}
#endif

#endif
