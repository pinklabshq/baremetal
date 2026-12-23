// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_ACOUSTICS_H
#define BAREMETAL_ACOUSTICS_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Acoustics engine across 10-core pure
// normal-mode ARM64 NEON CPU (src/cpu_acoustics.c), 20-core runtime-compiled
// Metal GPU (src/gpu_acoustics.m, MTLMathModeSafe), and zero-copy unified-
// memory concurrent GPU + CPU execution (BM_ACOUSTICS_HETERO), with zero
// Apple compute framework dependencies:
//   1. Single-CB 2D/3D k-Space Pseudospectral Nonlinear Westervelt Ultrasound
//      Solver (coupled particle velocity, split acoustic density, exact
//      sinc(c_ref*|k|*dt/2) dispersion correction, staggered spectral
//      derivatives, power-law/thermoviscous absorption, and split-field PML).
//   2. Whole-Machine Medical Ultrasound Delay-and-Sum (DAS) + Mallart-Fink
//      Coherence-Factor (CF) Adaptive B-Mode Beamformer (dynamic receive
//      focusing, F-number Hann apodization, linear/cubic fractional-delay
//      interpolation, analytic Hilbert envelope, and log-compressed B-mode).
//   3. Whole-Machine 3D Image-Source Method (ISM) + Bit-Identical Philox4x32-10
//      Diffuse Late-Tail Room Impulse Response (RIR) Synthesizer & Backward
//      Schroeder Acoustic Metrics (EDC, RT60, EDT, C80, D50).
//   4. Whole-Machine High-Order Ambisonics (HOA, Order L <= 7, C <= 64
//      channels) Encoding, Exact Ivanic-Ruedenberg Wigner-D SO(3) Rotation,
//      and Loudspeaker/Binaural Decoding.
//   5. Single-CB Underwater Range-Dependent Split-Step Fourier / Wide-Angle
//      Thomson-Chapman Parabolic-Equation (PE) Ocean Acoustic Solver with
//      exact DST-II/III pressure-release surface and seabed sponge layer.
//   6. Whole-Machine Stratified-Medium RK4 Hamiltonian Acoustic Ray Tracing,
//      Cubic-Spline Sound-Speed Profiles, Specular Reflections, and Dynamic-Ray
//      Geometric-Spreading Transmission Loss (TL).
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_ACOUSTICS_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): iterations / steps
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_ACOUSTICS_MAX_THREADS 16u
#define BM_ACOUSTICS_MAX_HOA_ORDER 7u
#define BM_ACOUSTICS_MAX_HOA_CHANNELS 64u
#define BM_ACOUSTICS_MAX_KWAVE_2D 1024u
#define BM_ACOUSTICS_MAX_KWAVE_3D_Z 128u
#define BM_ACOUSTICS_MAX_BF_NZ 4096u
#define BM_ACOUSTICS_MAX_BF_ELEMS 1024u
#define BM_ACOUSTICS_MAX_ISM_ORDER 20u
#define BM_ACOUSTICS_MAX_SINC_HALF 32u
#define BM_ACOUSTICS_MAX_HOA_SRCS 256u
#define BM_ACOUSTICS_MAX_PE_NZ 4096u
#define BM_ACOUSTICS_MAX_RAY_NZ 8192u
#define BM_ACOUSTICS_SUMMARY_WORDS 12u

// Execution placement for bm_gpu_acoustics.
typedef enum bm_acoustics_mode {
    BM_ACOUSTICS_AUTO = 0,
    BM_ACOUSTICS_GPU = 1,
    BM_ACOUSTICS_CPU = 2,
    BM_ACOUSTICS_HETERO = 3
} bm_acoustics_mode;

// Transmit geometry for ultrasound B-mode beamforming.
typedef enum bm_acoustics_tx_mode {
    BM_ACOUSTICS_TX_PLANE_WAVE = 0,
    BM_ACOUSTICS_TX_SYNTHETIC_APERTURE = 1
} bm_acoustics_tx_mode;

// Fractional-delay interpolation scheme for ultrasound beamforming.
typedef enum bm_acoustics_interp_mode {
    BM_ACOUSTICS_INTERP_LINEAR = 0,
    BM_ACOUSTICS_INTERP_CUBIC = 1
} bm_acoustics_interp_mode;

// Real spherical-harmonic normalization convention for HOA.
typedef enum bm_acoustics_sh_norm {
    BM_ACOUSTICS_SH_SN3D = 0, // Schmidt semi-normalized (AmbiX ACN/SN3D)
    BM_ACOUSTICS_SH_ORTHO = 1 // Orthonormal on S^2: sum Y_n^m(u)Y_n^m(v) = (2n+1)/(4pi) P_n(u.v)
} bm_acoustics_sh_norm;

// Parabolic-equation diffraction/refraction propagator mode.
typedef enum bm_acoustics_pe_mode {
    BM_ACOUSTICS_PE_TAPPERT = 0,         // Narrow-angle Tappert SSF
    BM_ACOUSTICS_PE_THOMSON_CHAPMAN = 1  // Wide-angle Thomson-Chapman SSF
} bm_acoustics_pe_mode;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_acoustics_buf {
    void *buf;
    size_t off;
} bm_acoustics_buf;

// 1. 2D/3D k-Space Pseudospectral Nonlinear Westervelt Ultrasound parameters.
//    Grid layout is row-major [b, z, y, x] (nx fastest); 2D when nz == 1.
typedef struct bm_acoustics_kwave_params {
    uint32_t batch;       // B >= 1
    uint32_t nx;          // power of 2 in [8, 1024]
    uint32_t ny;          // power of 2 in [8, 1024]
    uint32_t nz;          // 1 (2D) or power of 2 in [4, 128] (3D)
    uint32_t n_steps;     // time steps in [1, 100000]
    uint32_t n_sources;   // optional additive pressure sources >= 0
    uint32_t n_sensors;   // optional sensor points >= 0
    uint32_t pml_size;    // split-field PML cells per boundary (0 = periodic)
    float dx;             // x cell spacing > 0 (m)
    float dy;             // y cell spacing > 0 (m)
    float dz;             // z cell spacing > 0 (m)
    float dt;             // time step > 0 (s)
    float c_ref;          // k-space reference sound speed > 0 (m/s)
    float pml_alpha;      // PML max attenuation >= 0 (Np/cell)
    float alpha_coeff;    // power-law absorption coeff >= 0 (Np / (m * (rad/s)^y))
    float alpha_power;    // absorption exponent in [1.0f, 2.0f]
    uint32_t threads;     // 0 = auto, <= BM_ACOUSTICS_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_acoustics_kwave_params;

// 2. Medical Ultrasound DAS + Coherence-Factor B-Mode Beamformer parameters.
//    Image layout is [b, ix, iz] (axial depth iz contiguous for Hilbert FFT).
typedef struct bm_acoustics_ultrasound_bf_params {
    uint32_t batch;         // B frames >= 1
    uint32_t nx_img;        // lateral scanlines >= 1
    uint32_t nz_img;        // axial pixels per scanline in [1, 4096]
    uint32_t n_elements;    // transducer elements M in [1, 1024]
    uint32_t n_samples;     // RF time samples per element S >= 2
    bm_acoustics_tx_mode tx_mode;
    bm_acoustics_interp_mode interp_mode;
    uint32_t use_cf;        // 0 = DAS, 1 = Mallart-Fink CF * DAS
    float c0;               // speed of sound > 0 (m/s)
    float fs;               // sampling frequency > 0 (Hz)
    float t0;               // recording start time (s, finite)
    float tx_angle;         // plane-wave steering angle (rad, finite)
    float tx_x;             // synthetic-aperture source x (m, finite)
    float tx_z;             // synthetic-aperture source z (m, finite)
    float f_number;         // dynamic receive F-number >= 0 (0 = full aperture)
    float dynamic_range_db; // log-compression floor > 0 (dB)
    float ref_amp;          // log-compression reference amplitude > 0
    uint32_t threads;       // 0 = auto, <= BM_ACOUSTICS_MAX_THREADS
    uint32_t flags;         // must be 0
} bm_acoustics_ultrasound_bf_params;

// 3. 3D Image-Source Method + Philox Late-Tail Room RIR parameters.
typedef struct bm_acoustics_room_rir_params {
    uint32_t n_mics;          // M microphones >= 1
    uint32_t ism_order;       // Manhattan reflection order K in [0, 20]
    uint32_t n_samples;       // RIR length T >= 16
    uint32_t sinc_half_width; // Hann-windowed sinc half width H in [1, 32]
    float room_dims[3];       // shoebox (Lx, Ly, Lz) > 0 (m)
    float wall_alpha[6];      // absorption [x0, x1, y0, y1, z0, z1] in [0, 1]
    float src_pos[3];         // source (sx, sy, sz) inside [0, Lx] x [0, Ly] x [0, Lz]
    float c0;                 // speed of sound > 0 (m/s)
    float fs;                 // sample rate > 0 (Hz)
    float late_tail_gain;     // Philox diffuse tail gain >= 0 (0 = pure ISM)
    uint64_t seed;            // deterministic Philox4x32-10 seed
    uint32_t threads;         // 0 = auto, <= BM_ACOUSTICS_MAX_THREADS
    uint32_t flags;           // must be 0
} bm_acoustics_room_rir_params;

// 4. High-Order Ambisonics (HOA, Order L <= 7) Encode/Rotate/Decode parameters.
typedef struct bm_acoustics_ambisonics_params {
    uint32_t batch;      // B audio blocks >= 1
    uint32_t n_samples;  // S samples per block >= 1
    uint32_t n_sources;  // K audio sources in [1, 256]
    uint32_t order;      // HOA order L in [0, 7] -> C = (L + 1)^2 <= 64
    uint32_t n_speakers; // M speaker/binaural outputs (>= 0; >= 1 if spk_out != NULL)
    bm_acoustics_sh_norm sh_norm;
    uint32_t threads;    // 0 = auto, <= BM_ACOUSTICS_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_acoustics_ambisonics_params;

// 5. Underwater Split-Step Fourier Parabolic-Equation (PE) parameters.
//    Depth grid z_j = (j + 0.5) * dz with exact DST-II/III pressure-release
//    boundary condition psi(z = 0) = 0.
typedef struct bm_acoustics_underwater_pe_params {
    uint32_t nz;           // depth points, power of 2 in [16, 4096]
    uint32_t n_ranges;     // range steps R in [1, 65536]
    uint32_t n_freqs;      // narrowband frequencies F in [1, 1024]
    uint32_t c_is_2d;      // 0: c_profile[nz], 1: c_profile[n_ranges, nz]
    bm_acoustics_pe_mode prop_mode;
    float dz;              // depth spacing > 0 (m)
    float dr;              // range step > 0 (m)
    float r0;              // starting range > 0 (m)
    float c_ref;           // reference sound speed > 0 (m/s)
    uint32_t sponge_cells; // seabed sponge layer thickness (< nz; 0 = lossless)
    float sponge_alpha;    // seabed sponge peak attenuation >= 0 (Np/m)
    uint32_t threads;      // 0 = auto, <= BM_ACOUSTICS_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_acoustics_underwater_pe_params;

// 6. Stratified-Medium RK4 Hamiltonian Acoustic Ray-Tracing parameters.
typedef struct bm_acoustics_ray_trace_params {
    uint32_t n_rays;    // N >= 1
    uint32_t n_steps;   // RK4 steps S in [1, 65536]
    uint32_t n_z;       // depth sound-speed samples in [2, 8192]
    uint32_t dim;       // 2 (r-z) or 3 (x-y-z)
    float dz;           // depth table spacing > 0 (m; z_max = (n_z - 1) * dz)
    float ds;           // RK4 arc-length step > 0 (m)
    float refl_surf;    // surface specular reflection coeff in (0, 1]
    float refl_bot;     // bottom specular reflection coeff in (0, 1]
    float vol_atten;    // volume attenuation >= 0 (Np/m)
    float q_min;        // caustic spreading regularization > 0
    uint32_t threads;   // 0 = auto, <= BM_ACOUSTICS_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_acoustics_ray_trace_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback and extra reduction passes.
typedef struct bm_acoustics_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_acoustics_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_acoustics_kwave_params bm_acoustics_kwave_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dx,
    float dt, float c_ref);

bm_acoustics_ultrasound_bf_params bm_acoustics_ultrasound_bf_params_default(
    uint32_t batch, uint32_t nx_img, uint32_t nz_img, uint32_t n_elements,
    uint32_t n_samples, float c0, float fs);

bm_acoustics_room_rir_params bm_acoustics_room_rir_params_default(
    uint32_t n_mics, uint32_t ism_order, uint32_t n_samples, float lx, float ly,
    float lz, float fs);

bm_acoustics_ambisonics_params bm_acoustics_ambisonics_params_default(
    uint32_t batch, uint32_t n_samples, uint32_t n_sources, uint32_t order,
    uint32_t n_speakers);

bm_acoustics_underwater_pe_params bm_acoustics_underwater_pe_params_default(
    uint32_t nz, uint32_t n_ranges, uint32_t n_freqs, float dz, float dr,
    float c_ref);

bm_acoustics_ray_trace_params bm_acoustics_ray_trace_params_default(
    uint32_t n_rays, uint32_t n_steps, uint32_t n_z, uint32_t dim, float dz,
    float ds);

bm_status bm_acoustics_kwave_params_check(const bm_acoustics_kwave_params *p);
bm_status bm_acoustics_ultrasound_bf_params_check(
    const bm_acoustics_ultrasound_bf_params *p);
bm_status bm_acoustics_room_rir_params_check(
    const bm_acoustics_room_rir_params *p);
bm_status bm_acoustics_ambisonics_params_check(
    const bm_acoustics_ambisonics_params *p);
bm_status bm_acoustics_underwater_pe_params_check(
    const bm_acoustics_underwater_pe_params *p);
bm_status bm_acoustics_ray_trace_params_check(
    const bm_acoustics_ray_trace_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_acoustics_kwave_f32(
    const float *p_init, const float *u_init, const float *c0,
    const float *rho0, const float *bon_a, const uint32_t *src_indices,
    const float *src_signal, const uint32_t *sensor_indices, float *p_out,
    float *p_max_out, float *sensor_out,
    const bm_acoustics_kwave_params *params, bm_acoustics_info *info);

bm_status bm_cpu_acoustics_ultrasound_bf_f32(
    const float *rf_data, const float *elem_x, const float *elem_z,
    const float *grid_x, const float *grid_z, float *rf_out, float *env_out,
    float *bmode_out, float *cf_out,
    const bm_acoustics_ultrasound_bf_params *params, bm_acoustics_info *info);

bm_status bm_cpu_acoustics_room_rir_f32(
    const float *mic_pos, float *rir_out, float *edc_db_out, float *metrics_out,
    const bm_acoustics_room_rir_params *params, bm_acoustics_info *info);

bm_status bm_cpu_acoustics_ambisonics_f32(
    const float *src_audio, const float *src_dirs, const float *euler_zyz,
    const float *decode_mat, float *hoa_out, float *spk_out, float *sh_out,
    float *wigner_d_out, const bm_acoustics_ambisonics_params *params,
    bm_acoustics_info *info);

bm_status bm_cpu_acoustics_underwater_pe_f32(
    const float *freqs, const float *c_profile, const float *alpha_profile,
    const float *psi_init, float *tl_out, float *psi_out,
    const bm_acoustics_underwater_pe_params *params, bm_acoustics_info *info);

bm_status bm_cpu_acoustics_ray_trace_f32(
    const float *c_tab, const float *ray_init, float *end_state_out,
    uint32_t *bounces_out, float *traj_out,
    const bm_acoustics_ray_trace_params *params, bm_acoustics_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Acoustics Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_acoustics bm_gpu_acoustics;

bm_status bm_gpu_acoustics_create(void *device, void *queue,
                                  bm_acoustics_mode mode,
                                  bm_gpu_acoustics **out, char *message,
                                  size_t message_size);
void bm_gpu_acoustics_free(bm_gpu_acoustics *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_ACOUSTICS_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f.
bm_status bm_gpu_acoustics_set_split(bm_gpu_acoustics *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// overlaps, PSO invariants, and pre-allocate ALL scratch buffers (enforcing
// UINT32_MAX per-buffer & 4 GiB total caps) BEFORE opening a compute encoder.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries):
//   - kwave_f32_encode:         p_out (B*N*4 B), p_max_out (B*N*4 B, opt),
//                               sensor_out (B*n_sensors*n_steps*4 B, if >0),
//                               summary (48 B, opt)
//   - ultrasound_bf_f32_encode: rf_out (B*P*4 B), env_out (B*P*4 B, opt),
//                               bmode_out (B*P*4 B, opt),
//                               cf_out (B*P*4 B, opt), summary (48 B, opt)
//   - room_rir_f32_encode:      rir_out (M*T*4 B), edc_db_out (M*T*4 B, opt),
//                               metrics_out (M*16 B, opt), summary (48 B, opt)
//   - ambisonics_f32_encode:    hoa_out (B*C*S*4 B),
//                               spk_out (B*M_spk*S*4 B, opt),
//                               sh_out (B*C*K*4 B, opt),
//                               wigner_d_out (B*C*C*4 B, opt),
//                               summary (48 B, opt)
//   - underwater_pe_f32_encode: tl_out (F*R*nz*4 B),
//                               psi_out (F*nz*8 B, opt), summary (48 B, opt)
//   - ray_trace_f32_encode:     end_state_out (N_rays*32 B),
//                               bounces_out (N_rays*8 B, opt),
//                               traj_out (N_rays*(n_steps+1)*12 B, opt),
//                               summary (48 B, opt)

bm_status bm_gpu_acoustics_kwave_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf p_init,
    bm_acoustics_buf u_init, bm_acoustics_buf c0, bm_acoustics_buf rho0,
    bm_acoustics_buf bon_a, bm_acoustics_buf src_indices,
    bm_acoustics_buf src_signal, bm_acoustics_buf sensor_indices,
    bm_acoustics_buf p_out, bm_acoustics_buf p_max_out,
    bm_acoustics_buf sensor_out, bm_acoustics_buf summary,
    const bm_acoustics_kwave_params *params);

bm_status bm_gpu_acoustics_ultrasound_bf_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf rf_data,
    bm_acoustics_buf elem_x, bm_acoustics_buf elem_z, bm_acoustics_buf grid_x,
    bm_acoustics_buf grid_z, bm_acoustics_buf rf_out, bm_acoustics_buf env_out,
    bm_acoustics_buf bmode_out, bm_acoustics_buf cf_out,
    bm_acoustics_buf summary, const bm_acoustics_ultrasound_bf_params *params);

bm_status bm_gpu_acoustics_room_rir_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf mic_pos,
    bm_acoustics_buf rir_out, bm_acoustics_buf edc_db_out,
    bm_acoustics_buf metrics_out, bm_acoustics_buf summary,
    const bm_acoustics_room_rir_params *params);

bm_status bm_gpu_acoustics_ambisonics_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf src_audio,
    bm_acoustics_buf src_dirs, bm_acoustics_buf euler_zyz,
    bm_acoustics_buf decode_mat, bm_acoustics_buf hoa_out,
    bm_acoustics_buf spk_out, bm_acoustics_buf sh_out,
    bm_acoustics_buf wigner_d_out, bm_acoustics_buf summary,
    const bm_acoustics_ambisonics_params *params);

bm_status bm_gpu_acoustics_underwater_pe_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf freqs,
    bm_acoustics_buf c_profile, bm_acoustics_buf alpha_profile,
    bm_acoustics_buf psi_init, bm_acoustics_buf tl_out,
    bm_acoustics_buf psi_out, bm_acoustics_buf summary,
    const bm_acoustics_underwater_pe_params *params);

bm_status bm_gpu_acoustics_ray_trace_f32_encode(
    bm_gpu_acoustics *ctx, void *cb, bm_acoustics_buf c_tab,
    bm_acoustics_buf ray_init, bm_acoustics_buf end_state_out,
    bm_acoustics_buf bounces_out, bm_acoustics_buf traj_out,
    bm_acoustics_buf summary, const bm_acoustics_ray_trace_params *params);

// Synchronous operations honoring ctx's configured bm_acoustics_mode. Strictly
// reject MTLStorageModePrivate on EVERY active buffer slot under CPU and
// HETERO modes with BM_ERR_ARG; accept private buffers under GPU and AUTO.

bm_status bm_gpu_acoustics_kwave_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf p_init, bm_acoustics_buf u_init,
    bm_acoustics_buf c0, bm_acoustics_buf rho0, bm_acoustics_buf bon_a,
    bm_acoustics_buf src_indices, bm_acoustics_buf src_signal,
    bm_acoustics_buf sensor_indices, bm_acoustics_buf p_out,
    bm_acoustics_buf p_max_out, bm_acoustics_buf sensor_out,
    const bm_acoustics_kwave_params *params, bm_acoustics_info *info);

bm_status bm_gpu_acoustics_ultrasound_bf_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf rf_data, bm_acoustics_buf elem_x,
    bm_acoustics_buf elem_z, bm_acoustics_buf grid_x, bm_acoustics_buf grid_z,
    bm_acoustics_buf rf_out, bm_acoustics_buf env_out,
    bm_acoustics_buf bmode_out, bm_acoustics_buf cf_out,
    const bm_acoustics_ultrasound_bf_params *params, bm_acoustics_info *info);

bm_status bm_gpu_acoustics_room_rir_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf mic_pos, bm_acoustics_buf rir_out,
    bm_acoustics_buf edc_db_out, bm_acoustics_buf metrics_out,
    const bm_acoustics_room_rir_params *params, bm_acoustics_info *info);

bm_status bm_gpu_acoustics_ambisonics_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf src_audio,
    bm_acoustics_buf src_dirs, bm_acoustics_buf euler_zyz,
    bm_acoustics_buf decode_mat, bm_acoustics_buf hoa_out,
    bm_acoustics_buf spk_out, bm_acoustics_buf sh_out,
    bm_acoustics_buf wigner_d_out,
    const bm_acoustics_ambisonics_params *params, bm_acoustics_info *info);

bm_status bm_gpu_acoustics_underwater_pe_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf freqs, bm_acoustics_buf c_profile,
    bm_acoustics_buf alpha_profile, bm_acoustics_buf psi_init,
    bm_acoustics_buf tl_out, bm_acoustics_buf psi_out,
    const bm_acoustics_underwater_pe_params *params, bm_acoustics_info *info);

bm_status bm_gpu_acoustics_ray_trace_f32(
    bm_gpu_acoustics *ctx, bm_acoustics_buf c_tab, bm_acoustics_buf ray_init,
    bm_acoustics_buf end_state_out, bm_acoustics_buf bounces_out,
    bm_acoustics_buf traj_out, const bm_acoustics_ray_trace_params *params,
    bm_acoustics_info *info);

#ifdef __cplusplus
}
#endif

#endif
