// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GNSS_H
#define BAREMETAL_GNSS_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal GNSS satellite navigation, FFT PRN code-Doppler
// acquisition, multi-channel tracking, broadcast ephemeris, weighted ECEF
// positioning, exact LAMBDA RTK integer ambiguity resolution, and double-
// difference RTK/RAIM integrity engine across 10-core pure normal-mode ARM64
// NEON CPU (src/cpu_gnss.c), 20-core runtime-compiled Metal GPU kernels
// (src/gpu_gnss.m, MTLMathModeSafe), and zero-copy unified-memory concurrent
// GPU + CPU execution, with zero Apple compute framework calls:
//   1. Exact IS-GPS-200N GPS L1 C/A Gold-code PRN generation (PRN 1..32) and
//      batched 2D Doppler-delay Parallel Code-Phase Search (PCPS) circular
//      FFT cross-correlation acquisition with non-coherent integration,
//      sub-chip parabolic peak refinement, and peak-to-second-peak SNR.
//   2. Batched multi-channel Early-Prompt-Late (EPL) carrier/code tracking
//      correlators, normalized EML envelope DLL and Costas atan(Q/I) PLL
//      discriminators, and stateful 2nd-order PI loop filter updates.
//   3. Batched IS-GPS-200N broadcast ephemeris Keplerian orbit propagation,
//      harmonic perturbations, relativistic clock correction, Earth-rotation
//      Sagnac alignment, local ENU elevation/azimuth, and Klobuchar
//      ionospheric + Saastamoinen hydrostatic/wet tropospheric slant delays.
//   4. Batched weighted Gauss-Newton / Huber & Tukey IRLS ECEF pseudorange
//      and Doppler velocity solver with closed-form WGS84 geodetic conversion
//      and exact GDOP/PDOP/HDOP/VDOP/TDOP.
//   5. Batched exact LAMBDA RTK integer ambiguity resolution (reverse LDL^T
//      factorization, unimodular integer Gauss/permutation Z-decorrelation,
//      and exact Schnorr-Euchner sphere decoding for global optimal and
//      second-best integer vectors plus validation ratio d2^2 / d1^2).
//   6. Batched multi-epoch double-difference carrier-phase RTK float/fixed
//      baseline solver (Sherman-Morrison correlated covariance, block Schur
//      complement, optional internal LAMBDA fixing) and Baarda w-test RAIM
//      fault detection with Sturza HPL/VPL protection levels.
//
// Physical & geodetic constants (IS-GPS-200N / WGS84):
//   c          = 299792458.0 m/s
//   mu_E       = 3.986005e14 m^3/s^2
//   omega_E    = 7.2921151467e-5 rad/s
//   F_rel      = -4.442807633e-10 s/m^(1/2)
//   WGS84_a    = 6378137.0 m, f = 1 / 298.257223563
//   L1_freq    = 1575.42e6 Hz, L1_lambda = c / L1_freq = 0.19029367279836487 m
//   CA_chips   = 1023, CA_rate = 1.023e6 chips/s

#define BM_GNSS_MAX_THREADS 16u
#define BM_GNSS_CA_LEN 1023u
#define BM_GNSS_MAX_PRN_ID 32u
#define BM_GNSS_MAX_ACQ_PRNS 256u
#define BM_GNSS_MAX_DOPPLER 512u
#define BM_GNSS_MAX_ACQ_SAMPLES 16384u
#define BM_GNSS_MAX_ACQ_EPOCHS 64u
#define BM_GNSS_MAX_TRACK_CHANS 4096u
#define BM_GNSS_MAX_TRACK_EPOCHS 256u
#define BM_GNSS_MAX_TRACK_SAMPLES 32768u
#define BM_GNSS_TRACK_STATE_STRIDE 6u
#define BM_GNSS_EPHEM_STRIDE 24u
#define BM_GNSS_MAX_EPHEM_SATS 64u
#define BM_GNSS_MAX_PVT_SATS 64u
#define BM_GNSS_MAX_LAMBDA_DIM 32u
#define BM_GNSS_MAX_RTK_SATS 32u
#define BM_GNSS_MAX_RTK_EPOCHS 64u
#define BM_GNSS_SUMMARY_WORDS 8u
#define BM_GNSS_NO_FAULT 0xFFFFFFFFu

// Execution placement for bm_gpu_gnss.
typedef enum bm_gnss_mode {
    BM_GNSS_AUTO = 0,
    BM_GNSS_GPU = 1,
    BM_GNSS_CPU = 2,
    BM_GNSS_HETERO = 3
} bm_gnss_mode;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_gnss_buf {
    void *buf;
    size_t off;
} bm_gnss_buf;

// 1. Batched 2D Doppler-delay FFT PCPS acquisition parameters.
// iq_in layout: [n_epochs * n_samples * 2] interleaved complex float (I, Q).
// corr_grid_out (optional): [n_prn * n_doppler * n_samples] float power grid.
typedef struct bm_gnss_acquire_params {
    uint32_t n_prn;         // S in [1, BM_GNSS_MAX_ACQ_PRNS]
    uint32_t n_doppler;     // D in [1, BM_GNSS_MAX_DOPPLER]
    uint32_t n_samples;     // N in [64, BM_GNSS_MAX_ACQ_SAMPLES]
    uint32_t n_epochs;      // K in [1, BM_GNSS_MAX_ACQ_EPOCHS]
    float fs_hz;            // sampling rate > 0 (Hz)
    float doppler_start_hz; // starting Doppler frequency (Hz)
    float doppler_step_hz;  // Doppler spacing (> 0 if D > 1, >= 0 if D == 1)
    float code_rate_hz;     // chip rate (0.0f -> 1.023e6f, else > 0)
    uint32_t excl_samples;  // peak exclusion half-width (0 -> ceil(fs/code_rate))
    uint32_t threads;       // 0 = auto, <= BM_GNSS_MAX_THREADS
    uint32_t flags;         // must be 0
} bm_gnss_acquire_params;

// Flag for bm_gnss_track_params: iq_in has per-channel layout
// [n_chan * n_epochs * n_samples * 2] instead of shared [n_epochs * n_samples * 2].
#define BM_GNSS_TRACK_FLAG_PER_CHAN_IQ 1u

// 2. Batched multi-channel EPL code/carrier tracking parameters.
// init_state / final_state_out layout: [n_chan * 6] =
//   [code_phase_chips, code_rate_hz, carr_phase_rad, carr_freq_hz,
//    dll_prev_err, pll_prev_err].
// corr_out layout: [n_chan * n_epochs * 6] = [I_E, Q_E, I_P, Q_P, I_L, Q_L].
// disc_out (optional): [n_chan * n_epochs * 2] = [e_dll_chips, e_pll_cycles].
typedef struct bm_gnss_track_params {
    uint32_t n_chan;     // C in [1, BM_GNSS_MAX_TRACK_CHANS]
    uint32_t n_epochs;   // T in [1, BM_GNSS_MAX_TRACK_EPOCHS]
    uint32_t n_samples;  // N in [32, BM_GNSS_MAX_TRACK_SAMPLES]
    float fs_hz;         // sampling rate > 0 (Hz)
    float spacing_chips; // Early-Late spacing (0.0f -> 0.5f, in (0, 1.0])
    float dll_bw_hz;     // DLL loop bandwidth in [0.0f, 100.0f] (0 = open-loop)
    float pll_bw_hz;     // PLL loop bandwidth in [0.0f, 200.0f] (0 = open-loop)
    float damping;       // damping ratio zeta (0.0f -> 0.70710678f, <= 10.0f)
    uint32_t threads;    // 0 = auto, <= BM_GNSS_MAX_THREADS
    uint32_t flags;      // 0 or BM_GNSS_TRACK_FLAG_PER_CHAN_IQ
} bm_gnss_track_params;

// Flag for bm_gnss_ephem_params: ephem has shared constellation layout
// [n_sat * 24] instead of per-batch [batch * n_sat * 24].
#define BM_GNSS_EPHEM_FLAG_SHARED_EPHEM 1u

// 3. Batched broadcast ephemeris, Sagnac, & atmospheric delay parameters.
// ephem record layout (24 floats):
//   [0]=t_oe, [1]=sqrt_a, [2]=e, [3]=m0, [4]=delta_n, [5]=omega,
//   [6]=omega0, [7]=omega_dot, [8]=i0, [9]=idot, [10]=cuc, [11]=cus,
//   [12]=crc, [13]=crs, [14]=cic, [15]=cis, [16]=t_oc, [17]=af0,
//   [18]=af1, [19]=af2, [20]=t_gd, [21..23]=reserved (0).
// t_tx: [batch * n_sat], rx_ecef: [batch * 3].
// klob_alpha / klob_beta (optional): [4] each.
// meteo (optional): [batch * 3] = [P_hPa, T_K, rh].
// sat_ecef_out: [batch * n_sat * 3], sat_clk_out: [batch * n_sat],
// atmos_out: [batch * n_sat * 2] = [iono_m, trop_m],
// el_az_out (optional): [batch * n_sat * 2] = [el_rad, az_rad].
typedef struct bm_gnss_ephem_params {
    uint32_t batch;   // B >= 1
    uint32_t n_sat;   // S in [1, BM_GNSS_MAX_EPHEM_SATS]
    uint32_t threads; // 0 = auto, <= BM_GNSS_MAX_THREADS
    uint32_t flags;   // 0 or BM_GNSS_EPHEM_FLAG_SHARED_EPHEM
} bm_gnss_ephem_params;

// Robust loss function for weighted Gauss-Newton / IRLS PVT positioning.
typedef enum bm_gnss_irls_loss {
    BM_GNSS_LOSS_L2 = 0,    // Standard weighted least squares
    BM_GNSS_LOSS_HUBER = 1, // Huber M-estimator IRLS
    BM_GNSS_LOSS_TUKEY = 2  // Tukey biweight M-estimator IRLS
} bm_gnss_irls_loss;

// 4. Batched weighted Gauss-Newton / IRLS ECEF positioning & DOP parameters.
// sat_ecef: [B * S * 3], pseudorange: [B * S], pr_lo (optional): [B * S],
// weights (optional): [B * S], sat_vel (optional): [B * S * 3],
// range_rate (optional): [B * S], init_ecef (optional): [B * 4].
// pos_out: [B * 4] = [x, y, z, b], delta_out (optional): [B * 4],
// geodetic_out (optional): [B * 3] = [lat_rad, lon_rad, h_m],
// dop_out (optional): [B * 5] = [GDOP, PDOP, HDOP, VDOP, TDOP],
// vel_out (optional): [B * 4] = [vx, vy, vz, b_dot],
// residual_out (optional): [B * S].
typedef struct bm_gnss_pvt_params {
    uint32_t batch;         // B >= 1
    uint32_t n_sat;         // S in [4, BM_GNSS_MAX_PVT_SATS]
    uint32_t max_iters;     // 0 -> 20, <= 100
    bm_gnss_irls_loss loss; // L2, HUBER, or TUKEY
    float huber_k;          // IRLS threshold in meters (0.0f -> 10.0f, > 0)
    float tol;              // step norm tolerance m (0.0f -> 1e-5f, <= 1.0f)
    uint32_t threads;       // 0 = auto, <= BM_GNSS_MAX_THREADS
    uint32_t flags;         // must be 0
} bm_gnss_pvt_params;

// 5. Batched exact LAMBDA RTK integer ambiguity resolution parameters.
// a_float: [B * n], q_a: [B * n * n] symmetric positive-definite covariance.
// a_best_out: [B * n] int32_t, a_second_out (optional): [B * n] int32_t,
// dist_out: [B * 2] float = [d1^2, d2^2], ratio_out (optional): [B] float,
// z_mat_out (optional): [B * n * n] int32_t unimodular Z (det Z = +/- 1),
// cond_out (optional): [B * 2] float = [cond_before, cond_after].
typedef struct bm_gnss_lambda_params {
    uint32_t batch;     // B >= 1
    uint32_t n_amb;     // n in [2, BM_GNSS_MAX_LAMBDA_DIM]
    uint32_t max_nodes; // 0 -> 200000, <= 20000000
    uint32_t threads;   // 0 = auto, <= BM_GNSS_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_gnss_lambda_params;

// Flag for bm_gnss_rtk_params: los_ecef is shared across all epochs per batch
// ([B * S * 3]) instead of per-epoch ([B * E * S * 3]).
#define BM_GNSS_RTK_FLAG_STATIC_LOS 1u

// 6. Batched multi-epoch double-difference RTK baseline & RAIM parameters.
// Reference satellite is index 0; m = n_sat - 1 double-difference channels.
// los_ecef: [B * E * S * 3] (or [B * S * 3] with STATIC_LOS), normalized
//   receiver-to-satellite LOS vectors.
// dd_code: [B * E * m] double-difference pseudorange residuals (m).
// dd_phase: [B * E * m] double-difference carrier-phase residuals (m).
// sat_var (optional): [B * S] single-difference per-satellite variance > 0
//   (NULL -> 1.0f).
// base_ecef (optional): [B * 3] base ECEF coordinates for local ENU HPL/VPL
//   (NULL -> identity frame).
// a_fixed_in (optional): [B * m] int32_t pre-fixed integer ambiguities
//   (NULL -> runs exact internal LAMBDA integer ambiguity resolution).
// b_float_out: [B * 3], b_fixed_out: [B * 3],
// a_float_out (optional): [B * m], a_fixed_out (optional): [B * m] int32_t,
// q_a_out (optional): [B * m * m],
// raim_out: [B * 4] = [chi2_stat, max_w, HPL, VPL],
// fault_idx_out (optional): [B] uint32_t (0..m-1 or BM_GNSS_NO_FAULT),
// w_test_out (optional): [B * m].
typedef struct bm_gnss_rtk_params {
    uint32_t batch;     // B >= 1
    uint32_t n_sat;     // S in [5, BM_GNSS_MAX_RTK_SATS] (m = S - 1 >= 4)
    uint32_t n_epochs;  // E in [1, BM_GNSS_MAX_RTK_EPOCHS]
    float wavelength_m; // carrier wavelength m (0.0f -> 0.19029367f GPS L1)
    float sigma_code;   // code std dev m (0.0f -> 0.30f, > 0)
    float sigma_phase;  // phase std dev m (0.0f -> 0.003f, > 0)
    float chi2_thresh;  // RAIM chi2 alarm threshold (0.0f -> auto, > 0)
    float pbias;        // RAIM non-centrality sqrt(lambda) (0.0f -> 5.33f, > 0)
    uint32_t threads;   // 0 = auto, <= BM_GNSS_MAX_THREADS
    uint32_t flags;     // 0 or BM_GNSS_RTK_FLAG_STATIC_LOS
} bm_gnss_rtk_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback overhead.
typedef struct bm_gnss_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_gnss_info;

// ---------------------------------------------------------------------------
// Exact IS-GPS-200N GPS L1 C/A Gold-Code Helper & Parameter Validators
// ---------------------------------------------------------------------------

// Generates exact 1023-chip GPS L1 C/A Gold code for prn in [1, 32].
// out_bpsk (optional): +1 for logic 0, -1 for logic 1.
// out_bits (optional): raw 0/1 chip bits (IS-GPS-200N Table 3-Ia).
bm_status bm_gnss_ca_code(uint32_t prn, int8_t *out_bpsk, uint8_t *out_bits);

bm_status bm_gnss_acquire_params_check(const bm_gnss_acquire_params *p);
bm_status bm_gnss_track_params_check(const bm_gnss_track_params *p);
bm_status bm_gnss_ephem_params_check(const bm_gnss_ephem_params *p);
bm_status bm_gnss_pvt_params_check(const bm_gnss_pvt_params *p);
bm_status bm_gnss_lambda_params_check(const bm_gnss_lambda_params *p);
bm_status bm_gnss_rtk_params_check(const bm_gnss_rtk_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_gnss_acquire_f32(
    const float *iq_in, const uint32_t *prn_ids, float *corr_grid_out,
    float *peak_code_out, float *peak_doppler_out, float *peak_snr_out,
    float *peak_power_out, const bm_gnss_acquire_params *params,
    bm_gnss_info *info);

bm_status bm_cpu_gnss_track_f32(
    const float *iq_in, const uint32_t *prn_ids, const float *init_state,
    float *corr_out, float *disc_out, float *final_state_out,
    const bm_gnss_track_params *params, bm_gnss_info *info);

bm_status bm_cpu_gnss_ephem_atmos_f32(
    const float *ephem, const float *t_tx, const float *rx_ecef,
    const float *klob_alpha, const float *klob_beta, const float *meteo,
    float *sat_ecef_out, float *sat_clk_out, float *atmos_out, float *el_az_out,
    const bm_gnss_ephem_params *params, bm_gnss_info *info);

bm_status bm_cpu_gnss_pvt_f32(
    const float *sat_ecef, const float *pseudorange, const float *pr_lo,
    const float *weights, const float *sat_vel, const float *range_rate,
    const float *init_ecef, float *pos_out, float *delta_out,
    float *geodetic_out, float *dop_out, float *vel_out, float *residual_out,
    const bm_gnss_pvt_params *params, bm_gnss_info *info);

bm_status bm_cpu_gnss_lambda_f32(
    const float *a_float, const float *q_a, int32_t *a_best_out,
    int32_t *a_second_out, float *dist_out, float *ratio_out,
    int32_t *z_mat_out, float *cond_out, const bm_gnss_lambda_params *params,
    bm_gnss_info *info);

bm_status bm_cpu_gnss_rtk_raim_f32(
    const float *los_ecef, const float *dd_code, const float *dd_phase,
    const float *sat_var, const float *base_ecef, const int32_t *a_fixed_in,
    float *b_float_out, float *b_fixed_out, float *a_float_out,
    int32_t *a_fixed_out, float *q_a_out, float *raim_out,
    uint32_t *fault_idx_out, float *w_test_out,
    const bm_gnss_rtk_params *params, bm_gnss_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) GNSS Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_gnss bm_gpu_gnss;

bm_status bm_gpu_gnss_create(void *device, void *queue, bm_gnss_mode mode,
                             bm_gpu_gnss **out, char *message,
                             size_t message_size);
void bm_gpu_gnss_free(bm_gpu_gnss *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_GNSS_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_gnss_set_split(bm_gpu_gnss *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every slot, guarded against 32-bit offset
// wraparound). Pre-allocate ALL scratch (enforcing UINT32_MAX per-buffer and
// 4 GiB total caps) and validate ALL bounds, device matches, full M x M and
// M x N overlaps, and exact PSO threadgroup / simdgroup limits BEFORE opening
// any compute encoder on cb. Recycle scratch via a per-slot MTLSharedEvent
// pool with zero completion handlers.
//
// Optional summary buffer (BM_GNSS_SUMMARY_WORDS 32-bit words = 32 bytes):
//   words[0..2] (float):    operation metrics (total / RMS / peak)
//   words[3]    (float):    status code: 0.0f = BM_OK,
//                           1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4]    (uint32_t): exact processed item count
//   words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//   words[6]    (uint32_t): max iterations / search nodes used
//   words[7]    (uint32_t): auxiliary count (e.g., detected RAIM faults)

bm_status bm_gpu_gnss_acquire_f32_encode(
    bm_gpu_gnss *ctx, void *cb, bm_gnss_buf iq_in, bm_gnss_buf prn_ids,
    bm_gnss_buf corr_grid_out, bm_gnss_buf peak_code_out,
    bm_gnss_buf peak_doppler_out, bm_gnss_buf peak_snr_out,
    bm_gnss_buf peak_power_out, bm_gnss_buf summary,
    const bm_gnss_acquire_params *params);

bm_status bm_gpu_gnss_track_f32_encode(
    bm_gpu_gnss *ctx, void *cb, bm_gnss_buf iq_in, bm_gnss_buf prn_ids,
    bm_gnss_buf init_state, bm_gnss_buf corr_out, bm_gnss_buf disc_out,
    bm_gnss_buf final_state_out, bm_gnss_buf summary,
    const bm_gnss_track_params *params);

bm_status bm_gpu_gnss_ephem_atmos_f32_encode(
    bm_gpu_gnss *ctx, void *cb, bm_gnss_buf ephem, bm_gnss_buf t_tx,
    bm_gnss_buf rx_ecef, bm_gnss_buf klob_alpha, bm_gnss_buf klob_beta,
    bm_gnss_buf meteo, bm_gnss_buf sat_ecef_out, bm_gnss_buf sat_clk_out,
    bm_gnss_buf atmos_out, bm_gnss_buf el_az_out, bm_gnss_buf summary,
    const bm_gnss_ephem_params *params);

bm_status bm_gpu_gnss_pvt_f32_encode(
    bm_gpu_gnss *ctx, void *cb, bm_gnss_buf sat_ecef, bm_gnss_buf pseudorange,
    bm_gnss_buf pr_lo, bm_gnss_buf weights, bm_gnss_buf sat_vel,
    bm_gnss_buf range_rate, bm_gnss_buf init_ecef, bm_gnss_buf pos_out,
    bm_gnss_buf delta_out, bm_gnss_buf geodetic_out, bm_gnss_buf dop_out,
    bm_gnss_buf vel_out, bm_gnss_buf residual_out, bm_gnss_buf summary,
    const bm_gnss_pvt_params *params);

bm_status bm_gpu_gnss_lambda_f32_encode(
    bm_gpu_gnss *ctx, void *cb, bm_gnss_buf a_float, bm_gnss_buf q_a,
    bm_gnss_buf a_best_out, bm_gnss_buf a_second_out, bm_gnss_buf dist_out,
    bm_gnss_buf ratio_out, bm_gnss_buf z_mat_out, bm_gnss_buf cond_out,
    bm_gnss_buf summary, const bm_gnss_lambda_params *params);

bm_status bm_gpu_gnss_rtk_raim_f32_encode(
    bm_gpu_gnss *ctx, void *cb, bm_gnss_buf los_ecef, bm_gnss_buf dd_code,
    bm_gnss_buf dd_phase, bm_gnss_buf sat_var, bm_gnss_buf base_ecef,
    bm_gnss_buf a_fixed_in, bm_gnss_buf b_float_out, bm_gnss_buf b_fixed_out,
    bm_gnss_buf a_float_out, bm_gnss_buf a_fixed_out, bm_gnss_buf q_a_out,
    bm_gnss_buf raim_out, bm_gnss_buf fault_idx_out, bm_gnss_buf w_test_out,
    bm_gnss_buf summary, const bm_gnss_rtk_params *params);

// Synchronous operations honoring ctx's configured bm_gnss_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_GNSS_CPU and BM_GNSS_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_GNSS_GPU and BM_GNSS_AUTO (routing
// directly to GPU even for 1-item inputs). Safe for concurrent callers sharing
// ctx.

bm_status bm_gpu_gnss_acquire_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf iq_in, bm_gnss_buf prn_ids,
    bm_gnss_buf corr_grid_out, bm_gnss_buf peak_code_out,
    bm_gnss_buf peak_doppler_out, bm_gnss_buf peak_snr_out,
    bm_gnss_buf peak_power_out, const bm_gnss_acquire_params *params,
    bm_gnss_info *info);

bm_status bm_gpu_gnss_track_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf iq_in, bm_gnss_buf prn_ids,
    bm_gnss_buf init_state, bm_gnss_buf corr_out, bm_gnss_buf disc_out,
    bm_gnss_buf final_state_out, const bm_gnss_track_params *params,
    bm_gnss_info *info);

bm_status bm_gpu_gnss_ephem_atmos_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf ephem, bm_gnss_buf t_tx, bm_gnss_buf rx_ecef,
    bm_gnss_buf klob_alpha, bm_gnss_buf klob_beta, bm_gnss_buf meteo,
    bm_gnss_buf sat_ecef_out, bm_gnss_buf sat_clk_out, bm_gnss_buf atmos_out,
    bm_gnss_buf el_az_out, const bm_gnss_ephem_params *params,
    bm_gnss_info *info);

bm_status bm_gpu_gnss_pvt_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf sat_ecef, bm_gnss_buf pseudorange,
    bm_gnss_buf pr_lo, bm_gnss_buf weights, bm_gnss_buf sat_vel,
    bm_gnss_buf range_rate, bm_gnss_buf init_ecef, bm_gnss_buf pos_out,
    bm_gnss_buf delta_out, bm_gnss_buf geodetic_out, bm_gnss_buf dop_out,
    bm_gnss_buf vel_out, bm_gnss_buf residual_out,
    const bm_gnss_pvt_params *params, bm_gnss_info *info);

bm_status bm_gpu_gnss_lambda_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf a_float, bm_gnss_buf q_a,
    bm_gnss_buf a_best_out, bm_gnss_buf a_second_out, bm_gnss_buf dist_out,
    bm_gnss_buf ratio_out, bm_gnss_buf z_mat_out, bm_gnss_buf cond_out,
    const bm_gnss_lambda_params *params, bm_gnss_info *info);

bm_status bm_gpu_gnss_rtk_raim_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf los_ecef, bm_gnss_buf dd_code,
    bm_gnss_buf dd_phase, bm_gnss_buf sat_var, bm_gnss_buf base_ecef,
    bm_gnss_buf a_fixed_in, bm_gnss_buf b_float_out, bm_gnss_buf b_fixed_out,
    bm_gnss_buf a_float_out, bm_gnss_buf a_fixed_out, bm_gnss_buf q_a_out,
    bm_gnss_buf raim_out, bm_gnss_buf fault_idx_out, bm_gnss_buf w_test_out,
    const bm_gnss_rtk_params *params, bm_gnss_info *info);

#ifdef __cplusplus
}
#endif

#endif
