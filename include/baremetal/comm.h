// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_COMM_H
#define BAREMETAL_COMM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Wireless Baseband, 5G NR OFDM, MIMO MMSE/QR-SIC,
// Gray-coded QAM Log-MAP, Quasi-Cyclic LDPC, and Polar SC/SCL Channel Coding
// Engine across 10-core normal-mode ARM64 NEON CPU, runtime-compiled Metal GPU
// (MTLMathModeSafe), and unified-memory concurrent GPU + CPU execution (zero
// Apple compute framework dependencies):
//   1. Single-CB Batched 5G NR OFDM Demodulator, Cyclic-Prefix Removal,
//      Unitary Radix-4/2 Stockham FFT (n_fft in {256, 512, 1024, 2048, 4096}),
//      Comb-Pilot LS Channel Estimator, Linear & Windowed Wiener-LMMSE
//      Interpolation, and 1-Tap MMSE Equalization.
//   2. Vectorized High-Order Gray-Coded QAM Mapper & Exact Log-MAP /
//      Max-Log-MAP LLR Demapper across QPSK (2), 16-QAM (4), 64-QAM (6),
//      256-QAM (8), and 1024-QAM (10) via exact separable 1D PAM decomposition.
//   3. Single-CB Batched Multi-User MIMO Complex MMSE (Hermitian Gram +
//      Cholesky + exact unbiased post-MMSE SINR) & Householder QR-SIC Detector
//      for N_rx x N_tx up to 16 x 16.
//   4. Single-CB Batched Quasi-Cyclic Block-Circulant LDPC Normalized / Offset
//      Min-Sum Belief-Propagation Decoder with exact H * c^T == 0 mod 2
//      syndrome early termination.
//   5. Single-CB Batched 5G NR Polar Code Successive-Cancellation & List
//      Decoder (SC / SCL, L in {1, 2, 4, 8}, N in {64, 128, 256, 512, 1024})
//      with frozen-bit masks and optional 3GPP CRC-11 / CRC-24C verification.
//
// Buffer & composable Metal _encode conventions:
//   - Interleaved complex float32 values are stored as consecutive {re, im}
//     float pairs (8 bytes per complex sample).
//   - Packed bit arrays use LSB-first byte ordering: bit i is stored in
//     (bytes[i >> 3] >> (i & 7)) & 1.
//   - All float and uint32_t buffer byte offsets passed to _encode APIs must
//     be 4-byte aligned (off4 = 4u is supported on every float/uint32 slot);
//     uint8_t buffer offsets may be 1-byte aligned.
//   - Every _encode API accepts an optional summary_buf (16 bytes, 4 floats)
//     reporting distinct status codes in summary_out[3]:
//       0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.

#define BM_COMM_MAX_THREADS 16u
#define BM_COMM_SUMMARY_FLOATS 4u
#define BM_COMM_OFDM_MIN_FFT 256u
#define BM_COMM_OFDM_MAX_FFT 4096u
#define BM_COMM_OFDM_WIENER_TAPS 8u
#define BM_COMM_MIMO_MAX_DIM 16u
#define BM_COMM_LDPC_MAX_BG_ROWS 64u
#define BM_COMM_LDPC_MAX_BG_COLS 128u
#define BM_COMM_LDPC_MAX_Z 384u
#define BM_COMM_LDPC_MAX_ITERS 256u
#define BM_COMM_POLAR_MIN_N 64u
#define BM_COMM_POLAR_MAX_N 1024u
#define BM_COMM_POLAR_MAX_L 8u

// Operation flag bits (validated per operation; unknown bits return BM_ERR_ARG).
#define BM_COMM_FLAG_PER_SYMBOL_PILOT (1u << 0)
#define BM_COMM_FLAG_OFDM_RAW_FFT (1u << 1)
#define BM_COMM_FLAG_MIMO_UNBIASED (1u << 2)
#define BM_COMM_FLAG_LDPC_EARLY_EXIT (1u << 3)

// Execution placement for bm_gpu_comm.
typedef enum bm_comm_mode {
    BM_COMM_AUTO = 0,
    BM_COMM_GPU = 1,
    BM_COMM_CPU = 2,
    BM_COMM_HETERO = 3
} bm_comm_mode;

// Subcarrier channel interpolation strategy for OFDM pilot LS estimates.
typedef enum bm_comm_ofdm_interp {
    BM_COMM_INTERP_LINEAR = 0,
    BM_COMM_INTERP_WIENER = 1
} bm_comm_ofdm_interp;

// Soft-output QAM demapping algorithm.
typedef enum bm_comm_qam_mode {
    BM_COMM_QAM_LOG_MAP = 0,
    BM_COMM_QAM_MAX_LOG_MAP = 1
} bm_comm_qam_mode;

// MIMO linear / successive interference cancellation detector variant.
typedef enum bm_comm_mimo_method {
    BM_COMM_MIMO_MMSE = 0,
    BM_COMM_MIMO_QR_SIC = 1
} bm_comm_mimo_method;

// Quasi-cyclic LDPC check-node update variant.
typedef enum bm_comm_ldpc_method {
    BM_COMM_LDPC_NMS = 0,
    BM_COMM_LDPC_OMS = 1
} bm_comm_ldpc_method;

// Polar SC/SCL tree f-node evaluation variant.
typedef enum bm_comm_polar_fmode {
    BM_COMM_POLAR_MINSUM = 0,
    BM_COMM_POLAR_EXACT_F = 1
} bm_comm_polar_fmode;

// Optional 3GPP 5G NR CRC polynomial for Polar SCL list selection.
typedef enum bm_comm_crc_kind {
    BM_COMM_CRC_NONE = 0,
    BM_COMM_CRC_11 = 1,
    BM_COMM_CRC_24C = 2
} bm_comm_crc_kind;

// 1. Batched 5G NR OFDM receiver parameters.
//   rx_time:   [n_symbols, n_antennas, n_fft + cp_len] complex float32
//   pilot_ref: [n_pilots] (or [n_symbols, n_antennas, n_pilots] if
//              BM_COMM_FLAG_PER_SYMBOL_PILOT) complex float32; NULL iff
//              BM_COMM_FLAG_OFDM_RAW_FFT is set.
//   eq_out:    [n_symbols, n_antennas, n_fft] complex float32
//   h_est_out: optional [n_symbols, n_antennas, n_fft] complex float32
//              (must be NULL when BM_COMM_FLAG_OFDM_RAW_FFT is set)
typedef struct bm_comm_ofdm_params {
    uint32_t n_symbols;     // B >= 1
    uint32_t n_antennas;    // A >= 1
    uint32_t n_fft;         // power of 2 in {256, 512, 1024, 2048, 4096}
    uint32_t cp_len;        // 0 .. n_fft - 1
    uint32_t pilot_spacing; // >= 1 and <= n_fft (ignored iff RAW_FFT)
    uint32_t pilot_offset;  // < pilot_spacing and < n_fft (ignored iff RAW_FFT)
    bm_comm_ofdm_interp interp;
    float noise_var;        // finite >= 0.0f (MMSE reg & Wiener SNR)
    float corr_bw;          // Wiener correlation bandwidth in subcarriers;
                            // 0.0f -> 1.5f * pilot_spacing; must be finite >= 0
    uint32_t threads;       // 0 -> all performance cores
    uint32_t flags;         // PER_SYMBOL_PILOT | OFDM_RAW_FFT
} bm_comm_ofdm_params;

// 2. Gray-coded QAM Log-MAP / Max-Log-MAP demapper parameters.
//   rx_syms: [n_syms] complex float32
//   n0_vec:  optional [n_syms] float32 per-symbol noise variance > 0
//            (if NULL, scalar params->noise_var > 0 is used for every symbol)
//   llr_out: [n_syms, bits_per_sym] float32 (positive LLR => bit 0)
typedef struct bm_comm_qam_params {
    uint32_t n_syms;       // >= 1
    uint32_t bits_per_sym; // 2 (QPSK), 4 (16), 6 (64), 8 (256), 10 (1024)
    bm_comm_qam_mode mode;
    float noise_var;       // fallback scalar N0 (> 0 when n0_vec == NULL)
    uint32_t threads;      // 0 -> all performance cores
    uint32_t flags;        // must be 0
} bm_comm_qam_params;

// 3. Batched Multi-User MIMO complex MMSE / QR-SIC detector parameters.
//   H:         [n_sc, n_rx, n_tx] complex float32
//   y:         [n_sc, n_sym, n_rx] complex float32 (n_sym == 0 -> 1)
//   noise_vec: optional [n_sc] float32 per-subcarrier noise variance >= 0
//              (if NULL, scalar params->noise_var >= 0 is used)
//   x_out:     [n_sc, n_sym, n_tx] complex float32
//   sinr_out:  optional [n_sc, n_tx] real float32 post-detection SINR
typedef struct bm_comm_mimo_params {
    uint32_t n_sc;         // number of subcarriers >= 1
    uint32_t n_rx;         // receive antennas in [1, 16], n_rx >= n_tx
    uint32_t n_tx;         // transmit layers in [1, 16]
    uint32_t n_sym;        // OFDM symbols sharing H (0 -> 1)
    bm_comm_mimo_method method;
    uint32_t sic_qam_bits; // QR-SIC hard-slicing order: 0 (soft linear),
                           // or {2, 4, 6, 8, 10}; must be 0 for MMSE
    float noise_var;       // finite >= 0.0f
    uint32_t threads;      // 0 -> all performance cores
    uint32_t flags;        // 0 or BM_COMM_FLAG_MIMO_UNBIASED (MMSE only)
} bm_comm_mimo_params;

// 4a. Immutable quasi-cyclic LDPC base-graph descriptor (built by
// bm_comm_ldpc_graph_build).
//   Codeword length N = n_bg_cols * lifting_z.
//   Parity checks   M = n_bg_rows * lifting_z.
//   Packed bit bytes per codeword = (N + 7) / 8.
typedef struct bm_comm_ldpc_graph {
    uint32_t n_bg_rows;
    uint32_t n_bg_cols;
    uint32_t lifting_z;
    uint32_t n_edges;
    uint32_t max_row_deg;
    uint32_t max_col_deg;
    uint32_t *row_ptr;     // [n_bg_rows + 1]
    uint32_t *row_col;     // [n_edges] variable block col per edge
    uint32_t *row_shift;   // [n_edges] cyclic right shift in [0, Z - 1]
    uint32_t *edge_row;    // [n_edges] owning base row per edge
    uint32_t *edge_rpos;   // [n_edges] position within owning row
    uint32_t *col_ptr;     // [n_bg_cols + 1]
    uint32_t *col_edge;    // [n_edges] edge id in column CSR order
} bm_comm_ldpc_graph;

// 4b. Batched QC-LDPC Min-Sum belief-propagation decoder parameters.
//   llr_in:        [batch, N] float32 channel LLRs (positive => bit 0)
//   llr_out:       optional [batch, N] float32 posterior LLRs
//   bits_out:      optional [batch, (N + 7) / 8] uint8_t packed hard bits
//   iters_out:     optional [batch] uint32_t executed iterations
//   converged_out: optional [batch] uint8_t (1 if H * c^T == 0 mod 2 else 0)
// At least one of llr_out or bits_out must be non-NULL.
typedef struct bm_comm_ldpc_params {
    uint32_t batch;      // >= 1
    uint32_t max_iters;  // 1 .. BM_COMM_LDPC_MAX_ITERS
    bm_comm_ldpc_method method;
    float alpha;         // NMS scale in (0, 2]; 0.0f -> 0.75f
    float beta;          // OMS offset >= 0.0f
    float llr_clip;      // message clip > 0; 0.0f -> 64.0f
    uint32_t threads;    // 0 -> all performance cores
    uint32_t flags;      // 0 or BM_COMM_FLAG_LDPC_EARLY_EXIT
} bm_comm_ldpc_params;

// 5. Batched 5G NR Polar SC / SCL decoder parameters.
//   llr_in:       [batch, n_bits] float32 channel LLRs (positive => bit 0)
//   frozen_mask:  [n_bits] uint8_t (non-zero = frozen to 0, 0 = information/CRC)
//   u_hat_out:    [batch, (n_bits + 7) / 8] uint8_t packed decoded u[0..N-1]
//   pm_out:       optional [batch] float32 winning path metric
//   crc_pass_out: optional [batch] uint8_t (1 if CRC passed or CRC_NONE else 0)
typedef struct bm_comm_polar_params {
    uint32_t batch;       // >= 1
    uint32_t n_bits;      // power of 2 in {64, 128, 256, 512, 1024}
    uint32_t list_size;   // power of 2 in {1, 2, 4, 8}
    bm_comm_polar_fmode f_mode;
    bm_comm_crc_kind crc_kind;
    uint32_t threads;     // 0 -> all performance cores
    uint32_t flags;       // must be 0
} bm_comm_polar_params;

// Optional execution diagnostics returned when info != NULL. Pass NULL inside
// timed loops to stay on shared-event spin-wait without timestamp readback.
typedef struct bm_comm_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t total_iters;
    uint32_t converged_count;
    uint32_t crc_pass_count;
    double gpu_ns;
} bm_comm_info;

// ---------------------------------------------------------------------------
// Pure Helpers, Validators, Encoders, & Graph Builders
// ---------------------------------------------------------------------------

uint32_t bm_comm_ofdm_pilot_count(uint32_t n_fft, uint32_t pilot_spacing,
                                  uint32_t pilot_offset);
float bm_comm_qam_norm_scale(uint32_t bits_per_sym);

bm_status bm_comm_ofdm_params_check(const bm_comm_ofdm_params *params);
bm_status bm_comm_qam_params_check(const bm_comm_qam_params *params);
bm_status bm_comm_mimo_params_check(const bm_comm_mimo_params *params);
bm_status bm_comm_ldpc_params_check(const bm_comm_ldpc_graph *graph,
                                    const bm_comm_ldpc_params *params);
bm_status bm_comm_polar_params_check(const bm_comm_polar_params *params);

// Builds an immutable QC-LDPC graph from base-graph CSR edges. Rejects
// out-of-range dimensions, duplicate column entries in a row, empty rows, or
// shifts >= lifting_z. Leaves *out zero-initialized on failure.
bm_status bm_comm_ldpc_graph_build(uint32_t n_bg_rows, uint32_t n_bg_cols,
                                   uint32_t lifting_z, const uint32_t *row_ptr,
                                   const uint32_t *col_idx,
                                   const uint32_t *shift,
                                   bm_comm_ldpc_graph *out);
void bm_comm_ldpc_graph_free(bm_comm_ldpc_graph *graph);
bm_status bm_comm_ldpc_graph_check(const bm_comm_ldpc_graph *graph);

// Constructs a structured 5G NR-style dual-diagonal QC-LDPC base graph of rate
// (n_bg_cols - n_bg_rows) / n_bg_cols with lifting factor Z (default compact
// rate-1/2 graph has n_bg_rows = 12, n_bg_cols = 24).
bm_status bm_comm_ldpc_make_nr_bg(uint32_t n_bg_rows, uint32_t n_bg_cols,
                                  uint32_t lifting_z, bm_comm_ldpc_graph *out);

// Systematically encodes K = (n_bg_cols - n_bg_rows) * Z packed information
// bits into an N = n_bg_cols * Z packed codeword satisfying H * c^T == 0 mod 2
// for any dual-diagonal graph produced by bm_comm_ldpc_make_nr_bg.
bm_status bm_comm_ldpc_encode_bits(const bm_comm_ldpc_graph *graph,
                                   const uint8_t *info_bits,
                                   uint8_t *codeword_out);

// Evaluates exact parity-check syndrome weight (number of unsatisfied checks
// in [0, M]) for a packed codeword.
bm_status bm_comm_ldpc_syndrome_weight(const bm_comm_ldpc_graph *graph,
                                       const uint8_t *codeword_bits,
                                       uint32_t *weight_out);

// Helper TX OFDM modulator: unitary IFFT + cyclic-prefix prepend.
//   freq_syms: [n_symbols, n_antennas, n_fft] complex float32
//   tx_time:   [n_symbols, n_antennas, n_fft + cp_len] complex float32
bm_status bm_cpu_comm_ofdm_tx_f32(const float *freq_syms, float *tx_time_out,
                                  const bm_comm_ofdm_params *params);

// Gray-coded QAM constellation mapper (average symbol energy E[|s|^2] == 1).
//   bits_in: [n_syms * bits_per_sym] unpacked {0, 1} bytes
//   syms_out: [n_syms] complex float32
bm_status bm_cpu_comm_qam_map_f32(const uint8_t *bits_in, float *syms_out,
                                  uint32_t n_syms, uint32_t bits_per_sym);

// Polar encoder x = u * G_N mod 2 on packed bit arrays (N in {64..1024}).
bm_status bm_comm_polar_encode_bits(const uint8_t *u_packed, uint8_t *x_packed,
                                    uint32_t n_bits);

// Generates a 5G NR reliability-ordered frozen_mask[n_bits] with exactly
// k_total unfrozen positions (0 = unfrozen info+CRC, 1 = frozen 0).
bm_status bm_comm_polar_make_frozen_mask(uint32_t n_bits, uint32_t k_total,
                                         uint8_t *frozen_mask_out);

// Appends / checks 3GPP 5G NR CRC-11 or CRC-24C over unpacked {0, 1} bit arrays.
//   crc_append: reads msg_bits[0..k_msg-1], writes CRC bits to
//               msg_bits[k_msg..k_msg+crc_len-1].
//   crc_check:  returns 1 if remainder over bits[0..k_total-1] == 0 else 0.
bm_status bm_comm_crc_append(uint8_t *bits, uint32_t k_msg,
                             bm_comm_crc_kind kind);
int bm_comm_crc_check(const uint8_t *bits, uint32_t k_total,
                      bm_comm_crc_kind kind);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_comm_ofdm_rx_f32(const float *rx_time, const float *pilot_ref,
                                  float *eq_out, float *h_est_out,
                                  const bm_comm_ofdm_params *params,
                                  bm_comm_info *info);

bm_status bm_cpu_comm_qam_demap_f32(const float *rx_syms, const float *n0_vec,
                                    float *llr_out,
                                    const bm_comm_qam_params *params,
                                    bm_comm_info *info);

bm_status bm_cpu_comm_mimo_detect_f32(const float *H, const float *y,
                                      const float *noise_vec, float *x_out,
                                      float *sinr_out,
                                      const bm_comm_mimo_params *params,
                                      bm_comm_info *info);

bm_status bm_cpu_comm_ldpc_decode_f32(const bm_comm_ldpc_graph *graph,
                                      const float *llr_in, float *llr_out,
                                      uint8_t *bits_out, uint32_t *iters_out,
                                      uint8_t *converged_out,
                                      const bm_comm_ldpc_params *params,
                                      bm_comm_info *info);

bm_status bm_cpu_comm_polar_decode_f32(const float *llr_in,
                                       const uint8_t *frozen_mask,
                                       uint8_t *u_hat_out, float *pm_out,
                                       uint8_t *crc_pass_out,
                                       const bm_comm_polar_params *params,
                                       bm_comm_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Comm Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_comm bm_gpu_comm;
typedef struct bm_gpu_comm_ldpc_graph bm_gpu_comm_ldpc_graph;

bm_status bm_gpu_comm_create(void *device, void *queue, bm_comm_mode mode,
                             bm_gpu_comm **out, char *message,
                             size_t message_size);
void bm_gpu_comm_free(bm_gpu_comm *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_COMM_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f.
bm_status bm_gpu_comm_set_split(bm_gpu_comm *ctx, float gpu_frac);

// Uploads an immutable bm_comm_ldpc_graph into GPU private memory while
// retaining an immutable host copy for CPU/HETERO paths.
bm_status bm_gpu_comm_ldpc_graph_create(bm_gpu_comm *ctx,
                                        const bm_comm_ldpc_graph *host_graph,
                                        bm_gpu_comm_ldpc_graph **out);
void bm_gpu_comm_ldpc_graph_free(bm_gpu_comm_ldpc_graph *graph);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// float/uint32 offsets (off4 = 4u supported everywhere) and 1-byte-aligned
// uint8_t offsets. Pre-allocate ALL scratch and validate ALL bounds, full
// M x M and M x N overlaps, and exact PSO threadgroup limits BEFORE opening
// any compute encoder on cb. Recycle scratch via a per-slot MTLSharedEvent
// pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - ofdm_rx_f32_encode:      eq_out (B * A * n_fft * 8 B),
//                              optional h_est_out (B * A * n_fft * 8 B),
//                              optional summary (16 B)
//   - qam_demap_f32_encode:    llr_out (n_syms * bits_per_sym * 4 B),
//                              optional summary (16 B)
//   - mimo_detect_f32_encode:  x_out (n_sc * n_sym * n_tx * 8 B),
//                              optional sinr_out (n_sc * n_tx * 4 B),
//                              optional summary (16 B)
//   - ldpc_decode_f32_encode:  optional llr_out (B * N * 4 B),
//                              optional bits_out (B * ((N + 7) / 8) B),
//                              optional iters_out (B * 4 B),
//                              optional converged_out (B B),
//                              optional summary (16 B)
//   - polar_decode_f32_encode: u_hat_out (B * ((N + 7) / 8) B),
//                              optional pm_out (B * 4 B),
//                              optional crc_pass_out (B B),
//                              optional summary (16 B)

bm_status bm_gpu_comm_ofdm_rx_f32_encode(
    bm_gpu_comm *ctx, void *cb, void *rx_time_buf, size_t rx_time_off,
    void *pilot_ref_buf, size_t pilot_ref_off, void *eq_out_buf,
    size_t eq_out_off, void *h_est_out_buf, size_t h_est_out_off,
    void *summary_buf, size_t summary_off, const bm_comm_ofdm_params *params);

bm_status bm_gpu_comm_qam_demap_f32_encode(
    bm_gpu_comm *ctx, void *cb, void *rx_syms_buf, size_t rx_syms_off,
    void *n0_vec_buf, size_t n0_vec_off, void *llr_out_buf, size_t llr_out_off,
    void *summary_buf, size_t summary_off, const bm_comm_qam_params *params);

bm_status bm_gpu_comm_mimo_detect_f32_encode(
    bm_gpu_comm *ctx, void *cb, void *H_buf, size_t H_off, void *y_buf,
    size_t y_off, void *noise_vec_buf, size_t noise_vec_off, void *x_out_buf,
    size_t x_out_off, void *sinr_out_buf, size_t sinr_out_off,
    void *summary_buf, size_t summary_off, const bm_comm_mimo_params *params);

bm_status bm_gpu_comm_ldpc_decode_f32_encode(
    bm_gpu_comm *ctx, void *cb, const bm_gpu_comm_ldpc_graph *graph,
    void *llr_in_buf, size_t llr_in_off, void *llr_out_buf, size_t llr_out_off,
    void *bits_out_buf, size_t bits_out_off, void *iters_out_buf,
    size_t iters_out_off, void *converged_out_buf, size_t converged_out_off,
    void *summary_buf, size_t summary_off, const bm_comm_ldpc_params *params);

bm_status bm_gpu_comm_polar_decode_f32_encode(
    bm_gpu_comm *ctx, void *cb, void *llr_in_buf, size_t llr_in_off,
    void *frozen_mask_buf, size_t frozen_mask_off, void *u_hat_out_buf,
    size_t u_hat_out_off, void *pm_out_buf, size_t pm_out_off,
    void *crc_pass_out_buf, size_t crc_pass_out_off, void *summary_buf,
    size_t summary_off, const bm_comm_polar_params *params);

// Synchronous operations honoring ctx's configured bm_comm_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_COMM_CPU and BM_COMM_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_COMM_GPU and BM_COMM_AUTO (including
// minimal 1-item edge shapes). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_comm_ofdm_rx_f32(bm_gpu_comm *ctx, void *rx_time_buf,
                                  void *pilot_ref_buf, void *eq_out_buf,
                                  void *h_est_out_buf,
                                  const bm_comm_ofdm_params *params,
                                  bm_comm_info *info);

bm_status bm_gpu_comm_qam_demap_f32(bm_gpu_comm *ctx, void *rx_syms_buf,
                                    void *n0_vec_buf, void *llr_out_buf,
                                    const bm_comm_qam_params *params,
                                    bm_comm_info *info);

bm_status bm_gpu_comm_mimo_detect_f32(bm_gpu_comm *ctx, void *H_buf,
                                      void *y_buf, void *noise_vec_buf,
                                      void *x_out_buf, void *sinr_out_buf,
                                      const bm_comm_mimo_params *params,
                                      bm_comm_info *info);

bm_status bm_gpu_comm_ldpc_decode_f32(bm_gpu_comm *ctx,
                                      const bm_gpu_comm_ldpc_graph *graph,
                                      void *llr_in_buf, void *llr_out_buf,
                                      void *bits_out_buf, void *iters_out_buf,
                                      void *converged_out_buf,
                                      const bm_comm_ldpc_params *params,
                                      bm_comm_info *info);

bm_status bm_gpu_comm_polar_decode_f32(bm_gpu_comm *ctx, void *llr_in_buf,
                                       void *frozen_mask_buf,
                                       void *u_hat_out_buf, void *pm_out_buf,
                                       void *crc_pass_out_buf,
                                       const bm_comm_polar_params *params,
                                       bm_comm_info *info);

#ifdef __cplusplus
}
#endif

#endif
