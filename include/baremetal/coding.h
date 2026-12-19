// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CODING_H
#define BAREMETAL_CODING_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Galois-field erasure and error correction across the 10-core NEON CPU,
// runtime-compiled Metal GPU, and both at once on unified memory:
//
//   1. rs_encode_u8: systematic Cauchy Reed-Solomon over GF(2^8)
//      (x^8 + x^4 + x^3 + x^2 + 1, 0x11D, generator 0x02). Parity row i is
//      sum_j C[i][j] * data_j with C[i][j] = 1 / (x_i ^ y_j), y_j = j and
//      x_i = k + i, so every square submatrix of [I; C] is nonsingular.
//
//   2. rs_reconstruct_u8: rebuilds any n_erased <= m shards of a (k + m)
//      stripe from the first k surviving shards (ascending index) by inverting
//      their k x k generator rows with Gauss-Jordan elimination.
//
//   3. fft_rs_encode_u16 / fft_rs_reconstruct_u16: O(n log n) additive-FFT
//      Reed-Solomon over GF(2^16) (x^16 + x^12 + x^3 + x + 1, 0x1100B) in
//      Cantor-basis coordinates. With m_pow = NextPow2(m) and
//      n = NextPow2(m_pow + k) <= 65536, symbol position p is the field
//      element with Cantor coordinates p; parity j sits at position j, data i
//      at position m_pow + i, and the codeword is the unique polynomial of
//      degree < n - m_pow that matches the data and is zero at positions
//      [m_pow + k, n). Recovery evaluates the erasure locator with a
//      Walsh-Hadamard transform, multiplies, runs an IFFT, a formal
//      derivative and an FFT, and divides by the locator derivative.
//      Symbols are little-endian uint16 inside each shard.
//
//   4. rs_decode_errors_u8: batched narrow-sense RS(n, k) bounded-distance
//      decoding over GF(2^8) 0x11D with roots alpha^1 .. alpha^(n - k):
//      syndromes, erasure locator, Berlekamp-Massey, Chien search, Forney,
//      and a syndrome re-check of the found error pattern. Byte i of a
//      codeword is the coefficient of x^(n - 1 - i); the first k bytes are the
//      message (bm_coding_rs_codeword_u8). Corrects 2 t + s <= n - k for t
//      errors and s erasures.
//
//   5. rlnc_solve_u8: batched dense GF(2^8) linear systems A_b X_b = Y_b with
//      k x k coefficients and k x len payloads (random linear network coding
//      generations): Gauss-Jordan inverse with first-nonzero pivots, then
//      X_b = A_b^-1 Y_b. Reports each block's rank; rank-deficient blocks are
//      written as zeros.
//
//   6. BM_CODING_HETERO splits stripe bytes (1-3) or batch items (4, 5)
//      between the GPU and the CPU on 128-byte cache-line-disjoint
//      boundaries: the split offset and the row stride both have to be
//      multiples of 128 bytes, otherwise the call runs whole on one device.
//      The fraction is calibrated from GPU timestamps and CPU wall time and
//      recalibrated every 64 calls. A fraction below 0.1, or a split whose
//      measured wall time does not beat the CPU alone, runs the call on the
//      CPU; while the CPU keeps winning, the interval between GPU re-probes
//      doubles up to 4096 calls.
//
// Layouts: shard j of a stripe occupies bytes [j * len, (j + 1) * len) of
// its buffer. Reconstruction takes the whole (k + m)-shard stripe (data
// shards 0..k-1, then parity shards 0..m-1); erased slots are ignored and
// may hold anything. It writes the erased shards to out in the listed order.
//
// Status priority, first match wins: BM_ERR_ARG (NULL handle or pointer,
// command buffer of another device), BM_ERR_RANGE (params, shape, length,
// byte counts past 64 bits, or more than m erased shards), BM_ERR_ARG
// (MTLStorageModePrivate buffer under BM_CODING_CPU or BM_CODING_HETERO,
// buffer too small, misaligned offset, overlapping input and output),
// BM_ERR_RANGE (erased index >= k + m or repeated). Data-dependent outcomes
// (uncorrectable codewords, singular blocks) are reported per item and are
// not errors when the per-item output is requested.

#define BM_CODING_MAX_THREADS 16u
#define BM_CODING_RS_MAX_SHARDS 255u
#define BM_CODING_FFT_MAX_POINTS 65536u
#define BM_CODING_DECODE_MAX_N 255u
#define BM_CODING_RLNC_MAX_K 64u

typedef enum bm_coding_mode {
    BM_CODING_AUTO = 0,
    BM_CODING_GPU = 1,
    BM_CODING_CPU = 2,
    BM_CODING_HETERO = 3
} bm_coding_mode;

// NULL selects defaults. threads == 0 uses every performance core; values
// above BM_CODING_MAX_THREADS return BM_ERR_RANGE. flags must be 0.
typedef struct bm_coding_params {
    uint32_t threads;
    uint32_t flags;
} bm_coding_params;

// Filled by synchronous bm_gpu_coding_* calls when info != NULL. Asking for
// it makes the call wait for GPU timestamps; pass NULL in timed loops.
// gpu_items and cpu_items count stripe bytes per shard (operations 1-3) or
// batch items (operations 4 and 5) run on each device.
typedef struct bm_coding_info {
    double gpu_ns;
    uint64_t bytes_in;
    uint64_t bytes_out;
    uint64_t gpu_items;
    uint64_t cpu_items;
} bm_coding_info;

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

bm_status bm_coding_params_check(const bm_coding_params *params);

// GF(2^8) 0x11D arithmetic. bm_coding_gf8_inv(0) returns 0.
uint8_t bm_coding_gf8_mul(uint8_t a, uint8_t b);
uint8_t bm_coding_gf8_inv(uint8_t a);

// Gauss-Jordan inverse of the n x n row-major matrix a (1 <= n <= 255).
// Writes the rank to rank_out when it is not NULL; a singular matrix returns
// BM_ERR_RANGE and leaves inv zeroed.
bm_status bm_coding_gf8_invert(uint32_t n, const uint8_t *a, uint8_t *inv,
                               uint32_t *rank_out);

// The m x k Cauchy parity matrix C of rs_encode_u8, row-major.
bm_status bm_coding_rs_matrix_u8(uint32_t k, uint32_t m, uint8_t *out);

// GF(2^16) 0x1100B. poly_mul works in the polynomial basis; the Cantor basis
// b_0 = 1, b_i^2 + b_i = b_(i-1) is returned in that basis. to_poly and
// from_poly convert between Cantor coordinates and the polynomial basis, and
// bm_coding_gf16_mul multiplies two elements given in Cantor coordinates.
uint16_t bm_coding_gf16_poly_mul(uint16_t a, uint16_t b);
void bm_coding_gf16_cantor_basis(uint16_t basis[16]);
uint16_t bm_coding_gf16_to_poly(uint16_t cantor);
uint16_t bm_coding_gf16_from_poly(uint16_t poly);
uint16_t bm_coding_gf16_mul(uint16_t a, uint16_t b);

// m_pow and n of the additive-FFT code for k data and m parity shards.
// Returns BM_ERR_RANGE when k or m is 0 or n would exceed 65536.
bm_status bm_coding_fft_rs_layout(uint32_t k, uint32_t m, uint32_t *m_pow,
                                  uint32_t *n_points);

// In-place additive FFT (inverse == 0: novel-basis coefficients to values at
// positions pos_base .. pos_base + n - 1) or IFFT (inverse != 0) of n
// Cantor-coordinate symbols. n is a power of two in [1, 65536] and pos_base a
// multiple of n with pos_base + n <= 65536.
bm_status bm_coding_gf16_fft(uint16_t *data, uint32_t n, uint32_t pos_base,
                             int inverse);

// Systematic narrow-sense RS(n, k) codeword: the k message bytes followed by
// the n - k remainder bytes of msg(x) x^(n-k) mod prod_{j=1}^{n-k}
// (x - alpha^j). 1 <= k < n <= 255.
bm_status bm_coding_rs_codeword_u8(uint32_t n, uint32_t k, const uint8_t *msg,
                                   uint8_t *codeword);

// ---------------------------------------------------------------------------
// CPU (10-core NEON)
// ---------------------------------------------------------------------------

// 1 <= k, 1 <= m, k + m <= 255. data is k * len bytes, parity m * len.
bm_status bm_cpu_coding_rs_encode_u8(uint32_t k, uint32_t m, uint64_t len,
                                     const uint8_t *data, uint8_t *parity,
                                     const bm_coding_params *params);

// shards is (k + m) * len bytes, out n_erased * len.
bm_status bm_cpu_coding_rs_reconstruct_u8(uint32_t k, uint32_t m, uint64_t len,
                                          const uint8_t *shards,
                                          const uint32_t *erased,
                                          uint32_t n_erased, uint8_t *out,
                                          const bm_coding_params *params);

// len is even. data is k * len bytes, parity m * len.
bm_status bm_cpu_coding_fft_rs_encode_u16(uint32_t k, uint32_t m, uint64_t len,
                                          const uint8_t *data, uint8_t *parity,
                                          const bm_coding_params *params);

bm_status bm_cpu_coding_fft_rs_reconstruct_u16(
    uint32_t k, uint32_t m, uint64_t len, const uint8_t *shards,
    const uint32_t *erased, uint32_t n_erased, uint8_t *out,
    const bm_coding_params *params);

// batch codewords of n bytes (1 <= k < n <= 255), in place when out == in.
// erasure_mask is NULL or batch * n bytes (nonzero = erased). corrected[b]
// is the number of bytes changed in codeword b, or -1 when it is
// uncorrectable, in which case out holds the input unchanged. When corrected
// is NULL an uncorrectable codeword makes the call return BM_ERR_RANGE.
bm_status bm_cpu_coding_rs_decode_errors_u8(uint32_t n, uint32_t k,
                                            uint64_t batch, const uint8_t *in,
                                            const uint8_t *erasure_mask,
                                            uint8_t *out, int32_t *corrected,
                                            const bm_coding_params *params);

// 1 <= k <= 64. coef is batch * k * k bytes (row-major A_b), payload and
// out batch * k * len. rank_out[b] receives the rank of A_b; when rank_out
// is NULL a rank-deficient block makes the call return BM_ERR_RANGE.
bm_status bm_cpu_coding_rlnc_solve_u8(uint32_t k, uint64_t len, uint64_t batch,
                                      const uint8_t *coef,
                                      const uint8_t *payload, uint8_t *out,
                                      uint32_t *rank_out,
                                      const bm_coding_params *params);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine engine (void * takes bridged id<MTLDevice>,
// id<MTLCommandQueue>, id<MTLCommandBuffer> and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_coding bm_gpu_coding;

// device and queue may be NULL; when both are given queue.device must be
// device. Shaders compile at runtime into a per-device cache.
bm_status bm_gpu_coding_create(void *device, void *queue, bm_coding_mode mode,
                               bm_gpu_coding **out, char *message,
                               size_t message_size);

void bm_gpu_coding_free(bm_gpu_coding *ctx);

// 0 < gpu_frac < 1 fixes the HETERO GPU share; gpu_frac == 0 restores
// adaptive calibration. Anything else returns BM_ERR_ARG.
bm_status bm_gpu_coding_set_split(bm_gpu_coding *ctx, float gpu_frac);

// Single-command-buffer encoders. They never wait: temporary state comes from
// a per-slot pool whose slots are released by an MTLSharedEvent the command
// buffer signals. Private and shared buffers are both accepted; every byte
// offset must be a multiple of 4. Outputs written:
//   rs_encode_u8:            m * len bytes at parity_off
//   rs_reconstruct_u8:       n_erased * len bytes at out_off
//   fft_rs_encode_u16:       m * len bytes at parity_off
//   fft_rs_reconstruct_u16:  n_erased * len bytes at out_off
//   rs_decode_errors_u8:     batch * n bytes at out_off, batch * 4 bytes
//                            (int32) at corrected_off
//   rlnc_solve_u8:           batch * k * len bytes at out_off, batch * 4
//                            bytes (uint32 rank) at rank_off

bm_status bm_gpu_coding_rs_encode_u8_encode(bm_gpu_coding *ctx, void *cb,
                                            uint32_t k, uint32_t m,
                                            uint64_t len, void *data_buf,
                                            size_t data_off, void *parity_buf,
                                            size_t parity_off);

bm_status bm_gpu_coding_rs_reconstruct_u8_encode(
    bm_gpu_coding *ctx, void *cb, uint32_t k, uint32_t m, uint64_t len,
    void *shards_buf, size_t shards_off, const uint32_t *erased,
    uint32_t n_erased, void *out_buf, size_t out_off);

bm_status bm_gpu_coding_fft_rs_encode_u16_encode(
    bm_gpu_coding *ctx, void *cb, uint32_t k, uint32_t m, uint64_t len,
    void *data_buf, size_t data_off, void *parity_buf, size_t parity_off);

bm_status bm_gpu_coding_fft_rs_reconstruct_u16_encode(
    bm_gpu_coding *ctx, void *cb, uint32_t k, uint32_t m, uint64_t len,
    void *shards_buf, size_t shards_off, const uint32_t *erased,
    uint32_t n_erased, void *out_buf, size_t out_off);

// mask_buf may be nil; corrected_buf may not. in_buf == out_buf with
// in_off == out_off decodes in place.
bm_status bm_gpu_coding_rs_decode_errors_u8_encode(
    bm_gpu_coding *ctx, void *cb, uint32_t n, uint32_t k, uint64_t batch,
    void *in_buf, size_t in_off, void *mask_buf, size_t mask_off,
    void *out_buf, size_t out_off, void *corrected_buf, size_t corrected_off);

// rank_buf may not be nil.
bm_status bm_gpu_coding_rlnc_solve_u8_encode(
    bm_gpu_coding *ctx, void *cb, uint32_t k, uint64_t len, uint64_t batch,
    void *coef_buf, size_t coef_off, void *payload_buf, size_t payload_off,
    void *out_buf, size_t out_off, void *rank_buf, size_t rank_off);

// Synchronous calls in the context's mode. Buffers start at offset 0.
// BM_CODING_CPU and BM_CODING_HETERO reject MTLStorageModePrivate buffers
// with BM_ERR_ARG; BM_CODING_GPU and BM_CODING_AUTO run them on the GPU.
// Contexts are safe to share between threads.

bm_status bm_gpu_coding_rs_encode_u8(bm_gpu_coding *ctx, uint32_t k,
                                     uint32_t m, uint64_t len, void *data_buf,
                                     void *parity_buf,
                                     const bm_coding_params *params,
                                     bm_coding_info *info);

bm_status bm_gpu_coding_rs_reconstruct_u8(
    bm_gpu_coding *ctx, uint32_t k, uint32_t m, uint64_t len, void *shards_buf,
    const uint32_t *erased, uint32_t n_erased, void *out_buf,
    const bm_coding_params *params, bm_coding_info *info);

bm_status bm_gpu_coding_fft_rs_encode_u16(bm_gpu_coding *ctx, uint32_t k,
                                          uint32_t m, uint64_t len,
                                          void *data_buf, void *parity_buf,
                                          const bm_coding_params *params,
                                          bm_coding_info *info);

bm_status bm_gpu_coding_fft_rs_reconstruct_u16(
    bm_gpu_coding *ctx, uint32_t k, uint32_t m, uint64_t len, void *shards_buf,
    const uint32_t *erased, uint32_t n_erased, void *out_buf,
    const bm_coding_params *params, bm_coding_info *info);

// corrected is a host array of batch entries or NULL, as in the CPU call.
bm_status bm_gpu_coding_rs_decode_errors_u8(
    bm_gpu_coding *ctx, uint32_t n, uint32_t k, uint64_t batch, void *in_buf,
    void *mask_buf, void *out_buf, int32_t *corrected,
    const bm_coding_params *params, bm_coding_info *info);

// rank_out is a host array of batch entries or NULL, as in the CPU call.
bm_status bm_gpu_coding_rlnc_solve_u8(bm_gpu_coding *ctx, uint32_t k,
                                      uint64_t len, uint64_t batch,
                                      void *coef_buf, void *payload_buf,
                                      void *out_buf, uint32_t *rank_out,
                                      const bm_coding_params *params,
                                      bm_coding_info *info);

#ifdef __cplusplus
}
#endif

#endif
