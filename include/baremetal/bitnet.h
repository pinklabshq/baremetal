// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_BITNET_H
#define BAREMETAL_BITNET_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// BitNet b1.58 ternary ({-1, 0, +1}, 2 bits per weight) matrix multiplication
// across CPU SME2 + NEON, Metal GPU, and whole-machine (GPU + CPU SME2):
//   C[m, n] = A[m, k] * W[n, k]^T
//
// Weight format (row-major N x k_words bit-planes, k_words = (k + 31) / 32):
// - w_pos[j * ldw + w]: bit (p & 31) is 1 iff W[j, p] == +1.
// - w_neg[j * ldw + w]: bit (p & 31) is 1 iff W[j, p] == -1.
// - Invariant: (w_pos & w_neg) == 0 on all active bits p < k. Unused high bits
//   (p >= k) in word k_words - 1 are zeroed by bm_bitnet_pack_ternary and
//   defensively masked inside every kernel so dirty caller tail bits cannot
//   affect results.
// - w_sum[n] (optional int32_t for W1.58A4): S_W(j) = popcount(w_pos[j]) -
//   popcount(w_neg[j]). Computed automatically when NULL.
//
// Scaled float32 output semantics:
//   C_f32[i, j] = (float)C_i32[i, j] * ((row_scales ? row_scales[i] : 1.0f) * w_scale)
// Accumulation is bit-for-bit exact int32 across all k before optional scaling.

#define BM_BITNET_MAX_THREADS 16u
#define BM_BITNET_HETERO_AUTO UINT32_MAX

typedef enum bm_bitnet_act_mode {
    // Signed 8-bit activations in [-128, +127].
    BM_BITNET_A8 = 0,
    // Signed 4-bit activations in [-8, +7] stored in int8_t.
    BM_BITNET_A4 = 1,
} bm_bitnet_act_mode;

typedef struct bm_bitnet_hetero_call {
    uint32_t gpu_rows;
    uint32_t cpu_rows;
    uint64_t gpu_ns;
    uint64_t cpu_ns;
    uint64_t wall_ns;
} bm_bitnet_hetero_call;

// Number of uint32_t bit-plane words per row for inner dimension k.
size_t bm_bitnet_k_words(uint32_t k);

// Packs row-major [n, k] int8 ternary weights (stride ldw_i8 >= k) into
// (w_pos, w_neg) bit-planes (stride ldw_words >= bm_bitnet_k_words(k)) and
// optionally writes per-row ternary sums into w_sum[n].
// Validates every active entry is in {-1, 0, +1}; returns BM_ERR_ARG leaving
// outputs untouched on invalid entries or bad strides.
bm_status bm_bitnet_pack_ternary(uint32_t n, uint32_t k, const int8_t *w_i8,
                                 uint32_t ldw_i8, uint32_t *w_pos,
                                 uint32_t *w_neg, uint32_t ldw_words,
                                 int32_t *w_sum);

// Unpacks (w_pos, w_neg) bit-planes into row-major [n, k] int8 ternary weights.
// Defensively masks unused tail bits past k and returns BM_ERR_ARG if any
// active bit position sets both w_pos and w_neg.
bm_status bm_bitnet_unpack_ternary(uint32_t n, uint32_t k,
                                   const uint32_t *w_pos, const uint32_t *w_neg,
                                   uint32_t ldw_words, int8_t *w_i8,
                                   uint32_t ldw_i8);

// Bit-slices signed 4-bit activations a_i8[m, k] (values in [-8, +7], stride
// lda >= k) into 4 contiguous bit-planes [4][m][lda_words] where plane b in
// {0, 1, 2, 3} holds bit b of two's-complement a_i8 (bit 3 is sign -8).
// Validates every entry is in [-8, +7]; returns BM_ERR_ARG leaving a_planes
// untouched otherwise.
bm_status bm_bitnet_pack_a4_planes(uint32_t m, uint32_t k, const int8_t *a_i8,
                                   uint32_t lda, uint32_t *a_planes,
                                   uint32_t lda_words);

// ---------------------------------------------------------------------------
// CPU SME2 + NEON engines (threads == 0 selects bm_sme_bitnet_default_threads)
// ---------------------------------------------------------------------------

uint32_t bm_sme_bitnet_default_threads(uint32_t m, uint32_t n, uint32_t k);

// Exact int32 W1.58A8 GEMM/GEMV: int8 a[m, k] (stride lda) * ternary W[n, k]^T.
bm_status bm_sme_bitnet_w158a8_i32(uint32_t m, uint32_t n, uint32_t k,
                                   const int8_t *a, uint32_t lda,
                                   const uint32_t *w_pos, const uint32_t *w_neg,
                                   uint32_t ldw, int32_t *c, uint32_t ldc,
                                   uint32_t threads);

// Scaled float32 W1.58A8 GEMM/GEMV. When row_scales is NULL, treats each row
// scale as 1.0f.
bm_status bm_sme_bitnet_w158a8_f32(uint32_t m, uint32_t n, uint32_t k,
                                   const int8_t *a, uint32_t lda,
                                   const uint32_t *w_pos, const uint32_t *w_neg,
                                   uint32_t ldw, const float *row_scales,
                                   float w_scale, float *c, uint32_t ldc,
                                   uint32_t threads);

// Exact int32 W1.58A4 GEMM/GEMV via 4-tile-in-ZA SME2 BMOPA/BMOPS (and fused
// NEON popcount for decode). Entries of a must lie in [-8, +7]. w_sum may be
// NULL (computed automatically) or precomputed S_W[n].
bm_status bm_sme_bitnet_w158a4_i32(uint32_t m, uint32_t n, uint32_t k,
                                   const int8_t *a, uint32_t lda,
                                   const uint32_t *w_pos, const uint32_t *w_neg,
                                   uint32_t ldw, const int32_t *w_sum,
                                   int32_t *c, uint32_t ldc, uint32_t threads);

// Scaled float32 W1.58A4 GEMM/GEMV. When row_scales is NULL, treats each row
// scale as 1.0f.
bm_status bm_sme_bitnet_w158a4_f32(uint32_t m, uint32_t n, uint32_t k,
                                   const int8_t *a, uint32_t lda,
                                   const uint32_t *w_pos, const uint32_t *w_neg,
                                   uint32_t ldw, const int32_t *w_sum,
                                   const float *row_scales, float w_scale,
                                   float *c, uint32_t ldc, uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU engine (C11-compatible opaque handles; void * accepts bridged
// id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_bitnet bm_gpu_bitnet;

bm_status bm_gpu_bitnet_create(void *device, void *queue, bm_gpu_bitnet **out,
                               char *message, size_t message_size);

void bm_gpu_bitnet_free(bm_gpu_bitnet *eng);

// Pre-compiles and caches Metal pipelines for (m, n, k, output_f32) so timed
// dispatches perform zero shader compilation or allocation.
bm_status bm_gpu_bitnet_prepare(bm_gpu_bitnet *eng, uint32_t m, uint32_t n,
                                uint32_t k, int output_f32, char *message,
                                size_t message_size);

// Encodes C[m, n] = A[m, k] * W[n, k]^T onto command_buffer without committing
// or waiting. Tightly packed layouts (lda = k, ldw = k_words, ldc = n) with
// caller-supplied byte offsets. Supports both W1.58A8 and W1.58A4 activations,
// arbitrary k (exact chunk-flush for k > 131072), and exact int32 (output_f32
// == 0) or scaled float32 (output_f32 != 0) output.
bm_status bm_gpu_bitnet_encode(bm_gpu_bitnet *eng, void *command_buffer,
                               uint32_t m, uint32_t n, uint32_t k, void *a_buf,
                               size_t a_off, void *w_pos_buf, size_t w_pos_off,
                               void *w_neg_buf, size_t w_neg_off,
                               void *row_scales_buf, size_t row_scales_off,
                               float w_scale, void *c_buf, size_t c_off,
                               int output_f32);

// Encodes, commits, and waits for one GPU BitNet matmul. When gpu_ns_out is
// non-NULL, stores the command buffer's GPU execution duration in nanoseconds.
bm_status bm_gpu_bitnet_run(bm_gpu_bitnet *eng, uint32_t m, uint32_t n,
                            uint32_t k, void *a_buf, size_t a_off,
                            void *w_pos_buf, size_t w_pos_off, void *w_neg_buf,
                            size_t w_neg_off, void *row_scales_buf,
                            size_t row_scales_off, float w_scale, void *c_buf,
                            size_t c_off, int output_f32, double *gpu_ns_out);

// ---------------------------------------------------------------------------
// Whole-Machine Hetero Engine (Metal GPU + CPU SME2 simultaneously)
// ---------------------------------------------------------------------------

typedef struct bm_bitnet_hetero bm_bitnet_hetero;

bm_status bm_bitnet_hetero_create(void *device, void *queue,
                                  bm_bitnet_hetero **out, char *message,
                                  size_t message_size);

void bm_bitnet_hetero_free(bm_bitnet_hetero *h);

bm_status bm_bitnet_hetero_prepare(bm_bitnet_hetero *h, uint32_t m, uint32_t n,
                                   uint32_t k, bm_bitnet_act_mode act_mode,
                                   int output_f32, char *message,
                                   size_t message_size);

// Returns the gpu_rows split used on the most recent call (or configured).
uint32_t bm_bitnet_hetero_last_split(const bm_bitnet_hetero *h);

// Sets an explicit gpu_rows override, or BM_BITNET_HETERO_AUTO to re-enable
// adaptive split balancing.
void bm_bitnet_hetero_set_split(bm_bitnet_hetero *h, uint32_t gpu_rows);

// Runs C = A * W^T across Metal GPU (rows [0, m_gpu)) and CPU SME2/NEON (rows
// [m_gpu, m)) simultaneously over unified MTLStorageModeShared buffers.
// Rejects MTLStorageModePrivate buffers on every operand (a, w_pos, w_neg,
// row_scales if non-NULL, c) and every split (including CPU-only m_gpu == 0)
// with BM_ERR_ARG.
bm_status bm_bitnet_hetero_run(bm_bitnet_hetero *h, uint32_t m, uint32_t n,
                               uint32_t k, bm_bitnet_act_mode act_mode,
                               void *a_buf, size_t a_off, void *w_pos_buf,
                               size_t w_pos_off, void *w_neg_buf,
                               size_t w_neg_off, const int32_t *w_sum,
                               void *row_scales_buf, size_t row_scales_off,
                               float w_scale, void *c_buf, size_t c_off,
                               int output_f32, bm_bitnet_hetero_call *call_out);

#ifdef __cplusplus
}
#endif

#endif
