// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_BITNET_H
#define BAREMETAL_BITNET_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// BitNet b1.58 ternary ({-1, 0, +1}, 2 bits per weight) matrix multiplication:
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

#ifdef __cplusplus
}
#endif

#endif
