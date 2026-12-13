// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SME_H
#define BAREMETAL_SME_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// float32 routines that run in streaming mode on the Scalable Matrix
// Extension: the 512-bit streaming vectors, the ZA array and the FMOPA outer
// product. Each call enters streaming mode on entry and leaves it on return,
// so the caller's own code never runs streaming SVE. The loops are written for
// a 512-bit streaming vector, as on the M4 family. Every routine needs FEAT_SME2
// at that length; on another CPU a call faults or computes nonsense, so check
// bm_sme_present first.

// 1 when this CPU reports FEAT_SME2 and a 64-byte streaming vector
// (hw.optional.arm.FEAT_SME2, hw.optional.arm.sme_max_svl_b), else 0.
int bm_sme_present(void);

// The streaming vector length in bytes, read in streaming mode. Only valid
// when bm_sme_present() is 1.
uint32_t bm_sme_vector_bytes(void);

// c[i] = a[i] + b[i] for i below n, on the calling thread. Every element is
// the one rounding of the sum. c may alias a or b exactly; no other overlap.
void bm_sme_vadd(const float *a, const float *b, float *c, size_t n);

// y[i] = a * x[i] + y[i] for i below n, on the calling thread, fused: each
// element is fmaf(a, x[i], y[i]), with one exception in the sign of a zero.
// Where y[i] is -0 and a * x[i] is -0, fmaf gives -0 and this gives +0 for
// every element in a whole block of 128 (all but the last n % 128). x and y
// must not overlap.
void bm_sme_saxpy(size_t n, float a, const float *x, float *y);

// The sum of x[i] * y[i] for i below n, on the calling thread, accumulated in
// float32 with fused multiply-adds into 32 rows of the ZA array and added up
// in a fixed order, so the result stays inside n * u * sum |x y| and is the
// same on every call.
float bm_sme_sdot(const float *x, const float *y, size_t n);

// The most threads bm_sme_sgemm splits a call across, the caller included.
#define BM_SME_MAX_THREADS 16

// C = A * B for row-major float32 matrices, A m by k, B k by n and C m by n,
// each densely packed (leading dimension k, n and n), for any shape. The
// product accumulates in ZA tiles with FMOPA, one rounding per product and
// sum, so every entry stays inside the worst-case bound for k terms.
// threads is how many threads share the call, the caller included, from 1 to
// BM_SME_MAX_THREADS; 0 picks bm_sme_sgemm_default_threads for the shape.
// Helper threads are kept between calls. C must not overlap A or B. An m or n
// of 0 writes nothing, and a k of 0 sets C to zeros.
// Returns BM_OK; BM_ERR_ARG for a null matrix the shape reads or writes;
// BM_ERR_RANGE for a thread count past BM_SME_MAX_THREADS or matrix bytes that
// overflow a size_t; BM_ERR_UNSUPPORTED without FEAT_SME2; or BM_ERR_MEMORY
// when the packed copy of A cannot be allocated. Every error leaves C
// untouched.
bm_status bm_sme_sgemm(size_t m, size_t n, size_t k, const float *a,
                       const float *b, float *c, uint32_t threads);

// The thread count bm_sme_sgemm uses for a shape when it is passed 0.
uint32_t bm_sme_sgemm_default_threads(size_t m, size_t n, size_t k);

// 1 when this CPU reports FEAT_SME2 with a 64-byte streaming vector and
// float16-to-float32 widening outer products (hw.optional.arm.SME_F16F32),
// else 0.
int bm_sme_f16_present(void);

// C = A * B for row-major IEEE-754 binary16 matrices encoded as uint16_t,
// A m by k, B k by n and C m by n, each densely packed (leading dimension k, n
// and n), for any shape. Products widen to float32 and accumulate strictly in
// float32 across the full k depth before converting once to binary16 on store,
// so every entry stays inside k * 2^-24 * sum|a b| + 2^-11 * |ref|.
// threads is how many threads share the call, the caller included, from 1 to
// BM_SME_MAX_THREADS; 0 picks bm_sme_hgemm_default_threads for the shape.
// C must not overlap A or B. An m or n of 0 writes nothing, and a k of 0 sets
// C to zeros.
// Returns BM_OK; BM_ERR_ARG for a null matrix the shape reads or writes;
// BM_ERR_RANGE for a thread count past BM_SME_MAX_THREADS or matrix bytes that
// overflow a size_t; BM_ERR_UNSUPPORTED without widening float16 SME2; or
// BM_ERR_MEMORY when scratch buffers cannot be allocated. Every error leaves C
// untouched.
bm_status bm_sme_hgemm(size_t m, size_t n, size_t k, const uint16_t *a,
                       const uint16_t *b, uint16_t *c, uint32_t threads);

// The thread count bm_sme_hgemm uses for a shape when it is passed 0.
uint32_t bm_sme_hgemm_default_threads(size_t m, size_t n, size_t k);

// 1 when this CPU reports FEAT_SME2 with a 64-byte streaming vector and
// bfloat16-to-float32 widening outer products (hw.optional.arm.SME_B16F32),
// else 0.
int bm_sme_bf16_present(void);

// C = A * B for row-major bfloat16 matrices encoded as uint16_t, A m by k,
// B k by n and C m by n, each densely packed (leading dimension k, n and n),
// for any shape. Products widen to float32 and accumulate strictly in float32
// across the full k depth before converting once to bfloat16 on store, so every
// entry stays inside k * 2^-24 * sum|a b| + 2^-8 * |ref|.
// threads is how many threads share the call, the caller included, from 1 to
// BM_SME_MAX_THREADS; 0 picks bm_sme_bfgemm_default_threads for the shape.
// C must not overlap A or B. An m or n of 0 writes nothing, and a k of 0 sets
// C to zeros.
// Returns BM_OK; BM_ERR_ARG for a null matrix the shape reads or writes;
// BM_ERR_RANGE for a thread count past BM_SME_MAX_THREADS or matrix bytes that
// overflow a size_t; BM_ERR_UNSUPPORTED without widening bfloat16 SME2; or
// BM_ERR_MEMORY when scratch buffers cannot be allocated. Every error leaves C
// untouched.
bm_status bm_sme_bfgemm(size_t m, size_t n, size_t k, const uint16_t *a,
                        const uint16_t *b, uint16_t *c, uint32_t threads);

// The thread count bm_sme_bfgemm uses for a shape when it is passed 0.
uint32_t bm_sme_bfgemm_default_threads(size_t m, size_t n, size_t k);

// 1 when this CPU reports FEAT_SME2 with a 64-byte streaming vector and
// 8-bit signed integer to 32-bit integer outer products
// (hw.optional.arm.SME_I8I32), else 0.
int bm_sme_i8_present(void);

// C = A * B for row-major signed 8-bit integer matrices A (m by k) and
// B (k by n) into row-major signed 32-bit integer C (m by n), each densely
// packed (leading dimension k, n and n), for any shape. Products accumulate as
// exact 32-bit two's-complement integers in ZA tiles with SMOPA.
// threads is how many threads share the call, the caller included, from 1 to
// BM_SME_MAX_THREADS; 0 picks bm_sme_igemm_default_threads for the shape.
// C must not overlap A or B. An m or n of 0 writes nothing, and a k of 0 sets
// C to zeros.
// Returns BM_OK; BM_ERR_ARG for a null matrix the shape reads or writes;
// BM_ERR_RANGE for a thread count past BM_SME_MAX_THREADS or matrix bytes that
// overflow a size_t; BM_ERR_UNSUPPORTED without int8 SME2; or BM_ERR_MEMORY
// when scratch buffers cannot be allocated. Every error leaves C untouched.
bm_status bm_sme_igemm(size_t m, size_t n, size_t k, const int8_t *a,
                       const int8_t *b, int32_t *c, uint32_t threads);

// C = (float)(A * B) for row-major signed 8-bit integer matrices A (m by k)
// and B (k by n) into row-major float32 C (m by n), each densely packed.
// Products accumulate strictly as exact 32-bit signed integers across the full
// k depth (across all outer k passes) and convert once to float32 on store.
// Argument rules, threading, and error returns match bm_sme_igemm.
bm_status bm_sme_igemm_f32(size_t m, size_t n, size_t k, const int8_t *a,
                           const int8_t *b, float *c, uint32_t threads);

// The thread count bm_sme_igemm and bm_sme_igemm_f32 use when passed 0.
uint32_t bm_sme_igemm_default_threads(size_t m, size_t n, size_t k);

// 1 when this CPU reports FEAT_SME2 with a 64-byte streaming vector and
// double-precision outer products (hw.optional.arm.FEAT_SME_F64F64), else 0.
int bm_sme_f64_present(void);

// C = A * B for row-major IEEE-754 binary64 matrices, A m by k, B k by n and
// C m by n, each densely packed (leading dimension k, n and n), for any shape.
// The product accumulates in ZA64 tiles with FMOPA.D, one rounding per product
// and sum, so every entry stays inside k * 2^-53 * sum|a b| + 2^-53 * |ref|.
// threads is how many threads share the call, the caller included, from 1 to
// BM_SME_MAX_THREADS; 0 picks bm_sme_dgemm_default_threads for the shape.
// Helper threads are kept between calls. C must not overlap A or B. An m or n
// of 0 writes nothing, and a k of 0 sets C to zeros.
// Returns BM_OK; BM_ERR_ARG for a null matrix the shape reads or writes;
// BM_ERR_RANGE for a thread count past BM_SME_MAX_THREADS or matrix bytes that
// overflow a size_t; BM_ERR_UNSUPPORTED without FEAT_SME_F64F64; or
// BM_ERR_MEMORY when scratch buffers cannot be allocated. Every error leaves C
// untouched.
bm_status bm_sme_dgemm(size_t m, size_t n, size_t k, const double *a,
                       const double *b, double *c, uint32_t threads);

// The thread count bm_sme_dgemm uses for a shape when it is passed 0.
uint32_t bm_sme_dgemm_default_threads(size_t m, size_t n, size_t k);

// 1 when this CPU reports FEAT_SME2 with a 64-byte streaming vector and
// 1-bit binary outer products (hw.optional.arm.SME_BI32I32), else 0.
int bm_sme_bi32_present(void);

// The thread count bm_sme_bgemm_bipolar, bm_sme_bgemm_f32 and bm_sme_hamming
// use for a shape when passed 0.
uint32_t bm_sme_bgemm_default_threads(size_t m, size_t n, size_t k_bits);

// Exact 1-bit bipolar ({-1, +1}) matrix product C = A * B^T into row-major
// int32_t C (m by n). A is [m, k_words] and B is [n, k_words] row-major
// uint32_t with k_words = (k_bits + 31) / 32; within each word bit b in
// [0, 31] is (w >> b) & 1 where bit 1 encodes +1 and bit 0 encodes -1. Any
// unused upper bits [k_bits % 32 .. 31] in word k_words - 1 are ignored.
// Computes C[i, j] = sum_{t=0}^{k_bits-1} (bit(A[i], t) == bit(B[j], t) ? +1 :
// -1), exact in [-k_bits, +k_bits]. threads is 0 for default or 1 to
// BM_SME_MAX_THREADS. C must not overlap A or B.
// Returns BM_OK; BM_ERR_ARG for null pointers, zero dimensions,
// k_bits > INT32_MAX, threads > BM_SME_MAX_THREADS, or size_t overflow;
// BM_ERR_UNSUPPORTED without FEAT_SME_BI32I32; or BM_ERR_MEMORY if scratch
// allocation fails. Every error leaves C untouched.
bm_status bm_sme_bgemm_bipolar(const uint32_t *a, const uint32_t *b, int32_t *c,
                               size_t m, size_t n, size_t k_bits,
                               uint32_t threads);

// Exact 1-bit bipolar ({-1, +1}) matrix product C = (float)(A * B^T) into
// row-major float32 C (m by n). Accumulates exact 32-bit integers across the
// full k_bits depth (across all outer k passes) and converts once to float32
// on store. Layout, threading, and error returns match bm_sme_bgemm_bipolar.
bm_status bm_sme_bgemm_f32(const uint32_t *a, const uint32_t *b, float *c,
                           size_t m, size_t n, size_t k_bits, uint32_t threads);

// Exact binary Hamming distance matrix out[i, j] = popcount(A[i] ^ B[j]) over
// k_bits bits into row-major uint32_t out (m by n). Layout, unused-tail-bit
// masking, threading, and error returns match bm_sme_bgemm_bipolar.
bm_status bm_sme_hamming(const uint32_t *a, const uint32_t *b, uint32_t *out,
                         size_t m, size_t n, size_t k_bits, uint32_t threads);

// Exact binary Hamming distance Top-K search over k_bits bits.
// A is [m, k_words] and B is [n, k_words] row-major uint32_t with
// k_words = (k_bits + 31) / 32; unused upper bits [k_bits % 32 .. 31] in word
// k_words - 1 are ignored. For each query i in [0, m), writes the topk smallest
// exact Hamming distances popcount(A[i] ^ B[j]) to out_dist[i * topk + r] and
// their corpus indices j in [0, n) to out_idx[i * topk + r], sorted strictly
// ascending by (dist, idx) with unique indices. Memory is bounded O(panel + m *
// topk); the m by n distance matrix is never materialized.
// threads is 0 for default or 1 to BM_SME_MAX_THREADS.
// Returns BM_OK; BM_ERR_ARG for null pointers, zero m/n/k_bits/topk, topk > n,
// n > UINT32_MAX, k_bits > INT32_MAX, threads > BM_SME_MAX_THREADS, size_t
// overflow, or aliasing outputs with inputs or each other; BM_ERR_UNSUPPORTED
// without FEAT_SME_BI32I32; or BM_ERR_MEMORY on allocation failure. Every error
// leaves outputs untouched.
bm_status bm_sme_hamming_topk(const uint32_t *a, const uint32_t *b,
                              uint32_t *out_dist, uint32_t *out_idx, size_t m,
                              size_t n, size_t k_bits, size_t topk,
                              uint32_t threads);

// Exact 1-bit bipolar ({-1, +1}) inner-product Top-K search over k_bits bits.
// Layout, tail-bit masking, threading, and error returns match
// bm_sme_hamming_topk. For each query i in [0, m), writes the topk largest
// exact bipolar dot products in [-k_bits, +k_bits] to out_dot[i * topk + r]
// and their corpus indices j in [0, n) to out_idx[i * topk + r], sorted
// strictly descending by dot product and ascending by idx on ties.
bm_status bm_sme_bgemm_topk(const uint32_t *a, const uint32_t *b,
                            int32_t *out_dot, uint32_t *out_idx, size_t m,
                            size_t n, size_t k_bits, size_t topk,
                            uint32_t threads);

// 1 when this CPU reports FEAT_SME2 with a 64-byte streaming vector and
// 16-bit signed integer to 32-bit integer outer products
// (hw.optional.arm.SME_I16I32), else 0.
int bm_sme_i16i32_present(void);

// 1 when this CPU reports FEAT_SME2 with a 64-byte streaming vector and
// 16-bit signed integer to 64-bit integer outer products
// (hw.optional.arm.FEAT_SME_I16I64), else 0.
int bm_sme_i16i64_present(void);

// C = A * B for row-major signed 16-bit integer matrices A (m by k) and
// B (k by n) into row-major signed 32-bit integer C (m by n), each densely
// packed (leading dimension k, n and n), for any shape. Products accumulate as
// exact 32-bit two's-complement integers in ZA32 tiles with SMOPA.S.
// threads is 0 for default (bm_sme_i16gemm_default_threads) or 1 to
// BM_SME_MAX_THREADS. C must not overlap A or B. An m or n of 0 writes nothing,
// and a k of 0 sets C to zeros.
// Returns BM_OK; BM_ERR_ARG for a null matrix the shape reads or writes;
// BM_ERR_RANGE for a thread count past BM_SME_MAX_THREADS or matrix bytes that
// overflow a size_t; BM_ERR_UNSUPPORTED without FEAT_SME_I16I32; or
// BM_ERR_MEMORY when scratch buffers cannot be allocated. Every error leaves C
// untouched.
bm_status bm_sme_i16gemm_i32(size_t m, size_t n, size_t k, const int16_t *a,
                             const int16_t *b, int32_t *c, uint32_t threads);

// C = A * B for row-major signed 16-bit integer matrices A (m by k) and
// B (k by n) into row-major signed 64-bit integer C (m by n), each densely
// packed (leading dimension k, n and n), for any shape. Products accumulate as
// exact 64-bit signed integers in ZA64 tiles with SMOPA.D across the full k
// depth without intermediate truncation or overflow.
// Argument rules, threading (0 picks bm_sme_i16gemm_i64_default_threads), and
// error returns match bm_sme_i16gemm_i32 (BM_ERR_UNSUPPORTED without
// FEAT_SME_I16I64).
bm_status bm_sme_i16gemm_i64(size_t m, size_t n, size_t k, const int16_t *a,
                             const int16_t *b, int64_t *c, uint32_t threads);

// The default thread counts bm_sme_i16gemm_i32 and bm_sme_i16gemm_i64 use when
// passed threads == 0.
uint32_t bm_sme_i16gemm_default_threads(size_t m, size_t n, size_t k);
uint32_t bm_sme_i16gemm_i64_default_threads(size_t m, size_t n, size_t k);

#ifdef __cplusplus
}
#endif

#endif
