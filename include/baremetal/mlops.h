// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_MLOPS_H
#define BAREMETAL_MLOPS_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Elementwise and reduction operators for Transformer blocks (RMSNorm, fused
// Residual+RMSNorm, LayerNorm, Softmax, RoPE, fused Q+K RoPE, and SwiGLU).
// Every operator supports FP32, IEEE-754 binary16 (FP16), and bfloat16 (BF16)
// inputs and outputs while accumulating all reductions and nonlinearities
// strictly in float32 before a single final conversion to the output precision.

#define BM_MLOPS_MAX_THREADS 16u

typedef enum bm_mlops_dtype {
    BM_MLOPS_F32 = 0,
    BM_MLOPS_F16 = 1,
    BM_MLOPS_BF16 = 2,
} bm_mlops_dtype;

typedef enum bm_rope_layout {
    // Pairs (x[j], x[j + head_dim / 2]) for j in [0, head_dim / 2).
    BM_ROPE_HALF_SPLIT = 0,
    // Pairs (x[2*j], x[2*j + 1]) for j in [0, head_dim / 2).
    BM_ROPE_INTERLEAVED = 1,
} bm_rope_layout;

// Element byte width for dtype (4 for FP32, 2 for FP16/BF16, 0 if invalid).
size_t bm_mlops_dtype_bytes(bm_mlops_dtype dtype);

// ---------------------------------------------------------------------------
// Multi-threaded CPU NEON operators (threads == 0 selects automatic sizing)
// ---------------------------------------------------------------------------

// y[r, j] = x[r, j] * rsqrt(mean_k(x[r, k]^2) + eps) * weight[j].
// x and out have shape [rows, dim]; weight has shape [dim]. out may alias x.
bm_status bm_cpu_rmsnorm(const void *x, const void *weight, void *out,
                         uint32_t rows, uint32_t dim, float eps,
                         bm_mlops_dtype dtype, uint32_t threads);

// res_out[r, j] = x[r, j] + residual[r, j];
// norm_out[r, j] = RMSNorm(res_out[r, :], weight, eps).
// res_out may alias x or residual; norm_out must not alias res_out or weight.
bm_status bm_cpu_res_rmsnorm(const void *x, const void *residual,
                             const void *weight, void *res_out, void *norm_out,
                             uint32_t rows, uint32_t dim, float eps,
                             bm_mlops_dtype dtype, uint32_t threads);

// y[r, j] = (x[r, j] - mean_r) * rsqrt(var_r + eps) * w[j] + b[j].
// weight and bias may be NULL (treated as 1.0 and 0.0 respectively).
// out may alias x.
bm_status bm_cpu_layernorm(const void *x, const void *weight, const void *bias,
                           void *out, uint32_t rows, uint32_t dim, float eps,
                           bm_mlops_dtype dtype, uint32_t threads);

// Row-wise Softmax: y[r, j] = exp(x[r, j] - max_r) / sum_k(exp(x[r, k] - max_r)).
// out may alias x for in-place evaluation.
bm_status bm_cpu_softmax(const void *x, void *out, uint32_t rows, uint32_t dim,
                         bm_mlops_dtype dtype, uint32_t threads);

// Rotary Position Embeddings on row-major [batch, heads, seq_len, head_dim].
// head_dim must be even. out may alias x. When cos_table and sin_table are both
// non-NULL, they provide float32 tables of shape [>= pos_offset + seq_len,
// head_dim / 2]; when both are NULL, angles (pos_offset + s) * theta_base^(-2j/D)
// are evaluated on the fly in float32.
bm_status bm_cpu_rope(const void *x, void *out, const float *cos_table,
                      const float *sin_table, uint32_t batch, uint32_t heads,
                      uint32_t seq_len, uint32_t head_dim, uint32_t pos_offset,
                      float theta_base, bm_rope_layout layout,
                      bm_mlops_dtype dtype, uint32_t threads);

// Fused Q+K GQA-aware RoPE over Q [batch, heads_q, seq_len, head_dim] and
// K [batch, heads_kv, seq_len, head_dim] sharing the same positions and tables.
// q_out may alias q_in and k_out may alias k_in.
bm_status bm_cpu_rope_qk(const void *q_in, const void *k_in, void *q_out,
                         void *k_out, const float *cos_table,
                         const float *sin_table, uint32_t batch,
                         uint32_t heads_q, uint32_t heads_kv, uint32_t seq_len,
                         uint32_t head_dim, uint32_t pos_offset,
                         float theta_base, bm_rope_layout layout,
                         bm_mlops_dtype dtype, uint32_t threads);

// Fused SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i] for i < count.
// out may alias gate or up.
bm_status bm_cpu_swiglu(const void *gate, const void *up, void *out,
                        uint64_t count, bm_mlops_dtype dtype, uint32_t threads);

#ifdef __cplusplus
}
#endif

#endif
