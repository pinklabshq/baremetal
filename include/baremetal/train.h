// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_TRAIN_H
#define BAREMETAL_TRAIN_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine ML training and optimization operators across 10-core ARM64
// NEON CPU, Metal GPU (MTLMathModeSafe), and zero-copy unified-memory
// execution:
//   - Fused online Cross-Entropy loss + backward gradient (dLogits) with zero
//     O(N * V) probability tensor allocation, ignore_index, label_smoothing,
//     and in-place dlogits == logits support.
//   - Fused single-pass decoupled AdamW (FP32 and mixed-precision FP32 master
//     + FP16 gradients/model copy), batched multi-tensor AdamW, and global L2
//     gradient-norm clipping (composable on-device with zero host sync).
//   - O(N)-memory FlashAttention-2 forward-with-LSE and atomic-free backward
//     (dQ, dK, dV) supporting FP16/FP32, D in {64, 128}, causal/non-causal,
//     and arbitrary integer GQA (heads_q % heads_kv == 0).
//   - Fused RMSNorm backward (dX + dWeight) and SwiGLU backward (dGate + dUp).
//
// All reductions, softmax statistics, inner products, and nonlinearities
// accumulate strictly in float32 before a single final cast to output dtype.

#define BM_TRAIN_MAX_THREADS 16u
#define BM_TRAIN_MAX_MULTI_TENSORS 1024u

typedef enum bm_train_dtype {
    BM_TRAIN_F32 = 0,
    BM_TRAIN_F16 = 1
} bm_train_dtype;

typedef enum bm_train_mode {
    BM_TRAIN_AUTO = 0,
    BM_TRAIN_GPU = 1,
    BM_TRAIN_CPU = 2,
    BM_TRAIN_HETERO = 3
} bm_train_mode;

// Element byte width for dtype (4 for FP32, 2 for FP16, 0 if invalid).
size_t bm_train_dtype_bytes(bm_train_dtype dtype);

// ---------------------------------------------------------------------------
// 1. Fused Online Cross-Entropy Loss + Backward Gradient
// ---------------------------------------------------------------------------

// Shape and options for fused cross-entropy over logits[rows, vocab]:
//   - For active token n (targets[n] != ignore_index):
//       lse = log(sum_v exp(logits[n, v]))
//       loss[n] = lse - (1 - ls) * logits[n, y] - (ls / V) * sum_v logits[n, v]
//       dlogits[n, v] = grad_scale * (softmax(logits[n])[v] - ls / V
//                                     - (v == y ? (1 - ls) : 0))
//   - For ignored token n (targets[n] == ignore_index):
//       loss[n] = 0.0f, dlogits[n, :] = 0.0f.
//   - CPU paths validate active targets in [0, vocab) and return BM_ERR_RANGE
//     if out of range; GPU paths safely zero out-of-range target rows without
//     out-of-bounds memory access.
//   - In-place dlogits == logits (same buffer and offset) is supported.
typedef struct bm_train_xent_desc {
    uint32_t rows;
    uint32_t vocab;
    int32_t ignore_index;
    float label_smoothing;
    float grad_scale;
    bm_train_dtype dtype;
} bm_train_xent_desc;

// Scalar cross-entropy summary reduced across rows (16 bytes, 4-byte aligned).
typedef struct bm_train_xent_summary {
    float sum_loss;
    float mean_loss;
    uint32_t active_tokens;
    uint32_t reserved;
} bm_train_xent_summary;

// Validates desc: non-NULL, rows >= 1, vocab >= 1, finite label_smoothing in
// [0, 1), finite grad_scale, valid dtype, and overflow-free tensor byte size.
bm_status bm_train_xent_desc_check(const bm_train_xent_desc *desc);

// ---------------------------------------------------------------------------
// 2. Fused Decoupled AdamW & Global L2 Gradient-Norm Clipping
// ---------------------------------------------------------------------------

// Hyperparameters for decoupled AdamW:
//   g = grad * grad_scale (* clip_scale if supplied)
//   p = p * (1 - lr * weight_decay)
//   m = beta1 * m + (1 - beta1) * g
//   v = beta2 * v + (1 - beta2) * g * g
//   p = p - (lr / bc1) * m / (sqrt(v / bc2) + eps)
// where bc1 = 1 - beta1^step and bc2 = 1 - beta2^step are computed in double
// on the host. When grad_dtype == BM_TRAIN_F16, param/m/v remain FP32 master
// tensors, grad is FP16, and optional model_param_f16 receives the FP16 copy
// of updated param. For multi-tensor calls, desc->count is ignored and each
// tensor entry supplies its own count >= 1.
typedef struct bm_train_adamw_desc {
    uint64_t count;
    uint64_t step;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float grad_scale;
    bm_train_dtype grad_dtype;
} bm_train_adamw_desc;

typedef struct bm_train_adamw_cpu_tensor {
    float *param;
    const void *grad;
    float *m;
    float *v;
    uint16_t *model_param_f16;
    uint64_t count;
} bm_train_adamw_cpu_tensor;

typedef struct bm_train_adamw_gpu_tensor {
    void *param;
    size_t param_off;
    void *grad;
    size_t grad_off;
    void *m;
    size_t m_off;
    void *v;
    size_t v_off;
    void *model_param_f16;
    size_t model_param_f16_off;
    uint64_t count;
} bm_train_adamw_gpu_tensor;

typedef struct bm_train_grad_cpu_tensor {
    const void *grad;
    uint64_t count;
} bm_train_grad_cpu_tensor;

typedef struct bm_train_grad_gpu_tensor {
    void *grad;
    size_t grad_off;
    uint64_t count;
} bm_train_grad_gpu_tensor;

// Output of global L2 gradient-norm computation (8 bytes, 4-byte aligned):
//   norm       = sqrt(sum_t sum_i grad_t[i]^2)
//   clip_scale = (max_norm > 0.0f) ? min(1.0f, max_norm / (norm + eps)) : 1.0f
// Passing norm_out_buf at offset (out_off + 4) as clip_scale_buf into
// bm_gpu_train_adamw*_encode fuses clipping into AdamW with zero host wait.
typedef struct bm_train_grad_norm_out {
    float norm;
    float clip_scale;
} bm_train_grad_norm_out;

// Validates single-tensor AdamW descriptor (count >= 1, step >= 1, finite
// parameters in valid ranges, non-zero bias corrections, overflow-free size).
bm_status bm_train_adamw_desc_check(const bm_train_adamw_desc *desc);

// ---------------------------------------------------------------------------
// 3. O(N)-Memory FlashAttention-2 Forward-with-LSE & Backward
// ---------------------------------------------------------------------------

// Contiguous row-major 4D tensors:
//   Q, O, dO, dQ : [batch, heads_q,  seq_q,  head_dim] in dtype
//   K, V, dK, dV : [batch, heads_kv, seq_kv, head_dim] in dtype
//   LSE          : [batch, heads_q,  seq_q]            in float32 (natural log)
// Constraints:
//   - batch, heads_q, heads_kv, seq_q, seq_kv >= 1; heads_q % heads_kv == 0.
//   - head_dim in {64, 128}.
//   - scale finite and > 0.
//   - When causal != 0, seq_kv >= seq_q (bottom-right alignment: query i
//     attends to key indices j <= i + (seq_kv - seq_q)).
typedef struct bm_train_sdpa_desc {
    uint32_t batch;
    uint32_t heads_q;
    uint32_t heads_kv;
    uint32_t seq_q;
    uint32_t seq_kv;
    uint32_t head_dim;
    float scale;
    int causal;
    bm_train_dtype dtype;
} bm_train_sdpa_desc;

// Bridged id<MTLBuffer> handles and 4-byte-aligned byte offsets for
// bm_gpu_train_sdpa_bwd_encode and bm_gpu_train_sdpa_bwd.
typedef struct bm_train_sdpa_bwd_gpu_bufs {
    void *q;
    size_t q_off;
    void *k;
    size_t k_off;
    void *v;
    size_t v_off;
    void *o;
    size_t o_off;
    void *do_buf;
    size_t do_off;
    void *lse;
    size_t lse_off;
    void *dq;
    size_t dq_off;
    void *dk;
    size_t dk_off;
    void *dv;
    size_t dv_off;
} bm_train_sdpa_bwd_gpu_bufs;

bm_status bm_train_sdpa_desc_check(const bm_train_sdpa_desc *desc);

// ---------------------------------------------------------------------------
// 4. Fused RMSNorm Backward & SwiGLU Backward
// ---------------------------------------------------------------------------

// Forward RMSNorm:
//   r[i] = rsqrt(mean_j(x[i, j]^2) + eps), y[i, j] = x[i, j] * r[i] * weight[j]
// Backward computes:
//   dx[i, j] = r[i] * (dy[i, j] * weight[j]
//                      - r[i]^2 * mean_k(dy[i, k] * weight[k] * x[i, k]) * x[i, j])
//   dweight[j] = sum_i(dy[i, j] * x[i, j] * r[i])  (accumulated in float32)
typedef struct bm_train_rmsnorm_desc {
    uint32_t rows;
    uint32_t dim;
    float eps;
    bm_train_dtype dtype;
} bm_train_rmsnorm_desc;

bm_status bm_train_rmsnorm_desc_check(const bm_train_rmsnorm_desc *desc);

// Forward SwiGLU: y[i] = SiLU(gate[i]) * up[i], SiLU(g) = g / (1 + exp(-g)).
// Backward computes:
//   dup[i]   = dy[i] * SiLU(gate[i])
//   dgate[i] = dy[i] * up[i] * sig(gate[i]) * (1 + gate[i] * (1 - sig(gate[i])))
// Exact in-place aliasing dgate == gate and/or dup == up is supported; dgate
// and dup must not overlap.
typedef struct bm_train_swiglu_desc {
    uint64_t count;
    bm_train_dtype dtype;
} bm_train_swiglu_desc;

bm_status bm_train_swiglu_desc_check(const bm_train_swiglu_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// threads == 0 selects automatic sizing; threads > BM_TRAIN_MAX_THREADS
// returns BM_ERR_RANGE.
// ---------------------------------------------------------------------------

// Fused online Cross-Entropy loss + dLogits. loss_out (float[rows]) and
// summary_out may be NULL independently; dlogits is required and may equal
// logits for in-place execution.
bm_status bm_cpu_train_xent(const bm_train_xent_desc *desc, const void *logits,
                            const int32_t *targets, float *loss_out,
                            void *dlogits, bm_train_xent_summary *summary_out,
                            uint32_t threads);

// Global L2 gradient norm and optional clip scale across num_tensors buffers.
bm_status bm_cpu_train_grad_norm(const bm_train_grad_cpu_tensor *tensors,
                                 uint32_t num_tensors, bm_train_dtype dtype,
                                 float max_norm, float eps,
                                 bm_train_grad_norm_out *out, uint32_t threads);

// Single-tensor fused decoupled AdamW (FP32 or mixed-precision FP16 grad).
bm_status bm_cpu_train_adamw(const bm_train_adamw_desc *desc, float *param,
                             const void *grad, float *m, float *v,
                             uint16_t *model_param_f16, uint32_t threads);

// Multi-tensor fused decoupled AdamW across num_tensors parameter groups.
bm_status bm_cpu_train_adamw_multi(const bm_train_adamw_desc *desc,
                                   const bm_train_adamw_cpu_tensor *tensors,
                                   uint32_t num_tensors, uint32_t threads);

// Training forward attention producing both output O and float32 natural-log
// LSE[batch, heads_q, seq_q].
bm_status bm_cpu_train_sdpa_fwd_lse(const bm_train_sdpa_desc *desc,
                                    const void *q, const void *k, const void *v,
                                    void *o, float *lse, uint32_t threads);

// O(N)-memory FlashAttention-2 backward computing dQ, dK, and dV.
bm_status bm_cpu_train_sdpa_bwd(const bm_train_sdpa_desc *desc, const void *q,
                                const void *k, const void *v, const void *o,
                                const void *do_in, const float *lse, void *dq,
                                void *dk, void *dv, uint32_t threads);

// Fused RMSNorm backward computing dx[rows, dim] and dweight[dim].
bm_status bm_cpu_train_rmsnorm_bwd(const bm_train_rmsnorm_desc *desc,
                                   const void *x, const void *weight,
                                   const void *dy, void *dx, void *dweight,
                                   uint32_t threads);

// Fused SwiGLU backward computing dgate[count] and dup[count].
bm_status bm_cpu_train_swiglu_bwd(const bm_train_swiglu_desc *desc,
                                  const void *gate, const void *up,
                                  const void *dy, void *dgate, void *dup,
                                  uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Training Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_train bm_gpu_train;

// Creates a thread-safe Metal GPU and whole-machine training engine. Either or
// both of device and queue may be NULL; passing both requires
// queue.device == device (else BM_ERR_ARG). Compiles Metal shaders at runtime
// under MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_train_create(void *device, void *queue, bm_train_mode mode,
                              bm_gpu_train **out, char *message,
                              size_t message_size);

// Releases all Metal resources and scratch pools owned by eng. Accepts NULL.
void bm_gpu_train_free(bm_gpu_train *eng);

// Configures the GPU work fraction for BM_TRAIN_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores automatic
// adaptive balancing, and any non-finite value or value outside [0.0f, 1.0f]
// returns BM_ERR_ARG.
bm_status bm_gpu_train_set_split(bm_gpu_train *eng, float gpu_frac);

// Composable single-command-buffer GPU encoders (zero host waits). Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets. Recycle temporary scratch via a per-slot MTLSharedEvent pool.
bm_status bm_gpu_train_xent_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_xent_desc *desc,
    void *logits_buf, size_t logits_off, void *targets_buf, size_t targets_off,
    void *loss_buf, size_t loss_off, void *dlogits_buf, size_t dlogits_off,
    void *summary_buf, size_t summary_off);

bm_status bm_gpu_train_grad_norm_encode(
    bm_gpu_train *eng, void *command_buffer,
    const bm_train_grad_gpu_tensor *tensors, uint32_t num_tensors,
    bm_train_dtype dtype, float max_norm, float eps, void *out_buf,
    size_t out_off);

bm_status bm_gpu_train_adamw_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_adamw_desc *desc,
    void *param_buf, size_t param_off, void *grad_buf, size_t grad_off,
    void *m_buf, size_t m_off, void *v_buf, size_t v_off, void *model_f16_buf,
    size_t model_f16_off, void *clip_scale_buf, size_t clip_scale_off);

bm_status bm_gpu_train_adamw_multi_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_adamw_desc *desc,
    const bm_train_adamw_gpu_tensor *tensors, uint32_t num_tensors,
    void *clip_scale_buf, size_t clip_scale_off);

bm_status bm_gpu_train_sdpa_fwd_lse_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_sdpa_desc *desc,
    void *q_buf, size_t q_off, void *k_buf, size_t k_off, void *v_buf,
    size_t v_off, void *o_buf, size_t o_off, void *lse_buf, size_t lse_off);

bm_status bm_gpu_train_sdpa_bwd_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_sdpa_desc *desc,
    const bm_train_sdpa_bwd_gpu_bufs *bufs);

bm_status bm_gpu_train_rmsnorm_bwd_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_rmsnorm_desc *desc,
    void *x_buf, size_t x_off, void *weight_buf, size_t weight_off,
    void *dy_buf, size_t dy_off, void *dx_buf, size_t dx_off,
    void *dweight_buf, size_t dweight_off);

bm_status bm_gpu_train_swiglu_bwd_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_swiglu_desc *desc,
    void *gate_buf, size_t gate_off, void *up_buf, size_t up_off, void *dy_buf,
    size_t dy_off, void *dgate_buf, size_t dgate_off, void *dup_buf,
    size_t dup_off);

// Blocking execution APIs honoring the mode chosen at bm_gpu_train_create.
// Strictly reject MTLStorageModePrivate buffers (BM_ERR_ARG) on every active
// buffer slot when mode is BM_TRAIN_CPU or BM_TRAIN_HETERO; BM_TRAIN_AUTO
// falls back to GPU for private buffers. Safe for concurrent callers sharing
// eng. When gpu_ns_out is non-NULL and GPU execution occurred, writes pure GPU
// timestamp duration in nanoseconds (0.0 on pure CPU execution).
bm_status bm_gpu_train_xent(bm_gpu_train *eng, const bm_train_xent_desc *desc,
                            void *logits_buf, void *targets_buf, void *loss_buf,
                            void *dlogits_buf,
                            bm_train_xent_summary *summary_out,
                            double *gpu_ns_out);

bm_status bm_gpu_train_grad_norm(bm_gpu_train *eng,
                                 const bm_train_grad_gpu_tensor *tensors,
                                 uint32_t num_tensors, bm_train_dtype dtype,
                                 float max_norm, float eps,
                                 bm_train_grad_norm_out *out,
                                 double *gpu_ns_out);

bm_status bm_gpu_train_adamw(bm_gpu_train *eng, const bm_train_adamw_desc *desc,
                             void *param_buf, void *grad_buf, void *m_buf,
                             void *v_buf, void *model_f16_buf,
                             void *clip_scale_buf, double *gpu_ns_out);

bm_status bm_gpu_train_adamw_multi(bm_gpu_train *eng,
                                   const bm_train_adamw_desc *desc,
                                   const bm_train_adamw_gpu_tensor *tensors,
                                   uint32_t num_tensors, void *clip_scale_buf,
                                   double *gpu_ns_out);

bm_status bm_gpu_train_sdpa_fwd_lse(bm_gpu_train *eng,
                                    const bm_train_sdpa_desc *desc, void *q_buf,
                                    void *k_buf, void *v_buf, void *o_buf,
                                    void *lse_buf, double *gpu_ns_out);

bm_status bm_gpu_train_sdpa_bwd(bm_gpu_train *eng,
                                const bm_train_sdpa_desc *desc,
                                const bm_train_sdpa_bwd_gpu_bufs *bufs,
                                double *gpu_ns_out);

bm_status bm_gpu_train_rmsnorm_bwd(bm_gpu_train *eng,
                                   const bm_train_rmsnorm_desc *desc,
                                   void *x_buf, void *weight_buf, void *dy_buf,
                                   void *dx_buf, void *dweight_buf,
                                   double *gpu_ns_out);

bm_status bm_gpu_train_swiglu_bwd(bm_gpu_train *eng,
                                  const bm_train_swiglu_desc *desc,
                                  void *gate_buf, void *up_buf, void *dy_buf,
                                  void *dgate_buf, void *dup_buf,
                                  double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
