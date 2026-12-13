// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SDPA_H
#define BAREMETAL_SDPA_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Tensor element format for scaled dot-product attention. All formats
// accumulate Q*K^T, online softmax statistics, and P*V strictly in float32.
typedef enum bm_sdpa_dtype {
    BM_SDPA_F32 = 0,
    BM_SDPA_F16 = 1,
    BM_SDPA_BF16 = 2,
} bm_sdpa_dtype;

// Execution path chosen by bm_sdpa_plan_make.
typedef enum bm_sdpa_mode {
    BM_SDPA_MODE_PREFILL = 0,
    BM_SDPA_MODE_DECODE = 1,
} bm_sdpa_mode;

// Shape and options for scaled dot-product attention on contiguous row-major
// 4D buffers:
//   Q, O: [batch, heads_q,  seq_q,  head_dim]
//   K, V: [batch, heads_kv, seq_kv, head_dim]
//
// Constraints:
// - batch, heads_q, heads_kv, seq_q, seq_kv must all be non-zero.
// - heads_q must be a positive multiple of heads_kv (GQA ratio >= 1).
// - head_dim must be 64 or 128.
// - scale must be finite and strictly positive (typically 1 / sqrt(head_dim)).
// - When causal != 0, seq_kv >= seq_q is required; query index i attends to
//   key indices j <= i + (seq_kv - seq_q) (bottom-right KV-cache alignment,
//   so seq_q == seq_kv gives j <= i and seq_q == 1 attends to 0 .. seq_kv-1).
typedef struct bm_sdpa_desc {
    uint32_t batch;
    uint32_t heads_q;
    uint32_t heads_kv;
    uint32_t seq_q;
    uint32_t seq_kv;
    uint32_t head_dim;
    float scale;
    int causal;
    bm_sdpa_dtype dtype;
} bm_sdpa_desc;

// Kernel geometry, split-KV configuration, and required buffer byte lengths
// computed from a validated bm_sdpa_desc.
typedef struct bm_sdpa_plan {
    bm_sdpa_mode mode;
    uint32_t block_q;
    uint32_t block_kv;
    uint32_t simdgroups;
    uint32_t splits;
    uint32_t gqa_tile;
    uint32_t grid_mode;
    size_t q_bytes;
    size_t kv_bytes;
    size_t o_bytes;
    size_t scratch_bytes;
} bm_sdpa_plan;

typedef struct bm_sdpa_engine bm_sdpa_engine;

// Validates desc and computes the execution plan and minimum buffer byte
// lengths for contiguous K/V ([batch, heads_kv, seq_kv, head_dim]).
// plan_out may be NULL when only validation is needed.
bm_status bm_sdpa_plan_make(const bm_sdpa_desc *desc, bm_sdpa_plan *plan_out);

// Validates desc and kv_stride, computing the execution plan and minimum
// buffer byte lengths for strided K/V ([batch, heads_kv, kv_stride, head_dim])
// where only positions [0, desc->seq_kv) are read.
// Passing kv_stride == 0 selects the contiguous stride desc->seq_kv; non-zero
// kv_stride must satisfy desc->seq_kv <= kv_stride <= INT32_MAX.
// plan_out may be NULL when only validation is needed.
bm_status bm_sdpa_plan_make_strided(const bm_sdpa_desc *desc,
                                    uint32_t kv_stride,
                                    bm_sdpa_plan *plan_out);

// Creates a Metal SDPA engine backed purely by custom Metal shaders (no MPS,
// MPSGraph, or Accelerate compute). device and queue are bridged id<MTLDevice>
// and id<MTLCommandQueue> handles; either or both may be NULL to use the
// system default Metal device and a newly created command queue.
bm_status bm_sdpa_create(void *device, void *queue, bm_sdpa_engine **out);

// Releases an engine created by bm_sdpa_create. Passing NULL is a no-op.
void bm_sdpa_free(bm_sdpa_engine *engine);

// Compiles and caches the Metal compute pipeline(s) and private scratch
// storage required for desc so subsequent encode/run calls perform neither
// shader compilation nor buffer allocation.
bm_status bm_sdpa_prepare(bm_sdpa_engine *engine, const bm_sdpa_desc *desc);

// Encodes scaled dot-product attention into command_buffer (bridged
// id<MTLCommandBuffer>) without committing or waiting. q_buf, k_buf, v_buf,
// and o_buf are bridged id<MTLBuffer> handles whose lengths must meet or
// exceed plan.q_bytes, plan.kv_bytes, plan.kv_bytes, and plan.o_bytes.
bm_status bm_sdpa_encode(bm_sdpa_engine *engine, void *command_buffer,
                         const bm_sdpa_desc *desc, void *q_buf, void *k_buf,
                         void *v_buf, void *o_buf);

// Strided variant of bm_sdpa_encode for K/V buffers laid out as
// [batch, heads_kv, kv_stride, head_dim] (kv_stride == 0 uses desc->seq_kv).
// Only [0, desc->seq_kv) per KV head is read; trailing slots [seq_kv,
// kv_stride) are never accessed. k_buf and v_buf lengths must meet or exceed
// the kv_bytes reported by bm_sdpa_plan_make_strided.
bm_status bm_sdpa_encode_strided(bm_sdpa_engine *engine, void *command_buffer,
                                 const bm_sdpa_desc *desc, uint32_t kv_stride,
                                 void *q_buf, void *k_buf, void *v_buf,
                                 void *o_buf);

// Encodes, commits, and waits for SDPA on the engine's command queue.
// When gpu_ns_out is non-NULL, waits for command buffer completion and writes
// (GPUEndTime - GPUStartTime) * 1e9 when available (0.0 otherwise).
// When gpu_ns_out is NULL, waits via a Metal shared event with a 60-second
// timeout.
bm_status bm_sdpa_run(bm_sdpa_engine *engine, const bm_sdpa_desc *desc,
                      void *q_buf, void *k_buf, void *v_buf, void *o_buf,
                      double *gpu_ns_out);

// Strided variant of bm_sdpa_run for K/V buffers laid out as
// [batch, heads_kv, kv_stride, head_dim] (kv_stride == 0 uses desc->seq_kv).
bm_status bm_sdpa_run_strided(bm_sdpa_engine *engine, const bm_sdpa_desc *desc,
                              uint32_t kv_stride, void *q_buf, void *k_buf,
                              void *v_buf, void *o_buf, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
