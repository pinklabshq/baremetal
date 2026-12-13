// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_MOE_H
#define BAREMETAL_MOE_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/qgemm.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Mixture-of-Experts (MoE) blockwise 4-bit quantized (W4A16) FFN engine:
//   1. Router logits: L[m, e] = sum_{h} float(x[m, h]) * float(w_router[e, h])
//      accumulated strictly in float32.
//   2. Top-K routing with deterministic smallest-expert-index tie-breaking:
//      - BM_MOE_ROUTER_SOFTMAX_TOPK: full float32 softmax over all E logits,
//        select top_k largest probabilities, and renormalize their sum to 1.0
//        in float32 when renorm != 0.
//      - BM_MOE_ROUTER_TOPK_SOFTMAX: select top_k largest raw float32 logits,
//        then apply float32 softmax over those top_k values.
//   3. Active expert FFN (per token m, slot s in 0..top_k-1, e = topk_ids[m,s]):
//      - gate = x[m] @ dequant(w_gate[e])^T   (float32 accumulation)
//      - up   = x[m] @ dequant(w_up[e])^T     (float32 accumulation)
//      - mid  = half(SiLU(gate) * up)
//      - down = mid @ dequant(w_down[e])^T    (float32 accumulation)
//   4. Weighted combine:
//      - out[m, h] = half(sum_{s=0}^{top_k-1} topk_weights[m, s] * down[m,s,h])
//      accumulated strictly in float32 in deterministic slot order.
//
// Weight layout uses exact per-expert contiguous W4A16 slices matching
// bm_qgemm_* (see baremetal/qgemm.h):
//   - w_router: FP16 [num_experts, hidden]
//   - w_gate, w_up: num_experts contiguous [inter, hidden] W4A16 experts
//   - w_down: num_experts contiguous [hidden, inter] W4A16 experts
// All Metal device, queue, command buffer, and buffer parameters are passed as
// opaque bridged void * handles (id<MTLDevice>, id<MTLCommandQueue>,
// id<MTLCommandBuffer>, id<MTLBuffer>) so plain C11 callers compile cleanly.

#define BM_MOE_MAX_EXPERTS 256u
#define BM_MOE_MAX_TOP_K 16u
#define BM_MOE_MIN_DIM 64u

typedef enum bm_moe_exec_mode {
    // Selects pure single-command-buffer Metal GPU for decode and small
    // prefill, and whole-machine Metal GPU + CPU SME2 hybrid for large prefill
    // when all buffers use shared memory.
    BM_MOE_AUTO = 0,
    // Pure single-command-buffer Metal GPU execution (accepts shared or
    // private MTLBuffers).
    BM_MOE_GPU = 1,
    // Whole-machine Metal GPU + CPU SME2 hybrid execution (requires
    // MTLStorageModeShared on every weight, input, and output buffer).
    BM_MOE_HETERO = 2,
} bm_moe_exec_mode;

typedef enum bm_moe_router_mode {
    // Full float32 softmax over all num_experts logits, then top_k selection,
    // then optional float32 renormalization when renorm != 0.
    BM_MOE_ROUTER_SOFTMAX_TOPK = 0,
    // Top_k selection on raw float32 logits, then float32 softmax over the
    // selected top_k logits.
    BM_MOE_ROUTER_TOPK_SOFTMAX = 1,
} bm_moe_router_mode;

typedef struct bm_moe_w4a16_desc {
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t hidden;
    uint32_t inter;
    uint32_t group_size;
    int has_zeros;
    bm_moe_router_mode router_mode;
    int renorm;
} bm_moe_w4a16_desc;

// Bridged id<MTLBuffer> handles for one MoE layer's weights. When
// desc.has_zeros is 0, z_gate, z_up, and z_down must be NULL; when 1, all
// three must be valid buffers of at least the required byte size.
typedef struct bm_moe_w4a16_weights {
    void *w_router;
    void *w_gate;
    void *s_gate;
    void *z_gate;
    void *w_up;
    void *s_up;
    void *z_up;
    void *w_down;
    void *s_down;
    void *z_down;
} bm_moe_w4a16_weights;

typedef struct bm_moe_w4a16_plan {
    uint32_t seq_len;
    uint32_t use_decode_path;
    uint32_t recommend_hetero;
    size_t router_bytes;
    size_t gate_w_bytes;
    size_t gate_s_bytes;
    size_t gate_z_bytes;
    size_t down_w_bytes;
    size_t down_s_bytes;
    size_t down_z_bytes;
    size_t x_bytes;
    size_t out_bytes;
    size_t total_weight_bytes;
    size_t scratch_bytes;
    double active_flops;
} bm_moe_w4a16_plan;

typedef struct bm_moe_w4a16 bm_moe_w4a16;

// Validates a MoE layer descriptor. Returns BM_OK, or BM_ERR_ARG /
// BM_ERR_RANGE on invalid dimensions, unsupported parameters, or byte overflow.
bm_status bm_moe_w4a16_desc_check(const bm_moe_w4a16_desc *desc);

// Computes exact byte sizes, execution path metadata, and active FLOPs for a
// given (desc, seq_len). Returns BM_OK, BM_ERR_ARG, or BM_ERR_RANGE.
bm_status bm_moe_w4a16_plan_make(const bm_moe_w4a16_desc *desc,
                                 uint32_t seq_len,
                                 bm_moe_w4a16_plan *plan_out);

// Creates a W4A16 MoE FFN engine bound to the given weight buffers. device and
// queue are bridged id<MTLDevice> and id<MTLCommandQueue> handles; either or
// both may be NULL to use the default Metal device and a new command queue.
// Validates all descriptor fields and exact minimum lengths of all weight
// buffers.
bm_status bm_moe_w4a16_create(void *device, void *queue,
                              const bm_moe_w4a16_desc *desc,
                              const bm_moe_w4a16_weights *weights,
                              bm_moe_w4a16 **out);

// Releases an engine created by bm_moe_w4a16_create. Accepts NULL.
void bm_moe_w4a16_free(bm_moe_w4a16 *moe);

// Pre-compiles Metal pipelines and pre-allocates scratch buffers for up to
// max_tokens tokens so subsequent timed encode/run calls perform neither
// shader compilation nor scratch allocation.
bm_status bm_moe_w4a16_prepare(bm_moe_w4a16 *moe, uint32_t max_tokens);

// Encodes the entire MoE block into command_buffer (bridged
// id<MTLCommandBuffer>) on the Metal GPU without committing or waiting.
// x_f16 and out_f16 are bridged id<MTLBuffer> handles of shape [num_tokens,
// hidden] FP16 (out_f16 may alias x_f16).
bm_status bm_moe_w4a16_encode(bm_moe_w4a16 *moe, void *command_buffer,
                              uint32_t num_tokens, void *x_f16, void *out_f16);

// Executes the entire MoE block in the requested mode and waits for
// completion. When gpu_ns_out is non-NULL, writes measured Metal GPU execution
// duration in nanoseconds to *gpu_ns_out. Explicitly rejects
// MTLStorageModePrivate on any weight, input, or output buffer with BM_ERR_ARG
// in BM_MOE_HETERO mode. Safe for concurrent calls on a shared handle.
bm_status bm_moe_w4a16_run(bm_moe_w4a16 *moe, uint32_t num_tokens, void *x_f16,
                           void *out_f16, bm_moe_exec_mode mode,
                           double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
