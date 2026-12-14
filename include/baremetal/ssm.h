// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SSM_H
#define BAREMETAL_SSM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Mamba-2 / Structured State-Space Duality (SSM) selective scan, chunked SSD
// prefill, fused recurrent decode step, and causal depthwise Conv1d + SiLU in
// FP32 and FP16 across ARM64 NEON + Dual-SME2 CPU, Metal GPU, and unified
// memory whole-machine execution.
//
// Numerical contracts:
//   - Strict float32 accumulation on every FP16 and FP32 path (MTLMathModeSafe
//     on Metal GPU; float32 SME2 FMOPA and NEON accumulation on CPU).
//   - All recurrent states (state_in, state_out), dt, A, D, and dt_bias are
//     always float32; x, B, C, z, y (and Conv1d tensors) use desc->dtype
//     (float for BM_SSM_F32, IEEE-754 binary16 encoded as uint16_t for
//     BM_SSM_F16).
//   - state_out may alias state_in identically for in-place updates; partial
//     overlaps between outputs and any input or other output return BM_ERR_ARG.

#define BM_SSM_MAX_HEADDIM 256u
#define BM_SSM_MAX_DSTATE 256u
#define BM_SSM_MAX_CHUNK_SIZE 256u
#define BM_SSM_MIN_DCONV 2u
#define BM_SSM_MAX_DCONV 8u

typedef enum bm_ssm_dtype {
    BM_SSM_F32 = 0,
    BM_SSM_F16 = 1
} bm_ssm_dtype;

typedef enum bm_ssm_mode {
    BM_SSM_AUTO = 0,
    BM_SSM_GPU = 1,
    BM_SSM_CPU = 2,
    BM_SSM_HETERO = 3
} bm_ssm_mode;

enum {
    BM_SSM_DT_SOFTPLUS = 1u << 0,
    BM_SSM_CONV_SILU = 1u << 1
};

typedef struct bm_ssm_ssd_desc {
    bm_ssm_dtype dtype;
    uint32_t batch;
    uint32_t seq_len;
    uint32_t nheads;
    uint32_t headdim;
    uint32_t dstate;
    uint32_t ngroups;
    uint32_t chunk_size; // 0 selects automatically (64 or 128); else 1..256
    uint32_t flags;      // 0 or BM_SSM_DT_SOFTPLUS
    float dt_min;        // active clamp [dt_min, dt_max] when dt_max > dt_min
    float dt_max;
} bm_ssm_ssd_desc;

typedef struct bm_ssm_conv1d_desc {
    bm_ssm_dtype dtype;
    uint32_t batch;
    uint32_t seq_len;
    uint32_t channels;
    uint32_t d_conv; // 2..8
    uint32_t flags;  // 0 or BM_SSM_CONV_SILU
} bm_ssm_conv1d_desc;

// Validates desc fields, divisibility (nheads % ngroups == 0), finite clamp
// bounds (dt_max >= dt_min), allowed flag bits, and size_t byte-length bounds.
bm_status bm_ssm_ssd_desc_check(const bm_ssm_ssd_desc *desc);
bm_status bm_ssm_conv1d_desc_check(const bm_ssm_conv1d_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (Dual-SME2 FMOPA + 10-Core ARM64 NEON)
// ---------------------------------------------------------------------------

// Mamba-2 chunked Structured State-Space Duality (SSD) over arbitrary seq_len.
// Layouts:
//   x, z, y:      [batch, seq_len, nheads, headdim] (desc->dtype; z optional)
//   dt:           [batch, seq_len, nheads]          (float32)
//   a, d, dt_bias:[nheads]                          (float32; d, dt_bias opt.)
//   b, c:         [batch, seq_len, ngroups, dstate] (desc->dtype)
//   state_in/out: [batch, nheads, headdim, dstate]  (float32; both optional;
//                                                    state_out == state_in ok)
// threads == 0 selects automatically; threads > BM_SME_MAX_THREADS returns
// BM_ERR_RANGE.
bm_status bm_cpu_ssm_ssd(const bm_ssm_ssd_desc *desc, const void *x,
                         const float *dt, const float *a, const void *b,
                         const void *c, const float *d, const float *dt_bias,
                         const void *z, const float *state_in, void *y,
                         float *state_out, uint32_t threads);

// Single-token fused recurrent Mamba-2 state-space decode step. Requires
// desc->seq_len == 1. Same tensor layouts as bm_cpu_ssm_ssd with seq_len == 1.
bm_status bm_cpu_ssm_step(const bm_ssm_ssd_desc *desc, const void *x,
                          const float *dt, const float *a, const void *b,
                          const void *c, const float *d, const float *dt_bias,
                          const void *z, const float *state_in, void *y,
                          float *state_out, uint32_t threads);

// Causal short depthwise Conv1d with optional bias, rolling conv state, and
// fused SiLU (BM_SSM_CONV_SILU).
// Layouts (all desc->dtype):
//   x, y:         [batch, seq_len, channels]
//   weight:       [channels, d_conv]
//   bias:         [channels]                        (optional)
//   state_in/out: [batch, channels, d_conv - 1]     (optional; chronological,
//                                                    state_out == state_in ok)
bm_status bm_cpu_ssm_conv1d(const bm_ssm_conv1d_desc *desc, const void *x,
                            const void *weight, const void *bias,
                            const void *state_in, void *y, void *state_out,
                            uint32_t threads);

// Single-token stateful causal depthwise Conv1d decode step. Requires
// desc->seq_len == 1. Shifts x_t into state_out and writes y_t in one pass.
bm_status bm_cpu_ssm_conv1d_step(const bm_ssm_conv1d_desc *desc, const void *x,
                                 const void *weight, const void *bias,
                                 const void *state_in, void *y, void *state_out,
                                 uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + Dual-SME2 CPU) SSM Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_ssm bm_gpu_ssm;

// Creates a thread-safe Metal GPU / whole-machine SSM engine handle. Either or
// both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_ssm_create(void *device, void *queue, bm_ssm_mode mode,
                            bm_gpu_ssm **out, char *message,
                            size_t message_size);

// Releases all resources owned by eng. Accepts NULL.
void bm_gpu_ssm_free(bm_gpu_ssm *eng);

// Sets an explicit GPU head-slice fraction in (0, 1] for BM_SSM_HETERO, or
// restores adaptive calibration when gpu_frac <= 0.
bm_status bm_gpu_ssm_set_split(bm_gpu_ssm *eng, float gpu_frac);

// Composable zero-wait single-command-buffer encoders. Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets. Reject undersized, unaligned, wrong-device, or partially
// overlapping buffer ranges with BM_ERR_ARG.
bm_status bm_gpu_ssm_ssd_encode(
    bm_gpu_ssm *eng, void *cb, const bm_ssm_ssd_desc *desc, void *x_buf,
    size_t x_off, void *dt_buf, size_t dt_off, void *a_buf, size_t a_off,
    void *b_buf, size_t b_off, void *c_buf, size_t c_off, void *d_buf,
    size_t d_off, void *dt_bias_buf, size_t dt_bias_off, void *z_buf,
    size_t z_off, void *state_in_buf, size_t state_in_off, void *y_buf,
    size_t y_off, void *state_out_buf, size_t state_out_off);

bm_status bm_gpu_ssm_step_encode(
    bm_gpu_ssm *eng, void *cb, const bm_ssm_ssd_desc *desc, void *x_buf,
    size_t x_off, void *dt_buf, size_t dt_off, void *a_buf, size_t a_off,
    void *b_buf, size_t b_off, void *c_buf, size_t c_off, void *d_buf,
    size_t d_off, void *dt_bias_buf, size_t dt_bias_off, void *z_buf,
    size_t z_off, void *state_in_buf, size_t state_in_off, void *y_buf,
    size_t y_off, void *state_out_buf, size_t state_out_off);

bm_status bm_gpu_ssm_conv1d_encode(
    bm_gpu_ssm *eng, void *cb, const bm_ssm_conv1d_desc *desc, void *x_buf,
    size_t x_off, void *weight_buf, size_t weight_off, void *bias_buf,
    size_t bias_off, void *state_in_buf, size_t state_in_off, void *y_buf,
    size_t y_off, void *state_out_buf, size_t state_out_off);

bm_status bm_gpu_ssm_conv1d_step_encode(
    bm_gpu_ssm *eng, void *cb, const bm_ssm_conv1d_desc *desc, void *x_buf,
    size_t x_off, void *weight_buf, size_t weight_off, void *bias_buf,
    size_t bias_off, void *state_in_buf, size_t state_in_off, void *y_buf,
    size_t y_off, void *state_out_buf, size_t state_out_off);

// Synchronous execution honoring eng's configured bm_ssm_mode (AUTO, GPU, CPU,
// or HETERO). Strictly rejects MTLStorageModePrivate on every active buffer
// slot when running in BM_SSM_CPU or BM_SSM_HETERO (BM_ERR_ARG); BM_SSM_AUTO
// falls back to GPU for private buffers. Writes GPU kernel duration in
// nanoseconds to *gpu_ns_out when non-NULL (0.0 for pure CPU runs).
bm_status bm_gpu_ssm_ssd(bm_gpu_ssm *eng, const bm_ssm_ssd_desc *desc,
                         void *x_buf, void *dt_buf, void *a_buf, void *b_buf,
                         void *c_buf, void *d_buf, void *dt_bias_buf,
                         void *z_buf, void *state_in_buf, void *y_buf,
                         void *state_out_buf, double *gpu_ns_out);

bm_status bm_gpu_ssm_step(bm_gpu_ssm *eng, const bm_ssm_ssd_desc *desc,
                          void *x_buf, void *dt_buf, void *a_buf, void *b_buf,
                          void *c_buf, void *d_buf, void *dt_bias_buf,
                          void *z_buf, void *state_in_buf, void *y_buf,
                          void *state_out_buf, double *gpu_ns_out);

bm_status bm_gpu_ssm_conv1d(bm_gpu_ssm *eng, const bm_ssm_conv1d_desc *desc,
                            void *x_buf, void *weight_buf, void *bias_buf,
                            void *state_in_buf, void *y_buf,
                            void *state_out_buf, double *gpu_ns_out);

bm_status bm_gpu_ssm_conv1d_step(bm_gpu_ssm *eng,
                                 const bm_ssm_conv1d_desc *desc, void *x_buf,
                                 void *weight_buf, void *bias_buf,
                                 void *state_in_buf, void *y_buf,
                                 void *state_out_buf, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
