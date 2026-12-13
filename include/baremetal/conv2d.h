// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CONV2D_H
#define BAREMETAL_CONV2D_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Tensor element format for 2D and depthwise convolution. Both formats
// accumulate strictly in float32 across the full reduction depth before a
// single narrowing conversion on store (for BM_CONV2D_F16).
typedef enum bm_conv2d_dtype {
    BM_CONV2D_F32 = 0,
    BM_CONV2D_F16 = 1,
} bm_conv2d_dtype;

// Optional fused elementwise activation applied in float32 after bias addition:
// - NONE: y = x
// - RELU: y = x > 0 ? x : 0
// - SILU: y = x / (1 + exp(-x))
// - GELU: y = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
typedef enum bm_conv2d_act {
    BM_CONV2D_ACT_NONE = 0,
    BM_CONV2D_ACT_RELU = 1,
    BM_CONV2D_ACT_SILU = 2,
    BM_CONV2D_ACT_GELU = 3,
} bm_conv2d_act;

// Device placement for bm_gpu_conv2d_prepare and bm_gpu_conv2d_run.
typedef enum bm_conv2d_mode {
    BM_CONV2D_AUTO = 0,
    BM_CONV2D_GPU = 1,
    BM_CONV2D_CPU = 2,
    BM_CONV2D_HETERO = 3,
} bm_conv2d_mode;

// Execution algorithm selected automatically or forced explicitly.
typedef enum bm_conv2d_algo {
    BM_CONV2D_ALGO_AUTO = 0,
    BM_CONV2D_ALGO_IMPLICIT_GEMM = 1,
    BM_CONV2D_ALGO_WINOGRAD_2X2 = 2,
    BM_CONV2D_ALGO_DEPTHWISE = 3,
    BM_CONV2D_ALGO_DIRECT_1X1 = 4,
} bm_conv2d_algo;

// Shape and options for NHWC 2D convolution:
//   input:  [n, hi, wi, ci]
//   weight: [co, kh, kw, ci / groups]   (OHWI layout)
//   bias:   [co]                        (optional, when has_bias != 0)
//   output: [n, ho, wo, co]
//
// Output spatial extents:
//   ho = (hi + 2 * ph - ((kh - 1) * dh + 1)) / sh + 1
//   wo = (wi + 2 * pw - ((kw - 1) * dw + 1)) / sw + 1
typedef struct bm_conv2d_desc {
    uint32_t n;      // batch size >= 1
    uint32_t hi, wi; // input height, width >= 1
    uint32_t ci;     // input channels >= 1
    uint32_t co;     // output channels >= 1
    uint32_t kh, kw; // kernel height, width >= 1
    uint32_t sh, sw; // stride >= 1
    uint32_t ph, pw; // zero padding >= 0
    uint32_t dh, dw; // dilation >= 1
    uint32_t groups; // >= 1; ci % groups == 0, co % groups == 0
    bm_conv2d_dtype dtype;
    bm_conv2d_act act;
    int has_bias; // 0 or 1
} bm_conv2d_desc;

// Validates desc and computes output height and width (either output pointer
// may be NULL). Rejects NULL desc, zero dimensions/strides/dilations/groups,
// ci or co not divisible by groups, dilated kernel larger than padded input,
// invalid enums or has_bias, and tensor byte-length size_t overflows.
// Returns BM_OK, BM_ERR_ARG, or BM_ERR_RANGE.
bm_status bm_conv2d_desc_check(const bm_conv2d_desc *desc, uint32_t *ho_out,
                               uint32_t *wo_out);

// Selects the default concrete algorithm (DIRECT_1X1, DEPTHWISE, WINOGRAD_2X2,
// or IMPLICIT_GEMM) for a valid descriptor. Returns BM_CONV2D_ALGO_IMPLICIT_GEMM
// if desc is invalid.
bm_conv2d_algo bm_conv2d_select_algo(const bm_conv2d_desc *desc);

// ---------------------------------------------------------------------------
// CPU SME2 FMOPA + ARM64 NEON 2D & Depthwise Convolution Engine
// ---------------------------------------------------------------------------

typedef struct bm_cpu_conv2d bm_cpu_conv2d;

// Creates a CPU convolution plan for desc. threads == 0 picks automatically
// (up to all performance cores for NEON transforms/depthwise and both SME2
// matrix engines for outer-product GEMM). Returns BM_OK or an error without
// writing *out on failure.
bm_status bm_cpu_conv2d_create(const bm_conv2d_desc *desc, uint32_t threads,
                               bm_cpu_conv2d **out);

// Releases a CPU convolution plan created by bm_cpu_conv2d_create. Passing NULL
// is a no-op.
void bm_cpu_conv2d_free(bm_cpu_conv2d *plan);

// Overrides the algorithm used by plan (BM_CONV2D_ALGO_AUTO restores automatic
// selection). Returns BM_ERR_ARG if algo is incompatible with the descriptor.
bm_status bm_cpu_conv2d_set_algo(bm_cpu_conv2d *plan, bm_conv2d_algo algo);

// Pre-packs and/or Winograd-transforms weight (and copies bias when has_bias is
// set) once for repeated bm_cpu_conv2d_run calls. Calling this is optional;
// without it, run packs dynamic weights on the fly.
bm_status bm_cpu_conv2d_set_weights(bm_cpu_conv2d *plan, const void *weight,
                                    const void *bias);

// Runs full 2D convolution on CPU. weight and bias may be NULL only when
// bm_cpu_conv2d_set_weights has already populated cached weights/bias (bias may
// always be NULL when has_bias == 0). Safe to call concurrently from multiple
// threads on the same or distinct plans.
bm_status bm_cpu_conv2d_run(bm_cpu_conv2d *plan, const void *input,
                            const void *weight, const void *bias, void *output);

// Runs convolution on output spatial rows [row_start, row_start + row_count)
// out of [0, n * ho), reading only the corresponding input halo slices and
// writing strictly into the target output rows.
bm_status bm_cpu_conv2d_run_rows(bm_cpu_conv2d *plan, const void *input,
                                 const void *weight, const void *bias,
                                 void *output, uint32_t row_start,
                                 uint32_t row_count);

#ifdef __cplusplus
}
#endif

#endif
