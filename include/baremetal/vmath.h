// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_VMATH_H
#define BAREMETAL_VMATH_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// IEEE-754 compliant vector transcendental math library for multi-threaded
// ARM64 NEON CPU (FP32 and FP64), Metal GPU (FP32, MTLMathModeSafe), and
// zero-copy whole-machine GPU + CPU execution over unified memory.
//
// Accuracy contracts (exact integer IEEE-754 ULP distance):
//   - exp, exp2, log, log2, sin, cos, sincos, tanh, cbrt: <= 1 ULP
//   - erf, pow: <= 2 ULP
//   - Full IEEE-754 special-value preservation (+0.0, -0.0 sign bits, +/-Inf,
//     NaN, subnormals, overflow/underflow boundaries, and Annex F pow rules).

#define BM_VMATH_MAX_THREADS 16u

typedef enum bm_vmath_op {
    BM_VMATH_EXP = 0,
    BM_VMATH_EXP2 = 1,
    BM_VMATH_LOG = 2,
    BM_VMATH_LOG2 = 3,
    BM_VMATH_SIN = 4,
    BM_VMATH_COS = 5,
    BM_VMATH_SINCOS = 6,
    BM_VMATH_TANH = 7,
    BM_VMATH_ERF = 8,
    BM_VMATH_CBRT = 9,
    BM_VMATH_POW = 10
} bm_vmath_op;

typedef enum bm_vmath_dtype {
    BM_VMATH_F32 = 0,
    BM_VMATH_F64 = 1
} bm_vmath_dtype;

typedef enum bm_vmath_mode {
    BM_VMATH_AUTO = 0,
    BM_VMATH_GPU = 1,
    BM_VMATH_CPU = 2,
    BM_VMATH_HETERO = 3
} bm_vmath_mode;

// Reports whether (op, dtype, mode) is supported. Returns BM_ERR_ARG for
// invalid enum values, BM_ERR_UNSUPPORTED for BM_VMATH_F64 on BM_VMATH_GPU or
// BM_VMATH_HETERO, and BM_OK otherwise.
bm_status bm_vmath_supports(bm_vmath_op op, bm_vmath_dtype dtype,
                            bm_vmath_mode mode);

// ---------------------------------------------------------------------------
// Multi-threaded pure ARM64 NEON CPU vector math (FP32 and FP64)
// ---------------------------------------------------------------------------
// Passing threads == 0 selects the thread count automatically up to all
// performance cores. Exact in-place aliasing (y == x for unary ops; z == x or
// z == y for pow; sin_out == x or cos_out == x for sincos) is supported;
// sincos rejects overlapping sin_out and cos_out buffers with BM_ERR_ARG.

bm_status bm_cpu_vmath_unary_f32(bm_vmath_op op, size_t n, const float *x,
                                 float *y, uint32_t threads);

bm_status bm_cpu_vmath_unary_f64(bm_vmath_op op, size_t n, const double *x,
                                 double *y, uint32_t threads);

bm_status bm_cpu_vmath_sincos_f32(size_t n, const float *x, float *sin_out,
                                  float *cos_out, uint32_t threads);

bm_status bm_cpu_vmath_sincos_f64(size_t n, const double *x, double *sin_out,
                                  double *cos_out, uint32_t threads);

bm_status bm_cpu_vmath_pow_f32(size_t n, const float *x, const float *y,
                               float *z, uint32_t threads);

bm_status bm_cpu_vmath_pow_f64(size_t n, const double *x, const double *y,
                               double *z, uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (GPU + 10-Core NEON CPU) FP32 vector math engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_vmath bm_gpu_vmath;

// Creates a Metal GPU and whole-machine FP32 vector math engine. Either or
// both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_vmath_create(void *device, void *queue, bm_vmath_mode mode,
                              bm_gpu_vmath **out, char *message,
                              size_t message_size);

// Releases an engine handle created by bm_gpu_vmath_create. Accepts NULL.
void bm_gpu_vmath_free(bm_gpu_vmath *eng);

// Sets an explicit GPU slice fraction in (0, 1] for BM_VMATH_HETERO, or
// restores automatic GPU/CPU split calibration when gpu_frac == 0.0f.
bm_status bm_gpu_vmath_set_split(bm_gpu_vmath *eng, float gpu_frac);

// Encodes a pure Metal GPU FP32 unary op onto command_buffer with zero host
// waits. Byte offsets must be 4-byte aligned. Accepts MTLStorageModePrivate
// and MTLStorageModeShared buffers, including exact in-place y_buf/y_off ==
// x_buf/x_off.
bm_status bm_gpu_vmath_unary_encode(bm_gpu_vmath *eng, void *command_buffer,
                                    bm_vmath_op op, size_t n, void *x_buf,
                                    size_t x_off, void *y_buf, size_t y_off);

// Executes a FP32 unary op according to the engine mode. Strictly rejects
// MTLStorageModePrivate buffers with BM_ERR_ARG on BM_VMATH_CPU and
// BM_VMATH_HETERO; BM_VMATH_AUTO falls back to GPU for private buffers.
// Safe for concurrent calls sharing eng.
bm_status bm_gpu_vmath_unary(bm_gpu_vmath *eng, bm_vmath_op op, size_t n,
                             void *x_buf, size_t x_off, void *y_buf,
                             size_t y_off, double *gpu_ns_out);

// Encodes a pure Metal GPU FP32 paired sincos op onto command_buffer with zero
// host waits. Rejects overlapping sin and cos output ranges with BM_ERR_ARG.
bm_status bm_gpu_vmath_sincos_encode(bm_gpu_vmath *eng, void *command_buffer,
                                     size_t n, void *x_buf, size_t x_off,
                                     void *s_buf, size_t s_off, void *c_buf,
                                     size_t c_off);

// Executes a FP32 paired sincos op according to the engine mode.
bm_status bm_gpu_vmath_sincos(bm_gpu_vmath *eng, size_t n, void *x_buf,
                              size_t x_off, void *s_buf, size_t s_off,
                              void *c_buf, size_t c_off, double *gpu_ns_out);

// Encodes a pure Metal GPU FP32 binary pow(x, y) op onto command_buffer with
// zero host waits. Supports exact in-place aliasing of z with x or y.
bm_status bm_gpu_vmath_pow_encode(bm_gpu_vmath *eng, void *command_buffer,
                                  size_t n, void *x_buf, size_t x_off,
                                  void *y_buf, size_t y_off, void *z_buf,
                                  size_t z_off);

// Executes a FP32 binary pow(x, y) op according to the engine mode.
bm_status bm_gpu_vmath_pow(bm_gpu_vmath *eng, size_t n, void *x_buf,
                           size_t x_off, void *y_buf, size_t y_off,
                           void *z_buf, size_t z_off, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
