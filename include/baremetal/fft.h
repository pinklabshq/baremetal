// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_FFT_H
#define BAREMETAL_FFT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Single-precision (FP32) 1D and 2D Fast Fourier Transform engine covering
// Complex-to-Complex (C2C), Real-to-Complex (R2C), and Complex-to-Real (C2R)
// transforms across multi-threaded ARM64 NEON CPU, Metal GPU, and whole-machine
// concurrent GPU + CPU execution over shared Metal buffers.
//
// Transform definition:
//   Forward (BM_FFT_FORWARD):
//     X[k] = scale * sum_n x[n] * exp(-i * 2*pi * n * k / N)
//   Inverse (BM_FFT_INVERSE):
//     x[n] = scale * sum_k X[k] * exp(+i * 2*pi * n * k / N)
// where scale = 1.0 for BM_FFT_SCALE_NONE and scale = 1.0 / (n0 * n1) for
// BM_FFT_SCALE_INV_N.
//
// Layouts:
//   - C2C 1D: [batch, n0] bm_cfloat (row-major, interleaved {re, im})
//   - R2C 1D: input [batch, n0] float -> output [batch, n0/2 + 1] bm_cfloat
//   - C2R 1D: input [batch, n0/2 + 1] bm_cfloat -> output [batch, n0] float
//   - C2C 2D: [batch, n0, n1] bm_cfloat (row-major H = n0, W = n1)

#define BM_FFT_MIN_1D 16u
#define BM_FFT_MAX_1D 4194304u
#define BM_FFT_MIN_2D 16u
#define BM_FFT_MAX_2D 4096u
#define BM_FFT_MAX_THREADS 16u

typedef enum bm_fft_dir {
    BM_FFT_FORWARD = 0,
    BM_FFT_INVERSE = 1,
} bm_fft_dir;

typedef enum bm_fft_scale {
    BM_FFT_SCALE_NONE = 0,
    BM_FFT_SCALE_INV_N = 1,
} bm_fft_scale;

typedef enum bm_fft_kind {
    BM_FFT_C2C = 0,
    BM_FFT_R2C = 1,
    BM_FFT_C2R = 2,
} bm_fft_kind;

typedef enum bm_fft_mode {
    BM_FFT_AUTO = 0,
    BM_FFT_GPU = 1,
    BM_FFT_CPU = 2,
    BM_FFT_HETERO = 3,
} bm_fft_mode;

typedef struct bm_cfloat {
    float re;
    float im;
} bm_cfloat;

typedef struct bm_fft_desc {
    uint32_t rank; // 1 for 1D, 2 for 2D
    uint32_t n0;   // N for 1D, H for 2D (power of two)
    uint32_t n1;   // 1 for 1D, W for 2D (power of two)
    uint32_t batch;
    bm_fft_kind kind;
    bm_fft_dir dir;
    bm_fft_scale scale;
} bm_fft_desc;

// Validates desc: rank in {1, 2}, power-of-two dimensions within bounds,
// batch >= 1, valid enums (R2C requires rank == 1 and BM_FFT_FORWARD; C2R
// requires rank == 1 and BM_FFT_INVERSE), and overflow-free byte sizes.
// Returns BM_OK or BM_ERR_ARG.
bm_status bm_fft_desc_check(const bm_fft_desc *desc);

// Byte sizes of the full input and output buffers for desc, or 0 if invalid.
size_t bm_fft_input_bytes(const bm_fft_desc *desc);
size_t bm_fft_output_bytes(const bm_fft_desc *desc);

// ---------------------------------------------------------------------------
// Multi-threaded ARM64 NEON CPU FFT engine
// ---------------------------------------------------------------------------

typedef struct bm_cpu_fft bm_cpu_fft;

// Creates an immutable CPU FFT plan with precomputed twiddle tables.
// threads == 0 automatically uses all performance cores.
bm_status bm_cpu_fft_create(const bm_fft_desc *desc, uint32_t threads,
                            bm_cpu_fft **out);

// Releases all resources held by plan. Accepts NULL.
void bm_cpu_fft_free(bm_cpu_fft *plan);

// Executes the full batch [0, desc.batch). Supports out-of-place and in-place
// (in == out) execution for BM_FFT_C2C; R2C/C2R require disjoint buffers.
// Safe for concurrent calls on the same plan handle.
bm_status bm_cpu_fft_run(bm_cpu_fft *plan, const void *in, void *out);

// Executes the contiguous batch slice [batch_start, batch_start + batch_count).
// in and out point to the start of the full batch buffers.
bm_status bm_cpu_fft_run_range(bm_cpu_fft *plan, const void *in, void *out,
                               uint32_t batch_start, uint32_t batch_count);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (GPU + 10-Core CPU) FFT engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_fft bm_gpu_fft;

// Creates a Metal GPU and whole-machine FFT plan for desc. Passing NULL for
// device or queue selects the default Metal device and creates a command queue;
// passing both requires queue.device == device.
bm_status bm_gpu_fft_create(void *device, void *queue, const bm_fft_desc *desc,
                            bm_gpu_fft **out, char *message,
                            size_t message_size);

// Releases all Metal pipelines, scratch buffers, and CPU plans held by plan.
// Accepts NULL.
void bm_gpu_fft_free(bm_gpu_fft *plan);

// Precompiles Metal compute pipelines, uploads twiddle buffers, allocates
// private GPU scratch, and initializes the CPU plan when mode uses CPU/HETERO.
bm_status bm_gpu_fft_prepare(bm_gpu_fft *plan, bm_fft_mode mode, char *message,
                             size_t message_size);

// Appends all Metal FFT passes onto command_buffer without committing or
// waiting. Accepts MTLStorageModePrivate and MTLStorageModeShared buffers with
// arbitrary 4-byte-aligned byte offsets. Supports in-place (in_buf == out_buf
// && in_off == out_off) for BM_FFT_C2C.
bm_status bm_gpu_fft_encode(bm_gpu_fft *plan, void *command_buffer,
                            void *in_buf, size_t in_off, void *out_buf,
                            size_t out_off);

// Executes plan according to mode (BM_FFT_AUTO, BM_FFT_GPU, BM_FFT_CPU, or
// BM_FFT_HETERO). Strictly rejects MTLStorageModePrivate buffers on BM_FFT_CPU
// and BM_FFT_HETERO (returning BM_ERR_ARG); BM_FFT_AUTO gracefully falls back
// to GPU for private buffers. Safe for concurrent calls on a shared handle.
// When gpu_ns_out is non-NULL and GPU execution occurred, writes pure GPU
// execution duration in nanoseconds (0.0 on pure CPU runs).
bm_status bm_gpu_fft_run(bm_gpu_fft *plan, void *in_buf, void *out_buf,
                         bm_fft_mode mode, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
