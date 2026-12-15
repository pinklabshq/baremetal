// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_RAND_H
#define BAREMETAL_RAND_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Deterministic counter-based PRNG (Salmon et al. SC11 Philox-4x32-10),
// fused Box-Muller / truncated Normal, Joe-Kuo Gray-code Sobol Quasi-Monte
// Carlo, single-pass Gumbel-Max Categorical sampling, and zero-materialization
// Geometric Brownian Motion (GBM) option pricing across 10-core ARM64 NEON
// CPU, Metal GPU (MTLMathModeSafe), and unified-memory whole-machine execution.
//
// Determinism contracts:
//   - For any valid (seed, offset, count) across U32/F32/F16, CPU (1T or
//     multi-threaded), Metal GPU, and BM_RAND_HETERO produce bit-for-bit
//     identical outputs for Uniform, Box-Muller / Truncated Normal, Sobol QMC,
//     and Gumbel-Max Categorical sampling.
//   - Open-interval uniform mapping uses exact 24-bit midpoints in
//     [2^-24, 1 - 2^-24], preventing log(0), log(1 - 1), -inf, and NaN across
//     all 2^32 possible generator outputs.
//   - BM_RAND_F64 is supported on the CPU C11 API and under BM_RAND_CPU /
//     shared-buffer BM_RAND_AUTO; BM_RAND_GPU, BM_RAND_HETERO, and *_encode
//     return BM_ERR_UNSUPPORTED for BM_RAND_F64.

#define BM_RAND_MAX_THREADS 16u
#define BM_RAND_SOBOL_MAX_DIM 64u
#define BM_RAND_CATEGORICAL_MAX_VOCAB 16777216u
#define BM_RAND_MC_MAX_OPTIONS 65536u
#define BM_RAND_MC_MAX_STEPS 65536u

typedef enum bm_rand_dtype {
    BM_RAND_U32 = 0,
    BM_RAND_F32 = 1,
    BM_RAND_F16 = 2,
    BM_RAND_F64 = 3
} bm_rand_dtype;

typedef enum bm_rand_mode {
    BM_RAND_AUTO = 0,
    BM_RAND_GPU = 1,
    BM_RAND_CPU = 2,
    BM_RAND_HETERO = 3
} bm_rand_mode;

enum {
    // Uniform flags
    BM_RAND_UNIFORM_OPEN = 1u << 0, // strict (low, high) open interval

    // Normal flags
    BM_RAND_NORMAL_TRUNCATED = 1u << 0, // truncate output to [trunc_lo, trunc_hi]

    // Sobol QMC flags
    BM_RAND_SOBOL_SCRAMBLE = 1u << 0, // XOR digital shift seeded by seed
    BM_RAND_SOBOL_NORMAL = 1u << 1,   // inverse-normal CDF QMC Gaussians

    // GBM Monte Carlo flags
    BM_RAND_MC_ANTITHETIC = 1u << 0, // antithetic variates (Z, -Z); n_paths even >= 2
    BM_RAND_MC_SOBOL = 1u << 1       // Sobol QMC paths (requires n_steps <= 64)
};

typedef struct bm_rand_uniform_desc {
    bm_rand_dtype dtype; // U32, F32, F16, or F64 (CPU)
    uint64_t count;      // >= 1
    uint64_t seed;       // 64-bit Philox key (k0 = low 32, k1 = high 32)
    uint64_t offset;     // starting element index for O(1) skip-ahead
    double low;          // finite, low < high (ignored for BM_RAND_U32)
    double high;         // finite, low < high (ignored for BM_RAND_U32)
    uint32_t flags;      // 0 ([low, high)) or BM_RAND_UNIFORM_OPEN
} bm_rand_uniform_desc;

typedef struct bm_rand_normal_desc {
    bm_rand_dtype dtype; // F32, F16, or F64 (CPU)
    uint64_t count;      // >= 1
    uint64_t seed;
    uint64_t offset;  // starting element index for O(1) skip-ahead
    double mean;      // finite
    double stddev;    // finite, > 0
    double trunc_lo;  // used when BM_RAND_NORMAL_TRUNCATED is set; finite
    double trunc_hi;  // used when BM_RAND_NORMAL_TRUNCATED is set; > trunc_lo
    uint32_t flags;   // 0 or BM_RAND_NORMAL_TRUNCATED
} bm_rand_normal_desc;

typedef struct bm_rand_sobol_desc {
    bm_rand_dtype dtype; // U32 (uniform only), F32, F16, or F64 (CPU)
    uint64_t n_points;   // >= 1
    uint32_t dim;        // 1 .. BM_RAND_SOBOL_MAX_DIM (64)
    uint64_t offset;     // starting 0-based Sobol index (offset + n_points <= 2^32)
    uint64_t seed;       // used when BM_RAND_SOBOL_SCRAMBLE is set
    uint32_t flags;      // 0 | BM_RAND_SOBOL_SCRAMBLE | BM_RAND_SOBOL_NORMAL
} bm_rand_sobol_desc;

typedef struct bm_rand_categorical_desc {
    bm_rand_dtype logit_dtype; // BM_RAND_F32 or BM_RAND_F16
    uint32_t batch;            // >= 1
    uint32_t vocab;            // 1 .. BM_RAND_CATEGORICAL_MAX_VOCAB
    uint32_t num_samples;      // K >= 1 independent draws per batch row
    float temperature;         // finite, > 0
    uint64_t seed;
    uint64_t offset; // starting draw stream offset
    uint32_t flags;  // 0
} bm_rand_categorical_desc;

// Packed 32-byte option contract shared identically by CPU and Metal GPU.
typedef struct bm_rand_gbm_option {
    float s0;          // initial spot price (> 0, finite)
    float strike;      // strike price (>= 0, finite)
    float rate;        // continuously compounded risk-free rate (finite)
    float sigma;       // annualized volatility (>= 0, finite)
    float maturity;    // time to maturity in years (> 0, finite)
    uint32_t is_put;   // 0 = Call, 1 = Put
    uint32_t is_asian; // 0 = European, 1 = Discrete Arithmetic Asian
    uint32_t pad0;     // reserved, must be 0
} bm_rand_gbm_option;

typedef struct bm_rand_mc_gbm_desc {
    uint32_t n_options; // 1 .. BM_RAND_MC_MAX_OPTIONS
    uint32_t n_paths;   // >= 1
    uint32_t n_steps;   // 1 .. BM_RAND_MC_MAX_STEPS (<= 64 if BM_RAND_MC_SOBOL)
    uint64_t seed;
    uint64_t offset; // starting path index for O(1) skip-ahead
    uint32_t flags;  // 0 | BM_RAND_MC_ANTITHETIC | BM_RAND_MC_SOBOL
} bm_rand_mc_gbm_desc;

// Direct Salmon et al. (SC11) Philox-4x32-10 bijection: maps 128-bit counter
// ctr[4] and 64-bit key[2] to 4 pseudorandom uint32_t words in out[4].
void bm_rand_philox4x32_10(const uint32_t ctr[4], const uint32_t key[2],
                           uint32_t out[4]);

// Descriptor and contract validators.
bm_status bm_rand_uniform_desc_check(const bm_rand_uniform_desc *desc);
bm_status bm_rand_normal_desc_check(const bm_rand_normal_desc *desc);
bm_status bm_rand_sobol_desc_check(const bm_rand_sobol_desc *desc);
bm_status bm_rand_categorical_desc_check(const bm_rand_categorical_desc *desc);
bm_status bm_rand_gbm_option_check(const bm_rand_gbm_option *opt);
bm_status bm_rand_mc_gbm_desc_check(const bm_rand_mc_gbm_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// ---------------------------------------------------------------------------
// Passing threads == 0 selects the thread count automatically up to all
// performance cores.

// Counter-based Philox-4x32-10 raw uint32 or uniform floating-point fill.
// Output layout: out[count] of desc->dtype.
bm_status bm_cpu_rand_uniform(const bm_rand_uniform_desc *desc, void *out,
                              uint32_t threads);

// Fused Philox-4x32-10 + Box-Muller Normal (or inverse-CDF Truncated Normal).
// Output layout: out[count] of desc->dtype.
bm_status bm_cpu_rand_normal(const bm_rand_normal_desc *desc, void *out,
                             uint32_t threads);

// Direct O(1) skip-ahead Gray-code Joe-Kuo Sobol QMC sequence.
// Output layout: out[n_points, dim] row-major of desc->dtype.
bm_status bm_cpu_rand_sobol(const bm_rand_sobol_desc *desc, void *out,
                            uint32_t threads);

// Single-pass Gumbel-Max batched categorical sampling over logits[batch, vocab].
// Output layout: out[batch, num_samples] of uint32_t category indices in
// [0, vocab). Rejects overlapping logits and out buffers with BM_ERR_ARG.
bm_status bm_cpu_rand_categorical(const bm_rand_categorical_desc *desc,
                                  const void *logits, uint32_t *out,
                                  uint32_t threads);

// Fused zero-materialization GBM European & Arithmetic Asian option pricing.
// Computes exact float64 discounted mean payoff in price_out[n_options] and
// optional standard error in stderr_out[n_options] (stderr_out may be NULL).
bm_status bm_cpu_rand_mc_gbm(const bm_rand_mc_gbm_desc *desc,
                             const bm_rand_gbm_option *options,
                             double *price_out, double *stderr_out,
                             uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_rand bm_gpu_rand;

// Creates a thread-safe Metal GPU and whole-machine RNG / Monte Carlo engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_rand_create(void *device, void *queue, bm_rand_mode mode,
                             bm_gpu_rand **out, char *message,
                             size_t message_size);

// Releases all resources owned by eng. Accepts NULL.
void bm_gpu_rand_free(bm_gpu_rand *eng);

// Sets an explicit GPU work fraction in (0, 1] for BM_RAND_HETERO, or restores
// automatic adaptive calibration when gpu_frac <= 0.
bm_status bm_gpu_rand_set_split(bm_gpu_rand *eng, float gpu_frac);

// Composable zero-wait single-command-buffer encoders. Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with element-aligned
// (at least 4-byte-aligned for U32/F32/structs, 2-byte-aligned for F16) byte
// offsets. Reject BM_RAND_F64 with BM_ERR_UNSUPPORTED and undersized,
// unaligned, wrong-device, or overlapping buffer ranges with BM_ERR_ARG.
bm_status bm_gpu_rand_uniform_encode(bm_gpu_rand *eng, void *cb,
                                     const bm_rand_uniform_desc *desc,
                                     void *out_buf, size_t out_off);

bm_status bm_gpu_rand_normal_encode(bm_gpu_rand *eng, void *cb,
                                    const bm_rand_normal_desc *desc,
                                    void *out_buf, size_t out_off);

bm_status bm_gpu_rand_sobol_encode(bm_gpu_rand *eng, void *cb,
                                   const bm_rand_sobol_desc *desc,
                                   void *out_buf, size_t out_off);

bm_status bm_gpu_rand_categorical_encode(bm_gpu_rand *eng, void *cb,
                                         const bm_rand_categorical_desc *desc,
                                         void *logits_buf, size_t logits_off,
                                         void *out_buf, size_t out_off);

// Encodes zero-materialization GBM Monte Carlo pricing onto cb.
// options_buf holds bm_rand_gbm_option[n_options]; price_buf and optional
// stderr_buf hold float[n_options] produced by 2-stage deterministic 48-bit
// double-single Chan reduction.
bm_status bm_gpu_rand_mc_gbm_encode(bm_gpu_rand *eng, void *cb,
                                    const bm_rand_mc_gbm_desc *desc,
                                    void *options_buf, size_t options_off,
                                    void *price_buf, size_t price_off,
                                    void *stderr_buf, size_t stderr_off);

// Synchronous execution honoring eng's configured bm_rand_mode (AUTO, GPU,
// CPU, or HETERO). Strictly rejects MTLStorageModePrivate on every active
// buffer slot under BM_RAND_CPU and BM_RAND_HETERO (BM_ERR_ARG); BM_RAND_AUTO
// falls back to GPU for private buffers. Writes pure GPU kernel duration in
// nanoseconds to *gpu_ns_out when non-NULL (0.0 for pure CPU runs).
bm_status bm_gpu_rand_uniform(bm_gpu_rand *eng,
                              const bm_rand_uniform_desc *desc, void *out_buf,
                              double *gpu_ns_out);

bm_status bm_gpu_rand_normal(bm_gpu_rand *eng, const bm_rand_normal_desc *desc,
                             void *out_buf, double *gpu_ns_out);

bm_status bm_gpu_rand_sobol(bm_gpu_rand *eng, const bm_rand_sobol_desc *desc,
                            void *out_buf, double *gpu_ns_out);

bm_status bm_gpu_rand_categorical(bm_gpu_rand *eng,
                                  const bm_rand_categorical_desc *desc,
                                  void *logits_buf, void *out_buf,
                                  double *gpu_ns_out);

// Synchronous GBM Monte Carlo pricing. options_buf holds
// bm_rand_gbm_option[n_options]; price_buf and optional stderr_buf hold
// float[n_options] reduced in float64 (CPU/HETERO) or 48-bit double-single
// (GPU).
bm_status bm_gpu_rand_mc_gbm(bm_gpu_rand *eng, const bm_rand_mc_gbm_desc *desc,
                             void *options_buf, void *price_buf,
                             void *stderr_buf, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
