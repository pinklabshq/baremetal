// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_BIGINT_H
#define BAREMETAL_BIGINT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal arbitrary-precision unsigned integer algebra engine
// across 10-core pure normal-mode ARM64/NEON CPU, 20-core runtime-compiled
// Metal GPU (MTLMathModeSafe), and concurrent unified-memory GPU + CPU
// execution, with zero Apple compute frameworks inside libbaremetal:
//   1. Arbitrary-precision base-2^32 multiplication and squaring up to 2^22
//      limbs (134M+ bits) and batched medium-limb products via 3-prime CRT NTT
//      (p1 = 2013265921, p2 = 1811939329, p3 = 2113929217; P > 7.71e27),
//      exact Garner reconstruction, and parallel prefix carry propagation.
//   2. Arbitrary-precision Euclidean division and remainder (a = q * b + r,
//      0 <= r < b) via precision-doubling Newton-Raphson reciprocal lifting
//      backed by the 3-prime NTT multiplier.
//   3. Arbitrary-precision integer square root (s^2 + r = a, 0 <= r <= 2*s)
//      via division-free Newton-Raphson inverse-square-root lifting.
//   4. Batched fixed-width 512/1024/2048/4096-bit Montgomery modular
//      exponentiation (r_i = a_i ^ e_i mod m_i for odd m_i) via windowed CIOS
//      Montgomery arithmetic and carry-save simdgroup kernels.
//   5. Batched 128..1024-bit multi-word binary-matrix GCD (g_i = gcd(a_i, b_i))
//      and optional modular inverse (a_i^-1 mod b_i when coprime and b_i > 1).
//   6. Batched 64..1024-bit primality screening via 4-product trial-division
//      wheel, exact 64-bit deterministic Sinclair witnesses, configurable
//      multi-base strong Miller-Rabin tests, and optional Baillie-PSW strong
//      Lucas verification.
//
// Representation. Every multi-word unsigned integer is a little-endian array
// of base-2^32 uint32_t limbs (limb[0] is the least significant word). In
// batched operations of width W limbs, item i occupies [i * W, (i + 1) * W).
//
// Validation. Parameters, sizes, offsets, and buffer bounds/overlaps are
// validated before any work starts: null pointers, zero counts, bad modes,
// misaligned offsets (must be 4-byte aligned), undersized or overlapping
// output buffers, and private buffers under CPU/HETERO return BM_ERR_ARG;
// out-of-range thread counts, flags, limb counts, witness counts, zero
// divisors in divrem, and even/zero moduli in modexp return BM_ERR_RANGE.

#define BM_BIGINT_MAX_THREADS 16u
#define BM_BIGINT_MAX_MUL_LIMBS (1u << 22)
#define BM_BIGINT_MAX_DIV_LIMBS (1u << 20)
#define BM_BIGINT_MAX_ISQRT_LIMBS (1u << 20)
#define BM_BIGINT_MODEXP_MIN_LIMBS 16u
#define BM_BIGINT_MODEXP_MAX_LIMBS 128u
#define BM_BIGINT_GCD_MIN_LIMBS 4u
#define BM_BIGINT_GCD_MAX_LIMBS 32u
#define BM_BIGINT_PRIME_MIN_LIMBS 2u
#define BM_BIGINT_PRIME_MAX_LIMBS 32u
#define BM_BIGINT_PRIME_MAX_WITNESSES 64u
#define BM_BIGINT_MAX_BATCH (1u << 24)
#define BM_BIGINT_MAX_BYTES ((uint64_t)1ull << 30)
#define BM_BIGINT_SUMMARY_WORDS 8u

#define BM_BIGINT_FLAG_NONE 0u
// Enables the Selfridge Method A strong Lucas test after Miller-Rabin
// (Baillie-PSW) in bm_*_bigint_is_prime_u32.
#define BM_BIGINT_FLAG_BPSW 1u

typedef enum bm_bigint_mode {
    BM_BIGINT_AUTO = 0,
    BM_BIGINT_GPU = 1,
    BM_BIGINT_CPU = 2,
    BM_BIGINT_HETERO = 3
} bm_bigint_mode;

// Per-call execution controls. Passing NULL selects defaults (threads = 0,
// flags = 0). threads == 0 uses all performance cores; values above
// BM_BIGINT_MAX_THREADS return BM_ERR_RANGE.
typedef struct bm_bigint_params {
    uint32_t threads;
    uint32_t flags;
} bm_bigint_params;

// Optional diagnostics from synchronous calls. Pass NULL in timed loops to
// keep steady-state MTLSharedEvent spin waits without timestamp readbacks.
typedef struct bm_bigint_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t events;
    uint32_t steps;
    double gpu_ns;
    uint64_t bytes_in;
    uint64_t bytes_out;
} bm_bigint_info;

// ---------------------------------------------------------------------------
// Pure Validation and Output Sizing Helpers
// ---------------------------------------------------------------------------

bm_status bm_bigint_params_check(const bm_bigint_params *params,
                                 uint32_t allowed_flags);
uint32_t bm_bigint_mul_out_limbs(uint32_t n_a, uint32_t n_b);
uint32_t bm_bigint_divrem_q_limbs(uint32_t n_a, uint32_t n_b);
uint32_t bm_bigint_divrem_r_limbs(uint32_t n_a, uint32_t n_b);
uint32_t bm_bigint_isqrt_s_limbs(uint32_t n_a);
uint32_t bm_bigint_isqrt_r_limbs(uint32_t n_a);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64/NEON)
// Safe for concurrent callers sharing no outputs.
// ---------------------------------------------------------------------------

// Exact unsigned multiplication (and squaring when b == a && n_b == n_a):
//   out[i] = a[i] * b[i]  for i in [0, batch)
// a has batch * n_a limbs, b has batch * n_b limbs, out has
// batch * (n_a + n_b) limbs. out may not overlap a or b.
bm_status bm_cpu_bigint_mul_u32(const uint32_t *a, uint32_t n_a,
                                const uint32_t *b, uint32_t n_b, uint32_t *out,
                                uint32_t batch, const bm_bigint_params *params,
                                bm_bigint_info *info);

// Exact Euclidean division and remainder:
//   a = q_out * b + r_out  with  0 <= r_out < b.
// q_out has n_a limbs, r_out has n_b limbs. Returns BM_ERR_RANGE if b == 0.
// Outputs may not overlap inputs or each other.
bm_status bm_cpu_bigint_divrem_u32(const uint32_t *a, uint32_t n_a,
                                   const uint32_t *b, uint32_t n_b,
                                   uint32_t *q_out, uint32_t *r_out,
                                   const bm_bigint_params *params,
                                   bm_bigint_info *info);

// Exact integer square root and optional remainder:
//   s_out^2 + r_out = a  with  0 <= r_out <= 2 * s_out.
// s_out has (n_a + 1) / 2 limbs; r_out (optional, may be NULL) has
// ((n_a + 1) / 2) + 1 limbs. Outputs may not overlap a or each other.
bm_status bm_cpu_bigint_isqrt_u32(const uint32_t *a, uint32_t n_a,
                                  uint32_t *s_out, uint32_t *r_out,
                                  const bm_bigint_params *params,
                                  bm_bigint_info *info);

// Exact batched fixed-width Montgomery modular exponentiation:
//   out[i] = a[i] ^ e[i] mod m[i]  for i in [0, batch),
// where n_limbs is 16 (512b), 32 (1024b), 64 (2048b), or 128 (4096b).
// Every modulus m[i] must be odd (m[i][0] & 1 == 1); any even or zero
// modulus returns BM_ERR_RANGE (m[i] == 1 yields 0; e[i] == 0 yields
// 1 mod m[i]). out may not overlap a, e, or m.
bm_status bm_cpu_bigint_modexp_u32(const uint32_t *a, const uint32_t *e,
                                   const uint32_t *m, uint32_t *out,
                                   uint32_t batch, uint32_t n_limbs,
                                   const bm_bigint_params *params,
                                   bm_bigint_info *info);

// Exact batched multi-word GCD and optional modular inverse:
//   g_out[i] = gcd(a[i], b[i])  for i in [0, batch),
//   inv_out[i] = a[i]^-1 mod b[i]  if inv_out != NULL, gcd == 1, and b[i] > 1
//              = 0                 otherwise.
// Supports n_limbs in [BM_BIGINT_GCD_MIN_LIMBS, BM_BIGINT_GCD_MAX_LIMBS]
// (128..1024 bits). gcd(0, 0) = 0, gcd(a, 0) = a, gcd(0, b) = b.
// Outputs may not overlap inputs or each other.
bm_status bm_cpu_bigint_gcd_u32(const uint32_t *a, const uint32_t *b,
                                uint32_t *g_out, uint32_t *inv_out,
                                uint32_t batch, uint32_t n_limbs,
                                const bm_bigint_params *params,
                                bm_bigint_info *info);

// Batched multi-word primality screening for n_limbs in [2, 32] (64..1024b):
//   out[i] = 1 if a[i] is prime / strong probable prime, 0 otherwise.
// When witnesses == 0: candidates < 2^64 use the exact deterministic 7-base
// Sinclair set {2, 325, 9375, 28178, 450775, 9780504, 1795265022}; wider
// candidates use the first 12 prime bases {2, 3, ..., 37}. When witnesses is
// in [1, BM_BIGINT_PRIME_MAX_WITNESSES], tests the first `witnesses` primes.
// Setting BM_BIGINT_FLAG_BPSW in params->flags appends the Selfridge Method A
// strong Lucas test. out has batch uint8_t bytes and may not overlap a.
bm_status bm_cpu_bigint_is_prime_u32(const uint32_t *a, uint8_t *out,
                                     uint32_t batch, uint32_t n_limbs,
                                     uint32_t witnesses,
                                     const bm_bigint_params *params,
                                     bm_bigint_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) BigInt Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_bigint bm_gpu_bigint;

// Buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an optional
// output (r_out, inv_out, summary) omitted.
typedef struct bm_bigint_buf {
    void *buf;
    size_t off;
} bm_bigint_buf;

// Creates a thread-safe Metal GPU / whole-machine BigInt engine. Either or
// both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_bigint_create(void *device, void *queue, bm_bigint_mode mode,
                               bm_gpu_bigint **out, char *message,
                               size_t message_size);

// Releases all resources owned by ctx. NULL is a no-op.
void bm_gpu_bigint_free(bm_gpu_bigint *ctx);

// Overrides the BM_BIGINT_HETERO GPU share in (0, 1), or restores adaptive
// per-shape calibration when gpu_frac == 0.0f. Values outside [0, 1) return
// BM_ERR_RANGE.
bm_status bm_gpu_bigint_set_split(bm_gpu_bigint *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets. Validate all bounds, overlaps, and pipeline capacities and
// pre-allocate all scratch BEFORE opening any compute encoder; recycle scratch
// via a per-slot MTLSharedEvent pool with zero completion handlers.
//
// Optional summary buffer (BM_BIGINT_SUMMARY_WORDS uint32_t words = 32 bytes):
//   [0] items (batch count, or 1 for divrem/isqrt)
//   [1] output limb width
//   [2] status code: 0 = BM_OK, 2 = BM_ERR_RANGE
//   [3] operation event/metric count (NTT N, Newton steps, window width,
//       coprime count, or prime count)
//   [4..7] 0
// Exact documented bytes written (verified by 0xA5 guard canaries):
//   - mul_u32_encode:      batch * (n_a + n_b) * 4 at out.off
//   - divrem_u32_encode:   n_a * 4 at q_out.off, n_b * 4 at r_out.off
//   - isqrt_u32_encode:    ((n_a + 1)/2) * 4 at s_out.off,
//                          (((n_a + 1)/2) + 1) * 4 at r_out.off if r_out.buf
//   - modexp_u32_encode:   batch * n_limbs * 4 at out.off
//   - gcd_u32_encode:      batch * n_limbs * 4 at g_out.off,
//                          batch * n_limbs * 4 at inv_out.off if inv_out.buf
//   - is_prime_u32_encode: batch bytes at out.off
//   - summary (if summary.buf != NULL): 32 bytes at summary.off

bm_status bm_gpu_bigint_mul_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                       bm_bigint_buf a, uint32_t n_a,
                                       bm_bigint_buf b, uint32_t n_b,
                                       bm_bigint_buf out, uint32_t batch,
                                       bm_bigint_buf summary);

bm_status bm_gpu_bigint_divrem_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                          bm_bigint_buf a, uint32_t n_a,
                                          bm_bigint_buf b, uint32_t n_b,
                                          bm_bigint_buf q_out,
                                          bm_bigint_buf r_out,
                                          bm_bigint_buf summary);

bm_status bm_gpu_bigint_isqrt_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                         bm_bigint_buf a, uint32_t n_a,
                                         bm_bigint_buf s_out,
                                         bm_bigint_buf r_out,
                                         bm_bigint_buf summary);

bm_status bm_gpu_bigint_modexp_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                          bm_bigint_buf a, bm_bigint_buf e,
                                          bm_bigint_buf m, bm_bigint_buf out,
                                          uint32_t batch, uint32_t n_limbs,
                                          bm_bigint_buf summary);

bm_status bm_gpu_bigint_gcd_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                       bm_bigint_buf a, bm_bigint_buf b,
                                       bm_bigint_buf g_out,
                                       bm_bigint_buf inv_out, uint32_t batch,
                                       uint32_t n_limbs,
                                       bm_bigint_buf summary);

bm_status bm_gpu_bigint_is_prime_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                            bm_bigint_buf a, bm_bigint_buf out,
                                            uint32_t batch, uint32_t n_limbs,
                                            uint32_t witnesses, uint32_t flags,
                                            bm_bigint_buf summary);

// Synchronous calls honoring ctx's configured bm_bigint_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on every active buffer
// slot under BM_BIGINT_CPU and BM_BIGINT_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate under BM_BIGINT_GPU and BM_BIGINT_AUTO (routing to
// GPU). BM_BIGINT_HETERO splits batched ops (mul batches, modexp, gcd,
// is_prime) on strict 128-byte cache-line-disjoint boundaries and splits large
// single-product 3-prime NTTs across GPU + CPU with warm-clock EMA calibration,
// CPU fallback when frac <= 0.0, and 64-call periodic recalibration.

bm_status bm_gpu_bigint_mul_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                uint32_t n_a, bm_bigint_buf b, uint32_t n_b,
                                bm_bigint_buf out, uint32_t batch,
                                const bm_bigint_params *params,
                                bm_bigint_info *info);

bm_status bm_gpu_bigint_divrem_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                   uint32_t n_a, bm_bigint_buf b, uint32_t n_b,
                                   bm_bigint_buf q_out, bm_bigint_buf r_out,
                                   const bm_bigint_params *params,
                                   bm_bigint_info *info);

bm_status bm_gpu_bigint_isqrt_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                  uint32_t n_a, bm_bigint_buf s_out,
                                  bm_bigint_buf r_out,
                                  const bm_bigint_params *params,
                                  bm_bigint_info *info);

bm_status bm_gpu_bigint_modexp_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                   bm_bigint_buf e, bm_bigint_buf m,
                                   bm_bigint_buf out, uint32_t batch,
                                   uint32_t n_limbs,
                                   const bm_bigint_params *params,
                                   bm_bigint_info *info);

bm_status bm_gpu_bigint_gcd_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                bm_bigint_buf b, bm_bigint_buf g_out,
                                bm_bigint_buf inv_out, uint32_t batch,
                                uint32_t n_limbs,
                                const bm_bigint_params *params,
                                bm_bigint_info *info);

bm_status bm_gpu_bigint_is_prime_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                     bm_bigint_buf out, uint32_t batch,
                                     uint32_t n_limbs, uint32_t witnesses,
                                     const bm_bigint_params *params,
                                     bm_bigint_info *info);

#ifdef __cplusplus
}
#endif

#endif
