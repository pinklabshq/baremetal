// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_POLY_H
#define BAREMETAL_POLY_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal computer algebra and fast polynomial engine spanning
// 10-core pure normal-mode ARM64 CPU (src/cpu_poly.c), 20-core runtime-compiled
// Metal GPU (src/gpu_poly.m, MTLMathModeSafe), and concurrent unified-memory
// GPU + CPU execution (BM_POLY_HETERO) with zero Apple compute frameworks
// inside libbaremetal:
//   1. Batched and giant 64-bit Harvey/Montgomery cyclic NTT polynomial
//      multiplication C(x) = A(x) * B(x) mod p and cyclic-wrap Newton
//      power-series inversion B(x) = A(x)^-1 mod (x^n, p) over any validated
//      NTT-friendly prime p = k * 2^s + 1 < 2^60, up to degree 2^20.
//   2. Single-command-buffer fast Euclidean polynomial division and remainder
//      A(x) = Q(x) * B(x) + R(x) mod p (deg R < deg B) via Sieveking-Kung
//      Newton reciprocal reduction with leading-zero trimming and zero-divisor
//      rejection (BM_ERR_RANGE).
//   3. Subproduct-tree O((N + M) log^2 M) fast multipoint evaluation via
//      Bostan-Lecerf-Schost transposed middle-product evaluation tree (single
//      root inversion, zero internal divisions) for arbitrary point sets.
//   4. Single-command-buffer O(N log^2 N) fast Lagrange interpolation via
//      subproduct tree, formal derivative multipoint evaluation, duplicate-node
//      detection (BM_ERR_RANGE), Montgomery batch inversion, and bottom-up
//      recombination.
//   5. Batched extended polynomial GCD and Half-GCD computing monic
//      G(x) = gcd(A(x), B(x)) and optional Bezout cofactors U(x), V(x)
//      satisfying U(x) * A(x) + V(x) * B(x) = G(x) mod p.
//   6. Batched and high-degree (d in [1, 512]) parallel Aberth-Ehrlich complex
//      polynomial root-finder with Bini convex-hull starting circles,
//      overflow-free reciprocal-Horner evaluation (double on CPU, compensated
//      48-bit double-float on Metal GPU under MTLMathModeSafe), direct / scale
//      normalization across [1e-30, 1e30], and canonical (re, im) root sorting.
//
// Memory layouts:
//   - Modular polynomials over F_p (uint64_t): little-endian coefficient order
//     (coeff[0] is constant term x^0). In a batch of B polynomials of length L,
//     item b occupies [b * L, (b + 1) * L). Inputs may be arbitrary uint64_t
//     and are reduced mod p; outputs are canonical residues in [0, p).
//   - Euclidean divrem outputs: q_out has len_a words per batch item and r_out
//     has len_b words per batch item, zero-padded above true degree.
//   - Extended GCD outputs: g_out has max(len_a, len_b) words per batch item,
//     optional u_out has len_b words, optional v_out has len_a words, zero-
//     padded above true degree.
//   - Complex root-finding (float): when BM_POLY_FLAG_REAL_COEFFS is clear,
//     coeffs has batch * 2 * (deg + 1) interleaved [re, im] floats; when set,
//     coeffs has batch * (deg + 1) real floats. roots_out always has
//     batch * 2 * deg interleaved [re, im] floats sorted canonically by
//     (re, im) with -0.0f normalized to +0.0f.

#define BM_POLY_MAX_THREADS 16u
#define BM_POLY_PRIME_MIN 17ull
#define BM_POLY_PRIME_MAX ((uint64_t)1ull << 60)
#define BM_POLY_MAX_DEG (1u << 20)
#define BM_POLY_MAX_NTT_LEN (1u << 22)
#define BM_POLY_MAX_DIVREM_N (1u << 20)
#define BM_POLY_MAX_EVAL_N (1u << 18)
#define BM_POLY_MAX_INTERP_N (1u << 18)
#define BM_POLY_MAX_GCD_N (1u << 16)
#define BM_POLY_MAX_ROOTS_DEG 512u
#define BM_POLY_MAX_BATCH (1u << 20)
#define BM_POLY_MAX_ROOTS_ITERS 4096u
#define BM_POLY_DEFAULT_ROOTS_ITERS 256u
#define BM_POLY_DEFAULT_ROOTS_TOL 1e-6f
#define BM_POLY_MAX_BYTES ((uint64_t)1ull << 30)
#define BM_POLY_SUMMARY_WORDS 8u

#define BM_POLY_FLAG_NONE 0u
// Treats input coefficients to poly_roots_f32 as real float[deg + 1] instead
// of interleaved complex float[2 * (deg + 1)].
#define BM_POLY_FLAG_REAL_COEFFS (1u << 0)

typedef enum bm_poly_mode {
    BM_POLY_AUTO = 0,
    BM_POLY_GPU = 1,
    BM_POLY_CPU = 2,
    BM_POLY_HETERO = 3
} bm_poly_mode;

// Opaque precomputed prime arithmetic and NTT context.
// Thread-safe for concurrent read-only use across CPU and GPU calls.
typedef struct bm_poly_context bm_poly_context;

// Per-call execution controls. Passing NULL selects defaults (threads = 0,
// flags = 0, max_iters = 0 -> 256, tol = 0.0f -> 1e-6f).
typedef struct bm_poly_params {
    uint32_t threads;
    uint32_t flags;
    uint32_t max_iters;
    float tol;
} bm_poly_params;

// Optional diagnostics from synchronous calls. Pass NULL in timed loops to
// keep steady-state MTLSharedEvent spin waits without timestamp readbacks.
typedef struct bm_poly_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t steps;
    uint32_t extra;
    double gpu_ns;
    double max_err;
    uint64_t bytes_in;
    uint64_t bytes_out;
} bm_poly_info;

// ---------------------------------------------------------------------------
// Prime Validation, NTT Context Lifecycle, and Pure Sizing Helpers
// ---------------------------------------------------------------------------

// Exact deterministic 64-bit Miller-Rabin primality test (7 Sinclair bases).
// Returns 1 if n is prime, 0 otherwise.
int bm_poly_is_prime_u64(uint64_t n);

// Validates that prime is an odd prime in [BM_POLY_PRIME_MIN, BM_POLY_PRIME_MAX)
// and that min_ntt_len (when non-zero, must be a power of two <=
// BM_POLY_MAX_NTT_LEN) divides (prime - 1). Returns BM_OK, BM_ERR_ARG, or
// BM_ERR_RANGE.
bm_status bm_poly_validate_prime(uint64_t prime, uint32_t min_ntt_len);

// Generates an NTT-friendly prime p = k * 2^s + 1 strictly inside
// (2^(bit_width - 1), 2^bit_width) for bit_width in [20, 60] such that
// min_ntt_len divides (p - 1).
bm_status bm_poly_generate_prime(uint32_t bit_width, uint32_t min_ntt_len,
                                 uint64_t *prime_out);

// Creates a reusable NTT context for `prime` supporting transform lengths up
// to `max_ntt_len` (power of two in [64, BM_POLY_MAX_NTT_LEN]; 0 selects the
// largest power of two dividing prime - 1 capped at BM_POLY_MAX_NTT_LEN).
bm_status bm_poly_context_create(uint64_t prime, uint32_t max_ntt_len,
                                 bm_poly_context **out, char *message,
                                 size_t message_size);

void bm_poly_context_free(bm_poly_context *pctx);

uint64_t bm_poly_context_prime(const bm_poly_context *pctx);
uint32_t bm_poly_context_max_ntt_len(const bm_poly_context *pctx);
uint64_t bm_poly_context_primitive_root(const bm_poly_context *pctx);

bm_status bm_poly_params_check(const bm_poly_params *params,
                               uint32_t allowed_flags, int is_roots);

uint32_t bm_poly_mul_out_len(uint32_t len_a, uint32_t len_b);
uint32_t bm_poly_gcd_out_len(uint32_t len_a, uint32_t len_b);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64)
// Safe for concurrent callers sharing no outputs.
// ---------------------------------------------------------------------------

// 1A. Batched and giant 64-bit Harvey/Montgomery NTT polynomial multiplication:
//   out[i] = a[i] * b[i] mod p  for i in [0, batch).
// a has batch * len_a words, b has batch * len_b words, out has
// batch * (len_a + len_b - 1) words. b may equal a when len_b == len_a.
bm_status bm_cpu_poly_mul_mod_u64(const bm_poly_context *pctx,
                                  const uint64_t *a, uint32_t len_a,
                                  const uint64_t *b, uint32_t len_b,
                                  uint64_t *out, uint32_t batch,
                                  const bm_poly_params *params,
                                  bm_poly_info *info);

// 1B. Batched and giant Newton power-series reciprocal:
//   out[i] = a[i]^-1 mod (x^n_out, p)  for i in [0, batch).
// a has batch * len_a words, out has batch * n_out words.
// Returns BM_ERR_RANGE if any batch item has a[i][0] == 0 (mod p).
bm_status bm_cpu_poly_inv_mod_u64(const bm_poly_context *pctx,
                                  const uint64_t *a, uint32_t len_a,
                                  uint32_t n_out, uint64_t *out, uint32_t batch,
                                  const bm_poly_params *params,
                                  bm_poly_info *info);

// 2. Fast Euclidean polynomial division and remainder:
//   a[i] = q_out[i] * b[i] + r_out[i] mod p,  deg(r_out[i]) < deg(b[i]).
// q_out has batch * len_a words, r_out has batch * len_b words.
// Returns BM_ERR_RANGE if any divisor b[i] is identically zero mod p.
bm_status bm_cpu_poly_divrem_mod_u64(const bm_poly_context *pctx,
                                     const uint64_t *a, uint32_t len_a,
                                     const uint64_t *b, uint32_t len_b,
                                     uint64_t *q_out, uint64_t *r_out,
                                     uint32_t batch,
                                     const bm_poly_params *params,
                                     bm_poly_info *info);

// 3. Subproduct-tree O((N + M) log^2 M) fast multipoint evaluation:
//   out[i * n_points + j] = P_i(points[i * n_points + j]) mod p.
// poly has batch * len_poly words, points and out have batch * n_points words.
bm_status bm_cpu_poly_eval_mod_u64(const bm_poly_context *pctx,
                                   const uint64_t *poly, uint32_t len_poly,
                                   const uint64_t *points, uint32_t n_points,
                                   uint64_t *out, uint32_t batch,
                                   const bm_poly_params *params,
                                   bm_poly_info *info);

// 4. Fast O(N log^2 N) Lagrange interpolation:
//   reconstructs unique degree-<n polynomial P_i with P_i(x_{i,j}) = y_{i,j}.
// x, y, and out each have batch * n words.
// Returns BM_ERR_RANGE if any batch item has duplicate x nodes mod p.
bm_status bm_cpu_poly_interp_mod_u64(const bm_poly_context *pctx,
                                     const uint64_t *x, const uint64_t *y,
                                     uint32_t n, uint64_t *out, uint32_t batch,
                                     const bm_poly_params *params,
                                     bm_poly_info *info);

// 5. Batched extended polynomial GCD and Half-GCD:
//   g_out[i] = monic gcd(a[i], b[i]) mod p (0 if a[i] == b[i] == 0),
//   and when u_out / v_out are non-NULL: u_out[i] * a[i] + v_out[i] * b[i]
//   == g_out[i] mod p.
// g_out has batch * max(len_a, len_b) words; optional u_out has batch * len_b
// words; optional v_out has batch * len_a words.
bm_status bm_cpu_poly_gcd_mod_u64(const bm_poly_context *pctx,
                                  const uint64_t *a, uint32_t len_a,
                                  const uint64_t *b, uint32_t len_b,
                                  uint64_t *g_out, uint64_t *u_out,
                                  uint64_t *v_out, uint32_t batch,
                                  const bm_poly_params *params,
                                  bm_poly_info *info);

// 6. Batched and high-degree parallel Aberth-Ehrlich complex root-finder:
//   computes all `deg` complex roots (deg in [1, 512]) of `batch` real or
//   complex polynomials, sorted canonically by (re, im).
// Returns BM_ERR_NONFINITE if any input coefficient is NaN/Inf (strictly
// prioritized over BM_ERR_RANGE if any leading coefficient a_d == 0).
bm_status bm_cpu_poly_roots_f32(const float *coeffs, uint32_t deg,
                                uint32_t batch, float *roots_out,
                                const bm_poly_params *params,
                                bm_poly_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Polynomial Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_poly bm_gpu_poly;

// Buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an optional
// buffer (u_out, v_out, summary) omitted.
typedef struct bm_poly_buf {
    void *buf;
    size_t off;
} bm_poly_buf;

bm_status bm_gpu_poly_create(void *device, void *queue, bm_poly_mode mode,
                             bm_gpu_poly **out, char *message,
                             size_t message_size);

void bm_gpu_poly_free(bm_gpu_poly *ctx);

// Overrides the BM_POLY_HETERO GPU share in (0, 1), or restores adaptive
// per-shape calibration when gpu_frac == 0.0f. Values outside [0, 1) return
// BM_ERR_RANGE.
bm_status bm_gpu_poly_set_split(bm_gpu_poly *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (guarded against 32-bit wraparound). Validate all bounds,
// overlaps, and capacities and pre-allocate all scratch and cached context
// buffers BEFORE opening any compute encoder; recycle scratch via a per-slot
// MTLSharedEvent pool with zero completion handlers.
//
// Optional summary buffer (BM_POLY_SUMMARY_WORDS uint32_t words = 32 bytes):
//   [0] items (batch count)
//   [1] output length / degree
//   [2] status code: 0 = BM_OK, 1 = BM_ERR_NONFINITE, 2 = BM_ERR_RANGE
//   [3] operation metric (NTT length, Newton steps, tree levels, or max iters)
//   [4..7] 0

bm_status bm_gpu_poly_mul_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                         const bm_poly_context *pctx,
                                         bm_poly_buf a, uint32_t len_a,
                                         bm_poly_buf b, uint32_t len_b,
                                         bm_poly_buf out, uint32_t batch,
                                         bm_poly_buf summary);

bm_status bm_gpu_poly_inv_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                         const bm_poly_context *pctx,
                                         bm_poly_buf a, uint32_t len_a,
                                         uint32_t n_out, bm_poly_buf out,
                                         uint32_t batch, bm_poly_buf summary);

bm_status bm_gpu_poly_divrem_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                            const bm_poly_context *pctx,
                                            bm_poly_buf a, uint32_t len_a,
                                            bm_poly_buf b, uint32_t len_b,
                                            bm_poly_buf q_out,
                                            bm_poly_buf r_out, uint32_t batch,
                                            bm_poly_buf summary);

bm_status bm_gpu_poly_eval_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                          const bm_poly_context *pctx,
                                          bm_poly_buf poly, uint32_t len_poly,
                                          bm_poly_buf points, uint32_t n_points,
                                          bm_poly_buf out, uint32_t batch,
                                          bm_poly_buf summary);

bm_status bm_gpu_poly_interp_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                            const bm_poly_context *pctx,
                                            bm_poly_buf x, bm_poly_buf y,
                                            uint32_t n, bm_poly_buf out,
                                            uint32_t batch,
                                            bm_poly_buf summary);

bm_status bm_gpu_poly_gcd_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                         const bm_poly_context *pctx,
                                         bm_poly_buf a, uint32_t len_a,
                                         bm_poly_buf b, uint32_t len_b,
                                         bm_poly_buf g_out, bm_poly_buf u_out,
                                         bm_poly_buf v_out, uint32_t batch,
                                         bm_poly_buf summary);

bm_status bm_gpu_poly_roots_f32_encode(bm_gpu_poly *ctx, void *cb,
                                       bm_poly_buf coeffs, uint32_t deg,
                                       uint32_t batch, bm_poly_buf roots_out,
                                       uint32_t flags, uint32_t max_iters,
                                       float tol, bm_poly_buf summary);

// Synchronous calls honoring ctx's configured bm_poly_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on every active buffer
// slot under BM_POLY_CPU and BM_POLY_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate under BM_POLY_GPU and BM_POLY_AUTO (routing to GPU).

bm_status bm_gpu_poly_mul_mod_u64(bm_gpu_poly *ctx, const bm_poly_context *pctx,
                                  bm_poly_buf a, uint32_t len_a, bm_poly_buf b,
                                  uint32_t len_b, bm_poly_buf out,
                                  uint32_t batch, const bm_poly_params *params,
                                  bm_poly_info *info);

bm_status bm_gpu_poly_inv_mod_u64(bm_gpu_poly *ctx, const bm_poly_context *pctx,
                                  bm_poly_buf a, uint32_t len_a, uint32_t n_out,
                                  bm_poly_buf out, uint32_t batch,
                                  const bm_poly_params *params,
                                  bm_poly_info *info);

bm_status bm_gpu_poly_divrem_mod_u64(bm_gpu_poly *ctx,
                                     const bm_poly_context *pctx, bm_poly_buf a,
                                     uint32_t len_a, bm_poly_buf b,
                                     uint32_t len_b, bm_poly_buf q_out,
                                     bm_poly_buf r_out, uint32_t batch,
                                     const bm_poly_params *params,
                                     bm_poly_info *info);

bm_status bm_gpu_poly_eval_mod_u64(bm_gpu_poly *ctx,
                                   const bm_poly_context *pctx,
                                   bm_poly_buf poly, uint32_t len_poly,
                                   bm_poly_buf points, uint32_t n_points,
                                   bm_poly_buf out, uint32_t batch,
                                   const bm_poly_params *params,
                                   bm_poly_info *info);

bm_status bm_gpu_poly_interp_mod_u64(bm_gpu_poly *ctx,
                                     const bm_poly_context *pctx, bm_poly_buf x,
                                     bm_poly_buf y, uint32_t n, bm_poly_buf out,
                                     uint32_t batch,
                                     const bm_poly_params *params,
                                     bm_poly_info *info);

bm_status bm_gpu_poly_gcd_mod_u64(bm_gpu_poly *ctx, const bm_poly_context *pctx,
                                  bm_poly_buf a, uint32_t len_a, bm_poly_buf b,
                                  uint32_t len_b, bm_poly_buf g_out,
                                  bm_poly_buf u_out, bm_poly_buf v_out,
                                  uint32_t batch, const bm_poly_params *params,
                                  bm_poly_info *info);

bm_status bm_gpu_poly_roots_f32(bm_gpu_poly *ctx, bm_poly_buf coeffs,
                                uint32_t deg, uint32_t batch,
                                bm_poly_buf roots_out,
                                const bm_poly_params *params,
                                bm_poly_info *info);

#ifdef __cplusplus
}
#endif

#endif
