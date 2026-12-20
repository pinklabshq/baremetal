// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_HOM_H
#define BAREMETAL_HOM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal homomorphic encryption engine over cyclotomic
// polynomial rings R_Q = Z_Q[X] / (X^N + 1) with multi-limb Residue Number
// System (RNS) chains of 50..60-bit NTT-friendly primes (q_j == 1 mod 2N,
// q_j < 2^60), spanning 10-core pure normal-mode ARM64 CPU (src/cpu_hom.c),
// 20-core runtime-compiled Metal GPU (src/gpu_hom.m, MTLMathModeSafe), and
// concurrent unified-memory GPU + CPU execution (BM_HOM_HETERO) with zero
// Apple compute frameworks inside libbaremetal:
//   1. Batched 64-bit Harvey lazy-reduction negacyclic RNS-NTT and INTT
//      (N in {64..65536}, L in [1, 32] Q limbs + K in [0, 32] P limbs).
//   2. RNS base conversion (FastBConv ModUp / ModDown) with exact 128-bit
//      accumulation and exact HPS/BEHZ reduction (unreduced, exact [0, Q),
//      or exact centered (-Q/2, Q/2]), plus single-CB CKKS rescaling.
//   3. Fused RLWE ciphertext multiplication + hybrid gadget key-switching
//      relinearization (with optional fused rescale) and negacyclic Galois
//      automorphism / cyclic slot rotation in NTT domain.
//   4. CKKS complex canonical embedding encode and decode (native IEEE double
//      on CPU; exact 72-bit triple-float Knuth TwoSum/TwoProd on Metal GPU
//      with direct IEEE-754 binary64 I/O) and Paterson-Stockmeyer BSGS
//      encrypted Chebyshev polynomial evaluation (degree <= 31).
//   5. Hoisted Baby-Step Giant-Step (Halevi-Shoup diagonal) encrypted
//      matrix-vector multiplication reusing a single hoisted ModUp across
//      all baby-step rotations.
//
// Memory layouts:
//   - RNS polynomial batch (B polynomials, M limbs, ring degree N):
//     flat uint64_t array of B * M * N words, limb j of item b at
//     ((b * M + j) * N + i) for i in [0, N).
//   - RLWE ciphertext batch (B ciphertexts, active level ell, ring degree N):
//     flat uint64_t array of B * 2 * ell * N words; item b holds c0 in
//     [0, ell * N) and c1 in [ell * N, 2 * ell * N), both in NTT domain.
//   - Hybrid gadget evaluation key (dnum digits, total M = L + K primes):
//     flat uint64_t array of dnum * 2 * M * N words; digit d holds evk0[d]
//     in [0, M * N) and evk1[d] in [M * N, 2 * M * N), limbs [0, L) for Q
//     and [L, L + K) for P, all in NTT domain.
//   - CKKS complex slots (B items, S = N / 2 complex slots):
//     flat double array of B * N doubles, interleaved [re_0, im_0, ...].

#define BM_HOM_MIN_N 64u
#define BM_HOM_MAX_N 65536u
#define BM_HOM_MAX_Q_LIMBS 32u
#define BM_HOM_MAX_P_LIMBS 32u
#define BM_HOM_MAX_TOTAL_LIMBS (BM_HOM_MAX_Q_LIMBS + BM_HOM_MAX_P_LIMBS)
#define BM_HOM_MAX_THREADS 16u
#define BM_HOM_MAX_POLY_DEG 31u
#define BM_HOM_MAX_BATCH 4096u
#define BM_HOM_MAX_BYTES ((uint64_t)1ull << 30)
#define BM_HOM_SUMMARY_WORDS 8u
#define BM_HOM_PRIME_MAX ((uint64_t)1ull << 60)

#define BM_HOM_FLAG_NONE 0u
// Exact reduction into [0, Q_src) in FastBConv (HPS/BEHZ + exact tie-break).
#define BM_HOM_FLAG_EXACT (1u << 0)
// Exact centered reduction into (-Q/2, Q/2] in FastBConv, or nearest-integer
// centered rescaling in rescale / mul_relin / bsgs_matvec.
#define BM_HOM_FLAG_CENTERED (1u << 1)
// Fuses CKKS rescaling (dropping top limb from level to level - 1) onto the
// output of mul_relin or bsgs_matvec.
#define BM_HOM_FLAG_RESCALE (1u << 2)
// Outputs NTT-domain RNS limbs from ckks_encode_f64.
#define BM_HOM_FLAG_NTT_OUT (1u << 3)
// Treats input RNS limbs as NTT-domain in ckks_decode_f64.
#define BM_HOM_FLAG_NTT_IN (1u << 4)

typedef enum bm_hom_mode {
    BM_HOM_AUTO = 0,
    BM_HOM_GPU = 1,
    BM_HOM_CPU = 2,
    BM_HOM_HETERO = 3
} bm_hom_mode;

// Ring and RNS chain descriptor passed to bm_hom_context_create.
typedef struct bm_hom_context_desc {
    uint32_t ring_dim;        // N: power of two in [64, 65536]
    uint32_t q_count;         // L: in [1, 32]
    uint32_t p_count;         // K: in [0, 32]
    uint32_t dnum;            // hybrid gadget digits: 0 -> auto, else [1, L]
    const uint64_t *q_primes; // L distinct primes < 2^60, q_j == 1 mod 2N
    const uint64_t *p_primes; // K distinct primes < 2^60, disjoint from Q
    double default_scale;     // default CKKS Delta (0.0 -> 2^45)
} bm_hom_context_desc;

// Opaque precomputed RNS-NTT, FastBConv, and CKKS embedding context.
// Thread-safe for concurrent read-only use across CPU and GPU calls.
typedef struct bm_hom_context bm_hom_context;

// Per-call execution controls. Passing NULL selects defaults (threads = 0,
// flags = 0). threads == 0 uses all performance cores; values above
// BM_HOM_MAX_THREADS return BM_ERR_RANGE.
typedef struct bm_hom_params {
    uint32_t threads;
    uint32_t flags;
} bm_hom_params;

// Optional diagnostics from synchronous calls. Pass NULL in timed loops to
// keep steady-state MTLSharedEvent spin waits without timestamp readbacks.
typedef struct bm_hom_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t out_level;
    uint32_t ops;
    double gpu_ns;
    double out_scale;
    uint64_t bytes_in;
    uint64_t bytes_out;
} bm_hom_info;

// ---------------------------------------------------------------------------
// Context Lifecycle, Prime Generation, and Pure Sizing Helpers
// ---------------------------------------------------------------------------

// Generates `count` distinct NTT-friendly primes q == 1 (mod 2 * ring_dim)
// strictly inside (2^(bit_width - 1), 2^bit_width) for bit_width in [20, 60],
// skipping any prime listed in avoid[0..avoid_count-1].
bm_status bm_hom_generate_primes(uint32_t ring_dim, uint32_t count,
                                 uint32_t bit_width, const uint64_t *avoid,
                                 uint32_t avoid_count, uint64_t *primes_out);

bm_status bm_hom_context_create(const bm_hom_context_desc *desc,
                                bm_hom_context **out, char *message,
                                size_t message_size);

void bm_hom_context_free(bm_hom_context *hom);

uint32_t bm_hom_context_ring_dim(const bm_hom_context *hom);
uint32_t bm_hom_context_q_count(const bm_hom_context *hom);
uint32_t bm_hom_context_p_count(const bm_hom_context *hom);
uint32_t bm_hom_context_dnum(const bm_hom_context *hom);
uint32_t bm_hom_context_digit_size(const bm_hom_context *hom);
uint64_t bm_hom_context_prime(const bm_hom_context *hom, uint32_t index);
double bm_hom_context_default_scale(const bm_hom_context *hom);

bm_status bm_hom_params_check(const bm_hom_params *params,
                              uint32_t allowed_flags);

// Returns the odd Galois element g in [1, 2*N - 1] implementing cyclic left
// rotation of the N/2 CKKS slots by `step` (step == 0 returns 1), or 0 if
// ring_dim is not a supported power of two. Complex conjugation uses 2*N - 1.
uint32_t bm_hom_galois_elt_for_step(uint32_t ring_dim, int32_t step);

// Evaluates output level and exact tracking scale for encrypted Chebyshev
// evaluation of `degree` starting from (`level`, `in_scale`). Returns 0 / 0.0
// if level is insufficient for degree.
uint32_t bm_hom_eval_poly_depth(uint32_t degree);
uint32_t bm_hom_eval_poly_out_level(uint32_t level, uint32_t degree);
double bm_hom_eval_poly_out_scale(const bm_hom_context *hom, uint32_t level,
                                  double in_scale, uint32_t degree);

// Deterministic RLWE key generation, encryption, and decryption helpers
// (seed-driven SplitMix64 ternary secret s in {-1, 0, 1}, centered binomial
// error e, uniform random a) for end-to-end cryptographic workflows and tests.
// `secret_ntt` holds (L + K) * N uint64_t words (NTT of s over Q union P).
bm_status bm_hom_keygen_secret(const bm_hom_context *hom, uint64_t seed,
                               uint64_t *secret_ntt);
bm_status bm_hom_keygen_relin(const bm_hom_context *hom,
                              const uint64_t *secret_ntt, uint64_t seed,
                              uint64_t *evk_relin);
bm_status bm_hom_keygen_rot(const bm_hom_context *hom,
                            const uint64_t *secret_ntt, uint32_t galois_elt,
                            uint64_t seed, uint64_t *evk_rot);
// Encrypts an NTT-domain RNS plaintext `pt_ntt` (level * N words) into
// `ct_out` (2 * level * N words). Passing zero_noise != 0 produces noiseless
// ciphertexts for exact algebraic checks; zero_noise == 0 adds realistic
// centered binomial noise (sigma ~ 3.2).
bm_status bm_hom_encrypt_rlwe(const bm_hom_context *hom,
                              const uint64_t *secret_ntt,
                              const uint64_t *pt_ntt, uint32_t level,
                              uint64_t seed, int zero_noise, uint64_t *ct_out);
// Decrypts `ct_in` (2 * level * N words in NTT domain) to `pt_ntt_out`
// (level * N words in NTT domain): c0 + c1 * s mod Q_level.
bm_status bm_hom_decrypt_rlwe(const bm_hom_context *hom,
                              const uint64_t *secret_ntt,
                              const uint64_t *ct_in, uint32_t level,
                              uint64_t *pt_ntt_out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64)
// Safe for concurrent callers sharing no outputs.
// ---------------------------------------------------------------------------

// 1. Batched 64-bit Harvey negacyclic RNS-NTT (inverse == 0) and INTT
// (inverse != 0) over primes [limb_start, limb_start + limb_count).
// Supports in-place (out == in) or disjoint out-of-place buffers.
bm_status bm_cpu_hom_ntt_u64(const bm_hom_context *hom, const uint64_t *in,
                             uint64_t *out, uint32_t batch,
                             uint32_t limb_start, uint32_t limb_count,
                             int inverse, const bm_hom_params *params,
                             bm_hom_info *info);

// 2A. RNS base conversion (FastBConv) from primes [src_start, src_start +
// src_count) to disjoint primes [dst_start, dst_start + dst_count) in
// coefficient domain. Flags: 0 (unreduced FastBConv), BM_HOM_FLAG_EXACT
// (unique [0, Q_src)), or BM_HOM_FLAG_CENTERED (unique (-Q_src/2, Q_src/2]).
bm_status bm_cpu_hom_bconv_u64(const bm_hom_context *hom, const uint64_t *in,
                               uint64_t *out, uint32_t batch,
                               uint32_t src_start, uint32_t src_count,
                               uint32_t dst_start, uint32_t dst_count,
                               const bm_hom_params *params, bm_hom_info *info);

// 2B. Exact CKKS rescaling (ModDown by top prime q_{level-1}) from NTT-domain
// level limbs to NTT-domain (level - 1) limbs (level >= 2). Setting
// BM_HOM_FLAG_CENTERED performs exact nearest-integer division; 0 performs
// exact floor division.
bm_status bm_cpu_hom_rescale_u64(const bm_hom_context *hom, const uint64_t *in,
                                 uint64_t *out, uint32_t batch, uint32_t level,
                                 const bm_hom_params *params,
                                 bm_hom_info *info);

// 3A. Fused homomorphic RLWE ciphertext multiplication + hybrid gadget
// key-switching relinearization. Setting BM_HOM_FLAG_RESCALE (with optional
// BM_HOM_FLAG_CENTERED) fuses rescaling to (level - 1) limbs.
bm_status bm_cpu_hom_mul_relin_u64(const bm_hom_context *hom,
                                   const uint64_t *ct_a, const uint64_t *ct_b,
                                   const uint64_t *evk_relin, uint64_t *ct_out,
                                   uint32_t batch, uint32_t level,
                                   const bm_hom_params *params,
                                   bm_hom_info *info);

// 3B. Homomorphic Galois automorphism + hybrid gadget key-switching rotation.
// galois_elt must be an odd integer in [1, 2*N - 1].
bm_status bm_cpu_hom_rotate_u64(const bm_hom_context *hom,
                                const uint64_t *ct_in, const uint64_t *evk_rot,
                                uint64_t *ct_out, uint32_t batch,
                                uint32_t level, uint32_t galois_elt,
                                const bm_hom_params *params, bm_hom_info *info);

// 4A. CKKS complex canonical embedding encode: packs B * (N/2) complex double
// slots into B integer RNS polynomials scaled by `scale` across `level` limbs.
// Outputs coefficient domain by default, or NTT domain with BM_HOM_FLAG_NTT_OUT.
bm_status bm_cpu_hom_ckks_encode_f64(const bm_hom_context *hom,
                                     const double *slots_re_im,
                                     uint64_t *pt_out, uint32_t batch,
                                     uint32_t level, double scale,
                                     const bm_hom_params *params,
                                     bm_hom_info *info);

// 4B. CKKS complex canonical embedding decode: unpacks B integer RNS
// polynomials across `level` limbs (coefficient domain, or NTT domain with
// BM_HOM_FLAG_NTT_IN) divided by `scale` into B * (N/2) complex double slots.
bm_status bm_cpu_hom_ckks_decode_f64(const bm_hom_context *hom,
                                     const uint64_t *pt_in,
                                     double *slots_re_im, uint32_t batch,
                                     uint32_t level, double scale,
                                     const bm_hom_params *params,
                                     bm_hom_info *info);

// 4C. Encrypted Chebyshev polynomial evaluation sum_{k=0}^{degree} a_k T_k(c)
// via Paterson-Stockmeyer baby-step giant-step decomposition (degree <= 31).
// Output has level bm_hom_eval_poly_out_level(level, degree) and exact scale
// bm_hom_eval_poly_out_scale(hom, level, in_scale, degree).
bm_status bm_cpu_hom_eval_poly_u64(const bm_hom_context *hom,
                                   const uint64_t *ct_in,
                                   const uint64_t *evk_relin,
                                   const double *cheb_coeffs, uint32_t degree,
                                   uint64_t *ct_out, uint32_t batch,
                                   uint32_t level, double in_scale,
                                   const bm_hom_params *params,
                                   bm_hom_info *info);

// 5. Hoisted Baby-Step Giant-Step (Halevi-Shoup diagonal) encrypted linear
// transformation y = sum_{k=0}^{d-1} D_k * rot_k(x). `pt_diags` holds
// `diag_count` pre-rotated NTT plaintexts (diag k rotated by -(k/n1)*n1),
// `evk_baby` holds (n1 - 1) rotation keys for steps 1..n1-1, and `evk_giant`
// holds (n2 - 1) rotation keys for steps n1, 2*n1, ..., (n2 - 1)*n1 where
// n2 = ceil(diag_count / n1). Setting BM_HOM_FLAG_RESCALE rescales ct_out to
// (level - 1) limbs.
bm_status bm_cpu_hom_bsgs_matvec_u64(const bm_hom_context *hom,
                                     const uint64_t *ct_in,
                                     const uint64_t *pt_diags,
                                     const uint64_t *evk_baby,
                                     const uint64_t *evk_giant,
                                     uint64_t *ct_out, uint32_t batch,
                                     uint32_t level, uint32_t diag_count,
                                     uint32_t baby_steps,
                                     const bm_hom_params *params,
                                     bm_hom_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) HE Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_hom bm_gpu_hom;

// Buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an optional
// buffer (summary, evk_baby when n1==1, evk_giant when n2==1) omitted.
typedef struct bm_hom_buf {
    void *buf;
    size_t off;
} bm_hom_buf;

bm_status bm_gpu_hom_create(void *device, void *queue, bm_hom_mode mode,
                            bm_gpu_hom **out, char *message,
                            size_t message_size);

void bm_gpu_hom_free(bm_gpu_hom *ctx);

// Overrides the BM_HOM_HETERO GPU share in (0, 1), or restores adaptive
// per-shape calibration when gpu_frac == 0.0f. Values outside [0, 1) return
// BM_ERR_RANGE.
bm_status bm_gpu_hom_set_split(bm_gpu_hom *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (guarded against 32-bit wraparound). Pre-allocate all scratch
// BEFORE opening any compute encoder and recycle scratch via a per-slot
// MTLSharedEvent pool with zero completion handlers.
//
// Optional summary buffer (BM_HOM_SUMMARY_WORDS uint32_t words = 32 bytes):
//   [0] items (batch count)
//   [1] output level / limb count
//   [2] status code: 0 = BM_OK, 1 = BM_ERR_NONFINITE, 2 = BM_ERR_RANGE
//   [3] operation metric (ring_dim, degree, or diag_count)
//   [4..7] 0

bm_status bm_gpu_hom_ntt_u64_encode(bm_gpu_hom *ctx, void *cb,
                                    const bm_hom_context *hom, bm_hom_buf in,
                                    bm_hom_buf out, uint32_t batch,
                                    uint32_t limb_start, uint32_t limb_count,
                                    int inverse, bm_hom_buf summary);

bm_status bm_gpu_hom_bconv_u64_encode(bm_gpu_hom *ctx, void *cb,
                                      const bm_hom_context *hom, bm_hom_buf in,
                                      bm_hom_buf out, uint32_t batch,
                                      uint32_t src_start, uint32_t src_count,
                                      uint32_t dst_start, uint32_t dst_count,
                                      uint32_t flags, bm_hom_buf summary);

bm_status bm_gpu_hom_rescale_u64_encode(bm_gpu_hom *ctx, void *cb,
                                        const bm_hom_context *hom,
                                        bm_hom_buf in, bm_hom_buf out,
                                        uint32_t batch, uint32_t level,
                                        uint32_t flags, bm_hom_buf summary);

bm_status bm_gpu_hom_mul_relin_u64_encode(bm_gpu_hom *ctx, void *cb,
                                          const bm_hom_context *hom,
                                          bm_hom_buf ct_a, bm_hom_buf ct_b,
                                          bm_hom_buf evk_relin,
                                          bm_hom_buf ct_out, uint32_t batch,
                                          uint32_t level, uint32_t flags,
                                          bm_hom_buf summary);

bm_status bm_gpu_hom_rotate_u64_encode(bm_gpu_hom *ctx, void *cb,
                                       const bm_hom_context *hom,
                                       bm_hom_buf ct_in, bm_hom_buf evk_rot,
                                       bm_hom_buf ct_out, uint32_t batch,
                                       uint32_t level, uint32_t galois_elt,
                                       bm_hom_buf summary);

bm_status bm_gpu_hom_ckks_encode_f64_encode(bm_gpu_hom *ctx, void *cb,
                                            const bm_hom_context *hom,
                                            bm_hom_buf slots_re_im,
                                            bm_hom_buf pt_out, uint32_t batch,
                                            uint32_t level, double scale,
                                            uint32_t flags, bm_hom_buf summary);

bm_status bm_gpu_hom_ckks_decode_f64_encode(bm_gpu_hom *ctx, void *cb,
                                            const bm_hom_context *hom,
                                            bm_hom_buf pt_in,
                                            bm_hom_buf slots_re_im,
                                            uint32_t batch, uint32_t level,
                                            double scale, uint32_t flags,
                                            bm_hom_buf summary);

bm_status bm_gpu_hom_eval_poly_u64_encode(bm_gpu_hom *ctx, void *cb,
                                          const bm_hom_context *hom,
                                          bm_hom_buf ct_in,
                                          bm_hom_buf evk_relin,
                                          const double *cheb_coeffs,
                                          uint32_t degree, bm_hom_buf ct_out,
                                          uint32_t batch, uint32_t level,
                                          double in_scale, bm_hom_buf summary);

bm_status bm_gpu_hom_bsgs_matvec_u64_encode(
    bm_gpu_hom *ctx, void *cb, const bm_hom_context *hom, bm_hom_buf ct_in,
    bm_hom_buf pt_diags, bm_hom_buf evk_baby, bm_hom_buf evk_giant,
    bm_hom_buf ct_out, uint32_t batch, uint32_t level, uint32_t diag_count,
    uint32_t baby_steps, uint32_t flags, bm_hom_buf summary);

// Synchronous calls honoring ctx's configured bm_hom_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on every active buffer
// slot under BM_HOM_CPU and BM_HOM_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate under BM_HOM_GPU and BM_HOM_AUTO (routing to GPU).

bm_status bm_gpu_hom_ntt_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                             bm_hom_buf in, bm_hom_buf out, uint32_t batch,
                             uint32_t limb_start, uint32_t limb_count,
                             int inverse, const bm_hom_params *params,
                             bm_hom_info *info);

bm_status bm_gpu_hom_bconv_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                               bm_hom_buf in, bm_hom_buf out, uint32_t batch,
                               uint32_t src_start, uint32_t src_count,
                               uint32_t dst_start, uint32_t dst_count,
                               const bm_hom_params *params, bm_hom_info *info);

bm_status bm_gpu_hom_rescale_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                 bm_hom_buf in, bm_hom_buf out, uint32_t batch,
                                 uint32_t level, const bm_hom_params *params,
                                 bm_hom_info *info);

bm_status bm_gpu_hom_mul_relin_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                   bm_hom_buf ct_a, bm_hom_buf ct_b,
                                   bm_hom_buf evk_relin, bm_hom_buf ct_out,
                                   uint32_t batch, uint32_t level,
                                   const bm_hom_params *params,
                                   bm_hom_info *info);

bm_status bm_gpu_hom_rotate_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                bm_hom_buf ct_in, bm_hom_buf evk_rot,
                                bm_hom_buf ct_out, uint32_t batch,
                                uint32_t level, uint32_t galois_elt,
                                const bm_hom_params *params, bm_hom_info *info);

bm_status bm_gpu_hom_ckks_encode_f64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                     bm_hom_buf slots_re_im, bm_hom_buf pt_out,
                                     uint32_t batch, uint32_t level,
                                     double scale, const bm_hom_params *params,
                                     bm_hom_info *info);

bm_status bm_gpu_hom_ckks_decode_f64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                     bm_hom_buf pt_in, bm_hom_buf slots_re_im,
                                     uint32_t batch, uint32_t level,
                                     double scale, const bm_hom_params *params,
                                     bm_hom_info *info);

bm_status bm_gpu_hom_eval_poly_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                   bm_hom_buf ct_in, bm_hom_buf evk_relin,
                                   const double *cheb_coeffs, uint32_t degree,
                                   bm_hom_buf ct_out, uint32_t batch,
                                   uint32_t level, double in_scale,
                                   const bm_hom_params *params,
                                   bm_hom_info *info);

bm_status bm_gpu_hom_bsgs_matvec_u64(
    bm_gpu_hom *ctx, const bm_hom_context *hom, bm_hom_buf ct_in,
    bm_hom_buf pt_diags, bm_hom_buf evk_baby, bm_hom_buf evk_giant,
    bm_hom_buf ct_out, uint32_t batch, uint32_t level, uint32_t diag_count,
    uint32_t baby_steps, const bm_hom_params *params, bm_hom_info *info);

#ifdef __cplusplus
}
#endif

#endif
