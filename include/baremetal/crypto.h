// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CRYPTO_H
#define BAREMETAL_CRYPTO_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal cryptography, authenticated encryption, Merkle
// hashing, and post-quantum / FHE negacyclic NTT engine across 10-core ARMv8.2
// Crypto + NEON CPU, runtime-compiled Metal GPU (MTLMathModeSafe), and
// unified-memory whole-machine execution.

#define BM_CRYPTO_MAX_THREADS 16u
#define BM_CRYPTO_AES256_KEY_BYTES 32u
#define BM_CRYPTO_AES_BLOCK_BYTES 16u
#define BM_CRYPTO_GCM_IV_BYTES 12u
#define BM_CRYPTO_GCM_TAG_BYTES 16u
#define BM_CRYPTO_CHACHA20_KEY_BYTES 32u
#define BM_CRYPTO_CHACHA20_NONCE_BYTES 12u
#define BM_CRYPTO_POLY1305_TAG_BYTES 16u
#define BM_CRYPTO_SHA256_DIGEST_BYTES 32u
#define BM_CRYPTO_KYBER_N 256u
#define BM_CRYPTO_KYBER_Q 3329u
#define BM_CRYPTO_NTT_U32_MIN_N 256u
#define BM_CRYPTO_NTT_U32_MAX_N 4096u

// Execution placement for bm_gpu_crypto.
typedef enum bm_crypto_mode {
    BM_CRYPTO_AUTO = 0,
    BM_CRYPTO_GPU = 1,
    BM_CRYPTO_CPU = 2,
    BM_CRYPTO_HETERO = 3
} bm_crypto_mode;

// Transform direction for negacyclic NTT / INTT.
typedef enum bm_crypto_ntt_dir {
    BM_CRYPTO_NTT_FORWARD = 0,
    BM_CRYPTO_NTT_INVERSE = 1
} bm_crypto_ntt_dir;

// Per-call execution controls. Passing NULL selects defaults (threads = 0,
// flags = 0). threads == 0 uses all performance cores; values above
// BM_CRYPTO_MAX_THREADS return BM_ERR_RANGE.
typedef struct bm_crypto_params {
    uint32_t threads;
    uint32_t flags;
} bm_crypto_params;

// Optional diagnostics returned by synchronous bm_gpu_crypto_* calls when
// info != NULL. Pass NULL on hot GPU paths to keep steady-state shared-event
// spin waits without timestamp readbacks.
typedef struct bm_crypto_info {
    double gpu_ns;
    uint64_t bytes_in;
    uint64_t bytes_out;
} bm_crypto_info;

// Descriptor for 32-bit prime negacyclic NTT over Z_q[X] / (X^n + 1).
// Requires power-of-two n in [256, 4096], odd prime q in [3, 2^31 - 1] with
// (2 * n) dividing (q - 1), and primitive (2 * n)-th root psi mod q such that
// psi^n == q - 1 (mod q).
typedef struct bm_crypto_ntt_u32_desc {
    uint32_t n;
    uint32_t q;
    uint32_t psi;
    uint32_t flags;
} bm_crypto_ntt_u32_desc;

// Pure descriptor, root-finding, sizing, and constant-time comparison helpers.
bm_status bm_crypto_params_check(const bm_crypto_params *params);
bm_status bm_crypto_ntt_u32_desc_check(const bm_crypto_ntt_u32_desc *desc);
bm_status bm_crypto_ntt_u32_desc_init(uint32_t n, uint32_t q, uint32_t psi,
                                      bm_crypto_ntt_u32_desc *out);
bm_status bm_crypto_ntt_u32_find_psi(uint32_t n, uint32_t q, uint32_t *psi_out);
uint64_t bm_crypto_merkle_node_count(uint64_t n_leaves);
int bm_crypto_ct_equal(const void *a, const void *b, size_t n_bytes);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core ARMv8.2 Crypto FEAT_AES/PMULL/SHA256 & NEON)
// ---------------------------------------------------------------------------

// Exact FIPS 197 + NIST SP 800-38A AES-256-CTR (128-bit big-endian counter
// increment). Supports exact in-place (in == out) or disjoint buffers.
bm_status bm_cpu_crypto_aes256_ctr(
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_AES_BLOCK_BYTES], const void *in, void *out,
    size_t n_bytes, const bm_crypto_params *params);

// Exact NIST SP 800-38D AES-256-GCM authenticated encryption (96-bit IV,
// arbitrary AAD and message lengths, 128-bit GHASH authentication tag).
bm_status bm_cpu_crypto_aes256_gcm_enc(
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], const void *aad, size_t aad_bytes,
    const void *pt, void *ct, size_t n_bytes,
    uint8_t tag_out[BM_CRYPTO_GCM_TAG_BYTES], const bm_crypto_params *params);

// Exact NIST SP 800-38D AES-256-GCM authenticated decryption. Verifies the
// 128-bit GHASH tag in constant time before writing plaintext; returns
// BM_ERR_ARG on forged tags without modifying pt.
bm_status bm_cpu_crypto_aes256_gcm_dec(
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], const void *aad, size_t aad_bytes,
    const void *ct, void *pt, size_t n_bytes,
    const uint8_t tag[BM_CRYPTO_GCM_TAG_BYTES], const bm_crypto_params *params);

// Exact RFC 8439 ChaCha20 stream cipher (32-byte key, 12-byte nonce,
// 32-bit initial block counter). Supports exact in-place or disjoint buffers.
bm_status bm_cpu_crypto_chacha20(
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], uint32_t counter,
    const void *in, void *out, size_t n_bytes, const bm_crypto_params *params);

// Exact RFC 8439 ChaCha20-Poly1305 AEAD encryption.
bm_status bm_cpu_crypto_chacha20_poly1305_enc(
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], const void *aad,
    size_t aad_bytes, const void *pt, void *ct, size_t n_bytes,
    uint8_t tag_out[BM_CRYPTO_POLY1305_TAG_BYTES],
    const bm_crypto_params *params);

// Exact RFC 8439 ChaCha20-Poly1305 AEAD decryption. Verifies the 128-bit
// Poly1305 tag in constant time before writing plaintext; returns BM_ERR_ARG
// on forged tags without modifying pt.
bm_status bm_cpu_crypto_chacha20_poly1305_dec(
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], const void *aad,
    size_t aad_bytes, const void *ct, void *pt, size_t n_bytes,
    const uint8_t tag[BM_CRYPTO_POLY1305_TAG_BYTES],
    const bm_crypto_params *params);

// Exact FIPS 180-4 parallel multi-buffer SHA-256 over batch contiguous
// messages of msg_bytes each, writing batch * 32 bytes to digests_out.
bm_status bm_cpu_crypto_sha256_batch(const void *msgs, uint64_t batch,
                                     size_t msg_bytes, uint8_t *digests_out,
                                     const bm_crypto_params *params);

// Exact complete binary FIPS 180-4 SHA-256 Merkle tree over power-of-two
// n_leaves chunks of leaf_bytes each. Always writes the 32-byte Merkle root to
// root_out. When nodes_out != NULL, also writes all (2 * n_leaves - 1) * 32
// bytes in 0-based heap order (node 0 = root, children of i at 2*i+1 and
// 2*i+2, leaves at [n_leaves - 1 .. 2 * n_leaves - 2]).
bm_status bm_cpu_crypto_merkle_sha256(
    const void *leaves, uint64_t n_leaves, size_t leaf_bytes,
    uint8_t root_out[BM_CRYPTO_SHA256_DIGEST_BYTES], uint8_t *nodes_out,
    const bm_crypto_params *params);

// Exact FIPS 203 ML-KEM (Kyber) batched 7-layer NTT / INTT (n = 256, q = 3329)
// with canonical outputs in [0, 3328]. Supports exact in-place or disjoint.
bm_status bm_cpu_crypto_ntt_kyber(const int16_t *in, int16_t *out,
                                  uint64_t batch, bm_crypto_ntt_dir dir,
                                  const bm_crypto_params *params);

// Exact FIPS 203 ML-KEM batched MultiplyNTTs (128 degree-2 ring multiplies
// mod X^2 - zeta_i per polynomial) with canonical outputs in [0, 3328].
bm_status bm_cpu_crypto_ntt_kyber_basemul(const int16_t *a, const int16_t *b,
                                          int16_t *out, uint64_t batch,
                                          const bm_crypto_params *params);

// Exact batched 32-bit prime negacyclic NTT / INTT over Z_q[X] / (X^n + 1)
// with canonical outputs in [0, q - 1]. Supports exact in-place or disjoint.
bm_status bm_cpu_crypto_ntt_u32(const bm_crypto_ntt_u32_desc *desc,
                                const uint32_t *in, uint32_t *out,
                                uint64_t batch, bm_crypto_ntt_dir dir,
                                const bm_crypto_params *params);

// Exact batched pointwise multiplication mod q in the 32-bit NTT domain.
bm_status bm_cpu_crypto_ntt_u32_pointmul(const bm_crypto_ntt_u32_desc *desc,
                                         const uint32_t *a, const uint32_t *b,
                                         uint32_t *out, uint64_t batch,
                                         const bm_crypto_params *params);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Crypto Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_crypto bm_gpu_crypto;

// Creates a thread-safe Metal GPU / whole-machine crypto context. Either or
// both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_crypto_create(void *device, void *queue, bm_crypto_mode mode,
                               bm_gpu_crypto **out, char *message,
                               size_t message_size);

// Releases all resources owned by ctx. NULL is a no-op.
void bm_gpu_crypto_free(bm_gpu_crypto *ctx);

// Overrides the GPU work fraction in (0, 1] for BM_CRYPTO_HETERO splits, or
// restores adaptive calibration when gpu_frac <= 0.0f.
bm_status bm_gpu_crypto_set_split(bm_gpu_crypto *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with element-aligned
// byte offsets (1-byte aligned for byte streams, 2-byte aligned for Kyber
// int16_t, 4-byte aligned for uint32_t NTT and valid_out). Recycle temporary
// scratch via a per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented output byte lengths (for canary / range verification):
//   - aes256_ctr_encode:              n_bytes at out_off
//   - aes256_gcm_enc_encode:          n_bytes at ct_off, 16 at tag_out_off
//   - aes256_gcm_dec_encode:          n_bytes at pt_off (only if valid == 1),
//                                     4 at valid_out_off (uint32_t 1 or 0)
//   - chacha20_encode:                n_bytes at out_off
//   - chacha20_poly1305_enc_encode:   n_bytes at ct_off, 16 at tag_out_off
//   - chacha20_poly1305_dec_encode:   n_bytes at pt_off (only if valid == 1),
//                                     4 at valid_out_off (uint32_t 1 or 0)
//   - sha256_batch_encode:            batch * 32 at digests_out_off
//   - merkle_sha256_encode:           32 at root_out_off,
//                                     (2*n_leaves - 1) * 32 at nodes_out_off
//                                     when nodes_out_buf != NULL
//   - ntt_kyber_encode:               batch * 512 at out_off
//   - ntt_kyber_basemul_encode:       batch * 512 at out_off
//   - ntt_u32_encode:                 batch * desc->n * 4 at out_off
//   - ntt_u32_pointmul_encode:        batch * desc->n * 4 at out_off

bm_status bm_gpu_crypto_aes256_ctr_encode(
    bm_gpu_crypto *ctx, void *cb,
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_AES_BLOCK_BYTES], void *in_buf, size_t in_off,
    void *out_buf, size_t out_off, size_t n_bytes);

bm_status bm_gpu_crypto_aes256_gcm_enc_encode(
    bm_gpu_crypto *ctx, void *cb,
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], void *aad_buf, size_t aad_off,
    size_t aad_bytes, void *pt_buf, size_t pt_off, void *ct_buf, size_t ct_off,
    size_t n_bytes, void *tag_out_buf, size_t tag_out_off);

bm_status bm_gpu_crypto_aes256_gcm_dec_encode(
    bm_gpu_crypto *ctx, void *cb,
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], void *aad_buf, size_t aad_off,
    size_t aad_bytes, void *ct_buf, size_t ct_off, void *pt_buf, size_t pt_off,
    size_t n_bytes, void *tag_buf, size_t tag_off, void *valid_out_buf,
    size_t valid_out_off);

bm_status bm_gpu_crypto_chacha20_encode(
    bm_gpu_crypto *ctx, void *cb,
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], uint32_t counter,
    void *in_buf, size_t in_off, void *out_buf, size_t out_off, size_t n_bytes);

bm_status bm_gpu_crypto_chacha20_poly1305_enc_encode(
    bm_gpu_crypto *ctx, void *cb,
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], void *aad_buf,
    size_t aad_off, size_t aad_bytes, void *pt_buf, size_t pt_off, void *ct_buf,
    size_t ct_off, size_t n_bytes, void *tag_out_buf, size_t tag_out_off);

bm_status bm_gpu_crypto_chacha20_poly1305_dec_encode(
    bm_gpu_crypto *ctx, void *cb,
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], void *aad_buf,
    size_t aad_off, size_t aad_bytes, void *ct_buf, size_t ct_off, void *pt_buf,
    size_t pt_off, size_t n_bytes, void *tag_buf, size_t tag_off,
    void *valid_out_buf, size_t valid_out_off);

bm_status bm_gpu_crypto_sha256_batch_encode(
    bm_gpu_crypto *ctx, void *cb, void *msgs_buf, size_t msgs_off,
    uint64_t batch, size_t msg_bytes, void *digests_out_buf,
    size_t digests_out_off);

bm_status bm_gpu_crypto_merkle_sha256_encode(
    bm_gpu_crypto *ctx, void *cb, void *leaves_buf, size_t leaves_off,
    uint64_t n_leaves, size_t leaf_bytes, void *root_out_buf,
    size_t root_out_off, void *nodes_out_buf, size_t nodes_out_off);

bm_status bm_gpu_crypto_ntt_kyber_encode(bm_gpu_crypto *ctx, void *cb,
                                         void *in_buf, size_t in_off,
                                         void *out_buf, size_t out_off,
                                         uint64_t batch, bm_crypto_ntt_dir dir);

bm_status bm_gpu_crypto_ntt_kyber_basemul_encode(bm_gpu_crypto *ctx, void *cb,
                                                 void *a_buf, size_t a_off,
                                                 void *b_buf, size_t b_off,
                                                 void *out_buf, size_t out_off,
                                                 uint64_t batch);

bm_status bm_gpu_crypto_ntt_u32_encode(bm_gpu_crypto *ctx, void *cb,
                                       const bm_crypto_ntt_u32_desc *desc,
                                       void *in_buf, size_t in_off,
                                       void *out_buf, size_t out_off,
                                       uint64_t batch, bm_crypto_ntt_dir dir);

bm_status bm_gpu_crypto_ntt_u32_pointmul_encode(
    bm_gpu_crypto *ctx, void *cb, const bm_crypto_ntt_u32_desc *desc,
    void *a_buf, size_t a_off, void *b_buf, size_t b_off, void *out_buf,
    size_t out_off, uint64_t batch);

// Synchronous operations honoring ctx's configured bm_crypto_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_CRYPTO_CPU and BM_CRYPTO_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_CRYPTO_GPU and BM_CRYPTO_AUTO
// (routing to GPU). Thread-safe across concurrent callers sharing ctx.

bm_status bm_gpu_crypto_aes256_ctr(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_AES_BLOCK_BYTES], void *in_buf, void *out_buf,
    size_t n_bytes, const bm_crypto_params *params, bm_crypto_info *info);

bm_status bm_gpu_crypto_aes256_gcm_enc(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], void *aad_buf, size_t aad_bytes,
    void *pt_buf, void *ct_buf, size_t n_bytes,
    uint8_t tag_out[BM_CRYPTO_GCM_TAG_BYTES], const bm_crypto_params *params,
    bm_crypto_info *info);

bm_status bm_gpu_crypto_aes256_gcm_dec(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], void *aad_buf, size_t aad_bytes,
    void *ct_buf, void *pt_buf, size_t n_bytes,
    const uint8_t tag[BM_CRYPTO_GCM_TAG_BYTES], const bm_crypto_params *params,
    bm_crypto_info *info);

bm_status bm_gpu_crypto_chacha20(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], uint32_t counter,
    void *in_buf, void *out_buf, size_t n_bytes, const bm_crypto_params *params,
    bm_crypto_info *info);

bm_status bm_gpu_crypto_chacha20_poly1305_enc(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], void *aad_buf,
    size_t aad_bytes, void *pt_buf, void *ct_buf, size_t n_bytes,
    uint8_t tag_out[BM_CRYPTO_POLY1305_TAG_BYTES],
    const bm_crypto_params *params, bm_crypto_info *info);

bm_status bm_gpu_crypto_chacha20_poly1305_dec(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], void *aad_buf,
    size_t aad_bytes, void *ct_buf, void *pt_buf, size_t n_bytes,
    const uint8_t tag[BM_CRYPTO_POLY1305_TAG_BYTES],
    const bm_crypto_params *params, bm_crypto_info *info);

bm_status bm_gpu_crypto_sha256_batch(bm_gpu_crypto *ctx, void *msgs_buf,
                                     uint64_t batch, size_t msg_bytes,
                                     void *digests_out_buf,
                                     const bm_crypto_params *params,
                                     bm_crypto_info *info);

bm_status bm_gpu_crypto_merkle_sha256(
    bm_gpu_crypto *ctx, void *leaves_buf, uint64_t n_leaves, size_t leaf_bytes,
    uint8_t root_out[BM_CRYPTO_SHA256_DIGEST_BYTES], void *nodes_out_buf,
    const bm_crypto_params *params, bm_crypto_info *info);

bm_status bm_gpu_crypto_ntt_kyber(bm_gpu_crypto *ctx, void *in_buf,
                                  void *out_buf, uint64_t batch,
                                  bm_crypto_ntt_dir dir,
                                  const bm_crypto_params *params,
                                  bm_crypto_info *info);

bm_status bm_gpu_crypto_ntt_kyber_basemul(bm_gpu_crypto *ctx, void *a_buf,
                                          void *b_buf, void *out_buf,
                                          uint64_t batch,
                                          const bm_crypto_params *params,
                                          bm_crypto_info *info);

bm_status bm_gpu_crypto_ntt_u32(bm_gpu_crypto *ctx,
                                const bm_crypto_ntt_u32_desc *desc,
                                void *in_buf, void *out_buf, uint64_t batch,
                                bm_crypto_ntt_dir dir,
                                const bm_crypto_params *params,
                                bm_crypto_info *info);

bm_status bm_gpu_crypto_ntt_u32_pointmul(bm_gpu_crypto *ctx,
                                         const bm_crypto_ntt_u32_desc *desc,
                                         void *a_buf, void *b_buf,
                                         void *out_buf, uint64_t batch,
                                         const bm_crypto_params *params,
                                         bm_crypto_info *info);

#ifdef __cplusplus
}
#endif

#endif
