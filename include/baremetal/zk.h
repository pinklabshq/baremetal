// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_ZK_H
#define BAREMETAL_ZK_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal 256-bit BN254 (alt_bn128) prime-field Montgomery
// arithmetic (Fq & Fr), cyclic NTT / INTT, G1 signed-window Pippenger
// multi-scalar multiplication, and t = 3 Poseidon2 algebraic hash & binary
// Merkle tree engine across 10-core ARM64 CPU, runtime-compiled Metal GPU
// (MTLMathModeSafe), and unified-memory whole-machine execution.

#define BM_ZK_MAX_THREADS 16u
#define BM_ZK_FE_BYTES 32u
#define BM_ZK_G1_AFFINE_BYTES 64u
#define BM_ZK_NTT_MAX_N 1048576u
#define BM_ZK_POSEIDON2_WIDTH 3u
#define BM_ZK_POSEIDON2_EXT_STEPS 8u
#define BM_ZK_POSEIDON2_INT_STEPS 56u

// 256-bit unsigned integer / prime-field element in little-endian 4x64-bit
// limb order (limb[0] is the least significant 64-bit word).
typedef struct bm_zk_fe256 {
    uint64_t limb[4];
} bm_zk_fe256;

// Canonical affine point (x, y) on BN254 G1: y^2 = x^3 + 3 over Fq.
// Coordinates x and y are canonical standard-form elements in [0, p - 1].
// Because x^3 + 3 == 0 has no root in BN254 Fq, (x, y) == (0, 0) uniquely
// represents the point at infinity O.
typedef struct bm_zk_g1_affine {
    bm_zk_fe256 x;
    bm_zk_fe256 y;
} bm_zk_g1_affine;

// Execution placement for bm_gpu_zk.
typedef enum bm_zk_mode {
    BM_ZK_AUTO = 0,
    BM_ZK_GPU = 1,
    BM_ZK_CPU = 2,
    BM_ZK_HETERO = 3
} bm_zk_mode;

// Transform direction for cyclic BN254 Fr NTT / INTT.
typedef enum bm_zk_ntt_dir {
    BM_ZK_NTT_FORWARD = 0,
    BM_ZK_NTT_INVERSE = 1
} bm_zk_ntt_dir;

// Per-call execution controls. Passing NULL selects defaults (threads = 0,
// flags = 0). threads == 0 uses all performance cores; values above
// BM_ZK_MAX_THREADS return BM_ERR_RANGE.
typedef struct bm_zk_params {
    uint32_t threads;
    uint32_t flags;
} bm_zk_params;

// Optional diagnostics returned by synchronous bm_gpu_zk_* calls when
// info != NULL. Pass NULL on hot GPU paths to keep steady-state shared-event
// spin waits without timestamp readbacks.
typedef struct bm_zk_info {
    double gpu_ns;
    uint64_t bytes_in;
    uint64_t bytes_out;
} bm_zk_info;

// ---------------------------------------------------------------------------
// Pure Validation, Sizing, Field (Fr & Fq), G1, and Poseidon2 Scalar Helpers
// ---------------------------------------------------------------------------

bm_status bm_zk_params_check(const bm_zk_params *params);
uint64_t bm_zk_merkle_node_count(uint64_t n_leaves);

// BN254 scalar field Fr (r = 0x30644e72e131a029b85045b68181585d
//                             2833e84879b9709143e1f593f0000001, R = 2^256).
void bm_zk_fr_modulus(bm_zk_fe256 *out);
void bm_zk_fr_mont_one(bm_zk_fe256 *out);
int bm_zk_fr_is_canonical(const bm_zk_fe256 *a);
void bm_zk_fr_to_mont(const bm_zk_fe256 *a, bm_zk_fe256 *out);
void bm_zk_fr_from_mont(const bm_zk_fe256 *a, bm_zk_fe256 *out);
void bm_zk_fr_add(const bm_zk_fe256 *a, const bm_zk_fe256 *b, bm_zk_fe256 *out);
void bm_zk_fr_sub(const bm_zk_fe256 *a, const bm_zk_fe256 *b, bm_zk_fe256 *out);
void bm_zk_fr_neg(const bm_zk_fe256 *a, bm_zk_fe256 *out);
void bm_zk_fr_mul_mont(const bm_zk_fe256 *a, const bm_zk_fe256 *b,
                       bm_zk_fe256 *out);
void bm_zk_fr_pow_mont(const bm_zk_fe256 *base_mont, const bm_zk_fe256 *exp,
                       bm_zk_fe256 *out_mont);
void bm_zk_fr_inv_mont(const bm_zk_fe256 *a_mont, bm_zk_fe256 *out_mont);

// BN254 base field Fq (p = 0x30644e72e131a029b85045b68181585d
//                           97816a916871ca8d3c208c16d87cfd47, R = 2^256).
void bm_zk_fq_modulus(bm_zk_fe256 *out);
void bm_zk_fq_mont_one(bm_zk_fe256 *out);
int bm_zk_fq_is_canonical(const bm_zk_fe256 *a);
void bm_zk_fq_to_mont(const bm_zk_fe256 *a, bm_zk_fe256 *out);
void bm_zk_fq_from_mont(const bm_zk_fe256 *a, bm_zk_fe256 *out);
void bm_zk_fq_add(const bm_zk_fe256 *a, const bm_zk_fe256 *b, bm_zk_fe256 *out);
void bm_zk_fq_sub(const bm_zk_fe256 *a, const bm_zk_fe256 *b, bm_zk_fe256 *out);
void bm_zk_fq_neg(const bm_zk_fe256 *a, bm_zk_fe256 *out);
void bm_zk_fq_mul_mont(const bm_zk_fe256 *a, const bm_zk_fe256 *b,
                       bm_zk_fe256 *out);
void bm_zk_fq_inv_mont(const bm_zk_fe256 *a_mont, bm_zk_fe256 *out_mont);

// BN254 G1 elliptic-curve scalar helpers (y^2 = x^3 + 3 over Fq, G = (1, 2)).
void bm_zk_g1_generator(bm_zk_g1_affine *out);
int bm_zk_g1_is_infinity(const bm_zk_g1_affine *pt);
int bm_zk_g1_is_on_curve(const bm_zk_g1_affine *pt);
void bm_zk_g1_add(const bm_zk_g1_affine *p, const bm_zk_g1_affine *q,
                  bm_zk_g1_affine *out);
void bm_zk_g1_scalar_mul(const bm_zk_fe256 *scalar, const bm_zk_g1_affine *pt,
                         bm_zk_g1_affine *out);

// Exact t = 3, d = 5 BN254 Fr Poseidon2 permutation (8 external + 56 internal
// steps with 80-bit Grain-LFSR constants, M_E = J_3 + I, M_I = J_3 +
// diag(1, 1, 2)) and 2-to-1 sponge compression H(left, right) on canonical
// standard-form Fr elements.
void bm_zk_poseidon2_perm(bm_zk_fe256 state[BM_ZK_POSEIDON2_WIDTH]);
void bm_zk_poseidon2_hash2(const bm_zk_fe256 *left, const bm_zk_fe256 *right,
                           bm_zk_fe256 *out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core ARM64 CIOS Montgomery, NTT, Pippenger, Poseidon2)
// ---------------------------------------------------------------------------

// Exact elementwise BN254 Fr Montgomery multiplication:
//   out[i] = a[i] * b[i] * R^(-1) mod r   (R = 2^256, canonical inputs < r).
// Supports exact in-place (out == a or out == b) or disjoint buffers.
bm_status bm_cpu_zk_fr_mul(const bm_zk_fe256 *a, const bm_zk_fe256 *b,
                           bm_zk_fe256 *out, uint64_t n,
                           const bm_zk_params *params);

// Exact O(n) Montgomery's-trick batched multiplicative inversion over BN254 Fr
// in Montgomery domain: for a_bar = a * R mod r, outputs a^(-1) * R mod r
// (zero elements map cleanly to zero). Supports exact in-place or disjoint.
bm_status bm_cpu_zk_fr_inv_batch(const bm_zk_fe256 *in, bm_zk_fe256 *out,
                                 uint64_t n, const bm_zk_params *params);

// Exact natural-order cyclic forward / inverse NTT over BN254 Fr using the
// deterministic primitive 2^28-th root derived from generator g = 5.
// Supports power-of-two n in [1, BM_ZK_NTT_MAX_N] (batched 256..4096 and single
// polynomials up to 2^20 = 1,048,576). Because the transform is linear with
// Montgomery-encoded twiddles, it operates identically on standard-form and
// Montgomery-form coefficients. Supports exact in-place or disjoint buffers.
bm_status bm_cpu_zk_fr_ntt(const bm_zk_fe256 *in, bm_zk_fe256 *out,
                           uint64_t batch, uint32_t n, bm_zk_ntt_dir dir,
                           const bm_zk_params *params);

// Exact BN254 G1 multi-scalar multiplication R = sum_{i=0}^{n-1} s_i * P_i
// via 10-core signed-window Pippenger bucket accumulation. Inputs are canonical
// scalars s_i in [0, r - 1] and canonical affine G1 points P_i (with (0, 0) for
// infinity); n == 0 outputs the point at infinity (0, 0).
bm_status bm_cpu_zk_bn254_msm(const bm_zk_fe256 *scalars,
                              const bm_zk_g1_affine *points, uint64_t n,
                              bm_zk_g1_affine *out, const bm_zk_params *params);

// Exact batched 2-to-1 BN254 Fr Poseidon2 compression:
//   out[i] = H(left[i], right[i]) on canonical standard-form Fr elements.
// Supports exact in-place (out == left or out == right) or disjoint buffers.
bm_status bm_cpu_zk_poseidon2_batch(const bm_zk_fe256 *left,
                                    const bm_zk_fe256 *right, bm_zk_fe256 *out,
                                    uint64_t batch, const bm_zk_params *params);

// Exact complete binary BN254 Fr Poseidon2 Merkle tree over power-of-two
// n_leaves >= 1 canonical standard-form Fr leaves. Always writes root_out.
// When nodes_out != NULL, writes all (2 * n_leaves - 1) nodes in 0-based heap
// order (node 0 = root, children of i at 2*i + 1 and 2*i + 2, leaves at
// [n_leaves - 1 .. 2 * n_leaves - 2]).
bm_status bm_cpu_zk_poseidon2_merkle(const bm_zk_fe256 *leaves,
                                     uint64_t n_leaves, bm_zk_fe256 *root_out,
                                     bm_zk_fe256 *nodes_out,
                                     const bm_zk_params *params);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) ZK Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_zk bm_gpu_zk;

// Creates a thread-safe Metal GPU / whole-machine ZK context. Either or both
// of device and queue may be NULL; passing both requires queue.device ==
// device. Compiles Metal shaders at runtime under MTLMathModeSafe into a
// per-device cached MTLLibrary.
bm_status bm_gpu_zk_create(void *device, void *queue, bm_zk_mode mode,
                           bm_gpu_zk **out, char *message, size_t message_size);

// Releases all resources owned by ctx. NULL is a no-op.
void bm_gpu_zk_free(bm_gpu_zk *ctx);

// Overrides the GPU work fraction in (0, 1] for BM_ZK_HETERO splits, or
// restores adaptive calibration when gpu_frac <= 0.0f.
bm_status bm_gpu_zk_set_split(bm_gpu_zk *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets. Pre-validate bounds and pre-allocate all scratch BEFORE opening
// any compute encoder; recycle temporary scratch via a per-slot MTLSharedEvent
// pool with zero completion handlers.
//
// Documented output byte lengths (verified by 0xA5 offset guard canaries):
//   - fr_mul_encode:           n * 32 at out_off
//   - fr_inv_batch_encode:     n * 32 at out_off
//   - fr_ntt_encode:           batch * n * 32 at out_off
//   - bn254_msm_encode:        64 at out_off (canonical affine G1 point)
//   - poseidon2_batch_encode:  batch * 32 at out_off
//   - poseidon2_merkle_encode: 32 at root_out_off,
//                              (2 * n_leaves - 1) * 32 at nodes_out_off
//                              when nodes_out_buf != NULL

bm_status bm_gpu_zk_fr_mul_encode(bm_gpu_zk *ctx, void *cb, void *a_buf,
                                  size_t a_off, void *b_buf, size_t b_off,
                                  void *out_buf, size_t out_off, uint64_t n);

bm_status bm_gpu_zk_fr_inv_batch_encode(bm_gpu_zk *ctx, void *cb, void *in_buf,
                                        size_t in_off, void *out_buf,
                                        size_t out_off, uint64_t n);

bm_status bm_gpu_zk_fr_ntt_encode(bm_gpu_zk *ctx, void *cb, void *in_buf,
                                  size_t in_off, void *out_buf, size_t out_off,
                                  uint64_t batch, uint32_t n,
                                  bm_zk_ntt_dir dir);

bm_status bm_gpu_zk_bn254_msm_encode(bm_gpu_zk *ctx, void *cb,
                                     void *scalars_buf, size_t scalars_off,
                                     void *points_buf, size_t points_off,
                                     uint64_t n, void *out_buf, size_t out_off);

bm_status bm_gpu_zk_poseidon2_batch_encode(bm_gpu_zk *ctx, void *cb,
                                           void *left_buf, size_t left_off,
                                           void *right_buf, size_t right_off,
                                           void *out_buf, size_t out_off,
                                           uint64_t batch);

bm_status bm_gpu_zk_poseidon2_merkle_encode(bm_gpu_zk *ctx, void *cb,
                                            void *leaves_buf, size_t leaves_off,
                                            uint64_t n_leaves,
                                            void *root_out_buf,
                                            size_t root_out_off,
                                            void *nodes_out_buf,
                                            size_t nodes_out_off);

// Synchronous operations honoring ctx's configured bm_zk_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer slot
// under BM_ZK_CPU and BM_ZK_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_ZK_GPU and BM_ZK_AUTO (routing to
// GPU). Thread-safe across concurrent callers sharing ctx.

bm_status bm_gpu_zk_fr_mul(bm_gpu_zk *ctx, void *a_buf, void *b_buf,
                           void *out_buf, uint64_t n,
                           const bm_zk_params *params, bm_zk_info *info);

bm_status bm_gpu_zk_fr_inv_batch(bm_gpu_zk *ctx, void *in_buf, void *out_buf,
                                 uint64_t n, const bm_zk_params *params,
                                 bm_zk_info *info);

bm_status bm_gpu_zk_fr_ntt(bm_gpu_zk *ctx, void *in_buf, void *out_buf,
                           uint64_t batch, uint32_t n, bm_zk_ntt_dir dir,
                           const bm_zk_params *params, bm_zk_info *info);

bm_status bm_gpu_zk_bn254_msm(bm_gpu_zk *ctx, void *scalars_buf,
                              void *points_buf, uint64_t n,
                              bm_zk_g1_affine *out, const bm_zk_params *params,
                              bm_zk_info *info);

bm_status bm_gpu_zk_poseidon2_batch(bm_gpu_zk *ctx, void *left_buf,
                                    void *right_buf, void *out_buf,
                                    uint64_t batch, const bm_zk_params *params,
                                    bm_zk_info *info);

bm_status bm_gpu_zk_poseidon2_merkle(bm_gpu_zk *ctx, void *leaves_buf,
                                     uint64_t n_leaves, bm_zk_fe256 *root_out,
                                     void *nodes_out_buf,
                                     const bm_zk_params *params,
                                     bm_zk_info *info);

#ifdef __cplusplus
}
#endif

#endif
