// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <baremetal/crypto.h>
#include <baremetal/timing.h>

// Hidden CPU helpers and slice entry points defined in src/cpu_crypto.c.
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_aes256_expand_key(const uint8_t key[32], uint8_t rk_bytes[240]);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_aes256_enc_block(const uint8_t rk_bytes[240],
                               const uint8_t in[16], uint8_t out[16]);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_aes256_ctr_slice(const uint8_t key[32], const uint8_t iv[16],
                               const uint8_t *in, uint8_t *out,
                               size_t start_byte, size_t end_byte,
                               uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ghash_mul_bytes(const uint8_t a[16], const uint8_t b[16],
                              uint8_t out[16]);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ghash_pow_bytes(const uint8_t h[16], uint64_t exp,
                              uint8_t out[16]);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_aes256_gcm_slice(const uint8_t key[32], const uint8_t iv[12],
                               const uint8_t *in, uint8_t *out,
                               size_t start_byte, size_t end_byte, int mode,
                               uint32_t threads, uint8_t ghash_out[16]);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_aes256_gcm_finalize_tag(const uint8_t key[32],
                                      const uint8_t iv[12], const uint8_t *aad,
                                      size_t aad_bytes,
                                      const uint8_t ct_ghash[16],
                                      size_t ct_bytes, uint8_t tag_out[16]);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_chacha20_slice(const uint8_t key[32], const uint8_t nonce[12],
                             uint32_t counter, const uint8_t *in, uint8_t *out,
                             size_t start_byte, size_t end_byte,
                             uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_chacha20_poly1305_slice(const uint8_t key[32],
                                      const uint8_t nonce[12],
                                      const uint8_t *in, uint8_t *out,
                                      size_t start_byte, size_t end_byte,
                                      int mode, uint32_t threads,
                                      uint64_t poly44_out[3]);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_poly1305_combine(const uint8_t key[32], const uint8_t nonce[12],
                               const uint64_t h1_in[3], const uint64_t h2_in[3],
                               uint64_t n_blocks2, uint64_t out[3]);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_poly1305_finalize_tag(const uint8_t key[32],
                                    const uint8_t nonce[12], const uint8_t *aad,
                                    size_t aad_bytes, const uint64_t ct_h[3],
                                    size_t ct_bytes, uint8_t tag_out[16]);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_sha256_batch_slice(const uint8_t *msgs, uint8_t *digests,
                                 uint64_t start_idx, uint64_t end_idx,
                                 size_t msg_bytes, uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_merkle_subtrees_slice(const uint8_t *leaves,
                                    uint64_t total_leaves, size_t leaf_bytes,
                                    uint64_t sub_size, uint64_t start_sub,
                                    uint64_t end_sub, uint8_t *sub_roots,
                                    uint8_t *nodes_out, uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_merkle_reduce_top(uint8_t *nodes, uint64_t level_n,
                                uint8_t root_out[32], int is_heap_nodes,
                                uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ntt_kyber_slice(const int16_t *in, int16_t *out,
                              uint64_t start_poly, uint64_t end_poly,
                              bm_crypto_ntt_dir dir, uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ntt_kyber_basemul_slice(const int16_t *a, const int16_t *b,
                                      int16_t *out, uint64_t start_poly,
                                      uint64_t end_poly, uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ntt_u32_build_tables(uint32_t n, uint32_t q, uint32_t psi,
                                   uint32_t *fwd_w, uint32_t *fwd_wq32,
                                   uint32_t *inv_w, uint32_t *inv_wq32,
                                   uint32_t *n_inv_out,
                                   uint32_t *n_inv_q32_out);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_crypto_ntt_u32_slice(const bm_crypto_ntt_u32_desc *desc,
                            const uint32_t *in, uint32_t *out,
                            uint64_t start_poly, uint64_t end_poly,
                            bm_crypto_ntt_dir dir, uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_crypto_ntt_u32_pointmul_slice(const bm_crypto_ntt_u32_desc *desc,
                                     const uint32_t *a, const uint32_t *b,
                                     uint32_t *out, uint64_t start_poly,
                                     uint64_t end_poly, uint32_t threads);

#define CRYPTO_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define CRYPTO_HETERO_RATE_WEIGHT 0.5
#define CRYPTO_HETERO_SNAP_RATIO 1.35
#define CRYPTO_HETERO_OH_CAP_NS 2000000ull
#define CRYPTO_HETERO_HYSTERESIS 0.015
#define CRYPTO_HETERO_MIN_FRAC 0.05
#define CRYPTO_HETERO_MAX_FRAC 0.96
#define CRYPTO_HETERO_CAL_CALLS 4u
#define CRYPTO_MAX_REDUCE_TGS 512u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_buf_range(id<MTLBuffer> buf, id<MTLDevice> dev,
                                  size_t off, size_t need, size_t align)
{
    if (buf == nil || buf.device != dev || (off % align) != 0u) {
        return 0;
    }
    if (off > buf.length || need > buf.length - off) {
        return 0;
    }
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) {
        return 0;
    }
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline int bufs_bad_partial(id<MTLBuffer> a, size_t a_off, size_t a_len,
                                   id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == b && a_off == b_off) {
        return 0;
    }
    return bufs_overlap(a, a_off, a_len, b, b_off, b_len);
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int pso_supports_tg(id<MTLComputePipelineState> pso,
                                  uint32_t want)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= want;
}

static inline uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static inline uint64_t host_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline uint64_t hash_u64(uint64_t h, uint64_t v)
{
    return (h * 1315423911ull) ^ v;
}

static inline uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline uint64_t cacheline_step_u64(uint64_t row_bytes)
{
    const uint64_t r = row_bytes & 127ull;
    if (r == 0ull) {
        return 1ull;
    }
    return 128ull / gcd_u64(r, 128ull);
}

static inline uint64_t hetero_aligned_split_u64(uint64_t total, uint64_t align,
                                                double frac)
{
    if (frac <= 0.0) {
        return 0ull;
    }
    if (align == 0ull) {
        align = 1ull;
    }
    if (total < 2ull * align) {
        return 0ull;
    }
    const uint64_t max_gpu = ((total - align) / align) * align;
    if (max_gpu < align) {
        return 0ull;
    }
    double raw = floor((double)total * frac + 0.5);
    if (raw < (double)align) {
        raw = (double)align;
    }
    uint64_t g = (uint64_t)raw;
    g = ((g + align / 2ull) / align) * align;
    if (g < align) {
        g = align;
    }
    if (g > max_gpu) {
        g = max_gpu;
    }
    return g;
}

static inline uint32_t load_be32_h(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline uint32_t load_le32_h(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4u);
    return v;
}

static inline uint64_t load_be64_h(const uint8_t *p)
{
    return ((uint64_t)load_be32_h(p) << 32) | (uint64_t)load_be32_h(p + 4u);
}

// ---------------------------------------------------------------------------
// Shared Host / Metal MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_aes_ctr_p {
    uint32_t rk[60];
    uint64_t iv_hi;
    uint64_t iv_lo;
    uint64_t n_bytes;
    uint32_t gcm_mode;   // 0 = 128-bit BE CTR, 1 = GCM inc_32 starting at ctr=2
    uint32_t aligned4;   // 1 if in/out offsets 4B aligned
    uint32_t gated;      // 1 if buffer(5) valid_flag must be != 0
    uint32_t pad0;
} gpu_aes_ctr_p;

typedef struct gpu_gcm_part_p {
    uint32_t rk[60];
    uint32_t iv[4];      // iv[0..2] BE words, iv[3] unused
    uint64_t n_bytes;
    uint32_t ntg;
    uint32_t do_enc;     // 1 = encrypt pt->ct and ghash ct; 0 = ghash ct only
    uint32_t aligned4;
    uint32_t pad0;
} gpu_gcm_part_p;

typedef struct gpu_gcm_final_p {
    uint32_t h[4];
    uint32_t ej0[4];
    uint64_t aad_bytes;
    uint64_t ct_bytes;
    uint32_t ntg;
    uint32_t is_dec;     // 0 = write 16B tag_out; 1 = ct-compare tag_in -> valid
    uint32_t raw_hash;   // 1 = write raw ct GHASH to tag_out (for HETERO merge)
    uint32_t pad0;
} gpu_gcm_final_p;

typedef struct gpu_chacha_p {
    uint32_t key[8];
    uint32_t nonce[3];
    uint32_t init_ctr;
    uint64_t n_bytes;
    uint32_t aligned4;
    uint32_t gated;
} gpu_chacha_p;

typedef struct gpu_cc_poly_part_p {
    uint32_t key[8];
    uint32_t nonce[3];
    uint32_t ntg;
    uint64_t n_bytes;
    uint32_t do_enc;     // 1 = encrypt pt->ct & poly(ct); 0 = poly(ct) only
    uint32_t aligned4;
    uint32_t r1[5];
    uint32_t r2[5];
    uint32_t r3[5];
    uint32_t r4[5];
    uint32_t r512[5];
    uint32_t pad0;
} gpu_cc_poly_part_p;

typedef struct gpu_poly_final_p {
    uint32_t r1[5];
    uint32_t s[4];
    uint64_t aad_bytes;
    uint64_t ct_bytes;
    uint32_t ntg;
    uint32_t is_dec;
    uint32_t raw_hash;   // 1 = write 5 uint32 radix-2^26 limbs to tag_out
    uint32_t pad0;
} gpu_poly_final_p;

typedef struct gpu_sha_batch_p {
    uint64_t batch;
    uint64_t msg_bytes;
    uint32_t aligned4;
    uint32_t pad0;
} gpu_sha_batch_p;

typedef struct gpu_merkle_leaf_p {
    uint64_t total_leaves;
    uint64_t n_subtrees;
    uint64_t leaf_bytes;
    uint32_t sub_size;   // power of 2 in [1, 128]
    uint32_t write_nodes;
    uint32_t write_root; // 1 when n_subtrees == 1 -> write directly to root_out
    uint32_t aligned4;
} gpu_merkle_leaf_p;

typedef struct gpu_merkle_lvl_p {
    uint64_t total_in;   // nodes at input level (power of 2)
    uint32_t sub_size;   // reduction factor per TG, power of 2 in [2, 128]
    uint32_t write_nodes;
    uint32_t write_root;
    uint32_t pad0;
} gpu_merkle_lvl_p;

typedef struct gpu_kyber_p {
    uint64_t batch;
    uint32_t dir;
    uint32_t pad0;
} gpu_kyber_p;

typedef struct gpu_ntt_u32_p {
    uint64_t batch;
    uint32_t n;
    uint32_t q;
    uint32_t n_inv;
    uint32_t n_inv_q;
    uint32_t dir;
    uint32_t pad0;
} gpu_ntt_u32_p;

// ---------------------------------------------------------------------------
// Metal Shader Library 1: AES-256-CTR/GCM, ChaCha20-Poly1305, SHA-256, Merkle
// ---------------------------------------------------------------------------

static NSString *crypto_sym_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct AesCtrP {\n"
        "    uint rk[60];\n"
        "    ulong iv_hi, iv_lo, n_bytes;\n"
        "    uint gcm_mode, aligned4, gated, pad0;\n"
        "};\n"
        "struct GcmPartP {\n"
        "    uint rk[60];\n"
        "    uint iv[4];\n"
        "    ulong n_bytes;\n"
        "    uint ntg, do_enc, aligned4, pad0;\n"
        "};\n"
        "struct GcmFinalP {\n"
        "    uint h[4], ej0[4];\n"
        "    ulong aad_bytes, ct_bytes;\n"
        "    uint ntg, is_dec, raw_hash, pad0;\n"
        "};\n"
        "\n"
        "static inline uint bswap32(uint x) {\n"
        "    return ((x & 0x000000FFu) << 24) | ((x & 0x0000FF00u) << 8) |\n"
        "           ((x & 0x00FF0000u) >> 8) | ((x & 0xFF000000u) >> 24);\n"
        "}\n"
        "\n"
        "static inline uint4 aes256_encrypt_blk(uint4 st, constant uint *rk,\n"
        "                                       threadgroup const uint *t0,\n"
        "                                       threadgroup const uchar *sb) {\n"
        "    uint s0 = st.x ^ rk[0];\n"
        "    uint s1 = st.y ^ rk[1];\n"
        "    uint s2 = st.z ^ rk[2];\n"
        "    uint s3 = st.w ^ rk[3];\n"
        "    for (uint r = 1u; r < 14u; r++) {\n"
        "        uint k = r * 4u;\n"
        "        uint n0 = t0[s0 >> 24] ^ rotate(t0[(s1 >> 16) & 255u], 24u) ^\n"
        "                  rotate(t0[(s2 >> 8) & 255u], 16u) ^ rotate(t0[s3 & 255u], 8u) ^ rk[k + 0u];\n"
        "        uint n1 = t0[s1 >> 24] ^ rotate(t0[(s2 >> 16) & 255u], 24u) ^\n"
        "                  rotate(t0[(s3 >> 8) & 255u], 16u) ^ rotate(t0[s0 & 255u], 8u) ^ rk[k + 1u];\n"
        "        uint n2 = t0[s2 >> 24] ^ rotate(t0[(s3 >> 16) & 255u], 24u) ^\n"
        "                  rotate(t0[(s0 >> 8) & 255u], 16u) ^ rotate(t0[s1 & 255u], 8u) ^ rk[k + 2u];\n"
        "        uint n3 = t0[s3 >> 24] ^ rotate(t0[(s0 >> 16) & 255u], 24u) ^\n"
        "                  rotate(t0[(s1 >> 8) & 255u], 16u) ^ rotate(t0[s2 & 255u], 8u) ^ rk[k + 3u];\n"
        "        s0 = n0; s1 = n1; s2 = n2; s3 = n3;\n"
        "    }\n"
        "    uint o0 = (uint(sb[s0 >> 24]) << 24) | (uint(sb[(s1 >> 16) & 255u]) << 16) |\n"
        "              (uint(sb[(s2 >> 8) & 255u]) << 8) | uint(sb[s3 & 255u]);\n"
        "    uint o1 = (uint(sb[s1 >> 24]) << 24) | (uint(sb[(s2 >> 16) & 255u]) << 16) |\n"
        "              (uint(sb[(s3 >> 8) & 255u]) << 8) | uint(sb[s0 & 255u]);\n"
        "    uint o2 = (uint(sb[s2 >> 24]) << 24) | (uint(sb[(s3 >> 16) & 255u]) << 16) |\n"
        "              (uint(sb[(s0 >> 8) & 255u]) << 8) | uint(sb[s1 & 255u]);\n"
        "    uint o3 = (uint(sb[s3 >> 24]) << 24) | (uint(sb[(s0 >> 16) & 255u]) << 16) |\n"
        "              (uint(sb[(s1 >> 8) & 255u]) << 8) | uint(sb[s2 & 255u]);\n"
        "    return uint4(o0 ^ rk[56], o1 ^ rk[57], o2 ^ rk[58], o3 ^ rk[59]);\n"
        "}\n"
        "\n"
        "kernel void aes256_ctr_kernel(\n"
        "    const device uchar *in_b [[buffer(0)]],\n"
        "    device uchar *out_b [[buffer(1)]],\n"
        "    const device uint *te0_dev [[buffer(2)]],\n"
        "    const device uchar *sb_dev [[buffer(3)]],\n"
        "    constant AesCtrP &P [[buffer(4)]],\n"
        "    const device uint *valid_flag [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint t0[256];\n"
        "    threadgroup uchar sb[256];\n"
        "    for (uint i = lid; i < 256u; i += tg_sz) {\n"
        "        t0[i] = te0_dev[i];\n"
        "        sb[i] = sb_dev[i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.gated != 0u && valid_flag[0] == 0u) return;\n"
        "    const ulong blk = ulong(gid);\n"
        "    const ulong pos = blk << 4;\n"
        "    if (pos >= P.n_bytes) return;\n"
        "    uint4 ctr_v;\n"
        "    if (P.gcm_mode != 0u) {\n"
        "        ctr_v = uint4(uint(P.iv_hi >> 32), uint(P.iv_hi),\n"
        "                      uint(P.iv_lo >> 32), uint(P.iv_lo) + uint(blk));\n"
        "    } else {\n"
        "        ulong lo = P.iv_lo + blk;\n"
        "        ulong hi = P.iv_hi + (lo < P.iv_lo ? 1ul : 0ul);\n"
        "        ctr_v = uint4(uint(hi >> 32), uint(hi), uint(lo >> 32), uint(lo));\n"
        "    }\n"
        "    uint4 ks = aes256_encrypt_blk(ctr_v, P.rk, t0, sb);\n"
        "    uint4 ks_le = uint4(bswap32(ks.x), bswap32(ks.y), bswap32(ks.z), bswap32(ks.w));\n"
        "    if (pos + 16ul <= P.n_bytes) {\n"
        "        if (P.aligned4 != 0u) {\n"
        "            uint4 pt = *(const device packed_uint4 *)(in_b + pos);\n"
        "            *(device packed_uint4 *)(out_b + pos) = pt ^ ks_le;\n"
        "        } else {\n"
        "            uint w[4] = {ks_le.x, ks_le.y, ks_le.z, ks_le.w};\n"
        "            for (uint j = 0u; j < 16u; j++) {\n"
        "                uchar kb = uchar((w[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "                out_b[pos + j] = in_b[pos + j] ^ kb;\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        uint w[4] = {ks_le.x, ks_le.y, ks_le.z, ks_le.w};\n"
        "        uint rem = uint(P.n_bytes - pos);\n"
        "        for (uint j = 0u; j < rem; j++) {\n"
        "            uchar kb = uchar((w[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "            out_b[pos + j] = in_b[pos + j] ^ kb;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- GF(2^128) GHASH Helpers (NIST MSB-first uint4) ---\n"
        "static inline uint4 gf128_mul_bit(uint4 x, uint4 y) {\n"
        "    uint4 z = uint4(0u);\n"
        "    uint4 v = y;\n"
        "    uint words[4] = {x.x, x.y, x.z, x.w};\n"
        "    for (uint wi = 0u; wi < 4u; wi++) {\n"
        "        uint w = words[wi];\n"
        "        for (uint bi = 0u; bi < 32u; bi++) {\n"
        "            if (((w >> (31u - bi)) & 1u) != 0u) z ^= v;\n"
        "            uint lsb = v.w & 1u;\n"
        "            v.w = (v.w >> 1) | (v.z << 31);\n"
        "            v.z = (v.z >> 1) | (v.y << 31);\n"
        "            v.y = (v.y >> 1) | (v.x << 31);\n"
        "            v.x = (v.x >> 1) ^ (lsb != 0u ? 0xE1000000u : 0u);\n"
        "        }\n"
        "    }\n"
        "    return z;\n"
        "}\n"
        "\n"
        "static inline uint4 gf128_pow_bit(uint4 h, ulong exp) {\n"
        "    uint4 res = uint4(0x80000000u, 0u, 0u, 0u);\n"
        "    uint4 base = h;\n"
        "    while (exp > 0ul) {\n"
        "        if ((exp & 1ul) != 0ul) res = gf128_mul_bit(res, base);\n"
        "        exp >>= 1;\n"
        "        if (exp > 0ul) base = gf128_mul_bit(base, base);\n"
        "    }\n"
        "    return res;\n"
        "}\n"
        "\n"
        "static inline uint4 gf128_mul_shoup(uint4 x,\n"
        "                                    threadgroup const uint4 *m0,\n"
        "                                    threadgroup const ushort *rtab) {\n"
        "    uint4 z = m0[x.w & 255u];\n"
        "    uint4 tmp;\n"
        "#define SH8_STEP(byte_v) do { \\\n"
        "    uint idx = z.w & 255u; \\\n"
        "    z.w = (z.w >> 8) | (z.z << 24); \\\n"
        "    z.z = (z.z >> 8) | (z.y << 24); \\\n"
        "    z.y = (z.y >> 8) | (z.x << 24); \\\n"
        "    z.x = (z.x >> 8) ^ (uint(rtab[idx]) << 16); \\\n"
        "    tmp = m0[(byte_v)]; \\\n"
        "    z ^= tmp; \\\n"
        "} while (0)\n"
        "    SH8_STEP((x.w >> 8) & 255u);\n"
        "    SH8_STEP((x.w >> 16) & 255u);\n"
        "    SH8_STEP(x.w >> 24);\n"
        "    SH8_STEP(x.z & 255u);\n"
        "    SH8_STEP((x.z >> 8) & 255u);\n"
        "    SH8_STEP((x.z >> 16) & 255u);\n"
        "    SH8_STEP(x.z >> 24);\n"
        "    SH8_STEP(x.y & 255u);\n"
        "    SH8_STEP((x.y >> 8) & 255u);\n"
        "    SH8_STEP((x.y >> 16) & 255u);\n"
        "    SH8_STEP(x.y >> 24);\n"
        "    SH8_STEP(x.x & 255u);\n"
        "    SH8_STEP((x.x >> 8) & 255u);\n"
        "    SH8_STEP((x.x >> 16) & 255u);\n"
        "    SH8_STEP(x.x >> 24);\n"
        "#undef SH8_STEP\n"
        "    return z;\n"
        "}\n"
        "\n"
        "static inline uint4 load_be16(const device uchar *p, ulong rem, uint aligned4) {\n"
        "    if (rem >= 16ul && aligned4 != 0u) {\n"
        "        uint4 v = *(const device packed_uint4 *)p;\n"
        "        return uint4(bswap32(v.x), bswap32(v.y), bswap32(v.z), bswap32(v.w));\n"
        "    }\n"
        "    uint w[4] = {0u, 0u, 0u, 0u};\n"
        "    uint n = rem < 16ul ? uint(rem) : 16u;\n"
        "    for (uint j = 0u; j < n; j++) {\n"
        "        w[j >> 2] |= uint(p[j]) << ((3u - (j & 3u)) << 3);\n"
        "    }\n"
        "    return uint4(w[0], w[1], w[2], w[3]);\n"
        "}\n"
        "\n"
        "// Single-pass coalesced 128-block strided AES-256-GCM enc+GHASH or GHASH.\n"
        "// Uses M_H128[256] in TG SRAM + H_pows[128] = H^(128 - lid) for final XOR.\n"
        "kernel void aes256_gcm_part(\n"
        "    const device uchar *in_b [[buffer(0)]],\n"
        "    device uchar *out_b [[buffer(1)]],\n"
        "    const device uint *te0_dev [[buffer(2)]],\n"
        "    const device uchar *sb_dev [[buffer(3)]],\n"
        "    const device uint4 *m128_dev [[buffer(4)]],\n"
        "    const device ushort *rtab_dev [[buffer(5)]],\n"
        "    const device uint4 *hpows_dev [[buffer(6)]],\n"
        "    device uint4 *part_hash [[buffer(7)]],\n"
        "    device ulong *part_blks [[buffer(8)]],\n"
        "    constant GcmPartP &P [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint t0[256];\n"
        "    threadgroup uchar sb[256];\n"
        "    threadgroup uint4 m128[256];\n"
        "    threadgroup ushort rtab[256];\n"
        "    threadgroup uint4 red[128];\n"
        "    for (uint i = lid; i < 256u; i += 128u) {\n"
        "        t0[i] = te0_dev[i];\n"
        "        sb[i] = sb_dev[i];\n"
        "        m128[i] = m128_dev[i];\n"
        "        rtab[i] = rtab_dev[i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const ulong total_blks = (P.n_bytes + 15ul) >> 4;\n"
        "    const ulong full_blks = P.n_bytes >> 4;\n"
        "    const ulong total_chunks = full_blks >> 7;\n"
        "    const ulong c_lo = (total_chunks * ulong(tgid)) / ulong(P.ntg);\n"
        "    const ulong c_hi = (total_chunks * ulong(tgid + 1u)) / ulong(P.ntg);\n"
        "    const ulong tail_start = total_chunks << 7;\n"
        "    uint4 acc = uint4(0u);\n"
        "    for (ulong c = c_lo; c < c_hi; c++) {\n"
        "        const ulong blk = (c << 7) + ulong(lid);\n"
        "        const ulong pos = blk << 4;\n"
        "        uint4 ct_be;\n"
        "        if (P.do_enc != 0u) {\n"
        "            uint4 ctr_v = uint4(P.iv[0], P.iv[1], P.iv[2], 2u + uint(blk));\n"
        "            uint4 ks = aes256_encrypt_blk(ctr_v, P.rk, t0, sb);\n"
        "            uint4 pt_be = load_be16(in_b + pos, 16ul, P.aligned4);\n"
        "            ct_be = pt_be ^ ks;\n"
        "            uint4 ct_le = uint4(bswap32(ct_be.x), bswap32(ct_be.y),\n"
        "                                bswap32(ct_be.z), bswap32(ct_be.w));\n"
        "            if (P.aligned4 != 0u) {\n"
        "                *(device packed_uint4 *)(out_b + pos) = ct_le;\n"
        "            } else {\n"
        "                uint w[4] = {ct_le.x, ct_le.y, ct_le.z, ct_le.w};\n"
        "                for (uint j = 0u; j < 16u; j++) {\n"
        "                    out_b[pos + j] = uchar((w[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            ct_be = load_be16(in_b + pos, 16ul, P.aligned4);\n"
        "        }\n"
        "        if (c > c_lo) acc = gf128_mul_shoup(acc, m128, rtab);\n"
        "        acc ^= ct_be;\n"
        "    }\n"
        "    if (c_hi > c_lo) {\n"
        "        acc = gf128_mul_bit(acc, hpows_dev[lid]);\n"
        "    }\n"
        "    red[lid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 64u; s > 0u; s >>= 1) {\n"
        "        if (lid < s) red[lid] ^= red[lid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        uint4 g = red[0];\n"
        "        ulong blks_done = (c_hi - c_lo) << 7;\n"
        "        if (tgid + 1u == P.ntg && tail_start < total_blks) {\n"
        "            const uint4 h1 = hpows_dev[127]; // H^1\n"
        "            for (ulong blk = tail_start; blk < total_blks; blk++) {\n"
        "                const ulong pos = blk << 4;\n"
        "                const ulong rem = P.n_bytes - pos;\n"
        "                uint4 ct_be;\n"
        "                if (P.do_enc != 0u) {\n"
        "                    uint4 ctr_v = uint4(P.iv[0], P.iv[1], P.iv[2], 2u + uint(blk));\n"
        "                    uint4 ks = aes256_encrypt_blk(ctr_v, P.rk, t0, sb);\n"
        "                    uint4 pt_be = load_be16(in_b + pos, rem, P.aligned4);\n"
        "                    ct_be = pt_be ^ ks;\n"
        "                    uint w[4] = {bswap32(ct_be.x), bswap32(ct_be.y),\n"
        "                                 bswap32(ct_be.z), bswap32(ct_be.w)};\n"
        "                    uint n = rem < 16ul ? uint(rem) : 16u;\n"
        "                    for (uint j = 0u; j < n; j++) {\n"
        "                        out_b[pos + j] = uchar((w[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "                    }\n"
        "                    if (n < 16u) {\n"
        "                        uint mask_w[4] = {0u, 0u, 0u, 0u};\n"
        "                        for (uint j = 0u; j < n; j++) {\n"
        "                            mask_w[j >> 2] |= 0xFFu << ((3u - (j & 3u)) << 3);\n"
        "                        }\n"
        "                        ct_be &= uint4(mask_w[0], mask_w[1], mask_w[2], mask_w[3]);\n"
        "                    }\n"
        "                } else {\n"
        "                    ct_be = load_be16(in_b + pos, rem, P.aligned4);\n"
        "                }\n"
        "                g = gf128_mul_bit(g ^ ct_be, h1);\n"
        "                blks_done++;\n"
        "            }\n"
        "        }\n"
        "        part_hash[tgid] = g;\n"
        "        part_blks[tgid] = blks_done;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void aes256_gcm_final(\n"
        "    const device uchar *aad_b [[buffer(0)]],\n"
        "    const device uint4 *part_hash [[buffer(1)]],\n"
        "    const device ulong *part_blks [[buffer(2)]],\n"
        "    const device uint4 *m1_dev [[buffer(3)]],\n"
        "    const device ushort *rtab_dev [[buffer(4)]],\n"
        "    const device uchar *tag_in [[buffer(5)]],\n"
        "    device uchar *tag_out [[buffer(6)]],\n"
        "    device uint *valid_out [[buffer(7)]],\n"
        "    constant GcmFinalP &P [[buffer(8)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint4 m1[256];\n"
        "    threadgroup ushort rtab[256];\n"
        "    for (uint i = lid; i < 256u; i += 64u) {\n"
        "        m1[i] = m1_dev[i];\n"
        "        rtab[i] = rtab_dev[i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid != 0u) return;\n"
        "    const uint4 h = uint4(P.h[0], P.h[1], P.h[2], P.h[3]);\n"
        "    uint4 ct_g = uint4(0u);\n"
        "    ulong cb0 = 0ul, cb1 = 0ul;\n"
        "    uint4 cp0 = uint4(0u), cp1 = uint4(0u);\n"
        "    for (uint i = 0u; i < P.ntg; i++) {\n"
        "        ulong b = part_blks[i];\n"
        "        if (b == 0ul) continue;\n"
        "        if ((ct_g.x | ct_g.y | ct_g.z | ct_g.w) != 0u) {\n"
        "            uint4 pw;\n"
        "            if (b == cb0) { pw = cp0; }\n"
        "            else if (b == cb1) { pw = cp1; }\n"
        "            else {\n"
        "                pw = gf128_pow_bit(h, b);\n"
        "                if (cb0 == 0ul) { cb0 = b; cp0 = pw; }\n"
        "                else { cb1 = b; cp1 = pw; }\n"
        "            }\n"
        "            ct_g = gf128_mul_bit(ct_g, pw);\n"
        "        }\n"
        "        ct_g ^= part_hash[i];\n"
        "    }\n"
        "    if (P.raw_hash != 0u) {\n"
        "        uint w[4] = {bswap32(ct_g.x), bswap32(ct_g.y),\n"
        "                     bswap32(ct_g.z), bswap32(ct_g.w)};\n"
        "        for (uint j = 0u; j < 16u; j++) {\n"
        "            tag_out[j] = uchar((w[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    uint4 g = uint4(0u);\n"
        "    ulong pos = 0ul;\n"
        "    while (pos < P.aad_bytes) {\n"
        "        uint4 blk = load_be16(aad_b + pos, P.aad_bytes - pos, 0u);\n"
        "        g = gf128_mul_shoup(g ^ blk, m1, rtab);\n"
        "        pos += 16ul;\n"
        "    }\n"
        "    const ulong ct_blocks = (P.ct_bytes + 15ul) >> 4;\n"
        "    if (ct_blocks > 0ul) {\n"
        "        if ((g.x | g.y | g.z | g.w) != 0u) {\n"
        "            g = gf128_mul_bit(g, gf128_pow_bit(h, ct_blocks));\n"
        "        }\n"
        "        g ^= ct_g;\n"
        "    }\n"
        "    ulong ab = P.aad_bytes << 3;\n"
        "    ulong cb = P.ct_bytes << 3;\n"
        "    uint4 len_blk = uint4(uint(ab >> 32), uint(ab), uint(cb >> 32), uint(cb));\n"
        "    g = gf128_mul_shoup(g ^ len_blk, m1, rtab);\n"
        "    uint4 tag = g ^ uint4(P.ej0[0], P.ej0[1], P.ej0[2], P.ej0[3]);\n"
        "    uint tw[4] = {bswap32(tag.x), bswap32(tag.y), bswap32(tag.z), bswap32(tag.w)};\n"
        "    if (P.is_dec == 0u) {\n"
        "        for (uint j = 0u; j < 16u; j++) {\n"
        "            tag_out[j] = uchar((tw[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "        }\n"
        "    } else {\n"
        "        uint diff = 0u;\n"
        "        for (uint j = 0u; j < 16u; j++) {\n"
        "            uchar exp_b = uchar((tw[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "            diff |= uint(exp_b ^ tag_in[j]);\n"
        "        }\n"
        "        valid_out[0] = (diff == 0u) ? 1u : 0u;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shader Library 2: ChaCha20-Poly1305, SHA-256 Batch, & Binary Merkle
// ---------------------------------------------------------------------------

static NSString *crypto_chacha_sha_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct ChaChaP {\n"
        "    uint key[8], nonce[3], init_ctr;\n"
        "    ulong n_bytes;\n"
        "    uint aligned4, gated;\n"
        "};\n"
        "struct CcPolyPartP {\n"
        "    uint key[8], nonce[3], ntg;\n"
        "    ulong n_bytes;\n"
        "    uint do_enc, aligned4;\n"
        "    uint r1[5], r2[5], r3[5], r4[5], r512[5], pad0;\n"
        "};\n"
        "struct PolyFinalP {\n"
        "    uint r1[5], s[4];\n"
        "    ulong aad_bytes, ct_bytes;\n"
        "    uint ntg, is_dec, raw_hash, pad0;\n"
        "};\n"
        "struct ShaBatchP {\n"
        "    ulong batch, msg_bytes;\n"
        "    uint aligned4, pad0;\n"
        "};\n"
        "struct MerkleLeafP {\n"
        "    ulong total_leaves, n_subtrees, leaf_bytes;\n"
        "    uint sub_size, write_nodes, write_root, aligned4;\n"
        "};\n"
        "struct MerkleLvlP {\n"
        "    ulong total_in;\n"
        "    uint sub_size, write_nodes, write_root, pad0;\n"
        "};\n"
        "\n"
        "#define CC_QR(a, b, c, d) do { \\\n"
        "    a += b; d = rotate(d ^ a, 16u); \\\n"
        "    c += d; b = rotate(b ^ c, 12u); \\\n"
        "    a += b; d = rotate(d ^ a, 8u); \\\n"
        "    c += d; b = rotate(b ^ c, 7u); \\\n"
        "} while (0)\n"
        "\n"
        "static inline void chacha20_block_regs(\n"
        "    constant uint *key, constant uint *nonce, uint ctr,\n"
        "    thread uint4 &o0, thread uint4 &o1, thread uint4 &o2, thread uint4 &o3) {\n"
        "    uint x0 = 0x61707865u, x1 = 0x3320646eu, x2 = 0x79622d32u, x3 = 0x6b206574u;\n"
        "    uint x4 = key[0], x5 = key[1], x6 = key[2], x7 = key[3];\n"
        "    uint x8 = key[4], x9 = key[5], x10 = key[6], x11 = key[7];\n"
        "    uint x12 = ctr, x13 = nonce[0], x14 = nonce[1], x15 = nonce[2];\n"
        "    for (uint r = 0u; r < 10u; r++) {\n"
        "        CC_QR(x0, x4, x8, x12);  CC_QR(x1, x5, x9, x13);\n"
        "        CC_QR(x2, x6, x10, x14); CC_QR(x3, x7, x11, x15);\n"
        "        CC_QR(x0, x5, x10, x15); CC_QR(x1, x6, x11, x12);\n"
        "        CC_QR(x2, x7, x8, x13);  CC_QR(x3, x4, x9, x14);\n"
        "    }\n"
        "    o0 = uint4(x0 + 0x61707865u, x1 + 0x3320646eu, x2 + 0x79622d32u, x3 + 0x6b206574u);\n"
        "    o1 = uint4(x4 + key[0], x5 + key[1], x6 + key[2], x7 + key[3]);\n"
        "    o2 = uint4(x8 + key[4], x9 + key[5], x10 + key[6], x11 + key[7]);\n"
        "    o3 = uint4(x12 + ctr, x13 + nonce[0], x14 + nonce[1], x15 + nonce[2]);\n"
        "}\n"
        "\n"
        "kernel void chacha20_kernel(\n"
        "    const device uchar *in_b [[buffer(0)]],\n"
        "    device uchar *out_b [[buffer(1)]],\n"
        "    constant ChaChaP &P [[buffer(2)]],\n"
        "    const device uint *valid_flag [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (P.gated != 0u && valid_flag[0] == 0u) return;\n"
        "    const ulong blk = ulong(gid);\n"
        "    const ulong pos = blk << 6;\n"
        "    if (pos >= P.n_bytes) return;\n"
        "    uint4 k0, k1, k2, k3;\n"
        "    chacha20_block_regs(P.key, P.nonce, P.init_ctr + uint(blk), k0, k1, k2, k3);\n"
        "    if (pos + 64ul <= P.n_bytes && P.aligned4 != 0u) {\n"
        "        const device packed_uint4 *ip = (const device packed_uint4 *)(in_b + pos);\n"
        "        device packed_uint4 *op = (device packed_uint4 *)(out_b + pos);\n"
        "        op[0] = uint4(ip[0]) ^ k0;\n"
        "        op[1] = uint4(ip[1]) ^ k1;\n"
        "        op[2] = uint4(ip[2]) ^ k2;\n"
        "        op[3] = uint4(ip[3]) ^ k3;\n"
        "    } else {\n"
        "        uint w[16] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w,\n"
        "                      k2.x, k2.y, k2.z, k2.w, k3.x, k3.y, k3.z, k3.w};\n"
        "        uint rem = (P.n_bytes - pos) < 64ul ? uint(P.n_bytes - pos) : 64u;\n"
        "        for (uint j = 0u; j < rem; j++) {\n"
        "            uchar kb = uchar((w[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "            out_b[pos + j] = in_b[pos + j] ^ kb;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- Poly1305 Radix-2^26 (5 limbs, exact mod 2^130 - 5) ---\n"
        "struct P26 { uint l0, l1, l2, l3, l4; };\n"
        "\n"
        "static inline P26 p26_carry(ulong d0, ulong d1, ulong d2, ulong d3, ulong d4) {\n"
        "    ulong c;\n"
        "    P26 r;\n"
        "    c = d0 >> 26; r.l0 = uint(d0) & 0x3FFFFFFu;\n"
        "    d1 += c; c = d1 >> 26; r.l1 = uint(d1) & 0x3FFFFFFu;\n"
        "    d2 += c; c = d2 >> 26; r.l2 = uint(d2) & 0x3FFFFFFu;\n"
        "    d3 += c; c = d3 >> 26; r.l3 = uint(d3) & 0x3FFFFFFu;\n"
        "    d4 += c; c = d4 >> 26; r.l4 = uint(d4) & 0x3FFFFFFu;\n"
        "    ulong t0 = ulong(r.l0) + c * 5ul;\n"
        "    r.l0 = uint(t0) & 0x3FFFFFFu;\n"
        "    ulong t1 = ulong(r.l1) + (t0 >> 26);\n"
        "    r.l1 = uint(t1) & 0x3FFFFFFu;\n"
        "    r.l2 += uint(t1 >> 26);\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline P26 p26_canon(P26 h) {\n"
        "    uint c;\n"
        "    c = h.l1 >> 26; h.l1 &= 0x3FFFFFFu; h.l2 += c;\n"
        "    c = h.l2 >> 26; h.l2 &= 0x3FFFFFFu; h.l3 += c;\n"
        "    c = h.l3 >> 26; h.l3 &= 0x3FFFFFFu; h.l4 += c;\n"
        "    c = h.l4 >> 26; h.l4 &= 0x3FFFFFFu; h.l0 += c * 5u;\n"
        "    c = h.l0 >> 26; h.l0 &= 0x3FFFFFFu; h.l1 += c;\n"
        "    c = h.l1 >> 26; h.l1 &= 0x3FFFFFFu; h.l2 += c;\n"
        "    c = h.l2 >> 26; h.l2 &= 0x3FFFFFFu; h.l3 += c;\n"
        "    c = h.l3 >> 26; h.l3 &= 0x3FFFFFFu; h.l4 += c;\n"
        "    c = h.l4 >> 26; h.l4 &= 0x3FFFFFFu; h.l0 += c * 5u;\n"
        "    uint g0 = h.l0 + 5u; c = g0 >> 26; g0 &= 0x3FFFFFFu;\n"
        "    uint g1 = h.l1 + c;  c = g1 >> 26; g1 &= 0x3FFFFFFu;\n"
        "    uint g2 = h.l2 + c;  c = g2 >> 26; g2 &= 0x3FFFFFFu;\n"
        "    uint g3 = h.l3 + c;  c = g3 >> 26; g3 &= 0x3FFFFFFu;\n"
        "    uint g4 = h.l4 + c - (1u << 26);\n"
        "    uint mask = (g4 >> 31) - 1u;\n"
        "    P26 o;\n"
        "    o.l0 = (h.l0 & ~mask) | (g0 & mask);\n"
        "    o.l1 = (h.l1 & ~mask) | (g1 & mask);\n"
        "    o.l2 = (h.l2 & ~mask) | (g2 & mask);\n"
        "    o.l3 = (h.l3 & ~mask) | (g3 & mask);\n"
        "    o.l4 = (h.l4 & ~mask) | (g4 & mask);\n"
        "    return o;\n"
        "}\n"
        "\n"
        "static inline P26 p26_add(P26 a, P26 b) {\n"
        "    return p26_carry(ulong(a.l0) + b.l0, ulong(a.l1) + b.l1,\n"
        "                     ulong(a.l2) + b.l2, ulong(a.l3) + b.l3,\n"
        "                     ulong(a.l4) + b.l4);\n"
        "}\n"
        "\n"
        "static inline P26 p26_mul(P26 a, P26 b) {\n"
        "    ulong s1 = ulong(b.l1) * 5ul, s2 = ulong(b.l2) * 5ul;\n"
        "    ulong s3 = ulong(b.l3) * 5ul, s4 = ulong(b.l4) * 5ul;\n"
        "    ulong d0 = ulong(a.l0)*b.l0 + ulong(a.l1)*s4 + ulong(a.l2)*s3 + ulong(a.l3)*s2 + ulong(a.l4)*s1;\n"
        "    ulong d1 = ulong(a.l0)*b.l1 + ulong(a.l1)*b.l0 + ulong(a.l2)*s4 + ulong(a.l3)*s3 + ulong(a.l4)*s2;\n"
        "    ulong d2 = ulong(a.l0)*b.l2 + ulong(a.l1)*b.l1 + ulong(a.l2)*b.l0 + ulong(a.l3)*s4 + ulong(a.l4)*s3;\n"
        "    ulong d3 = ulong(a.l0)*b.l3 + ulong(a.l1)*b.l2 + ulong(a.l2)*b.l1 + ulong(a.l3)*b.l0 + ulong(a.l4)*s4;\n"
        "    ulong d4 = ulong(a.l0)*b.l4 + ulong(a.l1)*b.l3 + ulong(a.l2)*b.l2 + ulong(a.l3)*b.l1 + ulong(a.l4)*b.l0;\n"
        "    return p26_carry(d0, d1, d2, d3, d4);\n"
        "}\n"
        "\n"
        "static inline P26 p26_pow(P26 r, ulong exp) {\n"
        "    P26 res = {1u, 0u, 0u, 0u, 0u};\n"
        "    P26 base = p26_canon(r);\n"
        "    while (exp > 0ul) {\n"
        "        if ((exp & 1ul) != 0ul) res = p26_mul(res, base);\n"
        "        exp >>= 1;\n"
        "        if (exp > 0ul) base = p26_mul(base, base);\n"
        "    }\n"
        "    return p26_canon(res);\n"
        "}\n"
        "\n"
        "static inline P26 p26_from_u4(uint4 v) {\n"
        "    P26 m;\n"
        "    m.l0 = v.x & 0x3FFFFFFu;\n"
        "    m.l1 = ((v.x >> 26) | (v.y << 6)) & 0x3FFFFFFu;\n"
        "    m.l2 = ((v.y >> 20) | (v.z << 12)) & 0x3FFFFFFu;\n"
        "    m.l3 = ((v.z >> 14) | (v.w << 18)) & 0x3FFFFFFu;\n"
        "    m.l4 = (v.w >> 8) | (1u << 24);\n"
        "    return m;\n"
        "}\n"
        "\n"
        "static inline uint4 load_le16_pad(const device uchar *p, ulong rem, uint aligned4) {\n"
        "    if (rem >= 16ul && aligned4 != 0u) {\n"
        "        return *(const device packed_uint4 *)p;\n"
        "    }\n"
        "    uint w[4] = {0u, 0u, 0u, 0u};\n"
        "    uint n = rem < 16ul ? uint(rem) : 16u;\n"
        "    for (uint j = 0u; j < n; j++) {\n"
        "        w[j >> 2] |= uint(p[j]) << ((j & 3u) << 3);\n"
        "    }\n"
        "    return uint4(w[0], w[1], w[2], w[3]);\n"
        "}\n"
        "\n"
        "static inline void p26_mac_accum(P26 a, P26 b,\n"
        "                                 thread ulong &d0, thread ulong &d1,\n"
        "                                 thread ulong &d2, thread ulong &d3,\n"
        "                                 thread ulong &d4) {\n"
        "    ulong s1 = ulong(b.l1) * 5ul, s2 = ulong(b.l2) * 5ul;\n"
        "    ulong s3 = ulong(b.l3) * 5ul, s4 = ulong(b.l4) * 5ul;\n"
        "    d0 += ulong(a.l0)*b.l0 + ulong(a.l1)*s4 + ulong(a.l2)*s3 + ulong(a.l3)*s2 + ulong(a.l4)*s1;\n"
        "    d1 += ulong(a.l0)*b.l1 + ulong(a.l1)*b.l0 + ulong(a.l2)*s4 + ulong(a.l3)*s3 + ulong(a.l4)*s2;\n"
        "    d2 += ulong(a.l0)*b.l2 + ulong(a.l1)*b.l1 + ulong(a.l2)*b.l0 + ulong(a.l3)*s4 + ulong(a.l4)*s3;\n"
        "    d3 += ulong(a.l0)*b.l3 + ulong(a.l1)*b.l2 + ulong(a.l2)*b.l1 + ulong(a.l3)*b.l0 + ulong(a.l4)*s4;\n"
        "    d4 += ulong(a.l0)*b.l4 + ulong(a.l1)*b.l3 + ulong(a.l2)*b.l2 + ulong(a.l3)*b.l1 + ulong(a.l4)*b.l0;\n"
        "}\n"
        "\n"
        "// Single-pass coalesced 128-block (8 KiB) strided ChaCha20 + Poly1305.\n"
        "// rpows_dev[lid] = r^(4 * (127 - lid)) stored as 5 uints per entry (stride 8).\n"
        "kernel void chacha20_poly_part(\n"
        "    const device uchar *in_b [[buffer(0)]],\n"
        "    device uchar *out_b [[buffer(1)]],\n"
        "    const device uint *rpows_dev [[buffer(2)]],\n"
        "    device uint *part_h [[buffer(3)]],\n"
        "    device ulong *part_blks [[buffer(4)]],\n"
        "    constant CcPolyPartP &P [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint red[128 * 5];\n"
        "    const P26 r1 = {P.r1[0], P.r1[1], P.r1[2], P.r1[3], P.r1[4]};\n"
        "    const P26 r2 = {P.r2[0], P.r2[1], P.r2[2], P.r2[3], P.r2[4]};\n"
        "    const P26 r3 = {P.r3[0], P.r3[1], P.r3[2], P.r3[3], P.r3[4]};\n"
        "    const P26 r4 = {P.r4[0], P.r4[1], P.r4[2], P.r4[3], P.r4[4]};\n"
        "    const P26 r512 = {P.r512[0], P.r512[1], P.r512[2], P.r512[3], P.r512[4]};\n"
        "    const ulong full_cc = P.n_bytes >> 6;\n"
        "    const ulong total_chunks = full_cc >> 7;\n"
        "    const ulong c_lo = (total_chunks * ulong(tgid)) / ulong(P.ntg);\n"
        "    const ulong c_hi = (total_chunks * ulong(tgid + 1u)) / ulong(P.ntg);\n"
        "    const ulong tail_pos = total_chunks << 13;\n"
        "    P26 h = {0u, 0u, 0u, 0u, 0u};\n"
        "    for (ulong c = c_lo; c < c_hi; c++) {\n"
        "        const ulong blk = (c << 7) + ulong(lid);\n"
        "        const ulong pos = blk << 6;\n"
        "        uint4 v0, v1, v2, v3;\n"
        "        if (P.do_enc != 0u) {\n"
        "            uint4 k0, k1, k2, k3;\n"
        "            chacha20_block_regs(P.key, P.nonce, 1u + uint(blk), k0, k1, k2, k3);\n"
        "            if (P.aligned4 != 0u) {\n"
        "                const device packed_uint4 *ip = (const device packed_uint4 *)(in_b + pos);\n"
        "                device packed_uint4 *op = (device packed_uint4 *)(out_b + pos);\n"
        "                v0 = uint4(ip[0]) ^ k0; v1 = uint4(ip[1]) ^ k1;\n"
        "                v2 = uint4(ip[2]) ^ k2; v3 = uint4(ip[3]) ^ k3;\n"
        "                op[0] = v0; op[1] = v1; op[2] = v2; op[3] = v3;\n"
        "            } else {\n"
        "                v0 = load_le16_pad(in_b + pos + 0ul, 16ul, 0u) ^ k0;\n"
        "                v1 = load_le16_pad(in_b + pos + 16ul, 16ul, 0u) ^ k1;\n"
        "                v2 = load_le16_pad(in_b + pos + 32ul, 16ul, 0u) ^ k2;\n"
        "                v3 = load_le16_pad(in_b + pos + 48ul, 16ul, 0u) ^ k3;\n"
        "                uint w[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,\n"
        "                              v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};\n"
        "                for (uint j = 0u; j < 64u; j++) {\n"
        "                    out_b[pos + j] = uchar((w[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            if (P.aligned4 != 0u) {\n"
        "                const device packed_uint4 *ip = (const device packed_uint4 *)(in_b + pos);\n"
        "                v0 = uint4(ip[0]); v1 = uint4(ip[1]);\n"
        "                v2 = uint4(ip[2]); v3 = uint4(ip[3]);\n"
        "            } else {\n"
        "                v0 = load_le16_pad(in_b + pos + 0ul, 16ul, 0u);\n"
        "                v1 = load_le16_pad(in_b + pos + 16ul, 16ul, 0u);\n"
        "                v2 = load_le16_pad(in_b + pos + 32ul, 16ul, 0u);\n"
        "                v3 = load_le16_pad(in_b + pos + 48ul, 16ul, 0u);\n"
        "            }\n"
        "        }\n"
        "        ulong d0 = 0ul, d1 = 0ul, d2 = 0ul, d3 = 0ul, d4 = 0ul;\n"
        "        if (c > c_lo) p26_mac_accum(h, r512, d0, d1, d2, d3, d4);\n"
        "        p26_mac_accum(p26_from_u4(v0), r4, d0, d1, d2, d3, d4);\n"
        "        p26_mac_accum(p26_from_u4(v1), r3, d0, d1, d2, d3, d4);\n"
        "        p26_mac_accum(p26_from_u4(v2), r2, d0, d1, d2, d3, d4);\n"
        "        p26_mac_accum(p26_from_u4(v3), r1, d0, d1, d2, d3, d4);\n"
        "        h = p26_carry(d0, d1, d2, d3, d4);\n"
        "    }\n"
        "    if (c_hi > c_lo) {\n"
        "        const uint off = lid * 8u;\n"
        "        P26 rw = {rpows_dev[off + 0u], rpows_dev[off + 1u], rpows_dev[off + 2u],\n"
        "                  rpows_dev[off + 3u], rpows_dev[off + 4u]};\n"
        "        h = p26_mul(h, rw);\n"
        "    }\n"
        "    red[lid * 5u + 0u] = h.l0;\n"
        "    red[lid * 5u + 1u] = h.l1;\n"
        "    red[lid * 5u + 2u] = h.l2;\n"
        "    red[lid * 5u + 3u] = h.l3;\n"
        "    red[lid * 5u + 4u] = h.l4;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 64u; s > 0u; s >>= 1) {\n"
        "        if (lid < s) {\n"
        "            P26 a = {red[lid*5u+0u], red[lid*5u+1u], red[lid*5u+2u], red[lid*5u+3u], red[lid*5u+4u]};\n"
        "            uint o = (lid + s) * 5u;\n"
        "            P26 b = {red[o+0u], red[o+1u], red[o+2u], red[o+3u], red[o+4u]};\n"
        "            P26 sm = p26_add(a, b);\n"
        "            red[lid*5u+0u] = sm.l0; red[lid*5u+1u] = sm.l1;\n"
        "            red[lid*5u+2u] = sm.l2; red[lid*5u+3u] = sm.l3; red[lid*5u+4u] = sm.l4;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        P26 g = {red[0], red[1], red[2], red[3], red[4]};\n"
        "        ulong pblks = (c_hi - c_lo) << 9;\n"
        "        if (tgid + 1u == P.ntg && tail_pos < P.n_bytes) {\n"
        "            ulong pos = tail_pos;\n"
        "            while (pos < P.n_bytes) {\n"
        "                ulong cc_blk = pos >> 6;\n"
        "                ulong rem = P.n_bytes - pos;\n"
        "                uint take = rem < 64ul ? uint(rem) : 64u;\n"
        "                uchar buf64[64];\n"
        "                for (uint j = 0u; j < 64u; j++) buf64[j] = 0u;\n"
        "                if (P.do_enc != 0u) {\n"
        "                    uint4 k0, k1, k2, k3;\n"
        "                    chacha20_block_regs(P.key, P.nonce, 1u + uint(cc_blk), k0, k1, k2, k3);\n"
        "                    uint kw[16] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w,\n"
        "                                   k2.x, k2.y, k2.z, k2.w, k3.x, k3.y, k3.z, k3.w};\n"
        "                    for (uint j = 0u; j < take; j++) {\n"
        "                        uchar kb = uchar((kw[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "                        uchar cb = in_b[pos + j] ^ kb;\n"
        "                        out_b[pos + j] = cb;\n"
        "                        buf64[j] = cb;\n"
        "                    }\n"
        "                } else {\n"
        "                    for (uint j = 0u; j < take; j++) buf64[j] = in_b[pos + j];\n"
        "                }\n"
        "                uint nb16 = (take + 15u) >> 4;\n"
        "                for (uint bi = 0u; bi < nb16; bi++) {\n"
        "                    uint w0 = uint(buf64[bi*16u+0u]) | (uint(buf64[bi*16u+1u]) << 8) |\n"
        "                              (uint(buf64[bi*16u+2u]) << 16) | (uint(buf64[bi*16u+3u]) << 24);\n"
        "                    uint w1 = uint(buf64[bi*16u+4u]) | (uint(buf64[bi*16u+5u]) << 8) |\n"
        "                              (uint(buf64[bi*16u+6u]) << 16) | (uint(buf64[bi*16u+7u]) << 24);\n"
        "                    uint w2 = uint(buf64[bi*16u+8u]) | (uint(buf64[bi*16u+9u]) << 8) |\n"
        "                              (uint(buf64[bi*16u+10u]) << 16) | (uint(buf64[bi*16u+11u]) << 24);\n"
        "                    uint w3 = uint(buf64[bi*16u+12u]) | (uint(buf64[bi*16u+13u]) << 8) |\n"
        "                              (uint(buf64[bi*16u+14u]) << 16) | (uint(buf64[bi*16u+15u]) << 24);\n"
        "                    g = p26_mul(p26_add(g, p26_from_u4(uint4(w0, w1, w2, w3))), r1);\n"
        "                    pblks++;\n"
        "                }\n"
        "                pos += ulong(take);\n"
        "            }\n"
        "        }\n"
        "        g = p26_canon(g);\n"
        "        uint po = tgid * 8u;\n"
        "        part_h[po+0u] = g.l0; part_h[po+1u] = g.l1; part_h[po+2u] = g.l2;\n"
        "        part_h[po+3u] = g.l3; part_h[po+4u] = g.l4;\n"
        "        part_blks[tgid] = pblks;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void poly1305_final(\n"
        "    const device uchar *aad_b [[buffer(0)]],\n"
        "    const device uint *part_h [[buffer(1)]],\n"
        "    const device ulong *part_blks [[buffer(2)]],\n"
        "    const device uchar *tag_in [[buffer(3)]],\n"
        "    device uchar *tag_out [[buffer(4)]],\n"
        "    device uint *valid_out [[buffer(5)]],\n"
        "    constant PolyFinalP &P [[buffer(6)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (lid != 0u) return;\n"
        "    const P26 r1 = {P.r1[0], P.r1[1], P.r1[2], P.r1[3], P.r1[4]};\n"
        "    P26 ct_h = {0u, 0u, 0u, 0u, 0u};\n"
        "    ulong cb0 = 0ul, cb1 = 0ul;\n"
        "    P26 cp0 = {0u, 0u, 0u, 0u, 0u}, cp1 = {0u, 0u, 0u, 0u, 0u};\n"
        "    for (uint i = 0u; i < P.ntg; i++) {\n"
        "        ulong b = part_blks[i];\n"
        "        if (b == 0ul) continue;\n"
        "        if ((ct_h.l0 | ct_h.l1 | ct_h.l2 | ct_h.l3 | ct_h.l4) != 0u) {\n"
        "            P26 pw;\n"
        "            if (b == cb0) { pw = cp0; }\n"
        "            else if (b == cb1) { pw = cp1; }\n"
        "            else {\n"
        "                pw = p26_pow(r1, b);\n"
        "                if (cb0 == 0ul) { cb0 = b; cp0 = pw; }\n"
        "                else { cb1 = b; cp1 = pw; }\n"
        "            }\n"
        "            ct_h = p26_mul(ct_h, pw);\n"
        "        }\n"
        "        uint po = i * 8u;\n"
        "        P26 ph = {part_h[po+0u], part_h[po+1u], part_h[po+2u], part_h[po+3u], part_h[po+4u]};\n"
        "        ct_h = p26_add(ct_h, ph);\n"
        "    }\n"
        "    ct_h = p26_canon(ct_h);\n"
        "    if (P.raw_hash != 0u) {\n"
        "        device uint *uo = (device uint *)tag_out;\n"
        "        uo[0] = ct_h.l0; uo[1] = ct_h.l1; uo[2] = ct_h.l2;\n"
        "        uo[3] = ct_h.l3; uo[4] = ct_h.l4;\n"
        "        return;\n"
        "    }\n"
        "    P26 h = {0u, 0u, 0u, 0u, 0u};\n"
        "    ulong pos = 0ul;\n"
        "    while (pos < P.aad_bytes) {\n"
        "        uint4 blk = load_le16_pad(aad_b + pos, P.aad_bytes - pos, 0u);\n"
        "        h = p26_mul(p26_add(h, p26_from_u4(blk)), r1);\n"
        "        pos += 16ul;\n"
        "    }\n"
        "    const ulong ct_blocks = (P.ct_bytes + 15ul) >> 4;\n"
        "    if (ct_blocks > 0ul) {\n"
        "        if ((h.l0 | h.l1 | h.l2 | h.l3 | h.l4) != 0u) {\n"
        "            h = p26_mul(h, p26_pow(r1, ct_blocks));\n"
        "        }\n"
        "        h = p26_add(h, ct_h);\n"
        "    }\n"
        "    uint4 len_v = uint4(uint(P.aad_bytes), uint(P.aad_bytes >> 32),\n"
        "                        uint(P.ct_bytes), uint(P.ct_bytes >> 32));\n"
        "    h = p26_canon(p26_mul(p26_add(h, p26_from_u4(len_v)), r1));\n"
        "    uint f0 = h.l0 | (h.l1 << 26);\n"
        "    uint f1 = (h.l1 >> 6) | (h.l2 << 20);\n"
        "    uint f2 = (h.l2 >> 12) | (h.l3 << 14);\n"
        "    uint f3 = (h.l3 >> 18) | (h.l4 << 8);\n"
        "    ulong t0 = ulong(f0) + ulong(P.s[0]);\n"
        "    ulong t1 = ulong(f1) + ulong(P.s[1]) + (t0 >> 32);\n"
        "    ulong t2 = ulong(f2) + ulong(P.s[2]) + (t1 >> 32);\n"
        "    ulong t3 = ulong(f3) + ulong(P.s[3]) + (t2 >> 32);\n"
        "    uint tw[4] = {uint(t0), uint(t1), uint(t2), uint(t3)};\n"
        "    if (P.is_dec == 0u) {\n"
        "        for (uint j = 0u; j < 16u; j++) {\n"
        "            tag_out[j] = uchar((tw[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "        }\n"
        "    } else {\n"
        "        uint diff = 0u;\n"
        "        for (uint j = 0u; j < 16u; j++) {\n"
        "            uchar eb = uchar((tw[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "            diff |= uint(eb ^ tag_in[j]);\n"
        "        }\n"
        "        valid_out[0] = (diff == 0u) ? 1u : 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- FIPS 180-4 Zero-Spill Named-Register SHA-256 & Merkle Tree ---\n"
        "constant uint kShaK[64] = {\n"
        "    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,\n"
        "    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,\n"
        "    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,\n"
        "    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,\n"
        "    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,\n"
        "    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,\n"
        "    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,\n"
        "    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u\n"
        "};\n"
        "\n"
        "static inline uint sha_bswap(uint x) {\n"
        "    return ((x & 0x000000FFu) << 24) | ((x & 0x0000FF00u) << 8) |\n"
        "           ((x & 0x00FF0000u) >> 8) | ((x & 0xFF000000u) >> 24);\n"
        "}\n"
        "\n"
        "#define SHA_ROTR(x, n) rotate((x), 32u - (n))\n"
        "#define SHA_STEP(a, b, c, d, e, f, g, h, wv, kv) do { \\\n"
        "    uint s1 = SHA_ROTR(e, 6u) ^ SHA_ROTR(e, 11u) ^ SHA_ROTR(e, 25u); \\\n"
        "    uint ch = (e & f) ^ ((~e) & g); \\\n"
        "    uint t1 = h + s1 + ch + (kv) + (wv); \\\n"
        "    uint s0 = SHA_ROTR(a, 2u) ^ SHA_ROTR(a, 13u) ^ SHA_ROTR(a, 22u); \\\n"
        "    uint mj = (a & b) ^ (a & c) ^ (b & c); \\\n"
        "    d += t1; \\\n"
        "    h = t1 + s0 + mj; \\\n"
        "} while (0)\n"
        "#define SHA_WUPD(w0, w1, w9, w14) do { \\\n"
        "    uint x0 = SHA_ROTR(w1, 7u) ^ SHA_ROTR(w1, 18u) ^ (w1 >> 3); \\\n"
        "    uint x1 = SHA_ROTR(w14, 17u) ^ SHA_ROTR(w14, 19u) ^ (w14 >> 10); \\\n"
        "    w0 = w0 + x0 + w9 + x1; \\\n"
        "} while (0)\n"
        "\n"
        "static inline void sha256_compress_regs(\n"
        "    thread uint &h0, thread uint &h1, thread uint &h2, thread uint &h3,\n"
        "    thread uint &h4, thread uint &h5, thread uint &h6, thread uint &h7,\n"
        "    uint w0, uint w1, uint w2, uint w3, uint w4, uint w5, uint w6, uint w7,\n"
        "    uint w8, uint w9, uint w10, uint w11, uint w12, uint w13, uint w14, uint w15) {\n"
        "    uint a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;\n"
        "    SHA_STEP(a,b,c,d,e,f,g,h, w0,  kShaK[0]);  SHA_STEP(h,a,b,c,d,e,f,g, w1,  kShaK[1]);\n"
        "    SHA_STEP(g,h,a,b,c,d,e,f, w2,  kShaK[2]);  SHA_STEP(f,g,h,a,b,c,d,e, w3,  kShaK[3]);\n"
        "    SHA_STEP(e,f,g,h,a,b,c,d, w4,  kShaK[4]);  SHA_STEP(d,e,f,g,h,a,b,c, w5,  kShaK[5]);\n"
        "    SHA_STEP(c,d,e,f,g,h,a,b, w6,  kShaK[6]);  SHA_STEP(b,c,d,e,f,g,h,a, w7,  kShaK[7]);\n"
        "    SHA_STEP(a,b,c,d,e,f,g,h, w8,  kShaK[8]);  SHA_STEP(h,a,b,c,d,e,f,g, w9,  kShaK[9]);\n"
        "    SHA_STEP(g,h,a,b,c,d,e,f, w10, kShaK[10]); SHA_STEP(f,g,h,a,b,c,d,e, w11, kShaK[11]);\n"
        "    SHA_STEP(e,f,g,h,a,b,c,d, w12, kShaK[12]); SHA_STEP(d,e,f,g,h,a,b,c, w13, kShaK[13]);\n"
        "    SHA_STEP(c,d,e,f,g,h,a,b, w14, kShaK[14]); SHA_STEP(b,c,d,e,f,g,h,a, w15, kShaK[15]);\n"
        "    for (uint r = 16u; r < 64u; r += 16u) {\n"
        "        SHA_WUPD(w0,w1,w9,w14);    SHA_STEP(a,b,c,d,e,f,g,h, w0,  kShaK[r+0u]);\n"
        "        SHA_WUPD(w1,w2,w10,w15);   SHA_STEP(h,a,b,c,d,e,f,g, w1,  kShaK[r+1u]);\n"
        "        SHA_WUPD(w2,w3,w11,w0);    SHA_STEP(g,h,a,b,c,d,e,f, w2,  kShaK[r+2u]);\n"
        "        SHA_WUPD(w3,w4,w12,w1);    SHA_STEP(f,g,h,a,b,c,d,e, w3,  kShaK[r+3u]);\n"
        "        SHA_WUPD(w4,w5,w13,w2);    SHA_STEP(e,f,g,h,a,b,c,d, w4,  kShaK[r+4u]);\n"
        "        SHA_WUPD(w5,w6,w14,w3);    SHA_STEP(d,e,f,g,h,a,b,c, w5,  kShaK[r+5u]);\n"
        "        SHA_WUPD(w6,w7,w15,w4);    SHA_STEP(c,d,e,f,g,h,a,b, w6,  kShaK[r+6u]);\n"
        "        SHA_WUPD(w7,w8,w0,w5);     SHA_STEP(b,c,d,e,f,g,h,a, w7,  kShaK[r+7u]);\n"
        "        SHA_WUPD(w8,w9,w1,w6);     SHA_STEP(a,b,c,d,e,f,g,h, w8,  kShaK[r+8u]);\n"
        "        SHA_WUPD(w9,w10,w2,w7);    SHA_STEP(h,a,b,c,d,e,f,g, w9,  kShaK[r+9u]);\n"
        "        SHA_WUPD(w10,w11,w3,w8);   SHA_STEP(g,h,a,b,c,d,e,f, w10, kShaK[r+10u]);\n"
        "        SHA_WUPD(w11,w12,w4,w9);   SHA_STEP(f,g,h,a,b,c,d,e, w11, kShaK[r+11u]);\n"
        "        SHA_WUPD(w12,w13,w5,w10);  SHA_STEP(e,f,g,h,a,b,c,d, w12, kShaK[r+12u]);\n"
        "        SHA_WUPD(w13,w14,w6,w11);  SHA_STEP(d,e,f,g,h,a,b,c, w13, kShaK[r+13u]);\n"
        "        SHA_WUPD(w14,w15,w7,w12);  SHA_STEP(c,d,e,f,g,h,a,b, w14, kShaK[r+14u]);\n"
        "        SHA_WUPD(w15,w0,w8,w13);   SHA_STEP(b,c,d,e,f,g,h,a, w15, kShaK[r+15u]);\n"
        "    }\n"
        "    h0 += a; h1 += b; h2 += c; h3 += d;\n"
        "    h4 += e; h5 += f; h6 += g; h7 += h;\n"
        "}\n"
        "\n"
        "static inline void sha256_hash_msg_dev(\n"
        "    const device uchar *data, ulong len, uint aligned4,\n"
        "    thread uint &h0, thread uint &h1, thread uint &h2, thread uint &h3,\n"
        "    thread uint &h4, thread uint &h5, thread uint &h6, thread uint &h7) {\n"
        "    h0 = 0x6a09e667u; h1 = 0xbb67ae85u; h2 = 0x3c6ef372u; h3 = 0xa54ff53au;\n"
        "    h4 = 0x510e527fu; h5 = 0x9b05688cu; h6 = 0x1f83d9abu; h7 = 0x5be0cd19u;\n"
        "    ulong pos = 0ul;\n"
        "    while (pos + 64ul <= len) {\n"
        "        uint w[16];\n"
        "        if (aligned4 != 0u) {\n"
        "            const device packed_uint4 *p4 = (const device packed_uint4 *)(data + pos);\n"
        "            uint4 v0 = p4[0], v1 = p4[1], v2 = p4[2], v3 = p4[3];\n"
        "            w[0] = sha_bswap(v0.x); w[1] = sha_bswap(v0.y); w[2] = sha_bswap(v0.z); w[3] = sha_bswap(v0.w);\n"
        "            w[4] = sha_bswap(v1.x); w[5] = sha_bswap(v1.y); w[6] = sha_bswap(v1.z); w[7] = sha_bswap(v1.w);\n"
        "            w[8] = sha_bswap(v2.x); w[9] = sha_bswap(v2.y); w[10] = sha_bswap(v2.z); w[11] = sha_bswap(v2.w);\n"
        "            w[12] = sha_bswap(v3.x); w[13] = sha_bswap(v3.y); w[14] = sha_bswap(v3.z); w[15] = sha_bswap(v3.w);\n"
        "        } else {\n"
        "            for (uint i = 0u; i < 16u; i++) {\n"
        "                ulong o = pos + ulong(i) * 4ul;\n"
        "                w[i] = (uint(data[o]) << 24) | (uint(data[o+1ul]) << 16) |\n"
        "                       (uint(data[o+2ul]) << 8) | uint(data[o+3ul]);\n"
        "            }\n"
        "        }\n"
        "        sha256_compress_regs(h0,h1,h2,h3,h4,h5,h6,h7,\n"
        "            w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15]);\n"
        "        pos += 64ul;\n"
        "    }\n"
        "    uint rem = uint(len - pos);\n"
        "    uint w[16];\n"
        "    for (uint i = 0u; i < 16u; i++) w[i] = 0u;\n"
        "    for (uint j = 0u; j < rem; j++) {\n"
        "        w[j >> 2] |= uint(data[pos + j]) << ((3u - (j & 3u)) << 3);\n"
        "    }\n"
        "    w[rem >> 2] |= 0x80u << ((3u - (rem & 3u)) << 3);\n"
        "    ulong bit_len = len << 3;\n"
        "    if (rem >= 56u) {\n"
        "        sha256_compress_regs(h0,h1,h2,h3,h4,h5,h6,h7,\n"
        "            w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15]);\n"
        "        for (uint i = 0u; i < 14u; i++) w[i] = 0u;\n"
        "    }\n"
        "    w[14] = uint(bit_len >> 32);\n"
        "    w[15] = uint(bit_len);\n"
        "    sha256_compress_regs(h0,h1,h2,h3,h4,h5,h6,h7,\n"
        "        w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15]);\n"
        "}\n"
        "\n"
        "static inline void sha256_hash_64_words(\n"
        "    uint l0, uint l1, uint l2, uint l3, uint l4, uint l5, uint l6, uint l7,\n"
        "    uint r0, uint r1, uint r2, uint r3, uint r4, uint r5, uint r6, uint r7,\n"
        "    thread uint &o0, thread uint &o1, thread uint &o2, thread uint &o3,\n"
        "    thread uint &o4, thread uint &o5, thread uint &o6, thread uint &o7) {\n"
        "    o0 = 0x6a09e667u; o1 = 0xbb67ae85u; o2 = 0x3c6ef372u; o3 = 0xa54ff53au;\n"
        "    o4 = 0x510e527fu; o5 = 0x9b05688cu; o6 = 0x1f83d9abu; o7 = 0x5be0cd19u;\n"
        "    sha256_compress_regs(o0,o1,o2,o3,o4,o5,o6,o7,\n"
        "        l0,l1,l2,l3,l4,l5,l6,l7,r0,r1,r2,r3,r4,r5,r6,r7);\n"
        "    sha256_compress_regs(o0,o1,o2,o3,o4,o5,o6,o7,\n"
        "        0x80000000u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,512u);\n"
        "}\n"
        "\n"
        "static inline void store_digest(device uchar *dst, uint aligned4,\n"
        "                                uint h0, uint h1, uint h2, uint h3,\n"
        "                                uint h4, uint h5, uint h6, uint h7) {\n"
        "    uint4 d0 = uint4(sha_bswap(h0), sha_bswap(h1), sha_bswap(h2), sha_bswap(h3));\n"
        "    uint4 d1 = uint4(sha_bswap(h4), sha_bswap(h5), sha_bswap(h6), sha_bswap(h7));\n"
        "    if (aligned4 != 0u) {\n"
        "        device packed_uint4 *op = (device packed_uint4 *)dst;\n"
        "        op[0] = d0; op[1] = d1;\n"
        "    } else {\n"
        "        uint w[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};\n"
        "        for (uint j = 0u; j < 32u; j++) {\n"
        "            dst[j] = uchar((w[j >> 2] >> ((j & 3u) << 3)) & 255u);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Coalesced TG-staged SHA-256 batch for aligned msg_bytes <= 256 (multiple of 4).\n"
        "kernel void sha256_batch_fast(\n"
        "    const device uint *msgs [[buffer(0)]],\n"
        "    device uint *digests [[buffer(1)]],\n"
        "    constant ShaBatchP &P [[buffer(2)]],\n"
        "    threadgroup uint *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    const ulong base = ulong(tgid) * 64ul;\n"
        "    const uint cnt = uint(min(64ul, P.batch - base));\n"
        "    const uint wpm = uint(P.msg_bytes >> 2);\n"
        "    const uint total_w = cnt * wpm;\n"
        "    const device uint *src = msgs + base * ulong(wpm);\n"
        "    const uint total_q = total_w >> 2;\n"
        "    for (uint q = lid; q < total_q; q += 64u) {\n"
        "        uint4 v = *(const device packed_uint4 *)(src + q * 4u);\n"
        "        sm[q*4u+0u] = sha_bswap(v.x); sm[q*4u+1u] = sha_bswap(v.y);\n"
        "        sm[q*4u+2u] = sha_bswap(v.z); sm[q*4u+3u] = sha_bswap(v.w);\n"
        "    }\n"
        "    for (uint i = (total_q << 2) + lid; i < total_w; i += 64u) {\n"
        "        sm[i] = sha_bswap(src[i]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint h0 = 0x6a09e667u, h1 = 0xbb67ae85u, h2 = 0x3c6ef372u, h3 = 0xa54ff53au;\n"
        "    uint h4 = 0x510e527fu, h5 = 0x9b05688cu, h6 = 0x1f83d9abu, h7 = 0x5be0cd19u;\n"
        "    if (lid < cnt) {\n"
        "        threadgroup const uint *mp = sm + lid * wpm;\n"
        "        uint wp = 0u;\n"
        "        while (wp + 16u <= wpm) {\n"
        "            sha256_compress_regs(h0,h1,h2,h3,h4,h5,h6,h7,\n"
        "                mp[wp+0u],mp[wp+1u],mp[wp+2u],mp[wp+3u],mp[wp+4u],mp[wp+5u],mp[wp+6u],mp[wp+7u],\n"
        "                mp[wp+8u],mp[wp+9u],mp[wp+10u],mp[wp+11u],mp[wp+12u],mp[wp+13u],mp[wp+14u],mp[wp+15u]);\n"
        "            wp += 16u;\n"
        "        }\n"
        "        uint rem_w = wpm - wp;\n"
        "        uint w[16];\n"
        "        for (uint i = 0u; i < 16u; i++) w[i] = (i < rem_w) ? mp[wp + i] : 0u;\n"
        "        w[rem_w] = 0x80000000u;\n"
        "        ulong bit_len = P.msg_bytes << 3;\n"
        "        if (rem_w >= 14u) {\n"
        "            sha256_compress_regs(h0,h1,h2,h3,h4,h5,h6,h7,\n"
        "                w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15]);\n"
        "            for (uint i = 0u; i < 14u; i++) w[i] = 0u;\n"
        "        }\n"
        "        w[14] = uint(bit_len >> 32);\n"
        "        w[15] = uint(bit_len);\n"
        "        sha256_compress_regs(h0,h1,h2,h3,h4,h5,h6,h7,\n"
        "            w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < cnt) {\n"
        "        uint o = lid * 8u;\n"
        "        sm[o+0u] = sha_bswap(h0); sm[o+1u] = sha_bswap(h1);\n"
        "        sm[o+2u] = sha_bswap(h2); sm[o+3u] = sha_bswap(h3);\n"
        "        sm[o+4u] = sha_bswap(h4); sm[o+5u] = sha_bswap(h5);\n"
        "        sm[o+6u] = sha_bswap(h6); sm[o+7u] = sha_bswap(h7);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device uint *dst = digests + base * 8ul;\n"
        "    const uint out_q = cnt * 2u;\n"
        "    for (uint q = lid; q < out_q; q += 64u) {\n"
        "        *(device packed_uint4 *)(dst + q * 4u) =\n"
        "            uint4(sm[q*4u+0u], sm[q*4u+1u], sm[q*4u+2u], sm[q*4u+3u]);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sha256_batch_gen(\n"
        "    const device uchar *msgs [[buffer(0)]],\n"
        "    device uchar *digests [[buffer(1)]],\n"
        "    constant ShaBatchP &P [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    const ulong idx = ulong(gid);\n"
        "    if (idx >= P.batch) return;\n"
        "    uint h0, h1, h2, h3, h4, h5, h6, h7;\n"
        "    const uint a4 = (P.aligned4 != 0u && (P.msg_bytes & 3ul) == 0ul) ? 1u : 0u;\n"
        "    sha256_hash_msg_dev(msgs + idx * P.msg_bytes, P.msg_bytes, a4,\n"
        "                        h0, h1, h2, h3, h4, h5, h6, h7);\n"
        "    store_digest(digests + idx * 32ul, P.aligned4, h0, h1, h2, h3, h4, h5, h6, h7);\n"
        "}\n"
        "\n"
        "// Coalesced TG-staged 64/128-leaf Merkle subtree reduction (leaf_bytes <= 256, 4B aligned).\n"
        "kernel void merkle_leaf_sub64_fast(\n"
        "    const device uint *leaves [[buffer(0)]],\n"
        "    device uchar *sub_roots [[buffer(1)]],\n"
        "    device uchar *nodes_out [[buffer(2)]],\n"
        "    device uchar *root_out [[buffer(3)]],\n"
        "    constant MerkleLeafP &P [[buffer(4)]],\n"
        "    threadgroup uint *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    const uint ssz = P.sub_size;\n"
        "    const ulong leaf0 = ulong(tgid) * ulong(ssz);\n"
        "    const uint wpm = uint(P.leaf_bytes >> 2);\n"
        "    const uint total_w = ssz * wpm;\n"
        "    const device uint *src = leaves + leaf0 * ulong(wpm);\n"
        "    const uint total_q = total_w >> 2;\n"
        "    for (uint q = lid; q < total_q; q += ssz) {\n"
        "        uint4 v = *(const device packed_uint4 *)(src + q * 4u);\n"
        "        sm[q*4u+0u] = sha_bswap(v.x); sm[q*4u+1u] = sha_bswap(v.y);\n"
        "        sm[q*4u+2u] = sha_bswap(v.z); sm[q*4u+3u] = sha_bswap(v.w);\n"
        "    }\n"
        "    for (uint i = (total_q << 2) + lid; i < total_w; i += ssz) {\n"
        "        sm[i] = sha_bswap(src[i]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint h0 = 0x6a09e667u, h1 = 0xbb67ae85u, h2 = 0x3c6ef372u, h3 = 0xa54ff53au;\n"
        "    uint h4 = 0x510e527fu, h5 = 0x9b05688cu, h6 = 0x1f83d9abu, h7 = 0x5be0cd19u;\n"
        "    {\n"
        "        threadgroup const uint *mp = sm + lid * wpm;\n"
        "        uint wp = 0u;\n"
        "        while (wp + 16u <= wpm) {\n"
        "            sha256_compress_regs(h0,h1,h2,h3,h4,h5,h6,h7,\n"
        "                mp[wp+0u],mp[wp+1u],mp[wp+2u],mp[wp+3u],mp[wp+4u],mp[wp+5u],mp[wp+6u],mp[wp+7u],\n"
        "                mp[wp+8u],mp[wp+9u],mp[wp+10u],mp[wp+11u],mp[wp+12u],mp[wp+13u],mp[wp+14u],mp[wp+15u]);\n"
        "            wp += 16u;\n"
        "        }\n"
        "        uint rem_w = wpm - wp;\n"
        "        uint w[16];\n"
        "        for (uint i = 0u; i < 16u; i++) w[i] = (i < rem_w) ? mp[wp + i] : 0u;\n"
        "        w[rem_w] = 0x80000000u;\n"
        "        ulong bit_len = P.leaf_bytes << 3;\n"
        "        if (rem_w >= 14u) {\n"
        "            sha256_compress_regs(h0,h1,h2,h3,h4,h5,h6,h7,\n"
        "                w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15]);\n"
        "            for (uint i = 0u; i < 14u; i++) w[i] = 0u;\n"
        "        }\n"
        "        w[14] = uint(bit_len >> 32);\n"
        "        w[15] = uint(bit_len);\n"
        "        sha256_compress_regs(h0,h1,h2,h3,h4,h5,h6,h7,\n"
        "            w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12],w[13],w[14],w[15]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    {\n"
        "        uint o = lid * 8u;\n"
        "        sm[o+0u]=h0; sm[o+1u]=h1; sm[o+2u]=h2; sm[o+3u]=h3;\n"
        "        sm[o+4u]=h4; sm[o+5u]=h5; sm[o+6u]=h6; sm[o+7u]=h7;\n"
        "        if (P.write_nodes != 0u) {\n"
        "            ulong ni = (P.total_leaves - 1ul) + leaf0 + ulong(lid);\n"
        "            store_digest(nodes_out + ni * 32ul, P.aligned4, h0,h1,h2,h3,h4,h5,h6,h7);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint cur = ssz;\n"
        "    ulong lvl_tot = P.total_leaves;\n"
        "    ulong lvl_off = leaf0;\n"
        "    while (cur > 1u) {\n"
        "        uint nxt = cur >> 1;\n"
        "        lvl_tot >>= 1;\n"
        "        lvl_off >>= 1;\n"
        "        uint o0=0u,o1=0u,o2=0u,o3=0u,o4=0u,o5=0u,o6=0u,o7=0u;\n"
        "        if (lid < nxt) {\n"
        "            uint lo = (lid * 2u) * 8u;\n"
        "            uint ro = (lid * 2u + 1u) * 8u;\n"
        "            sha256_hash_64_words(\n"
        "                sm[lo+0u],sm[lo+1u],sm[lo+2u],sm[lo+3u],sm[lo+4u],sm[lo+5u],sm[lo+6u],sm[lo+7u],\n"
        "                sm[ro+0u],sm[ro+1u],sm[ro+2u],sm[ro+3u],sm[ro+4u],sm[ro+5u],sm[ro+6u],sm[ro+7u],\n"
        "                o0,o1,o2,o3,o4,o5,o6,o7);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < nxt) {\n"
        "            uint oo = lid * 8u;\n"
        "            sm[oo+0u]=o0; sm[oo+1u]=o1; sm[oo+2u]=o2; sm[oo+3u]=o3;\n"
        "            sm[oo+4u]=o4; sm[oo+5u]=o5; sm[oo+6u]=o6; sm[oo+7u]=o7;\n"
        "            if (P.write_nodes != 0u) {\n"
        "                ulong ni = (lvl_tot - 1ul) + lvl_off + ulong(lid);\n"
        "                store_digest(nodes_out + ni * 32ul, P.aligned4, o0,o1,o2,o3,o4,o5,o6,o7);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        cur = nxt;\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        if (P.write_root != 0u) {\n"
        "            store_digest(root_out, P.aligned4,\n"
        "                sm[0],sm[1],sm[2],sm[3],sm[4],sm[5],sm[6],sm[7]);\n"
        "        } else {\n"
        "            store_digest(sub_roots + ulong(tgid) * 32ul, 1u,\n"
        "                sm[0],sm[1],sm[2],sm[3],sm[4],sm[5],sm[6],sm[7]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Binary SHA-256 Merkle Leaf + 7-Level In-TG Subtree Reduction (sub_size <= 128).\n"
        "kernel void merkle_leaf_sub128(\n"
        "    const device uchar *leaves [[buffer(0)]],\n"
        "    device uchar *sub_roots [[buffer(1)]],\n"
        "    device uchar *nodes_out [[buffer(2)]],\n"
        "    device uchar *root_out [[buffer(3)]],\n"
        "    constant MerkleLeafP &P [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint sm[128 * 8]; // 4 KiB\n"
        "    const ulong leaf0 = ulong(tgid) * ulong(P.sub_size);\n"
        "    if (lid < P.sub_size) {\n"
        "        uint h0, h1, h2, h3, h4, h5, h6, h7;\n"
        "        const uint a4 = (P.aligned4 != 0u && (P.leaf_bytes & 3ul) == 0ul) ? 1u : 0u;\n"
        "        sha256_hash_msg_dev(leaves + (leaf0 + ulong(lid)) * P.leaf_bytes,\n"
        "                            P.leaf_bytes, a4, h0, h1, h2, h3, h4, h5, h6, h7);\n"
        "        uint o = lid * 8u;\n"
        "        sm[o+0u]=h0; sm[o+1u]=h1; sm[o+2u]=h2; sm[o+3u]=h3;\n"
        "        sm[o+4u]=h4; sm[o+5u]=h5; sm[o+6u]=h6; sm[o+7u]=h7;\n"
        "        if (P.write_nodes != 0u) {\n"
        "            ulong ni = (P.total_leaves - 1ul) + leaf0 + ulong(lid);\n"
        "            store_digest(nodes_out + ni * 32ul, P.aligned4, h0,h1,h2,h3,h4,h5,h6,h7);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint cur = P.sub_size;\n"
        "    ulong lvl_tot = P.total_leaves;\n"
        "    ulong lvl_off = leaf0;\n"
        "    while (cur > 1u) {\n"
        "        uint nxt = cur >> 1;\n"
        "        lvl_tot >>= 1;\n"
        "        lvl_off >>= 1;\n"
        "        uint o0=0u,o1=0u,o2=0u,o3=0u,o4=0u,o5=0u,o6=0u,o7=0u;\n"
        "        if (lid < nxt) {\n"
        "            uint lo = (lid * 2u) * 8u;\n"
        "            uint ro = (lid * 2u + 1u) * 8u;\n"
        "            sha256_hash_64_words(\n"
        "                sm[lo+0u],sm[lo+1u],sm[lo+2u],sm[lo+3u],sm[lo+4u],sm[lo+5u],sm[lo+6u],sm[lo+7u],\n"
        "                sm[ro+0u],sm[ro+1u],sm[ro+2u],sm[ro+3u],sm[ro+4u],sm[ro+5u],sm[ro+6u],sm[ro+7u],\n"
        "                o0,o1,o2,o3,o4,o5,o6,o7);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < nxt) {\n"
        "            uint oo = lid * 8u;\n"
        "            sm[oo+0u]=o0; sm[oo+1u]=o1; sm[oo+2u]=o2; sm[oo+3u]=o3;\n"
        "            sm[oo+4u]=o4; sm[oo+5u]=o5; sm[oo+6u]=o6; sm[oo+7u]=o7;\n"
        "            if (P.write_nodes != 0u) {\n"
        "                ulong ni = (lvl_tot - 1ul) + lvl_off + ulong(lid);\n"
        "                store_digest(nodes_out + ni * 32ul, P.aligned4, o0,o1,o2,o3,o4,o5,o6,o7);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        cur = nxt;\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        if (P.write_root != 0u) {\n"
        "            store_digest(root_out, P.aligned4,\n"
        "                sm[0],sm[1],sm[2],sm[3],sm[4],sm[5],sm[6],sm[7]);\n"
        "        } else {\n"
        "            store_digest(sub_roots + ulong(tgid) * 32ul, 1u,\n"
        "                sm[0],sm[1],sm[2],sm[3],sm[4],sm[5],sm[6],sm[7]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void merkle_level_sub128(\n"
        "    const device uchar *in_roots [[buffer(0)]],\n"
        "    device uchar *out_roots [[buffer(1)]],\n"
        "    device uchar *nodes_out [[buffer(2)]],\n"
        "    device uchar *root_out [[buffer(3)]],\n"
        "    constant MerkleLvlP &P [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint sm[128 * 8];\n"
        "    const ulong idx0 = ulong(tgid) * ulong(P.sub_size);\n"
        "    const uint total_q = P.sub_size * 2u;\n"
        "    const device uint *sp4 = (const device uint *)(in_roots + idx0 * 32ul);\n"
        "    for (uint q = lid; q < total_q; q += 128u) {\n"
        "        uint4 v = *(const device packed_uint4 *)(sp4 + q * 4u);\n"
        "        sm[q*4u+0u] = sha_bswap(v.x); sm[q*4u+1u] = sha_bswap(v.y);\n"
        "        sm[q*4u+2u] = sha_bswap(v.z); sm[q*4u+3u] = sha_bswap(v.w);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint cur = P.sub_size;\n"
        "    ulong lvl_tot = P.total_in;\n"
        "    ulong lvl_off = idx0;\n"
        "    while (cur > 1u) {\n"
        "        uint nxt = cur >> 1;\n"
        "        lvl_tot >>= 1;\n"
        "        lvl_off >>= 1;\n"
        "        uint o0=0u,o1=0u,o2=0u,o3=0u,o4=0u,o5=0u,o6=0u,o7=0u;\n"
        "        if (lid < nxt) {\n"
        "            uint lo = (lid * 2u) * 8u;\n"
        "            uint ro = (lid * 2u + 1u) * 8u;\n"
        "            sha256_hash_64_words(\n"
        "                sm[lo+0u],sm[lo+1u],sm[lo+2u],sm[lo+3u],sm[lo+4u],sm[lo+5u],sm[lo+6u],sm[lo+7u],\n"
        "                sm[ro+0u],sm[ro+1u],sm[ro+2u],sm[ro+3u],sm[ro+4u],sm[ro+5u],sm[ro+6u],sm[ro+7u],\n"
        "                o0,o1,o2,o3,o4,o5,o6,o7);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < nxt) {\n"
        "            uint oo = lid * 8u;\n"
        "            sm[oo+0u]=o0; sm[oo+1u]=o1; sm[oo+2u]=o2; sm[oo+3u]=o3;\n"
        "            sm[oo+4u]=o4; sm[oo+5u]=o5; sm[oo+6u]=o6; sm[oo+7u]=o7;\n"
        "            if (P.write_nodes != 0u) {\n"
        "                ulong ni = (lvl_tot - 1ul) + lvl_off + ulong(lid);\n"
        "                store_digest(nodes_out + ni * 32ul, 0u, o0,o1,o2,o3,o4,o5,o6,o7);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        cur = nxt;\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        if (P.write_root != 0u) {\n"
        "            store_digest(root_out, 0u,\n"
        "                sm[0],sm[1],sm[2],sm[3],sm[4],sm[5],sm[6],sm[7]);\n"
        "        } else {\n"
        "            store_digest(out_roots + ulong(tgid) * 32ul, 1u,\n"
        "                sm[0],sm[1],sm[2],sm[3],sm[4],sm[5],sm[6],sm[7]);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shader Library 3: FIPS 203 ML-KEM Kyber & 32-Bit FHE Negacyclic NTT
// ---------------------------------------------------------------------------

static NSString *crypto_ntt_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct KyberP { ulong batch; uint dir, pad0; };\n"
        "struct NttU32P {\n"
        "    ulong batch;\n"
        "    uint n, q, n_inv, n_inv_q, dir, pad0;\n"
        "};\n"
        "\n"
        "static inline uint kyber_norm_s16(short s) {\n"
        "    int x = int(s);\n"
        "    int q = mulhi(x, 1290167);\n"
        "    x -= q * 3329;\n"
        "    if (x < 0) x += 3329;\n"
        "    if (x >= 3329) x -= 3329;\n"
        "    if (x < 0) x += 3329;\n"
        "    return uint(x);\n"
        "}\n"
        "\n"
        "static inline uint kyber_mul_u(uint a, uint b) {\n"
        "    uint p = a * b;\n"
        "    uint q = mulhi(p, 1290167u);\n"
        "    uint r = p - q * 3329u;\n"
        "    return r >= 3329u ? (r - 3329u) : r;\n"
        "}\n"
        "\n"
        "static inline uint kyber_add_u(uint a, uint b) {\n"
        "    uint s = a + b;\n"
        "    return s >= 3329u ? (s - 3329u) : s;\n"
        "}\n"
        "\n"
        "static inline uint kyber_sub_u(uint a, uint b) {\n"
        "    return a >= b ? (a - b) : (a + 3329u - b);\n"
        "}\n"
        "\n"
        "#define KYBER_CT_REG(u, v, z) do { \\\n"
        "    uint _t = kyber_mul_u((v), (z)); \\\n"
        "    (v) = kyber_sub_u((u), _t); \\\n"
        "    (u) = kyber_add_u((u), _t); \\\n"
        "} while (0)\n"
        "\n"
        "#define KYBER_GS_REG(u, v, z) do { \\\n"
        "    uint _s = kyber_add_u((u), (v)); \\\n"
        "    uint _d = kyber_sub_u((v), (u)); \\\n"
        "    (u) = _s; \\\n"
        "    (v) = kyber_mul_u(_d, (z)); \\\n"
        "} while (0)\n"
        "\n"
        "static inline uint kyber_ct_shuf(uint val, uint mask, uint z, uint sgl) {\n"
        "    uint partner = simd_shuffle_xor(val, mask);\n"
        "    bool hi = (sgl & mask) != 0u;\n"
        "    uint u = hi ? partner : val;\n"
        "    uint v = hi ? val : partner;\n"
        "    uint t = kyber_mul_u(v, z);\n"
        "    return hi ? kyber_sub_u(u, t) : kyber_add_u(u, t);\n"
        "}\n"
        "\n"
        "static inline uint kyber_gs_shuf(uint val, uint mask, uint z, uint sgl) {\n"
        "    uint partner = simd_shuffle_xor(val, mask);\n"
        "    bool hi = (sgl & mask) != 0u;\n"
        "    uint u = hi ? partner : val;\n"
        "    uint v = hi ? val : partner;\n"
        "    return hi ? kyber_mul_u(kyber_sub_u(v, u), z) : kyber_add_u(u, v);\n"
        "}\n"
        "\n"
        "// Zero-TG-SRAM, zero-barrier FIPS 203 ML-KEM NTT / INTT (1 simdgroup / poly).\n"
        "kernel void kyber_ntt_kernel(\n"
        "    const device short *in_b [[buffer(0)]],\n"
        "    device short *out_b [[buffer(1)]],\n"
        "    const device uint *zetas [[buffer(2)]],\n"
        "    constant KyberP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const ulong poly = ulong(tgid) * 8ul + ulong(sg);\n"
        "    if (poly >= P.batch) return;\n"
        "    const device short *ip = in_b + poly * 256ul;\n"
        "    device short *op = out_b + poly * 256ul;\n"
        "    uint e0 = kyber_norm_s16(ip[0u + sgl]);\n"
        "    uint e1 = kyber_norm_s16(ip[32u + sgl]);\n"
        "    uint e2 = kyber_norm_s16(ip[64u + sgl]);\n"
        "    uint e3 = kyber_norm_s16(ip[96u + sgl]);\n"
        "    uint e4 = kyber_norm_s16(ip[128u + sgl]);\n"
        "    uint e5 = kyber_norm_s16(ip[160u + sgl]);\n"
        "    uint e6 = kyber_norm_s16(ip[192u + sgl]);\n"
        "    uint e7 = kyber_norm_s16(ip[224u + sgl]);\n"
        "    if (P.dir == 0u) {\n"
        "        uint z1 = zetas[1];\n"
        "        KYBER_CT_REG(e0, e4, z1); KYBER_CT_REG(e1, e5, z1);\n"
        "        KYBER_CT_REG(e2, e6, z1); KYBER_CT_REG(e3, e7, z1);\n"
        "        uint z2 = zetas[2], z3 = zetas[3];\n"
        "        KYBER_CT_REG(e0, e2, z2); KYBER_CT_REG(e1, e3, z2);\n"
        "        KYBER_CT_REG(e4, e6, z3); KYBER_CT_REG(e5, e7, z3);\n"
        "        KYBER_CT_REG(e0, e1, zetas[4]); KYBER_CT_REG(e2, e3, zetas[5]);\n"
        "        KYBER_CT_REG(e4, e5, zetas[6]); KYBER_CT_REG(e6, e7, zetas[7]);\n"
        "        e0 = kyber_ct_shuf(e0, 16u, zetas[8], sgl);\n"
        "        e1 = kyber_ct_shuf(e1, 16u, zetas[9], sgl);\n"
        "        e2 = kyber_ct_shuf(e2, 16u, zetas[10], sgl);\n"
        "        e3 = kyber_ct_shuf(e3, 16u, zetas[11], sgl);\n"
        "        e4 = kyber_ct_shuf(e4, 16u, zetas[12], sgl);\n"
        "        e5 = kyber_ct_shuf(e5, 16u, zetas[13], sgl);\n"
        "        e6 = kyber_ct_shuf(e6, 16u, zetas[14], sgl);\n"
        "        e7 = kyber_ct_shuf(e7, 16u, zetas[15], sgl);\n"
        "        uint b8 = sgl >> 4;\n"
        "        e0 = kyber_ct_shuf(e0, 8u, zetas[16u + b8], sgl);\n"
        "        e1 = kyber_ct_shuf(e1, 8u, zetas[18u + b8], sgl);\n"
        "        e2 = kyber_ct_shuf(e2, 8u, zetas[20u + b8], sgl);\n"
        "        e3 = kyber_ct_shuf(e3, 8u, zetas[22u + b8], sgl);\n"
        "        e4 = kyber_ct_shuf(e4, 8u, zetas[24u + b8], sgl);\n"
        "        e5 = kyber_ct_shuf(e5, 8u, zetas[26u + b8], sgl);\n"
        "        e6 = kyber_ct_shuf(e6, 8u, zetas[28u + b8], sgl);\n"
        "        e7 = kyber_ct_shuf(e7, 8u, zetas[30u + b8], sgl);\n"
        "        uint b4 = sgl >> 3;\n"
        "        e0 = kyber_ct_shuf(e0, 4u, zetas[32u + b4], sgl);\n"
        "        e1 = kyber_ct_shuf(e1, 4u, zetas[36u + b4], sgl);\n"
        "        e2 = kyber_ct_shuf(e2, 4u, zetas[40u + b4], sgl);\n"
        "        e3 = kyber_ct_shuf(e3, 4u, zetas[44u + b4], sgl);\n"
        "        e4 = kyber_ct_shuf(e4, 4u, zetas[48u + b4], sgl);\n"
        "        e5 = kyber_ct_shuf(e5, 4u, zetas[52u + b4], sgl);\n"
        "        e6 = kyber_ct_shuf(e6, 4u, zetas[56u + b4], sgl);\n"
        "        e7 = kyber_ct_shuf(e7, 4u, zetas[60u + b4], sgl);\n"
        "        uint b2 = sgl >> 2;\n"
        "        e0 = kyber_ct_shuf(e0, 2u, zetas[64u + b2], sgl);\n"
        "        e1 = kyber_ct_shuf(e1, 2u, zetas[72u + b2], sgl);\n"
        "        e2 = kyber_ct_shuf(e2, 2u, zetas[80u + b2], sgl);\n"
        "        e3 = kyber_ct_shuf(e3, 2u, zetas[88u + b2], sgl);\n"
        "        e4 = kyber_ct_shuf(e4, 2u, zetas[96u + b2], sgl);\n"
        "        e5 = kyber_ct_shuf(e5, 2u, zetas[104u + b2], sgl);\n"
        "        e6 = kyber_ct_shuf(e6, 2u, zetas[112u + b2], sgl);\n"
        "        e7 = kyber_ct_shuf(e7, 2u, zetas[120u + b2], sgl);\n"
        "    } else {\n"
        "        uint b2 = sgl >> 2;\n"
        "        e0 = kyber_gs_shuf(e0, 2u, zetas[127u - (0u + b2)], sgl);\n"
        "        e1 = kyber_gs_shuf(e1, 2u, zetas[127u - (8u + b2)], sgl);\n"
        "        e2 = kyber_gs_shuf(e2, 2u, zetas[127u - (16u + b2)], sgl);\n"
        "        e3 = kyber_gs_shuf(e3, 2u, zetas[127u - (24u + b2)], sgl);\n"
        "        e4 = kyber_gs_shuf(e4, 2u, zetas[127u - (32u + b2)], sgl);\n"
        "        e5 = kyber_gs_shuf(e5, 2u, zetas[127u - (40u + b2)], sgl);\n"
        "        e6 = kyber_gs_shuf(e6, 2u, zetas[127u - (48u + b2)], sgl);\n"
        "        e7 = kyber_gs_shuf(e7, 2u, zetas[127u - (56u + b2)], sgl);\n"
        "        uint b4 = sgl >> 3;\n"
        "        e0 = kyber_gs_shuf(e0, 4u, zetas[63u - (0u + b4)], sgl);\n"
        "        e1 = kyber_gs_shuf(e1, 4u, zetas[63u - (4u + b4)], sgl);\n"
        "        e2 = kyber_gs_shuf(e2, 4u, zetas[63u - (8u + b4)], sgl);\n"
        "        e3 = kyber_gs_shuf(e3, 4u, zetas[63u - (12u + b4)], sgl);\n"
        "        e4 = kyber_gs_shuf(e4, 4u, zetas[63u - (16u + b4)], sgl);\n"
        "        e5 = kyber_gs_shuf(e5, 4u, zetas[63u - (20u + b4)], sgl);\n"
        "        e6 = kyber_gs_shuf(e6, 4u, zetas[63u - (24u + b4)], sgl);\n"
        "        e7 = kyber_gs_shuf(e7, 4u, zetas[63u - (28u + b4)], sgl);\n"
        "        uint b8 = sgl >> 4;\n"
        "        e0 = kyber_gs_shuf(e0, 8u, zetas[31u - (0u + b8)], sgl);\n"
        "        e1 = kyber_gs_shuf(e1, 8u, zetas[31u - (2u + b8)], sgl);\n"
        "        e2 = kyber_gs_shuf(e2, 8u, zetas[31u - (4u + b8)], sgl);\n"
        "        e3 = kyber_gs_shuf(e3, 8u, zetas[31u - (6u + b8)], sgl);\n"
        "        e4 = kyber_gs_shuf(e4, 8u, zetas[31u - (8u + b8)], sgl);\n"
        "        e5 = kyber_gs_shuf(e5, 8u, zetas[31u - (10u + b8)], sgl);\n"
        "        e6 = kyber_gs_shuf(e6, 8u, zetas[31u - (12u + b8)], sgl);\n"
        "        e7 = kyber_gs_shuf(e7, 8u, zetas[31u - (14u + b8)], sgl);\n"
        "        e0 = kyber_gs_shuf(e0, 16u, zetas[15], sgl);\n"
        "        e1 = kyber_gs_shuf(e1, 16u, zetas[14], sgl);\n"
        "        e2 = kyber_gs_shuf(e2, 16u, zetas[13], sgl);\n"
        "        e3 = kyber_gs_shuf(e3, 16u, zetas[12], sgl);\n"
        "        e4 = kyber_gs_shuf(e4, 16u, zetas[11], sgl);\n"
        "        e5 = kyber_gs_shuf(e5, 16u, zetas[10], sgl);\n"
        "        e6 = kyber_gs_shuf(e6, 16u, zetas[9], sgl);\n"
        "        e7 = kyber_gs_shuf(e7, 16u, zetas[8], sgl);\n"
        "        KYBER_GS_REG(e0, e1, zetas[7]); KYBER_GS_REG(e2, e3, zetas[6]);\n"
        "        KYBER_GS_REG(e4, e5, zetas[5]); KYBER_GS_REG(e6, e7, zetas[4]);\n"
        "        uint z3 = zetas[3], z2 = zetas[2];\n"
        "        KYBER_GS_REG(e0, e2, z3); KYBER_GS_REG(e1, e3, z3);\n"
        "        KYBER_GS_REG(e4, e6, z2); KYBER_GS_REG(e5, e7, z2);\n"
        "        uint z1 = zetas[1];\n"
        "        KYBER_GS_REG(e0, e4, z1); KYBER_GS_REG(e1, e5, z1);\n"
        "        KYBER_GS_REG(e2, e6, z1); KYBER_GS_REG(e3, e7, z1);\n"
        "        e0 = kyber_mul_u(e0, 3303u); e1 = kyber_mul_u(e1, 3303u);\n"
        "        e2 = kyber_mul_u(e2, 3303u); e3 = kyber_mul_u(e3, 3303u);\n"
        "        e4 = kyber_mul_u(e4, 3303u); e5 = kyber_mul_u(e5, 3303u);\n"
        "        e6 = kyber_mul_u(e6, 3303u); e7 = kyber_mul_u(e7, 3303u);\n"
        "    }\n"
        "    op[0u + sgl] = short(e0);   op[32u + sgl] = short(e1);\n"
        "    op[64u + sgl] = short(e2);  op[96u + sgl] = short(e3);\n"
        "    op[128u + sgl] = short(e4); op[160u + sgl] = short(e5);\n"
        "    op[192u + sgl] = short(e6); op[224u + sgl] = short(e7);\n"
        "}\n"
        "\n"
        "kernel void kyber_basemul_kernel(\n"
        "    const device short *a_b [[buffer(0)]],\n"
        "    const device short *b_b [[buffer(1)]],\n"
        "    device short *out_b [[buffer(2)]],\n"
        "    const device uint *gammas [[buffer(3)]],\n"
        "    constant KyberP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    const ulong pair = ulong(gid);\n"
        "    if (pair >= P.batch * 128ul) return;\n"
        "    const ulong idx = pair * 2ul;\n"
        "    const uint g = gammas[uint(pair & 127ul)];\n"
        "    const uint a0 = kyber_norm_s16(a_b[idx]);\n"
        "    const uint a1 = kyber_norm_s16(a_b[idx + 1ul]);\n"
        "    const uint b0 = kyber_norm_s16(b_b[idx]);\n"
        "    const uint b1 = kyber_norm_s16(b_b[idx + 1ul]);\n"
        "    const uint c0 = kyber_add_u(kyber_mul_u(a0, b0), kyber_mul_u(kyber_mul_u(a1, b1), g));\n"
        "    const uint c1 = kyber_add_u(kyber_mul_u(a0, b1), kyber_mul_u(a1, b0));\n"
        "    out_b[idx] = short(c0);\n"
        "    out_b[idx + 1ul] = short(c1);\n"
        "}\n"
        "\n"
        "// --- 32-Bit FHE Negacyclic NTT / INTT (Zero uint64 Division, Shoup Mul) ---\n"
        "static inline uint mod_add(uint a, uint b, uint q) {\n"
        "    uint s = a + b;\n"
        "    return s >= q ? (s - q) : s;\n"
        "}\n"
        "static inline uint mod_sub(uint a, uint b, uint q) {\n"
        "    return a >= b ? (a - b) : (a + q - b);\n"
        "}\n"
        "static inline uint shoup_mul(uint b, uint2 tw, uint q) {\n"
        "    uint quot = mulhi(b, tw.y);\n"
        "    uint r = b * tw.x - quot * q;\n"
        "    return r >= q ? (r - q) : r;\n"
        "}\n"
        "static inline uint norm_u32(uint x, uint q) {\n"
        "    return x >= q ? (x % q) : x;\n"
        "}\n"
        "static inline uint swz(uint i) {\n"
        "    return i ^ (((i >> 5) ^ (i >> 10)) & 31u);\n"
        "}\n"
        "\n"
        "static inline uint ntt_ct_shuf(uint val, uint mask, uint2 tw, uint q, uint sgl) {\n"
        "    uint p = simd_shuffle_xor(val, mask);\n"
        "    bool hi = (sgl & mask) != 0u;\n"
        "    uint u = hi ? p : val;\n"
        "    uint v = hi ? val : p;\n"
        "    uint t = shoup_mul(v, tw, q);\n"
        "    return hi ? mod_sub(u, t, q) : mod_add(u, t, q);\n"
        "}\n"
        "static inline uint ntt_gs_shuf(uint val, uint mask, uint2 tw, uint q, uint sgl) {\n"
        "    uint p = simd_shuffle_xor(val, mask);\n"
        "    bool hi = (sgl & mask) != 0u;\n"
        "    uint u = hi ? p : val;\n"
        "    uint v = hi ? val : p;\n"
        "    return hi ? shoup_mul(mod_sub(u, v, q), tw, q) : mod_add(u, v, q);\n"
        "}\n"
        "\n"
        "static inline uint ntt_simd32_fwd(uint v, uint blk32, uint n, uint q,\n"
        "                                  const device uint2 *tw, uint sgl) {\n"
        "    const uint m16 = n >> 5;\n"
        "    v = ntt_ct_shuf(v, 16u, tw[m16 + blk32], q, sgl);\n"
        "    const uint m8 = n >> 4;\n"
        "    v = ntt_ct_shuf(v, 8u, tw[m8 + blk32 * 2u + (sgl >> 4)], q, sgl);\n"
        "    const uint m4 = n >> 3;\n"
        "    v = ntt_ct_shuf(v, 4u, tw[m4 + blk32 * 4u + (sgl >> 3)], q, sgl);\n"
        "    const uint m2 = n >> 2;\n"
        "    v = ntt_ct_shuf(v, 2u, tw[m2 + blk32 * 8u + (sgl >> 2)], q, sgl);\n"
        "    const uint m1 = n >> 1;\n"
        "    v = ntt_ct_shuf(v, 1u, tw[m1 + blk32 * 16u + (sgl >> 1)], q, sgl);\n"
        "    return v;\n"
        "}\n"
        "\n"
        "static inline uint ntt_simd32_inv(uint v, uint blk32, uint n, uint q,\n"
        "                                  const device uint2 *tw, uint sgl) {\n"
        "    const uint m1 = n >> 1;\n"
        "    v = ntt_gs_shuf(v, 1u, tw[m1 + blk32 * 16u + (sgl >> 1)], q, sgl);\n"
        "    const uint m2 = n >> 2;\n"
        "    v = ntt_gs_shuf(v, 2u, tw[m2 + blk32 * 8u + (sgl >> 2)], q, sgl);\n"
        "    const uint m4 = n >> 3;\n"
        "    v = ntt_gs_shuf(v, 4u, tw[m4 + blk32 * 4u + (sgl >> 3)], q, sgl);\n"
        "    const uint m8 = n >> 4;\n"
        "    v = ntt_gs_shuf(v, 8u, tw[m8 + blk32 * 2u + (sgl >> 4)], q, sgl);\n"
        "    const uint m16 = n >> 5;\n"
        "    v = ntt_gs_shuf(v, 16u, tw[m16 + blk32], q, sgl);\n"
        "    return v;\n"
        "}\n"
        "\n"
        "// n = 256: zero TG SRAM, zero barriers, 1 simdgroup / poly (8 polys / TG).\n"
        "kernel void ntt_u32_256(\n"
        "    const device uint *in_b [[buffer(0)]],\n"
        "    device uint *out_b [[buffer(1)]],\n"
        "    const device uint2 *tw [[buffer(2)]],\n"
        "    constant NttU32P &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const ulong poly = ulong(tgid) * 8ul + ulong(sg);\n"
        "    if (poly >= P.batch) return;\n"
        "    const uint q = P.q;\n"
        "    const device uint *ip = in_b + poly * 256ul;\n"
        "    device uint *op = out_b + poly * 256ul;\n"
        "    uint e0 = norm_u32(ip[0u + sgl], q), e1 = norm_u32(ip[32u + sgl], q);\n"
        "    uint e2 = norm_u32(ip[64u + sgl], q), e3 = norm_u32(ip[96u + sgl], q);\n"
        "    uint e4 = norm_u32(ip[128u + sgl], q), e5 = norm_u32(ip[160u + sgl], q);\n"
        "    uint e6 = norm_u32(ip[192u + sgl], q), e7 = norm_u32(ip[224u + sgl], q);\n"
        "#define CT_R(u, v, t) do { uint _x = shoup_mul((v), (t), q); (v) = mod_sub((u), _x, q); (u) = mod_add((u), _x, q); } while (0)\n"
        "#define GS_R(u, v, t) do { uint _s = mod_add((u), (v), q); uint _d = mod_sub((u), (v), q); (u) = _s; (v) = shoup_mul(_d, (t), q); } while (0)\n"
        "    if (P.dir == 0u) {\n"
        "        uint2 t1 = tw[1];\n"
        "        CT_R(e0, e4, t1); CT_R(e1, e5, t1); CT_R(e2, e6, t1); CT_R(e3, e7, t1);\n"
        "        uint2 t2 = tw[2], t3 = tw[3];\n"
        "        CT_R(e0, e2, t2); CT_R(e1, e3, t2); CT_R(e4, e6, t3); CT_R(e5, e7, t3);\n"
        "        CT_R(e0, e1, tw[4]); CT_R(e2, e3, tw[5]); CT_R(e4, e5, tw[6]); CT_R(e6, e7, tw[7]);\n"
        "        e0 = ntt_simd32_fwd(e0, 0u, 256u, q, tw, sgl);\n"
        "        e1 = ntt_simd32_fwd(e1, 1u, 256u, q, tw, sgl);\n"
        "        e2 = ntt_simd32_fwd(e2, 2u, 256u, q, tw, sgl);\n"
        "        e3 = ntt_simd32_fwd(e3, 3u, 256u, q, tw, sgl);\n"
        "        e4 = ntt_simd32_fwd(e4, 4u, 256u, q, tw, sgl);\n"
        "        e5 = ntt_simd32_fwd(e5, 5u, 256u, q, tw, sgl);\n"
        "        e6 = ntt_simd32_fwd(e6, 6u, 256u, q, tw, sgl);\n"
        "        e7 = ntt_simd32_fwd(e7, 7u, 256u, q, tw, sgl);\n"
        "    } else {\n"
        "        e0 = ntt_simd32_inv(e0, 0u, 256u, q, tw, sgl);\n"
        "        e1 = ntt_simd32_inv(e1, 1u, 256u, q, tw, sgl);\n"
        "        e2 = ntt_simd32_inv(e2, 2u, 256u, q, tw, sgl);\n"
        "        e3 = ntt_simd32_inv(e3, 3u, 256u, q, tw, sgl);\n"
        "        e4 = ntt_simd32_inv(e4, 4u, 256u, q, tw, sgl);\n"
        "        e5 = ntt_simd32_inv(e5, 5u, 256u, q, tw, sgl);\n"
        "        e6 = ntt_simd32_inv(e6, 6u, 256u, q, tw, sgl);\n"
        "        e7 = ntt_simd32_inv(e7, 7u, 256u, q, tw, sgl);\n"
        "        GS_R(e0, e1, tw[4]); GS_R(e2, e3, tw[5]); GS_R(e4, e5, tw[6]); GS_R(e6, e7, tw[7]);\n"
        "        uint2 t2 = tw[2], t3 = tw[3];\n"
        "        GS_R(e0, e2, t2); GS_R(e1, e3, t2); GS_R(e4, e6, t3); GS_R(e5, e7, t3);\n"
        "        uint2 t1 = tw[1];\n"
        "        GS_R(e0, e4, t1); GS_R(e1, e5, t1); GS_R(e2, e6, t1); GS_R(e3, e7, t1);\n"
        "        uint2 ni = uint2(P.n_inv, P.n_inv_q);\n"
        "        e0 = shoup_mul(e0, ni, q); e1 = shoup_mul(e1, ni, q);\n"
        "        e2 = shoup_mul(e2, ni, q); e3 = shoup_mul(e3, ni, q);\n"
        "        e4 = shoup_mul(e4, ni, q); e5 = shoup_mul(e5, ni, q);\n"
        "        e6 = shoup_mul(e6, ni, q); e7 = shoup_mul(e7, ni, q);\n"
        "    }\n"
        "#undef CT_R\n"
        "#undef GS_R\n"
        "    op[0u + sgl] = e0;   op[32u + sgl] = e1;\n"
        "    op[64u + sgl] = e2;  op[96u + sgl] = e3;\n"
        "    op[128u + sgl] = e4; op[160u + sgl] = e5;\n"
        "    op[192u + sgl] = e6; op[224u + sgl] = e7;\n"
        "}\n"
        "\n"
        "#define DEFINE_NTT_U32_TG(NAME, N_VAL, TG_SZ) \\\n"
        "kernel void NAME( \\\n"
        "    const device uint *in_b [[buffer(0)]], \\\n"
        "    device uint *out_b [[buffer(1)]], \\\n"
        "    const device uint2 *tw [[buffer(2)]], \\\n"
        "    constant NttU32P &P [[buffer(3)]], \\\n"
        "    uint tgid [[threadgroup_position_in_grid]], \\\n"
        "    uint lid [[thread_index_in_threadgroup]], \\\n"
        "    uint sg [[simdgroup_index_in_threadgroup]], \\\n"
        "    uint sgl [[thread_index_in_simdgroup]]) { \\\n"
        "    threadgroup uint sm[N_VAL]; \\\n"
        "    const ulong poly = ulong(tgid); \\\n"
        "    if (poly >= P.batch) return; \\\n"
        "    const uint q = P.q; \\\n"
        "    const device uint *ip = in_b + poly * ulong(N_VAL); \\\n"
        "    device uint *op = out_b + poly * ulong(N_VAL); \\\n"
        "    const uint nsg = (TG_SZ) >> 5; \\\n"
        "    if (P.dir == 0u) { \\\n"
        "        for (uint i = lid; i < (N_VAL); i += (TG_SZ)) { \\\n"
        "            sm[swz(i)] = norm_u32(ip[i], q); \\\n"
        "        } \\\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "        uint len = (N_VAL) >> 1; \\\n"
        "        uint m = 1u; \\\n"
        "        uint top_stages = 0u; \\\n"
        "        for (uint t = len; t >= 32u; t >>= 1) top_stages++; \\\n"
        "        if ((top_stages & 1u) != 0u) { \\\n"
        "            const uint half_n = (N_VAL) >> 1; \\\n"
        "            uint2 w0 = tw[1]; \\\n"
        "            for (uint j = lid; j < half_n; j += (TG_SZ)) { \\\n"
        "                uint i0 = swz(j), i1 = swz(j + half_n); \\\n"
        "                uint u = sm[i0], v = shoup_mul(sm[i1], w0, q); \\\n"
        "                sm[i0] = mod_add(u, v, q); sm[i1] = mod_sub(u, v, q); \\\n"
        "            } \\\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "            len >>= 1; m <<= 1; \\\n"
        "        } \\\n"
        "        uint shift_L = ctz(len) - 1u; \\\n"
        "        while (len >= 64u) { \\\n"
        "            const uint L = len >> 1; \\\n"
        "            const uint nq = (N_VAL) >> 2; \\\n"
        "            for (uint qid = lid; qid < nq; qid += (TG_SZ)) { \\\n"
        "                uint b = qid >> shift_L; \\\n"
        "                uint j = qid & (L - 1u); \\\n"
        "                uint base = (b << (shift_L + 2u)) + j; \\\n"
        "                uint s0 = swz(base), s1 = swz(base + L); \\\n"
        "                uint s2 = swz(base + 2u * L), s3 = swz(base + 3u * L); \\\n"
        "                uint x0 = sm[s0], x1 = sm[s1], x2 = sm[s2], x3 = sm[s3]; \\\n"
        "                uint2 w0 = tw[m + b]; \\\n"
        "                uint t2 = shoup_mul(x2, w0, q), t3 = shoup_mul(x3, w0, q); \\\n"
        "                uint a0 = mod_add(x0, t2, q), a2 = mod_sub(x0, t2, q); \\\n"
        "                uint a1 = mod_add(x1, t3, q), a3 = mod_sub(x1, t3, q); \\\n"
        "                uint u1 = shoup_mul(a1, tw[2u * m + 2u * b], q); \\\n"
        "                uint u3 = shoup_mul(a3, tw[2u * m + 2u * b + 1u], q); \\\n"
        "                sm[s0] = mod_add(a0, u1, q); sm[s1] = mod_sub(a0, u1, q); \\\n"
        "                sm[s2] = mod_add(a2, u3, q); sm[s3] = mod_sub(a2, u3, q); \\\n"
        "            } \\\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "            len >>= 2; m <<= 2; shift_L -= 2u; \\\n"
        "        } \\\n"
        "        for (uint blk = sg; blk < ((N_VAL) >> 5); blk += nsg) { \\\n"
        "            uint idx = blk * 32u + sgl; \\\n"
        "            uint v = ntt_simd32_fwd(sm[swz(idx)], blk, (N_VAL), q, tw, sgl); \\\n"
        "            op[idx] = v; \\\n"
        "        } \\\n"
        "    } else { \\\n"
        "        for (uint blk = sg; blk < ((N_VAL) >> 5); blk += nsg) { \\\n"
        "            uint idx = blk * 32u + sgl; \\\n"
        "            uint v = ntt_simd32_inv(norm_u32(ip[idx], q), blk, (N_VAL), q, tw, sgl); \\\n"
        "            sm[swz(idx)] = v; \\\n"
        "        } \\\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "        uint len = 32u; \\\n"
        "        uint shift_L = 5u; \\\n"
        "        uint m = (N_VAL) >> 6; \\\n"
        "        while (len * 2u < (N_VAL)) { \\\n"
        "            const uint L = len; \\\n"
        "            const uint m_hi = m >> 1; \\\n"
        "            const uint nq = (N_VAL) >> 2; \\\n"
        "            for (uint qid = lid; qid < nq; qid += (TG_SZ)) { \\\n"
        "                uint b = qid >> shift_L; \\\n"
        "                uint j = qid & (L - 1u); \\\n"
        "                uint base = (b << (shift_L + 2u)) + j; \\\n"
        "                uint s0 = swz(base), s1 = swz(base + L); \\\n"
        "                uint s2 = swz(base + 2u * L), s3 = swz(base + 3u * L); \\\n"
        "                uint x0 = sm[s0], x1 = sm[s1], x2 = sm[s2], x3 = sm[s3]; \\\n"
        "                uint a0 = mod_add(x0, x1, q); \\\n"
        "                uint a1 = shoup_mul(mod_sub(x0, x1, q), tw[m + 2u * b], q); \\\n"
        "                uint a2 = mod_add(x2, x3, q); \\\n"
        "                uint a3 = shoup_mul(mod_sub(x2, x3, q), tw[m + 2u * b + 1u], q); \\\n"
        "                uint2 w0 = tw[m_hi + b]; \\\n"
        "                sm[s0] = mod_add(a0, a2, q); \\\n"
        "                sm[s2] = shoup_mul(mod_sub(a0, a2, q), w0, q); \\\n"
        "                sm[s1] = mod_add(a1, a3, q); \\\n"
        "                sm[s3] = shoup_mul(mod_sub(a1, a3, q), w0, q); \\\n"
        "            } \\\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "            len <<= 2; m >>= 2; shift_L += 2u; \\\n"
        "        } \\\n"
        "        uint2 ni = uint2(P.n_inv, P.n_inv_q); \\\n"
        "        if (len < (N_VAL)) { \\\n"
        "            const uint half_n = (N_VAL) >> 1; \\\n"
        "            uint2 w0 = tw[1]; \\\n"
        "            for (uint j = lid; j < half_n; j += (TG_SZ)) { \\\n"
        "                uint u = sm[swz(j)], v = sm[swz(j + half_n)]; \\\n"
        "                op[j] = shoup_mul(mod_add(u, v, q), ni, q); \\\n"
        "                op[j + half_n] = shoup_mul(shoup_mul(mod_sub(u, v, q), w0, q), ni, q); \\\n"
        "            } \\\n"
        "        } else { \\\n"
        "            for (uint i = lid; i < (N_VAL); i += (TG_SZ)) { \\\n"
        "                op[i] = shoup_mul(sm[swz(i)], ni, q); \\\n"
        "            } \\\n"
        "        } \\\n"
        "    } \\\n"
        "}\n"
        "\n"
        "DEFINE_NTT_U32_TG(ntt_u32_512,  512u,  128u)\n"
        "DEFINE_NTT_U32_TG(ntt_u32_1024, 1024u, 256u)\n"
        "DEFINE_NTT_U32_TG(ntt_u32_2048, 2048u, 256u)\n"
        "DEFINE_NTT_U32_TG(ntt_u32_4096, 4096u, 256u)\n"
        "\n"
        "kernel void ntt_u32_pointmul(\n"
        "    const device uint *a_b [[buffer(0)]],\n"
        "    const device uint *b_b [[buffer(1)]],\n"
        "    device uint *out_b [[buffer(2)]],\n"
        "    constant NttU32P &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    const ulong idx = ulong(gid);\n"
        "    if (idx >= P.batch * ulong(P.n)) return;\n"
        "    const ulong q = ulong(P.q);\n"
        "    ulong a = ulong(norm_u32(a_b[idx], P.q));\n"
        "    ulong b = ulong(norm_u32(b_b[idx], P.q));\n"
        "    out_b[idx] = uint((a * b) % q);\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Host Table Builders for Metal GPU Kernels
// ---------------------------------------------------------------------------

static const uint8_t kGpuAesSbox[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b,
    0xfe, 0xd7, 0xab, 0x76, 0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0,
    0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0, 0xb7, 0xfd, 0x93, 0x26,
    0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2,
    0xeb, 0x27, 0xb2, 0x75, 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0,
    0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84, 0x53, 0xd1, 0x00, 0xed,
    0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f,
    0x50, 0x3c, 0x9f, 0xa8, 0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5,
    0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2, 0xcd, 0x0c, 0x13, 0xec,
    0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14,
    0xde, 0x5e, 0x0b, 0xdb, 0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c,
    0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7, 0xc8, 0x37, 0x6d,
    0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f,
    0x4b, 0xbd, 0x8b, 0x8a, 0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e,
    0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e, 0xe1, 0xf8, 0x98, 0x11,
    0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f,
    0xb0, 0x54, 0xbb, 0x16};

static inline uint8_t gf256_xtime(uint8_t x)
{
    return (uint8_t)((x << 1) ^ ((x & 0x80u) ? 0x1Bu : 0u));
}

static void build_aes_te0(uint32_t te0[256])
{
    for (int i = 0; i < 256; i++) {
        const uint8_t s = kGpuAesSbox[i];
        const uint8_t s2 = gf256_xtime(s);
        const uint8_t s3 = (uint8_t)(s2 ^ s);
        te0[i] = ((uint32_t)s2 << 24) | ((uint32_t)s << 16) |
                 ((uint32_t)s << 8) | (uint32_t)s3;
    }
}

static void build_ghash_rtab(uint16_t rtab[256])
{
    for (uint32_t i = 0u; i < 256u; i++) {
        uint16_t z = (uint16_t)i;
        for (int b = 0; b < 8; b++) {
            const uint16_t lsb = (uint16_t)(z & 1u);
            z >>= 1;
            if (lsb) {
                z ^= 0xE100u;
            }
        }
        rtab[i] = z;
    }
}

static void build_ghash_shoup_m0(const uint8_t h_bytes[16],
                                 uint32_t m0_out[256 * 4])
{
    uint32_t h[4] = {load_be32_h(h_bytes + 0u), load_be32_h(h_bytes + 4u),
                     load_be32_h(h_bytes + 8u), load_be32_h(h_bytes + 12u)};
    uint32_t basis[8][4];
    memcpy(basis[0], h, 16u);
    for (int b = 1; b < 8; b++) {
        uint32_t w0 = basis[b - 1][0], w1 = basis[b - 1][1];
        uint32_t w2 = basis[b - 1][2], w3 = basis[b - 1][3];
        const uint32_t lsb = w3 & 1u;
        basis[b][3] = (w3 >> 1) | (w2 << 31);
        basis[b][2] = (w2 >> 1) | (w1 << 31);
        basis[b][1] = (w1 >> 1) | (w0 << 31);
        basis[b][0] = (w0 >> 1) ^ (lsb ? 0xE1000000u : 0u);
    }
    for (uint32_t x = 0u; x < 256u; x++) {
        uint32_t z0 = 0u, z1 = 0u, z2 = 0u, z3 = 0u;
        for (int b = 0; b < 8; b++) {
            if (((x >> (7 - b)) & 1u) != 0u) {
                z0 ^= basis[b][0];
                z1 ^= basis[b][1];
                z2 ^= basis[b][2];
                z3 ^= basis[b][3];
            }
        }
        m0_out[x * 4u + 0u] = z0;
        m0_out[x * 4u + 1u] = z1;
        m0_out[x * 4u + 2u] = z2;
        m0_out[x * 4u + 3u] = z3;
    }
}

typedef struct host_p26 {
    uint32_t l[5];
} host_p26;

static inline host_p26 hp26_carry(uint64_t d0, uint64_t d1, uint64_t d2,
                                  uint64_t d3, uint64_t d4)
{
    uint64_t c;
    host_p26 r;
    c = d0 >> 26; r.l[0] = (uint32_t)d0 & 0x3FFFFFFu;
    d1 += c; c = d1 >> 26; r.l[1] = (uint32_t)d1 & 0x3FFFFFFu;
    d2 += c; c = d2 >> 26; r.l[2] = (uint32_t)d2 & 0x3FFFFFFu;
    d3 += c; c = d3 >> 26; r.l[3] = (uint32_t)d3 & 0x3FFFFFFu;
    d4 += c; c = d4 >> 26; r.l[4] = (uint32_t)d4 & 0x3FFFFFFu;
    uint64_t t0 = (uint64_t)r.l[0] + c * 5ull;
    r.l[0] = (uint32_t)t0 & 0x3FFFFFFu;
    uint64_t t1 = (uint64_t)r.l[1] + (t0 >> 26);
    r.l[1] = (uint32_t)t1 & 0x3FFFFFFu;
    r.l[2] += (uint32_t)(t1 >> 26);
    return r;
}

static inline host_p26 hp26_canon(host_p26 h)
{
    uint32_t c;
    for (int pass = 0; pass < 2; pass++) {
        c = h.l[1] >> 26; h.l[1] &= 0x3FFFFFFu; h.l[2] += c;
        c = h.l[2] >> 26; h.l[2] &= 0x3FFFFFFu; h.l[3] += c;
        c = h.l[3] >> 26; h.l[3] &= 0x3FFFFFFu; h.l[4] += c;
        c = h.l[4] >> 26; h.l[4] &= 0x3FFFFFFu; h.l[0] += c * 5u;
        c = h.l[0] >> 26; h.l[0] &= 0x3FFFFFFu; h.l[1] += c;
    }
    uint32_t g0 = h.l[0] + 5u; c = g0 >> 26; g0 &= 0x3FFFFFFu;
    uint32_t g1 = h.l[1] + c;  c = g1 >> 26; g1 &= 0x3FFFFFFu;
    uint32_t g2 = h.l[2] + c;  c = g2 >> 26; g2 &= 0x3FFFFFFu;
    uint32_t g3 = h.l[3] + c;  c = g3 >> 26; g3 &= 0x3FFFFFFu;
    uint32_t g4 = h.l[4] + c - (1u << 26);
    const uint32_t mask = (g4 >> 31) - 1u;
    host_p26 o;
    o.l[0] = (h.l[0] & ~mask) | (g0 & mask);
    o.l[1] = (h.l[1] & ~mask) | (g1 & mask);
    o.l[2] = (h.l[2] & ~mask) | (g2 & mask);
    o.l[3] = (h.l[3] & ~mask) | (g3 & mask);
    o.l[4] = (h.l[4] & ~mask) | (g4 & mask);
    return o;
}

static inline host_p26 hp26_mul(host_p26 a, host_p26 b)
{
    const uint64_t s1 = (uint64_t)b.l[1] * 5ull;
    const uint64_t s2 = (uint64_t)b.l[2] * 5ull;
    const uint64_t s3 = (uint64_t)b.l[3] * 5ull;
    const uint64_t s4 = (uint64_t)b.l[4] * 5ull;
    const uint64_t d0 = (uint64_t)a.l[0]*b.l[0] + (uint64_t)a.l[1]*s4 +
                        (uint64_t)a.l[2]*s3 + (uint64_t)a.l[3]*s2 + (uint64_t)a.l[4]*s1;
    const uint64_t d1 = (uint64_t)a.l[0]*b.l[1] + (uint64_t)a.l[1]*b.l[0] +
                        (uint64_t)a.l[2]*s4 + (uint64_t)a.l[3]*s3 + (uint64_t)a.l[4]*s2;
    const uint64_t d2 = (uint64_t)a.l[0]*b.l[2] + (uint64_t)a.l[1]*b.l[1] +
                        (uint64_t)a.l[2]*b.l[0] + (uint64_t)a.l[3]*s4 + (uint64_t)a.l[4]*s3;
    const uint64_t d3 = (uint64_t)a.l[0]*b.l[3] + (uint64_t)a.l[1]*b.l[2] +
                        (uint64_t)a.l[2]*b.l[1] + (uint64_t)a.l[3]*b.l[0] + (uint64_t)a.l[4]*s4;
    const uint64_t d4 = (uint64_t)a.l[0]*b.l[4] + (uint64_t)a.l[1]*b.l[3] +
                        (uint64_t)a.l[2]*b.l[2] + (uint64_t)a.l[3]*b.l[1] + (uint64_t)a.l[4]*b.l[0];
    return hp26_canon(hp26_carry(d0, d1, d2, d3, d4));
}

static host_p26 hp26_pow(host_p26 r, uint64_t exp)
{
    host_p26 res = {{1u, 0u, 0u, 0u, 0u}};
    host_p26 base = hp26_canon(r);
    while (exp > 0ull) {
        if ((exp & 1ull) != 0ull) {
            res = hp26_mul(res, base);
        }
        exp >>= 1;
        if (exp > 0ull) {
            base = hp26_mul(base, base);
        }
    }
    return res;
}

static void host_poly_otk_p26(const uint8_t key[32], const uint8_t nonce[12],
                              host_p26 *r1_out, uint32_t s_out[4])
{
    uint8_t zero[64];
    uint8_t otk[64];
    memset(zero, 0, sizeof zero);
    bm_cpu_crypto_chacha20_slice(key, nonce, 0u, zero, otk, 0u, 64u, 1u);
    otk[3] &= 15u; otk[7] &= 15u; otk[11] &= 15u; otk[15] &= 15u;
    otk[4] &= 252u; otk[8] &= 252u; otk[12] &= 252u;
    const uint32_t w0 = load_le32_h(otk + 0u);
    const uint32_t w1 = load_le32_h(otk + 4u);
    const uint32_t w2 = load_le32_h(otk + 8u);
    const uint32_t w3 = load_le32_h(otk + 12u);
    r1_out->l[0] = w0 & 0x3FFFFFFu;
    r1_out->l[1] = ((w0 >> 26) | (w1 << 6)) & 0x3FFFFFFu;
    r1_out->l[2] = ((w1 >> 20) | (w2 << 12)) & 0x3FFFFFFu;
    r1_out->l[3] = ((w2 >> 14) | (w3 << 18)) & 0x3FFFFFFu;
    r1_out->l[4] = w3 >> 8;
    s_out[0] = load_le32_h(otk + 16u);
    s_out[1] = load_le32_h(otk + 20u);
    s_out[2] = load_le32_h(otk + 24u);
    s_out[3] = load_le32_h(otk + 28u);
}

static void p26_to_p44(const uint32_t l[5], uint64_t out44[3])
{
    const uint64_t lo64 =
        (uint64_t)l[0] | ((uint64_t)l[1] << 26) | ((uint64_t)l[2] << 52);
    const uint64_t hi64 = ((uint64_t)l[2] >> 12) | ((uint64_t)l[3] << 14) |
                          ((uint64_t)l[4] << 40);
    const uint64_t top2 = (uint64_t)l[4] >> 24;
    out44[0] = lo64 & 0x00000FFFFFFFFFFFull;
    out44[1] = ((lo64 >> 44) | (hi64 << 20)) & 0x00000FFFFFFFFFFFull;
    out44[2] = (hi64 >> 24) | (top2 << 40);
}

static uint32_t gpu_mod_pow(uint32_t base, uint32_t exp, uint32_t mod)
{
    uint64_t r = 1ull;
    uint64_t b = base % mod;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            r = (r * b) % mod;
        }
        b = (b * b) % mod;
        exp >>= 1;
    }
    return (uint32_t)r;
}

static uint32_t gpu_bitrev(uint32_t x, uint32_t bits)
{
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary, Pipelines, & Read-Only LUTs (ARC Cleanup)
// ---------------------------------------------------------------------------

typedef struct crypto_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib_aes;
    id<MTLLibrary> lib_cc_sha;
    id<MTLLibrary> lib_ntt;
    id<MTLComputePipelineState> aes256_ctr;
    id<MTLComputePipelineState> aes256_gcm_part;
    id<MTLComputePipelineState> aes256_gcm_final;
    id<MTLComputePipelineState> chacha20;
    id<MTLComputePipelineState> chacha20_poly_part;
    id<MTLComputePipelineState> poly1305_final;
    id<MTLComputePipelineState> sha256_batch_fast;
    id<MTLComputePipelineState> sha256_batch_gen;
    id<MTLComputePipelineState> merkle_leaf_sub64_fast;
    id<MTLComputePipelineState> merkle_leaf_sub128;
    id<MTLComputePipelineState> merkle_level_sub128;
    id<MTLComputePipelineState> kyber_ntt;
    id<MTLComputePipelineState> kyber_basemul;
    id<MTLComputePipelineState> ntt_u32_256;
    id<MTLComputePipelineState> ntt_u32_512;
    id<MTLComputePipelineState> ntt_u32_1024;
    id<MTLComputePipelineState> ntt_u32_2048;
    id<MTLComputePipelineState> ntt_u32_4096;
    id<MTLComputePipelineState> ntt_u32_pointmul;
    id<MTLBuffer> aes_te0_buf;
    id<MTLBuffer> aes_sbox_buf;
    id<MTLBuffer> ghash_rtab_buf;
    id<MTLBuffer> kyber_zetas_buf;
    id<MTLBuffer> kyber_gammas_buf;
    struct crypto_gpu_cache *next;
} crypto_gpu_cache;

static pthread_mutex_t g_crypto_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static crypto_gpu_cache *g_crypto_cache_head = NULL;

static void clear_crypto_cache(crypto_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->lib_aes = nil;
    c->lib_cc_sha = nil;
    c->lib_ntt = nil;
    c->aes256_ctr = nil;
    c->aes256_gcm_part = nil;
    c->aes256_gcm_final = nil;
    c->chacha20 = nil;
    c->chacha20_poly_part = nil;
    c->poly1305_final = nil;
    c->sha256_batch_fast = nil;
    c->sha256_batch_gen = nil;
    c->merkle_leaf_sub64_fast = nil;
    c->merkle_leaf_sub128 = nil;
    c->merkle_level_sub128 = nil;
    c->kyber_ntt = nil;
    c->kyber_basemul = nil;
    c->ntt_u32_256 = nil;
    c->ntt_u32_512 = nil;
    c->ntt_u32_1024 = nil;
    c->ntt_u32_2048 = nil;
    c->ntt_u32_4096 = nil;
    c->ntt_u32_pointmul = nil;
    c->aes_te0_buf = nil;
    c->aes_sbox_buf = nil;
    c->ghash_rtab_buf = nil;
    c->kyber_zetas_buf = nil;
    c->kyber_gammas_buf = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msz, "missing Metal kernel function");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to build Metal pipeline");
    }
    return pso;
}

static crypto_gpu_cache *get_crypto_gpu_cache(id<MTLDevice> dev, char *msg,
                                              size_t msz)
{
    pthread_mutex_lock(&g_crypto_cache_lock);
    for (crypto_gpu_cache *p = g_crypto_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_crypto_cache_lock);
            return p;
        }
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;

    NSError *err = nil;
    id<MTLLibrary> lib_aes =
        [dev newLibraryWithSource:crypto_sym_metal_source()
                          options:opts
                            error:&err];
    if (lib_aes == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile AES Metal library");
        pthread_mutex_unlock(&g_crypto_cache_lock);
        return NULL;
    }
    err = nil;
    id<MTLLibrary> lib_cc_sha =
        [dev newLibraryWithSource:crypto_chacha_sha_metal_source()
                          options:opts
                            error:&err];
    if (lib_cc_sha == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile ChaCha/SHA Metal library");
        pthread_mutex_unlock(&g_crypto_cache_lock);
        return NULL;
    }
    err = nil;
    id<MTLLibrary> lib_ntt =
        [dev newLibraryWithSource:crypto_ntt_metal_source()
                          options:opts
                            error:&err];
    if (lib_ntt == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile NTT Metal library");
        pthread_mutex_unlock(&g_crypto_cache_lock);
        return NULL;
    }

    crypto_gpu_cache *node =
        (crypto_gpu_cache *)calloc(1u, sizeof(crypto_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating crypto GPU cache");
        pthread_mutex_unlock(&g_crypto_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib_aes = lib_aes;
    node->lib_cc_sha = lib_cc_sha;
    node->lib_ntt = lib_ntt;
    node->aes256_ctr = make_pso(dev, lib_aes, @"aes256_ctr_kernel", msg, msz);
    node->aes256_gcm_part =
        make_pso(dev, lib_aes, @"aes256_gcm_part", msg, msz);
    node->aes256_gcm_final =
        make_pso(dev, lib_aes, @"aes256_gcm_final", msg, msz);
    node->chacha20 = make_pso(dev, lib_cc_sha, @"chacha20_kernel", msg, msz);
    node->chacha20_poly_part =
        make_pso(dev, lib_cc_sha, @"chacha20_poly_part", msg, msz);
    node->poly1305_final =
        make_pso(dev, lib_cc_sha, @"poly1305_final", msg, msz);
    node->sha256_batch_fast =
        make_pso(dev, lib_cc_sha, @"sha256_batch_fast", msg, msz);
    node->sha256_batch_gen =
        make_pso(dev, lib_cc_sha, @"sha256_batch_gen", msg, msz);
    node->merkle_leaf_sub64_fast =
        make_pso(dev, lib_cc_sha, @"merkle_leaf_sub64_fast", msg, msz);
    node->merkle_leaf_sub128 =
        make_pso(dev, lib_cc_sha, @"merkle_leaf_sub128", msg, msz);
    node->merkle_level_sub128 =
        make_pso(dev, lib_cc_sha, @"merkle_level_sub128", msg, msz);
    node->kyber_ntt = make_pso(dev, lib_ntt, @"kyber_ntt_kernel", msg, msz);
    node->kyber_basemul =
        make_pso(dev, lib_ntt, @"kyber_basemul_kernel", msg, msz);
    node->ntt_u32_256 = make_pso(dev, lib_ntt, @"ntt_u32_256", msg, msz);
    node->ntt_u32_512 = make_pso(dev, lib_ntt, @"ntt_u32_512", msg, msz);
    node->ntt_u32_1024 = make_pso(dev, lib_ntt, @"ntt_u32_1024", msg, msz);
    node->ntt_u32_2048 = make_pso(dev, lib_ntt, @"ntt_u32_2048", msg, msz);
    node->ntt_u32_4096 = make_pso(dev, lib_ntt, @"ntt_u32_4096", msg, msz);
    node->ntt_u32_pointmul =
        make_pso(dev, lib_ntt, @"ntt_u32_pointmul", msg, msz);

    uint32_t te0[256];
    uint16_t rtab[256];
    uint32_t kz[128];
    uint32_t kg[128];
    build_aes_te0(te0);
    build_ghash_rtab(rtab);
    for (uint32_t i = 0u; i < 128u; i++) {
        kz[i] = gpu_mod_pow(17u, gpu_bitrev(i, 7u), 3329u);
    }
    for (uint32_t i = 0u; i < 64u; i++) {
        kg[2u * i] = kz[64u + i];
        kg[2u * i + 1u] = (3329u - kz[64u + i]) % 3329u;
    }
    node->aes_te0_buf =
        [dev newBufferWithBytes:te0
                         length:sizeof te0
                        options:MTLResourceStorageModeShared];
    node->aes_sbox_buf =
        [dev newBufferWithBytes:kGpuAesSbox
                         length:sizeof kGpuAesSbox
                        options:MTLResourceStorageModeShared];
    node->ghash_rtab_buf =
        [dev newBufferWithBytes:rtab
                         length:sizeof rtab
                        options:MTLResourceStorageModeShared];
    node->kyber_zetas_buf =
        [dev newBufferWithBytes:kz
                         length:sizeof kz
                        options:MTLResourceStorageModeShared];
    node->kyber_gammas_buf =
        [dev newBufferWithBytes:kg
                         length:sizeof kg
                        options:MTLResourceStorageModeShared];

    const int ok =
        (node->aes256_ctr != nil && node->aes256_gcm_part != nil &&
         node->aes256_gcm_final != nil && node->chacha20 != nil &&
         node->chacha20_poly_part != nil && node->poly1305_final != nil &&
         node->sha256_batch_fast != nil && node->sha256_batch_gen != nil &&
         node->merkle_leaf_sub64_fast != nil &&
         node->merkle_leaf_sub128 != nil && node->merkle_level_sub128 != nil &&
         node->kyber_ntt != nil && node->kyber_basemul != nil &&
         node->ntt_u32_256 != nil && node->ntt_u32_512 != nil &&
         node->ntt_u32_1024 != nil && node->ntt_u32_2048 != nil &&
         node->ntt_u32_4096 != nil && node->ntt_u32_pointmul != nil &&
         node->aes_te0_buf != nil && node->aes_sbox_buf != nil &&
         node->ghash_rtab_buf != nil && node->kyber_zetas_buf != nil &&
         node->kyber_gammas_buf != nil);
    if (!ok) {
        clear_crypto_cache(node);
        free(node);
        pthread_mutex_unlock(&g_crypto_cache_lock);
        return NULL;
    }

    node->next = g_crypto_cache_head;
    g_crypto_cache_head = node;
    pthread_mutex_unlock(&g_crypto_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    CSC_PRIV_A = 0,
    CSC_PRIV_B = 1,
    CSC_PRIV_C = 2,
    CSC_PRIV_COUNT = 3
};

enum {
    CSC_SH_TAB1 = 0,
    CSC_SH_TAB2 = 1,
    CSC_SH_TAB3 = 2,
    CSC_SH_SMALL = 3,
    CSC_SH_COUNT = 4
};

@interface BmCryptoScratch : NSObject {
  @public
    id<MTLBuffer> _priv[CSC_PRIV_COUNT];
    id<MTLBuffer> _sh[CSC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmCryptoScratch
- (void)dealloc
{
    for (int i = 0; i < CSC_PRIV_COUNT; i++) {
        _priv[i] = nil;
    }
    for (int i = 0; i < CSC_SH_COUNT; i++) {
        _sh[i] = nil;
    }
}
@end

static int ensure_c_priv(BmCryptoScratch *sc, id<MTLDevice> dev, int slot,
                         size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

static int ensure_c_sh(BmCryptoScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmCryptoScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmCryptoScratch *> *_slots;
}
- (BmCryptoScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmCryptoScratch *)sc;
@end

@implementation BmCryptoScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmCryptoScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmCryptoScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmCryptoScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmCryptoScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmCryptoScratch *)sc
{
    if (sc == nil) {
        return;
    }
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// Per-context immutable cache of GPU NTT twiddle buffers (up to 8 entries).
#define GPU_NTT_TW_SLOTS 8
typedef struct gpu_ntt_tw_entry {
    uint32_t n;
    uint32_t q;
    uint32_t psi;
    uint32_t n_inv;
    uint32_t n_inv_q;
    id<MTLBuffer> fwd_tw;
    id<MTLBuffer> inv_tw;
} gpu_ntt_tw_entry;

// ---------------------------------------------------------------------------
// Engine Handle, Synchronization, & Shape-Key-Aware Adaptive Hetero State
// ---------------------------------------------------------------------------

enum {
    CRYPTO_OP_AES_CTR = 0,
    CRYPTO_OP_AES_GCM = 1,
    CRYPTO_OP_AES_GCM_DEC = 2,
    CRYPTO_OP_CHACHA = 3,
    CRYPTO_OP_CHACHA_POLY = 4,
    CRYPTO_OP_CHACHA_POLY_DEC = 5,
    CRYPTO_OP_SHA_BATCH = 6,
    CRYPTO_OP_MERKLE = 7,
    CRYPTO_OP_KYBER_FWD = 8,
    CRYPTO_OP_KYBER_INV = 9,
    CRYPTO_OP_KYBER_BM = 10,
    CRYPTO_OP_NTT_U32_FWD = 11,
    CRYPTO_OP_NTT_U32_INV = 12,
    CRYPTO_OP_NTT_PM = 13,
    CRYPTO_OP_COUNT = 14
};

typedef struct crypto_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t early_streak;
    uint32_t recal;
    uint32_t recal_done;
    uint32_t analytical_pending;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} crypto_hetero_state;

struct bm_gpu_crypto {
    bm_crypto_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    crypto_gpu_cache *cache;
    BmCryptoScratch *sync_scratch;
    BmCryptoScratchPool *encode_pool;
    gpu_ntt_tw_entry ntt_tw[GPU_NTT_TW_SLOTS];
    int ntt_tw_count;
    pthread_mutex_t tw_lock;
    float user_split_frac;
    crypto_hetero_state hetero[CRYPTO_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_crypto_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static crypto_gpu_cache *lazy_cache_build(bm_gpu_crypto *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    crypto_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_crypto_build_lock);
    if (c->cache == NULL) {
        crypto_gpu_cache *built = get_crypto_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    crypto_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_crypto_build_lock);
    return out;
}

static crypto_gpu_cache *lazy_cache_get(const bm_gpu_crypto *ctx_in)
{
    return lazy_cache_build((bm_gpu_crypto *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_crypto *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + CRYPTO_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_crypto *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(eng, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * CRYPTO_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = CRYPTO_HETERO_RATE_WEIGHT * cur +
                (1.0 - CRYPTO_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > CRYPTO_HETERO_OH_CAP_NS) {
        return;
    }
    if (*slot <= 0.0 || (double)ns * CRYPTO_HETERO_SNAP_RATIO < *slot) {
        *slot = (double)ns;
    } else {
        *slot = CRYPTO_HETERO_RATE_WEIGHT * (double)ns +
                (1.0 - CRYPTO_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_crypto *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) {
        return 0;
    }
    crypto_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < CRYPTO_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_crypto *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) {
            f = 0.001;
        }
        if (f > 0.999) {
            f = 0.999;
        }
        return f;
    }
    crypto_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->early_streak = 0u;
        tr->recal = 0u;
        tr->recal_done = 0u;
        tr->analytical_pending = 0u;
        tr->gpu_frac = init_frac;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_launch_ns = 0.0;
    }
    if (tr->analytical_pending != 0u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0 && total_work > 0.0) {
        tr->analytical_pending = 0u;
        const double denom = tr->gpu_rate + tr->cpu_rate;
        double f = (tr->gpu_rate / denom) *
                   (1.0 - (tr->cpu_rate * tr->gpu_launch_ns) / total_work);
        if (f <= 0.0) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < CRYPTO_HETERO_MIN_FRAC) {
            f = CRYPTO_HETERO_MIN_FRAC;
        }
        if (f > CRYPTO_HETERO_MAX_FRAC) {
            f = CRYPTO_HETERO_MAX_FRAC;
        }
        if (fabs(f - tr->gpu_frac) > CRYPTO_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_crypto *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) {
        return;
    }
    crypto_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        return;
    }
    const uint32_t prev_calls = tr->calls++;
    if (prev_calls == 0u) {
        return;
    }
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    const double total_work = gpu_work + cpu_work;
    if (used_wait_ts) {
        tr->recal = 0u;
        tr->early_streak = 0u;
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull) {
            const uint64_t gpu_exec_ns = ge - gs;
            update_rate(&tr->gpu_rate, gpu_work, gpu_exec_ns);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) {
                update_latency(&tr->gpu_launch_ns, launch_ns);
            }
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < CRYPTO_HETERO_MAX_FRAC - 0.005) {
            if (tr->recal_done == 0u) {
                double nf = tr->gpu_frac + 0.04;
                if (nf > CRYPTO_HETERO_MAX_FRAC) {
                    nf = CRYPTO_HETERO_MAX_FRAC;
                }
                tr->gpu_frac = nf;
            } else if (tr->early_streak >= 3u) {
                double nf = tr->gpu_frac + 0.008;
                if (nf > CRYPTO_HETERO_MAX_FRAC) {
                    nf = CRYPTO_HETERO_MAX_FRAC;
                }
                tr->gpu_frac = nf;
                tr->early_streak = 0u;
            }
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        tr->recal_done = 1u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= CRYPTO_HETERO_MIN_FRAC + 1e-6 &&
            tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double step = -0.20 * (diff / scale);
            if (step < -0.08) {
                step = -0.08;
            }
            double nf = tr->gpu_frac + step;
            if (nf < CRYPTO_HETERO_MIN_FRAC) {
                nf = CRYPTO_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = nf;
        }
    }
}

static bm_status get_ntt_tw_bufs(bm_gpu_crypto *eng,
                                 const bm_crypto_ntt_u32_desc *desc,
                                 BmCryptoScratch *fallback_sc,
                                 id<MTLBuffer> *tw_buf_out, uint32_t *n_inv_out,
                                 uint32_t *n_inv_q_out, bm_crypto_ntt_dir dir)
{
    pthread_mutex_lock(&eng->tw_lock);
    for (int i = 0; i < eng->ntt_tw_count; i++) {
        if (eng->ntt_tw[i].n == desc->n && eng->ntt_tw[i].q == desc->q &&
            eng->ntt_tw[i].psi == desc->psi) {
            *tw_buf_out = (dir == BM_CRYPTO_NTT_INVERSE)
                              ? eng->ntt_tw[i].inv_tw
                              : eng->ntt_tw[i].fwd_tw;
            *n_inv_out = eng->ntt_tw[i].n_inv;
            *n_inv_q_out = eng->ntt_tw[i].n_inv_q;
            pthread_mutex_unlock(&eng->tw_lock);
            return BM_OK;
        }
    }
    uint32_t fwd_w[4096], fwd_wq[4096], inv_w[4096], inv_wq[4096];
    uint32_t n_inv = 0u, n_inv_q = 0u;
    bm_cpu_crypto_ntt_u32_build_tables(desc->n, desc->q, desc->psi, fwd_w,
                                       fwd_wq, inv_w, inv_wq, &n_inv, &n_inv_q);
    uint32_t packed_f[4096 * 2];
    uint32_t packed_i[4096 * 2];
    for (uint32_t k = 0u; k < desc->n; k++) {
        packed_f[k * 2u] = fwd_w[k];
        packed_f[k * 2u + 1u] = fwd_wq[k];
        packed_i[k * 2u] = inv_w[k];
        packed_i[k * 2u + 1u] = inv_wq[k];
    }
    const size_t bytes = (size_t)desc->n * 8u;
    if (eng->ntt_tw_count < GPU_NTT_TW_SLOTS) {
        id<MTLBuffer> fb =
            [eng->dev newBufferWithBytes:packed_f
                                  length:bytes
                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib =
            [eng->dev newBufferWithBytes:packed_i
                                  length:bytes
                                 options:MTLResourceStorageModeShared];
        if (fb == nil || ib == nil) {
            pthread_mutex_unlock(&eng->tw_lock);
            return BM_ERR_MEMORY;
        }
        const int idx = eng->ntt_tw_count++;
        eng->ntt_tw[idx].n = desc->n;
        eng->ntt_tw[idx].q = desc->q;
        eng->ntt_tw[idx].psi = desc->psi;
        eng->ntt_tw[idx].n_inv = n_inv;
        eng->ntt_tw[idx].n_inv_q = n_inv_q;
        eng->ntt_tw[idx].fwd_tw = fb;
        eng->ntt_tw[idx].inv_tw = ib;
        *tw_buf_out = (dir == BM_CRYPTO_NTT_INVERSE) ? ib : fb;
        *n_inv_out = n_inv;
        *n_inv_q_out = n_inv_q;
        pthread_mutex_unlock(&eng->tw_lock);
        return BM_OK;
    }
    pthread_mutex_unlock(&eng->tw_lock);
    if (!ensure_c_sh(fallback_sc, eng->dev, CSC_SH_TAB1, bytes)) {
        return BM_ERR_MEMORY;
    }
    memcpy(fallback_sc->_sh[CSC_SH_TAB1].contents,
           (dir == BM_CRYPTO_NTT_INVERSE) ? packed_i : packed_f, bytes);
    *tw_buf_out = fallback_sc->_sh[CSC_SH_TAB1];
    *n_inv_out = n_inv;
    *n_inv_q_out = n_inv_q;
    return BM_OK;
}

bm_status bm_gpu_crypto_create(void *device, void *queue, bm_crypto_mode mode,
                               bm_gpu_crypto **out, char *message,
                               size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    if (mode != BM_CRYPTO_AUTO && mode != BM_CRYPTO_GPU &&
        mode != BM_CRYPTO_CPU && mode != BM_CRYPTO_HETERO) {
        set_msg(message, message_size, "invalid bm_crypto_mode");
        return BM_ERR_ARG;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev != nil && q != nil && q.device != dev) {
        set_msg(message, message_size, "queue device does not match device");
        return BM_ERR_ARG;
    }
    if (dev == nil && q != nil) {
        dev = q.device;
    }
    if (dev == nil) {
        dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
    }
    if (q == nil) {
        q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create command queue");
            return BM_ERR_METAL;
        }
    }
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    BmCryptoScratch *sc = [[BmCryptoScratch alloc] init];
    BmCryptoScratchPool *pool = [[BmCryptoScratchPool alloc] init];
    if (ev == nil || sc == nil || pool == nil) {
        set_msg(message, message_size, "failed to allocate crypto Metal sync");
        return BM_ERR_MEMORY;
    }
    bm_gpu_crypto *eng = (bm_gpu_crypto *)calloc(1u, sizeof(bm_gpu_crypto));
    if (eng == NULL) {
        set_msg(message, message_size, "out of memory allocating crypto ctx");
        return BM_ERR_MEMORY;
    }
    eng->mode = mode;
    eng->dev = dev;
    eng->queue = q;
    eng->event = ev;
    eng->sync_scratch = sc;
    eng->encode_pool = pool;
    pthread_mutex_init(&eng->tw_lock, NULL);
    pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_CRYPTO_CPU && mode != BM_CRYPTO_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_crypto_free(eng);
        return BM_ERR_METAL;
    }
    *out = eng;
    return BM_OK;
}

void bm_gpu_crypto_free(bm_gpu_crypto *ctx)
{
    if (ctx == NULL) {
        return;
    }
    pthread_mutex_destroy(&ctx->lock);
    pthread_mutex_destroy(&ctx->tw_lock);
    for (int i = 0; i < GPU_NTT_TW_SLOTS; i++) {
        ctx->ntt_tw[i].fwd_tw = nil;
        ctx->ntt_tw[i].inv_tw = nil;
    }
    ctx->encode_pool = nil;
    ctx->sync_scratch = nil;
    ctx->event = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_crypto_set_split(bm_gpu_crypto *ctx, float gpu_frac)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    if (isnan(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_RANGE;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = (gpu_frac <= 0.0f) ? 0.0f : gpu_frac;
    if (ctx->user_split_frac == 0.0f) {
        memset(ctx->hetero, 0, sizeof ctx->hetero);
    }
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal GPU Encode Primitives (Pre-Allocated Scratch, Zero Host Waits)
// ---------------------------------------------------------------------------

static bm_status encode_aes256_ctr_core(bm_gpu_crypto *ctx,
                                        id<MTLCommandBuffer> cb,
                                        const uint8_t key[32],
                                        const uint8_t iv[16],
                                        id<MTLBuffer> in_b, size_t in_off,
                                        id<MTLBuffer> out_b, size_t out_off,
                                        size_t n_bytes, int gcm_mode,
                                        id<MTLBuffer> valid_b, size_t valid_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (n_bytes == 0u) {
        return BM_OK;
    }
    const uint64_t n_blks = ((uint64_t)n_bytes + 15ull) >> 4;
    if (n_blks > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->aes256_ctr;
    if (!pso_supports_tg(pso, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    uint8_t rk_bytes[240];
    bm_cpu_crypto_aes256_expand_key(key, rk_bytes);
    gpu_aes_ctr_p p;
    memset(&p, 0, sizeof p);
    for (int i = 0; i < 60; i++) {
        p.rk[i] = load_be32_h(rk_bytes + i * 4);
    }
    p.iv_hi = load_be64_h(iv);
    p.iv_lo = load_be64_h(iv + 8u);
    p.n_bytes = (uint64_t)n_bytes;
    p.gcm_mode = gcm_mode ? 1u : 0u;
    p.aligned4 = ((in_off & 3u) == 0u && (out_off & 3u) == 0u) ? 1u : 0u;
    p.gated = (valid_b != nil) ? 1u : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_b offset:in_off atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBuffer:lazy_cache_get(ctx)->aes_te0_buf offset:0 atIndex:2];
    [enc setBuffer:lazy_cache_get(ctx)->aes_sbox_buf offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc setBuffer:(valid_b != nil ? valid_b : lazy_cache_get(ctx)->aes_te0_buf)
            offset:(valid_b != nil ? valid_off : 0u)
           atIndex:5];
    const NSUInteger ntg = (NSUInteger)((n_blks + 127ull) >> 7);
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_aes256_gcm_core(
    bm_gpu_crypto *ctx, id<MTLCommandBuffer> cb, BmCryptoScratch *sc,
    const uint8_t key[32], const uint8_t iv[12], id<MTLBuffer> aad_b,
    size_t aad_off, size_t aad_bytes, id<MTLBuffer> in_b, size_t in_off,
    id<MTLBuffer> out_b, size_t out_off, size_t n_bytes, id<MTLBuffer> tag_in_b,
    size_t tag_in_off, id<MTLBuffer> tag_out_b, size_t tag_out_off,
    id<MTLBuffer> valid_b, size_t valid_off, int is_dec, int raw_hash)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputePipelineState> p_part = lazy_cache_get(ctx)->aes256_gcm_part;
    id<MTLComputePipelineState> p_fin = lazy_cache_get(ctx)->aes256_gcm_final;
    if (!pso_supports_tg(p_part, 128u) || !pso_supports_tg(p_fin, 64u) ||
        (is_dec && !raw_hash && n_bytes > 0u &&
         !pso_supports_tg(lazy_cache_get(ctx)->aes256_ctr, 128u))) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t full_blks = (uint64_t)n_bytes >> 4;
    const uint64_t total_chunks = full_blks >> 7;
    uint32_t ntg = (n_bytes == 0u) ? 0u : 1u;
    if (total_chunks > 0ull) {
        ntg = total_chunks < (uint64_t)CRYPTO_MAX_REDUCE_TGS
                  ? (uint32_t)total_chunks
                  : CRYPTO_MAX_REDUCE_TGS;
    }
    const size_t part_h_bytes = (size_t)(ntg > 0u ? ntg : 1u) * 16u;
    const size_t part_b_bytes = (size_t)(ntg > 0u ? ntg : 1u) * 8u;
    // Pre-allocate ALL scratch buffers BEFORE opening any compute encoder!
    if (!ensure_c_priv(sc, ctx->dev, CSC_PRIV_A, part_h_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_B, part_b_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_C, 64u) ||
        !ensure_c_sh(sc, ctx->dev, CSC_SH_TAB1, 256u * 16u) ||
        !ensure_c_sh(sc, ctx->dev, CSC_SH_TAB2, 256u * 16u) ||
        !ensure_c_sh(sc, ctx->dev, CSC_SH_TAB3, 128u * 16u) ||
        !ensure_c_sh(sc, ctx->dev, CSC_SH_SMALL, 64u)) {
        return BM_ERR_MEMORY;
    }

    uint8_t rk_bytes[240];
    bm_cpu_crypto_aes256_expand_key(key, rk_bytes);
    uint8_t zero16[16];
    uint8_t h_bytes[16];
    uint8_t j0_blk[16];
    uint8_t ej0_bytes[16];
    memset(zero16, 0, sizeof zero16);
    bm_cpu_crypto_aes256_enc_block(rk_bytes, zero16, h_bytes);
    memcpy(j0_blk, iv, 12u);
    j0_blk[12] = 0u; j0_blk[13] = 0u; j0_blk[14] = 0u; j0_blk[15] = 1u;
    bm_cpu_crypto_aes256_enc_block(rk_bytes, j0_blk, ej0_bytes);

    uint8_t h128_bytes[16];
    bm_cpu_crypto_ghash_pow_bytes(h_bytes, 128ull, h128_bytes);
    build_ghash_shoup_m0(h128_bytes, (uint32_t *)sc->_sh[CSC_SH_TAB1].contents);
    build_ghash_shoup_m0(h_bytes, (uint32_t *)sc->_sh[CSC_SH_TAB2].contents);

    uint32_t *hpows = (uint32_t *)sc->_sh[CSC_SH_TAB3].contents;
    uint8_t cur[16];
    memcpy(cur, h_bytes, 16u);
    for (int k = 127; k >= 0; k--) {
        hpows[k * 4 + 0] = load_be32_h(cur + 0u);
        hpows[k * 4 + 1] = load_be32_h(cur + 4u);
        hpows[k * 4 + 2] = load_be32_h(cur + 8u);
        hpows[k * 4 + 3] = load_be32_h(cur + 12u);
        if (k > 0) {
            uint8_t nxt[16];
            bm_cpu_crypto_ghash_mul_bytes(cur, h_bytes, nxt);
            memcpy(cur, nxt, 16u);
        }
    }

    if (ntg > 0u) {
        gpu_gcm_part_p pp;
        memset(&pp, 0, sizeof pp);
        for (int i = 0; i < 60; i++) {
            pp.rk[i] = load_be32_h(rk_bytes + i * 4);
        }
        pp.iv[0] = load_be32_h(iv + 0u);
        pp.iv[1] = load_be32_h(iv + 4u);
        pp.iv[2] = load_be32_h(iv + 8u);
        pp.n_bytes = (uint64_t)n_bytes;
        pp.ntg = ntg;
        pp.do_enc = is_dec ? 0u : 1u;
        pp.aligned4 = ((in_off & 3u) == 0u &&
                       (is_dec || (out_off & 3u) == 0u))
                          ? 1u
                          : 0u;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:p_part];
        [enc setBuffer:in_b offset:in_off atIndex:0];
        [enc setBuffer:(is_dec ? sc->_priv[CSC_PRIV_C] : out_b)
                offset:(is_dec ? 0u : out_off)
               atIndex:1];
        [enc setBuffer:lazy_cache_get(ctx)->aes_te0_buf offset:0 atIndex:2];
        [enc setBuffer:lazy_cache_get(ctx)->aes_sbox_buf offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[CSC_SH_TAB1] offset:0 atIndex:4];
        [enc setBuffer:lazy_cache_get(ctx)->ghash_rtab_buf offset:0 atIndex:5];
        [enc setBuffer:sc->_sh[CSC_SH_TAB3] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[CSC_PRIV_A] offset:0 atIndex:7];
        [enc setBuffer:sc->_priv[CSC_PRIV_B] offset:0 atIndex:8];
        [enc setBytes:&pp length:sizeof pp atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    gpu_gcm_final_p fp;
    memset(&fp, 0, sizeof fp);
    for (int i = 0; i < 4; i++) {
        fp.h[i] = load_be32_h(h_bytes + i * 4);
        fp.ej0[i] = load_be32_h(ej0_bytes + i * 4);
    }
    fp.aad_bytes = (uint64_t)aad_bytes;
    fp.ct_bytes = (uint64_t)n_bytes;
    fp.ntg = ntg;
    fp.is_dec = is_dec ? 1u : 0u;
    fp.raw_hash = raw_hash ? 1u : 0u;

    id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
    if (enc2 == nil) {
        return BM_ERR_METAL;
    }
    [enc2 setComputePipelineState:p_fin];
    [enc2 setBuffer:(aad_b != nil ? aad_b : sc->_priv[CSC_PRIV_C])
             offset:(aad_b != nil ? aad_off : 0u)
            atIndex:0];
    [enc2 setBuffer:sc->_priv[CSC_PRIV_A] offset:0 atIndex:1];
    [enc2 setBuffer:sc->_priv[CSC_PRIV_B] offset:0 atIndex:2];
    [enc2 setBuffer:sc->_sh[CSC_SH_TAB2] offset:0 atIndex:3];
    [enc2 setBuffer:lazy_cache_get(ctx)->ghash_rtab_buf offset:0 atIndex:4];
    [enc2 setBuffer:(tag_in_b != nil ? tag_in_b : sc->_priv[CSC_PRIV_C])
             offset:(tag_in_b != nil ? tag_in_off : 0u)
            atIndex:5];
    [enc2 setBuffer:(tag_out_b != nil ? tag_out_b : sc->_priv[CSC_PRIV_C])
             offset:(tag_out_b != nil ? tag_out_off : 0u)
            atIndex:6];
    [enc2 setBuffer:(valid_b != nil ? valid_b : sc->_priv[CSC_PRIV_C])
             offset:(valid_b != nil ? valid_off : 0u)
            atIndex:7];
    [enc2 setBytes:&fp length:sizeof fp atIndex:8];
    [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc2 endEncoding];

    if (is_dec && !raw_hash && n_bytes > 0u) {
        uint8_t ctr2_iv[16];
        memcpy(ctr2_iv, iv, 12u);
        ctr2_iv[12] = 0u; ctr2_iv[13] = 0u; ctr2_iv[14] = 0u; ctr2_iv[15] = 2u;
        return encode_aes256_ctr_core(ctx, cb, key, ctr2_iv, in_b, in_off,
                                      out_b, out_off, n_bytes, 1, valid_b,
                                      valid_off);
    }
    return BM_OK;
}

static bm_status encode_chacha20_core(bm_gpu_crypto *ctx,
                                      id<MTLCommandBuffer> cb,
                                      const uint8_t key[32],
                                      const uint8_t nonce[12], uint32_t counter,
                                      id<MTLBuffer> in_b, size_t in_off,
                                      id<MTLBuffer> out_b, size_t out_off,
                                      size_t n_bytes, id<MTLBuffer> valid_b,
                                      size_t valid_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (n_bytes == 0u) {
        return BM_OK;
    }
    const uint64_t n_blks = ((uint64_t)n_bytes + 63ull) >> 6;
    if (n_blks > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->chacha20;
    if (!pso_supports_tg(pso, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    gpu_chacha_p p;
    memset(&p, 0, sizeof p);
    for (int i = 0; i < 8; i++) {
        p.key[i] = load_le32_h(key + i * 4);
    }
    for (int i = 0; i < 3; i++) {
        p.nonce[i] = load_le32_h(nonce + i * 4);
    }
    p.init_ctr = counter;
    p.n_bytes = (uint64_t)n_bytes;
    p.aligned4 = ((in_off & 3u) == 0u && (out_off & 3u) == 0u) ? 1u : 0u;
    p.gated = (valid_b != nil) ? 1u : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_b offset:in_off atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc setBuffer:(valid_b != nil ? valid_b : lazy_cache_get(ctx)->aes_te0_buf)
            offset:(valid_b != nil ? valid_off : 0u)
           atIndex:3];
    const NSUInteger ntg = (NSUInteger)((n_blks + 127ull) >> 7);
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_chacha_poly_core(
    bm_gpu_crypto *ctx, id<MTLCommandBuffer> cb, BmCryptoScratch *sc,
    const uint8_t key[32], const uint8_t nonce[12], id<MTLBuffer> aad_b,
    size_t aad_off, size_t aad_bytes, id<MTLBuffer> in_b, size_t in_off,
    id<MTLBuffer> out_b, size_t out_off, size_t n_bytes, id<MTLBuffer> tag_in_b,
    size_t tag_in_off, id<MTLBuffer> tag_out_b, size_t tag_out_off,
    id<MTLBuffer> valid_b, size_t valid_off, int is_dec, int raw_hash)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputePipelineState> p_part = lazy_cache_get(ctx)->chacha20_poly_part;
    id<MTLComputePipelineState> p_fin = lazy_cache_get(ctx)->poly1305_final;
    if (!pso_supports_tg(p_part, 128u) || !pso_supports_tg(p_fin, 1u) ||
        (is_dec && !raw_hash && n_bytes > 0u &&
         !pso_supports_tg(lazy_cache_get(ctx)->chacha20, 128u))) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t full_cc = (uint64_t)n_bytes >> 6;
    const uint64_t total_chunks = full_cc >> 7;
    uint32_t ntg = (n_bytes == 0u) ? 0u : 1u;
    if (total_chunks > 0ull) {
        ntg = total_chunks < (uint64_t)CRYPTO_MAX_REDUCE_TGS
                  ? (uint32_t)total_chunks
                  : CRYPTO_MAX_REDUCE_TGS;
    }
    const size_t part_h_bytes = (size_t)(ntg > 0u ? ntg : 1u) * 32u;
    const size_t part_b_bytes = (size_t)(ntg > 0u ? ntg : 1u) * 8u;
    if (!ensure_c_priv(sc, ctx->dev, CSC_PRIV_A, part_h_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_B, part_b_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_C, 64u) ||
        !ensure_c_sh(sc, ctx->dev, CSC_SH_TAB1, 128u * 32u) ||
        !ensure_c_sh(sc, ctx->dev, CSC_SH_SMALL, 64u)) {
        return BM_ERR_MEMORY;
    }

    host_p26 r1;
    uint32_t s_w[4];
    host_poly_otk_p26(key, nonce, &r1, s_w);
    const host_p26 r2 = hp26_mul(r1, r1);
    const host_p26 r3 = hp26_mul(r2, r1);
    const host_p26 r4 = hp26_mul(r2, r2);
    const host_p26 r512 = hp26_pow(r1, 512ull);

    uint32_t *rpows = (uint32_t *)sc->_sh[CSC_SH_TAB1].contents;
    host_p26 cur = {{1u, 0u, 0u, 0u, 0u}};
    for (int lid = 127; lid >= 0; lid--) {
        uint32_t *dst = rpows + lid * 8;
        for (int k = 0; k < 5; k++) {
            dst[k] = cur.l[k];
        }
        dst[5] = dst[6] = dst[7] = 0u;
        if (lid > 0) {
            cur = hp26_mul(cur, r4);
        }
    }

    if (ntg > 0u) {
        gpu_cc_poly_part_p pp;
        memset(&pp, 0, sizeof pp);
        for (int i = 0; i < 8; i++) {
            pp.key[i] = load_le32_h(key + i * 4);
        }
        for (int i = 0; i < 3; i++) {
            pp.nonce[i] = load_le32_h(nonce + i * 4);
        }
        pp.ntg = ntg;
        pp.n_bytes = (uint64_t)n_bytes;
        pp.do_enc = is_dec ? 0u : 1u;
        pp.aligned4 = ((in_off & 3u) == 0u &&
                       (is_dec || (out_off & 3u) == 0u))
                          ? 1u
                          : 0u;
        for (int k = 0; k < 5; k++) {
            pp.r1[k] = r1.l[k];
            pp.r2[k] = r2.l[k];
            pp.r3[k] = r3.l[k];
            pp.r4[k] = r4.l[k];
            pp.r512[k] = r512.l[k];
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:p_part];
        [enc setBuffer:in_b offset:in_off atIndex:0];
        [enc setBuffer:(is_dec ? sc->_priv[CSC_PRIV_C] : out_b)
                offset:(is_dec ? 0u : out_off)
               atIndex:1];
        [enc setBuffer:sc->_sh[CSC_SH_TAB1] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_A] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[CSC_PRIV_B] offset:0 atIndex:4];
        [enc setBytes:&pp length:sizeof pp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    gpu_poly_final_p fp;
    memset(&fp, 0, sizeof fp);
    for (int k = 0; k < 5; k++) {
        fp.r1[k] = r1.l[k];
    }
    for (int k = 0; k < 4; k++) {
        fp.s[k] = s_w[k];
    }
    fp.aad_bytes = (uint64_t)aad_bytes;
    fp.ct_bytes = (uint64_t)n_bytes;
    fp.ntg = ntg;
    fp.is_dec = is_dec ? 1u : 0u;
    fp.raw_hash = raw_hash ? 1u : 0u;

    id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
    if (enc2 == nil) {
        return BM_ERR_METAL;
    }
    [enc2 setComputePipelineState:p_fin];
    [enc2 setBuffer:(aad_b != nil ? aad_b : sc->_priv[CSC_PRIV_C])
             offset:(aad_b != nil ? aad_off : 0u)
            atIndex:0];
    [enc2 setBuffer:sc->_priv[CSC_PRIV_A] offset:0 atIndex:1];
    [enc2 setBuffer:sc->_priv[CSC_PRIV_B] offset:0 atIndex:2];
    [enc2 setBuffer:(tag_in_b != nil ? tag_in_b : sc->_priv[CSC_PRIV_C])
             offset:(tag_in_b != nil ? tag_in_off : 0u)
            atIndex:3];
    [enc2 setBuffer:(tag_out_b != nil ? tag_out_b : sc->_priv[CSC_PRIV_C])
             offset:(tag_out_b != nil ? tag_out_off : 0u)
            atIndex:4];
    [enc2 setBuffer:(valid_b != nil ? valid_b : sc->_priv[CSC_PRIV_C])
             offset:(valid_b != nil ? valid_off : 0u)
            atIndex:5];
    [enc2 setBytes:&fp length:sizeof fp atIndex:6];
    [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc2 endEncoding];

    if (is_dec && !raw_hash && n_bytes > 0u) {
        return encode_chacha20_core(ctx, cb, key, nonce, 1u, in_b, in_off,
                                    out_b, out_off, n_bytes, valid_b,
                                    valid_off);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable _encode APIs: AES-256 & ChaCha20-Poly1305
// ---------------------------------------------------------------------------

bm_status bm_gpu_crypto_aes256_ctr_encode(
    bm_gpu_crypto *ctx, void *cb_ptr,
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_AES_BLOCK_BYTES], void *in_buf, size_t in_off,
    void *out_buf, size_t out_off, size_t n_bytes)
{
    if (ctx == NULL || cb_ptr == NULL || key == NULL || iv == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (n_bytes == 0u) {
        return BM_OK;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (!check_buf_range(ib, ctx->dev, in_off, n_bytes, 1u) ||
        !check_buf_range(ob, ctx->dev, out_off, n_bytes, 1u) ||
        bufs_bad_partial(ib, in_off, n_bytes, ob, out_off, n_bytes)) {
        return BM_ERR_ARG;
    }
    return encode_aes256_ctr_core(ctx, cb, key, iv, ib, in_off, ob, out_off,
                                  n_bytes, 0, nil, 0u);
}

bm_status bm_gpu_crypto_aes256_gcm_enc_encode(
    bm_gpu_crypto *ctx, void *cb_ptr,
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], void *aad_buf, size_t aad_off,
    size_t aad_bytes, void *pt_buf, size_t pt_off, void *ct_buf, size_t ct_off,
    size_t n_bytes, void *tag_out_buf, size_t tag_out_off)
{
    if (ctx == NULL || cb_ptr == NULL || key == NULL || iv == NULL ||
        tag_out_buf == NULL) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)n_bytes > (((1ull << 32) - 2ull) * 16ull)) {
        return BM_ERR_RANGE;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)aad_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pt_buf;
    id<MTLBuffer> cb_out = (__bridge id<MTLBuffer>)ct_buf;
    id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tag_out_buf;
    if ((aad_bytes > 0u && !check_buf_range(ab, ctx->dev, aad_off, aad_bytes, 1u)) ||
        (n_bytes > 0u &&
         (!check_buf_range(pb, ctx->dev, pt_off, n_bytes, 1u) ||
          !check_buf_range(cb_out, ctx->dev, ct_off, n_bytes, 1u))) ||
        !check_buf_range(tb, ctx->dev, tag_out_off, BM_CRYPTO_GCM_TAG_BYTES, 1u)) {
        return BM_ERR_ARG;
    }
    if (bufs_bad_partial(pb, pt_off, n_bytes, cb_out, ct_off, n_bytes) ||
        bufs_overlap(ab, aad_off, aad_bytes, cb_out, ct_off, n_bytes) ||
        bufs_overlap(ab, aad_off, aad_bytes, tb, tag_out_off, 16u) ||
        bufs_overlap(cb_out, ct_off, n_bytes, tb, tag_out_off, 16u)) {
        return BM_ERR_ARG;
    }
    BmCryptoScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    bm_status st = encode_aes256_gcm_core(
        ctx, cb, sc, key, iv, aad_bytes > 0u ? ab : nil, aad_off, aad_bytes,
        n_bytes > 0u ? pb : nil, pt_off, n_bytes > 0u ? cb_out : nil, ct_off,
        n_bytes, nil, 0u, tb, tag_out_off, nil, 0u, 0, 0);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_crypto_aes256_gcm_dec_encode(
    bm_gpu_crypto *ctx, void *cb_ptr,
    const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], void *aad_buf, size_t aad_off,
    size_t aad_bytes, void *ct_buf, size_t ct_off, void *pt_buf, size_t pt_off,
    size_t n_bytes, void *tag_buf, size_t tag_off, void *valid_out_buf,
    size_t valid_out_off)
{
    if (ctx == NULL || cb_ptr == NULL || key == NULL || iv == NULL ||
        tag_buf == NULL || valid_out_buf == NULL) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)n_bytes > (((1ull << 32) - 2ull) * 16ull)) {
        return BM_ERR_RANGE;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)aad_buf;
    id<MTLBuffer> ctb = (__bridge id<MTLBuffer>)ct_buf;
    id<MTLBuffer> ptb = (__bridge id<MTLBuffer>)pt_buf;
    id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tag_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)valid_out_buf;
    if ((aad_bytes > 0u && !check_buf_range(ab, ctx->dev, aad_off, aad_bytes, 1u)) ||
        (n_bytes > 0u &&
         (!check_buf_range(ctb, ctx->dev, ct_off, n_bytes, 1u) ||
          !check_buf_range(ptb, ctx->dev, pt_off, n_bytes, 1u))) ||
        !check_buf_range(tb, ctx->dev, tag_off, BM_CRYPTO_GCM_TAG_BYTES, 1u) ||
        !check_buf_range(vb, ctx->dev, valid_out_off, 4u, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_bad_partial(ctb, ct_off, n_bytes, ptb, pt_off, n_bytes) ||
        bufs_overlap(ab, aad_off, aad_bytes, ptb, pt_off, n_bytes) ||
        bufs_overlap(tb, tag_off, 16u, ptb, pt_off, n_bytes) ||
        bufs_overlap(vb, valid_out_off, 4u, ptb, pt_off, n_bytes) ||
        bufs_overlap(vb, valid_out_off, 4u, tb, tag_off, 16u) ||
        bufs_overlap(vb, valid_out_off, 4u, ctb, ct_off, n_bytes)) {
        return BM_ERR_ARG;
    }
    BmCryptoScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    bm_status st = encode_aes256_gcm_core(
        ctx, cb, sc, key, iv, aad_bytes > 0u ? ab : nil, aad_off, aad_bytes,
        n_bytes > 0u ? ctb : nil, ct_off, n_bytes > 0u ? ptb : nil, pt_off,
        n_bytes, tb, tag_off, nil, 0u, vb, valid_out_off, 1, 0);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_crypto_chacha20_encode(
    bm_gpu_crypto *ctx, void *cb_ptr,
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], uint32_t counter,
    void *in_buf, size_t in_off, void *out_buf, size_t out_off, size_t n_bytes)
{
    if (ctx == NULL || cb_ptr == NULL || key == NULL || nonce == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (n_bytes == 0u) {
        return BM_OK;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (!check_buf_range(ib, ctx->dev, in_off, n_bytes, 1u) ||
        !check_buf_range(ob, ctx->dev, out_off, n_bytes, 1u) ||
        bufs_bad_partial(ib, in_off, n_bytes, ob, out_off, n_bytes)) {
        return BM_ERR_ARG;
    }
    return encode_chacha20_core(ctx, cb, key, nonce, counter, ib, in_off, ob,
                                out_off, n_bytes, nil, 0u);
}

bm_status bm_gpu_crypto_chacha20_poly1305_enc_encode(
    bm_gpu_crypto *ctx, void *cb_ptr,
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], void *aad_buf,
    size_t aad_off, size_t aad_bytes, void *pt_buf, size_t pt_off, void *ct_buf,
    size_t ct_off, size_t n_bytes, void *tag_out_buf, size_t tag_out_off)
{
    if (ctx == NULL || cb_ptr == NULL || key == NULL || nonce == NULL ||
        tag_out_buf == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)aad_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pt_buf;
    id<MTLBuffer> ctb = (__bridge id<MTLBuffer>)ct_buf;
    id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tag_out_buf;
    if ((aad_bytes > 0u && !check_buf_range(ab, ctx->dev, aad_off, aad_bytes, 1u)) ||
        (n_bytes > 0u &&
         (!check_buf_range(pb, ctx->dev, pt_off, n_bytes, 1u) ||
          !check_buf_range(ctb, ctx->dev, ct_off, n_bytes, 1u))) ||
        !check_buf_range(tb, ctx->dev, tag_out_off,
                         BM_CRYPTO_POLY1305_TAG_BYTES, 1u)) {
        return BM_ERR_ARG;
    }
    if (bufs_bad_partial(pb, pt_off, n_bytes, ctb, ct_off, n_bytes) ||
        bufs_overlap(ab, aad_off, aad_bytes, ctb, ct_off, n_bytes) ||
        bufs_overlap(ab, aad_off, aad_bytes, tb, tag_out_off, 16u) ||
        bufs_overlap(ctb, ct_off, n_bytes, tb, tag_out_off, 16u)) {
        return BM_ERR_ARG;
    }
    BmCryptoScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    bm_status st = encode_chacha_poly_core(
        ctx, cb, sc, key, nonce, aad_bytes > 0u ? ab : nil, aad_off, aad_bytes,
        n_bytes > 0u ? pb : nil, pt_off, n_bytes > 0u ? ctb : nil, ct_off,
        n_bytes, nil, 0u, tb, tag_out_off, nil, 0u, 0, 0);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_crypto_chacha20_poly1305_dec_encode(
    bm_gpu_crypto *ctx, void *cb_ptr,
    const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], void *aad_buf,
    size_t aad_off, size_t aad_bytes, void *ct_buf, size_t ct_off, void *pt_buf,
    size_t pt_off, size_t n_bytes, void *tag_buf, size_t tag_off,
    void *valid_out_buf, size_t valid_out_off)
{
    if (ctx == NULL || cb_ptr == NULL || key == NULL || nonce == NULL ||
        tag_buf == NULL || valid_out_buf == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)aad_buf;
    id<MTLBuffer> ctb = (__bridge id<MTLBuffer>)ct_buf;
    id<MTLBuffer> ptb = (__bridge id<MTLBuffer>)pt_buf;
    id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tag_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)valid_out_buf;
    if ((aad_bytes > 0u && !check_buf_range(ab, ctx->dev, aad_off, aad_bytes, 1u)) ||
        (n_bytes > 0u &&
         (!check_buf_range(ctb, ctx->dev, ct_off, n_bytes, 1u) ||
          !check_buf_range(ptb, ctx->dev, pt_off, n_bytes, 1u))) ||
        !check_buf_range(tb, ctx->dev, tag_off, BM_CRYPTO_POLY1305_TAG_BYTES,
                         1u) ||
        !check_buf_range(vb, ctx->dev, valid_out_off, 4u, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_bad_partial(ctb, ct_off, n_bytes, ptb, pt_off, n_bytes) ||
        bufs_overlap(ab, aad_off, aad_bytes, ptb, pt_off, n_bytes) ||
        bufs_overlap(tb, tag_off, 16u, ptb, pt_off, n_bytes) ||
        bufs_overlap(vb, valid_out_off, 4u, ptb, pt_off, n_bytes) ||
        bufs_overlap(vb, valid_out_off, 4u, tb, tag_off, 16u) ||
        bufs_overlap(vb, valid_out_off, 4u, ctb, ct_off, n_bytes)) {
        return BM_ERR_ARG;
    }
    BmCryptoScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    bm_status st = encode_chacha_poly_core(
        ctx, cb, sc, key, nonce, aad_bytes > 0u ? ab : nil, aad_off, aad_bytes,
        n_bytes > 0u ? ctb : nil, ct_off, n_bytes > 0u ? ptb : nil, pt_off,
        n_bytes, tb, tag_off, nil, 0u, vb, valid_out_off, 1, 0);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

// ---------------------------------------------------------------------------
// Public Composable _encode APIs: SHA-256 Batch, Merkle Tree, Kyber & U32 NTT
// ---------------------------------------------------------------------------

static bm_status encode_sha256_batch_core(bm_gpu_crypto *ctx,
                                          id<MTLCommandBuffer> cb,
                                          id<MTLBuffer> msgs_b, size_t msgs_off,
                                          uint64_t batch, size_t msg_bytes,
                                          id<MTLBuffer> dig_b, size_t dig_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (batch == 0ull) {
        return BM_OK;
    }
    const int fast_ok =
        (msg_bytes > 0u && msg_bytes <= 256u && (msg_bytes & 3u) == 0u &&
         (msgs_off & 3u) == 0u && (dig_off & 3u) == 0u);
    id<MTLComputePipelineState> pso =
        fast_ok ? lazy_cache_get(ctx)->sha256_batch_fast : lazy_cache_get(ctx)->sha256_batch_gen;
    const uint32_t tg_want = fast_ok ? 64u : 128u;
    if (!pso_supports_tg(pso, tg_want)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t ntg = (batch + (uint64_t)tg_want - 1ull) / (uint64_t)tg_want;
    if (ntg > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    gpu_sha_batch_p p;
    p.batch = batch;
    p.msg_bytes = (uint64_t)msg_bytes;
    p.aligned4 = ((msgs_off & 3u) == 0u && (dig_off & 3u) == 0u) ? 1u : 0u;
    p.pad0 = 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:(msgs_b != nil ? msgs_b : lazy_cache_get(ctx)->aes_te0_buf)
            offset:(msgs_b != nil ? msgs_off : 0u)
           atIndex:0];
    [enc setBuffer:dig_b offset:dig_off atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    if (fast_ok) {
        size_t sm_bytes = 64u * msg_bytes;
        if (sm_bytes < 64u * 32u) sm_bytes = 64u * 32u;
        sm_bytes = (sm_bytes + 15u) & ~(size_t)15u;
        [enc setThreadgroupMemoryLength:sm_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_want, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_crypto_sha256_batch_encode(
    bm_gpu_crypto *ctx, void *cb_ptr, void *msgs_buf, size_t msgs_off,
    uint64_t batch, size_t msg_bytes, void *digests_out_buf,
    size_t digests_out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t in_bytes = 0ull, out_bytes = 0ull;
    if (mul_u64_ovf(batch, (uint64_t)msg_bytes, &in_bytes) ||
        mul_u64_ovf(batch, 32ull, &out_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)msgs_buf;
    id<MTLBuffer> db = (__bridge id<MTLBuffer>)digests_out_buf;
    if ((in_bytes > 0ull &&
         !check_buf_range(mb, ctx->dev, msgs_off, (size_t)in_bytes, 1u)) ||
        !check_buf_range(db, ctx->dev, digests_out_off, (size_t)out_bytes, 1u)) {
        return BM_ERR_ARG;
    }
    if (in_bytes > 0ull &&
        bufs_overlap(mb, msgs_off, (size_t)in_bytes, db, digests_out_off,
                     (size_t)out_bytes)) {
        return BM_ERR_ARG;
    }
    return encode_sha256_batch_core(ctx, cb, in_bytes > 0ull ? mb : nil,
                                    msgs_off, batch, msg_bytes, db,
                                    digests_out_off);
}

// Encodes either a complete Merkle tree (sub_only == 0) OR a prefix of
// subtrees (sub_only == 1, writing g_subtrees 32B roots into sub_roots_out).
static bm_status encode_merkle_core(bm_gpu_crypto *ctx, id<MTLCommandBuffer> cb,
                                    BmCryptoScratch *sc, id<MTLBuffer> leaves_b,
                                    size_t leaves_off, uint64_t total_leaves,
                                    uint64_t active_leaves, size_t leaf_bytes,
                                    id<MTLBuffer> root_b, size_t root_off,
                                    id<MTLBuffer> nodes_b, size_t nodes_off,
                                    id<MTLBuffer> sub_roots_b,
                                    size_t sub_roots_off, int sub_only)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const int fast_128 =
        (active_leaves >= 128ull && leaf_bytes > 0u && leaf_bytes <= 128u &&
         (leaf_bytes & 3u) == 0u && (leaves_off & 3u) == 0u);
    const int fast_64 =
        (!fast_128 && active_leaves >= 64ull && leaf_bytes > 0u &&
         leaf_bytes <= 256u && (leaf_bytes & 3u) == 0u &&
         (leaves_off & 3u) == 0u);
    const int fast_ok = fast_128 || fast_64;
    id<MTLComputePipelineState> p_leaf =
        fast_ok ? lazy_cache_get(ctx)->merkle_leaf_sub64_fast
                : lazy_cache_get(ctx)->merkle_leaf_sub128;
    id<MTLComputePipelineState> p_lvl = lazy_cache_get(ctx)->merkle_level_sub128;
    const uint32_t sub_sz =
        fast_128 ? 128u
                 : (fast_64 ? 64u
                            : ((active_leaves >= 128ull)
                                   ? 128u
                                   : (uint32_t)active_leaves));
    const uint32_t leaf_tg = fast_ok ? sub_sz : 128u;
    if (!pso_supports_tg(p_leaf, leaf_tg) || !pso_supports_tg(p_lvl, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t n_sub = active_leaves / (uint64_t)sub_sz;
    if (n_sub > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    // Pre-allocate ALL scratch slots BEFORE opening any compute encoder!
    const size_t need_a = (!sub_only && n_sub > 1ull) ? (size_t)(n_sub * 32ull) : 64u;
    const uint64_t next_sub = (n_sub + 127ull) / 128ull;
    const size_t need_b = (!sub_only && n_sub > 128ull)
                              ? (size_t)(next_sub * 32ull)
                              : 64u;
    const size_t need_ab = need_a > need_b ? need_a : need_b;
    if (!ensure_c_priv(sc, ctx->dev, CSC_PRIV_A, need_ab) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_B, need_ab) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_C, 64u)) {
        return BM_ERR_MEMORY;
    }

    gpu_merkle_leaf_p lp;
    lp.total_leaves = total_leaves;
    lp.n_subtrees = n_sub;
    lp.leaf_bytes = (uint64_t)leaf_bytes;
    lp.sub_size = sub_sz;
    lp.write_nodes = (nodes_b != nil) ? 1u : 0u;
    lp.write_root = (!sub_only && n_sub == 1ull) ? 1u : 0u;
    lp.aligned4 = ((leaves_off & 3u) == 0u &&
                   (nodes_b == nil || (nodes_off & 3u) == 0u) &&
                   (root_b == nil || (root_off & 3u) == 0u))
                      ? 1u
                      : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:p_leaf];
    [enc setBuffer:(leaves_b != nil ? leaves_b : sc->_priv[CSC_PRIV_C])
            offset:(leaves_b != nil ? leaves_off : 0u)
           atIndex:0];
    [enc setBuffer:(sub_only ? sub_roots_b : sc->_priv[CSC_PRIV_A])
            offset:(sub_only ? sub_roots_off : 0u)
           atIndex:1];
    [enc setBuffer:(nodes_b != nil ? nodes_b : sc->_priv[CSC_PRIV_C])
            offset:(nodes_b != nil ? nodes_off : 0u)
           atIndex:2];
    [enc setBuffer:(root_b != nil ? root_b : sc->_priv[CSC_PRIV_C])
            offset:(root_b != nil ? root_off : 0u)
           atIndex:3];
    [enc setBytes:&lp length:sizeof lp atIndex:4];
    if (fast_ok) {
        size_t sm_bytes = (size_t)sub_sz * leaf_bytes;
        if (sm_bytes < (size_t)sub_sz * 32u) sm_bytes = (size_t)sub_sz * 32u;
        sm_bytes = (sm_bytes + 15u) & ~(size_t)15u;
        [enc setThreadgroupMemoryLength:sm_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_sub, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(leaf_tg, 1, 1)];
    [enc endEncoding];

    if (sub_only || n_sub == 1ull) {
        return BM_OK;
    }

    uint64_t cur = n_sub;
    int ping = 0;
    while (cur > 1ull) {
        const uint32_t step = (cur >= 128ull) ? 128u : (uint32_t)cur;
        const uint64_t next = cur / (uint64_t)step;
        gpu_merkle_lvl_p mp;
        mp.total_in = cur;
        mp.sub_size = step;
        mp.write_nodes = (nodes_b != nil) ? 1u : 0u;
        mp.write_root = (next == 1ull) ? 1u : 0u;
        mp.pad0 = 0u;

        id<MTLBuffer> in_r = sc->_priv[ping == 0 ? CSC_PRIV_A : CSC_PRIV_B];
        id<MTLBuffer> out_r = sc->_priv[ping == 0 ? CSC_PRIV_B : CSC_PRIV_A];

        id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
        if (e2 == nil) {
            return BM_ERR_METAL;
        }
        [e2 setComputePipelineState:p_lvl];
        [e2 setBuffer:in_r offset:0 atIndex:0];
        [e2 setBuffer:out_r offset:0 atIndex:1];
        [e2 setBuffer:(nodes_b != nil ? nodes_b : sc->_priv[CSC_PRIV_C])
               offset:(nodes_b != nil ? nodes_off : 0u)
              atIndex:2];
        [e2 setBuffer:root_b offset:root_off atIndex:3];
        [e2 setBytes:&mp length:sizeof mp atIndex:4];
        [e2 dispatchThreadgroups:MTLSizeMake((NSUInteger)next, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e2 endEncoding];
        cur = next;
        ping ^= 1;
    }
    return BM_OK;
}

bm_status bm_gpu_crypto_merkle_sha256_encode(
    bm_gpu_crypto *ctx, void *cb_ptr, void *leaves_buf, size_t leaves_off,
    uint64_t n_leaves, size_t leaf_bytes, void *root_out_buf,
    size_t root_out_off, void *nodes_out_buf, size_t nodes_out_off)
{
    if (ctx == NULL || cb_ptr == NULL || root_out_buf == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    const uint64_t n_nodes = bm_crypto_merkle_node_count(n_leaves);
    if (n_nodes == 0ull) {
        return BM_ERR_RANGE;
    }
    uint64_t in_bytes = 0ull, node_bytes = 0ull;
    if (mul_u64_ovf(n_leaves, (uint64_t)leaf_bytes, &in_bytes) ||
        mul_u64_ovf(n_nodes, 32ull, &node_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> lb = (__bridge id<MTLBuffer>)leaves_buf;
    id<MTLBuffer> rb = (__bridge id<MTLBuffer>)root_out_buf;
    id<MTLBuffer> nb = (__bridge id<MTLBuffer>)nodes_out_buf;
    if ((in_bytes > 0ull &&
         !check_buf_range(lb, ctx->dev, leaves_off, (size_t)in_bytes, 1u)) ||
        !check_buf_range(rb, ctx->dev, root_out_off, 32u, 1u) ||
        (nb != nil &&
         !check_buf_range(nb, ctx->dev, nodes_out_off, (size_t)node_bytes, 1u))) {
        return BM_ERR_ARG;
    }
    if ((in_bytes > 0ull &&
         bufs_overlap(lb, leaves_off, (size_t)in_bytes, rb, root_out_off, 32u)) ||
        (nb != nil &&
         ((in_bytes > 0ull &&
           bufs_overlap(lb, leaves_off, (size_t)in_bytes, nb, nodes_out_off,
                        (size_t)node_bytes)) ||
          bufs_overlap(rb, root_out_off, 32u, nb, nodes_out_off,
                       (size_t)node_bytes)))) {
        return BM_ERR_ARG;
    }
    BmCryptoScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    bm_status st = encode_merkle_core(ctx, cb, sc, in_bytes > 0ull ? lb : nil,
                                      leaves_off, n_leaves, n_leaves,
                                      leaf_bytes, rb, root_out_off, nb,
                                      nodes_out_off, nil, 0u, 0);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

static bm_status encode_ntt_kyber_core(bm_gpu_crypto *ctx,
                                       id<MTLCommandBuffer> cb,
                                       id<MTLBuffer> in_b, size_t in_off,
                                       id<MTLBuffer> out_b, size_t out_off,
                                       uint64_t batch, bm_crypto_ntt_dir dir)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (batch == 0ull) {
        return BM_OK;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->kyber_ntt;
    if (!pso_supports_tg(pso, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t ntg = (batch + 7ull) >> 3;
    if (ntg > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    gpu_kyber_p p = {batch, (dir == BM_CRYPTO_NTT_INVERSE) ? 1u : 0u, 0u};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_b offset:in_off atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBuffer:lazy_cache_get(ctx)->kyber_zetas_buf offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_crypto_ntt_kyber_encode(bm_gpu_crypto *ctx, void *cb_ptr,
                                         void *in_buf, size_t in_off,
                                         void *out_buf, size_t out_off,
                                         uint64_t batch, bm_crypto_ntt_dir dir)
{
    if (ctx == NULL || cb_ptr == NULL ||
        (dir != BM_CRYPTO_NTT_FORWARD && dir != BM_CRYPTO_NTT_INVERSE)) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(batch, 512ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (!check_buf_range(ib, ctx->dev, in_off, (size_t)bytes, 2u) ||
        !check_buf_range(ob, ctx->dev, out_off, (size_t)bytes, 2u) ||
        bufs_bad_partial(ib, in_off, (size_t)bytes, ob, out_off,
                         (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    return encode_ntt_kyber_core(ctx, cb, ib, in_off, ob, out_off, batch, dir);
}

static bm_status encode_ntt_kyber_basemul_core(bm_gpu_crypto *ctx,
                                               id<MTLCommandBuffer> cb,
                                               id<MTLBuffer> a_b, size_t a_off,
                                               id<MTLBuffer> b_b, size_t b_off,
                                               id<MTLBuffer> out_b,
                                               size_t out_off, uint64_t batch)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (batch == 0ull) {
        return BM_OK;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->kyber_basemul;
    if (!pso_supports_tg(pso, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (batch > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    gpu_kyber_p p = {batch, 0u, 0u};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_b offset:a_off atIndex:0];
    [enc setBuffer:b_b offset:b_off atIndex:1];
    [enc setBuffer:out_b offset:out_off atIndex:2];
    [enc setBuffer:lazy_cache_get(ctx)->kyber_gammas_buf offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)batch, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_crypto_ntt_kyber_basemul_encode(bm_gpu_crypto *ctx,
                                                 void *cb_ptr, void *a_buf,
                                                 size_t a_off, void *b_buf,
                                                 size_t b_off, void *out_buf,
                                                 size_t out_off, uint64_t batch)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(batch, 512ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (!check_buf_range(ab, ctx->dev, a_off, (size_t)bytes, 2u) ||
        !check_buf_range(bb, ctx->dev, b_off, (size_t)bytes, 2u) ||
        !check_buf_range(ob, ctx->dev, out_off, (size_t)bytes, 2u) ||
        bufs_bad_partial(ab, a_off, (size_t)bytes, ob, out_off,
                         (size_t)bytes) ||
        bufs_bad_partial(bb, b_off, (size_t)bytes, ob, out_off,
                         (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    return encode_ntt_kyber_basemul_core(ctx, cb, ab, a_off, bb, b_off, ob,
                                         out_off, batch);
}

static bm_status encode_ntt_u32_core(bm_gpu_crypto *ctx,
                                     id<MTLCommandBuffer> cb,
                                     BmCryptoScratch *sc,
                                     const bm_crypto_ntt_u32_desc *desc,
                                     id<MTLBuffer> in_b, size_t in_off,
                                     id<MTLBuffer> out_b, size_t out_off,
                                     uint64_t batch, bm_crypto_ntt_dir dir)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (batch == 0ull) {
        return BM_OK;
    }
    id<MTLComputePipelineState> pso = nil;
    uint32_t tg_sz = 256u;
    uint64_t ntg = batch;
    switch (desc->n) {
    case 256u:
        pso = lazy_cache_get(ctx)->ntt_u32_256;
        tg_sz = 256u;
        ntg = (batch + 7ull) >> 3;
        break;
    case 512u:
        pso = lazy_cache_get(ctx)->ntt_u32_512;
        tg_sz = 128u;
        break;
    case 1024u:
        pso = lazy_cache_get(ctx)->ntt_u32_1024;
        tg_sz = 256u;
        break;
    case 2048u:
        pso = lazy_cache_get(ctx)->ntt_u32_2048;
        tg_sz = 256u;
        break;
    case 4096u:
        pso = lazy_cache_get(ctx)->ntt_u32_4096;
        tg_sz = 256u;
        break;
    default:
        return BM_ERR_RANGE;
    }
    if (!pso_supports_tg(pso, tg_sz)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (ntg > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> tw_b = nil;
    uint32_t n_inv = 0u, n_inv_q = 0u;
    bm_status st =
        get_ntt_tw_bufs(ctx, desc, sc, &tw_b, &n_inv, &n_inv_q, dir);
    if (st != BM_OK) {
        return st;
    }
    gpu_ntt_u32_p p;
    p.batch = batch;
    p.n = desc->n;
    p.q = desc->q;
    p.n_inv = n_inv;
    p.n_inv_q = n_inv_q;
    p.dir = (dir == BM_CRYPTO_NTT_INVERSE) ? 1u : 0u;
    p.pad0 = 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_b offset:in_off atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBuffer:tw_b offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_crypto_ntt_u32_encode(bm_gpu_crypto *ctx, void *cb_ptr,
                                       const bm_crypto_ntt_u32_desc *desc,
                                       void *in_buf, size_t in_off,
                                       void *out_buf, size_t out_off,
                                       uint64_t batch, bm_crypto_ntt_dir dir)
{
    if (ctx == NULL || cb_ptr == NULL ||
        (dir != BM_CRYPTO_NTT_FORWARD && dir != BM_CRYPTO_NTT_INVERSE)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_ntt_u32_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t elems = 0ull, bytes = 0ull;
    if (mul_u64_ovf(batch, (uint64_t)desc->n, &elems) ||
        mul_u64_ovf(elems, 4ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (!check_buf_range(ib, ctx->dev, in_off, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, out_off, (size_t)bytes, 4u) ||
        bufs_bad_partial(ib, in_off, (size_t)bytes, ob, out_off,
                         (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    BmCryptoScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    st = encode_ntt_u32_core(ctx, cb, sc, desc, ib, in_off, ob, out_off, batch,
                             dir);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

static bm_status encode_ntt_u32_pointmul_core(
    bm_gpu_crypto *ctx, id<MTLCommandBuffer> cb,
    const bm_crypto_ntt_u32_desc *desc, id<MTLBuffer> a_b, size_t a_off,
    id<MTLBuffer> b_b, size_t b_off, id<MTLBuffer> out_b, size_t out_off,
    uint64_t batch)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (batch == 0ull) {
        return BM_OK;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->ntt_u32_pointmul;
    if (!pso_supports_tg(pso, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t elems = batch * (uint64_t)desc->n;
    const uint64_t ntg = (elems + 255ull) >> 8;
    if (ntg > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    gpu_ntt_u32_p p = {batch, desc->n, desc->q, 0u, 0u, 0u, 0u};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_b offset:a_off atIndex:0];
    [enc setBuffer:b_b offset:b_off atIndex:1];
    [enc setBuffer:out_b offset:out_off atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_crypto_ntt_u32_pointmul_encode(
    bm_gpu_crypto *ctx, void *cb_ptr, const bm_crypto_ntt_u32_desc *desc,
    void *a_buf, size_t a_off, void *b_buf, size_t b_off, void *out_buf,
    size_t out_off, uint64_t batch)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_ntt_u32_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t elems = 0ull, bytes = 0ull;
    if (mul_u64_ovf(batch, (uint64_t)desc->n, &elems) ||
        mul_u64_ovf(elems, 4ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (!check_buf_range(ab, ctx->dev, a_off, (size_t)bytes, 4u) ||
        !check_buf_range(bb, ctx->dev, b_off, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, out_off, (size_t)bytes, 4u) ||
        bufs_bad_partial(ab, a_off, (size_t)bytes, ob, out_off,
                         (size_t)bytes) ||
        bufs_bad_partial(bb, b_off, (size_t)bytes, ob, out_off,
                         (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    return encode_ntt_u32_pointmul_core(ctx, cb, desc, ab, a_off, bb, b_off, ob,
                                        out_off, batch);
}

// ---------------------------------------------------------------------------
// Synchronous APIs: AES-256-CTR/GCM & ChaCha20-Poly1305 (AUTO/GPU/CPU/HETERO)
// ---------------------------------------------------------------------------

static inline bm_crypto_mode resolve_mode(bm_crypto_mode mode, int any_priv,
                                          size_t work_bytes,
                                          size_t gpu_thresh,
                                          size_t hetero_thresh)
{
    if (mode != BM_CRYPTO_AUTO) {
        return mode;
    }
    if (any_priv) {
        return BM_CRYPTO_GPU;
    }
    if (work_bytes >= hetero_thresh) {
        return BM_CRYPTO_HETERO;
    }
    if (work_bytes >= gpu_thresh) {
        return BM_CRYPTO_GPU;
    }
    return BM_CRYPTO_CPU;
}

bm_status bm_gpu_crypto_aes256_ctr(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_AES_BLOCK_BYTES], void *in_buf, void *out_buf,
    size_t n_bytes, const bm_crypto_params *params, bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL || key == NULL || iv == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    const int any_priv = is_private_buf(ib) || is_private_buf(ob);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if (n_bytes == 0u) {
        return BM_OK;
    }
    if (!check_buf_range(ib, ctx->dev, 0u, n_bytes, 1u) ||
        !check_buf_range(ob, ctx->dev, 0u, n_bytes, 1u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = (uint64_t)n_bytes;
        info->bytes_out = (uint64_t)n_bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff =
        resolve_mode(ctx->mode, any_priv, n_bytes, SIZE_MAX, SIZE_MAX);
    if (eff == BM_CRYPTO_CPU) {
        return bm_cpu_crypto_aes256_ctr(key, iv, ib.contents, ob.contents,
                                        n_bytes, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO && n_bytes >= 256u) {
        const uint64_t key_h = hash_u64(0xAE5C7811ull, (uint64_t)n_bytes);
        const double frac = hetero_choose_frac(ctx, CRYPTO_OP_AES_CTR, key_h,
                                               (double)n_bytes, 0.45);
        const uint64_t g_bytes = hetero_aligned_split_u64(n_bytes, 128ull, frac);
        if (g_bytes == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_aes256_ctr(key, iv, ib.contents, ob.contents,
                                            n_bytes, params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, CRYPTO_OP_AES_CTR, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_aes256_ctr_core(ctx, cb, key, iv, ib, 0u, ob, 0u,
                                    (size_t)g_bytes, 0, nil, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_crypto_aes256_ctr_slice(key, iv, (const uint8_t *)ib.contents,
                                       (uint8_t *)ob.contents, (size_t)g_bytes,
                                       n_bytes, threads);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, CRYPTO_OP_AES_CTR, key_h, (double)g_bytes,
                      (double)(n_bytes - g_bytes), t_commit, cb, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    // Pure GPU path (or HETERO below 256 B)
    if (eff == BM_CRYPTO_HETERO) {
        pthread_mutex_unlock(&ctx->lock);
        return bm_cpu_crypto_aes256_ctr(key, iv, ib.contents, ob.contents,
                                        n_bytes, params);
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_aes256_ctr_core(ctx, cb, key, iv, ib, 0u, ob, 0u, n_bytes, 0,
                                nil, 0u);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_crypto_aes256_gcm_enc(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], void *aad_buf, size_t aad_bytes,
    void *pt_buf, void *ct_buf, size_t n_bytes,
    uint8_t tag_out[BM_CRYPTO_GCM_TAG_BYTES], const bm_crypto_params *params,
    bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL || key == NULL || iv == NULL || tag_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if ((uint64_t)n_bytes > (((1ull << 32) - 2ull) * 16ull)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)aad_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pt_buf;
    id<MTLBuffer> ctb = (__bridge id<MTLBuffer>)ct_buf;
    const int any_priv =
        is_private_buf(ab) || is_private_buf(pb) || is_private_buf(ctb);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if ((aad_bytes > 0u && !check_buf_range(ab, ctx->dev, 0u, aad_bytes, 1u)) ||
        (n_bytes > 0u && (!check_buf_range(pb, ctx->dev, 0u, n_bytes, 1u) ||
                          !check_buf_range(ctb, ctx->dev, 0u, n_bytes, 1u)))) {
        return BM_ERR_ARG;
    }
    if (aad_bytes > 0u && n_bytes > 0u && ab == ctb) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = (uint64_t)(n_bytes + aad_bytes);
        info->bytes_out = (uint64_t)(n_bytes + BM_CRYPTO_GCM_TAG_BYTES);
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff =
        resolve_mode(ctx->mode, any_priv, n_bytes, SIZE_MAX, SIZE_MAX);
    if (eff == BM_CRYPTO_CPU || (eff == BM_CRYPTO_HETERO && n_bytes < 4096u)) {
        return bm_cpu_crypto_aes256_gcm_enc(
            key, iv, aad_bytes > 0u ? ab.contents : NULL, aad_bytes,
            n_bytes > 0u ? pb.contents : NULL,
            n_bytes > 0u ? ctb.contents : NULL, n_bytes, tag_out, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO) {
        const uint64_t key_h = hash_u64(0xAE56C101ull, (uint64_t)n_bytes);
        const double frac = hetero_choose_frac(ctx, CRYPTO_OP_AES_GCM, key_h,
                                               (double)n_bytes, 0.35);
        const uint64_t g_bytes =
            hetero_aligned_split_u64(n_bytes, 2048ull, frac);
        if (g_bytes == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_aes256_gcm_enc(
                key, iv, aad_bytes > 0u ? ab.contents : NULL, aad_bytes,
                pb.contents, ctb.contents, n_bytes, tag_out, params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, CRYPTO_OP_AES_GCM, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil ||
            !ensure_c_sh(ctx->sync_scratch, ctx->dev, CSC_SH_SMALL, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_aes256_gcm_core(
            ctx, cb, ctx->sync_scratch, key, iv, nil, 0u, 0u, pb, 0u, ctb, 0u,
            (size_t)g_bytes, nil, 0u, ctx->sync_scratch->_sh[CSC_SH_SMALL], 0u,
            nil, 0u, 0, 1);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        uint8_t cpu_g[16];
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_crypto_aes256_gcm_slice(key, iv, (const uint8_t *)pb.contents,
                                       (uint8_t *)ctb.contents, (size_t)g_bytes,
                                       n_bytes, 0, threads, cpu_g);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        // Combine GPU [0, g_bytes) GHASH with CPU [g_bytes, n_bytes) GHASH.
        uint8_t rk_bytes[240], zero16[16], h_bytes[16], h_pow[16], comb[16];
        memset(zero16, 0, sizeof zero16);
        bm_cpu_crypto_aes256_expand_key(key, rk_bytes);
        bm_cpu_crypto_aes256_enc_block(rk_bytes, zero16, h_bytes);
        const uint64_t cpu_blks = ((n_bytes - (size_t)g_bytes) + 15u) >> 4;
        bm_cpu_crypto_ghash_pow_bytes(h_bytes, cpu_blks, h_pow);
        bm_cpu_crypto_ghash_mul_bytes(
            (const uint8_t *)ctx->sync_scratch->_sh[CSC_SH_SMALL].contents,
            h_pow, comb);
        for (int i = 0; i < 16; i++) {
            comb[i] ^= cpu_g[i];
        }
        bm_cpu_crypto_aes256_gcm_finalize_tag(
            key, iv, aad_bytes > 0u ? (const uint8_t *)ab.contents : NULL,
            aad_bytes, comb, n_bytes, tag_out);
        hetero_record(ctx, CRYPTO_OP_AES_GCM, key_h, (double)g_bytes,
                      (double)(n_bytes - g_bytes), t_commit, cb, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    // Pure GPU path
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil ||
        !ensure_c_sh(ctx->sync_scratch, ctx->dev, CSC_SH_SMALL, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_aes256_gcm_core(
        ctx, cb, ctx->sync_scratch, key, iv, aad_bytes > 0u ? ab : nil, 0u,
        aad_bytes, n_bytes > 0u ? pb : nil, 0u, n_bytes > 0u ? ctb : nil, 0u,
        n_bytes, nil, 0u, ctx->sync_scratch->_sh[CSC_SH_SMALL], 0u, nil, 0u, 0,
        0);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    if (st == BM_OK) {
        memcpy(tag_out, ctx->sync_scratch->_sh[CSC_SH_SMALL].contents,
               BM_CRYPTO_GCM_TAG_BYTES);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_crypto_aes256_gcm_dec(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_AES256_KEY_BYTES],
    const uint8_t iv[BM_CRYPTO_GCM_IV_BYTES], void *aad_buf, size_t aad_bytes,
    void *ct_buf, void *pt_buf, size_t n_bytes,
    const uint8_t tag[BM_CRYPTO_GCM_TAG_BYTES], const bm_crypto_params *params,
    bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL || key == NULL || iv == NULL || tag == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if ((uint64_t)n_bytes > (((1ull << 32) - 2ull) * 16ull)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)aad_buf;
    id<MTLBuffer> ctb = (__bridge id<MTLBuffer>)ct_buf;
    id<MTLBuffer> ptb = (__bridge id<MTLBuffer>)pt_buf;
    const int any_priv =
        is_private_buf(ab) || is_private_buf(ctb) || is_private_buf(ptb);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if ((aad_bytes > 0u && !check_buf_range(ab, ctx->dev, 0u, aad_bytes, 1u)) ||
        (n_bytes > 0u && (!check_buf_range(ctb, ctx->dev, 0u, n_bytes, 1u) ||
                          !check_buf_range(ptb, ctx->dev, 0u, n_bytes, 1u)))) {
        return BM_ERR_ARG;
    }
    if (aad_bytes > 0u && n_bytes > 0u && ab == ptb) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = (uint64_t)(n_bytes + aad_bytes + 16u);
        info->bytes_out = (uint64_t)n_bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff =
        resolve_mode(ctx->mode, any_priv, n_bytes, SIZE_MAX, SIZE_MAX);
    if (eff == BM_CRYPTO_CPU || (eff == BM_CRYPTO_HETERO && n_bytes < 4096u)) {
        return bm_cpu_crypto_aes256_gcm_dec(
            key, iv, aad_bytes > 0u ? ab.contents : NULL, aad_bytes,
            n_bytes > 0u ? ctb.contents : NULL,
            n_bytes > 0u ? ptb.contents : NULL, n_bytes, tag, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO) {
        const uint64_t key_h = hash_u64(0xAE56C202ull, (uint64_t)n_bytes);
        const double frac = hetero_choose_frac(ctx, CRYPTO_OP_AES_GCM_DEC,
                                               key_h, (double)n_bytes, 0.35);
        const uint64_t g_bytes =
            hetero_aligned_split_u64(n_bytes, 2048ull, frac);
        if (g_bytes == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_aes256_gcm_dec(
                key, iv, aad_bytes > 0u ? ab.contents : NULL, aad_bytes,
                ctb.contents, ptb.contents, n_bytes, tag, params);
        }
        const int cal_w =
            want_hetero_cal_wait(ctx, CRYPTO_OP_AES_GCM_DEC, key_h);
        // Phase 1: Authenticate ciphertext without touching ptb!
        id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
        if (cb1 == nil ||
            !ensure_c_sh(ctx->sync_scratch, ctx->dev, CSC_SH_SMALL, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_aes256_gcm_core(
            ctx, cb1, ctx->sync_scratch, key, iv, nil, 0u, 0u, ctb, 0u, nil, 0u,
            (size_t)g_bytes, nil, 0u, ctx->sync_scratch->_sh[CSC_SH_SMALL], 0u,
            nil, 0u, 1, 1);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig1 = 0ull;
        if (cal_w || info != NULL) {
            [cb1 commit];
        } else {
            sig1 = ++ctx->signal;
            [cb1 encodeSignalEvent:ctx->event value:sig1];
            [cb1 commit];
        }
        uint8_t cpu_g[16];
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_crypto_aes256_gcm_slice(key, iv, (const uint8_t *)ctb.contents,
                                       NULL, (size_t)g_bytes, n_bytes, 1,
                                       threads, cpu_g);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb1 waitUntilCompleted];
            if (cb1.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb1.GPUStartTime, ge = cb1.GPUEndTime;
                info->gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig1) ? 1 : 0;
            st = wait_event_spin(ctx, sig1);
            if (st == BM_OK && cb1.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, CRYPTO_OP_AES_GCM_DEC, key_h, (double)g_bytes,
                      (double)(n_bytes - g_bytes), t_commit, cb1, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        uint8_t rk_bytes[240], zero16[16], h_bytes[16], h_pow[16], comb[16],
            expected[16];
        memset(zero16, 0, sizeof zero16);
        bm_cpu_crypto_aes256_expand_key(key, rk_bytes);
        bm_cpu_crypto_aes256_enc_block(rk_bytes, zero16, h_bytes);
        const uint64_t cpu_blks = ((n_bytes - (size_t)g_bytes) + 15u) >> 4;
        bm_cpu_crypto_ghash_pow_bytes(h_bytes, cpu_blks, h_pow);
        bm_cpu_crypto_ghash_mul_bytes(
            (const uint8_t *)ctx->sync_scratch->_sh[CSC_SH_SMALL].contents,
            h_pow, comb);
        for (int i = 0; i < 16; i++) {
            comb[i] ^= cpu_g[i];
        }
        bm_cpu_crypto_aes256_gcm_finalize_tag(
            key, iv, aad_bytes > 0u ? (const uint8_t *)ab.contents : NULL,
            aad_bytes, comb, n_bytes, expected);
        if (!bm_crypto_ct_equal(expected, tag, BM_CRYPTO_GCM_TAG_BYTES)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_ARG;
        }
        // Phase 2: Tag verified! Decrypt concurrently on GPU + CPU.
        id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
        if (cb2 == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        uint8_t ctr2_iv[16];
        memcpy(ctr2_iv, iv, 12u);
        ctr2_iv[12] = 0u; ctr2_iv[13] = 0u; ctr2_iv[14] = 0u; ctr2_iv[15] = 2u;
        st = encode_aes256_ctr_core(ctx, cb2, key, ctr2_iv, ctb, 0u, ptb, 0u,
                                    (size_t)g_bytes, 1, nil, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        uint64_t sig2 = 0ull;
        if (info != NULL) {
            [cb2 commit];
        } else {
            sig2 = ++ctx->signal;
            [cb2 encodeSignalEvent:ctx->event value:sig2];
            [cb2 commit];
        }
        bm_cpu_crypto_aes256_gcm_slice(key, iv, (const uint8_t *)ctb.contents,
                                       (uint8_t *)ptb.contents, (size_t)g_bytes,
                                       n_bytes, 2, threads, NULL);
        if (info != NULL) {
            [cb2 waitUntilCompleted];
            if (cb2.status != MTLCommandBufferStatusCompleted) {
                st = BM_ERR_GPU;
            } else {
                const CFTimeInterval gs = cb2.GPUStartTime, ge = cb2.GPUEndTime;
                info->gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            st = wait_event_spin(ctx, sig2);
            if (st == BM_OK && cb2.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    // Pure GPU decrypt (gated on valid flag so forged tag never touches ptb!)
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil ||
        !ensure_c_sh(ctx->sync_scratch, ctx->dev, CSC_SH_SMALL, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    uint8_t *sh = (uint8_t *)ctx->sync_scratch->_sh[CSC_SH_SMALL].contents;
    memcpy(sh, tag, BM_CRYPTO_GCM_TAG_BYTES);
    memset(sh + 32u, 0, 4u);
    st = encode_aes256_gcm_core(
        ctx, cb, ctx->sync_scratch, key, iv, aad_bytes > 0u ? ab : nil, 0u,
        aad_bytes, n_bytes > 0u ? ctb : nil, 0u, n_bytes > 0u ? ptb : nil, 0u,
        n_bytes, ctx->sync_scratch->_sh[CSC_SH_SMALL], 0u, nil, 0u,
        ctx->sync_scratch->_sh[CSC_SH_SMALL], 32u, 1, 0);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    if (st == BM_OK) {
        uint32_t valid = 0u;
        memcpy(&valid, sh + 32u, 4u);
        if (valid == 0u) {
            st = BM_ERR_ARG;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_crypto_chacha20(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], uint32_t counter,
    void *in_buf, void *out_buf, size_t n_bytes, const bm_crypto_params *params,
    bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL || key == NULL || nonce == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    const int any_priv = is_private_buf(ib) || is_private_buf(ob);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if (n_bytes == 0u) {
        return BM_OK;
    }
    if (!check_buf_range(ib, ctx->dev, 0u, n_bytes, 1u) ||
        !check_buf_range(ob, ctx->dev, 0u, n_bytes, 1u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = (uint64_t)n_bytes;
        info->bytes_out = (uint64_t)n_bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff = resolve_mode(
        ctx->mode, any_priv, n_bytes, (size_t)256u << 10, (size_t)2u << 20);
    if (eff == BM_CRYPTO_CPU || (eff == BM_CRYPTO_HETERO && n_bytes < 256u)) {
        return bm_cpu_crypto_chacha20(key, nonce, counter, ib.contents,
                                      ob.contents, n_bytes, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO) {
        const uint64_t key_h = hash_u64(0xCC200001ull, (uint64_t)n_bytes);
        const double frac = hetero_choose_frac(ctx, CRYPTO_OP_CHACHA, key_h,
                                               (double)n_bytes, 0.80);
        const uint64_t g_bytes =
            hetero_aligned_split_u64(n_bytes, 128ull, frac);
        if (g_bytes == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_chacha20(key, nonce, counter, ib.contents,
                                          ob.contents, n_bytes, params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, CRYPTO_OP_CHACHA, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_chacha20_core(ctx, cb, key, nonce, counter, ib, 0u, ob, 0u,
                                  (size_t)g_bytes, nil, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_crypto_chacha20_slice(key, nonce, counter,
                                     (const uint8_t *)ib.contents,
                                     (uint8_t *)ob.contents, (size_t)g_bytes,
                                     n_bytes, threads);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, CRYPTO_OP_CHACHA, key_h, (double)g_bytes,
                      (double)(n_bytes - g_bytes), t_commit, cb, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_chacha20_core(ctx, cb, key, nonce, counter, ib, 0u, ob, 0u,
                              n_bytes, nil, 0u);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_crypto_chacha20_poly1305_enc(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], void *aad_buf,
    size_t aad_bytes, void *pt_buf, void *ct_buf, size_t n_bytes,
    uint8_t tag_out[BM_CRYPTO_POLY1305_TAG_BYTES],
    const bm_crypto_params *params, bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL || key == NULL || nonce == NULL || tag_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)aad_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pt_buf;
    id<MTLBuffer> ctb = (__bridge id<MTLBuffer>)ct_buf;
    const int any_priv =
        is_private_buf(ab) || is_private_buf(pb) || is_private_buf(ctb);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if ((aad_bytes > 0u && !check_buf_range(ab, ctx->dev, 0u, aad_bytes, 1u)) ||
        (n_bytes > 0u && (!check_buf_range(pb, ctx->dev, 0u, n_bytes, 1u) ||
                          !check_buf_range(ctb, ctx->dev, 0u, n_bytes, 1u)))) {
        return BM_ERR_ARG;
    }
    if (aad_bytes > 0u && n_bytes > 0u && ab == ctb) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = (uint64_t)(n_bytes + aad_bytes);
        info->bytes_out = (uint64_t)(n_bytes + BM_CRYPTO_POLY1305_TAG_BYTES);
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff = resolve_mode(
        ctx->mode, any_priv, n_bytes, (size_t)512u << 10, (size_t)2u << 20);
    if (eff == BM_CRYPTO_CPU || (eff == BM_CRYPTO_HETERO && n_bytes < 16384u)) {
        return bm_cpu_crypto_chacha20_poly1305_enc(
            key, nonce, aad_bytes > 0u ? ab.contents : NULL, aad_bytes,
            n_bytes > 0u ? pb.contents : NULL,
            n_bytes > 0u ? ctb.contents : NULL, n_bytes, tag_out, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO) {
        const uint64_t key_h = hash_u64(0xCC901305ull, (uint64_t)n_bytes);
        const double frac = hetero_choose_frac(ctx, CRYPTO_OP_CHACHA_POLY,
                                               key_h, (double)n_bytes, 0.80);
        const uint64_t g_bytes =
            hetero_aligned_split_u64(n_bytes, 8192ull, frac);
        if (g_bytes == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_chacha20_poly1305_enc(
                key, nonce, aad_bytes > 0u ? ab.contents : NULL, aad_bytes,
                pb.contents, ctb.contents, n_bytes, tag_out, params);
        }
        const int cal_w =
            want_hetero_cal_wait(ctx, CRYPTO_OP_CHACHA_POLY, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil ||
            !ensure_c_sh(ctx->sync_scratch, ctx->dev, CSC_SH_SMALL, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_chacha_poly_core(
            ctx, cb, ctx->sync_scratch, key, nonce, nil, 0u, 0u, pb, 0u, ctb,
            0u, (size_t)g_bytes, nil, 0u, ctx->sync_scratch->_sh[CSC_SH_SMALL],
            0u, nil, 0u, 0, 1);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        uint64_t cpu_p44[3];
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_crypto_chacha20_poly1305_slice(
            key, nonce, (const uint8_t *)pb.contents, (uint8_t *)ctb.contents,
            (size_t)g_bytes, n_bytes, 0, threads, cpu_p44);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        uint64_t gpu_p44[3], comb_p44[3];
        p26_to_p44((const uint32_t *)ctx->sync_scratch->_sh[CSC_SH_SMALL].contents,
                   gpu_p44);
        const uint64_t cpu_blks = ((n_bytes - (size_t)g_bytes) + 15u) >> 4;
        bm_cpu_crypto_poly1305_combine(key, nonce, gpu_p44, cpu_p44, cpu_blks,
                                       comb_p44);
        bm_cpu_crypto_poly1305_finalize_tag(
            key, nonce, aad_bytes > 0u ? (const uint8_t *)ab.contents : NULL,
            aad_bytes, comb_p44, n_bytes, tag_out);
        hetero_record(ctx, CRYPTO_OP_CHACHA_POLY, key_h, (double)g_bytes,
                      (double)(n_bytes - g_bytes), t_commit, cb, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil ||
        !ensure_c_sh(ctx->sync_scratch, ctx->dev, CSC_SH_SMALL, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_chacha_poly_core(
        ctx, cb, ctx->sync_scratch, key, nonce, aad_bytes > 0u ? ab : nil, 0u,
        aad_bytes, n_bytes > 0u ? pb : nil, 0u, n_bytes > 0u ? ctb : nil, 0u,
        n_bytes, nil, 0u, ctx->sync_scratch->_sh[CSC_SH_SMALL], 0u, nil, 0u, 0,
        0);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    if (st == BM_OK) {
        memcpy(tag_out, ctx->sync_scratch->_sh[CSC_SH_SMALL].contents,
               BM_CRYPTO_POLY1305_TAG_BYTES);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_crypto_chacha20_poly1305_dec(
    bm_gpu_crypto *ctx, const uint8_t key[BM_CRYPTO_CHACHA20_KEY_BYTES],
    const uint8_t nonce[BM_CRYPTO_CHACHA20_NONCE_BYTES], void *aad_buf,
    size_t aad_bytes, void *ct_buf, void *pt_buf, size_t n_bytes,
    const uint8_t tag[BM_CRYPTO_POLY1305_TAG_BYTES],
    const bm_crypto_params *params, bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL || key == NULL || nonce == NULL || tag == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)aad_buf;
    id<MTLBuffer> ctb = (__bridge id<MTLBuffer>)ct_buf;
    id<MTLBuffer> ptb = (__bridge id<MTLBuffer>)pt_buf;
    const int any_priv =
        is_private_buf(ab) || is_private_buf(ctb) || is_private_buf(ptb);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if ((aad_bytes > 0u && !check_buf_range(ab, ctx->dev, 0u, aad_bytes, 1u)) ||
        (n_bytes > 0u && (!check_buf_range(ctb, ctx->dev, 0u, n_bytes, 1u) ||
                          !check_buf_range(ptb, ctx->dev, 0u, n_bytes, 1u)))) {
        return BM_ERR_ARG;
    }
    if (aad_bytes > 0u && n_bytes > 0u && ab == ptb) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = (uint64_t)(n_bytes + aad_bytes + 16u);
        info->bytes_out = (uint64_t)n_bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff = resolve_mode(
        ctx->mode, any_priv, n_bytes, (size_t)512u << 10, (size_t)2u << 20);
    if (eff == BM_CRYPTO_CPU || (eff == BM_CRYPTO_HETERO && n_bytes < 16384u)) {
        return bm_cpu_crypto_chacha20_poly1305_dec(
            key, nonce, aad_bytes > 0u ? ab.contents : NULL, aad_bytes,
            n_bytes > 0u ? ctb.contents : NULL,
            n_bytes > 0u ? ptb.contents : NULL, n_bytes, tag, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO) {
        const uint64_t key_h = hash_u64(0xCC902305ull, (uint64_t)n_bytes);
        const double frac = hetero_choose_frac(ctx, CRYPTO_OP_CHACHA_POLY_DEC,
                                               key_h, (double)n_bytes, 0.80);
        const uint64_t g_bytes =
            hetero_aligned_split_u64(n_bytes, 8192ull, frac);
        if (g_bytes == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_chacha20_poly1305_dec(
                key, nonce, aad_bytes > 0u ? ab.contents : NULL, aad_bytes,
                ctb.contents, ptb.contents, n_bytes, tag, params);
        }
        const int cal_w =
            want_hetero_cal_wait(ctx, CRYPTO_OP_CHACHA_POLY_DEC, key_h);
        // Phase 1: Authenticate ciphertext without touching ptb!
        id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
        if (cb1 == nil ||
            !ensure_c_sh(ctx->sync_scratch, ctx->dev, CSC_SH_SMALL, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_chacha_poly_core(
            ctx, cb1, ctx->sync_scratch, key, nonce, nil, 0u, 0u, ctb, 0u, nil,
            0u, (size_t)g_bytes, nil, 0u, ctx->sync_scratch->_sh[CSC_SH_SMALL],
            0u, nil, 0u, 1, 1);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig1 = 0ull;
        if (cal_w || info != NULL) {
            [cb1 commit];
        } else {
            sig1 = ++ctx->signal;
            [cb1 encodeSignalEvent:ctx->event value:sig1];
            [cb1 commit];
        }
        uint64_t cpu_p44[3];
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_crypto_chacha20_poly1305_slice(
            key, nonce, (const uint8_t *)ctb.contents, NULL, (size_t)g_bytes,
            n_bytes, 1, threads, cpu_p44);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb1 waitUntilCompleted];
            if (cb1.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb1.GPUStartTime, ge = cb1.GPUEndTime;
                info->gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig1) ? 1 : 0;
            st = wait_event_spin(ctx, sig1);
            if (st == BM_OK && cb1.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, CRYPTO_OP_CHACHA_POLY_DEC, key_h, (double)g_bytes,
                      (double)(n_bytes - g_bytes), t_commit, cb1, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        uint64_t gpu_p44[3], comb_p44[3];
        uint8_t expected[16];
        p26_to_p44((const uint32_t *)ctx->sync_scratch->_sh[CSC_SH_SMALL].contents,
                   gpu_p44);
        const uint64_t cpu_blks = ((n_bytes - (size_t)g_bytes) + 15u) >> 4;
        bm_cpu_crypto_poly1305_combine(key, nonce, gpu_p44, cpu_p44, cpu_blks,
                                       comb_p44);
        bm_cpu_crypto_poly1305_finalize_tag(
            key, nonce, aad_bytes > 0u ? (const uint8_t *)ab.contents : NULL,
            aad_bytes, comb_p44, n_bytes, expected);
        if (!bm_crypto_ct_equal(expected, tag, BM_CRYPTO_POLY1305_TAG_BYTES)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_ARG;
        }
        // Phase 2: Tag valid! Decrypt concurrently on GPU + CPU.
        id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
        if (cb2 == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_chacha20_core(ctx, cb2, key, nonce, 1u, ctb, 0u, ptb, 0u,
                                  (size_t)g_bytes, nil, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        uint64_t sig2 = 0ull;
        if (info != NULL) {
            [cb2 commit];
        } else {
            sig2 = ++ctx->signal;
            [cb2 encodeSignalEvent:ctx->event value:sig2];
            [cb2 commit];
        }
        bm_cpu_crypto_chacha20_poly1305_slice(
            key, nonce, (const uint8_t *)ctb.contents, (uint8_t *)ptb.contents,
            (size_t)g_bytes, n_bytes, 2, threads, NULL);
        if (info != NULL) {
            [cb2 waitUntilCompleted];
            if (cb2.status != MTLCommandBufferStatusCompleted) {
                st = BM_ERR_GPU;
            } else {
                const CFTimeInterval gs = cb2.GPUStartTime, ge = cb2.GPUEndTime;
                info->gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            st = wait_event_spin(ctx, sig2);
            if (st == BM_OK && cb2.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    // Pure GPU decrypt (gated on valid flag!)
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil ||
        !ensure_c_sh(ctx->sync_scratch, ctx->dev, CSC_SH_SMALL, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    uint8_t *sh = (uint8_t *)ctx->sync_scratch->_sh[CSC_SH_SMALL].contents;
    memcpy(sh, tag, BM_CRYPTO_POLY1305_TAG_BYTES);
    memset(sh + 32u, 0, 4u);
    st = encode_chacha_poly_core(
        ctx, cb, ctx->sync_scratch, key, nonce, aad_bytes > 0u ? ab : nil, 0u,
        aad_bytes, n_bytes > 0u ? ctb : nil, 0u, n_bytes > 0u ? ptb : nil, 0u,
        n_bytes, ctx->sync_scratch->_sh[CSC_SH_SMALL], 0u, nil, 0u,
        ctx->sync_scratch->_sh[CSC_SH_SMALL], 32u, 1, 0);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    if (st == BM_OK) {
        uint32_t valid = 0u;
        memcpy(&valid, sh + 32u, 4u);
        if (valid == 0u) {
            st = BM_ERR_ARG;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

// ---------------------------------------------------------------------------
// Synchronous APIs: SHA-256 Batch, Merkle Tree, ML-KEM Kyber & 32-Bit NTT
// ---------------------------------------------------------------------------

bm_status bm_gpu_crypto_sha256_batch(bm_gpu_crypto *ctx, void *msgs_buf,
                                     uint64_t batch, size_t msg_bytes,
                                     void *digests_out_buf,
                                     const bm_crypto_params *params,
                                     bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)msgs_buf;
    id<MTLBuffer> db = (__bridge id<MTLBuffer>)digests_out_buf;
    const int any_priv = is_private_buf(mb) || is_private_buf(db);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t in_bytes = 0ull, out_bytes = 0ull;
    if (mul_u64_ovf(batch, (uint64_t)msg_bytes, &in_bytes) ||
        mul_u64_ovf(batch, 32ull, &out_bytes)) {
        return BM_ERR_RANGE;
    }
    if ((in_bytes > 0ull &&
         !check_buf_range(mb, ctx->dev, 0u, (size_t)in_bytes, 1u)) ||
        !check_buf_range(db, ctx->dev, 0u, (size_t)out_bytes, 1u) ||
        (in_bytes > 0ull && mb == db)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = in_bytes;
        info->bytes_out = out_bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff = resolve_mode(
        ctx->mode, any_priv, (size_t)(in_bytes + out_bytes),
        (size_t)256u << 10, (size_t)4u << 20);
    const uint64_t step = cacheline_step_u64(32ull); // 4 messages = 128 B
    if (eff == BM_CRYPTO_CPU ||
        (eff == BM_CRYPTO_HETERO && batch < 2ull * step)) {
        return bm_cpu_crypto_sha256_batch(
            in_bytes > 0ull ? mb.contents : NULL, batch, msg_bytes,
            (uint8_t *)db.contents, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO) {
        const uint64_t key_h =
            hash_u64(hash_u64(0x5A256001ull, batch), (uint64_t)msg_bytes);
        const double frac = hetero_choose_frac(ctx, CRYPTO_OP_SHA_BATCH, key_h,
                                               (double)batch, 0.72);
        const uint64_t g_batch = hetero_aligned_split_u64(batch, step, frac);
        if (g_batch == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_sha256_batch(
                in_bytes > 0ull ? mb.contents : NULL, batch, msg_bytes,
                (uint8_t *)db.contents, params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, CRYPTO_OP_SHA_BATCH, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_sha256_batch_core(ctx, cb, in_bytes > 0ull ? mb : nil, 0u,
                                      g_batch, msg_bytes, db, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_crypto_sha256_batch_slice(
            in_bytes > 0ull ? (const uint8_t *)mb.contents : NULL,
            (uint8_t *)db.contents, g_batch, batch, msg_bytes, threads);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, CRYPTO_OP_SHA_BATCH, key_h, (double)g_batch,
                      (double)(batch - g_batch), t_commit, cb, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_sha256_batch_core(ctx, cb, in_bytes > 0ull ? mb : nil, 0u,
                                  batch, msg_bytes, db, 0u);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_crypto_merkle_sha256(
    bm_gpu_crypto *ctx, void *leaves_buf, uint64_t n_leaves, size_t leaf_bytes,
    uint8_t root_out[BM_CRYPTO_SHA256_DIGEST_BYTES], void *nodes_out_buf,
    const bm_crypto_params *params, bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL || root_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    const uint64_t n_nodes = bm_crypto_merkle_node_count(n_leaves);
    if (n_nodes == 0ull) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> lb = (__bridge id<MTLBuffer>)leaves_buf;
    id<MTLBuffer> nb = (__bridge id<MTLBuffer>)nodes_out_buf;
    const int any_priv = is_private_buf(lb) || is_private_buf(nb);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    uint64_t in_bytes = 0ull, node_bytes = 0ull;
    if (mul_u64_ovf(n_leaves, (uint64_t)leaf_bytes, &in_bytes) ||
        mul_u64_ovf(n_nodes, 32ull, &node_bytes)) {
        return BM_ERR_RANGE;
    }
    if ((in_bytes > 0ull &&
         !check_buf_range(lb, ctx->dev, 0u, (size_t)in_bytes, 1u)) ||
        (nb != nil &&
         !check_buf_range(nb, ctx->dev, 0u, (size_t)node_bytes, 1u)) ||
        (in_bytes > 0ull && nb != nil && lb == nb)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = in_bytes;
        info->bytes_out = (nb != nil ? node_bytes : 32ull);
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff = resolve_mode(
        ctx->mode, any_priv, (size_t)in_bytes, (size_t)512u << 10,
        (size_t)4u << 20);
    // For HETERO, split at 128-leaf subtrees aligned to 4 subtrees (128B
    // cache-line disjoint in sub_roots). When nodes_out != NULL, reserve a
    // 4-subtree (>= 128B at every heap level) guard gap filled after GPU join.
    const uint64_t min_hetero_leaves = (nb != nil) ? 2048ull : 1024ull;
    if (eff == BM_CRYPTO_CPU ||
        (eff == BM_CRYPTO_HETERO && n_leaves < min_hetero_leaves)) {
        return bm_cpu_crypto_merkle_sha256(
            in_bytes > 0ull ? lb.contents : NULL, n_leaves, leaf_bytes,
            root_out, nb != nil ? (uint8_t *)nb.contents : NULL, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO) {
        const int fast_64_only =
            (leaf_bytes > 128u && leaf_bytes <= 256u && (leaf_bytes & 3u) == 0u);
        const uint64_t sub_sz = fast_64_only ? 64ull : 128ull;
        const uint64_t n_sub = n_leaves / sub_sz;
        const uint64_t sub_align = cacheline_step_u64(32ull); // 4
        const uint64_t key_h =
            hash_u64(hash_u64(0x3E8C1E01ull, n_leaves),
                     ((uint64_t)leaf_bytes << 1) | (nb != nil ? 1ull : 0ull));
        const double frac = hetero_choose_frac(ctx, CRYPTO_OP_MERKLE, key_h,
                                               (double)n_sub, 0.72);
        const uint64_t g_sub = hetero_aligned_split_u64(n_sub, sub_align, frac);
        if (g_sub == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_merkle_sha256(
                in_bytes > 0ull ? lb.contents : NULL, n_leaves, leaf_bytes,
                root_out, nb != nil ? (uint8_t *)nb.contents : NULL, params);
        }
        const uint64_t gap_end =
            (nb != nil) ? ((g_sub + 4ull <= n_sub) ? (g_sub + 4ull) : n_sub)
                        : g_sub;
        if (!ensure_c_sh(ctx->sync_scratch, ctx->dev, CSC_SH_TAB1,
                         (size_t)(n_sub * 32ull))) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        const int cal_w = want_hetero_cal_wait(ctx, CRYPTO_OP_MERKLE, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_merkle_core(
            ctx, cb, ctx->sync_scratch, in_bytes > 0ull ? lb : nil, 0u,
            n_leaves, g_sub * sub_sz, leaf_bytes, nil, 0u, nb, 0u,
            ctx->sync_scratch->_sh[CSC_SH_TAB1], 0u, 1);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        uint8_t *sub_roots =
            (uint8_t *)ctx->sync_scratch->_sh[CSC_SH_TAB1].contents;
        const uint64_t c0 = bm_cpu_now_ns();
        if (gap_end < n_sub) {
            bm_cpu_crypto_merkle_subtrees_slice(
                in_bytes > 0ull ? (const uint8_t *)lb.contents : NULL, n_leaves,
                leaf_bytes, sub_sz, gap_end, n_sub,
                nb == nil ? sub_roots : NULL,
                nb != nil ? (uint8_t *)nb.contents : NULL, threads);
        }
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        if (nb != nil && gap_end > g_sub) {
            bm_cpu_crypto_merkle_subtrees_slice(
                in_bytes > 0ull ? (const uint8_t *)lb.contents : NULL, n_leaves,
                leaf_bytes, sub_sz, g_sub, gap_end, NULL,
                (uint8_t *)nb.contents, threads);
        }
        if (nb != nil) {
            bm_cpu_crypto_merkle_reduce_top((uint8_t *)nb.contents, n_sub,
                                            root_out, 1, threads);
        } else {
            bm_cpu_crypto_merkle_reduce_top(sub_roots, n_sub, root_out, 0,
                                            threads);
        }
        if (gap_end < n_sub) {
            hetero_record(ctx, CRYPTO_OP_MERKLE, key_h, (double)g_sub,
                          (double)(n_sub - gap_end), t_commit, cb, c_dur,
                          g_wall, cal_w || (info != NULL), gpu_early);
        }
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    // Pure GPU path
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil ||
        !ensure_c_sh(ctx->sync_scratch, ctx->dev, CSC_SH_SMALL, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_merkle_core(ctx, cb, ctx->sync_scratch,
                            in_bytes > 0ull ? lb : nil, 0u, n_leaves, n_leaves,
                            leaf_bytes, ctx->sync_scratch->_sh[CSC_SH_SMALL],
                            0u, nb, 0u, nil, 0u, 0);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    if (st == BM_OK) {
        memcpy(root_out, ctx->sync_scratch->_sh[CSC_SH_SMALL].contents,
               BM_CRYPTO_SHA256_DIGEST_BYTES);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_crypto_ntt_kyber(bm_gpu_crypto *ctx, void *in_buf,
                                  void *out_buf, uint64_t batch,
                                  bm_crypto_ntt_dir dir,
                                  const bm_crypto_params *params,
                                  bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL ||
        (dir != BM_CRYPTO_NTT_FORWARD && dir != BM_CRYPTO_NTT_INVERSE)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    const int any_priv = is_private_buf(ib) || is_private_buf(ob);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(batch, 512ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(ib, ctx->dev, 0u, (size_t)bytes, 2u) ||
        !check_buf_range(ob, ctx->dev, 0u, (size_t)bytes, 2u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = bytes;
        info->bytes_out = bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff = resolve_mode(
        ctx->mode, any_priv, (size_t)bytes, (size_t)256u << 10,
        (size_t)2u << 20);
    const uint64_t step = cacheline_step_u64(512ull); // 1 poly = 512 B
    if (eff == BM_CRYPTO_CPU ||
        (eff == BM_CRYPTO_HETERO && batch < 2ull * step)) {
        return bm_cpu_crypto_ntt_kyber((const int16_t *)ib.contents,
                                       (int16_t *)ob.contents, batch, dir,
                                       params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO) {
        const int kop = (dir == BM_CRYPTO_NTT_INVERSE) ? CRYPTO_OP_KYBER_INV
                                                       : CRYPTO_OP_KYBER_FWD;
        const uint64_t key_h =
            hash_u64(hash_u64(0xC7BE8001ull, batch), (uint64_t)dir);
        const double frac = hetero_choose_frac(ctx, kop, key_h,
                                               (double)batch, 0.70);
        const uint64_t g_batch = hetero_aligned_split_u64(batch, step, frac);
        if (g_batch == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_ntt_kyber((const int16_t *)ib.contents,
                                           (int16_t *)ob.contents, batch, dir,
                                           params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, kop, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_ntt_kyber_core(ctx, cb, ib, 0u, ob, 0u, g_batch, dir);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_crypto_ntt_kyber_slice((const int16_t *)ib.contents,
                                      (int16_t *)ob.contents, g_batch, batch,
                                      dir, threads);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, kop, key_h, (double)g_batch,
                      (double)(batch - g_batch), t_commit, cb, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_ntt_kyber_core(ctx, cb, ib, 0u, ob, 0u, batch, dir);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_crypto_ntt_kyber_basemul(bm_gpu_crypto *ctx, void *a_buf,
                                          void *b_buf, void *out_buf,
                                          uint64_t batch,
                                          const bm_crypto_params *params,
                                          bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    const int any_priv =
        is_private_buf(ab) || is_private_buf(bb) || is_private_buf(ob);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(batch, 512ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(ab, ctx->dev, 0u, (size_t)bytes, 2u) ||
        !check_buf_range(bb, ctx->dev, 0u, (size_t)bytes, 2u) ||
        !check_buf_range(ob, ctx->dev, 0u, (size_t)bytes, 2u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = bytes * 2ull;
        info->bytes_out = bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff = resolve_mode(
        ctx->mode, any_priv, (size_t)bytes, (size_t)256u << 10,
        (size_t)2u << 20);
    const uint64_t step = cacheline_step_u64(512ull);
    if (eff == BM_CRYPTO_CPU ||
        (eff == BM_CRYPTO_HETERO && batch < 2ull * step)) {
        return bm_cpu_crypto_ntt_kyber_basemul((const int16_t *)ab.contents,
                                               (const int16_t *)bb.contents,
                                               (int16_t *)ob.contents, batch,
                                               params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO) {
        const uint64_t key_h = hash_u64(0xC7BE8B02ull, batch);
        const double frac = hetero_choose_frac(ctx, CRYPTO_OP_KYBER_BM, key_h,
                                               (double)batch, 0.70);
        const uint64_t g_batch = hetero_aligned_split_u64(batch, step, frac);
        if (g_batch == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_ntt_kyber_basemul((const int16_t *)ab.contents,
                                                   (const int16_t *)bb.contents,
                                                   (int16_t *)ob.contents,
                                                   batch, params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, CRYPTO_OP_KYBER_BM, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_ntt_kyber_basemul_core(ctx, cb, ab, 0u, bb, 0u, ob, 0u,
                                           g_batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_crypto_ntt_kyber_basemul_slice(
            (const int16_t *)ab.contents, (const int16_t *)bb.contents,
            (int16_t *)ob.contents, g_batch, batch, threads);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, CRYPTO_OP_KYBER_BM, key_h, (double)g_batch,
                      (double)(batch - g_batch), t_commit, cb, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_ntt_kyber_basemul_core(ctx, cb, ab, 0u, bb, 0u, ob, 0u, batch);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_crypto_ntt_u32(bm_gpu_crypto *ctx,
                                const bm_crypto_ntt_u32_desc *desc,
                                void *in_buf, void *out_buf, uint64_t batch,
                                bm_crypto_ntt_dir dir,
                                const bm_crypto_params *params,
                                bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL ||
        (dir != BM_CRYPTO_NTT_FORWARD && dir != BM_CRYPTO_NTT_INVERSE)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_crypto_ntt_u32_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    const int any_priv = is_private_buf(ib) || is_private_buf(ob);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t elems = 0ull, bytes = 0ull;
    if (mul_u64_ovf(batch, (uint64_t)desc->n, &elems) ||
        mul_u64_ovf(elems, 4ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(ib, ctx->dev, 0u, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, 0u, (size_t)bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = bytes;
        info->bytes_out = bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff = resolve_mode(
        ctx->mode, any_priv, (size_t)bytes, (size_t)256u << 10,
        (size_t)2u << 20);
    const uint64_t step = cacheline_step_u64((uint64_t)desc->n * 4ull); // 1
    if (eff == BM_CRYPTO_CPU ||
        (eff == BM_CRYPTO_HETERO && batch < 2ull * step)) {
        return bm_cpu_crypto_ntt_u32(desc, (const uint32_t *)ib.contents,
                                     (uint32_t *)ob.contents, batch, dir,
                                     params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO) {
        const int uop = (dir == BM_CRYPTO_NTT_INVERSE) ? CRYPTO_OP_NTT_U32_INV
                                                       : CRYPTO_OP_NTT_U32_FWD;
        const uint64_t key_h = hash_u64(
            hash_u64(hash_u64(0x97732001ull, batch), (uint64_t)desc->n),
            ((uint64_t)desc->q << 1) | (uint64_t)dir);
        const double frac = hetero_choose_frac(ctx, uop, key_h,
                                               (double)batch, 0.72);
        const uint64_t g_batch = hetero_aligned_split_u64(batch, step, frac);
        if (g_batch == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_ntt_u32(desc, (const uint32_t *)ib.contents,
                                         (uint32_t *)ob.contents, batch, dir,
                                         params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, uop, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_ntt_u32_core(ctx, cb, ctx->sync_scratch, desc, ib, 0u, ob,
                                 0u, g_batch, dir);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_crypto_ntt_u32_slice(
            desc, (const uint32_t *)ib.contents, (uint32_t *)ob.contents,
            g_batch, batch, dir, threads);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        if (cst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return cst;
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, uop, key_h, (double)g_batch,
                      (double)(batch - g_batch), t_commit, cb, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_ntt_u32_core(ctx, cb, ctx->sync_scratch, desc, ib, 0u, ob, 0u,
                             batch, dir);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_crypto_ntt_u32_pointmul(bm_gpu_crypto *ctx,
                                         const bm_crypto_ntt_u32_desc *desc,
                                         void *a_buf, void *b_buf,
                                         void *out_buf, uint64_t batch,
                                         const bm_crypto_params *params,
                                         bm_crypto_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_crypto_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_crypto_ntt_u32_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    const int any_priv =
        is_private_buf(ab) || is_private_buf(bb) || is_private_buf(ob);
    if ((ctx->mode == BM_CRYPTO_CPU || ctx->mode == BM_CRYPTO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t elems = 0ull, bytes = 0ull;
    if (mul_u64_ovf(batch, (uint64_t)desc->n, &elems) ||
        mul_u64_ovf(elems, 4ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(ab, ctx->dev, 0u, (size_t)bytes, 4u) ||
        !check_buf_range(bb, ctx->dev, 0u, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, 0u, (size_t)bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = bytes * 2ull;
        info->bytes_out = bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_crypto_mode eff = resolve_mode(
        ctx->mode, any_priv, (size_t)bytes, (size_t)256u << 10,
        (size_t)2u << 20);
    const uint64_t step = cacheline_step_u64((uint64_t)desc->n * 4ull);
    if (eff == BM_CRYPTO_CPU ||
        (eff == BM_CRYPTO_HETERO && batch < 2ull * step)) {
        return bm_cpu_crypto_ntt_u32_pointmul(
            desc, (const uint32_t *)ab.contents, (const uint32_t *)bb.contents,
            (uint32_t *)ob.contents, batch, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CRYPTO_HETERO) {
        const uint64_t key_h =
            hash_u64(hash_u64(0x97732B02ull, batch), (uint64_t)desc->n);
        const double frac = hetero_choose_frac(ctx, CRYPTO_OP_NTT_PM, key_h,
                                               (double)batch, 0.72);
        const uint64_t g_batch = hetero_aligned_split_u64(batch, step, frac);
        if (g_batch == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_crypto_ntt_u32_pointmul(
                desc, (const uint32_t *)ab.contents,
                (const uint32_t *)bb.contents, (uint32_t *)ob.contents, batch,
                params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, CRYPTO_OP_NTT_PM, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_ntt_u32_pointmul_core(ctx, cb, desc, ab, 0u, bb, 0u, ob, 0u,
                                          g_batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_crypto_ntt_u32_pointmul_slice(
            desc, (const uint32_t *)ab.contents, (const uint32_t *)bb.contents,
            (uint32_t *)ob.contents, g_batch, batch, threads);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, CRYPTO_OP_NTT_PM, key_h, (double)g_batch,
                      (double)(batch - g_batch), t_commit, cb, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_ntt_u32_pointmul_core(ctx, cb, desc, ab, 0u, bb, 0u, ob, 0u,
                                      batch);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}
