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

#include <baremetal/codec.h>
#include <baremetal/timing.h>

// Hidden CPU slice entry points defined in src/cpu_codec.c.
__attribute__((visibility("hidden"))) uint32_t
bm_cpu_codec_crc32c_slice(const uint8_t *data, size_t n_bytes,
                          uint32_t init_crc, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_codec_blake3_reduce_cvs(uint32_t *cvs, uint64_t n_cvs,
                               uint8_t digest_out[BM_CODEC_BLAKE3_OUT_BYTES]);

__attribute__((visibility("hidden"))) void
bm_cpu_codec_blake3_super_groups(const uint8_t *data, size_t total_bytes,
                                 uint64_t start_group, uint64_t n_groups,
                                 uint32_t *out_super_cvs, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_codec_lz4_compress_slice(const bm_codec_lz4_desc *desc,
                                const uint8_t *src, uint8_t *comp_out,
                                uint64_t *chunk_offsets,
                                uint32_t *chunk_comp_bytes,
                                uint32_t start_chunk, uint32_t end_chunk,
                                uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_codec_lz4_decompress_slice(const bm_codec_lz4_desc *desc,
                                  const uint8_t *comp, size_t comp_bytes,
                                  const uint64_t *chunk_offsets,
                                  const uint32_t *chunk_comp_bytes,
                                  uint8_t *dst, uint32_t start_chunk,
                                  uint32_t end_chunk, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_codec_bitpack_encode_slice(const uint32_t *src, uint64_t n_elems,
                                  uint32_t bit_width, uint8_t *packed_out,
                                  uint64_t start_blk, uint64_t end_blk,
                                  uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_codec_bitpack_decode_slice(const uint8_t *packed, uint64_t n_elems,
                                  uint32_t bit_width, uint32_t *dst_out,
                                  uint64_t start_blk, uint64_t end_blk,
                                  uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_codec_delta_for_meta_slice(const uint32_t *src, uint64_t n_elems,
                                  bm_codec_dfor_block *blocks_out,
                                  uint64_t start_blk, uint64_t end_blk,
                                  uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_codec_delta_for_pack_slice(const uint32_t *src, uint64_t n_elems,
                                  const bm_codec_dfor_block *blocks,
                                  uint8_t *payload_out, uint64_t start_blk,
                                  uint64_t end_blk, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_codec_delta_for_decode_slice(const bm_codec_dfor_block *blocks,
                                    const uint8_t *payload,
                                    size_t payload_bytes, uint64_t n_elems,
                                    uint32_t *dst_out, uint64_t start_blk,
                                    uint64_t end_blk, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_codec_bss_encode_slice(const uint8_t *src, uint64_t n_elems,
                              bm_codec_bss_dtype dtype, uint8_t *dst_out,
                              uint64_t start_elem, uint64_t end_elem,
                              uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_codec_bss_decode_slice(const uint8_t *src, uint64_t n_elems,
                              bm_codec_bss_dtype dtype, uint8_t *dst_out,
                              uint64_t start_elem, uint64_t end_elem,
                              uint32_t threads);

#define CODEC_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define CODEC_HETERO_RATE_WEIGHT 0.5
#define CODEC_HETERO_SNAP_RATIO 1.35
#define CODEC_HETERO_OVERHEAD_CAP_NS 2000000ull
#define CODEC_HETERO_HYSTERESIS 0.015
#define CODEC_HETERO_MIN_FRAC 0.02
#define CODEC_HETERO_MAX_FRAC 0.96
#define CODEC_HETERO_CAL_CALLS 4u
#define CODEC_CRC_MAX_TG 256u
#define CODEC_DFOR_SCAN_CHUNK 256u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int is_buf_private(id<MTLBuffer> buf)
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

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static inline uint64_t host_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline uint32_t clamp_tg(id<MTLComputePipelineState> pso, uint32_t want)
{
    const uint32_t lim = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    uint32_t tg = want < lim ? want : lim;
    return tg < 1u ? 1u : tg;
}

static uint64_t hash_u64(uint64_t h, uint64_t v)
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

static inline uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) {
        return 0ull;
    }
    return (a / gcd_u64(a, b)) * b;
}

// Minimum item step so GPU [0, split) and CPU [split, total) touch strictly
// disjoint 128-byte Apple Silicon cache lines in MTLStorageModeShared.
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

// ---------------------------------------------------------------------------
// Shared Host / Metal MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_crc_p {
    uint64_t n_bytes;
    uint32_t init_crc;
    uint32_t ntg;
    uint32_t aligned4;
    uint32_t pad0;
} gpu_crc_p;

typedef struct gpu_b3_leaf_p {
    uint64_t total_bytes;
    uint64_t total_chunks;
    uint64_t start_group;
    uint32_t n_groups;
    uint32_t emit_root;
    uint32_t aligned4;
    uint32_t pad0;
} gpu_b3_leaf_p;

typedef struct gpu_b3_red_p {
    uint64_t n_in;
    uint32_t emit_root;
    uint32_t pad0;
} gpu_b3_red_p;

typedef struct gpu_lz4_p {
    uint64_t raw_bytes;
    uint64_t comp_cap;
    uint32_t chunk_size;
    uint32_t slot_stride;
    uint32_t start_chunk;
    uint32_t end_chunk;
    uint32_t nsg_per_tg;
    uint32_t pad0;
} gpu_lz4_p;

typedef struct gpu_bp_p {
    uint64_t n_elems;
    uint64_t start_blk;
    uint64_t end_blk;
    uint32_t bit_width;
    uint32_t aligned4;
} gpu_bp_p;

typedef struct gpu_dfor_p {
    uint64_t n_elems;
    uint64_t n_blocks;
    uint64_t start_blk;
    uint64_t end_blk;
    uint64_t payload_bytes;
    uint32_t n_scan_chunks;
    uint32_t pad0;
} gpu_dfor_p;

typedef struct gpu_bss_p {
    uint64_t n_elems;
    uint64_t start_elem;
    uint64_t end_elem;
} gpu_bss_p;

// ---------------------------------------------------------------------------
// Metal Shading Language Source (Compiled at Runtime under MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *const kCodecMslPartA = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant uint kCrcPoly = 0x82F63B78u;\n"
    "constant uint kB3Iv[8] = {\n"
    "    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,\n"
    "    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u\n"
    "};\n"
    "\n"
    "struct CrcP {\n"
    "    ulong n_bytes;\n"
    "    uint init_crc;\n"
    "    uint ntg;\n"
    "    uint aligned4;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "struct B3LeafP {\n"
    "    ulong total_bytes;\n"
    "    ulong total_chunks;\n"
    "    ulong start_group;\n"
    "    uint n_groups;\n"
    "    uint emit_root;\n"
    "    uint aligned4;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "struct B3RedP {\n"
    "    ulong n_in;\n"
    "    uint emit_root;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "struct Lz4P {\n"
    "    ulong raw_bytes;\n"
    "    ulong comp_cap;\n"
    "    uint chunk_size;\n"
    "    uint slot_stride;\n"
    "    uint start_chunk;\n"
    "    uint end_chunk;\n"
    "    uint nsg_per_tg;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "struct BpP {\n"
    "    ulong n_elems;\n"
    "    ulong start_blk;\n"
    "    ulong end_blk;\n"
    "    uint bit_width;\n"
    "    uint aligned4;\n"
    "};\n"
    "\n"
    "struct DforBlock {\n"
    "    ulong byte_offset;\n"
    "    uint base;\n"
    "    uint min_delta;\n"
    "    uint bit_width;\n"
    "    uint elem_count;\n"
    "};\n"
    "\n"
    "struct DforP {\n"
    "    ulong n_elems;\n"
    "    ulong n_blocks;\n"
    "    ulong start_blk;\n"
    "    ulong end_blk;\n"
    "    ulong payload_bytes;\n"
    "    uint n_scan_chunks;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "struct BssP {\n"
    "    ulong n_elems;\n"
    "    ulong start_elem;\n"
    "    ulong end_elem;\n"
    "};\n"
    "\n"
    "// --- CRC32C GF(2) Helpers & Kernels ---\n"
    "static inline uint gf2_mv(thread const uint *mat, uint vec) {\n"
    "    uint sum = 0u;\n"
    "    uint idx = 0u;\n"
    "    while (vec != 0u) {\n"
    "        if ((vec & 1u) != 0u) sum ^= mat[idx];\n"
    "        vec >>= 1u;\n"
    "        idx++;\n"
    "    }\n"
    "    return sum;\n"
    "}\n"
    "\n"
    "static inline void gf2_sq(thread uint *sq, thread const uint *mat) {\n"
    "    for (uint i = 0u; i < 32u; i++) sq[i] = gf2_mv(mat, mat[i]);\n"
    "}\n"
    "\n"
    "static inline uint crc32c_combine_gpu(uint crc1, uint crc2, ulong len2) {\n"
    "    if (len2 == 0ul) return crc1;\n"
    "    if (crc1 == 0u) return crc2;\n"
    "    uint odd[32];\n"
    "    uint even[32];\n"
    "    odd[0] = kCrcPoly;\n"
    "    for (uint i = 1u; i < 32u; i++) odd[i] = 1u << (i - 1u);\n"
    "    gf2_sq(even, odd);\n"
    "    gf2_sq(odd, even);\n"
    "    ulong rem = len2;\n"
    "    while (rem != 0ul) {\n"
    "        gf2_sq(even, odd);\n"
    "        if ((rem & 1ul) != 0ul) crc1 = gf2_mv(even, crc1);\n"
    "        rem >>= 1ul;\n"
    "        if (rem == 0ul) break;\n"
    "        gf2_sq(odd, even);\n"
    "        if ((rem & 1ul) != 0ul) crc1 = gf2_mv(odd, crc1);\n"
    "        rem >>= 1ul;\n"
    "    }\n"
    "    return crc1 ^ crc2;\n"
    "}\n"
    "\n"
    "static inline uint crc32c_step4(uint c, uint w,\n"
    "                                threadgroup const uint *t0,\n"
    "                                threadgroup const uint *t1,\n"
    "                                threadgroup const uint *t2,\n"
    "                                threadgroup const uint *t3) {\n"
    "    c ^= w;\n"
    "    return t3[c & 0xFFu] ^ t2[(c >> 8u) & 0xFFu] ^\n"
    "           t1[(c >> 16u) & 0xFFu] ^ t0[(c >> 24u) & 0xFFu];\n"
    "}\n"
    "\n"
    "kernel void codec_crc32c_part(\n"
    "    const device uchar *data [[buffer(0)]],\n"
    "    const device uint *lut [[buffer(1)]],\n"
    "    device uint *part_crc [[buffer(2)]],\n"
    "    device ulong *part_len [[buffer(3)]],\n"
    "    constant CrcP &P [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint tg_sz [[threads_per_threadgroup]]) {\n"
    "    threadgroup uint t0[256];\n"
    "    threadgroup uint t1[256];\n"
    "    threadgroup uint t2[256];\n"
    "    threadgroup uint t3[256];\n"
    "    threadgroup uint s_crc[256];\n"
    "    threadgroup ulong s_len[256];\n"
    "    for (uint i = lid; i < 256u; i += tg_sz) {\n"
    "        t0[i] = lut[i];\n"
    "        t1[i] = lut[256u + i];\n"
    "        t2[i] = lut[512u + i];\n"
    "        t3[i] = lut[768u + i];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    ulong slab_lo = ((P.n_bytes * (ulong)tgid) / (ulong)P.ntg) & ~15ul;\n"
    "    ulong slab_hi = (tgid + 1u == P.ntg)\n"
    "        ? P.n_bytes : (((P.n_bytes * (ulong)(tgid + 1u)) / (ulong)P.ntg) & ~15ul);\n"
    "    ulong slab_n = (slab_hi > slab_lo) ? (slab_hi - slab_lo) : 0ul;\n"
    "    ulong t_lo = slab_lo + (((slab_n * (ulong)lid) / (ulong)tg_sz) & ~3ul);\n"
    "    ulong t_hi = (lid + 1u == tg_sz)\n"
    "        ? slab_hi : (slab_lo + (((slab_n * (ulong)(lid + 1u)) / (ulong)tg_sz) & ~3ul));\n"
    "    ulong len = (t_hi > t_lo) ? (t_hi - t_lo) : 0ul;\n"
    "    uint crc = 0u;\n"
    "    if (len > 0ul) {\n"
    "        uint c = 0xFFFFFFFFu;\n"
    "        ulong p = t_lo;\n"
    "        while (p < t_hi && (p & 3ul) != 0ul) {\n"
    "            c = t0[(c ^ data[p]) & 0xFFu] ^ (c >> 8u);\n"
    "            p++;\n"
    "        }\n"
    "        if (P.aligned4 != 0u) {\n"
    "            const device uint *wptr = (const device uint *)(data + p);\n"
    "            ulong rem = t_hi - p;\n"
    "            ulong n_u4 = rem >> 4ul;\n"
    "            for (ulong i = 0ul; i < n_u4; i++) {\n"
    "                uint w0 = wptr[i * 4ul + 0ul];\n"
    "                uint w1 = wptr[i * 4ul + 1ul];\n"
    "                uint w2 = wptr[i * 4ul + 2ul];\n"
    "                uint w3 = wptr[i * 4ul + 3ul];\n"
    "                c = crc32c_step4(c, w0, t0, t1, t2, t3);\n"
    "                c = crc32c_step4(c, w1, t0, t1, t2, t3);\n"
    "                c = crc32c_step4(c, w2, t0, t1, t2, t3);\n"
    "                c = crc32c_step4(c, w3, t0, t1, t2, t3);\n"
    "            }\n"
    "            p += n_u4 << 4ul;\n"
    "            while (p + 4ul <= t_hi) {\n"
    "                uint w = *(const device uint *)(data + p);\n"
    "                c = crc32c_step4(c, w, t0, t1, t2, t3);\n"
    "                p += 4ul;\n"
    "            }\n"
    "        } else {\n"
    "            while (p + 4ul <= t_hi) {\n"
    "                uint w = uint(data[p]) | (uint(data[p + 1ul]) << 8u) |\n"
    "                         (uint(data[p + 2ul]) << 16u) | (uint(data[p + 3ul]) << 24u);\n"
    "                c = crc32c_step4(c, w, t0, t1, t2, t3);\n"
    "                p += 4ul;\n"
    "            }\n"
    "        }\n"
    "        while (p < t_hi) {\n"
    "            c = t0[(c ^ data[p]) & 0xFFu] ^ (c >> 8u);\n"
    "            p++;\n"
    "        }\n"
    "        crc = ~c;\n"
    "    }\n"
    "    s_crc[lid] = crc;\n"
    "    s_len[lid] = len;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint stride = 1u; stride < tg_sz; stride <<= 1u) {\n"
    "        if ((lid & ((stride << 1u) - 1u)) == 0u && lid + stride < tg_sz) {\n"
    "            ulong rlen = s_len[lid + stride];\n"
    "            s_crc[lid] = crc32c_combine_gpu(s_crc[lid], s_crc[lid + stride], rlen);\n"
    "            s_len[lid] += rlen;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (lid == 0u) {\n"
    "        part_crc[tgid] = s_crc[0];\n"
    "        part_len[tgid] = s_len[0];\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void codec_crc32c_combine(\n"
    "    const device uint *part_crc [[buffer(0)]],\n"
    "    const device ulong *part_len [[buffer(1)]],\n"
    "    device uint *crc_out [[buffer(2)]],\n"
    "    constant CrcP &P [[buffer(3)]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint tg_sz [[threads_per_threadgroup]]) {\n"
    "    threadgroup uint s_crc[256];\n"
    "    threadgroup ulong s_len[256];\n"
    "    if (lid < P.ntg) {\n"
    "        s_crc[lid] = part_crc[lid];\n"
    "        s_len[lid] = part_len[lid];\n"
    "    } else {\n"
    "        s_crc[lid] = 0u;\n"
    "        s_len[lid] = 0ul;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint stride = 1u; stride < tg_sz; stride <<= 1u) {\n"
    "        if ((lid & ((stride << 1u) - 1u)) == 0u && lid + stride < tg_sz) {\n"
    "            ulong rlen = s_len[lid + stride];\n"
    "            s_crc[lid] = crc32c_combine_gpu(s_crc[lid], s_crc[lid + stride], rlen);\n"
    "            s_len[lid] += rlen;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (lid == 0u) {\n"
    "        crc_out[0] = crc32c_combine_gpu(P.init_crc, s_crc[0], s_len[0]);\n"
    "    }\n"
    "}\n"
    "\n"
    "// --- Official BLAKE3-256 Kernels (Zero-Spill Named-Register + uint4 Loads) ---\n"
    "#define B3_G_REG(a, b, c, d, mx, my) do { \\\n"
    "    a = a + b + (mx); \\\n"
    "    d = rotate(d ^ a, 16u); \\\n"
    "    c = c + d; \\\n"
    "    b = rotate(b ^ c, 20u); \\\n"
    "    a = a + b + (my); \\\n"
    "    d = rotate(d ^ a, 24u); \\\n"
    "    c = c + d; \\\n"
    "    b = rotate(b ^ c, 25u); \\\n"
    "} while (0)\n"
    "\n"
    "#define B3_PASS_REG(x0,x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13,x14,x15) do { \\\n"
    "    B3_G_REG(v0, v4, v8,  v12, x0,  x1); \\\n"
    "    B3_G_REG(v1, v5, v9,  v13, x2,  x3); \\\n"
    "    B3_G_REG(v2, v6, v10, v14, x4,  x5); \\\n"
    "    B3_G_REG(v3, v7, v11, v15, x6,  x7); \\\n"
    "    B3_G_REG(v0, v5, v10, v15, x8,  x9); \\\n"
    "    B3_G_REG(v1, v6, v11, v12, x10, x11); \\\n"
    "    B3_G_REG(v2, v7, v8,  v13, x12, x13); \\\n"
    "    B3_G_REG(v3, v4, v9,  v14, x14, x15); \\\n"
    "} while (0)\n"
    "\n"
    "#define B3_COMPRESS_REG(c0,c1,c2,c3,c4,c5,c6,c7, \\\n"
    "                        m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15, \\\n"
    "                        clo,chi,bl,fl) do { \\\n"
    "    uint v0 = c0, v1 = c1, v2 = c2, v3 = c3; \\\n"
    "    uint v4 = c4, v5 = c5, v6 = c6, v7 = c7; \\\n"
    "    uint v8 = 0x6A09E667u, v9 = 0xBB67AE85u, v10 = 0x3C6EF372u, v11 = 0xA54FF53Au; \\\n"
    "    uint v12 = (clo), v13 = (chi), v14 = (bl), v15 = (fl); \\\n"
    "    B3_PASS_REG(m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15); \\\n"
    "    B3_PASS_REG(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8); \\\n"
    "    B3_PASS_REG(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1); \\\n"
    "    B3_PASS_REG(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6); \\\n"
    "    B3_PASS_REG(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4); \\\n"
    "    B3_PASS_REG(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7); \\\n"
    "    B3_PASS_REG(m11,m15,m5,m0,m1,m9,m8,m6,m14,m10,m2,m12,m3,m4,m7,m13); \\\n"
    "    c0 = v0 ^ v8;  c1 = v1 ^ v9;  c2 = v2 ^ v10; c3 = v3 ^ v11; \\\n"
    "    c4 = v4 ^ v12; c5 = v5 ^ v13; c6 = v6 ^ v14; c7 = v7 ^ v15; \\\n"
    "} while (0)\n"
    "\n"
    "static inline uint load_u32_le_bytes(const device uchar *p, ulong off, ulong lim) {\n"
    "    uint b0 = (off + 0ul < lim) ? uint(p[off + 0ul]) : 0u;\n"
    "    uint b1 = (off + 1ul < lim) ? uint(p[off + 1ul]) : 0u;\n"
    "    uint b2 = (off + 2ul < lim) ? uint(p[off + 2ul]) : 0u;\n"
    "    uint b3 = (off + 3ul < lim) ? uint(p[off + 3ul]) : 0u;\n"
    "    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);\n"
    "}\n"
    "\n"
    "static inline void store_u32_le(device uchar *dst, uint w) {\n"
    "    dst[0] = uchar(w & 0xFFu);\n"
    "    dst[1] = uchar((w >> 8u) & 0xFFu);\n"
    "    dst[2] = uchar((w >> 16u) & 0xFFu);\n"
    "    dst[3] = uchar((w >> 24u) & 0xFFu);\n"
    "}\n"
    "\n"
    "static inline void store_cv8_bytes(device uchar *dst, uint c0, uint c1, uint c2, uint c3,\n"
    "                                   uint c4, uint c5, uint c6, uint c7) {\n"
    "    store_u32_le(dst + 0u, c0);  store_u32_le(dst + 4u, c1);\n"
    "    store_u32_le(dst + 8u, c2);  store_u32_le(dst + 12u, c3);\n"
    "    store_u32_le(dst + 16u, c4); store_u32_le(dst + 20u, c5);\n"
    "    store_u32_le(dst + 24u, c6); store_u32_le(dst + 28u, c7);\n"
    "}\n"
    "\n"
    "kernel void codec_blake3_leaf64(\n"
    "    const device uchar *data [[buffer(0)]],\n"
    "    device uint *out_cvs [[buffer(1)]],\n"
    "    device uchar *digest_out [[buffer(2)]],\n"
    "    constant B3LeafP &P [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup uint smem[64][8];\n"
    "    ulong grp = P.start_group + (ulong)tgid;\n"
    "    ulong c0_idx = grp * 64ul;\n"
    "    uint k = uint(min(64ul, P.total_chunks - c0_idx));\n"
    "    if (lid < k) {\n"
    "        ulong ci = c0_idx + (ulong)lid;\n"
    "        uint cv0 = 0x6A09E667u, cv1 = 0xBB67AE85u, cv2 = 0x3C6EF372u, cv3 = 0xA54FF53Au;\n"
    "        uint cv4 = 0x510E527Fu, cv5 = 0x9B05688Cu, cv6 = 0x1F83D9ABu, cv7 = 0x5BE0CD19u;\n"
    "        if (P.total_bytes == 0ul) {\n"
    "            B3_COMPRESS_REG(cv0,cv1,cv2,cv3,cv4,cv5,cv6,cv7,\n"
    "                            0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,\n"
    "                            0u, 0u, 0u, 1u | 2u | 8u);\n"
    "        } else {\n"
    "            ulong base = ci * 1024ul;\n"
    "            ulong clen = min(1024ul, P.total_bytes - base);\n"
    "            uint clo = uint(ci);\n"
    "            uint chi = uint(ci >> 32ul);\n"
    "            uint single_root = (P.total_chunks == 1ul && P.emit_root != 0u) ? 8u : 0u;\n"
    "            if (clen == 1024ul && P.aligned4 == 2u) {\n"
    "                const device uint4 *qp = (const device uint4 *)(data + base);\n"
    "                for (uint b = 0u; b < 16u; b++) {\n"
    "                    uint4 q0 = qp[b * 4u + 0u];\n"
    "                    uint4 q1 = qp[b * 4u + 1u];\n"
    "                    uint4 q2 = qp[b * 4u + 2u];\n"
    "                    uint4 q3 = qp[b * 4u + 3u];\n"
    "                    uint fl = (b == 0u ? 1u : 0u) | (b == 15u ? (2u | single_root) : 0u);\n"
    "                    B3_COMPRESS_REG(cv0,cv1,cv2,cv3,cv4,cv5,cv6,cv7,\n"
    "                                    q0.x,q0.y,q0.z,q0.w, q1.x,q1.y,q1.z,q1.w,\n"
    "                                    q2.x,q2.y,q2.z,q2.w, q3.x,q3.y,q3.z,q3.w,\n"
    "                                    clo, chi, 64u, fl);\n"
    "                }\n"
    "            } else if (clen == 1024ul && P.aligned4 == 1u) {\n"
    "                const device uint *wp = (const device uint *)(data + base);\n"
    "                for (uint b = 0u; b < 16u; b++) {\n"
    "                    uint o = b * 16u;\n"
    "                    uint fl = (b == 0u ? 1u : 0u) | (b == 15u ? (2u | single_root) : 0u);\n"
    "                    B3_COMPRESS_REG(cv0,cv1,cv2,cv3,cv4,cv5,cv6,cv7,\n"
    "                                    wp[o+0u],wp[o+1u],wp[o+2u],wp[o+3u],\n"
    "                                    wp[o+4u],wp[o+5u],wp[o+6u],wp[o+7u],\n"
    "                                    wp[o+8u],wp[o+9u],wp[o+10u],wp[o+11u],\n"
    "                                    wp[o+12u],wp[o+13u],wp[o+14u],wp[o+15u],\n"
    "                                    clo, chi, 64u, fl);\n"
    "                }\n"
    "            } else {\n"
    "                uint n_blk = uint((clen + 63ul) >> 6ul);\n"
    "                ulong lim = base + clen;\n"
    "                for (uint b = 0u; b < n_blk; b++) {\n"
    "                    ulong boff = base + (ulong)b * 64ul;\n"
    "                    uint blen = uint(min(64ul, clen - (ulong)b * 64ul));\n"
    "                    uint m0 = load_u32_le_bytes(data, boff + 0ul, lim);\n"
    "                    uint m1 = load_u32_le_bytes(data, boff + 4ul, lim);\n"
    "                    uint m2 = load_u32_le_bytes(data, boff + 8ul, lim);\n"
    "                    uint m3 = load_u32_le_bytes(data, boff + 12ul, lim);\n"
    "                    uint m4 = load_u32_le_bytes(data, boff + 16ul, lim);\n"
    "                    uint m5 = load_u32_le_bytes(data, boff + 20ul, lim);\n"
    "                    uint m6 = load_u32_le_bytes(data, boff + 24ul, lim);\n"
    "                    uint m7 = load_u32_le_bytes(data, boff + 28ul, lim);\n"
    "                    uint m8 = load_u32_le_bytes(data, boff + 32ul, lim);\n"
    "                    uint m9 = load_u32_le_bytes(data, boff + 36ul, lim);\n"
    "                    uint m10 = load_u32_le_bytes(data, boff + 40ul, lim);\n"
    "                    uint m11 = load_u32_le_bytes(data, boff + 44ul, lim);\n"
    "                    uint m12 = load_u32_le_bytes(data, boff + 48ul, lim);\n"
    "                    uint m13 = load_u32_le_bytes(data, boff + 52ul, lim);\n"
    "                    uint m14 = load_u32_le_bytes(data, boff + 56ul, lim);\n"
    "                    uint m15 = load_u32_le_bytes(data, boff + 60ul, lim);\n"
    "                    uint fl = (b == 0u ? 1u : 0u) |\n"
    "                              (b + 1u == n_blk ? (2u | single_root) : 0u);\n"
    "                    B3_COMPRESS_REG(cv0,cv1,cv2,cv3,cv4,cv5,cv6,cv7,\n"
    "                                    m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15,\n"
    "                                    clo, chi, blen, fl);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        smem[lid][0] = cv0; smem[lid][1] = cv1; smem[lid][2] = cv2; smem[lid][3] = cv3;\n"
    "        smem[lid][4] = cv4; smem[lid][5] = cv5; smem[lid][6] = cv6; smem[lid][7] = cv7;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (P.total_chunks == 1ul && P.emit_root != 0u) {\n"
    "        if (lid == 0u) {\n"
    "            store_cv8_bytes(digest_out, smem[0][0], smem[0][1], smem[0][2], smem[0][3],\n"
    "                            smem[0][4], smem[0][5], smem[0][6], smem[0][7]);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    uint cur = k;\n"
    "    while (cur > 1u) {\n"
    "        uint pairs = cur >> 1u;\n"
    "        uint has_odd = cur & 1u;\n"
    "        uint fl = 4u | ((P.emit_root != 0u && cur == 2u) ? 8u : 0u);\n"
    "        uint o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u, o4 = 0u, o5 = 0u, o6 = 0u, o7 = 0u;\n"
    "        if (lid < pairs) {\n"
    "            uint l = lid * 2u;\n"
    "            uint r = l + 1u;\n"
    "            o0 = 0x6A09E667u; o1 = 0xBB67AE85u; o2 = 0x3C6EF372u; o3 = 0xA54FF53Au;\n"
    "            o4 = 0x510E527Fu; o5 = 0x9B05688Cu; o6 = 0x1F83D9ABu; o7 = 0x5BE0CD19u;\n"
    "            B3_COMPRESS_REG(o0,o1,o2,o3,o4,o5,o6,o7,\n"
    "                            smem[l][0],smem[l][1],smem[l][2],smem[l][3],\n"
    "                            smem[l][4],smem[l][5],smem[l][6],smem[l][7],\n"
    "                            smem[r][0],smem[r][1],smem[r][2],smem[r][3],\n"
    "                            smem[r][4],smem[r][5],smem[r][6],smem[r][7],\n"
    "                            0u, 0u, 64u, fl);\n"
    "        } else if (has_odd != 0u && lid == pairs) {\n"
    "            uint s = cur - 1u;\n"
    "            o0 = smem[s][0]; o1 = smem[s][1]; o2 = smem[s][2]; o3 = smem[s][3];\n"
    "            o4 = smem[s][4]; o5 = smem[s][5]; o6 = smem[s][6]; o7 = smem[s][7];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid < pairs + has_odd) {\n"
    "            smem[lid][0] = o0; smem[lid][1] = o1; smem[lid][2] = o2; smem[lid][3] = o3;\n"
    "            smem[lid][4] = o4; smem[lid][5] = o5; smem[lid][6] = o6; smem[lid][7] = o7;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        cur = pairs + has_odd;\n"
    "    }\n"
    "    if (lid == 0u) {\n"
    "        if (P.emit_root != 0u) {\n"
    "            store_cv8_bytes(digest_out, smem[0][0], smem[0][1], smem[0][2], smem[0][3],\n"
    "                            smem[0][4], smem[0][5], smem[0][6], smem[0][7]);\n"
    "        } else {\n"
    "            ulong o = (ulong)tgid * 8ul;\n"
    "            out_cvs[o + 0ul] = smem[0][0]; out_cvs[o + 1ul] = smem[0][1];\n"
    "            out_cvs[o + 2ul] = smem[0][2]; out_cvs[o + 3ul] = smem[0][3];\n"
    "            out_cvs[o + 4ul] = smem[0][4]; out_cvs[o + 5ul] = smem[0][5];\n"
    "            out_cvs[o + 6ul] = smem[0][6]; out_cvs[o + 7ul] = smem[0][7];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void codec_blake3_reduce64(\n"
    "    const device uint *in_cvs [[buffer(0)]],\n"
    "    device uint *out_cvs [[buffer(1)]],\n"
    "    device uchar *digest_out [[buffer(2)]],\n"
    "    constant B3RedP &P [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup uint smem[64][8];\n"
    "    ulong base = (ulong)tgid * 64ul;\n"
    "    uint k = uint(min(64ul, P.n_in - base));\n"
    "    if (lid < k) {\n"
    "        ulong idx = (base + (ulong)lid) * 8ul;\n"
    "        smem[lid][0] = in_cvs[idx + 0ul]; smem[lid][1] = in_cvs[idx + 1ul];\n"
    "        smem[lid][2] = in_cvs[idx + 2ul]; smem[lid][3] = in_cvs[idx + 3ul];\n"
    "        smem[lid][4] = in_cvs[idx + 4ul]; smem[lid][5] = in_cvs[idx + 5ul];\n"
    "        smem[lid][6] = in_cvs[idx + 6ul]; smem[lid][7] = in_cvs[idx + 7ul];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint cur = k;\n"
    "    while (cur > 1u) {\n"
    "        uint pairs = cur >> 1u;\n"
    "        uint has_odd = cur & 1u;\n"
    "        uint fl = 4u | ((P.emit_root != 0u && cur == 2u) ? 8u : 0u);\n"
    "        uint o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u, o4 = 0u, o5 = 0u, o6 = 0u, o7 = 0u;\n"
    "        if (lid < pairs) {\n"
    "            uint l = lid * 2u;\n"
    "            uint r = l + 1u;\n"
    "            o0 = 0x6A09E667u; o1 = 0xBB67AE85u; o2 = 0x3C6EF372u; o3 = 0xA54FF53Au;\n"
    "            o4 = 0x510E527Fu; o5 = 0x9B05688Cu; o6 = 0x1F83D9ABu; o7 = 0x5BE0CD19u;\n"
    "            B3_COMPRESS_REG(o0,o1,o2,o3,o4,o5,o6,o7,\n"
    "                            smem[l][0],smem[l][1],smem[l][2],smem[l][3],\n"
    "                            smem[l][4],smem[l][5],smem[l][6],smem[l][7],\n"
    "                            smem[r][0],smem[r][1],smem[r][2],smem[r][3],\n"
    "                            smem[r][4],smem[r][5],smem[r][6],smem[r][7],\n"
    "                            0u, 0u, 64u, fl);\n"
    "        } else if (has_odd != 0u && lid == pairs) {\n"
    "            uint s = cur - 1u;\n"
    "            o0 = smem[s][0]; o1 = smem[s][1]; o2 = smem[s][2]; o3 = smem[s][3];\n"
    "            o4 = smem[s][4]; o5 = smem[s][5]; o6 = smem[s][6]; o7 = smem[s][7];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid < pairs + has_odd) {\n"
    "            smem[lid][0] = o0; smem[lid][1] = o1; smem[lid][2] = o2; smem[lid][3] = o3;\n"
    "            smem[lid][4] = o4; smem[lid][5] = o5; smem[lid][6] = o6; smem[lid][7] = o7;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        cur = pairs + has_odd;\n"
    "    }\n"
    "    if (lid == 0u) {\n"
    "        if (P.emit_root != 0u) {\n"
    "            store_cv8_bytes(digest_out, smem[0][0], smem[0][1], smem[0][2], smem[0][3],\n"
    "                            smem[0][4], smem[0][5], smem[0][6], smem[0][7]);\n"
    "        } else {\n"
    "            ulong o = (ulong)tgid * 8ul;\n"
    "            out_cvs[o + 0ul] = smem[0][0]; out_cvs[o + 1ul] = smem[0][1];\n"
    "            out_cvs[o + 2ul] = smem[0][2]; out_cvs[o + 3ul] = smem[0][3];\n"
    "            out_cvs[o + 4ul] = smem[0][4]; out_cvs[o + 5ul] = smem[0][5];\n"
    "            out_cvs[o + 6ul] = smem[0][6]; out_cvs[o + 7ul] = smem[0][7];\n"
    "        }\n"
    "    }\n"
    "}\n";

static NSString *const kCodecMslPartB = @
    "\n"
    "// --- Parallel Chunked Standard LZ4-Raw Kernels ---\n"
    "static inline uint lz4_load32(const device uchar *p, uint off) {\n"
    "    packed_uchar4 b = *(const device packed_uchar4 *)(p + off);\n"
    "    return uint(b.x) | (uint(b.y) << 8u) | (uint(b.z) << 16u) | (uint(b.w) << 24u);\n"
    "}\n"
    "\n"
    "static inline uint lz4_write_ext(device uchar *dst, uint op, uint extra) {\n"
    "    while (extra >= 255u) {\n"
    "        dst[op++] = 255u;\n"
    "        extra -= 255u;\n"
    "    }\n"
    "    dst[op++] = uchar(extra);\n"
    "    return op;\n"
    "}\n"
    "\n"
    "kernel void codec_lz4_compress_64k(\n"
    "    const device uchar *src_all [[buffer(0)]],\n"
    "    device uchar *dst_all [[buffer(1)]],\n"
    "    device ulong *chunk_offsets [[buffer(2)]],\n"
    "    device uint *chunk_comp_bytes [[buffer(3)]],\n"
    "    constant Lz4P &P [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup ushort htab[4][2048];\n"
    "    uint cid = P.start_chunk + tgid * P.nsg_per_tg + sg;\n"
    "    if (cid >= P.end_chunk) return;\n"
    "    ulong raw_off = (ulong)cid * (ulong)P.chunk_size;\n"
    "    uint raw_len = uint(min((ulong)P.chunk_size, P.raw_bytes - raw_off));\n"
    "    const device uchar *src = src_all + raw_off;\n"
    "    ulong out_slot = (ulong)cid * (ulong)P.slot_stride;\n"
    "    device uchar *dst = dst_all + out_slot;\n"
    "    for (uint i = sgl; i < 2048u; i += 32u) htab[sg][i] = 0xFFFFu;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (raw_len < 13u) {\n"
    "        uint lit_dst = 0u;\n"
    "        if (sgl == 0u) {\n"
    "            uint op = 0u;\n"
    "            dst[op++] = uchar(raw_len << 4u);\n"
    "            lit_dst = op;\n"
    "        }\n"
    "        lit_dst = simd_broadcast(lit_dst, 0u);\n"
    "        if (sgl < raw_len) dst[lit_dst + sgl] = src[sgl];\n"
    "        if (sgl == 0u) {\n"
    "            chunk_offsets[cid] = out_slot;\n"
    "            chunk_comp_bytes[cid] = lit_dst + raw_len;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    uint mflimit = raw_len - 12u;\n"
    "    uint matchlimit = raw_len - 5u;\n"
    "    uint anchor = 0u;\n"
    "    uint pos = 1u;\n"
    "    uint op = 0u;\n"
    "    uint miss_streak = 0u;\n"
    "    if (sgl == 0u) {\n"
    "        uint h0 = (lz4_load32(src, 0u) * 2654435761u) >> 21u;\n"
    "        htab[sg][h0] = 0u;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    while (pos <= mflimit) {\n"
    "        uint p = pos + sgl;\n"
    "        bool valid = (p <= mflimit);\n"
    "        uint b0 = (p < raw_len) ? uint(src[p]) : 0u;\n"
    "        uint bx = (sgl < 3u && pos + 32u + sgl < raw_len) ? uint(src[pos + 32u + sgl]) : 0u;\n"
    "        uint b1 = (sgl < 31u) ? simd_shuffle_down(b0, 1u) : simd_shuffle(bx, 0u);\n"
    "        uint b2 = (sgl < 30u) ? simd_shuffle_down(b0, 2u) : simd_shuffle(bx, sgl - 30u);\n"
    "        uint b3 = (sgl < 29u) ? simd_shuffle_down(b0, 3u) : simd_shuffle(bx, sgl - 29u);\n"
    "        uint v = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);\n"
    "        uint h = (v * 2654435761u) >> 21u;\n"
    "        uint cand = valid ? uint(htab[sg][h]) : 0xFFFFu;\n"
    "        bool ok = valid && (cand != 0xFFFFu) && (cand < p) &&\n"
    "                  ((p - cand) <= 65535u) && (lz4_load32(src, cand) == v);\n"
    "        uint v_m1 = simd_shuffle_up(v, 1u);\n"
    "        uint v_m4 = simd_shuffle_up(v, 4u);\n"
    "        uint v_m8 = simd_shuffle_up(v, 8u);\n"
    "        if (valid && !ok) {\n"
    "            if (sgl >= 1u && v_m1 == v) { cand = p - 1u; ok = true; }\n"
    "            else if (sgl >= 4u && v_m4 == v) { cand = p - 4u; ok = true; }\n"
    "            else if (sgl >= 8u && v_m8 == v) { cand = p - 8u; ok = true; }\n"
    "        }\n"
    "        uint mask = uint((simd_vote::vote_t)simd_ballot(ok));\n"
    "        if (mask == 0u) {\n"
    "            if (valid) htab[sg][h] = ushort(p);\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            miss_streak++;\n"
    "            pos += (miss_streak >= 4u) ? 64u : 32u;\n"
    "            continue;\n"
    "        }\n"
    "        miss_streak = 0u;\n"
    "        uint first = ctz(mask);\n"
    "        if (valid && sgl <= first) htab[sg][h] = ushort(p);\n"
    "        uint m_pos = pos + first;\n"
    "        uint m_ref = simd_broadcast(cand, first);\n"
    "        if (sgl == 0u && m_pos > anchor && m_ref > 0u) {\n"
    "            while (m_pos > anchor && m_ref > 0u &&\n"
    "                   src[m_pos - 1u] == src[m_ref - 1u]) {\n"
    "                m_pos--;\n"
    "                m_ref--;\n"
    "            }\n"
    "        }\n"
    "        m_pos = simd_broadcast(m_pos, 0u);\n"
    "        m_ref = simd_broadcast(m_ref, 0u);\n"
    "        uint max_ml = matchlimit - m_pos;\n"
    "        uint ml = 4u;\n"
    "        while (ml < max_ml) {\n"
    "            uint k = ml + sgl;\n"
    "            bool df = (k >= max_ml) || (src[m_pos + k] != src[m_ref + k]);\n"
    "            uint dm = uint((simd_vote::vote_t)simd_ballot(df));\n"
    "            if (dm != 0u) {\n"
    "                ml += ctz(dm);\n"
    "                break;\n"
    "            }\n"
    "            ml += 32u;\n"
    "        }\n"
    "        uint lit_len = m_pos - anchor;\n"
    "        uint lit_dst = 0u;\n"
    "        if (sgl == 0u) {\n"
    "            uint tok_hi = min(lit_len, 15u);\n"
    "            uint tok_lo = min(ml - 4u, 15u);\n"
    "            dst[op++] = uchar((tok_hi << 4u) | tok_lo);\n"
    "            if (lit_len >= 15u) op = lz4_write_ext(dst, op, lit_len - 15u);\n"
    "            lit_dst = op;\n"
    "        }\n"
    "        lit_dst = simd_broadcast(lit_dst, 0u);\n"
    "        uint lit_q = lit_len >> 2u;\n"
    "        for (uint k = sgl; k < lit_q; k += 32u) {\n"
    "            *(device packed_uchar4 *)(dst + lit_dst + k * 4u) =\n"
    "                *(const device packed_uchar4 *)(src + anchor + k * 4u);\n"
    "        }\n"
    "        uint lit_t = lit_q << 2u;\n"
    "        if (lit_t + sgl < lit_len) dst[lit_dst + lit_t + sgl] = src[anchor + lit_t + sgl];\n"
    "        if (sgl == 0u) {\n"
    "            op = lit_dst + lit_len;\n"
    "            uint off16 = m_pos - m_ref;\n"
    "            dst[op++] = uchar(off16 & 0xFFu);\n"
    "            dst[op++] = uchar((off16 >> 8u) & 0xFFu);\n"
    "            if (ml - 4u >= 15u) op = lz4_write_ext(dst, op, (ml - 4u) - 15u);\n"
    "            uint nxt = m_pos + ml;\n"
    "            if (nxt <= mflimit && nxt >= 2u) {\n"
    "                uint hp = (lz4_load32(src, nxt - 2u) * 2654435761u) >> 21u;\n"
    "                htab[sg][hp] = ushort(nxt - 2u);\n"
    "            }\n"
    "        }\n"
    "        op = simd_broadcast(op, 0u);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        anchor = m_pos + ml;\n"
    "        pos = anchor;\n"
    "    }\n"
    "    uint last_lit = raw_len - anchor;\n"
    "    uint last_dst = 0u;\n"
    "    if (sgl == 0u) {\n"
    "        uint tok_hi = min(last_lit, 15u);\n"
    "        dst[op++] = uchar(tok_hi << 4u);\n"
    "        if (last_lit >= 15u) op = lz4_write_ext(dst, op, last_lit - 15u);\n"
    "        last_dst = op;\n"
    "    }\n"
    "    last_dst = simd_broadcast(last_dst, 0u);\n"
    "    uint last_q = last_lit >> 2u;\n"
    "    for (uint k = sgl; k < last_q; k += 32u) {\n"
    "        *(device packed_uchar4 *)(dst + last_dst + k * 4u) =\n"
    "            *(const device packed_uchar4 *)(src + anchor + k * 4u);\n"
    "    }\n"
    "    uint last_t = last_q << 2u;\n"
    "    if (last_t + sgl < last_lit) dst[last_dst + last_t + sgl] = src[anchor + last_t + sgl];\n"
    "    if (sgl == 0u) {\n"
    "        chunk_offsets[cid] = out_slot;\n"
    "        chunk_comp_bytes[cid] = last_dst + last_lit;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void codec_lz4_compress_256k(\n"
    "    const device uchar *src_all [[buffer(0)]],\n"
    "    device uchar *dst_all [[buffer(1)]],\n"
    "    device ulong *chunk_offsets [[buffer(2)]],\n"
    "    device uint *chunk_comp_bytes [[buffer(3)]],\n"
    "    constant Lz4P &P [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint htab[2][2048];\n"
    "    uint cid = P.start_chunk + tgid * P.nsg_per_tg + sg;\n"
    "    if (cid >= P.end_chunk) return;\n"
    "    ulong raw_off = (ulong)cid * (ulong)P.chunk_size;\n"
    "    uint raw_len = uint(min((ulong)P.chunk_size, P.raw_bytes - raw_off));\n"
    "    const device uchar *src = src_all + raw_off;\n"
    "    ulong out_slot = (ulong)cid * (ulong)P.slot_stride;\n"
    "    device uchar *dst = dst_all + out_slot;\n"
    "    for (uint i = sgl; i < 2048u; i += 32u) htab[sg][i] = 0xFFFFFFFFu;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (raw_len < 13u) {\n"
    "        uint lit_dst = 0u;\n"
    "        if (sgl == 0u) {\n"
    "            uint op = 0u;\n"
    "            dst[op++] = uchar(raw_len << 4u);\n"
    "            lit_dst = op;\n"
    "        }\n"
    "        lit_dst = simd_broadcast(lit_dst, 0u);\n"
    "        if (sgl < raw_len) dst[lit_dst + sgl] = src[sgl];\n"
    "        if (sgl == 0u) {\n"
    "            chunk_offsets[cid] = out_slot;\n"
    "            chunk_comp_bytes[cid] = lit_dst + raw_len;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    uint mflimit = raw_len - 12u;\n"
    "    uint matchlimit = raw_len - 5u;\n"
    "    uint anchor = 0u;\n"
    "    uint pos = 1u;\n"
    "    uint op = 0u;\n"
    "    uint miss_streak = 0u;\n"
    "    if (sgl == 0u) {\n"
    "        uint h0 = (lz4_load32(src, 0u) * 2654435761u) >> 21u;\n"
    "        htab[sg][h0] = 0u;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    while (pos <= mflimit) {\n"
    "        uint p = pos + sgl;\n"
    "        bool valid = (p <= mflimit);\n"
    "        uint b0 = (p < raw_len) ? uint(src[p]) : 0u;\n"
    "        uint bx = (sgl < 3u && pos + 32u + sgl < raw_len) ? uint(src[pos + 32u + sgl]) : 0u;\n"
    "        uint b1 = (sgl < 31u) ? simd_shuffle_down(b0, 1u) : simd_shuffle(bx, 0u);\n"
    "        uint b2 = (sgl < 30u) ? simd_shuffle_down(b0, 2u) : simd_shuffle(bx, sgl - 30u);\n"
    "        uint b3 = (sgl < 29u) ? simd_shuffle_down(b0, 3u) : simd_shuffle(bx, sgl - 29u);\n"
    "        uint v = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);\n"
    "        uint h = (v * 2654435761u) >> 21u;\n"
    "        uint cand = valid ? htab[sg][h] : 0xFFFFFFFFu;\n"
    "        bool ok = valid && (cand != 0xFFFFFFFFu) && (cand < p) &&\n"
    "                  ((p - cand) <= 65535u) && (lz4_load32(src, cand) == v);\n"
    "        uint v_m1 = simd_shuffle_up(v, 1u);\n"
    "        uint v_m4 = simd_shuffle_up(v, 4u);\n"
    "        uint v_m8 = simd_shuffle_up(v, 8u);\n"
    "        if (valid && !ok) {\n"
    "            if (sgl >= 1u && v_m1 == v) { cand = p - 1u; ok = true; }\n"
    "            else if (sgl >= 4u && v_m4 == v) { cand = p - 4u; ok = true; }\n"
    "            else if (sgl >= 8u && v_m8 == v) { cand = p - 8u; ok = true; }\n"
    "        }\n"
    "        uint mask = uint((simd_vote::vote_t)simd_ballot(ok));\n"
    "        if (mask == 0u) {\n"
    "            if (valid) htab[sg][h] = p;\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            miss_streak++;\n"
    "            pos += (miss_streak >= 4u) ? 64u : 32u;\n"
    "            continue;\n"
    "        }\n"
    "        miss_streak = 0u;\n"
    "        uint first = ctz(mask);\n"
    "        if (valid && sgl <= first) htab[sg][h] = p;\n"
    "        uint m_pos = pos + first;\n"
    "        uint m_ref = simd_broadcast(cand, first);\n"
    "        if (sgl == 0u && m_pos > anchor && m_ref > 0u) {\n"
    "            while (m_pos > anchor && m_ref > 0u &&\n"
    "                   src[m_pos - 1u] == src[m_ref - 1u]) {\n"
    "                m_pos--;\n"
    "                m_ref--;\n"
    "            }\n"
    "        }\n"
    "        m_pos = simd_broadcast(m_pos, 0u);\n"
    "        m_ref = simd_broadcast(m_ref, 0u);\n"
    "        uint max_ml = matchlimit - m_pos;\n"
    "        uint ml = 4u;\n"
    "        while (ml < max_ml) {\n"
    "            uint k = ml + sgl;\n"
    "            bool df = (k >= max_ml) || (src[m_pos + k] != src[m_ref + k]);\n"
    "            uint dm = uint((simd_vote::vote_t)simd_ballot(df));\n"
    "            if (dm != 0u) {\n"
    "                ml += ctz(dm);\n"
    "                break;\n"
    "            }\n"
    "            ml += 32u;\n"
    "        }\n"
    "        uint lit_len = m_pos - anchor;\n"
    "        uint lit_dst = 0u;\n"
    "        if (sgl == 0u) {\n"
    "            uint tok_hi = min(lit_len, 15u);\n"
    "            uint tok_lo = min(ml - 4u, 15u);\n"
    "            dst[op++] = uchar((tok_hi << 4u) | tok_lo);\n"
    "            if (lit_len >= 15u) op = lz4_write_ext(dst, op, lit_len - 15u);\n"
    "            lit_dst = op;\n"
    "        }\n"
    "        lit_dst = simd_broadcast(lit_dst, 0u);\n"
    "        for (uint k = sgl; k < lit_len; k += 32u) {\n"
    "            dst[lit_dst + k] = src[anchor + k];\n"
    "        }\n"
    "        if (sgl == 0u) {\n"
    "            op = lit_dst + lit_len;\n"
    "            uint off16 = m_pos - m_ref;\n"
    "            dst[op++] = uchar(off16 & 0xFFu);\n"
    "            dst[op++] = uchar((off16 >> 8u) & 0xFFu);\n"
    "            if (ml - 4u >= 15u) op = lz4_write_ext(dst, op, (ml - 4u) - 15u);\n"
    "            uint nxt = m_pos + ml;\n"
    "            if (nxt <= mflimit && nxt >= 2u) {\n"
    "                uint hp = (lz4_load32(src, nxt - 2u) * 2654435761u) >> 21u;\n"
    "                htab[sg][hp] = nxt - 2u;\n"
    "            }\n"
    "        }\n"
    "        op = simd_broadcast(op, 0u);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        anchor = m_pos + ml;\n"
    "        pos = anchor;\n"
    "    }\n"
    "    uint last_lit = raw_len - anchor;\n"
    "    uint last_dst = 0u;\n"
    "    if (sgl == 0u) {\n"
    "        uint tok_hi = min(last_lit, 15u);\n"
    "        dst[op++] = uchar(tok_hi << 4u);\n"
    "        if (last_lit >= 15u) op = lz4_write_ext(dst, op, last_lit - 15u);\n"
    "        last_dst = op;\n"
    "    }\n"
    "    last_dst = simd_broadcast(last_dst, 0u);\n"
    "    for (uint k = sgl; k < last_lit; k += 32u) {\n"
    "        dst[last_dst + k] = src[anchor + k];\n"
    "    }\n"
    "    if (sgl == 0u) {\n"
    "        chunk_offsets[cid] = out_slot;\n"
    "        chunk_comp_bytes[cid] = last_dst + last_lit;\n"
    "    }\n"
    "}\n"
    "\n"
    "// 32-thread SIMDgroup-per-chunk coalesced LZ4 raw block decompressor\n"
    "// (8 simdgroups/TG, zero TG SRAM, 128B/step packed_uchar4, conditional barrier).\n"
    "kernel void codec_lz4_decompress(\n"
    "    const device uchar *comp_all [[buffer(0)]],\n"
    "    const device ulong *chunk_offsets [[buffer(1)]],\n"
    "    const device uint *chunk_comp_bytes [[buffer(2)]],\n"
    "    device uchar *dst_all [[buffer(3)]],\n"
    "    device atomic_uint *err_out [[buffer(4)]],\n"
    "    constant Lz4P &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    uint cid = P.start_chunk + tgid * P.nsg_per_tg + sg;\n"
    "    if (cid >= P.end_chunk) return;\n"
    "    ulong raw_off = (ulong)cid * (ulong)P.chunk_size;\n"
    "    uint raw_len = uint(min((ulong)P.chunk_size, P.raw_bytes - raw_off));\n"
    "    ulong coff = chunk_offsets[cid];\n"
    "    ulong clen64 = ulong(chunk_comp_bytes[cid]);\n"
    "    if (coff > P.comp_cap || clen64 > P.comp_cap - coff) {\n"
    "        if (sgl == 0u) atomic_store_explicit(err_out, 1u, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    uint clen = uint(clen64);\n"
    "    if (raw_len == 0u) {\n"
    "        if (clen != 0u && sgl == 0u)\n"
    "            atomic_store_explicit(err_out, 1u, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    if (clen == 0u) {\n"
    "        if (sgl == 0u) atomic_store_explicit(err_out, 1u, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    const device uchar *src = comp_all + coff;\n"
    "    device uchar *dst = dst_all + raw_off;\n"
    "    uint ip = 0u;\n"
    "    uint op = 0u;\n"
    "    for (;;) {\n"
    "        uint lit_src = 0u;\n"
    "        uint lit_len = 0u;\n"
    "        uint match_off = 0u;\n"
    "        uint match_len = 0u;\n"
    "        uint state = 0u; // 0=continue, 1=done, 2=err\n"
    "        if (sgl == 0u) {\n"
    "            if (ip >= clen) {\n"
    "                state = 2u;\n"
    "            } else {\n"
    "                uint tok = uint(src[ip++]);\n"
    "                lit_len = tok >> 4u;\n"
    "                uint rem_out = raw_len - op;\n"
    "                if (lit_len > rem_out) {\n"
    "                    state = 2u;\n"
    "                } else if (lit_len == 15u) {\n"
    "                    uint b = 255u;\n"
    "                    while (b == 255u) {\n"
    "                        if (ip >= clen) { state = 2u; break; }\n"
    "                        b = uint(src[ip++]);\n"
    "                        if (b > rem_out - lit_len) { state = 2u; break; }\n"
    "                        lit_len += b;\n"
    "                    }\n"
    "                }\n"
    "                if (state == 0u) {\n"
    "                    if (lit_len > clen - ip) {\n"
    "                        state = 2u;\n"
    "                    } else {\n"
    "                        lit_src = ip;\n"
    "                        ip += lit_len;\n"
    "                        uint op_after_lit = op + lit_len;\n"
    "                        if (ip == clen) {\n"
    "                            state = (op_after_lit == raw_len) ? 1u : 2u;\n"
    "                        } else if (clen - ip < 2u) {\n"
    "                            state = 2u;\n"
    "                        } else {\n"
    "                            match_off = uint(src[ip]) | (uint(src[ip + 1u]) << 8u);\n"
    "                            ip += 2u;\n"
    "                            if (match_off == 0u || match_off > op_after_lit) {\n"
    "                                state = 2u;\n"
    "                            } else {\n"
    "                                uint m_rem = raw_len - op_after_lit;\n"
    "                                match_len = (tok & 0x0Fu) + 4u;\n"
    "                                if (match_len > m_rem) {\n"
    "                                    state = 2u;\n"
    "                                } else if ((tok & 0x0Fu) == 15u) {\n"
    "                                    uint b = 255u;\n"
    "                                    while (b == 255u) {\n"
    "                                        if (ip >= clen) { state = 2u; break; }\n"
    "                                        b = uint(src[ip++]);\n"
    "                                        if (b > m_rem - match_len) { state = 2u; break; }\n"
    "                                        match_len += b;\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        uint4 meta = simd_broadcast(uint4(lit_src, lit_len, (state << 24u) | match_off, match_len), 0u);\n"
    "        lit_src = meta.x;\n"
    "        lit_len = meta.y;\n"
    "        state = meta.z >> 24u;\n"
    "        match_off = meta.z & 0x00FFFFFFu;\n"
    "        match_len = meta.w;\n"
    "        if (state == 2u) {\n"
    "            if (sgl == 0u) atomic_store_explicit(err_out, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        if (lit_len > 0u) {\n"
    "            if (lit_len >= 16u) {\n"
    "                uint lq = lit_len >> 2u;\n"
    "                for (uint k = sgl; k < lq; k += 32u) {\n"
    "                    *(device packed_uchar4 *)(dst + op + k * 4u) =\n"
    "                        *(const device packed_uchar4 *)(src + lit_src + k * 4u);\n"
    "                }\n"
    "                uint lt = lq << 2u;\n"
    "                if (lt + sgl < lit_len) dst[op + lt + sgl] = src[lit_src + lt + sgl];\n"
    "            } else if (sgl < lit_len) {\n"
    "                dst[op + sgl] = src[lit_src + sgl];\n"
    "            }\n"
    "            op += lit_len;\n"
    "        }\n"
    "        if (state == 1u) return;\n"
    "        if (lit_len > 0u && match_off < lit_len) {\n"
    "            simdgroup_barrier(mem_flags::mem_device);\n"
    "        }\n"
    "        if (match_off >= match_len) {\n"
    "            if (match_len >= 16u) {\n"
    "                uint mq = match_len >> 2u;\n"
    "                for (uint k = sgl; k < mq; k += 32u) {\n"
    "                    *(device packed_uchar4 *)(dst + op + k * 4u) =\n"
    "                        *(const device packed_uchar4 *)(dst + op - match_off + k * 4u);\n"
    "                }\n"
    "                uint mt = mq << 2u;\n"
    "                if (mt + sgl < match_len) dst[op + mt + sgl] = dst[op - match_off + mt + sgl];\n"
    "            } else if (sgl < match_len) {\n"
    "                dst[op + sgl] = dst[op - match_off + sgl];\n"
    "            }\n"
    "        } else if (match_off >= 128u) {\n"
    "            for (uint k = 0u; k < match_len; k += 128u) {\n"
    "                uint rem = match_len - k;\n"
    "                uint step = min(rem, 128u);\n"
    "                uint sq = step >> 2u;\n"
    "                if (sgl < sq) {\n"
    "                    *(device packed_uchar4 *)(dst + op + k + sgl * 4u) =\n"
    "                        *(const device packed_uchar4 *)(dst + op - match_off + k + sgl * 4u);\n"
    "                }\n"
    "                uint st = sq << 2u;\n"
    "                if (st + sgl < step) dst[op + k + st + sgl] = dst[op - match_off + k + st + sgl];\n"
    "                simdgroup_barrier(mem_flags::mem_device);\n"
    "            }\n"
    "        } else if (match_off >= 32u) {\n"
    "            for (uint k = 0u; k < match_len; k += 32u) {\n"
    "                if (k + sgl < match_len) {\n"
    "                    dst[op + k + sgl] = dst[op - match_off + k + sgl];\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_device);\n"
    "            }\n"
    "        } else if (match_off == 1u) {\n"
    "            uchar v = dst[op - 1u];\n"
    "            if (match_len >= 16u) {\n"
    "                packed_uchar4 v4 = packed_uchar4(v, v, v, v);\n"
    "                uint mq = match_len >> 2u;\n"
    "                for (uint k = sgl; k < mq; k += 32u) {\n"
    "                    *(device packed_uchar4 *)(dst + op + k * 4u) = v4;\n"
    "                }\n"
    "                uint mt = mq << 2u;\n"
    "                if (mt + sgl < match_len) dst[op + mt + sgl] = v;\n"
    "            } else if (sgl < match_len) {\n"
    "                dst[op + sgl] = v;\n"
    "            }\n"
    "        } else {\n"
    "            uint pat = (sgl < match_off) ? uint(dst[op - match_off + sgl]) : 0u;\n"
    "            for (uint k = 0u; k < match_len; k += 32u) {\n"
    "                uint idx = (k + sgl) % match_off;\n"
    "                uint val = simd_shuffle(pat, idx);\n"
    "                if (k + sgl < match_len) dst[op + k + sgl] = uchar(val);\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_device);\n"
    "        op += match_len;\n"
    "    }\n"
    "}\n";

static NSString *const kCodecMslPartC = @
    "\n"
    "// --- Columnar Vertical Bit-Packing, Delta-FOR, & Parquet BSS Kernels ---\n"
    "static inline void bp_pack_simd(uint4 v, uint bw, uint sgl,\n"
    "                                device uchar *dst_bytes) {\n"
    "    if (bw == 0u) return;\n"
    "    uint mask = (bw == 32u) ? 0xFFFFFFFFu : ((1u << bw) - 1u);\n"
    "    v &= mask;\n"
    "    if (bw == 32u) {\n"
    "        device uint *o = (device uint *)(dst_bytes + sgl * 16u);\n"
    "        o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;\n"
    "        return;\n"
    "    }\n"
    "    uint bit_lo = sgl * 32u;\n"
    "    uint g0 = (sgl < bw) ? (bit_lo / bw) : 0u;\n"
    "    uint max_span = (31u / bw) + 2u;\n"
    "    uint4 acc = uint4(0u);\n"
    "    for (uint step = 0u; step < max_span; step++) {\n"
    "        uint g = min(g0 + step, 31u);\n"
    "        uint4 vg = simd_shuffle(v, g);\n"
    "        if (sgl < bw && g0 + step < 32u) {\n"
    "            uint pos = g * bw;\n"
    "            if (pos + bw > bit_lo && pos < bit_lo + 32u) {\n"
    "                if (pos >= bit_lo) acc |= (vg << (pos - bit_lo));\n"
    "                else               acc |= (vg >> (bit_lo - pos));\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (sgl < bw) {\n"
    "        device uint *o = (device uint *)(dst_bytes + sgl * 16u);\n"
    "        o[0] = acc.x; o[1] = acc.y; o[2] = acc.z; o[3] = acc.w;\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline uint4 bp_unpack_simd(const device uchar *src_bytes,\n"
    "                                   uint bw, uint sgl) {\n"
    "    if (bw == 0u) return uint4(0u);\n"
    "    if (bw == 32u) {\n"
    "        const device uint *p = (const device uint *)(src_bytes + sgl * 16u);\n"
    "        return uint4(p[0], p[1], p[2], p[3]);\n"
    "    }\n"
    "    uint4 pw = uint4(0u);\n"
    "    if (sgl < bw) {\n"
    "        const device uint *p = (const device uint *)(src_bytes + sgl * 16u);\n"
    "        pw = uint4(p[0], p[1], p[2], p[3]);\n"
    "    }\n"
    "    uint bit_pos = sgl * bw;\n"
    "    uint w0 = bit_pos >> 5u;\n"
    "    uint b_off = bit_pos & 31u;\n"
    "    uint4 lo = simd_shuffle(pw, w0);\n"
    "    uint4 hi = simd_shuffle(pw, min(w0 + 1u, 31u));\n"
    "    uint4 res = lo >> b_off;\n"
    "    if (b_off + bw > 32u) res |= (hi << (32u - b_off));\n"
    "    return res & ((1u << bw) - 1u);\n"
    "}\n"
    "\n"
    "kernel void codec_bitpack_encode(\n"
    "    const device uint *src [[buffer(0)]],\n"
    "    device uchar *packed [[buffer(1)]],\n"
    "    constant BpP &P [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    ulong blk = P.start_blk + (ulong)tgid * 4ul + (ulong)sg;\n"
    "    if (blk >= P.end_blk) return;\n"
    "    ulong base = blk * 128ul + (ulong)sgl * 4ul;\n"
    "    uint4 v = uint4(0u);\n"
    "    if (base + 4ul <= P.n_elems) {\n"
    "        v = uint4(src[base], src[base + 1ul], src[base + 2ul], src[base + 3ul]);\n"
    "    } else {\n"
    "        if (base + 0ul < P.n_elems) v.x = src[base + 0ul];\n"
    "        if (base + 1ul < P.n_elems) v.y = src[base + 1ul];\n"
    "        if (base + 2ul < P.n_elems) v.z = src[base + 2ul];\n"
    "        if (base + 3ul < P.n_elems) v.w = src[base + 3ul];\n"
    "    }\n"
    "    bp_pack_simd(v, P.bit_width, sgl, packed + blk * (ulong)P.bit_width * 16ul);\n"
    "}\n"
    "\n"
    "kernel void codec_bitpack_decode(\n"
    "    const device uchar *packed [[buffer(0)]],\n"
    "    device uint *dst [[buffer(1)]],\n"
    "    constant BpP &P [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    ulong blk = P.start_blk + (ulong)tgid * 4ul + (ulong)sg;\n"
    "    if (blk >= P.end_blk) return;\n"
    "    uint4 v = bp_unpack_simd(packed + blk * (ulong)P.bit_width * 16ul,\n"
    "                             P.bit_width, sgl);\n"
    "    ulong base = blk * 128ul + (ulong)sgl * 4ul;\n"
    "    if (base + 4ul <= P.n_elems) {\n"
    "        dst[base + 0ul] = v.x;\n"
    "        dst[base + 1ul] = v.y;\n"
    "        dst[base + 2ul] = v.z;\n"
    "        dst[base + 3ul] = v.w;\n"
    "    } else {\n"
    "        if (base + 0ul < P.n_elems) dst[base + 0ul] = v.x;\n"
    "        if (base + 1ul < P.n_elems) dst[base + 1ul] = v.y;\n"
    "        if (base + 2ul < P.n_elems) dst[base + 2ul] = v.z;\n"
    "        if (base + 3ul < P.n_elems) dst[base + 3ul] = v.w;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void codec_dfor_meta(\n"
    "    const device uint *src [[buffer(0)]],\n"
    "    device DforBlock *blocks [[buffer(1)]],\n"
    "    constant DforP &P [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    ulong blk = P.start_blk + (ulong)tgid * 4ul + (ulong)sg;\n"
    "    if (blk >= P.end_blk) return;\n"
    "    ulong b0 = blk * 128ul;\n"
    "    uint cnt = uint(min(128ul, P.n_elems - b0));\n"
    "    uint base_val = src[b0];\n"
    "    if (cnt <= 1u) {\n"
    "        if (sgl == 0u) {\n"
    "            blocks[blk].byte_offset = 0ul;\n"
    "            blocks[blk].base = base_val;\n"
    "            blocks[blk].min_delta = 0u;\n"
    "            blocks[blk].bit_width = 0u;\n"
    "            blocks[blk].elem_count = cnt;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    uint mn = 0xFFFFFFFFu;\n"
    "    uint mx = 0u;\n"
    "    uint i0 = sgl * 4u;\n"
    "    for (uint k = 0u; k < 4u; k++) {\n"
    "        uint idx = i0 + k;\n"
    "        if (idx >= 1u && idx < cnt) {\n"
    "            uint d = src[b0 + idx] - src[b0 + idx - 1u];\n"
    "            mn = min(mn, d);\n"
    "            mx = max(mx, d);\n"
    "        }\n"
    "    }\n"
    "    mn = simd_min(mn);\n"
    "    mx = simd_max(mx);\n"
    "    if (sgl == 0u) {\n"
    "        uint span = mx - mn;\n"
    "        uint bw = (span == 0u) ? 0u : (32u - clz(span));\n"
    "        blocks[blk].byte_offset = 0ul;\n"
    "        blocks[blk].base = base_val;\n"
    "        blocks[blk].min_delta = mn;\n"
    "        blocks[blk].bit_width = bw;\n"
    "        blocks[blk].elem_count = cnt;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void codec_dfor_scan_chunks(\n"
    "    device DforBlock *blocks [[buffer(0)]],\n"
    "    device ulong *chunk_sums [[buffer(1)]],\n"
    "    constant DforP &P [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup ulong sm[256];\n"
    "    ulong idx = (ulong)tgid * 256ul + (ulong)lid;\n"
    "    ulong val = (idx < P.n_blocks) ? ulong(blocks[idx].bit_width) * 16ul : 0ul;\n"
    "    sm[lid] = val;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint off = 1u; off < 256u; off <<= 1u) {\n"
    "        ulong add = (lid >= off) ? sm[lid - off] : 0ul;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        sm[lid] += add;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (idx < P.n_blocks) blocks[idx].byte_offset = sm[lid] - val;\n"
    "    if (lid == 255u) chunk_sums[tgid] = sm[255];\n"
    "}\n"
    "\n"
    "kernel void codec_dfor_scan_global(\n"
    "    device ulong *chunk_sums [[buffer(0)]],\n"
    "    device ulong *total_out [[buffer(1)]],\n"
    "    constant DforP &P [[buffer(2)]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    if (lid != 0u) return;\n"
    "    ulong acc = 0ul;\n"
    "    for (uint i = 0u; i < P.n_scan_chunks; i++) {\n"
    "        ulong v = chunk_sums[i];\n"
    "        chunk_sums[i] = acc;\n"
    "        acc += v;\n"
    "    }\n"
    "    total_out[0] = acc;\n"
    "}\n"
    "\n"
    "kernel void codec_dfor_scan_add(\n"
    "    device DforBlock *blocks [[buffer(0)]],\n"
    "    const device ulong *chunk_sums [[buffer(1)]],\n"
    "    constant DforP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if ((ulong)gid >= P.n_blocks) return;\n"
    "    blocks[gid].byte_offset += chunk_sums[gid >> 8u];\n"
    "}\n"
    "\n"
    "kernel void codec_dfor_pack(\n"
    "    const device uint *src [[buffer(0)]],\n"
    "    const device DforBlock *blocks [[buffer(1)]],\n"
    "    device uchar *payload [[buffer(2)]],\n"
    "    constant DforP &P [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    ulong blk = P.start_blk + (ulong)tgid * 4ul + (ulong)sg;\n"
    "    if (blk >= P.end_blk) return;\n"
    "    DforBlock meta = blocks[blk];\n"
    "    if (meta.bit_width == 0u) return;\n"
    "    ulong b0 = blk * 128ul;\n"
    "    uint cnt = meta.elem_count;\n"
    "    uint mn = meta.min_delta;\n"
    "    uint i0 = sgl * 4u;\n"
    "    uint4 adj = uint4(0u);\n"
    "    if (i0 + 0u >= 1u && i0 + 0u < cnt) adj.x = (src[b0 + i0 + 0u] - src[b0 + i0 - 1u]) - mn;\n"
    "    if (i0 + 1u >= 1u && i0 + 1u < cnt) adj.y = (src[b0 + i0 + 1u] - src[b0 + i0 + 0u]) - mn;\n"
    "    if (i0 + 2u >= 1u && i0 + 2u < cnt) adj.z = (src[b0 + i0 + 2u] - src[b0 + i0 + 1u]) - mn;\n"
    "    if (i0 + 3u >= 1u && i0 + 3u < cnt) adj.w = (src[b0 + i0 + 3u] - src[b0 + i0 + 2u]) - mn;\n"
    "    bp_pack_simd(adj, meta.bit_width, sgl, payload + meta.byte_offset);\n"
    "}\n"
    "\n"
    "kernel void codec_dfor_decode(\n"
    "    const device DforBlock *blocks [[buffer(0)]],\n"
    "    const device uchar *payload [[buffer(1)]],\n"
    "    device uint *dst [[buffer(2)]],\n"
    "    device atomic_uint *err_out [[buffer(3)]],\n"
    "    constant DforP &P [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    ulong blk = P.start_blk + (ulong)tgid * 4ul + (ulong)sg;\n"
    "    if (blk >= P.end_blk) return;\n"
    "    ulong b0 = blk * 128ul;\n"
    "    uint expect_cnt = uint(min(128ul, P.n_elems - b0));\n"
    "    DforBlock meta = blocks[blk];\n"
    "    ulong need = ulong(meta.bit_width) * 16ul;\n"
    "    if (meta.elem_count != expect_cnt || meta.bit_width > 32u ||\n"
    "        meta.byte_offset > P.payload_bytes ||\n"
    "        need > P.payload_bytes - meta.byte_offset) {\n"
    "        if (sgl == 0u) atomic_store_explicit(err_out, 1u, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    uint4 adj = (meta.bit_width > 0u)\n"
    "        ? bp_unpack_simd(payload + meta.byte_offset, meta.bit_width, sgl)\n"
    "        : uint4(0u);\n"
    "    uint4 inc = adj + meta.min_delta;\n"
    "    if (sgl == 0u) inc.x = meta.base;\n"
    "    uint p0 = inc.x;\n"
    "    uint p1 = p0 + inc.y;\n"
    "    uint p2 = p1 + inc.z;\n"
    "    uint p3 = p2 + inc.w;\n"
    "    uint carry = simd_prefix_exclusive_sum(p3);\n"
    "    uint4 outv = uint4(p0 + carry, p1 + carry, p2 + carry, p3 + carry);\n"
    "    ulong base = b0 + (ulong)sgl * 4ul;\n"
    "    if (base + 4ul <= P.n_elems) {\n"
    "        dst[base + 0ul] = outv.x;\n"
    "        dst[base + 1ul] = outv.y;\n"
    "        dst[base + 2ul] = outv.z;\n"
    "        dst[base + 3ul] = outv.w;\n"
    "    } else {\n"
    "        if (base + 0ul < P.n_elems) dst[base + 0ul] = outv.x;\n"
    "        if (base + 1ul < P.n_elems) dst[base + 1ul] = outv.y;\n"
    "        if (base + 2ul < P.n_elems) dst[base + 2ul] = outv.z;\n"
    "        if (base + 3ul < P.n_elems) dst[base + 3ul] = outv.w;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void codec_bss_enc_f32_aligned(\n"
    "    const device uint4 *src [[buffer(0)]],\n"
    "    device uint *dst [[buffer(1)]],\n"
    "    constant BssP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong g = (P.start_elem >> 2ul) + (ulong)gid;\n"
    "    if (g >= (P.end_elem >> 2ul)) return;\n"
    "    ulong sw = P.n_elems >> 2ul;\n"
    "    uint4 v = src[g];\n"
    "    uint s0 = (v.x & 0xFFu) | ((v.y & 0xFFu) << 8u) |\n"
    "              ((v.z & 0xFFu) << 16u) | ((v.w & 0xFFu) << 24u);\n"
    "    uint s1 = ((v.x >> 8u) & 0xFFu) | (((v.y >> 8u) & 0xFFu) << 8u) |\n"
    "              (((v.z >> 8u) & 0xFFu) << 16u) | (((v.w >> 8u) & 0xFFu) << 24u);\n"
    "    uint s2 = ((v.x >> 16u) & 0xFFu) | (((v.y >> 16u) & 0xFFu) << 8u) |\n"
    "              (((v.z >> 16u) & 0xFFu) << 16u) | (((v.w >> 16u) & 0xFFu) << 24u);\n"
    "    uint s3 = ((v.x >> 24u) & 0xFFu) | (((v.y >> 24u) & 0xFFu) << 8u) |\n"
    "              (((v.z >> 24u) & 0xFFu) << 16u) | (((v.w >> 24u) & 0xFFu) << 24u);\n"
    "    dst[0ul * sw + g] = s0;\n"
    "    dst[1ul * sw + g] = s1;\n"
    "    dst[2ul * sw + g] = s2;\n"
    "    dst[3ul * sw + g] = s3;\n"
    "}\n"
    "\n"
    "kernel void codec_bss_dec_f32_aligned(\n"
    "    const device uint *src [[buffer(0)]],\n"
    "    device uint4 *dst [[buffer(1)]],\n"
    "    constant BssP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong g = (P.start_elem >> 2ul) + (ulong)gid;\n"
    "    if (g >= (P.end_elem >> 2ul)) return;\n"
    "    ulong sw = P.n_elems >> 2ul;\n"
    "    uint s0 = src[0ul * sw + g];\n"
    "    uint s1 = src[1ul * sw + g];\n"
    "    uint s2 = src[2ul * sw + g];\n"
    "    uint s3 = src[3ul * sw + g];\n"
    "    uint v0 = (s0 & 0xFFu) | ((s1 & 0xFFu) << 8u) |\n"
    "              ((s2 & 0xFFu) << 16u) | ((s3 & 0xFFu) << 24u);\n"
    "    uint v1 = ((s0 >> 8u) & 0xFFu) | (((s1 >> 8u) & 0xFFu) << 8u) |\n"
    "              (((s2 >> 8u) & 0xFFu) << 16u) | (((s3 >> 8u) & 0xFFu) << 24u);\n"
    "    uint v2 = ((s0 >> 16u) & 0xFFu) | (((s1 >> 16u) & 0xFFu) << 8u) |\n"
    "              (((s2 >> 16u) & 0xFFu) << 16u) | (((s3 >> 16u) & 0xFFu) << 24u);\n"
    "    uint v3 = ((s0 >> 24u) & 0xFFu) | (((s1 >> 24u) & 0xFFu) << 8u) |\n"
    "              (((s2 >> 24u) & 0xFFu) << 16u) | (((s3 >> 24u) & 0xFFu) << 24u);\n"
    "    dst[g] = uint4(v0, v1, v2, v3);\n"
    "}\n"
    "\n"
    "kernel void codec_bss_enc_f32_bytes(\n"
    "    const device uchar *src [[buffer(0)]],\n"
    "    device uchar *dst [[buffer(1)]],\n"
    "    constant BssP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong i = P.start_elem + (ulong)gid;\n"
    "    if (i >= P.end_elem) return;\n"
    "    ulong n = P.n_elems;\n"
    "    ulong s = i * 4ul;\n"
    "    dst[0ul * n + i] = src[s + 0ul];\n"
    "    dst[1ul * n + i] = src[s + 1ul];\n"
    "    dst[2ul * n + i] = src[s + 2ul];\n"
    "    dst[3ul * n + i] = src[s + 3ul];\n"
    "}\n"
    "\n"
    "kernel void codec_bss_dec_f32_bytes(\n"
    "    const device uchar *src [[buffer(0)]],\n"
    "    device uchar *dst [[buffer(1)]],\n"
    "    constant BssP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong i = P.start_elem + (ulong)gid;\n"
    "    if (i >= P.end_elem) return;\n"
    "    ulong n = P.n_elems;\n"
    "    ulong d = i * 4ul;\n"
    "    dst[d + 0ul] = src[0ul * n + i];\n"
    "    dst[d + 1ul] = src[1ul * n + i];\n"
    "    dst[d + 2ul] = src[2ul * n + i];\n"
    "    dst[d + 3ul] = src[3ul * n + i];\n"
    "}\n"
    "\n"
    "kernel void codec_bss_enc_f64_aligned(\n"
    "    const device uint4 *src [[buffer(0)]],\n"
    "    device uint *dst [[buffer(1)]],\n"
    "    constant BssP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong g = (P.start_elem >> 2ul) + (ulong)gid;\n"
    "    if (g >= (P.end_elem >> 2ul)) return;\n"
    "    ulong sw = P.n_elems >> 2ul;\n"
    "    uint4 a = src[g * 2ul + 0ul];\n"
    "    uint4 b = src[g * 2ul + 1ul];\n"
    "    uint lo0 = a.x, hi0 = a.y, lo1 = a.z, hi1 = a.w;\n"
    "    uint lo2 = b.x, hi2 = b.y, lo3 = b.z, hi3 = b.w;\n"
    "    dst[0ul * sw + g] = (lo0 & 0xFFu) | ((lo1 & 0xFFu) << 8u) |\n"
    "                        ((lo2 & 0xFFu) << 16u) | ((lo3 & 0xFFu) << 24u);\n"
    "    dst[1ul * sw + g] = ((lo0 >> 8u) & 0xFFu) | (((lo1 >> 8u) & 0xFFu) << 8u) |\n"
    "                        (((lo2 >> 8u) & 0xFFu) << 16u) | (((lo3 >> 8u) & 0xFFu) << 24u);\n"
    "    dst[2ul * sw + g] = ((lo0 >> 16u) & 0xFFu) | (((lo1 >> 16u) & 0xFFu) << 8u) |\n"
    "                        (((lo2 >> 16u) & 0xFFu) << 16u) | (((lo3 >> 16u) & 0xFFu) << 24u);\n"
    "    dst[3ul * sw + g] = ((lo0 >> 24u) & 0xFFu) | (((lo1 >> 24u) & 0xFFu) << 8u) |\n"
    "                        (((lo2 >> 24u) & 0xFFu) << 16u) | (((lo3 >> 24u) & 0xFFu) << 24u);\n"
    "    dst[4ul * sw + g] = (hi0 & 0xFFu) | ((hi1 & 0xFFu) << 8u) |\n"
    "                        ((hi2 & 0xFFu) << 16u) | ((hi3 & 0xFFu) << 24u);\n"
    "    dst[5ul * sw + g] = ((hi0 >> 8u) & 0xFFu) | (((hi1 >> 8u) & 0xFFu) << 8u) |\n"
    "                        (((hi2 >> 8u) & 0xFFu) << 16u) | (((hi3 >> 8u) & 0xFFu) << 24u);\n"
    "    dst[6ul * sw + g] = ((hi0 >> 16u) & 0xFFu) | (((hi1 >> 16u) & 0xFFu) << 8u) |\n"
    "                        (((hi2 >> 16u) & 0xFFu) << 16u) | (((hi3 >> 16u) & 0xFFu) << 24u);\n"
    "    dst[7ul * sw + g] = ((hi0 >> 24u) & 0xFFu) | (((hi1 >> 24u) & 0xFFu) << 8u) |\n"
    "                        (((hi2 >> 24u) & 0xFFu) << 16u) | (((hi3 >> 24u) & 0xFFu) << 24u);\n"
    "}\n"
    "\n"
    "kernel void codec_bss_dec_f64_aligned(\n"
    "    const device uint *src [[buffer(0)]],\n"
    "    device uint4 *dst [[buffer(1)]],\n"
    "    constant BssP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong g = (P.start_elem >> 2ul) + (ulong)gid;\n"
    "    if (g >= (P.end_elem >> 2ul)) return;\n"
    "    ulong sw = P.n_elems >> 2ul;\n"
    "    uint s0 = src[0ul * sw + g], s1 = src[1ul * sw + g];\n"
    "    uint s2 = src[2ul * sw + g], s3 = src[3ul * sw + g];\n"
    "    uint s4 = src[4ul * sw + g], s5 = src[5ul * sw + g];\n"
    "    uint s6 = src[6ul * sw + g], s7 = src[7ul * sw + g];\n"
    "    uint lo0 = (s0 & 0xFFu) | ((s1 & 0xFFu) << 8u) | ((s2 & 0xFFu) << 16u) | ((s3 & 0xFFu) << 24u);\n"
    "    uint lo1 = ((s0 >> 8u) & 0xFFu) | (((s1 >> 8u) & 0xFFu) << 8u) | (((s2 >> 8u) & 0xFFu) << 16u) | (((s3 >> 8u) & 0xFFu) << 24u);\n"
    "    uint lo2 = ((s0 >> 16u) & 0xFFu) | (((s1 >> 16u) & 0xFFu) << 8u) | (((s2 >> 16u) & 0xFFu) << 16u) | (((s3 >> 16u) & 0xFFu) << 24u);\n"
    "    uint lo3 = ((s0 >> 24u) & 0xFFu) | (((s1 >> 24u) & 0xFFu) << 8u) | (((s2 >> 24u) & 0xFFu) << 16u) | (((s3 >> 24u) & 0xFFu) << 24u);\n"
    "    uint hi0 = (s4 & 0xFFu) | ((s5 & 0xFFu) << 8u) | ((s6 & 0xFFu) << 16u) | ((s7 & 0xFFu) << 24u);\n"
    "    uint hi1 = ((s4 >> 8u) & 0xFFu) | (((s5 >> 8u) & 0xFFu) << 8u) | (((s6 >> 8u) & 0xFFu) << 16u) | (((s7 >> 8u) & 0xFFu) << 24u);\n"
    "    uint hi2 = ((s4 >> 16u) & 0xFFu) | (((s5 >> 16u) & 0xFFu) << 8u) | (((s6 >> 16u) & 0xFFu) << 16u) | (((s7 >> 16u) & 0xFFu) << 24u);\n"
    "    uint hi3 = ((s4 >> 24u) & 0xFFu) | (((s5 >> 24u) & 0xFFu) << 8u) | (((s6 >> 24u) & 0xFFu) << 16u) | (((s7 >> 24u) & 0xFFu) << 24u);\n"
    "    dst[g * 2ul + 0ul] = uint4(lo0, hi0, lo1, hi1);\n"
    "    dst[g * 2ul + 1ul] = uint4(lo2, hi2, lo3, hi3);\n"
    "}\n"
    "\n"
    "kernel void codec_bss_enc_f64_bytes(\n"
    "    const device uchar *src [[buffer(0)]],\n"
    "    device uchar *dst [[buffer(1)]],\n"
    "    constant BssP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong i = P.start_elem + (ulong)gid;\n"
    "    if (i >= P.end_elem) return;\n"
    "    ulong n = P.n_elems;\n"
    "    ulong s = i * 8ul;\n"
    "    for (ulong k = 0ul; k < 8ul; k++) dst[k * n + i] = src[s + k];\n"
    "}\n"
    "\n"
    "kernel void codec_bss_dec_f64_bytes(\n"
    "    const device uchar *src [[buffer(0)]],\n"
    "    device uchar *dst [[buffer(1)]],\n"
    "    constant BssP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong i = P.start_elem + (ulong)gid;\n"
    "    if (i >= P.end_elem) return;\n"
    "    ulong n = P.n_elems;\n"
    "    ulong d = i * 8ul;\n"
    "    for (ulong k = 0ul; k < 8ul; k++) dst[d + k] = src[k * n + i];\n"
    "}\n"
    "\n"
    "kernel void codec_zero_u32(device uint *out [[buffer(0)]],\n"
    "                           uint lid [[thread_index_in_threadgroup]]) {\n"
    "    if (lid == 0u) out[0] = 0u;\n"
    "}\n"
    "\n"
    "kernel void codec_sum_u32_to_u64(\n"
    "    const device uint *vals [[buffer(0)]],\n"
    "    device ulong *out [[buffer(1)]],\n"
    "    constant uint &n [[buffer(2)]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint tg_sz [[threads_per_threadgroup]]) {\n"
    "    threadgroup ulong sm[256];\n"
    "    ulong acc = 0ul;\n"
    "    for (uint i = lid; i < n; i += tg_sz) acc += ulong(vals[i]);\n"
    "    sm[lid] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = tg_sz >> 1u; s > 0u; s >>= 1u) {\n"
    "        if (lid < s) sm[lid] += sm[lid + s];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (lid == 0u) out[0] = sm[0];\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Compiled Pipeline Cache with ARC Cleanup on Partial Failure
// ---------------------------------------------------------------------------

typedef struct codec_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> crc_lut; // 4 x 256 uint32_t Castagnoli tables (4 KiB)
    id<MTLComputePipelineState> crc32c_part;
    id<MTLComputePipelineState> crc32c_combine;
    id<MTLComputePipelineState> blake3_leaf64;
    id<MTLComputePipelineState> blake3_reduce64;
    id<MTLComputePipelineState> lz4_comp_64k;
    id<MTLComputePipelineState> lz4_comp_256k;
    id<MTLComputePipelineState> lz4_decomp;
    id<MTLComputePipelineState> bp_enc;
    id<MTLComputePipelineState> bp_dec;
    id<MTLComputePipelineState> dfor_meta;
    id<MTLComputePipelineState> dfor_scan_chunks;
    id<MTLComputePipelineState> dfor_scan_global;
    id<MTLComputePipelineState> dfor_scan_add;
    id<MTLComputePipelineState> dfor_pack;
    id<MTLComputePipelineState> dfor_dec;
    id<MTLComputePipelineState> bss_enc_f32_aligned;
    id<MTLComputePipelineState> bss_dec_f32_aligned;
    id<MTLComputePipelineState> bss_enc_f32_bytes;
    id<MTLComputePipelineState> bss_dec_f32_bytes;
    id<MTLComputePipelineState> bss_enc_f64_aligned;
    id<MTLComputePipelineState> bss_dec_f64_aligned;
    id<MTLComputePipelineState> bss_enc_f64_bytes;
    id<MTLComputePipelineState> bss_dec_f64_bytes;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> sum_u32_to_u64;
    struct codec_gpu_cache *next;
} codec_gpu_cache;

static pthread_mutex_t g_codec_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static codec_gpu_cache *g_codec_cache_head = NULL;

static void clear_codec_cache(codec_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->dev = nil;
    c->lib = nil;
    c->crc_lut = nil;
    c->crc32c_part = nil;
    c->crc32c_combine = nil;
    c->blake3_leaf64 = nil;
    c->blake3_reduce64 = nil;
    c->lz4_comp_64k = nil;
    c->lz4_comp_256k = nil;
    c->lz4_decomp = nil;
    c->bp_enc = nil;
    c->bp_dec = nil;
    c->dfor_meta = nil;
    c->dfor_scan_chunks = nil;
    c->dfor_scan_global = nil;
    c->dfor_scan_add = nil;
    c->dfor_pack = nil;
    c->dfor_dec = nil;
    c->bss_enc_f32_aligned = nil;
    c->bss_dec_f32_aligned = nil;
    c->bss_enc_f32_bytes = nil;
    c->bss_dec_f32_bytes = nil;
    c->bss_enc_f64_aligned = nil;
    c->bss_dec_f64_aligned = nil;
    c->bss_enc_f64_bytes = nil;
    c->bss_dec_f64_bytes = nil;
    c->zero_u32 = nil;
    c->sum_u32_to_u64 = nil;
}

static id<MTLComputePipelineState>
make_codec_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, char *msg,
               size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "missing Metal kernel: %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "PSO %s failed: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static id<MTLBuffer> build_crc32c_lut_buf(id<MTLDevice> dev)
{
    id<MTLBuffer> buf =
        [dev newBufferWithLength:1024u * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    if (buf == nil) {
        return nil;
    }
    uint32_t *t = (uint32_t *)buf.contents;
    for (uint32_t i = 0u; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c >> 1) ^ ((c & 1u) ? 0x82F63B78u : 0u);
        }
        t[i] = c;
    }
    for (uint32_t s = 1u; s < 4u; s++) {
        for (uint32_t i = 0u; i < 256u; i++) {
            const uint32_t prev = t[(s - 1u) * 256u + i];
            t[s * 256u + i] = (prev >> 8) ^ t[prev & 0xFFu];
        }
    }
    return buf;
}

static codec_gpu_cache *get_codec_gpu_cache(id<MTLDevice> dev, char *msg,
                                            size_t msg_sz)
{
    pthread_mutex_lock(&g_codec_cache_lock);
    for (codec_gpu_cache *cur = g_codec_cache_head; cur != NULL;
         cur = cur->next) {
        if (cur->dev == dev) {
            pthread_mutex_unlock(&g_codec_cache_lock);
            return cur;
        }
    }

    NSString *src = [[kCodecMslPartA stringByAppendingString:kCodecMslPartB]
        stringByAppendingString:kCodecMslPartC];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_codec_cache_lock);
        return NULL;
    }

    codec_gpu_cache *node =
        (codec_gpu_cache *)calloc(1u, sizeof(codec_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory allocating shader cache");
        pthread_mutex_unlock(&g_codec_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    node->crc_lut = build_crc32c_lut_buf(dev);
    node->crc32c_part =
        make_codec_pso(dev, lib, @"codec_crc32c_part", msg, msg_sz);
    node->crc32c_combine =
        make_codec_pso(dev, lib, @"codec_crc32c_combine", msg, msg_sz);
    node->blake3_leaf64 =
        make_codec_pso(dev, lib, @"codec_blake3_leaf64", msg, msg_sz);
    node->blake3_reduce64 =
        make_codec_pso(dev, lib, @"codec_blake3_reduce64", msg, msg_sz);
    node->lz4_comp_64k =
        make_codec_pso(dev, lib, @"codec_lz4_compress_64k", msg, msg_sz);
    node->lz4_comp_256k =
        make_codec_pso(dev, lib, @"codec_lz4_compress_256k", msg, msg_sz);
    node->lz4_decomp =
        make_codec_pso(dev, lib, @"codec_lz4_decompress", msg, msg_sz);
    node->bp_enc =
        make_codec_pso(dev, lib, @"codec_bitpack_encode", msg, msg_sz);
    node->bp_dec =
        make_codec_pso(dev, lib, @"codec_bitpack_decode", msg, msg_sz);
    node->dfor_meta =
        make_codec_pso(dev, lib, @"codec_dfor_meta", msg, msg_sz);
    node->dfor_scan_chunks =
        make_codec_pso(dev, lib, @"codec_dfor_scan_chunks", msg, msg_sz);
    node->dfor_scan_global =
        make_codec_pso(dev, lib, @"codec_dfor_scan_global", msg, msg_sz);
    node->dfor_scan_add =
        make_codec_pso(dev, lib, @"codec_dfor_scan_add", msg, msg_sz);
    node->dfor_pack =
        make_codec_pso(dev, lib, @"codec_dfor_pack", msg, msg_sz);
    node->dfor_dec =
        make_codec_pso(dev, lib, @"codec_dfor_decode", msg, msg_sz);
    node->bss_enc_f32_aligned =
        make_codec_pso(dev, lib, @"codec_bss_enc_f32_aligned", msg, msg_sz);
    node->bss_dec_f32_aligned =
        make_codec_pso(dev, lib, @"codec_bss_dec_f32_aligned", msg, msg_sz);
    node->bss_enc_f32_bytes =
        make_codec_pso(dev, lib, @"codec_bss_enc_f32_bytes", msg, msg_sz);
    node->bss_dec_f32_bytes =
        make_codec_pso(dev, lib, @"codec_bss_dec_f32_bytes", msg, msg_sz);
    node->bss_enc_f64_aligned =
        make_codec_pso(dev, lib, @"codec_bss_enc_f64_aligned", msg, msg_sz);
    node->bss_dec_f64_aligned =
        make_codec_pso(dev, lib, @"codec_bss_dec_f64_aligned", msg, msg_sz);
    node->bss_enc_f64_bytes =
        make_codec_pso(dev, lib, @"codec_bss_enc_f64_bytes", msg, msg_sz);
    node->bss_dec_f64_bytes =
        make_codec_pso(dev, lib, @"codec_bss_dec_f64_bytes", msg, msg_sz);
    node->zero_u32 =
        make_codec_pso(dev, lib, @"codec_zero_u32", msg, msg_sz);
    node->sum_u32_to_u64 =
        make_codec_pso(dev, lib, @"codec_sum_u32_to_u64", msg, msg_sz);

    const int ok = (node->crc_lut != nil && node->crc32c_part != nil &&
                    node->crc32c_combine != nil && node->blake3_leaf64 != nil &&
                    node->blake3_reduce64 != nil && node->lz4_comp_64k != nil &&
                    node->lz4_comp_256k != nil && node->lz4_decomp != nil &&
                    node->bp_enc != nil && node->bp_dec != nil &&
                    node->dfor_meta != nil && node->dfor_scan_chunks != nil &&
                    node->dfor_scan_global != nil &&
                    node->dfor_scan_add != nil && node->dfor_pack != nil &&
                    node->dfor_dec != nil &&
                    node->bss_enc_f32_aligned != nil &&
                    node->bss_dec_f32_aligned != nil &&
                    node->bss_enc_f32_bytes != nil &&
                    node->bss_dec_f32_bytes != nil &&
                    node->bss_enc_f64_aligned != nil &&
                    node->bss_dec_f64_aligned != nil &&
                    node->bss_enc_f64_bytes != nil &&
                    node->bss_dec_f64_bytes != nil && node->zero_u32 != nil &&
                    node->sum_u32_to_u64 != nil);
    if (!ok) {
        clear_codec_cache(node);
        free(node);
        pthread_mutex_unlock(&g_codec_cache_lock);
        return NULL;
    }

    node->next = g_codec_cache_head;
    g_codec_cache_head = node;
    pthread_mutex_unlock(&g_codec_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    CSC_PRIV_CRC_VAL = 0,   // part_crc[CODEC_CRC_MAX_TG]
    CSC_PRIV_CRC_LEN = 1,   // part_len[CODEC_CRC_MAX_TG]
    CSC_PRIV_B3_CV0 = 2,    // BLAKE3 ping-pong CVs A
    CSC_PRIV_B3_CV1 = 3,    // BLAKE3 ping-pong CVs B
    CSC_PRIV_DFOR_SCAN = 4, // Delta-FOR scan chunk sums
    CSC_PRIV_DUMMY = 5,     // per-slot writable sink (never handle-shared!)
    CSC_PRIV_COUNT = 6
};

enum {
    CSC_SH_SUMMARY = 0,  // tiny 64-byte host readback slot
    CSC_SH_B3_SUPER = 1, // shared BLAKE3 hetero super-CV slab
    CSC_SH_COUNT = 2
};

@interface BmCodecScratch : NSObject {
  @public
    id<MTLBuffer> _priv[CSC_PRIV_COUNT];
    id<MTLBuffer> _shared[CSC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmCodecScratch
- (void)dealloc
{
    for (int i = 0; i < CSC_PRIV_COUNT; i++) {
        _priv[i] = nil;
    }
    for (int i = 0; i < CSC_SH_COUNT; i++) {
        _shared[i] = nil;
    }
}
@end

static int ensure_c_priv(BmCodecScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_c_shared(BmCodecScratch *sc, id<MTLDevice> dev, int slot,
                           size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_shared[slot] == nil || sc->_shared[slot].length < need) {
        sc->_shared[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_shared[slot] != nil;
}

@interface BmCodecScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmCodecScratch *> *_slots;
}
- (BmCodecScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmCodecScratch *)sc;
@end

@implementation BmCodecScratchPool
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

- (BmCodecScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmCodecScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmCodecScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmCodecScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmCodecScratch *)sc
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

// ---------------------------------------------------------------------------
// Engine Handle, Synchronization, & Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    CODEC_OP_CRC32C = 0,
    CODEC_OP_BLAKE3 = 1,
    CODEC_OP_LZ4_ENC = 2,
    CODEC_OP_LZ4_DEC = 3,
    CODEC_OP_BP_ENC = 4,
    CODEC_OP_BP_DEC = 5,
    CODEC_OP_DFOR_ENC = 6,
    CODEC_OP_DFOR_DEC = 7,
    CODEC_OP_BSS_ENC = 8,
    CODEC_OP_BSS_DEC = 9,
    CODEC_OP_COUNT = 10
};

typedef struct codec_hetero_state {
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
} codec_hetero_state;

struct bm_gpu_codec {
    bm_codec_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    codec_gpu_cache *cache;

    BmCodecScratch *sync_scratch;
    BmCodecScratchPool *encode_pool;

    float user_split_frac;
    codec_hetero_state hetero[CODEC_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_codec_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static codec_gpu_cache *lazy_cache_build(bm_gpu_codec *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    codec_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_codec_build_lock);
    if (c->cache == NULL) {
        codec_gpu_cache *built = get_codec_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    codec_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_codec_build_lock);
    return out;
}

static codec_gpu_cache *lazy_cache_get(const bm_gpu_codec *ctx_in)
{
    return lazy_cache_build((bm_gpu_codec *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_codec *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + CODEC_GPU_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_codec *ctx,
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
    const uint64_t sig = ++ctx->signal;
    [cb encodeSignalEvent:ctx->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(ctx, sig);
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
    if (*slot <= 0.0 || cur > (*slot) * CODEC_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = CODEC_HETERO_RATE_WEIGHT * cur +
                (1.0 - CODEC_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > CODEC_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    if (*slot <= 0.0 || (double)ns * CODEC_HETERO_SNAP_RATIO < *slot) {
        *slot = (double)ns;
    } else {
        *slot = CODEC_HETERO_RATE_WEIGHT * (double)ns +
                (1.0 - CODEC_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_codec *ctx, int op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) {
        return 0;
    }
    codec_hetero_state *tr = &ctx->hetero[op];
    return (tr->key != key || tr->calls < CODEC_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_codec *ctx, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (ctx->user_split_frac > 0.0f) {
        double f = (double)ctx->user_split_frac;
        if (f < 0.001) {
            f = 0.001;
        }
        if (f > 0.999) {
            f = 0.999;
        }
        return f;
    }
    codec_hetero_state *tr = &ctx->hetero[op];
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
        if (f < CODEC_HETERO_MIN_FRAC) {
            f = CODEC_HETERO_MIN_FRAC;
        }
        if (f > CODEC_HETERO_MAX_FRAC) {
            f = CODEC_HETERO_MAX_FRAC;
        }
        if (fabs(f - tr->gpu_frac) > CODEC_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_codec *ctx, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (ctx->user_split_frac > 0.0f) {
        return;
    }
    codec_hetero_state *tr = &ctx->hetero[op];
    if (tr->key != key) {
        return;
    }
    const uint32_t prev_calls = tr->calls++;
    // Skip very first cold call so page-fault / P0 clock-ramp does not poison
    // the warm analytical rate estimate.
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
        // GPU finished before CPU: ramp gpu_frac rapidly before the first
        // overshoot, then use fine damped steps so we never bounce across a
        // GPU wave cliff.
        tr->early_streak++;
        if (tr->gpu_frac < CODEC_HETERO_MAX_FRAC - 0.005) {
            if (tr->recal_done == 0u) {
                double nf = tr->gpu_frac + 0.05;
                if (nf > CODEC_HETERO_MAX_FRAC) {
                    nf = CODEC_HETERO_MAX_FRAC;
                }
                tr->gpu_frac = nf;
            } else if (tr->early_streak >= 3u) {
                double nf = tr->gpu_frac + 0.008;
                if (nf > CODEC_HETERO_MAX_FRAC) {
                    nf = CODEC_HETERO_MAX_FRAC;
                }
                tr->gpu_frac = nf;
                tr->early_streak = 0u;
            }
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        tr->recal_done = 1u;
        // GPU finished after CPU: nudge gpu_frac down; if already at the floor
        // and still slower than 100% CPU, route this shape to CPU.
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= CODEC_HETERO_MIN_FRAC + 1e-6 &&
            tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double step = -0.20 * (diff / scale);
            if (step < -0.08) {
                step = -0.08;
            }
            double nf = tr->gpu_frac + step;
            if (nf < CODEC_HETERO_MIN_FRAC) {
                nf = CODEC_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = nf;
        }
    }
}

bm_status bm_gpu_codec_create(void *device, void *queue, bm_codec_mode mode,
                              bm_gpu_codec **out, char *message,
                              size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    if (mode != BM_CODEC_AUTO && mode != BM_CODEC_GPU && mode != BM_CODEC_CPU &&
        mode != BM_CODEC_HETERO) {
        set_msg(message, message_size, "invalid bm_codec_mode");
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
    BmCodecScratch *sync_sc = [[BmCodecScratch alloc] init];
    BmCodecScratchPool *pool = [[BmCodecScratchPool alloc] init];
    if (ev == nil || sync_sc == nil || pool == nil) {
        set_msg(message, message_size, "failed to allocate Metal sync state");
        return BM_ERR_METAL;
    }

    bm_gpu_codec *ctx = (bm_gpu_codec *)calloc(1u, sizeof(bm_gpu_codec));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory allocating bm_gpu_codec");
        return BM_ERR_MEMORY;
    }
    ctx->mode = mode;
    ctx->dev = dev;
    ctx->queue = q;
    ctx->event = ev;
    ctx->signal = 0ull;
    ctx->sync_scratch = sync_sc;
    ctx->encode_pool = pool;
    ctx->user_split_frac = 0.0f;
    pthread_mutex_init(&ctx->lock, NULL);

    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_CODEC_CPU && mode != BM_CODEC_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_codec_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_codec_free(bm_gpu_codec *ctx)
{
    if (ctx == NULL) {
        return;
    }
    pthread_mutex_destroy(&ctx->lock);
    ctx->dev = nil;
    ctx->queue = nil;
    ctx->event = nil;
    ctx->sync_scratch = nil;
    ctx->encode_pool = nil;
    free(ctx);
}

bm_status bm_gpu_codec_set_split(bm_gpu_codec *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    if (gpu_frac <= 0.0f) {
        ctx->user_split_frac = 0.0f;
        memset(ctx->hetero, 0, sizeof ctx->hetero);
    } else {
        ctx->user_split_frac = gpu_frac;
    }
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal GPU Command-Buffer Encoding Helpers
// ---------------------------------------------------------------------------

static uint32_t largest_pow2_le(uint32_t x)
{
    uint32_t p = 1u;
    while ((p << 1u) <= x) {
        p <<= 1u;
    }
    return p;
}

static bm_status encode_crc32c_on_cb(bm_gpu_codec *ctx, id<MTLCommandBuffer> cb,
                                     BmCodecScratch *sc, id<MTLBuffer> data_buf,
                                     size_t data_off, size_t n_bytes,
                                     uint32_t init_crc,
                                     id<MTLBuffer> crc_out_buf,
                                     size_t crc_out_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    codec_gpu_cache *c = lazy_cache_get(ctx);
    uint32_t part_tg = largest_pow2_le(clamp_tg(c->crc32c_part, 256u));
    uint32_t comb_tg = largest_pow2_le(clamp_tg(c->crc32c_combine, 256u));
    if (part_tg < 1u || comb_tg < 1u) {
        return BM_ERR_UNSUPPORTED;
    }
    uint32_t ntg = 1u;
    if (n_bytes >= 65536u) {
        uint64_t want = (uint64_t)n_bytes / 65536ull;
        if (want < 1ull) {
            want = 1ull;
        }
        if (want > (uint64_t)comb_tg) {
            want = (uint64_t)comb_tg;
        }
        if (want > (uint64_t)CODEC_CRC_MAX_TG) {
            want = (uint64_t)CODEC_CRC_MAX_TG;
        }
        ntg = (uint32_t)want;
    }
    if (!ensure_c_priv(sc, ctx->dev, CSC_PRIV_CRC_VAL,
                       (size_t)ntg * sizeof(uint32_t)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_CRC_LEN,
                       (size_t)ntg * sizeof(uint64_t)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }

    gpu_crc_p cp;
    cp.n_bytes = (uint64_t)n_bytes;
    cp.init_crc = init_crc;
    cp.ntg = ntg;
    cp.aligned4 = ((data_off & 3u) == 0u) ? 1u : 0u;
    cp.pad0 = 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    id<MTLBuffer> in_b =
        (n_bytes > 0u && data_buf != nil) ? data_buf : sc->_priv[CSC_PRIV_DUMMY];
    const size_t in_o = (n_bytes > 0u && data_buf != nil) ? data_off : 0u;

    [enc setComputePipelineState:c->crc32c_part];
    [enc setBuffer:in_b offset:in_o atIndex:0];
    [enc setBuffer:c->crc_lut offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[CSC_PRIV_CRC_VAL] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[CSC_PRIV_CRC_LEN] offset:0 atIndex:3];
    [enc setBytes:&cp length:sizeof cp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(part_tg, 1, 1)];

    [enc setComputePipelineState:c->crc32c_combine];
    [enc setBuffer:sc->_priv[CSC_PRIV_CRC_VAL] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[CSC_PRIV_CRC_LEN] offset:0 atIndex:1];
    [enc setBuffer:crc_out_buf offset:crc_out_off atIndex:2];
    [enc setBytes:&cp length:sizeof cp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(comb_tg, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_blake3_groups_on_cb(
    bm_gpu_codec *ctx, id<MTLCommandBuffer> cb, BmCodecScratch *sc,
    id<MTLBuffer> data_buf, size_t data_off, size_t total_bytes,
    uint64_t start_group, uint64_t n_groups, int reduce_to_digest,
    id<MTLBuffer> super_cv_buf, size_t super_cv_off,
    id<MTLBuffer> digest_out_buf, size_t digest_out_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    codec_gpu_cache *c = lazy_cache_get(ctx);
    // Fixed 64-thread reduction kernels MUST NOT shrink below 64.
    if (c->blake3_leaf64.maxTotalThreadsPerThreadgroup < 64u ||
        c->blake3_reduce64.maxTotalThreadsPerThreadgroup < 64u) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t total_chunks =
        (total_bytes == 0u) ? 1ull : (((uint64_t)total_bytes + 1023ull) >> 10);
    if (!ensure_c_priv(sc, ctx->dev, CSC_PRIV_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (reduce_to_digest && n_groups > 1ull) {
        const size_t cv_bytes = (size_t)n_groups * 32u;
        const size_t cv1_bytes = (size_t)((n_groups + 63ull) >> 6) * 32u;
        if (!ensure_c_priv(sc, ctx->dev, CSC_PRIV_B3_CV0, cv_bytes) ||
            !ensure_c_priv(sc, ctx->dev, CSC_PRIV_B3_CV1, cv1_bytes)) {
            return BM_ERR_MEMORY;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    id<MTLBuffer> in_b = (total_bytes > 0u && data_buf != nil)
                             ? data_buf
                             : sc->_priv[CSC_PRIV_DUMMY];
    const size_t in_o = (total_bytes > 0u && data_buf != nil) ? data_off : 0u;

    const int leaf_emits_root = (reduce_to_digest && n_groups == 1ull) ? 1 : 0;
    id<MTLBuffer> leaf_cv_out =
        reduce_to_digest ? (n_groups > 1ull ? sc->_priv[CSC_PRIV_B3_CV0]
                                            : sc->_priv[CSC_PRIV_DUMMY])
                         : super_cv_buf;
    const size_t leaf_cv_off = reduce_to_digest ? 0u : super_cv_off;
    id<MTLBuffer> leaf_dig_out =
        leaf_emits_root ? digest_out_buf : sc->_priv[CSC_PRIV_DUMMY];
    const size_t leaf_dig_off = leaf_emits_root ? digest_out_off : 0u;

    gpu_b3_leaf_p lp;
    lp.total_bytes = (uint64_t)total_bytes;
    lp.total_chunks = total_chunks;
    lp.start_group = start_group;
    lp.n_groups = (uint32_t)n_groups;
    lp.emit_root = (uint32_t)leaf_emits_root;
    lp.aligned4 = ((in_o & 15u) == 0u) ? 2u : (((in_o & 3u) == 0u) ? 1u : 0u);
    lp.pad0 = 0u;

    [enc setComputePipelineState:c->blake3_leaf64];
    [enc setBuffer:in_b offset:in_o atIndex:0];
    [enc setBuffer:leaf_cv_out offset:leaf_cv_off atIndex:1];
    [enc setBuffer:leaf_dig_out offset:leaf_dig_off atIndex:2];
    [enc setBytes:&lp length:sizeof lp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    if (reduce_to_digest && n_groups > 1ull) {
        uint64_t cur_n = n_groups;
        id<MTLBuffer> cur_in = sc->_priv[CSC_PRIV_B3_CV0];
        id<MTLBuffer> cur_out = sc->_priv[CSC_PRIV_B3_CV1];
        [enc setComputePipelineState:c->blake3_reduce64];
        while (cur_n > 1ull) {
            const uint64_t next_n = (cur_n + 63ull) >> 6;
            const uint32_t is_root = (next_n == 1ull) ? 1u : 0u;
            gpu_b3_red_p rp = {cur_n, is_root, 0u};
            [enc setBuffer:cur_in offset:0 atIndex:0];
            [enc setBuffer:(is_root ? sc->_priv[CSC_PRIV_DUMMY] : cur_out)
                    offset:0
                   atIndex:1];
            [enc setBuffer:(is_root ? digest_out_buf : sc->_priv[CSC_PRIV_DUMMY])
                    offset:(is_root ? digest_out_off : 0u)
                   atIndex:2];
            [enc setBytes:&rp length:sizeof rp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)next_n, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            id<MTLBuffer> tmp = cur_in;
            cur_in = cur_out;
            cur_out = tmp;
            cur_n = next_n;
        }
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_lz4_compress_slice_on_cb(
    bm_gpu_codec *ctx, id<MTLCommandBuffer> cb, const bm_codec_lz4_desc *desc,
    id<MTLBuffer> src_buf, size_t src_off, id<MTLBuffer> comp_buf,
    size_t comp_off, id<MTLBuffer> offsets_buf, size_t offsets_off,
    id<MTLBuffer> comp_bytes_buf, size_t comp_bytes_off, uint32_t start_chunk,
    uint32_t end_chunk)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (start_chunk >= end_chunk) {
        return BM_OK;
    }
    codec_gpu_cache *c = lazy_cache_get(ctx);
    const int use_256k = (desc->chunk_size > 65536u);
    id<MTLComputePipelineState> pso =
        use_256k ? c->lz4_comp_256k : c->lz4_comp_64k;
    const uint32_t max_sg = use_256k ? 2u : 4u;
    const uint32_t lim = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    if (lim < 32u) {
        return BM_ERR_UNSUPPORTED;
    }
    uint32_t nsg = lim / 32u;
    if (nsg > max_sg) {
        nsg = max_sg;
    }
    const uint32_t n_chunks = end_chunk - start_chunk;
    const uint32_t ntg = (n_chunks + nsg - 1u) / nsg;

    gpu_lz4_p lp;
    lp.raw_bytes = desc->raw_bytes;
    lp.comp_cap = bm_codec_lz4_max_comp_bytes(desc);
    lp.chunk_size = desc->chunk_size;
    lp.slot_stride = desc->slot_stride;
    lp.start_chunk = start_chunk;
    lp.end_chunk = end_chunk;
    lp.nsg_per_tg = nsg;
    lp.pad0 = 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_buf offset:src_off atIndex:0];
    [enc setBuffer:comp_buf offset:comp_off atIndex:1];
    [enc setBuffer:offsets_buf offset:offsets_off atIndex:2];
    [enc setBuffer:comp_bytes_buf offset:comp_bytes_off atIndex:3];
    [enc setBytes:&lp length:sizeof lp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(nsg * 32u, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_lz4_decompress_slice_on_cb(
    bm_gpu_codec *ctx, id<MTLCommandBuffer> cb, BmCodecScratch *sc,
    const bm_codec_lz4_desc *desc, id<MTLBuffer> comp_buf, size_t comp_off,
    size_t comp_bytes, id<MTLBuffer> offsets_buf, size_t offsets_off,
    id<MTLBuffer> comp_bytes_buf, size_t comp_bytes_off, id<MTLBuffer> dst_buf,
    size_t dst_off, id<MTLBuffer> err_buf, size_t err_off, uint32_t start_chunk,
    uint32_t end_chunk)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    codec_gpu_cache *c = lazy_cache_get(ctx);
    const uint32_t lim = (uint32_t)c->lz4_decomp.maxTotalThreadsPerThreadgroup;
    if (lim < 32u) {
        return BM_ERR_UNSUPPORTED;
    }
    uint32_t nsg = lim / 32u;
    if (nsg > 8u) {
        nsg = 8u;
    }
    if (!ensure_c_priv(sc, ctx->dev, CSC_PRIV_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }
    id<MTLBuffer> eb = (err_buf != nil) ? err_buf : sc->_priv[CSC_PRIV_DUMMY];
    const size_t eo = (err_buf != nil) ? err_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    // Always zero err_buf first so stale values never trigger false errors.
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:eb offset:eo atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    if (start_chunk < end_chunk) {
        const uint32_t n_chunks = end_chunk - start_chunk;
        const uint32_t ntg = (n_chunks + nsg - 1u) / nsg;
        gpu_lz4_p lp;
        lp.raw_bytes = desc->raw_bytes;
        lp.comp_cap = (uint64_t)comp_bytes;
        lp.chunk_size = desc->chunk_size;
        lp.slot_stride = desc->slot_stride;
        lp.start_chunk = start_chunk;
        lp.end_chunk = end_chunk;
        lp.nsg_per_tg = nsg;
        lp.pad0 = 0u;

        [enc setComputePipelineState:c->lz4_decomp];
        [enc setBuffer:comp_buf offset:comp_off atIndex:0];
        [enc setBuffer:offsets_buf offset:offsets_off atIndex:1];
        [enc setBuffer:comp_bytes_buf offset:comp_bytes_off atIndex:2];
        [enc setBuffer:dst_buf offset:dst_off atIndex:3];
        [enc setBuffer:eb offset:eo atIndex:4];
        [enc setBytes:&lp length:sizeof lp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(nsg * 32u, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_bitpack_slice_on_cb(
    bm_gpu_codec *ctx, id<MTLCommandBuffer> cb, id<MTLBuffer> in_buf,
    size_t in_off, id<MTLBuffer> out_buf, size_t out_off, uint64_t n_elems,
    uint32_t bit_width, uint64_t start_blk, uint64_t end_blk, int is_decode)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (start_blk >= end_blk) {
        return BM_OK;
    }
    codec_gpu_cache *c = lazy_cache_get(ctx);
    id<MTLComputePipelineState> pso = is_decode ? c->bp_dec : c->bp_enc;
    // Fixed 4-simdgroup (128-thread) stride in shader: refuse shrinking.
    if (pso.maxTotalThreadsPerThreadgroup < 128u) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t nb = end_blk - start_blk;
    const uint64_t ntg = (nb + 3ull) >> 2;
    if (ntg > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    gpu_bp_p bp = {n_elems, start_blk, end_blk, bit_width, 1u};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_buf offset:in_off atIndex:0];
    [enc setBuffer:out_buf offset:out_off atIndex:1];
    [enc setBytes:&bp length:sizeof bp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_dfor_encode_on_cb(
    bm_gpu_codec *ctx, id<MTLCommandBuffer> cb, BmCodecScratch *sc,
    id<MTLBuffer> src_buf, size_t src_off, uint64_t n_elems,
    id<MTLBuffer> blocks_buf, size_t blocks_off, id<MTLBuffer> payload_buf,
    size_t payload_off, id<MTLBuffer> payload_bytes_buf,
    size_t payload_bytes_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    codec_gpu_cache *c = lazy_cache_get(ctx);
    if (c->dfor_meta.maxTotalThreadsPerThreadgroup < 128u ||
        c->dfor_scan_chunks.maxTotalThreadsPerThreadgroup < 256u ||
        c->dfor_pack.maxTotalThreadsPerThreadgroup < 128u) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_c_priv(sc, ctx->dev, CSC_PRIV_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }
    const uint64_t nb = bm_codec_delta_for_blocks(n_elems);
    if (nb == 0ull) {
        if (payload_bytes_buf != nil) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            [enc setComputePipelineState:c->zero_u32];
            [enc setBuffer:payload_bytes_buf offset:payload_bytes_off atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc setBuffer:payload_bytes_buf
                    offset:payload_bytes_off + 4u
                   atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
        }
        return BM_OK;
    }
    const uint64_t n_scan_chunks = (nb + 255ull) >> 8;
    if (n_scan_chunks > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (!ensure_c_priv(sc, ctx->dev, CSC_PRIV_DFOR_SCAN,
                       (size_t)n_scan_chunks * sizeof(uint64_t))) {
        return BM_ERR_MEMORY;
    }

    gpu_dfor_p dp;
    dp.n_elems = n_elems;
    dp.n_blocks = nb;
    dp.start_blk = 0ull;
    dp.end_blk = nb;
    dp.payload_bytes = 0ull;
    dp.n_scan_chunks = (uint32_t)n_scan_chunks;
    dp.pad0 = 0u;

    const uint64_t ntg_blk = (nb + 3ull) >> 2;
    id<MTLBuffer> tot_b = (payload_bytes_buf != nil)
                              ? payload_bytes_buf
                              : sc->_priv[CSC_PRIV_DUMMY];
    const size_t tot_o = (payload_bytes_buf != nil) ? payload_bytes_off : 0u;
    const uint32_t add_tg = clamp_tg(c->dfor_scan_add, 256u);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:c->dfor_meta];
    [enc setBuffer:src_buf offset:src_off atIndex:0];
    [enc setBuffer:blocks_buf offset:blocks_off atIndex:1];
    [enc setBytes:&dp length:sizeof dp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg_blk, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:c->dfor_scan_chunks];
    [enc setBuffer:blocks_buf offset:blocks_off atIndex:0];
    [enc setBuffer:sc->_priv[CSC_PRIV_DFOR_SCAN] offset:0 atIndex:1];
    [enc setBytes:&dp length:sizeof dp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_scan_chunks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:c->dfor_scan_global];
    [enc setBuffer:sc->_priv[CSC_PRIV_DFOR_SCAN] offset:0 atIndex:0];
    [enc setBuffer:tot_b offset:tot_o atIndex:1];
    [enc setBytes:&dp length:sizeof dp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    if (n_scan_chunks > 1ull) {
        const uint64_t add_ntg = (nb + (uint64_t)add_tg - 1ull) / add_tg;
        [enc setComputePipelineState:c->dfor_scan_add];
        [enc setBuffer:blocks_buf offset:blocks_off atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_DFOR_SCAN] offset:0 atIndex:1];
        [enc setBytes:&dp length:sizeof dp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)add_ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(add_tg, 1, 1)];
    }

    [enc setComputePipelineState:c->dfor_pack];
    [enc setBuffer:src_buf offset:src_off atIndex:0];
    [enc setBuffer:blocks_buf offset:blocks_off atIndex:1];
    [enc setBuffer:payload_buf offset:payload_off atIndex:2];
    [enc setBytes:&dp length:sizeof dp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg_blk, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_dfor_decode_slice_on_cb(
    bm_gpu_codec *ctx, id<MTLCommandBuffer> cb, BmCodecScratch *sc,
    id<MTLBuffer> blocks_buf, size_t blocks_off, id<MTLBuffer> payload_buf,
    size_t payload_off, size_t payload_bytes, uint64_t n_elems,
    id<MTLBuffer> dst_buf, size_t dst_off, id<MTLBuffer> err_buf,
    size_t err_off, uint64_t start_blk, uint64_t end_blk)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    codec_gpu_cache *c = lazy_cache_get(ctx);
    if (c->dfor_dec.maxTotalThreadsPerThreadgroup < 128u) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_c_priv(sc, ctx->dev, CSC_PRIV_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }
    id<MTLBuffer> eb = (err_buf != nil) ? err_buf : sc->_priv[CSC_PRIV_DUMMY];
    const size_t eo = (err_buf != nil) ? err_off : 0u;
    id<MTLBuffer> pb = (payload_buf != nil && payload_bytes > 0u)
                           ? payload_buf
                           : sc->_priv[CSC_PRIV_DUMMY];
    const size_t po =
        (payload_buf != nil && payload_bytes > 0u) ? payload_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:eb offset:eo atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    if (start_blk < end_blk) {
        const uint64_t nb = end_blk - start_blk;
        const uint64_t ntg = (nb + 3ull) >> 2;
        gpu_dfor_p dp;
        dp.n_elems = n_elems;
        dp.n_blocks = bm_codec_delta_for_blocks(n_elems);
        dp.start_blk = start_blk;
        dp.end_blk = end_blk;
        dp.payload_bytes = (uint64_t)payload_bytes;
        dp.n_scan_chunks = 0u;
        dp.pad0 = 0u;

        [enc setComputePipelineState:c->dfor_dec];
        [enc setBuffer:blocks_buf offset:blocks_off atIndex:0];
        [enc setBuffer:pb offset:po atIndex:1];
        [enc setBuffer:dst_buf offset:dst_off atIndex:2];
        [enc setBuffer:eb offset:eo atIndex:3];
        [enc setBytes:&dp length:sizeof dp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_bss_slice_on_cb(
    bm_gpu_codec *ctx, id<MTLCommandBuffer> cb, id<MTLBuffer> src_buf,
    size_t src_off, id<MTLBuffer> dst_buf, size_t dst_off, uint64_t n_elems,
    bm_codec_bss_dtype dtype, uint64_t start_elem, uint64_t end_elem,
    int is_decode)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (start_elem >= end_elem) {
        return BM_OK;
    }
    codec_gpu_cache *c = lazy_cache_get(ctx);
    const int fast_aligned =
        ((n_elems & 3ull) == 0ull) && ((start_elem & 3ull) == 0ull) &&
        ((end_elem & 3ull) == 0ull) && ((src_off & 15u) == 0u) &&
        ((dst_off & 15u) == 0u);
    id<MTLComputePipelineState> pso = nil;
    uint64_t work_items = 0ull;
    if (dtype == BM_CODEC_BSS_F32) {
        if (fast_aligned) {
            pso = is_decode ? c->bss_dec_f32_aligned : c->bss_enc_f32_aligned;
            work_items = (end_elem - start_elem) >> 2;
        } else {
            pso = is_decode ? c->bss_dec_f32_bytes : c->bss_enc_f32_bytes;
            work_items = end_elem - start_elem;
        }
    } else {
        if (fast_aligned) {
            pso = is_decode ? c->bss_dec_f64_aligned : c->bss_enc_f64_aligned;
            work_items = (end_elem - start_elem) >> 2;
        } else {
            pso = is_decode ? c->bss_dec_f64_bytes : c->bss_enc_f64_bytes;
            work_items = end_elem - start_elem;
        }
    }
    const uint32_t tg = clamp_tg(pso, 256u);
    const uint64_t ntg = (work_items + (uint64_t)tg - 1ull) / (uint64_t)tg;
    if (ntg > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    gpu_bss_p bp = {n_elems, start_elem, end_elem};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_buf offset:src_off atIndex:0];
    [enc setBuffer:dst_buf offset:dst_off atIndex:1];
    [enc setBytes:&bp length:sizeof bp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-Command-Buffer _encode APIs
// (Per-Slot MTLSharedEvent Scratch Pool — Zero addCompletedHandler!)
// ---------------------------------------------------------------------------

static void finish_encode_scratch(bm_gpu_codec *ctx, id<MTLCommandBuffer> cb,
                                  BmCodecScratch *sc, bm_status st)
{
    if (sc == nil) {
        return;
    }
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
}

bm_status bm_gpu_codec_crc32c_encode(bm_gpu_codec *ctx, void *cb_raw,
                                     void *data_buf_raw, size_t data_off,
                                     size_t n_bytes, uint32_t init_crc,
                                     void *crc_out_buf_raw, size_t crc_out_off)
{
    if (ctx == NULL || cb_raw == NULL || crc_out_buf_raw == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    id<MTLBuffer> data_buf = (__bridge id<MTLBuffer>)data_buf_raw;
    id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)crc_out_buf_raw;
    if (cb.device != ctx->dev ||
        !check_buf_range(out_buf, ctx->dev, crc_out_off, 4u, 4u)) {
        return BM_ERR_ARG;
    }
    if (n_bytes > 0u) {
        if (!check_buf_range(data_buf, ctx->dev, data_off, n_bytes, 1u) ||
            bufs_overlap(data_buf, data_off, n_bytes, out_buf, crc_out_off,
                         4u)) {
            return BM_ERR_ARG;
        }
    }
    BmCodecScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_METAL;
    }
    bm_status st = encode_crc32c_on_cb(ctx, cb, sc, data_buf, data_off, n_bytes,
                                       init_crc, out_buf, crc_out_off);
    finish_encode_scratch(ctx, cb, sc, st);
    return st;
}

bm_status bm_gpu_codec_blake3_encode(bm_gpu_codec *ctx, void *cb_raw,
                                     void *data_buf_raw, size_t data_off,
                                     size_t n_bytes, void *digest_out_buf_raw,
                                     size_t digest_out_off)
{
    if (ctx == NULL || cb_raw == NULL || digest_out_buf_raw == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    id<MTLBuffer> data_buf = (__bridge id<MTLBuffer>)data_buf_raw;
    id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)digest_out_buf_raw;
    if (cb.device != ctx->dev ||
        !check_buf_range(out_buf, ctx->dev, digest_out_off, 32u, 1u)) {
        return BM_ERR_ARG;
    }
    if (n_bytes > 0u) {
        if (!check_buf_range(data_buf, ctx->dev, data_off, n_bytes, 1u) ||
            bufs_overlap(data_buf, data_off, n_bytes, out_buf, digest_out_off,
                         32u)) {
            return BM_ERR_ARG;
        }
    }
    const uint64_t total_chunks =
        (n_bytes == 0u) ? 1ull : (((uint64_t)n_bytes + 1023ull) >> 10);
    const uint64_t n_groups = (total_chunks + 63ull) >> 6;
    BmCodecScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_METAL;
    }
    bm_status st = encode_blake3_groups_on_cb(
        ctx, cb, sc, data_buf, data_off, n_bytes, 0ull, n_groups, 1, nil, 0u,
        out_buf, digest_out_off);
    finish_encode_scratch(ctx, cb, sc, st);
    return st;
}

bm_status bm_gpu_codec_lz4_compress_encode(
    bm_gpu_codec *ctx, void *cb_raw, const bm_codec_lz4_desc *desc,
    void *src_buf_raw, size_t src_off, void *comp_buf_raw, size_t comp_off,
    void *offsets_buf_raw, size_t offsets_off, void *comp_bytes_buf_raw,
    size_t comp_bytes_off)
{
    if (ctx == NULL || cb_raw == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_codec_lz4_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (desc->raw_bytes == 0ull) {
        return BM_OK;
    }
    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src_buf_raw;
    id<MTLBuffer> comp_buf = (__bridge id<MTLBuffer>)comp_buf_raw;
    id<MTLBuffer> off_buf = (__bridge id<MTLBuffer>)offsets_buf_raw;
    id<MTLBuffer> len_buf = (__bridge id<MTLBuffer>)comp_bytes_buf_raw;
    const size_t raw_sz = (size_t)desc->raw_bytes;
    const size_t comp_sz = (size_t)bm_codec_lz4_max_comp_bytes(desc);
    const size_t off_sz = (size_t)desc->n_chunks * sizeof(uint64_t);
    const size_t len_sz = (size_t)desc->n_chunks * sizeof(uint32_t);
    if (!check_buf_range(src_buf, ctx->dev, src_off, raw_sz, 1u) ||
        !check_buf_range(comp_buf, ctx->dev, comp_off, comp_sz, 1u) ||
        !check_buf_range(off_buf, ctx->dev, offsets_off, off_sz, 8u) ||
        !check_buf_range(len_buf, ctx->dev, comp_bytes_off, len_sz, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(src_buf, src_off, raw_sz, comp_buf, comp_off, comp_sz) ||
        bufs_overlap(src_buf, src_off, raw_sz, off_buf, offsets_off, off_sz) ||
        bufs_overlap(src_buf, src_off, raw_sz, len_buf, comp_bytes_off,
                     len_sz) ||
        bufs_overlap(comp_buf, comp_off, comp_sz, off_buf, offsets_off,
                     off_sz) ||
        bufs_overlap(comp_buf, comp_off, comp_sz, len_buf, comp_bytes_off,
                     len_sz) ||
        bufs_overlap(off_buf, offsets_off, off_sz, len_buf, comp_bytes_off,
                     len_sz)) {
        return BM_ERR_ARG;
    }
    return encode_lz4_compress_slice_on_cb(
        ctx, cb, desc, src_buf, src_off, comp_buf, comp_off, off_buf,
        offsets_off, len_buf, comp_bytes_off, 0u, desc->n_chunks);
}

bm_status bm_gpu_codec_lz4_decompress_encode(
    bm_gpu_codec *ctx, void *cb_raw, const bm_codec_lz4_desc *desc,
    void *comp_buf_raw, size_t comp_off, size_t comp_bytes,
    void *offsets_buf_raw, size_t offsets_off, void *comp_bytes_buf_raw,
    size_t comp_bytes_off, void *dst_buf_raw, size_t dst_off,
    void *err_out_buf_raw, size_t err_out_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_raw == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_codec_lz4_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> err_buf = (__bridge id<MTLBuffer>)err_out_buf_raw;
    if (err_buf != nil &&
        !check_buf_range(err_buf, ctx->dev, err_out_off, 4u, 4u)) {
        return BM_ERR_ARG;
    }
    if (desc->raw_bytes == 0ull) {
        if (err_buf != nil) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            [enc setComputePipelineState:lazy_cache_get(ctx)->zero_u32];
            [enc setBuffer:err_buf offset:err_out_off atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
        }
        return BM_OK;
    }
    id<MTLBuffer> comp_buf = (__bridge id<MTLBuffer>)comp_buf_raw;
    id<MTLBuffer> off_buf = (__bridge id<MTLBuffer>)offsets_buf_raw;
    id<MTLBuffer> len_buf = (__bridge id<MTLBuffer>)comp_bytes_buf_raw;
    id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst_buf_raw;
    const size_t raw_sz = (size_t)desc->raw_bytes;
    const size_t off_sz = (size_t)desc->n_chunks * sizeof(uint64_t);
    const size_t len_sz = (size_t)desc->n_chunks * sizeof(uint32_t);
    if (!check_buf_range(comp_buf, ctx->dev, comp_off, comp_bytes, 1u) ||
        !check_buf_range(off_buf, ctx->dev, offsets_off, off_sz, 8u) ||
        !check_buf_range(len_buf, ctx->dev, comp_bytes_off, len_sz, 4u) ||
        !check_buf_range(dst_buf, ctx->dev, dst_off, raw_sz, 1u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(comp_buf, comp_off, comp_bytes, dst_buf, dst_off,
                     raw_sz) ||
        bufs_overlap(off_buf, offsets_off, off_sz, dst_buf, dst_off, raw_sz) ||
        bufs_overlap(len_buf, comp_bytes_off, len_sz, dst_buf, dst_off,
                     raw_sz) ||
        (err_buf != nil &&
         (bufs_overlap(err_buf, err_out_off, 4u, dst_buf, dst_off, raw_sz) ||
          bufs_overlap(err_buf, err_out_off, 4u, comp_buf, comp_off,
                       comp_bytes) ||
          bufs_overlap(err_buf, err_out_off, 4u, off_buf, offsets_off,
                       off_sz) ||
          bufs_overlap(err_buf, err_out_off, 4u, len_buf, comp_bytes_off,
                       len_sz)))) {
        return BM_ERR_ARG;
    }
    BmCodecScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_METAL;
    }
    st = encode_lz4_decompress_slice_on_cb(
        ctx, cb, sc, desc, comp_buf, comp_off, comp_bytes, off_buf, offsets_off,
        len_buf, comp_bytes_off, dst_buf, dst_off, err_buf, err_out_off, 0u,
        desc->n_chunks);
    finish_encode_scratch(ctx, cb, sc, st);
    return st;
}

bm_status bm_gpu_codec_bitpack_encode_encode(
    bm_gpu_codec *ctx, void *cb_raw, void *src_buf_raw, size_t src_off,
    uint64_t n_elems, uint32_t bit_width, void *packed_buf_raw,
    size_t packed_off)
{
    if (ctx == NULL || cb_raw == NULL || bit_width == 0u ||
        bit_width > BM_CODEC_BITPACK_MAX_WIDTH) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (n_elems == 0ull) {
        return BM_OK;
    }
    uint64_t src_bytes = 0ull;
    const uint64_t packed_bytes = bm_codec_bitpack_bytes(n_elems, bit_width);
    if (packed_bytes == 0ull || mul_u64_ovf(n_elems, 4ull, &src_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src_buf_raw;
    id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)packed_buf_raw;
    if (!check_buf_range(src_buf, ctx->dev, src_off, (size_t)src_bytes, 4u) ||
        !check_buf_range(dst_buf, ctx->dev, packed_off, (size_t)packed_bytes,
                         4u) ||
        bufs_overlap(src_buf, src_off, (size_t)src_bytes, dst_buf, packed_off,
                     (size_t)packed_bytes)) {
        return BM_ERR_ARG;
    }
    const uint64_t nb = (n_elems - 1ull) / 128ull + 1ull;
    return encode_bitpack_slice_on_cb(ctx, cb, src_buf, src_off, dst_buf,
                                      packed_off, n_elems, bit_width, 0ull, nb,
                                      0);
}

bm_status bm_gpu_codec_bitpack_decode_encode(
    bm_gpu_codec *ctx, void *cb_raw, void *packed_buf_raw, size_t packed_off,
    uint64_t n_elems, uint32_t bit_width, void *dst_buf_raw, size_t dst_off)
{
    if (ctx == NULL || cb_raw == NULL || bit_width == 0u ||
        bit_width > BM_CODEC_BITPACK_MAX_WIDTH) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (n_elems == 0ull) {
        return BM_OK;
    }
    uint64_t dst_bytes = 0ull;
    const uint64_t packed_bytes = bm_codec_bitpack_bytes(n_elems, bit_width);
    if (packed_bytes == 0ull || mul_u64_ovf(n_elems, 4ull, &dst_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)packed_buf_raw;
    id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst_buf_raw;
    if (!check_buf_range(src_buf, ctx->dev, packed_off, (size_t)packed_bytes,
                         4u) ||
        !check_buf_range(dst_buf, ctx->dev, dst_off, (size_t)dst_bytes, 4u) ||
        bufs_overlap(src_buf, packed_off, (size_t)packed_bytes, dst_buf,
                     dst_off, (size_t)dst_bytes)) {
        return BM_ERR_ARG;
    }
    const uint64_t nb = (n_elems - 1ull) / 128ull + 1ull;
    return encode_bitpack_slice_on_cb(ctx, cb, src_buf, packed_off, dst_buf,
                                      dst_off, n_elems, bit_width, 0ull, nb, 1);
}

bm_status bm_gpu_codec_delta_for_encode_encode(
    bm_gpu_codec *ctx, void *cb_raw, void *src_buf_raw, size_t src_off,
    uint64_t n_elems, void *blocks_buf_raw, size_t blocks_off,
    void *payload_buf_raw, size_t payload_off, void *payload_bytes_buf_raw,
    size_t payload_bytes_off)
{
    if (ctx == NULL || cb_raw == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> tot_buf = (__bridge id<MTLBuffer>)payload_bytes_buf_raw;
    if (tot_buf != nil &&
        !check_buf_range(tot_buf, ctx->dev, payload_bytes_off, 8u, 8u)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src_buf_raw;
    id<MTLBuffer> blk_buf = (__bridge id<MTLBuffer>)blocks_buf_raw;
    id<MTLBuffer> pay_buf = (__bridge id<MTLBuffer>)payload_buf_raw;
    if (n_elems > 0ull) {
        const uint64_t nb = bm_codec_delta_for_blocks(n_elems);
        const uint64_t max_pay = bm_codec_delta_for_max_payload_bytes(n_elems);
        uint64_t src_b = 0ull;
        uint64_t blk_b = 0ull;
        if (max_pay == 0ull || mul_u64_ovf(n_elems, 4ull, &src_b) ||
            mul_u64_ovf(nb, sizeof(bm_codec_dfor_block), &blk_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_buf_range(src_buf, ctx->dev, src_off, (size_t)src_b, 4u) ||
            !check_buf_range(blk_buf, ctx->dev, blocks_off, (size_t)blk_b,
                             8u) ||
            !check_buf_range(pay_buf, ctx->dev, payload_off, (size_t)max_pay,
                             4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(src_buf, src_off, (size_t)src_b, blk_buf, blocks_off,
                         (size_t)blk_b) ||
            bufs_overlap(src_buf, src_off, (size_t)src_b, pay_buf, payload_off,
                         (size_t)max_pay) ||
            bufs_overlap(blk_buf, blocks_off, (size_t)blk_b, pay_buf,
                         payload_off, (size_t)max_pay) ||
            (tot_buf != nil &&
             (bufs_overlap(tot_buf, payload_bytes_off, 8u, src_buf, src_off,
                           (size_t)src_b) ||
              bufs_overlap(tot_buf, payload_bytes_off, 8u, blk_buf, blocks_off,
                           (size_t)blk_b) ||
              bufs_overlap(tot_buf, payload_bytes_off, 8u, pay_buf, payload_off,
                           (size_t)max_pay)))) {
            return BM_ERR_ARG;
        }
    }
    BmCodecScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_METAL;
    }
    bm_status st = encode_dfor_encode_on_cb(
        ctx, cb, sc, src_buf, src_off, n_elems, blk_buf, blocks_off, pay_buf,
        payload_off, tot_buf, payload_bytes_off);
    finish_encode_scratch(ctx, cb, sc, st);
    return st;
}

bm_status bm_gpu_codec_delta_for_decode_encode(
    bm_gpu_codec *ctx, void *cb_raw, void *blocks_buf_raw, size_t blocks_off,
    void *payload_buf_raw, size_t payload_off, size_t payload_bytes,
    uint64_t n_elems, void *dst_buf_raw, size_t dst_off, void *err_out_buf_raw,
    size_t err_out_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_raw == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> err_buf = (__bridge id<MTLBuffer>)err_out_buf_raw;
    if (err_buf != nil &&
        !check_buf_range(err_buf, ctx->dev, err_out_off, 4u, 4u)) {
        return BM_ERR_ARG;
    }
    if (n_elems == 0ull) {
        if (err_buf != nil) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            [enc setComputePipelineState:lazy_cache_get(ctx)->zero_u32];
            [enc setBuffer:err_buf offset:err_out_off atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
        }
        return BM_OK;
    }
    const uint64_t nb = bm_codec_delta_for_blocks(n_elems);
    uint64_t blk_b = 0ull;
    uint64_t dst_b = 0ull;
    if (mul_u64_ovf(nb, sizeof(bm_codec_dfor_block), &blk_b) ||
        mul_u64_ovf(n_elems, 4ull, &dst_b)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> blk_buf = (__bridge id<MTLBuffer>)blocks_buf_raw;
    id<MTLBuffer> pay_buf = (__bridge id<MTLBuffer>)payload_buf_raw;
    id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst_buf_raw;
    if (!check_buf_range(blk_buf, ctx->dev, blocks_off, (size_t)blk_b, 8u) ||
        !check_buf_range(dst_buf, ctx->dev, dst_off, (size_t)dst_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (payload_bytes > 0u &&
        !check_buf_range(pay_buf, ctx->dev, payload_off, payload_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(blk_buf, blocks_off, (size_t)blk_b, dst_buf, dst_off,
                     (size_t)dst_b) ||
        (payload_bytes > 0u &&
         bufs_overlap(pay_buf, payload_off, payload_bytes, dst_buf, dst_off,
                      (size_t)dst_b)) ||
        (err_buf != nil &&
         (bufs_overlap(err_buf, err_out_off, 4u, dst_buf, dst_off,
                       (size_t)dst_b) ||
          bufs_overlap(err_buf, err_out_off, 4u, blk_buf, blocks_off,
                       (size_t)blk_b) ||
          (payload_bytes > 0u &&
           bufs_overlap(err_buf, err_out_off, 4u, pay_buf, payload_off,
                        payload_bytes))))) {
        return BM_ERR_ARG;
    }
    BmCodecScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_METAL;
    }
    bm_status st = encode_dfor_decode_slice_on_cb(
        ctx, cb, sc, blk_buf, blocks_off, pay_buf, payload_off, payload_bytes,
        n_elems, dst_buf, dst_off, err_buf, err_out_off, 0ull, nb);
    finish_encode_scratch(ctx, cb, sc, st);
    return st;
}

static bm_status bss_encode_common(bm_gpu_codec *ctx, void *cb_raw,
                                   void *src_buf_raw, size_t src_off,
                                   uint64_t n_elems, bm_codec_bss_dtype dtype,
                                   void *dst_buf_raw, size_t dst_off,
                                   int is_decode)
{
    if (ctx == NULL || cb_raw == NULL ||
        (dtype != BM_CODEC_BSS_F32 && dtype != BM_CODEC_BSS_F64)) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (n_elems == 0ull) {
        return BM_OK;
    }
    const uint64_t eb = (dtype == BM_CODEC_BSS_F64) ? 8ull : 4ull;
    uint64_t total_b = 0ull;
    if (mul_u64_ovf(n_elems, eb, &total_b)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src_buf_raw;
    id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst_buf_raw;
    if (!check_buf_range(src_buf, ctx->dev, src_off, (size_t)total_b, 1u) ||
        !check_buf_range(dst_buf, ctx->dev, dst_off, (size_t)total_b, 1u) ||
        bufs_overlap(src_buf, src_off, (size_t)total_b, dst_buf, dst_off,
                     (size_t)total_b)) {
        return BM_ERR_ARG;
    }
    return encode_bss_slice_on_cb(ctx, cb, src_buf, src_off, dst_buf, dst_off,
                                  n_elems, dtype, 0ull, n_elems, is_decode);
}

bm_status bm_gpu_codec_bss_encode_encode(bm_gpu_codec *ctx, void *cb,
                                         void *src_buf, size_t src_off,
                                         uint64_t n_elems,
                                         bm_codec_bss_dtype dtype,
                                         void *dst_buf, size_t dst_off)
{
    return bss_encode_common(ctx, cb, src_buf, src_off, n_elems, dtype, dst_buf,
                             dst_off, 0);
}

bm_status bm_gpu_codec_bss_decode_encode(bm_gpu_codec *ctx, void *cb,
                                         void *src_buf, size_t src_off,
                                         uint64_t n_elems,
                                         bm_codec_bss_dtype dtype,
                                         void *dst_buf, size_t dst_off)
{
    return bss_encode_common(ctx, cb, src_buf, src_off, n_elems, dtype, dst_buf,
                             dst_off, 1);
}

// ---------------------------------------------------------------------------
// Public Synchronous GPU / CPU / HETERO / AUTO APIs
// ---------------------------------------------------------------------------

static bm_codec_mode resolve_mode(bm_codec_mode mode, int any_private,
                                  int allow_hetero, int prefer_cpu)
{
    if (mode == BM_CODEC_GPU) {
        return BM_CODEC_GPU;
    }
    if (mode == BM_CODEC_CPU) {
        return BM_CODEC_CPU;
    }
    if (mode == BM_CODEC_HETERO) {
        return allow_hetero ? BM_CODEC_HETERO : BM_CODEC_GPU;
    }
    // BM_CODEC_AUTO
    if (any_private) {
        return BM_CODEC_GPU;
    }
    if (prefer_cpu) {
        return BM_CODEC_CPU;
    }
    return allow_hetero ? BM_CODEC_HETERO : BM_CODEC_GPU;
}

bm_status bm_gpu_codec_crc32c(bm_gpu_codec *ctx, void *data_buf_raw,
                              size_t n_bytes, uint32_t init_crc,
                              uint32_t *crc_out, const bm_codec_params *params,
                              bm_codec_info *info)
{
    if (ctx == NULL || crc_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> data_buf = (__bridge id<MTLBuffer>)data_buf_raw;
    if (n_bytes > 0u &&
        !check_buf_range(data_buf, ctx->dev, 0u, n_bytes, 1u)) {
        return BM_ERR_ARG;
    }
    if (data_buf != nil && data_buf.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    const int priv = is_buf_private(data_buf);
    if (priv && (ctx->mode == BM_CODEC_CPU || ctx->mode == BM_CODEC_HETERO)) {
        return BM_ERR_ARG;
    }
    if (n_bytes == 0u) {
        *crc_out = init_crc;
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = 0ull;
            info->bytes_out = 4ull;
        }
        return BM_OK;
    }

    const uint32_t req_t = (params != NULL) ? params->threads : 0u;
    const int allow_h = (n_bytes >= 256u);
    const bm_codec_mode eff =
        resolve_mode(ctx->mode, priv, allow_h, /*prefer_cpu=*/1);

    if (eff == BM_CODEC_CPU) {
        *crc_out = bm_cpu_codec_crc32c_slice((const uint8_t *)data_buf.contents,
                                             n_bytes, init_crc, req_t);
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = (uint64_t)n_bytes;
            info->bytes_out = 4ull;
        }
        return BM_OK;
    }

    pthread_mutex_lock(&ctx->lock);
    BmCodecScratch *sc = ctx->sync_scratch;
    if (!ensure_c_shared(sc, ctx->dev, CSC_SH_SUMMARY, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    double gpu_ns = 0.0;

    if (eff == BM_CODEC_GPU) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_crc32c_on_cb(ctx, cb, sc, data_buf, 0u, n_bytes, init_crc,
                                 sc->_shared[CSC_SH_SUMMARY], 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        if (st == BM_OK) {
            *crc_out = *(const uint32_t *)sc->_shared[CSC_SH_SUMMARY].contents;
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = (uint64_t)n_bytes;
            info->bytes_out = 4ull;
        }
        return st;
    }

    // BM_CODEC_HETERO: split [0, g) GPU + [g, n_bytes) CPU with 128B alignment.
    const uint64_t key = hash_u64(0xC3C32Cu, (uint64_t)n_bytes);
    const double frac = hetero_choose_frac(ctx, CODEC_OP_CRC32C, key,
                                           (double)n_bytes, 0.25);
    const uint64_t g = hetero_aligned_split_u64((uint64_t)n_bytes, 128ull, frac);
    if (g == 0ull || g >= (uint64_t)n_bytes) {
        pthread_mutex_unlock(&ctx->lock);
        *crc_out = bm_cpu_codec_crc32c_slice((const uint8_t *)data_buf.contents,
                                             n_bytes, init_crc, req_t);
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = (uint64_t)n_bytes;
            info->bytes_out = 4ull;
        }
        return BM_OK;
    }

    const int cal_wait =
        want_hetero_cal_wait(ctx, CODEC_OP_CRC32C, key) || (info != NULL);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_crc32c_on_cb(ctx, cb, sc, data_buf, 0u, (size_t)g, init_crc,
                             sc->_shared[CSC_SH_SUMMARY], 0u);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++ctx->signal;
        [cb encodeSignalEvent:ctx->event value:sig];
    }
    const uint64_t t_commit_up = host_uptime_ns();
    const uint64_t t_gpu0 = bm_cpu_now_ns();
    [cb commit];

    const uint64_t t_cpu0 = bm_cpu_now_ns();
    const uint32_t crc_cpu = bm_cpu_codec_crc32c_slice(
        (const uint8_t *)data_buf.contents + g, n_bytes - (size_t)g, 0u, req_t);
    const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

    int gpu_early = 0;
    if (cal_wait) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            st = BM_ERR_GPU;
        } else if (info != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
    } else {
        gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
        st = wait_event_spin(ctx, sig);
        if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
            st = BM_ERR_GPU;
        }
    }
    const uint64_t gpu_wall = bm_cpu_now_ns() - t_gpu0;
    if (st == BM_OK) {
        const uint32_t crc_gpu =
            *(const uint32_t *)sc->_shared[CSC_SH_SUMMARY].contents;
        *crc_out = bm_codec_crc32c_combine(crc_gpu, crc_cpu,
                                           (uint64_t)n_bytes - g);
        hetero_record(ctx, CODEC_OP_CRC32C, key, (double)g,
                      (double)(n_bytes - (size_t)g), t_commit_up, cb, cpu_dur,
                      gpu_wall, cal_wait, gpu_early);
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK && info != NULL) {
        info->gpu_ns = gpu_ns;
        info->bytes_in = (uint64_t)n_bytes;
        info->bytes_out = 4ull;
    }
    return st;
}

bm_status bm_gpu_codec_blake3(bm_gpu_codec *ctx, void *data_buf_raw,
                              size_t n_bytes,
                              uint8_t digest_out[BM_CODEC_BLAKE3_OUT_BYTES],
                              const bm_codec_params *params,
                              bm_codec_info *info)
{
    if (ctx == NULL || digest_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> data_buf = (__bridge id<MTLBuffer>)data_buf_raw;
    if (n_bytes > 0u &&
        !check_buf_range(data_buf, ctx->dev, 0u, n_bytes, 1u)) {
        return BM_ERR_ARG;
    }
    if (data_buf != nil && data_buf.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    const int priv = is_buf_private(data_buf);
    if (priv && (ctx->mode == BM_CODEC_CPU || ctx->mode == BM_CODEC_HETERO)) {
        return BM_ERR_ARG;
    }

    const uint32_t req_t = (params != NULL) ? params->threads : 0u;
    const uint64_t total_chunks =
        (n_bytes == 0u) ? 1ull : (((uint64_t)n_bytes + 1023ull) >> 10);
    const uint64_t n_groups = (total_chunks + 63ull) >> 6;
    const int allow_h = (n_groups >= 8ull);
    const int prefer_cpu = (n_bytes < 131072u);
    const bm_codec_mode eff =
        resolve_mode(ctx->mode, priv, allow_h, prefer_cpu);

    if (eff == BM_CODEC_CPU) {
        st = bm_cpu_codec_blake3(n_bytes > 0u ? data_buf.contents : NULL,
                                 n_bytes, digest_out, params);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = (uint64_t)n_bytes;
            info->bytes_out = 32ull;
        }
        return st;
    }

    pthread_mutex_lock(&ctx->lock);
    BmCodecScratch *sc = ctx->sync_scratch;
    if (!ensure_c_shared(sc, ctx->dev, CSC_SH_SUMMARY, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    double gpu_ns = 0.0;

    if (eff == BM_CODEC_GPU) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_blake3_groups_on_cb(
            ctx, cb, sc, data_buf, 0u, n_bytes, 0ull, n_groups, 1, nil, 0u,
            sc->_shared[CSC_SH_SUMMARY], 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        if (st == BM_OK) {
            memcpy(digest_out, sc->_shared[CSC_SH_SUMMARY].contents, 32u);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = (uint64_t)n_bytes;
            info->bytes_out = 32ull;
        }
        return st;
    }

    // BM_CODEC_HETERO: super-groups [0, g_grp) on GPU, [g_grp, n_groups) CPU.
    // 4 super-CVs = 128 B = strict cache-line disjointness in super_cv_buf.
    const uint64_t align_g = cacheline_step_u64(32ull); // 4
    const uint64_t key = hash_u64(0xB3A4E3u, (uint64_t)n_bytes);
    const double frac = hetero_choose_frac(ctx, CODEC_OP_BLAKE3, key,
                                           (double)n_groups, 0.88);
    const uint64_t g_grp = hetero_aligned_split_u64(n_groups, align_g, frac);
    if (g_grp == 0ull || g_grp >= n_groups) {
        pthread_mutex_unlock(&ctx->lock);
        st = bm_cpu_codec_blake3(data_buf.contents, n_bytes, digest_out,
                                 params);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = (uint64_t)n_bytes;
            info->bytes_out = 32ull;
        }
        return st;
    }

    if (!ensure_c_shared(sc, ctx->dev, CSC_SH_B3_SUPER,
                         (size_t)n_groups * 32u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    const int cal_wait =
        want_hetero_cal_wait(ctx, CODEC_OP_BLAKE3, key) || (info != NULL);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_blake3_groups_on_cb(
        ctx, cb, sc, data_buf, 0u, n_bytes, 0ull, g_grp, 0,
        sc->_shared[CSC_SH_B3_SUPER], 0u, nil, 0u);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++ctx->signal;
        [cb encodeSignalEvent:ctx->event value:sig];
    }
    const uint64_t t_commit_up = host_uptime_ns();
    const uint64_t t_gpu0 = bm_cpu_now_ns();
    [cb commit];

    uint32_t *super_cvs = (uint32_t *)sc->_shared[CSC_SH_B3_SUPER].contents;
    const uint64_t t_cpu0 = bm_cpu_now_ns();
    bm_cpu_codec_blake3_super_groups((const uint8_t *)data_buf.contents,
                                     n_bytes, g_grp, n_groups - g_grp,
                                     super_cvs + g_grp * 8ull, req_t);
    const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

    int gpu_early = 0;
    if (cal_wait) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            st = BM_ERR_GPU;
        } else if (info != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
    } else {
        gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
        st = wait_event_spin(ctx, sig);
        if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
            st = BM_ERR_GPU;
        }
    }
    const uint64_t gpu_wall = bm_cpu_now_ns() - t_gpu0;
    if (st == BM_OK) {
        bm_cpu_codec_blake3_reduce_cvs(super_cvs, n_groups, digest_out);
        hetero_record(ctx, CODEC_OP_BLAKE3, key, (double)g_grp,
                      (double)(n_groups - g_grp), t_commit_up, cb, cpu_dur,
                      gpu_wall, cal_wait, gpu_early);
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK && info != NULL) {
        info->gpu_ns = gpu_ns;
        info->bytes_in = (uint64_t)n_bytes;
        info->bytes_out = 32ull;
    }
    return st;
}

bm_status bm_gpu_codec_lz4_compress(bm_gpu_codec *ctx,
                                    const bm_codec_lz4_desc *desc,
                                    void *src_buf_raw, void *comp_buf_raw,
                                    void *offsets_buf_raw,
                                    void *comp_bytes_buf_raw,
                                    uint64_t *total_comp_bytes_out,
                                    const bm_codec_params *params,
                                    bm_codec_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_codec_lz4_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src_buf_raw;
    id<MTLBuffer> comp_buf = (__bridge id<MTLBuffer>)comp_buf_raw;
    id<MTLBuffer> off_buf = (__bridge id<MTLBuffer>)offsets_buf_raw;
    id<MTLBuffer> len_buf = (__bridge id<MTLBuffer>)comp_bytes_buf_raw;
    const int any_priv = is_buf_private(src_buf) || is_buf_private(comp_buf) ||
                         is_buf_private(off_buf) || is_buf_private(len_buf);
    if (any_priv &&
        (ctx->mode == BM_CODEC_CPU || ctx->mode == BM_CODEC_HETERO)) {
        return BM_ERR_ARG;
    }
    if (desc->raw_bytes == 0ull) {
        if (total_comp_bytes_out != NULL) {
            *total_comp_bytes_out = 0ull;
        }
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = 0ull;
            info->bytes_out = 0ull;
        }
        return BM_OK;
    }
    const size_t raw_sz = (size_t)desc->raw_bytes;
    const size_t comp_sz = (size_t)bm_codec_lz4_max_comp_bytes(desc);
    const size_t off_sz = (size_t)desc->n_chunks * sizeof(uint64_t);
    const size_t len_sz = (size_t)desc->n_chunks * sizeof(uint32_t);
    if (!check_buf_range(src_buf, ctx->dev, 0u, raw_sz, 1u) ||
        !check_buf_range(comp_buf, ctx->dev, 0u, comp_sz, 1u) ||
        !check_buf_range(off_buf, ctx->dev, 0u, off_sz, 8u) ||
        !check_buf_range(len_buf, ctx->dev, 0u, len_sz, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(src_buf, 0u, raw_sz, comp_buf, 0u, comp_sz) ||
        bufs_overlap(src_buf, 0u, raw_sz, off_buf, 0u, off_sz) ||
        bufs_overlap(src_buf, 0u, raw_sz, len_buf, 0u, len_sz) ||
        bufs_overlap(comp_buf, 0u, comp_sz, off_buf, 0u, off_sz) ||
        bufs_overlap(comp_buf, 0u, comp_sz, len_buf, 0u, len_sz) ||
        bufs_overlap(off_buf, 0u, off_sz, len_buf, 0u, len_sz)) {
        return BM_ERR_ARG;
    }

    const uint32_t req_t = (params != NULL) ? params->threads : 0u;
    const uint64_t align_c =
        lcm_u64(32ull, cacheline_step_u64((uint64_t)desc->slot_stride));
    const int allow_h = ((uint64_t)desc->n_chunks >= 2ull * align_c);
    const bm_codec_mode eff =
        resolve_mode(ctx->mode, any_priv, allow_h, desc->n_chunks < 64u);

    if (eff == BM_CODEC_CPU) {
        uint64_t tot = 0ull;
        st = bm_cpu_codec_lz4_compress(
            desc, src_buf.contents, comp_buf.contents, comp_buf.length,
            (uint64_t *)off_buf.contents, (uint32_t *)len_buf.contents, &tot,
            params);
        if (st == BM_OK) {
            if (total_comp_bytes_out != NULL) {
                *total_comp_bytes_out = tot;
            }
            if (info != NULL) {
                info->gpu_ns = 0.0;
                info->bytes_in = desc->raw_bytes;
                info->bytes_out = tot;
            }
        }
        return st;
    }

    pthread_mutex_lock(&ctx->lock);
    BmCodecScratch *sc = ctx->sync_scratch;
    if (!ensure_c_shared(sc, ctx->dev, CSC_SH_SUMMARY, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    double gpu_ns = 0.0;

    if (eff == BM_CODEC_GPU) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_lz4_compress_slice_on_cb(
            ctx, cb, desc, src_buf, 0u, comp_buf, 0u, off_buf, 0u, len_buf, 0u,
            0u, desc->n_chunks);
        if (st == BM_OK && (total_comp_bytes_out != NULL || info != NULL)) {
            codec_gpu_cache *c = lazy_cache_get(ctx);
            const uint32_t sum_tg =
                largest_pow2_le(clamp_tg(c->sum_u32_to_u64, 256u));
            const uint32_t nc = desc->n_chunks;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                st = BM_ERR_METAL;
            } else {
                [enc setComputePipelineState:c->sum_u32_to_u64];
                [enc setBuffer:len_buf offset:0 atIndex:0];
                [enc setBuffer:sc->_shared[CSC_SH_SUMMARY] offset:0 atIndex:1];
                [enc setBytes:&nc length:sizeof nc atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(sum_tg, 1, 1)];
                [enc endEncoding];
            }
        }
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        uint64_t tot = 0ull;
        if (st == BM_OK && (total_comp_bytes_out != NULL || info != NULL)) {
            tot = *(const uint64_t *)sc->_shared[CSC_SH_SUMMARY].contents;
            if (total_comp_bytes_out != NULL) {
                *total_comp_bytes_out = tot;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = desc->raw_bytes;
            info->bytes_out = tot;
        }
        return st;
    }

    // BM_CODEC_HETERO: chunks [0, g_c) GPU + [g_c, n_chunks) 10-core CPU.
    const uint64_t key =
        hash_u64(hash_u64(0x124E0Cu, desc->raw_bytes), desc->chunk_size);
    const double frac = hetero_choose_frac(ctx, CODEC_OP_LZ4_ENC, key,
                                           (double)desc->n_chunks, 0.25);
    const uint32_t g_c = (uint32_t)hetero_aligned_split_u64(
        (uint64_t)desc->n_chunks, align_c, frac);
    if (g_c == 0u || g_c >= desc->n_chunks) {
        pthread_mutex_unlock(&ctx->lock);
        uint64_t tot = 0ull;
        st = bm_cpu_codec_lz4_compress(
            desc, src_buf.contents, comp_buf.contents, comp_buf.length,
            (uint64_t *)off_buf.contents, (uint32_t *)len_buf.contents, &tot,
            params);
        if (st == BM_OK) {
            if (total_comp_bytes_out != NULL) {
                *total_comp_bytes_out = tot;
            }
            if (info != NULL) {
                info->gpu_ns = 0.0;
                info->bytes_in = desc->raw_bytes;
                info->bytes_out = tot;
            }
        }
        return st;
    }

    const int cal_wait =
        want_hetero_cal_wait(ctx, CODEC_OP_LZ4_ENC, key) || (info != NULL);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_lz4_compress_slice_on_cb(ctx, cb, desc, src_buf, 0u, comp_buf,
                                         0u, off_buf, 0u, len_buf, 0u, 0u, g_c);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++ctx->signal;
        [cb encodeSignalEvent:ctx->event value:sig];
    }
    const uint64_t t_commit_up = host_uptime_ns();
    const uint64_t t_gpu0 = bm_cpu_now_ns();
    [cb commit];

    const uint64_t t_cpu0 = bm_cpu_now_ns();
    bm_cpu_codec_lz4_compress_slice(
        desc, (const uint8_t *)src_buf.contents, (uint8_t *)comp_buf.contents,
        (uint64_t *)off_buf.contents, (uint32_t *)len_buf.contents, g_c,
        desc->n_chunks, req_t);
    const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

    int gpu_early = 0;
    if (cal_wait) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            st = BM_ERR_GPU;
        } else if (info != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
    } else {
        gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
        st = wait_event_spin(ctx, sig);
        if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
            st = BM_ERR_GPU;
        }
    }
    const uint64_t gpu_wall = bm_cpu_now_ns() - t_gpu0;
    uint64_t tot = 0ull;
    if (st == BM_OK) {
        hetero_record(ctx, CODEC_OP_LZ4_ENC, key, (double)g_c,
                      (double)(desc->n_chunks - g_c), t_commit_up, cb, cpu_dur,
                      gpu_wall, cal_wait, gpu_early);
        if (total_comp_bytes_out != NULL || info != NULL) {
            const uint32_t *lens = (const uint32_t *)len_buf.contents;
            for (uint32_t i = 0u; i < desc->n_chunks; i++) {
                tot += (uint64_t)lens[i];
            }
            if (total_comp_bytes_out != NULL) {
                *total_comp_bytes_out = tot;
            }
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK && info != NULL) {
        info->gpu_ns = gpu_ns;
        info->bytes_in = desc->raw_bytes;
        info->bytes_out = tot;
    }
    return st;
}

bm_status bm_gpu_codec_lz4_decompress(bm_gpu_codec *ctx,
                                      const bm_codec_lz4_desc *desc,
                                      void *comp_buf_raw, size_t comp_bytes,
                                      void *offsets_buf_raw,
                                      void *comp_bytes_buf_raw,
                                      void *dst_buf_raw,
                                      const bm_codec_params *params,
                                      bm_codec_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_codec_lz4_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> comp_buf = (__bridge id<MTLBuffer>)comp_buf_raw;
    id<MTLBuffer> off_buf = (__bridge id<MTLBuffer>)offsets_buf_raw;
    id<MTLBuffer> len_buf = (__bridge id<MTLBuffer>)comp_bytes_buf_raw;
    id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst_buf_raw;
    const int any_priv = is_buf_private(comp_buf) || is_buf_private(off_buf) ||
                         is_buf_private(len_buf) || is_buf_private(dst_buf);
    if (any_priv &&
        (ctx->mode == BM_CODEC_CPU || ctx->mode == BM_CODEC_HETERO)) {
        return BM_ERR_ARG;
    }
    if (desc->raw_bytes == 0ull) {
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = 0ull;
            info->bytes_out = 0ull;
        }
        return BM_OK;
    }
    const size_t raw_sz = (size_t)desc->raw_bytes;
    const size_t off_sz = (size_t)desc->n_chunks * sizeof(uint64_t);
    const size_t len_sz = (size_t)desc->n_chunks * sizeof(uint32_t);
    if (!check_buf_range(comp_buf, ctx->dev, 0u, comp_bytes, 1u) ||
        !check_buf_range(off_buf, ctx->dev, 0u, off_sz, 8u) ||
        !check_buf_range(len_buf, ctx->dev, 0u, len_sz, 4u) ||
        !check_buf_range(dst_buf, ctx->dev, 0u, raw_sz, 1u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(comp_buf, 0u, comp_bytes, dst_buf, 0u, raw_sz) ||
        bufs_overlap(off_buf, 0u, off_sz, dst_buf, 0u, raw_sz) ||
        bufs_overlap(len_buf, 0u, len_sz, dst_buf, 0u, raw_sz)) {
        return BM_ERR_ARG;
    }

    const uint32_t req_t = (params != NULL) ? params->threads : 0u;
    const uint64_t align_c = cacheline_step_u64((uint64_t)desc->chunk_size);
    const int allow_h = ((uint64_t)desc->n_chunks >= 2ull * align_c);
    const bm_codec_mode eff =
        resolve_mode(ctx->mode, any_priv, allow_h, desc->n_chunks < 64u);

    if (eff == BM_CODEC_CPU) {
        st = bm_cpu_codec_lz4_decompress(
            desc, comp_buf.contents, comp_bytes,
            (const uint64_t *)off_buf.contents,
            (const uint32_t *)len_buf.contents, dst_buf.contents,
            dst_buf.length, params);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = (uint64_t)comp_bytes;
            info->bytes_out = desc->raw_bytes;
        }
        return st;
    }

    pthread_mutex_lock(&ctx->lock);
    BmCodecScratch *sc = ctx->sync_scratch;
    if (!ensure_c_shared(sc, ctx->dev, CSC_SH_SUMMARY, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    double gpu_ns = 0.0;

    if (eff == BM_CODEC_GPU) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_lz4_decompress_slice_on_cb(
            ctx, cb, sc, desc, comp_buf, 0u, comp_bytes, off_buf, 0u, len_buf,
            0u, dst_buf, 0u, sc->_shared[CSC_SH_SUMMARY], 0u, 0u,
            desc->n_chunks);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        if (st == BM_OK &&
            *(const uint32_t *)sc->_shared[CSC_SH_SUMMARY].contents != 0u) {
            st = BM_ERR_ARG;
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = (uint64_t)comp_bytes;
            info->bytes_out = desc->raw_bytes;
        }
        return st;
    }

    // BM_CODEC_HETERO: chunks [0, g_c) GPU + [g_c, n_chunks) 10-core CPU.
    const uint64_t key =
        hash_u64(hash_u64(0x124DECull, desc->raw_bytes), desc->chunk_size);
    const double frac = hetero_choose_frac(ctx, CODEC_OP_LZ4_DEC, key,
                                           (double)desc->n_chunks, 0.20);
    const uint32_t g_c = (uint32_t)hetero_aligned_split_u64(
        (uint64_t)desc->n_chunks, align_c, frac);
    if (g_c == 0u || g_c >= desc->n_chunks) {
        pthread_mutex_unlock(&ctx->lock);
        st = bm_cpu_codec_lz4_decompress(
            desc, comp_buf.contents, comp_bytes,
            (const uint64_t *)off_buf.contents,
            (const uint32_t *)len_buf.contents, dst_buf.contents,
            dst_buf.length, params);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = (uint64_t)comp_bytes;
            info->bytes_out = desc->raw_bytes;
        }
        return st;
    }

    const int cal_wait =
        want_hetero_cal_wait(ctx, CODEC_OP_LZ4_DEC, key) || (info != NULL);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_lz4_decompress_slice_on_cb(
        ctx, cb, sc, desc, comp_buf, 0u, comp_bytes, off_buf, 0u, len_buf, 0u,
        dst_buf, 0u, sc->_shared[CSC_SH_SUMMARY], 0u, 0u, g_c);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++ctx->signal;
        [cb encodeSignalEvent:ctx->event value:sig];
    }
    const uint64_t t_commit_up = host_uptime_ns();
    const uint64_t t_gpu0 = bm_cpu_now_ns();
    [cb commit];

    const uint64_t t_cpu0 = bm_cpu_now_ns();
    const bm_status cpu_st = bm_cpu_codec_lz4_decompress_slice(
        desc, (const uint8_t *)comp_buf.contents, comp_bytes,
        (const uint64_t *)off_buf.contents, (const uint32_t *)len_buf.contents,
        (uint8_t *)dst_buf.contents, g_c, desc->n_chunks, req_t);
    const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

    int gpu_early = 0;
    if (cal_wait) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            st = BM_ERR_GPU;
        } else if (info != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
    } else {
        gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
        st = wait_event_spin(ctx, sig);
        if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
            st = BM_ERR_GPU;
        }
    }
    const uint64_t gpu_wall = bm_cpu_now_ns() - t_gpu0;
    if (st == BM_OK) {
        if (*(const uint32_t *)sc->_shared[CSC_SH_SUMMARY].contents != 0u) {
            st = BM_ERR_ARG;
        } else if (cpu_st != BM_OK) {
            st = cpu_st;
        } else {
            hetero_record(ctx, CODEC_OP_LZ4_DEC, key, (double)g_c,
                          (double)(desc->n_chunks - g_c), t_commit_up, cb,
                          cpu_dur, gpu_wall, cal_wait, gpu_early);
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK && info != NULL) {
        info->gpu_ns = gpu_ns;
        info->bytes_in = (uint64_t)comp_bytes;
        info->bytes_out = desc->raw_bytes;
    }
    return st;
}

static bm_status bitpack_sync_common(bm_gpu_codec *ctx, void *in_buf_raw,
                                     void *out_buf_raw, uint64_t n_elems,
                                     uint32_t bit_width,
                                     const bm_codec_params *params,
                                     bm_codec_info *info, int is_decode)
{
    if (ctx == NULL || bit_width == 0u ||
        bit_width > BM_CODEC_BITPACK_MAX_WIDTH) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> in_buf = (__bridge id<MTLBuffer>)in_buf_raw;
    id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)out_buf_raw;
    const int any_priv = is_buf_private(in_buf) || is_buf_private(out_buf);
    if (any_priv &&
        (ctx->mode == BM_CODEC_CPU || ctx->mode == BM_CODEC_HETERO)) {
        return BM_ERR_ARG;
    }
    if (n_elems == 0ull) {
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = 0ull;
            info->bytes_out = 0ull;
        }
        return BM_OK;
    }
    uint64_t raw_b = 0ull;
    const uint64_t pack_b = bm_codec_bitpack_bytes(n_elems, bit_width);
    if (pack_b == 0ull || mul_u64_ovf(n_elems, 4ull, &raw_b)) {
        return BM_ERR_RANGE;
    }
    const size_t in_need = (size_t)(is_decode ? pack_b : raw_b);
    const size_t out_need = (size_t)(is_decode ? raw_b : pack_b);
    if (!check_buf_range(in_buf, ctx->dev, 0u, in_need, 4u) ||
        !check_buf_range(out_buf, ctx->dev, 0u, out_need, 4u) ||
        bufs_overlap(in_buf, 0u, in_need, out_buf, 0u, out_need)) {
        return BM_ERR_ARG;
    }

    const uint32_t req_t = (params != NULL) ? params->threads : 0u;
    const uint64_t nb = (n_elems - 1ull) / 128ull + 1ull;
    const uint64_t align_b =
        cacheline_step_u64((uint64_t)bit_width * 16ull); // 1, 2, 4, or 8
    const int allow_h = (nb >= 2ull * align_b);
    const bm_codec_mode eff =
        resolve_mode(ctx->mode, any_priv, allow_h, n_elems < 65536ull);

    if (eff == BM_CODEC_CPU) {
        if (is_decode) {
            bm_cpu_codec_bitpack_decode_slice((const uint8_t *)in_buf.contents,
                                              n_elems, bit_width,
                                              (uint32_t *)out_buf.contents,
                                              0ull, nb, req_t);
        } else {
            bm_cpu_codec_bitpack_encode_slice((const uint32_t *)in_buf.contents,
                                              n_elems, bit_width,
                                              (uint8_t *)out_buf.contents, 0ull,
                                              nb, req_t);
        }
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = in_need;
            info->bytes_out = out_need;
        }
        return BM_OK;
    }

    pthread_mutex_lock(&ctx->lock);
    double gpu_ns = 0.0;

    if (eff == BM_CODEC_GPU) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_bitpack_slice_on_cb(ctx, cb, in_buf, 0u, out_buf, 0u,
                                        n_elems, bit_width, 0ull, nb,
                                        is_decode);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = in_need;
            info->bytes_out = out_need;
        }
        return st;
    }

    // BM_CODEC_HETERO: blocks [0, g_b) GPU + [g_b, nb) 10-core NEON CPU.
    const int op = is_decode ? CODEC_OP_BP_DEC : CODEC_OP_BP_ENC;
    const uint64_t key =
        hash_u64(hash_u64(is_decode ? 0xB9DECull : 0xB9E0Cull, n_elems),
                 bit_width);
    const double frac = hetero_choose_frac(ctx, op, key, (double)nb, 0.55);
    const uint64_t g_b = hetero_aligned_split_u64(nb, align_b, frac);
    if (g_b == 0ull || g_b >= nb) {
        pthread_mutex_unlock(&ctx->lock);
        if (is_decode) {
            bm_cpu_codec_bitpack_decode_slice((const uint8_t *)in_buf.contents,
                                              n_elems, bit_width,
                                              (uint32_t *)out_buf.contents,
                                              0ull, nb, req_t);
        } else {
            bm_cpu_codec_bitpack_encode_slice((const uint32_t *)in_buf.contents,
                                              n_elems, bit_width,
                                              (uint8_t *)out_buf.contents, 0ull,
                                              nb, req_t);
        }
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = in_need;
            info->bytes_out = out_need;
        }
        return BM_OK;
    }

    const int cal_wait = want_hetero_cal_wait(ctx, op, key) || (info != NULL);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_bitpack_slice_on_cb(ctx, cb, in_buf, 0u, out_buf, 0u, n_elems,
                                    bit_width, 0ull, g_b, is_decode);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++ctx->signal;
        [cb encodeSignalEvent:ctx->event value:sig];
    }
    const uint64_t t_commit_up = host_uptime_ns();
    const uint64_t t_gpu0 = bm_cpu_now_ns();
    [cb commit];

    const uint64_t t_cpu0 = bm_cpu_now_ns();
    if (is_decode) {
        bm_cpu_codec_bitpack_decode_slice((const uint8_t *)in_buf.contents,
                                          n_elems, bit_width,
                                          (uint32_t *)out_buf.contents, g_b, nb,
                                          req_t);
    } else {
        bm_cpu_codec_bitpack_encode_slice((const uint32_t *)in_buf.contents,
                                          n_elems, bit_width,
                                          (uint8_t *)out_buf.contents, g_b, nb,
                                          req_t);
    }
    const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

    int gpu_early = 0;
    if (cal_wait) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            st = BM_ERR_GPU;
        } else if (info != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
    } else {
        gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
        st = wait_event_spin(ctx, sig);
        if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
            st = BM_ERR_GPU;
        }
    }
    const uint64_t gpu_wall = bm_cpu_now_ns() - t_gpu0;
    if (st == BM_OK) {
        hetero_record(ctx, op, key, (double)g_b, (double)(nb - g_b),
                      t_commit_up, cb, cpu_dur, gpu_wall, cal_wait, gpu_early);
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK && info != NULL) {
        info->gpu_ns = gpu_ns;
        info->bytes_in = in_need;
        info->bytes_out = out_need;
    }
    return st;
}

bm_status bm_gpu_codec_bitpack_encode(bm_gpu_codec *ctx, void *src_buf,
                                      uint64_t n_elems, uint32_t bit_width,
                                      void *packed_buf,
                                      const bm_codec_params *params,
                                      bm_codec_info *info)
{
    return bitpack_sync_common(ctx, src_buf, packed_buf, n_elems, bit_width,
                               params, info, 0);
}

bm_status bm_gpu_codec_bitpack_decode(bm_gpu_codec *ctx, void *packed_buf,
                                      uint64_t n_elems, uint32_t bit_width,
                                      void *dst_buf,
                                      const bm_codec_params *params,
                                      bm_codec_info *info)
{
    return bitpack_sync_common(ctx, packed_buf, dst_buf, n_elems, bit_width,
                               params, info, 1);
}

bm_status bm_gpu_codec_delta_for_encode(bm_gpu_codec *ctx, void *src_buf_raw,
                                        uint64_t n_elems, void *blocks_buf_raw,
                                        void *payload_buf_raw,
                                        uint64_t *payload_bytes_out,
                                        const bm_codec_params *params,
                                        bm_codec_info *info)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src_buf_raw;
    id<MTLBuffer> blk_buf = (__bridge id<MTLBuffer>)blocks_buf_raw;
    id<MTLBuffer> pay_buf = (__bridge id<MTLBuffer>)payload_buf_raw;
    const int any_priv = is_buf_private(src_buf) || is_buf_private(blk_buf) ||
                         is_buf_private(pay_buf);
    if (any_priv &&
        (ctx->mode == BM_CODEC_CPU || ctx->mode == BM_CODEC_HETERO)) {
        return BM_ERR_ARG;
    }
    if (n_elems == 0ull) {
        if (payload_bytes_out != NULL) {
            *payload_bytes_out = 0ull;
        }
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = 0ull;
            info->bytes_out = 0ull;
        }
        return BM_OK;
    }
    const uint64_t nb = bm_codec_delta_for_blocks(n_elems);
    const uint64_t max_pay = bm_codec_delta_for_max_payload_bytes(n_elems);
    uint64_t src_b = 0ull;
    uint64_t blk_b = 0ull;
    if (max_pay == 0ull || mul_u64_ovf(n_elems, 4ull, &src_b) ||
        mul_u64_ovf(nb, sizeof(bm_codec_dfor_block), &blk_b)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(src_buf, ctx->dev, 0u, (size_t)src_b, 4u) ||
        !check_buf_range(blk_buf, ctx->dev, 0u, (size_t)blk_b, 8u) ||
        !check_buf_range(pay_buf, ctx->dev, 0u, (size_t)max_pay, 4u) ||
        bufs_overlap(src_buf, 0u, (size_t)src_b, blk_buf, 0u, (size_t)blk_b) ||
        bufs_overlap(src_buf, 0u, (size_t)src_b, pay_buf, 0u,
                     (size_t)max_pay) ||
        bufs_overlap(blk_buf, 0u, (size_t)blk_b, pay_buf, 0u,
                     (size_t)max_pay)) {
        return BM_ERR_ARG;
    }

    const uint32_t req_t = (params != NULL) ? params->threads : 0u;
    const uint64_t align_b =
        cacheline_step_u64(sizeof(bm_codec_dfor_block)); // 16 blocks = 384 B
    const int allow_h = (nb >= 2ull * align_b);
    const bm_codec_mode eff =
        resolve_mode(ctx->mode, any_priv, allow_h, n_elems < 65536ull);

    if (eff == BM_CODEC_CPU) {
        uint64_t tot = 0ull;
        st = bm_cpu_codec_delta_for_encode(
            (const uint32_t *)src_buf.contents, n_elems,
            (bm_codec_dfor_block *)blk_buf.contents, pay_buf.contents,
            pay_buf.length, &tot, params);
        if (st == BM_OK) {
            if (payload_bytes_out != NULL) {
                *payload_bytes_out = tot;
            }
            if (info != NULL) {
                info->gpu_ns = 0.0;
                info->bytes_in = src_b;
                info->bytes_out = tot;
            }
        }
        return st;
    }

    pthread_mutex_lock(&ctx->lock);
    BmCodecScratch *sc = ctx->sync_scratch;
    if (!ensure_c_shared(sc, ctx->dev, CSC_SH_SUMMARY, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    double gpu_ns = 0.0;

    if (eff == BM_CODEC_GPU) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_dfor_encode_on_cb(
            ctx, cb, sc, src_buf, 0u, n_elems, blk_buf, 0u, pay_buf, 0u,
            sc->_shared[CSC_SH_SUMMARY], 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        uint64_t tot = 0ull;
        if (st == BM_OK) {
            tot = *(const uint64_t *)sc->_shared[CSC_SH_SUMMARY].contents;
            if (payload_bytes_out != NULL) {
                *payload_bytes_out = tot;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = src_b;
            info->bytes_out = tot;
        }
        return st;
    }

    // BM_CODEC_HETERO: Pass 1 (meta) splits [0, g_b) GPU + [g_b, nb) CPU on
    // 16-block (384B) cache-line boundaries; host scans byte_offset; Pass 2
    // packs on a strictly 128B-aligned payload byte boundary.
    codec_gpu_cache *c = lazy_cache_get(ctx);
    if (c->dfor_meta.maxTotalThreadsPerThreadgroup < 128u ||
        c->dfor_pack.maxTotalThreadsPerThreadgroup < 128u) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t key = hash_u64(0xDF04E0Cu, n_elems);
    const double frac =
        hetero_choose_frac(ctx, CODEC_OP_DFOR_ENC, key, (double)nb, 0.55);
    const uint64_t g_b = hetero_aligned_split_u64(nb, align_b, frac);
    if (g_b == 0ull || g_b >= nb) {
        pthread_mutex_unlock(&ctx->lock);
        uint64_t tot = 0ull;
        st = bm_cpu_codec_delta_for_encode(
            (const uint32_t *)src_buf.contents, n_elems,
            (bm_codec_dfor_block *)blk_buf.contents, pay_buf.contents,
            pay_buf.length, &tot, params);
        if (st == BM_OK) {
            if (payload_bytes_out != NULL) {
                *payload_bytes_out = tot;
            }
            if (info != NULL) {
                info->gpu_ns = 0.0;
                info->bytes_in = src_b;
                info->bytes_out = tot;
            }
        }
        return st;
    }

    const int cal_wait =
        want_hetero_cal_wait(ctx, CODEC_OP_DFOR_ENC, key) || (info != NULL);
    // Pass 1: meta split
    id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
    if (cb1 == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    {
        gpu_dfor_p dp = {n_elems, nb, 0ull, g_b, 0ull, 0u, 0u};
        const uint64_t ntg = (g_b + 3ull) >> 2;
        id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:c->dfor_meta];
        [enc setBuffer:src_buf offset:0 atIndex:0];
        [enc setBuffer:blk_buf offset:0 atIndex:1];
        [enc setBytes:&dp length:sizeof dp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
    uint64_t sig1 = 0ull;
    if (!cal_wait) {
        sig1 = ++ctx->signal;
        [cb1 encodeSignalEvent:ctx->event value:sig1];
    }
    [cb1 commit];

    bm_cpu_codec_delta_for_meta_slice((const uint32_t *)src_buf.contents,
                                      n_elems,
                                      (bm_codec_dfor_block *)blk_buf.contents,
                                      g_b, nb, req_t);
    if (cal_wait) {
        [cb1 waitUntilCompleted];
        if (cb1.status != MTLCommandBufferStatusCompleted) {
            st = BM_ERR_GPU;
        } else if (info != NULL) {
            const CFTimeInterval gs = cb1.GPUStartTime;
            const CFTimeInterval ge = cb1.GPUEndTime;
            gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
    } else {
        st = wait_event_spin(ctx, sig1);
        if (st == BM_OK && cb1.status == MTLCommandBufferStatusError) {
            st = BM_ERR_GPU;
        }
    }
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }

    // Host exclusive scan of byte_offset.
    bm_codec_dfor_block *blks = (bm_codec_dfor_block *)blk_buf.contents;
    uint64_t tot = 0ull;
    for (uint64_t b = 0ull; b < nb; b++) {
        blks[b].byte_offset = tot;
        tot += (uint64_t)blks[b].bit_width * 16ull;
    }
    if (tot == 0ull) {
        pthread_mutex_unlock(&ctx->lock);
        if (payload_bytes_out != NULL) {
            *payload_bytes_out = 0ull;
        }
        if (info != NULL) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = src_b;
            info->bytes_out = 0ull;
        }
        return BM_OK;
    }

    // Pick a split block g_pack near g_b whose payload byte_offset is 128B
    // aligned so GPU [0, g_pack) and CPU [g_pack, nb) touch disjoint lines.
    uint64_t g_pack = 0ull;
    for (uint64_t d = 0ull; d < nb; d++) {
        if (g_b + d < nb && (blks[g_b + d].byte_offset & 127ull) == 0ull) {
            g_pack = g_b + d;
            break;
        }
        if (d > 0ull && d < g_b &&
            (blks[g_b - d].byte_offset & 127ull) == 0ull) {
            g_pack = g_b - d;
            break;
        }
    }

    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
    if (cb2 == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    const uint64_t gpu_end = (g_pack > 0ull && g_pack < nb) ? g_pack : nb;
    {
        gpu_dfor_p dp = {n_elems, nb, 0ull, gpu_end, tot, 0u, 0u};
        const uint64_t ntg = (gpu_end + 3ull) >> 2;
        id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:c->dfor_pack];
        [enc setBuffer:src_buf offset:0 atIndex:0];
        [enc setBuffer:blk_buf offset:0 atIndex:1];
        [enc setBuffer:pay_buf offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof dp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
    uint64_t sig2 = 0ull;
    if (!cal_wait) {
        sig2 = ++ctx->signal;
        [cb2 encodeSignalEvent:ctx->event value:sig2];
    }
    const uint64_t t_commit_up = host_uptime_ns();
    const uint64_t t_gpu0 = bm_cpu_now_ns();
    [cb2 commit];

    const uint64_t t_cpu0 = bm_cpu_now_ns();
    if (gpu_end < nb) {
        bm_cpu_codec_delta_for_pack_slice((const uint32_t *)src_buf.contents,
                                          n_elems, blks,
                                          (uint8_t *)pay_buf.contents, gpu_end,
                                          nb, req_t);
    }
    const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

    int gpu_early = 0;
    if (cal_wait) {
        [cb2 waitUntilCompleted];
        if (cb2.status != MTLCommandBufferStatusCompleted) {
            st = BM_ERR_GPU;
        } else if (info != NULL) {
            const CFTimeInterval gs = cb2.GPUStartTime;
            const CFTimeInterval ge = cb2.GPUEndTime;
            gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
    } else {
        gpu_early = (ctx->event.signaledValue >= sig2) ? 1 : 0;
        st = wait_event_spin(ctx, sig2);
        if (st == BM_OK && cb2.status == MTLCommandBufferStatusError) {
            st = BM_ERR_GPU;
        }
    }
    const uint64_t gpu_wall = bm_cpu_now_ns() - t_gpu0;
    if (st == BM_OK && gpu_end < nb) {
        hetero_record(ctx, CODEC_OP_DFOR_ENC, key, (double)gpu_end,
                      (double)(nb - gpu_end), t_commit_up, cb2, cpu_dur,
                      gpu_wall, cal_wait, gpu_early);
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK) {
        if (payload_bytes_out != NULL) {
            *payload_bytes_out = tot;
        }
        if (info != NULL) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = src_b;
            info->bytes_out = tot;
        }
    }
    return st;
}

bm_status bm_gpu_codec_delta_for_decode(bm_gpu_codec *ctx, void *blocks_buf_raw,
                                        void *payload_buf_raw,
                                        size_t payload_bytes, uint64_t n_elems,
                                        void *dst_buf_raw,
                                        const bm_codec_params *params,
                                        bm_codec_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> blk_buf = (__bridge id<MTLBuffer>)blocks_buf_raw;
    id<MTLBuffer> pay_buf = (__bridge id<MTLBuffer>)payload_buf_raw;
    id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst_buf_raw;
    const int any_priv = is_buf_private(blk_buf) || is_buf_private(pay_buf) ||
                         is_buf_private(dst_buf);
    if (any_priv &&
        (ctx->mode == BM_CODEC_CPU || ctx->mode == BM_CODEC_HETERO)) {
        return BM_ERR_ARG;
    }
    if (n_elems == 0ull) {
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = 0ull;
            info->bytes_out = 0ull;
        }
        return BM_OK;
    }
    const uint64_t nb = bm_codec_delta_for_blocks(n_elems);
    uint64_t blk_b = 0ull;
    uint64_t dst_b = 0ull;
    if (mul_u64_ovf(nb, sizeof(bm_codec_dfor_block), &blk_b) ||
        mul_u64_ovf(n_elems, 4ull, &dst_b)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(blk_buf, ctx->dev, 0u, (size_t)blk_b, 8u) ||
        !check_buf_range(dst_buf, ctx->dev, 0u, (size_t)dst_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (payload_bytes > 0u &&
        !check_buf_range(pay_buf, ctx->dev, 0u, payload_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (pay_buf != nil && pay_buf.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(blk_buf, 0u, (size_t)blk_b, dst_buf, 0u, (size_t)dst_b) ||
        (payload_bytes > 0u &&
         bufs_overlap(pay_buf, 0u, payload_bytes, dst_buf, 0u,
                      (size_t)dst_b))) {
        return BM_ERR_ARG;
    }

    const uint32_t req_t = (params != NULL) ? params->threads : 0u;
    const int allow_h = (nb >= 2ull);
    const bm_codec_mode eff =
        resolve_mode(ctx->mode, any_priv, allow_h, n_elems < 65536ull);

    if (eff == BM_CODEC_CPU) {
        st = bm_cpu_codec_delta_for_decode(
            (const bm_codec_dfor_block *)blk_buf.contents,
            payload_bytes > 0u ? pay_buf.contents : NULL, payload_bytes,
            n_elems, (uint32_t *)dst_buf.contents, params);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = (uint64_t)payload_bytes;
            info->bytes_out = dst_b;
        }
        return st;
    }

    pthread_mutex_lock(&ctx->lock);
    BmCodecScratch *sc = ctx->sync_scratch;
    if (!ensure_c_shared(sc, ctx->dev, CSC_SH_SUMMARY, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    double gpu_ns = 0.0;

    if (eff == BM_CODEC_GPU) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_dfor_decode_slice_on_cb(
            ctx, cb, sc, blk_buf, 0u, pay_buf, 0u, payload_bytes, n_elems,
            dst_buf, 0u, sc->_shared[CSC_SH_SUMMARY], 0u, 0ull, nb);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        if (st == BM_OK &&
            *(const uint32_t *)sc->_shared[CSC_SH_SUMMARY].contents != 0u) {
            st = BM_ERR_ARG;
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = (uint64_t)payload_bytes;
            info->bytes_out = dst_b;
        }
        return st;
    }

    // BM_CODEC_HETERO: dst block = 512 B (128B aligned for any g_b).
    const uint64_t key = hash_u64(0xDF04DECull, n_elems);
    const double frac =
        hetero_choose_frac(ctx, CODEC_OP_DFOR_DEC, key, (double)nb, 0.55);
    const uint64_t g_b = hetero_aligned_split_u64(nb, 1ull, frac);
    if (g_b == 0ull || g_b >= nb) {
        pthread_mutex_unlock(&ctx->lock);
        st = bm_cpu_codec_delta_for_decode(
            (const bm_codec_dfor_block *)blk_buf.contents,
            payload_bytes > 0u ? pay_buf.contents : NULL, payload_bytes,
            n_elems, (uint32_t *)dst_buf.contents, params);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = (uint64_t)payload_bytes;
            info->bytes_out = dst_b;
        }
        return st;
    }

    const int cal_wait =
        want_hetero_cal_wait(ctx, CODEC_OP_DFOR_DEC, key) || (info != NULL);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_dfor_decode_slice_on_cb(
        ctx, cb, sc, blk_buf, 0u, pay_buf, 0u, payload_bytes, n_elems, dst_buf,
        0u, sc->_shared[CSC_SH_SUMMARY], 0u, 0ull, g_b);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++ctx->signal;
        [cb encodeSignalEvent:ctx->event value:sig];
    }
    const uint64_t t_commit_up = host_uptime_ns();
    const uint64_t t_gpu0 = bm_cpu_now_ns();
    [cb commit];

    const uint64_t t_cpu0 = bm_cpu_now_ns();
    const bm_status cpu_st = bm_cpu_codec_delta_for_decode_slice(
        (const bm_codec_dfor_block *)blk_buf.contents,
        payload_bytes > 0u ? (const uint8_t *)pay_buf.contents : NULL,
        payload_bytes, n_elems, (uint32_t *)dst_buf.contents, g_b, nb, req_t);
    const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

    int gpu_early = 0;
    if (cal_wait) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            st = BM_ERR_GPU;
        } else if (info != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
    } else {
        gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
        st = wait_event_spin(ctx, sig);
        if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
            st = BM_ERR_GPU;
        }
    }
    const uint64_t gpu_wall = bm_cpu_now_ns() - t_gpu0;
    if (st == BM_OK) {
        if (*(const uint32_t *)sc->_shared[CSC_SH_SUMMARY].contents != 0u) {
            st = BM_ERR_ARG;
        } else if (cpu_st != BM_OK) {
            st = cpu_st;
        } else {
            hetero_record(ctx, CODEC_OP_DFOR_DEC, key, (double)g_b,
                          (double)(nb - g_b), t_commit_up, cb, cpu_dur,
                          gpu_wall, cal_wait, gpu_early);
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK && info != NULL) {
        info->gpu_ns = gpu_ns;
        info->bytes_in = (uint64_t)payload_bytes;
        info->bytes_out = dst_b;
    }
    return st;
}

static bm_status bss_sync_common(bm_gpu_codec *ctx, void *src_buf_raw,
                                 uint64_t n_elems, bm_codec_bss_dtype dtype,
                                 void *dst_buf_raw,
                                 const bm_codec_params *params,
                                 bm_codec_info *info, int is_decode)
{
    if (ctx == NULL ||
        (dtype != BM_CODEC_BSS_F32 && dtype != BM_CODEC_BSS_F64)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src_buf_raw;
    id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst_buf_raw;
    const int any_priv = is_buf_private(src_buf) || is_buf_private(dst_buf);
    if (any_priv &&
        (ctx->mode == BM_CODEC_CPU || ctx->mode == BM_CODEC_HETERO)) {
        return BM_ERR_ARG;
    }
    if (n_elems == 0ull) {
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = 0ull;
            info->bytes_out = 0ull;
        }
        return BM_OK;
    }
    const uint64_t eb = (dtype == BM_CODEC_BSS_F64) ? 8ull : 4ull;
    uint64_t total_b = 0ull;
    if (mul_u64_ovf(n_elems, eb, &total_b)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(src_buf, ctx->dev, 0u, (size_t)total_b, 1u) ||
        !check_buf_range(dst_buf, ctx->dev, 0u, (size_t)total_b, 1u) ||
        bufs_overlap(src_buf, 0u, (size_t)total_b, dst_buf, 0u,
                     (size_t)total_b)) {
        return BM_ERR_ARG;
    }

    const uint32_t req_t = (params != NULL) ? params->threads : 0u;
    const uint64_t align_e = is_decode ? cacheline_step_u64(eb) : 128ull;
    const int odd_enc = (!is_decode && (n_elems & 127ull) != 0ull);
    const uint64_t min_h = odd_enc ? 512ull : (2ull * align_e);
    const int allow_h = (n_elems >= min_h);
    const bm_codec_mode eff =
        resolve_mode(ctx->mode, any_priv, allow_h, total_b < 262144ull);

    if (eff == BM_CODEC_CPU) {
        if (is_decode) {
            bm_cpu_codec_bss_decode_slice((const uint8_t *)src_buf.contents,
                                          n_elems, dtype,
                                          (uint8_t *)dst_buf.contents, 0ull,
                                          n_elems, req_t);
        } else {
            bm_cpu_codec_bss_encode_slice((const uint8_t *)src_buf.contents,
                                          n_elems, dtype,
                                          (uint8_t *)dst_buf.contents, 0ull,
                                          n_elems, req_t);
        }
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = total_b;
            info->bytes_out = total_b;
        }
        return BM_OK;
    }

    pthread_mutex_lock(&ctx->lock);
    double gpu_ns = 0.0;

    if (eff == BM_CODEC_GPU) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_bss_slice_on_cb(ctx, cb, src_buf, 0u, dst_buf, 0u, n_elems,
                                    dtype, 0ull, n_elems, is_decode);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = total_b;
            info->bytes_out = total_b;
        }
        return st;
    }

    // BM_CODEC_HETERO: strict 128B cache-line disjoint split. When encode has
    // n_elems % 128 != 0, stream boundaries (k + 1) * n_elems are not 128B
    // aligned, so leave 128-elem guard seams at BOTH [0, 128) (separating
    // stream k's CPU tail from stream k+1's GPU head) and [g - 128, g)
    // (separating GPU from CPU within each stream) and finish both on CPU
    // after GPU completion.
    const int op = is_decode ? CODEC_OP_BSS_DEC : CODEC_OP_BSS_ENC;
    const uint64_t key =
        hash_u64(hash_u64(is_decode ? 0xB55DECull : 0xB55E0Cull, n_elems),
                 (uint64_t)dtype);
    const double frac = hetero_choose_frac(ctx, op, key, (double)n_elems, 0.55);
    uint64_t g = hetero_aligned_split_u64(n_elems, align_e, frac);
    if (odd_enc && g > 0ull && g < 384ull) {
        g = 384ull;
    }
    if (g == 0ull || g >= n_elems) {
        pthread_mutex_unlock(&ctx->lock);
        if (is_decode) {
            bm_cpu_codec_bss_decode_slice((const uint8_t *)src_buf.contents,
                                          n_elems, dtype,
                                          (uint8_t *)dst_buf.contents, 0ull,
                                          n_elems, req_t);
        } else {
            bm_cpu_codec_bss_encode_slice((const uint8_t *)src_buf.contents,
                                          n_elems, dtype,
                                          (uint8_t *)dst_buf.contents, 0ull,
                                          n_elems, req_t);
        }
        if (info != NULL) {
            info->gpu_ns = 0.0;
            info->bytes_in = total_b;
            info->bytes_out = total_b;
        }
        return BM_OK;
    }

    const uint64_t gpu_start = odd_enc ? 128ull : 0ull;
    const uint64_t gpu_end = odd_enc ? (g - 128ull) : g;
    const int cal_wait = want_hetero_cal_wait(ctx, op, key) || (info != NULL);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_bss_slice_on_cb(ctx, cb, src_buf, 0u, dst_buf, 0u, n_elems,
                                dtype, gpu_start, gpu_end, is_decode);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++ctx->signal;
        [cb encodeSignalEvent:ctx->event value:sig];
    }
    const uint64_t t_commit_up = host_uptime_ns();
    const uint64_t t_gpu0 = bm_cpu_now_ns();
    [cb commit];

    const uint64_t t_cpu0 = bm_cpu_now_ns();
    if (is_decode) {
        bm_cpu_codec_bss_decode_slice((const uint8_t *)src_buf.contents,
                                      n_elems, dtype,
                                      (uint8_t *)dst_buf.contents, g, n_elems,
                                      req_t);
    } else {
        bm_cpu_codec_bss_encode_slice((const uint8_t *)src_buf.contents,
                                      n_elems, dtype,
                                      (uint8_t *)dst_buf.contents, g, n_elems,
                                      req_t);
    }
    const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

    int gpu_early = 0;
    if (cal_wait) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            st = BM_ERR_GPU;
        } else if (info != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
    } else {
        gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
        st = wait_event_spin(ctx, sig);
        if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
            st = BM_ERR_GPU;
        }
    }
    const uint64_t gpu_wall = bm_cpu_now_ns() - t_gpu0;
    if (st == BM_OK) {
        if (odd_enc) {
            bm_cpu_codec_bss_encode_slice((const uint8_t *)src_buf.contents,
                                          n_elems, dtype,
                                          (uint8_t *)dst_buf.contents, 0ull,
                                          128ull, 1u);
            bm_cpu_codec_bss_encode_slice((const uint8_t *)src_buf.contents,
                                          n_elems, dtype,
                                          (uint8_t *)dst_buf.contents, gpu_end,
                                          g, 1u);
        }
        hetero_record(ctx, op, key, (double)(gpu_end - gpu_start),
                      (double)(n_elems - g), t_commit_up, cb, cpu_dur, gpu_wall,
                      cal_wait, gpu_early);
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK && info != NULL) {
        info->gpu_ns = gpu_ns;
        info->bytes_in = total_b;
        info->bytes_out = total_b;
    }
    return st;
}

bm_status bm_gpu_codec_bss_encode(bm_gpu_codec *ctx, void *src_buf,
                                  uint64_t n_elems, bm_codec_bss_dtype dtype,
                                  void *dst_buf, const bm_codec_params *params,
                                  bm_codec_info *info)
{
    return bss_sync_common(ctx, src_buf, n_elems, dtype, dst_buf, params, info,
                           0);
}

bm_status bm_gpu_codec_bss_decode(bm_gpu_codec *ctx, void *src_buf,
                                  uint64_t n_elems, bm_codec_bss_dtype dtype,
                                  void *dst_buf, const bm_codec_params *params,
                                  bm_codec_info *info)
{
    return bss_sync_common(ctx, src_buf, n_elems, dtype, dst_buf, params, info,
                           1);
}
