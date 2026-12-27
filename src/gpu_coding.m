// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/coding.h>
#include <baremetal/timing.h>

#define HIDDEN __attribute__((visibility("hidden")))

// Hidden helpers from src/cpu_coding.c: field tables, the reconstruction and
// locator planners shared with the GPU path, and the range kernels that
// BM_CODING_HETERO runs on the CPU next to the GPU on unified memory.
HIDDEN const uint8_t *bm_coding_gf8_exp_table(void);
HIDDEN const uint8_t *bm_coding_gf8_log_table(void);
HIDDEN const uint16_t *bm_coding_gf16_log_table(void);
HIDDEN const uint16_t *bm_coding_gf16_exp_table(void);
HIDDEN void bm_coding_cpu_gf8_mm(uint32_t rows_out, uint32_t rows_in,
                                 const uint8_t *mat, const uint8_t *const *in,
                                 uint8_t *const *out, uint64_t c0, uint64_t c1,
                                 uint32_t threads);
HIDDEN bm_status bm_coding_rs_recon_plan(uint32_t k, uint32_t m,
                                         const uint32_t *erased,
                                         uint32_t n_erased, uint32_t *src,
                                         uint8_t *mat);
HIDDEN bm_status bm_coding_cpu_fft_encode_cols(uint32_t k, uint32_t m,
                                               uint64_t len,
                                               const uint8_t *data,
                                               uint8_t *parity, uint64_t c0,
                                               uint64_t c1, uint32_t threads);
HIDDEN bm_status bm_coding_fft_locator(uint32_t k, uint32_t m,
                                       const uint32_t *erased,
                                       uint32_t n_erased, uint16_t *loc,
                                       uint32_t *pos);
HIDDEN bm_status bm_coding_cpu_fft_reconstruct_cols(
    uint32_t k, uint32_t m, uint64_t len, const uint8_t *shards,
    const uint32_t *erased, uint32_t n_erased, const uint16_t *loc,
    const uint32_t *pos, uint8_t *out, uint64_t c0, uint64_t c1,
    uint32_t threads);
HIDDEN uint64_t bm_coding_cpu_rs_decode_range(uint32_t n, uint32_t k,
                                              const uint8_t *in,
                                              const uint8_t *mask, uint8_t *out,
                                              int32_t *corrected, uint64_t b0,
                                              uint64_t b1, uint32_t threads);
HIDDEN uint64_t bm_coding_cpu_rlnc_range(uint32_t k, uint64_t len,
                                         const uint8_t *coef,
                                         const uint8_t *payload, uint8_t *out,
                                         uint32_t *rank, uint64_t b0,
                                         uint64_t b1, uint32_t threads);
HIDDEN bm_status bm_coding_check_erased(uint32_t total, const uint32_t *erased,
                                        uint32_t n_erased);

#define COD_SPIN_TIMEOUT_NS 60000000000ull
#define COD_HETERO_CAL_CALLS 4u
#define COD_HETERO_RATE_WEIGHT 0.25
#define COD_HETERO_SNAP_RATIO 1.35
#define COD_HETERO_OH_CAP_NS 250000ull
#define COD_HETERO_MIN_FRAC 0.10
#define COD_HETERO_MAX_FRAC 0.992
#define COD_HETERO_HYSTERESIS 0.015
#define COD_HETERO_INIT_FRAC 0.70
#define COD_HETERO_RECAL_CALLS 64u
#define COD_HETERO_PROBE_SHIFT_MAX 6u
#define COD_HETERO_CLEAR_WIN 0.6
#define COD_HETERO_WALL_CREEP 1.0625
// Bytes of GPU scratch one call keeps per working array; larger jobs run in
// column or batch slices that reuse it.
#define COD_SCRATCH_BUDGET ((uint64_t)64u << 20)
#define COD_LINE 128u
#define COD_MAX_GROUPS 0xFFFFu
#define COD_ALG_TG_BYTES 31232u

enum {
    F_INV = 1u,
    F_LMAP = 2u,
    F_LSCALE = 4u,
    F_SMAP = 8u,
    F_SSCALE = 16u,
    F_DERIV = 32u,
    F_NOMAIN = 64u,
    F_DACC = 128u,
    F_NOBF = 256u,
    F_ACT = 512u,
    F_ALS = 1024u,
    F_ALD = 2048u
};

typedef struct cod_mm_p {
    uint64_t out_base;
    uint64_t out_stride;
    uint64_t blk_in;
    uint64_t blk_out;
    uint64_t col0;
    uint32_t rows_in;
    uint32_t rows_out;
    uint32_t groups;
    uint32_t words;
    uint32_t cols;
    uint32_t tab_blk;
} cod_mm_p;

typedef struct cod_copy_p {
    uint64_t src_off;
    uint64_t dst_off;
    uint64_t bytes;
    uint64_t wide;
} cod_copy_p;

typedef struct cod_inv_p {
    uint64_t coef_base;
    uint64_t rank_base;
    uint32_t k;
    uint32_t groups;
    uint32_t tab_blk;
    uint32_t pad;
} cod_inv_p;

typedef struct cod_syn_p {
    uint64_t in_base;
    uint32_t n;
    uint32_t nsym;
    uint32_t groups;
    uint32_t count;
    uint32_t nsp4;
    uint32_t pad;
} cod_syn_p;

typedef struct cod_alg_p {
    uint64_t mask_base;
    uint64_t out_base;
    uint64_t corr_base;
    uint32_t n;
    uint32_t nsym;
    uint32_t count;
    uint32_t nsp4;
    uint32_t arr;
    uint32_t has_mask;
} cod_alg_p;

typedef struct cod_fp {
    uint64_t src_base;
    uint64_t dst_base;
    uint64_t dst2_base;
    uint64_t src_rs;
    uint64_t dst_rs;
    uint64_t src_zs;
    uint64_t dst_zs;
    uint64_t col0;
    uint32_t lo;
    uint32_t pos0;
    uint32_t posz;
    uint32_t pairs;
    uint32_t syms;
    uint32_t flags;
    uint32_t mapz;
    uint32_t nch;
} cod_fp;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_coding_mode m)
{
    return m >= BM_CODING_AUTO && m <= BM_CODING_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_buf_range(id<MTLBuffer> buf, id<MTLDevice> dev,
                                  size_t off, uint64_t need, size_t align)
{
    if (buf == nil || buf.device != dev || (off % align) != 0u) return 0;
    if (off > buf.length || need > (uint64_t)(buf.length - off)) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, uint64_t a_len,
                               id<MTLBuffer> b, size_t b_off, uint64_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    if (a_off < b_off) return (uint64_t)(b_off - a_off) < a_len;
    return (uint64_t)(a_off - b_off) < b_len;
}

static inline int host_overlaps_buf(const void *p, uint64_t bytes,
                                    id<MTLBuffer> buf, size_t off,
                                    uint64_t len)
{
    if (p == NULL || buf == nil || bytes == 0u || len == 0u) return 0;
    if (buf.storageMode == MTLStorageModePrivate || buf.contents == NULL) {
        return 0;
    }
    const uintptr_t a = (uintptr_t)p;
    const uintptr_t b = (uintptr_t)buf.contents + off;
    if (a < b) return (uint64_t)(b - a) < bytes;
    return (uint64_t)(a - b) < len;
}

static inline int mul_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0u && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline uint32_t next_pow2_u32(uint32_t v)
{
    uint32_t p = 1u;
    while (p < v) p <<= 1;
    return p;
}

static inline uint32_t log2_u32(uint32_t v)
{
    uint32_t l = 0u;
    while ((1u << l) < v) l++;
    return l;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    const uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    return (a / gcd_u64(a, b)) * b;
}

static uint64_t mix_key(uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    uint64_t h = a * 0x9e3779b97f4a7c15ull;
    h ^= (b + 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2));
    h ^= (c + 0x94d049bb133111ebull + (h << 6) + (h >> 2));
    h ^= (d + 0x517cc1b727220a95ull + (h << 6) + (h >> 2));
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

static uint32_t resolve_threads(const bm_coding_params *params, uint64_t bytes)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    uint32_t nt = bm_linalg_parts_for((size_t)bytes);
    if (nt == 0u) nt = 1u;
    if (nt > BM_CODING_MAX_THREADS) nt = BM_CODING_MAX_THREADS;
    return nt;
}

static inline uint64_t round_up_u64(uint64_t v, uint64_t a)
{
    return (v + a - 1u) / a * a;
}

static inline NSUInteger tg_width(id<MTLComputePipelineState> pso,
                                  NSUInteger want)
{
    NSUInteger w = pso.maxTotalThreadsPerThreadgroup;
    if (w > want) w = want;
    if (w >= 32u) w &= ~(NSUInteger)31u;
    return w == 0u ? 1u : w;
}

// ---------------------------------------------------------------------------
// Metal kernels (MSL compiled at runtime)
// ---------------------------------------------------------------------------

static const char *const kCodMslHead =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "#define F_INV 1u\n"
    "#define F_LMAP 2u\n"
    "#define F_LSCALE 4u\n"
    "#define F_SMAP 8u\n"
    "#define F_SSCALE 16u\n"
    "#define F_DERIV 32u\n"
    "#define F_NOMAIN 64u\n"
    "#define F_DACC 128u\n"
    "#define F_NOBF 256u\n"
    "#define F_ACT 512u\n"
    "#define F_ALS 1024u\n"
    "#define F_ALD 2048u\n"
    "\n"
    "struct cod_mm_p {\n"
    "    ulong out_base;\n"
    "    ulong out_stride;\n"
    "    ulong blk_in;\n"
    "    ulong blk_out;\n"
    "    ulong col0;\n"
    "    uint rows_in;\n"
    "    uint rows_out;\n"
    "    uint groups;\n"
    "    uint words;\n"
    "    uint cols;\n"
    "    uint tab_blk;\n"
    "};\n"
    "\n"
    "struct cod_copy_p {\n"
    "    ulong src_off;\n"
    "    ulong dst_off;\n"
    "    ulong bytes;\n"
    "    ulong wide;\n"
    "};\n"
    "\n"
    "struct cod_inv_p {\n"
    "    ulong coef_base;\n"
    "    ulong rank_base;\n"
    "    uint k;\n"
    "    uint groups;\n"
    "    uint tab_blk;\n"
    "    uint pad;\n"
    "};\n"
    "\n"
    "struct cod_syn_p {\n"
    "    ulong in_base;\n"
    "    uint n;\n"
    "    uint nsym;\n"
    "    uint groups;\n"
    "    uint count;\n"
    "    uint nsp4;\n"
    "    uint pad;\n"
    "};\n"
    "\n"
    "struct cod_alg_p {\n"
    "    ulong mask_base;\n"
    "    ulong out_base;\n"
    "    ulong corr_base;\n"
    "    uint n;\n"
    "    uint nsym;\n"
    "    uint count;\n"
    "    uint nsp4;\n"
    "    uint arr;\n"
    "    uint has_mask;\n"
    "};\n"
    "\n"
    "struct cod_fp {\n"
    "    ulong src_base;\n"
    "    ulong dst_base;\n"
    "    ulong dst2_base;\n"
    "    ulong src_rs;\n"
    "    ulong dst_rs;\n"
    "    ulong src_zs;\n"
    "    ulong dst_zs;\n"
    "    ulong col0;\n"
    "    uint lo;\n"
    "    uint pos0;\n"
    "    uint posz;\n"
    "    uint pairs;\n"
    "    uint syms;\n"
    "    uint flags;\n"
    "    uint mapz;\n"
    "    uint nch;\n"
    "};\n";

static const char *const kCodMslPart1 =
    "// ---------------------------------------------------------------------------\n"
    "// GF(2^8): threadgroup log/exp tables. log(0) = 511 and exp[i] = 0 for\n"
    "// i >= 511, so one lookup covers zero operands.\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "static inline void g8_init(threadgroup ushort *tlog, threadgroup uchar *texp,\n"
    "                           uint tid, uint nt)\n"
    "{\n"
    "    for (uint i = tid; i < 1024u; i += nt) {\n"
    "        texp[i] = i < 511u ? G8E[i % 255u] : (uchar)0;\n"
    "    }\n"
    "    for (uint i = tid; i < 256u; i += nt) {\n"
    "        tlog[i] = i == 0u ? (ushort)511 : (ushort)G8L[i];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "static inline uchar g8m(threadgroup const ushort *tlog,\n"
    "                        threadgroup const uchar *texp, uchar a, uchar b)\n"
    "{\n"
    "    return texp[(uint)tlog[a] + (uint)tlog[b]];\n"
    "}\n"
    "\n"
    "static inline uint mod255(uint x)\n"
    "{\n"
    "    uint y = (x & 255u) + (x >> 8);\n"
    "    y = (y & 255u) + (y >> 8);\n"
    "    return y == 255u ? 0u : y;\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// GF(2^8) matrix times rows. Entry l of a table row holds, in byte r, the\n"
    "// product of coefficient r of a four-row group with nibble value l (l < 16)\n"
    "// or (l - 16) << 4, so two shuffles multiply a byte by four coefficients.\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "template <bool AL>\n"
    "static inline uint mm_load(device const uchar *b, ulong off, uint w, uint cols)\n"
    "{\n"
    "    if (AL) return *(device const uint *)(b + off + 4ul * w);\n"
    "    uint x = 0u;\n"
    "    for (uint i = 0u; i < 4u; i++) {\n"
    "        const uint c = 4u * w + i;\n"
    "        if (c < cols) x |= (uint)b[off + c] << (8u * i);\n"
    "    }\n"
    "    return x;\n"
    "}\n"
    "\n"
    "template <bool AL>\n"
    "static inline void mm_store(device uchar *b, ulong off, uint w, uint cols,\n"
    "                            uint x)\n"
    "{\n"
    "    if (AL) {\n"
    "        *(device uint *)(b + off + 4ul * w) = x;\n"
    "        return;\n"
    "    }\n"
    "    for (uint i = 0u; i < 4u; i++) {\n"
    "        const uint c = 4u * w + i;\n"
    "        if (c < cols) b[off + c] = (uchar)(x >> (8u * i));\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline uint mm_pick(uint a0, uint a1, uint a2, uint a3, uint r)\n"
    "{\n"
    "    const uint s = 8u * r;\n"
    "    return ((a0 >> s) & 255u) | (((a1 >> s) & 255u) << 8) |\n"
    "           (((a2 >> s) & 255u) << 16) | (((a3 >> s) & 255u) << 24);\n"
    "}\n"
    "\n"
    "template <bool AL>\n"
    "static inline void mm_body(device const uchar *in, device uchar *out,\n"
    "                           device const uint *tab, constant ulong *rowoff,\n"
    "                           constant cod_mm_p &p, uint2 tgp, uint tid,\n"
    "                           uint nt, uint sl)\n"
    "{\n"
    "    const uint blk = tgp.y;\n"
    "    const uint w0 = tgp.x * 2u * nt + tid;\n"
    "    const uint w1 = w0 + nt;\n"
    "    const bool v0 = w0 < p.words;\n"
    "    const bool v1 = w1 < p.words;\n"
    "    device const uint *tb = tab + (ulong)blk * p.tab_blk;\n"
    "    const ulong ib = (ulong)blk * p.blk_in + p.col0;\n"
    "    const ulong ob = p.out_base + (ulong)blk * p.blk_out;\n"
    "    for (uint g0 = 0u; g0 < p.groups; g0 += 4u) {\n"
    "        const uint ng = min(4u, p.groups - g0);\n"
    "        uint a0[4][4];\n"
    "        uint a1[4][4];\n"
    "        for (uint g = 0u; g < 4u; g++) {\n"
    "            for (uint b = 0u; b < 4u; b++) {\n"
    "                a0[g][b] = 0u;\n"
    "                a1[g][b] = 0u;\n"
    "            }\n"
    "        }\n"
    "        for (uint j = 0u; j < p.rows_in; j++) {\n"
    "            const ulong ro = rowoff[j] + ib;\n"
    "            const uint x0 = v0 ? mm_load<AL>(in, ro, w0, p.cols) : 0u;\n"
    "            const uint x1 = v1 ? mm_load<AL>(in, ro, w1, p.cols) : 0u;\n"
    "            ushort l0[4], h0[4], l1[4], h1[4];\n"
    "            for (uint b = 0u; b < 4u; b++) {\n"
    "                l0[b] = (ushort)((x0 >> (8u * b)) & 15u);\n"
    "                h0[b] = (ushort)(((x0 >> (8u * b + 4u)) & 15u) | 16u);\n"
    "                l1[b] = (ushort)((x1 >> (8u * b)) & 15u);\n"
    "                h1[b] = (ushort)(((x1 >> (8u * b + 4u)) & 15u) | 16u);\n"
    "            }\n"
    "            device const uint *tj =\n"
    "                tb + ((ulong)g0 * p.rows_in + j) * 32u + sl;\n"
    "            for (uint g = 0u; g < 4u; g++) {\n"
    "                if (g < ng) {\n"
    "                    const uint t = tj[(ulong)g * p.rows_in * 32u];\n"
    "                    for (uint b = 0u; b < 4u; b++) {\n"
    "                        a0[g][b] ^= simd_shuffle(t, l0[b]) ^ simd_shuffle(t, h0[b]);\n"
    "                        a1[g][b] ^= simd_shuffle(t, l1[b]) ^ simd_shuffle(t, h1[b]);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (uint g = 0u; g < 4u; g++) {\n"
    "            if (g >= ng) break;\n"
    "            for (uint r = 0u; r < 4u; r++) {\n"
    "                const uint row = (g0 + g) * 4u + r;\n"
    "                if (row >= p.rows_out) break;\n"
    "                const ulong oo = ob + (ulong)row * p.out_stride;\n"
    "                if (v0) {\n"
    "                    mm_store<AL>(out, oo, w0, p.cols,\n"
    "                                 mm_pick(a0[g][0], a0[g][1], a0[g][2], a0[g][3], r));\n"
    "                }\n"
    "                if (v1) {\n"
    "                    mm_store<AL>(out, oo, w1, p.cols,\n"
    "                                 mm_pick(a1[g][0], a1[g][1], a1[g][2], a1[g][3], r));\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cod_mm_al(device const uchar *in [[buffer(0)]],\n"
    "                      device uchar *out [[buffer(1)]],\n"
    "                      device const uint *tab [[buffer(2)]],\n"
    "                      constant ulong *rowoff [[buffer(3)]],\n"
    "                      constant cod_mm_p &p [[buffer(4)]],\n"
    "                      uint3 tgp [[threadgroup_position_in_grid]],\n"
    "                      uint3 tpos [[thread_position_in_threadgroup]],\n"
    "                      uint3 tdim [[threads_per_threadgroup]])\n"
    "{\n"
    "    mm_body<true>(in, out, tab, rowoff, p, tgp.xy, tpos.x, tdim.x, tpos.x & 31u);\n"
    "}\n"
    "\n"
    "kernel void cod_mm_un(device const uchar *in [[buffer(0)]],\n"
    "                      device uchar *out [[buffer(1)]],\n"
    "                      device const uint *tab [[buffer(2)]],\n"
    "                      constant ulong *rowoff [[buffer(3)]],\n"
    "                      constant cod_mm_p &p [[buffer(4)]],\n"
    "                      uint3 tgp [[threadgroup_position_in_grid]],\n"
    "                      uint3 tpos [[thread_position_in_threadgroup]],\n"
    "                      uint3 tdim [[threads_per_threadgroup]])\n"
    "{\n"
    "    mm_body<false>(in, out, tab, rowoff, p, tgp.xy, tpos.x, tdim.x, tpos.x & 31u);\n"
    "}\n"
    "\n"
    "kernel void cod_copy(device const uchar *src [[buffer(0)]],\n"
    "                     device uchar *dst [[buffer(1)]],\n"
    "                     constant cod_copy_p &p [[buffer(2)]],\n"
    "                     uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const ulong i = (ulong)gid * 16ul;\n"
    "    if (i >= p.bytes) return;\n"
    "    if (p.wide != 0ul && i + 16ul <= p.bytes) {\n"
    "        *(device uint4 *)(dst + p.dst_off + i) =\n"
    "            *(device const uint4 *)(src + p.src_off + i);\n"
    "        return;\n"
    "    }\n"
    "    const ulong e = min(i + 16ul, p.bytes);\n"
    "    for (ulong b = i; b < e; b++) dst[p.dst_off + b] = src[p.src_off + b];\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// Batched GF(2^8) inverse: one threadgroup per block, Gauss-Jordan on\n"
    "// [A | I] with the first nonzero pivot, then the shuffle tables of A^-1\n"
    "// (zero when A is singular, so the product kernel writes zeros).\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "kernel void cod_rlnc_inv(device const uchar *coef [[buffer(0)]],\n"
    "                         device uint *tab [[buffer(1)]],\n"
    "                         device uchar *rankb [[buffer(2)]],\n"
    "                         constant cod_inv_p &p [[buffer(3)]],\n"
    "                         uint b [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_index_in_threadgroup]],\n"
    "                         uint nt [[threads_per_threadgroup]],\n"
    "                         uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                         uint sl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    threadgroup uchar aug[64 * 128];\n"
    "    threadgroup ushort tlog[256];\n"
    "    threadgroup uchar texp[1024];\n"
    "    threadgroup uchar fac[64];\n"
    "    threadgroup uint piv;\n"
    "    g8_init(tlog, texp, tid, nt);\n"
    "    const uint k = p.k;\n"
    "    const uint w = 2u * k;\n"
    "    device const uchar *A = coef + p.coef_base + (ulong)b * k * k;\n"
    "    for (uint e = tid; e < k * w; e += nt) {\n"
    "        const uint r = e / w;\n"
    "        const uint c = e - r * w;\n"
    "        aug[e] = c < k ? A[r * k + c] : (uchar)(c - k == r ? 1u : 0u);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint rank = 0u;\n"
    "    for (uint c = 0u; c < k && rank < k; c++) {\n"
    "        if (sg == 0u) {\n"
    "            uint best = 0xFFFFu;\n"
    "            for (uint r = rank + sl; r < k; r += 32u) {\n"
    "                if (aug[r * w + c] != 0u) {\n"
    "                    best = r;\n"
    "                    break;\n"
    "                }\n"
    "            }\n"
    "            best = simd_min(best);\n"
    "            if (sl == 0u) piv = best;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const uint pr = piv;\n"
    "        if (pr == 0xFFFFu) {\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            continue;\n"
    "        }\n"
    "        if (pr != rank) {\n"
    "            for (uint e = tid; e < w; e += nt) {\n"
    "                const uchar t = aug[pr * w + e];\n"
    "                aug[pr * w + e] = aug[rank * w + e];\n"
    "                aug[rank * w + e] = t;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const uint ilog = 255u - (uint)tlog[aug[rank * w + c]];\n"
    "        for (uint r = tid; r < k; r += nt) {\n"
    "            fac[r] = r == rank ? (uchar)0 : aug[r * w + c];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint e = c + tid; e < w; e += nt) {\n"
    "            const uchar v = aug[rank * w + e];\n"
    "            aug[rank * w + e] = texp[(uint)tlog[v] + ilog];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const uint span = w - c;\n"
    "        for (uint e = tid; e < k * span; e += nt) {\n"
    "            const uint r = e / span;\n"
    "            const uint cc = c + (e - r * span);\n"
    "            const uchar f = fac[r];\n"
    "            if (f != 0u) aug[r * w + cc] ^= g8m(tlog, texp, f, aug[rank * w + cc]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        rank++;\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        *((device uint *)(rankb + p.rank_base) + b) = rank;\n"
    "    }\n"
    "    device uint *tb = tab + (ulong)b * p.tab_blk;\n"
    "    const uint total = p.groups * k * 32u;\n"
    "    for (uint e = tid; e < total; e += nt) {\n"
    "        const uint l = e & 31u;\n"
    "        const uint gj = e >> 5;\n"
    "        const uint g = gj / k;\n"
    "        const uint j = gj - g * k;\n"
    "        const uchar nib = (uchar)(l < 16u ? l : ((l - 16u) << 4));\n"
    "        uint v = 0u;\n"
    "        if (rank == k) {\n"
    "            for (uint r = 0u; r < 4u; r++) {\n"
    "                const uint row = 4u * g + r;\n"
    "                if (row < k) {\n"
    "                    v |= (uint)g8m(tlog, texp, aug[row * w + k + j], nib) << (8u * r);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        tb[e] = v;\n"
    "    }\n"
    "}\n";

static const char *const kCodMslPart2 =
    "// ---------------------------------------------------------------------------\n"
    "// RS(n, k) decoding, step 1: syndromes as a GF(2^8) product over 128\n"
    "// codewords per simdgroup (four per thread, one byte each).\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "kernel void cod_dec_syn(device const uchar *in [[buffer(0)]],\n"
    "                        device uint *syn [[buffer(1)]],\n"
    "                        device const uint *tab [[buffer(2)]],\n"
    "                        constant cod_syn_p &p [[buffer(3)]],\n"
    "                        uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint sl [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup uint st32[32 * 33];\n"
    "    threadgroup uchar *st = (threadgroup uchar *)st32;\n"
    "    const uint cw0 = tg * 128u;\n"
    "    const uint ncw = min(128u, p.count - cw0);\n"
    "    device const uchar *src = in + p.in_base + (ulong)cw0 * p.n;\n"
    "    for (uint g0 = 0u; g0 < p.groups; g0 += 8u) {\n"
    "        const uint ng = min(8u, p.groups - g0);\n"
    "        uint acc[8][4];\n"
    "        for (uint g = 0u; g < 8u; g++) {\n"
    "            for (uint b = 0u; b < 4u; b++) acc[g][b] = 0u;\n"
    "        }\n"
    "        for (uint i0 = 0u; i0 < p.n; i0 += 32u) {\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            const uint i = i0 + sl;\n"
    "            for (uint q = 0u; q < 128u; q++) {\n"
    "                uchar v = 0;\n"
    "                if (q < ncw && i < p.n) v = src[(ulong)q * p.n + i];\n"
    "                st[sl * 132u + q] = v;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            const uint imax = min(32u, p.n - i0);\n"
    "            for (uint ii = 0u; ii < imax; ii++) {\n"
    "                const uint x = st32[ii * 33u + sl];\n"
    "                ushort lo[4], hi[4];\n"
    "                for (uint b = 0u; b < 4u; b++) {\n"
    "                    lo[b] = (ushort)((x >> (8u * b)) & 15u);\n"
    "                    hi[b] = (ushort)(((x >> (8u * b + 4u)) & 15u) | 16u);\n"
    "                }\n"
    "                device const uint *tp =\n"
    "                    tab + ((ulong)g0 * p.n + i0 + ii) * 32u + sl;\n"
    "                for (uint g = 0u; g < 8u; g++) {\n"
    "                    if (g < ng) {\n"
    "                        const uint t = tp[(ulong)g * p.n * 32u];\n"
    "                        for (uint b = 0u; b < 4u; b++) {\n"
    "                            acc[g][b] ^= simd_shuffle(t, lo[b]) ^ simd_shuffle(t, hi[b]);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (uint b = 0u; b < 4u; b++) {\n"
    "            const uint cw = 4u * sl + b;\n"
    "            if (cw >= ncw) break;\n"
    "            device uint *so = syn + (ulong)(cw0 + cw) * p.nsp4 + g0;\n"
    "            for (uint g = 0u; g < 8u; g++) {\n"
    "                if (g < ng) so[g] = acc[g][b];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// RS(n, k) decoding, step 2: one thread per codeword runs the erasure\n"
    "// locator, Berlekamp-Massey, Chien search, Forney and the syndrome re-check\n"
    "// in its own slice of threadgroup memory, then fixes the output in place.\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "static int dec_one(threadgroup const ushort *tlog, threadgroup const uchar *texp,\n"
    "                   threadgroup uchar *lam, threadgroup uchar *B,\n"
    "                   threadgroup uchar *T, threadgroup uchar *X,\n"
    "                   device const uchar *S, device const uchar *mk,\n"
    "                   device uchar *cw, uint n, uint nsym, uint A, bool has_mask)\n"
    "{\n"
    "    uint s = 0u;\n"
    "    if (has_mask) {\n"
    "        for (uint i = 0u; i < n; i++) s += mk[i] != 0u ? 1u : 0u;\n"
    "    }\n"
    "    if (s > nsym) return -1;\n"
    "    uchar any = 0;\n"
    "    for (uint j = 0u; j < nsym; j++) any |= S[j];\n"
    "    if (any == 0u) return 0;\n"
    "\n"
    "    for (uint c = 0u; c < A; c++) lam[c] = 0;\n"
    "    lam[0] = 1;\n"
    "    uint deg = 0u;\n"
    "    if (s != 0u) {\n"
    "        for (uint i = 0u; i < n; i++) {\n"
    "            if (mk[i] == 0u) continue;\n"
    "            const uchar xv = texp[n - 1u - i];\n"
    "            for (uint c = deg + 1u; c >= 1u; c--) lam[c] ^= g8m(tlog, texp, xv, lam[c - 1u]);\n"
    "            deg++;\n"
    "        }\n"
    "    }\n"
    "    for (uint c = 0u; c < A; c++) B[c] = lam[c];\n"
    "    uint degB = deg;\n"
    "    uint L = s;\n"
    "    for (uint rr = s + 1u; rr <= nsym; rr++) {\n"
    "        uchar delta = 0;\n"
    "        const uint jmax = min(deg, rr - 1u);\n"
    "        for (uint j = 0u; j <= jmax; j++) delta ^= g8m(tlog, texp, lam[j], S[rr - j - 1u]);\n"
    "        if (degB + 1u > 254u) return -1;\n"
    "        if (delta == 0u) {\n"
    "            for (uint c = degB + 1u; c >= 1u; c--) B[c] = B[c - 1u];\n"
    "            B[0] = 0;\n"
    "            degB++;\n"
    "            continue;\n"
    "        }\n"
    "        const uint degT0 = max(deg, degB + 1u);\n"
    "        for (uint c = 0u; c <= degT0; c++) T[c] = lam[c];\n"
    "        for (uint c = 0u; c <= degB; c++) T[c + 1u] ^= g8m(tlog, texp, delta, B[c]);\n"
    "        if (2u * L <= rr + s - 1u) {\n"
    "            const uint ilog = 255u - (uint)tlog[delta];\n"
    "            for (uint c = 0u; c <= deg; c++) B[c] = texp[(uint)tlog[lam[c]] + ilog];\n"
    "            for (uint c = deg + 1u; c <= degB; c++) B[c] = 0;\n"
    "            degB = deg;\n"
    "            L = rr + s - L;\n"
    "            if (2u * L > nsym + s) return -1;\n"
    "        } else {\n"
    "            for (uint c = degB + 1u; c >= 1u; c--) B[c] = B[c - 1u];\n"
    "            B[0] = 0;\n"
    "            degB++;\n"
    "        }\n"
    "        uint degT = degT0;\n"
    "        while (degT > 0u && T[degT] == 0u) degT--;\n"
    "        for (uint c = 0u; c <= degT0; c++) lam[c] = T[c];\n"
    "        deg = degT;\n"
    "    }\n"
    "    if (deg != L) return -1;\n"
    "\n"
    "    for (uint c = 0u; c <= L; c++) T[c] = lam[c] != 0u ? (uchar)tlog[lam[c]] : (uchar)255;\n"
    "    uint nr = 0u;\n"
    "    for (uint p0 = 0u; p0 < n; p0 += 4u) {\n"
    "        uchar e0v = lam[0], e1v = lam[0], e2v = lam[0], e3v = lam[0];\n"
    "        for (uint c = 1u; c <= L; c++) {\n"
    "            const uint lt = T[c];\n"
    "            if (lt == 255u) continue;\n"
    "            const uint e0 = mod255(lt + c * (255u - p0));\n"
    "            const uint e1 = e0 >= c ? e0 - c : e0 + 255u - c;\n"
    "            const uint e2 = e1 >= c ? e1 - c : e1 + 255u - c;\n"
    "            const uint e3 = e2 >= c ? e2 - c : e2 + 255u - c;\n"
    "            e0v ^= texp[e0];\n"
    "            e1v ^= texp[e1];\n"
    "            e2v ^= texp[e2];\n"
    "            e3v ^= texp[e3];\n"
    "        }\n"
    "        const uchar ev[4] = {e0v, e1v, e2v, e3v};\n"
    "        for (uint l = 0u; l < 4u; l++) {\n"
    "            if (p0 + l < n && ev[l] == 0u) {\n"
    "                if (nr >= L) return -1;\n"
    "                B[nr++] = (uchar)(p0 + l);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (nr != L) return -1;\n"
    "\n"
    "    for (uint c = 0u; c < nsym; c++) {\n"
    "        uchar acc = 0;\n"
    "        const uint jmax = min(c, L);\n"
    "        for (uint j = 0u; j <= jmax; j++) acc ^= g8m(tlog, texp, lam[j], S[c - j]);\n"
    "        T[c] = acc;\n"
    "    }\n"
    "    for (uint q = 0u; q < nr; q++) {\n"
    "        const uint xi = (255u - (uint)B[q]) % 255u;\n"
    "        uchar num = 0, den = 0;\n"
    "        uint e = 0u;\n"
    "        for (uint c = 0u; c < nsym; c++) {\n"
    "            if (T[c] != 0u) num ^= texp[(uint)tlog[T[c]] + e];\n"
    "            e += xi;\n"
    "            if (e >= 255u) e -= 255u;\n"
    "        }\n"
    "        e = 0u;\n"
    "        for (uint c = 1u; c <= L; c += 2u) {\n"
    "            if (lam[c] != 0u) den ^= texp[(uint)tlog[lam[c]] + e];\n"
    "            e = (e + 2u * xi) % 255u;\n"
    "        }\n"
    "        if (den == 0u) return -1;\n"
    "        X[q] = num != 0u ? texp[(uint)tlog[num] + 255u - (uint)tlog[den]] : (uchar)0;\n"
    "    }\n"
    "    for (uint j = 1u; j <= nsym; j++) {\n"
    "        uchar acc = 0;\n"
    "        for (uint q = 0u; q < nr; q++) {\n"
    "            if (X[q] == 0u) continue;\n"
    "            acc ^= texp[(uint)tlog[X[q]] + mod255(j * (uint)B[q])];\n"
    "        }\n"
    "        if (acc != S[j - 1u]) return -1;\n"
    "    }\n"
    "    int changed = 0;\n"
    "    for (uint q = 0u; q < nr; q++) {\n"
    "        if (X[q] == 0u) continue;\n"
    "        cw[n - 1u - (uint)B[q]] ^= X[q];\n"
    "        changed++;\n"
    "    }\n"
    "    return changed;\n"
    "}\n"
    "\n"
    "kernel void cod_dec_alg(device const uchar *mask [[buffer(0)]],\n"
    "                        device uchar *out [[buffer(1)]],\n"
    "                        device uchar *corrb [[buffer(2)]],\n"
    "                        device const uint *syn [[buffer(3)]],\n"
    "                        constant cod_alg_p &p [[buffer(4)]],\n"
    "                        threadgroup uchar *tgm [[threadgroup(0)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]],\n"
    "                        uint nt [[threads_per_threadgroup]])\n"
    "{\n"
    "    threadgroup ushort tlog[256];\n"
    "    threadgroup uchar texp[1024];\n"
    "    g8_init(tlog, texp, tid, nt);\n"
    "    if (gid >= p.count) return;\n"
    "    const uint A = p.arr;\n"
    "    threadgroup uchar *lam = tgm + tid * 4u * A;\n"
    "    device const uchar *S = (device const uchar *)(syn + (ulong)gid * p.nsp4);\n"
    "    device const uchar *mk = mask + p.mask_base + (ulong)gid * p.n;\n"
    "    device uchar *cw = out + p.out_base + (ulong)gid * p.n;\n"
    "    const int r = dec_one(tlog, texp, lam, lam + A, lam + 2u * A, lam + 3u * A,\n"
    "                          S, mk, cw, p.n, p.nsym, A, p.has_mask != 0u);\n"
    "    *((device int *)(corrb + p.corr_base) + gid) = r;\n"
    "}\n";

static const char *const kCodMslPart3 =
    "// ---------------------------------------------------------------------------\n"
    "// GF(2^16) additive FFT. Entry l of table row c holds c times the nibble value\n"
    "// of its index for nibbles 0, 1 (low half) and 2, 3 (high half), so four\n"
    "// shuffles multiply a symbol by c. Each thread keeps 2^L rows of two\n"
    "// adjacent symbol columns in registers and runs L butterfly layers.\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "static inline uint g16m1(uint s, uint t)\n"
    "{\n"
    "    const uint a = simd_shuffle(t, (ushort)(s & 15u)) ^\n"
    "                   simd_shuffle(t, (ushort)(((s >> 4) & 15u) | 16u));\n"
    "    const uint b = simd_shuffle(t, (ushort)((s >> 8) & 15u)) ^\n"
    "                   simd_shuffle(t, (ushort)(((s >> 12) & 15u) | 16u));\n"
    "    return (a & 0xFFFFu) ^ (b >> 16);\n"
    "}\n"
    "\n"
    "static inline uint g16m2(uint v, uint t)\n"
    "{\n"
    "    return g16m1(v & 0xFFFFu, t) | (g16m1(v >> 16, t) << 16);\n"
    "}\n"
    "\n"
    "static inline uint fld(device const uchar *b, ulong off, uint cp, uint syms,\n"
    "                       bool al)\n"
    "{\n"
    "    const ulong o = off + 4ul * cp;\n"
    "    if (2u * cp + 1u < syms) {\n"
    "        if (al) return *(device const uint *)(b + o);\n"
    "        return (uint)*(device const ushort *)(b + o) |\n"
    "               ((uint)*(device const ushort *)(b + o + 2ul) << 16);\n"
    "    }\n"
    "    if (2u * cp < syms) return (uint)*(device const ushort *)(b + o);\n"
    "    return 0u;\n"
    "}\n"
    "\n"
    "static inline void fstw(device uchar *b, ulong off, uint cp, uint syms,\n"
    "                        bool al, uint v)\n"
    "{\n"
    "    const ulong o = off + 4ul * cp;\n"
    "    if (2u * cp + 1u < syms) {\n"
    "        if (al) {\n"
    "            *(device uint *)(b + o) = v;\n"
    "            return;\n"
    "        }\n"
    "        *(device ushort *)(b + o) = (ushort)v;\n"
    "        *(device ushort *)(b + o + 2ul) = (ushort)(v >> 16);\n"
    "        return;\n"
    "    }\n"
    "    if (2u * cp < syms) *(device ushort *)(b + o) = (ushort)v;\n"
    "}\n"
    "\n"
    "template <uint L>\n"
    "static inline void f_layers(thread uint *v, uint R0, uint lo, uint pos,\n"
    "                            bool inv, device const uint *mt, uint sl)\n"
    "{\n"
    "    constexpr uint R = 1u << L;\n"
    "    if (inv) {\n"
    "        for (uint b = 0u; b < L; b++) {\n"
    "            const uint i = lo + b;\n"
    "            for (uint blk = 0u; blk < (R >> (b + 1u)); blk++) {\n"
    "                const uint qb = blk << (b + 1u);\n"
    "                const uint r = R0 + (qb << lo);\n"
    "                const uint c = (pos + (r & ~((2u << i) - 1u))) >> i;\n"
    "                const uint t = mt[c * 32u + sl];\n"
    "                for (uint qq = 0u; qq < (1u << b); qq++) {\n"
    "                    const uint q = qb + qq;\n"
    "                    const uint q2 = q + (1u << b);\n"
    "                    v[q2] ^= v[q];\n"
    "                    if (c != 0u) v[q] ^= g16m2(v[q2], t);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        for (uint bb = 0u; bb < L; bb++) {\n"
    "            const uint b = L - 1u - bb;\n"
    "            const uint i = lo + b;\n"
    "            for (uint blk = 0u; blk < (R >> (b + 1u)); blk++) {\n"
    "                const uint qb = blk << (b + 1u);\n"
    "                const uint r = R0 + (qb << lo);\n"
    "                const uint c = (pos + (r & ~((2u << i) - 1u))) >> i;\n"
    "                const uint t = mt[c * 32u + sl];\n"
    "                for (uint qq = 0u; qq < (1u << b); qq++) {\n"
    "                    const uint q = qb + qq;\n"
    "                    const uint q2 = q + (1u << b);\n"
    "                    if (c != 0u) v[q] ^= g16m2(v[q2], t);\n"
    "                    v[q2] ^= v[q];\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "template <uint L>\n"
    "static inline void fpass_body(device const uchar *src, device uchar *dst,\n"
    "                              device uchar *dst2, device const long *lmap,\n"
    "                              device const ushort *lscale,\n"
    "                              device const long *smap,\n"
    "                              device const ushort *sscale,\n"
    "                              device const uchar *act, device const uint *mt,\n"
    "                              constant cod_fp &p, uint3 gid, uint sl)\n"
    "{\n"
    "    constexpr uint R = 1u << L;\n"
    "    const uint cp = gid.x;\n"
    "    const uint gy = gid.y;\n"
    "    const uint z = gid.z;\n"
    "    const uint fl = p.flags;\n"
    "    if ((fl & F_ACT) != 0u && act[gy] == 0u) return;\n"
    "    const uint lo = p.lo;\n"
    "    const uint R0 = ((gy >> lo) << (lo + L)) | (gy & ((1u << lo) - 1u));\n"
    "    const bool als = (fl & F_ALS) != 0u;\n"
    "    const bool ald = (fl & F_ALD) != 0u;\n"
    "    uint v[R];\n"
    "    for (uint q = 0u; q < R; q++) {\n"
    "        const uint r = R0 + (q << lo);\n"
    "        if ((fl & F_LMAP) != 0u) {\n"
    "            const uint mi = z * p.mapz + r;\n"
    "            const long o = lmap[mi];\n"
    "            uint x = 0u;\n"
    "            if (o >= 0) {\n"
    "                x = fld(src, (ulong)o + p.col0, cp, p.syms, als);\n"
    "                if ((fl & F_LSCALE) != 0u) {\n"
    "                    x = g16m2(x, mt[(uint)lscale[mi] * 32u + sl]);\n"
    "                }\n"
    "            }\n"
    "            v[q] = x;\n"
    "        } else {\n"
    "            v[q] = fld(src, p.src_base + (ulong)z * p.src_zs + (ulong)r * p.src_rs,\n"
    "                       cp, p.syms, als);\n"
    "        }\n"
    "    }\n"
    "    if ((fl & F_NOBF) == 0u) {\n"
    "        f_layers<L>(v, R0, lo, p.pos0 + z * p.posz, (fl & F_INV) != 0u, mt, sl);\n"
    "    }\n"
    "    if ((fl & (F_DERIV | F_DACC)) != 0u) {\n"
    "        for (uint q = 0u; q < R; q++) {\n"
    "            uint d = (fl & F_DERIV) != 0u ? v[q] : 0u;\n"
    "            for (uint b = 0u; b < L; b++) {\n"
    "                if (((q >> b) & 1u) == 0u) d ^= v[q | (1u << b)];\n"
    "            }\n"
    "            const ulong ro = (ulong)(R0 + (q << lo)) * p.dst_rs;\n"
    "            if ((fl & F_DERIV) != 0u) {\n"
    "                fstw(dst2, p.dst2_base + ro, cp, p.syms, true, d);\n"
    "            } else {\n"
    "                const ulong o = p.dst_base + ro;\n"
    "                fstw(dst, o, cp, p.syms, ald, fld(dst, o, cp, p.syms, ald) ^ d);\n"
    "            }\n"
    "        }\n"
    "        if ((fl & F_DACC) != 0u) return;\n"
    "    }\n"
    "    if ((fl & F_NOMAIN) != 0u) return;\n"
    "    for (uint q = 0u; q < R; q++) {\n"
    "        const uint r = R0 + (q << lo);\n"
    "        if ((fl & F_SMAP) != 0u) {\n"
    "            const uint mi = z * p.mapz + r;\n"
    "            const long o = smap[mi];\n"
    "            if (o < 0) continue;\n"
    "            uint x = v[q];\n"
    "            if ((fl & F_SSCALE) != 0u) x = g16m2(x, mt[(uint)sscale[mi] * 32u + sl]);\n"
    "            fstw(dst, (ulong)o + p.col0, cp, p.syms, ald, x);\n"
    "        } else {\n"
    "            fstw(dst, p.dst_base + (ulong)z * p.dst_zs + (ulong)r * p.dst_rs, cp,\n"
    "                 p.syms, ald, v[q]);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Encoder middle stage: every chunk's IFFT layers for this row group, the\n"
    "// XOR over chunks, then the FFT layers of the same group.\n"
    "template <uint L>\n"
    "static inline void fmid_body(device const uchar *src, device uchar *dst,\n"
    "                             device const long *lmap, device const long *smap,\n"
    "                             device const uint *mt, constant cod_fp &p,\n"
    "                             uint3 gid, uint sl)\n"
    "{\n"
    "    constexpr uint R = 1u << L;\n"
    "    const uint cp = gid.x;\n"
    "    const uint gy = gid.y;\n"
    "    const uint fl = p.flags;\n"
    "    const uint lo = p.lo;\n"
    "    const uint R0 = ((gy >> lo) << (lo + L)) | (gy & ((1u << lo) - 1u));\n"
    "    const bool als = (fl & F_ALS) != 0u;\n"
    "    const bool ald = (fl & F_ALD) != 0u;\n"
    "    uint acc[R];\n"
    "    for (uint q = 0u; q < R; q++) acc[q] = 0u;\n"
    "    for (uint ch = 0u; ch < p.nch; ch++) {\n"
    "        uint v[R];\n"
    "        for (uint q = 0u; q < R; q++) {\n"
    "            const uint r = R0 + (q << lo);\n"
    "            if ((fl & F_LMAP) != 0u) {\n"
    "                const long o = lmap[ch * p.mapz + r];\n"
    "                v[q] = o >= 0 ? fld(src, (ulong)o + p.col0, cp, p.syms, als) : 0u;\n"
    "            } else {\n"
    "                v[q] = fld(src, p.src_base + (ulong)ch * p.src_zs + (ulong)r * p.src_rs,\n"
    "                           cp, p.syms, als);\n"
    "            }\n"
    "        }\n"
    "        f_layers<L>(v, R0, lo, p.pos0 + ch * p.posz, true, mt, sl);\n"
    "        for (uint q = 0u; q < R; q++) acc[q] ^= v[q];\n"
    "    }\n"
    "    f_layers<L>(acc, R0, lo, 0u, false, mt, sl);\n"
    "    for (uint q = 0u; q < R; q++) {\n"
    "        const uint r = R0 + (q << lo);\n"
    "        if ((fl & F_SMAP) != 0u) {\n"
    "            const long o = smap[r];\n"
    "            if (o >= 0) fstw(dst, (ulong)o + p.col0, cp, p.syms, ald, acc[q]);\n"
    "        } else {\n"
    "            fstw(dst, p.dst_base + (ulong)r * p.dst_rs, cp, p.syms, ald, acc[q]);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "#define COD_FPASS(LL)                                                          \\\n"
    "kernel void cod_fpass_##LL(device const uchar *src [[buffer(0)]],             \\\n"
    "                           device uchar *dst [[buffer(1)]],                   \\\n"
    "                           device uchar *dst2 [[buffer(2)]],                  \\\n"
    "                           device const long *lmap [[buffer(3)]],             \\\n"
    "                           device const ushort *lscale [[buffer(4)]],         \\\n"
    "                           device const long *smap [[buffer(5)]],             \\\n"
    "                           device const ushort *sscale [[buffer(6)]],         \\\n"
    "                           device const uchar *act [[buffer(7)]],             \\\n"
    "                           device const uint *mt [[buffer(8)]],               \\\n"
    "                           constant cod_fp &p [[buffer(9)]],                  \\\n"
    "                           uint3 gid [[thread_position_in_grid]],             \\\n"
    "                           uint3 tpos [[thread_position_in_threadgroup]])     \\\n"
    "{                                                                              \\\n"
    "    fpass_body<LL>(src, dst, dst2, lmap, lscale, smap, sscale, act, mt, p,     \\\n"
    "                   gid, tpos.x & 31u);                                         \\\n"
    "}\n"
    "\n"
    "#define COD_FMID(LL)                                                           \\\n"
    "kernel void cod_fmid_##LL(device const uchar *src [[buffer(0)]],              \\\n"
    "                          device uchar *dst [[buffer(1)]],                    \\\n"
    "                          device const long *lmap [[buffer(3)]],              \\\n"
    "                          device const long *smap [[buffer(5)]],              \\\n"
    "                          device const uint *mt [[buffer(8)]],                \\\n"
    "                          constant cod_fp &p [[buffer(9)]],                   \\\n"
    "                          uint3 gid [[thread_position_in_grid]],              \\\n"
    "                          uint3 tpos [[thread_position_in_threadgroup]])      \\\n"
    "{                                                                              \\\n"
    "    fmid_body<LL>(src, dst, lmap, smap, mt, p, gid, tpos.x & 31u);             \\\n"
    "}\n"
    "\n"
    "COD_FPASS(1)\n"
    "COD_FPASS(2)\n"
    "COD_FPASS(3)\n"
    "COD_FPASS(4)\n"
    "COD_FPASS(5)\n"
    "COD_FMID(0)\n"
    "COD_FMID(1)\n"
    "COD_FMID(2)\n"
    "COD_FMID(3)\n"
    "COD_FMID(4)\n"
    "COD_FMID(5)\n"
    "\n"
    "static inline uint g16m_tab(device const ushort *lg, device const ushort *ex,\n"
    "                            uint a, uint b)\n"
    "{\n"
    "    if (a == 0u || b == 0u) return 0u;\n"
    "    const uint s = (uint)lg[a] + (uint)lg[b];\n"
    "    return ex[(s & 0xFFFFu) + (s >> 16)];\n"
    "}\n"
    "\n"
    "kernel void cod_mt_build(device uint *mt [[buffer(0)]],\n"
    "                         device const ushort *lg [[buffer(1)]],\n"
    "                         device const ushort *ex [[buffer(2)]],\n"
    "                         uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const uint c = gid >> 5;\n"
    "    const uint l = gid & 31u;\n"
    "    const uint a = l < 16u ? l : ((l - 16u) << 4);\n"
    "    const uint b = l < 16u ? (l << 8) : ((l - 16u) << 12);\n"
    "    mt[gid] = g16m_tab(lg, ex, c, a) | (g16m_tab(lg, ex, c, b) << 16);\n"
    "}\n";

static NSString *cod_msl_source(void)
{
    const uint8_t *ex = bm_coding_gf8_exp_table();
    const uint8_t *lg = bm_coding_gf8_log_table();
    NSMutableString *t = [NSMutableString stringWithCapacity:4096u];
    [t appendString:@"constant uchar G8E[255] = {"];
    for (uint32_t i = 0u; i < 255u; i++) {
        [t appendFormat:@"%s%u", i != 0u ? "," : "", (unsigned)ex[i]];
    }
    [t appendString:@"};\nconstant uchar G8L[256] = {"];
    for (uint32_t i = 0u; i < 256u; i++) {
        [t appendFormat:@"%s%u", i != 0u ? "," : "",
                        (unsigned)(i != 0u ? lg[i] : 0u)];
    }
    [t appendString:@"};\n"];
    return [NSString stringWithFormat:@"%s\n%@\n%s\n%s\n%s", kCodMslHead, t,
                                      kCodMslPart1, kCodMslPart2,
                                      kCodMslPart3];
}

// ---------------------------------------------------------------------------
// Per-device pipeline cache, with the 8 MiB GF(2^16) shuffle-table matrix
// (row c: c times every nibble value) built once on the GPU
// ---------------------------------------------------------------------------

typedef struct cod_cache {
    uint64_t registry_id;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> mm_al;
    id<MTLComputePipelineState> mm_un;
    id<MTLComputePipelineState> copy;
    id<MTLComputePipelineState> inv;
    id<MTLComputePipelineState> syn;
    id<MTLComputePipelineState> alg;
    id<MTLComputePipelineState> fpass[6];
    id<MTLComputePipelineState> fmid[6];
    id<MTLBuffer> mt;
    id<MTLBuffer> dummy;
    struct cod_cache *next;
} cod_cache;

static pthread_mutex_t g_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static cod_cache *g_cache_head = NULL;

static void free_cod_cache(cod_cache *c)
{
    if (c == NULL) return;
    c->lib = nil;
    c->mm_al = nil;
    c->mm_un = nil;
    c->copy = nil;
    c->inv = nil;
    c->syn = nil;
    c->alg = nil;
    for (int i = 0; i < 6; i++) {
        c->fpass[i] = nil;
        c->fmid[i] = nil;
    }
    c->mt = nil;
    c->dummy = nil;
    free(c);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            NSString *name, char *msg,
                                            size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "missing Metal kernel %s", name.UTF8String);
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

static int build_mt(cod_cache *c, id<MTLDevice> dev,
                    id<MTLComputePipelineState> pso)
{
    const NSUInteger tab_bytes = 65536u * sizeof(uint16_t);
    id<MTLBuffer> lg = [dev newBufferWithBytes:bm_coding_gf16_log_table()
                                        length:tab_bytes
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> ex = [dev newBufferWithBytes:bm_coding_gf16_exp_table()
                                        length:tab_bytes
                                       options:MTLResourceStorageModeShared];
    c->mt = [dev newBufferWithLength:65536u * 32u * sizeof(uint32_t)
                             options:MTLResourceStorageModePrivate];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (lg == nil || ex == nil || c->mt == nil || q == nil) return 0;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) return 0;
    [enc setComputePipelineState:pso];
    [enc setBuffer:c->mt offset:0 atIndex:0];
    [enc setBuffer:lg offset:0 atIndex:1];
    [enc setBuffer:ex offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(65536u * 32u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_width(pso, 256u), 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}

static cod_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                     size_t msg_sz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_cache_lock);
    for (cod_cache *it = g_cache_head; it != NULL; it = it->next) {
        if (it->registry_id == rid) {
            pthread_mutex_unlock(&g_cache_lock);
            return it;
        }
    }
    pthread_mutex_unlock(&g_cache_lock);

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:cod_msl_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "coding MSL compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        return NULL;
    }
    cod_cache *c = (cod_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msg_sz, "out of memory for coding pipeline cache");
        return NULL;
    }
    c->registry_id = rid;
    c->lib = lib;

#define BUILD_PSO(FIELD, NAME)                                                 \
    do {                                                                       \
        c->FIELD = make_pso(dev, lib, NAME, msg, msg_sz);                      \
        if (c->FIELD == nil) {                                                 \
            free_cod_cache(c);                                                 \
            return NULL;                                                       \
        }                                                                      \
    } while (0)

    BUILD_PSO(mm_al, @"cod_mm_al");
    BUILD_PSO(mm_un, @"cod_mm_un");
    BUILD_PSO(copy, @"cod_copy");
    BUILD_PSO(inv, @"cod_rlnc_inv");
    BUILD_PSO(syn, @"cod_dec_syn");
    BUILD_PSO(alg, @"cod_dec_alg");
    for (int l = 1; l <= 5; l++) {
        BUILD_PSO(fpass[l], ([NSString stringWithFormat:@"cod_fpass_%d", l]));
    }
    for (int l = 0; l <= 5; l++) {
        BUILD_PSO(fmid[l], ([NSString stringWithFormat:@"cod_fmid_%d", l]));
    }
#undef BUILD_PSO

    id<MTLComputePipelineState> mtb =
        make_pso(dev, lib, @"cod_mt_build", msg, msg_sz);
    c->dummy = [dev newBufferWithLength:256u
                                options:MTLResourceStorageModeShared];
    int simd_ok = c->mm_al.maxTotalThreadsPerThreadgroup >= 32u &&
                  c->mm_un.maxTotalThreadsPerThreadgroup >= 32u &&
                  c->syn.maxTotalThreadsPerThreadgroup >= 32u &&
                  c->inv.maxTotalThreadsPerThreadgroup >= 32u;
    for (int l = 1; l <= 5; l++) {
        simd_ok = simd_ok && c->fpass[l].maxTotalThreadsPerThreadgroup >= 32u;
    }
    for (int l = 0; l <= 5; l++) {
        simd_ok = simd_ok && c->fmid[l].maxTotalThreadsPerThreadgroup >= 32u;
    }
    if (mtb == nil || c->dummy == nil || !build_mt(c, dev, mtb) || !simd_ok) {
        set_msg(msg, msg_sz, "failed to build GF(2^16) multiply tables");
        free_cod_cache(c);
        return NULL;
    }

    pthread_mutex_lock(&g_cache_lock);
    for (cod_cache *it = g_cache_head; it != NULL; it = it->next) {
        if (it->registry_id == rid) {
            pthread_mutex_unlock(&g_cache_lock);
            free_cod_cache(c);
            return it;
        }
    }
    c->next = g_cache_head;
    g_cache_head = c;
    pthread_mutex_unlock(&g_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent scratch pool (no completion handlers)
// ---------------------------------------------------------------------------

enum {
    SC_P_W = 0,   // additive-FFT working rows
    SC_P_W2 = 1,  // derivative and forward-FFT rows
    SC_P_TAB = 2, // per-block inverse shuffle tables
    SC_P_SYN = 3, // per-codeword syndromes
    SC_PRIV_N = 4,

    SC_S_AUX = 0, // row maps, scales and active-group masks
    SC_S_OUT = 1, // per-item results of synchronous calls
    SC_SH_N = 2
};

@interface BmCodScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_N];
    id<MTLBuffer> _sh[SC_SH_N];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmCodScratch
@end

static id<MTLBuffer> ensure_priv(BmCodScratch *sc, id<MTLDevice> dev, int slot,
                                 uint64_t bytes)
{
    if (bytes < 256u) bytes = 256u;
    if (sc->_priv[slot] != nil && sc->_priv[slot].length >= bytes) {
        return sc->_priv[slot];
    }
    sc->_priv[slot] = nil;
    sc->_priv[slot] = [dev newBufferWithLength:(NSUInteger)bytes
                                       options:MTLResourceStorageModePrivate];
    return sc->_priv[slot];
}

static id<MTLBuffer> ensure_sh(BmCodScratch *sc, id<MTLDevice> dev, int slot,
                               uint64_t bytes)
{
    if (bytes < 256u) bytes = 256u;
    if (sc->_sh[slot] != nil && sc->_sh[slot].length >= bytes) {
        return sc->_sh[slot];
    }
    sc->_sh[slot] = nil;
    sc->_sh[slot] = [dev newBufferWithLength:(NSUInteger)bytes
                                     options:MTLResourceStorageModeShared];
    return sc->_sh[slot];
}

@interface BmCodScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmCodScratch *> *_slots;
}
- (BmCodScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmCodScratch *)sc;
@end

@implementation BmCodScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:8u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmCodScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmCodScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmCodScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmCodScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmCodScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle lifecycle and shape-keyed HETERO calibration
// ---------------------------------------------------------------------------

enum {
    OP_ENC = 0,
    OP_REC = 1,
    OP_FENC = 2,
    OP_FREC = 3,
    OP_DEC = 4,
    OP_RLNC = 5,
    OP_COUNT = 6
};

typedef struct cod_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    uint32_t probe_shift;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double split_wall_ns;
    double alone_wall_ns;
} cod_hetero_state;

struct bm_gpu_coding {
    bm_coding_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    cod_cache *cache;
    BmCodScratch *sync_scratch;
    BmCodScratchPool *encode_pool;
    float user_split_frac;
    cod_hetero_state hetero[OP_COUNT];
    pthread_mutex_t lock;
    pthread_mutex_t tab_lock;
    id<MTLBuffer> enc_tab;
    uint32_t enc_k;
    uint32_t enc_m;
    id<MTLBuffer> rec_tab;
    uint8_t *rec_mat;
    uint32_t rec_k;
    uint32_t rec_m;
    uint32_t rec_ne;
    uint32_t rec_er[255];
    uint32_t rec_src[255];
    id<MTLBuffer> syn_tab;
    uint32_t syn_n;
    uint32_t syn_k;
};

static pthread_mutex_t g_coding_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static cod_cache *lazy_cache_build(bm_gpu_coding *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    cod_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_coding_build_lock);
    if (c->cache == NULL) {
        cod_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    cod_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_coding_build_lock);
    return out;
}

static cod_cache *lazy_cache_get(const bm_gpu_coding *ctx_in)
{
    return lazy_cache_build((bm_gpu_coding *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_coding *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + COD_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_coding *eng,
                                        id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        const CFTimeInterval gs = cb.GPUStartTime;
        const CFTimeInterval ge = cb.GPUEndTime;
        *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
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
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * COD_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = COD_HETERO_RATE_WEIGHT * cur +
                (1.0 - COD_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > COD_HETERO_OH_CAP_NS) ns = COD_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static uint32_t hetero_recal_due(const cod_hetero_state *tr)
{
    const uint32_t mask = (COD_HETERO_RECAL_CALLS << tr->probe_shift) - 1u;
    return (tr->calls & mask) == 0u ? 1u : 0u;
}

// CPU-alone wall time of a call: measured when the CPU has run whole calls of
// this shape, otherwise predicted from the CPU rate, which split calls
// measure next to the GPU and so can only underrate.
static double hetero_alone_ns(const cod_hetero_state *tr, double total_work)
{
    if (tr->alone_wall_ns > 0.0) return tr->alone_wall_ns;
    return tr->cpu_rate > 0.0 ? total_work / tr->cpu_rate : 0.0;
}

// Fastest recent wall time: a faster call resets it and a slower one raises
// it by at most COD_HETERO_WALL_CREEP, so one slow call (a GPU waking from
// idle) barely moves it while a lasting slowdown shows within a dozen calls.
static void update_wall(double *slot, uint64_t ns)
{
    const double x = (double)ns;
    if (*slot <= 0.0 || x < *slot) {
        *slot = x;
    } else {
        const double up = *slot * COD_HETERO_WALL_CREEP;
        *slot = x < up ? x : up;
    }
}

// Whether this split call should run on the CPU alone to measure it: halfway
// between recalibrations, and only while the split's lead over the CPU-alone
// estimate is narrow enough for the estimate to decide.
static int hetero_alone_probe_due(const bm_gpu_coding *eng, int op,
                                  uint64_t key, double total_work)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const cod_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key || tr->calls < COD_HETERO_CAL_CALLS ||
        tr->split_wall_ns <= 0.0) {
        return 0;
    }
    if ((tr->calls & (COD_HETERO_RECAL_CALLS - 1u)) !=
        COD_HETERO_RECAL_CALLS / 2u) {
        return 0;
    }
    return tr->split_wall_ns >
                   COD_HETERO_CLEAR_WIN * hetero_alone_ns(tr, total_work)
               ? 1
               : 0;
}

static cod_hetero_state *hetero_slot(bm_gpu_coding *eng, int op, uint64_t key)
{
    cod_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
    }
    return tr;
}

static int want_hetero_cal_wait(bm_gpu_coding *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const cod_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < COD_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_coding *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    cod_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0 && total_work > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        // A share below the floor gains little and pays the GPU's latency
        // floor in full, and a split whose measured wall time does not beat
        // the CPU alone has costs the rate model misses: either way run on
        // the CPU and re-probe at recalibration. Each probe that confirms
        // the CPU doubles the interval to the next.
        if (f < COD_HETERO_MIN_FRAC ||
            (tr->split_wall_ns > 0.0 &&
             tr->split_wall_ns >= hetero_alone_ns(tr, total_work))) {
            if (tr->recal != 0u) {
                if (tr->probe_shift < COD_HETERO_PROBE_SHIFT_MAX) {
                    tr->probe_shift++;
                }
                if (f < COD_HETERO_MIN_FRAC) f = COD_HETERO_MIN_FRAC;
                if (f > COD_HETERO_MAX_FRAC) f = COD_HETERO_MAX_FRAC;
                tr->gpu_frac = f;
                return f;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        tr->probe_shift = 0u;
        if (f > COD_HETERO_MAX_FRAC) f = COD_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= COD_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb, uint64_t wall,
                                      uint64_t gns, uint64_t cpu_ns)
{
    if (wall > cpu_ns + 5000ull && wall > gns) return wall - gns;
    if (cb.GPUStartTime > cb.kernelStartTime && cb.kernelStartTime > 0.0) {
        const double d = (cb.GPUStartTime - cb.kernelStartTime) * 1e9;
        if (d > 0.0 && d < (double)COD_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 0ull;
}

static void hetero_record(bm_gpu_coding *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns,
                          uint64_t wall_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    cod_hetero_state *tr = hetero_slot(eng, op, key);
    tr->calls++;
    tr->recal = hetero_recal_due(tr);
    if (cpu_ns > 0ull && cpu_work > 0.0) {
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    }
    if (wall_ns > 0ull && tr->calls > COD_HETERO_CAL_CALLS) {
        update_wall(&tr->split_wall_ns, wall_ns);
    }
    if (used_wait_ts && gpu_ns > 0ull && gpu_work > 0.0) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
}

static void hetero_record_cpu_only(bm_gpu_coding *eng, int op, uint64_t key,
                                   double cpu_work, uint64_t cpu_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    cod_hetero_state *tr = hetero_slot(eng, op, key);
    tr->calls++;
    tr->recal = hetero_recal_due(tr);
    if (cpu_ns > 0ull && cpu_work > 0.0) {
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        update_wall(&tr->alone_wall_ns, cpu_ns);
    }
}

// GPU share of total items, a multiple of step strictly inside (0, total),
// or 0 when the CPU should run the whole call.
static uint64_t split_items_step(uint64_t total, double frac, uint64_t step)
{
    if (total <= 1u || frac <= 0.0 || step == 0ull || step >= total) {
        return 0u;
    }
    const uint64_t want = (uint64_t)llround((double)total * frac);
    uint64_t al = ((want + step / 2ull) / step) * step;
    if (al == 0ull) al = step;
    if (al >= total) al = ((total - 1ull) / step) * step;
    return al;
}

bm_status bm_gpu_coding_create(void *device, void *queue, bm_coding_mode mode,
                               bm_gpu_coding **out, char *message,
                               size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid mode or null out pointer");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "queue does not belong to device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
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
                set_msg(message, message_size, "failed to create Metal queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmCodScratch *sync_sc = [[BmCodScratch alloc] init];
        BmCodScratchPool *pool = [[BmCodScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_coding *eng = (bm_gpu_coding *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_coding");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        pthread_mutex_init(&eng->lock, NULL);
        pthread_mutex_init(&eng->tab_lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_CODING_CPU && mode != BM_CODING_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_coding_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_coding_free(bm_gpu_coding *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        pthread_mutex_destroy(&ctx->tab_lock);
        free(ctx->rec_mat);
        ctx->enc_tab = nil;
        ctx->rec_tab = nil;
        ctx->syn_tab = nil;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_coding_set_split(bm_gpu_coding *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Coefficient tables: shuffle rows for a GF(2^8) matrix, cached per shape
// ---------------------------------------------------------------------------

static void build_mm_tab(uint32_t rows_out, uint32_t rows_in,
                         const uint8_t *mat, uint32_t *tab)
{
    const uint8_t *ex = bm_coding_gf8_exp_table();
    const uint8_t *lg = bm_coding_gf8_log_table();
    const uint32_t groups = (rows_out + 3u) / 4u;
    for (uint32_t g = 0u; g < groups; g++) {
        for (uint32_t j = 0u; j < rows_in; j++) {
            uint32_t *row = tab + ((size_t)g * rows_in + j) * 32u;
            for (uint32_t l = 0u; l < 32u; l++) {
                const uint32_t nib = l < 16u ? l : ((l - 16u) << 4);
                uint32_t v = 0u;
                for (uint32_t r = 0u; r < 4u; r++) {
                    const uint32_t row_i = 4u * g + r;
                    if (row_i >= rows_out || nib == 0u) continue;
                    const uint8_t c = mat[(size_t)row_i * rows_in + j];
                    if (c == 0u) continue;
                    v |= (uint32_t)ex[(uint32_t)lg[c] + lg[nib]] << (8u * r);
                }
                row[l] = v;
            }
        }
    }
}

static id<MTLBuffer> get_enc_tab(bm_gpu_coding *ctx, uint32_t k, uint32_t m)
{
    pthread_mutex_lock(&ctx->tab_lock);
    if (ctx->enc_tab != nil && ctx->enc_k == k && ctx->enc_m == m) {
        id<MTLBuffer> t = ctx->enc_tab;
        pthread_mutex_unlock(&ctx->tab_lock);
        return t;
    }
    const uint64_t bytes = (uint64_t)((m + 3u) / 4u) * k * 32u * 4u;
    uint8_t *mat = (uint8_t *)malloc((size_t)m * k);
    id<MTLBuffer> t = [ctx->dev newBufferWithLength:(NSUInteger)bytes
                                            options:MTLResourceStorageModeShared];
    if (mat != NULL && t != nil &&
        bm_coding_rs_matrix_u8(k, m, mat) == BM_OK) {
        build_mm_tab(m, k, mat, (uint32_t *)t.contents);
        ctx->enc_tab = t;
        ctx->enc_k = k;
        ctx->enc_m = m;
    } else {
        t = nil;
    }
    free(mat);
    pthread_mutex_unlock(&ctx->tab_lock);
    return t;
}

// Survivor list, n_erased x k matrix (caller frees) and its shuffle table
// for one erasure pattern; the last pattern is kept.
static bm_status get_rec_plan(bm_gpu_coding *ctx, uint32_t k, uint32_t m,
                              const uint32_t *erased, uint32_t ne,
                              uint32_t *src, uint8_t **mat_out,
                              id<MTLBuffer> __strong *tab_out)
{
    *mat_out = NULL;
    *tab_out = nil;
    uint8_t *mine = (uint8_t *)malloc((size_t)ne * k);
    if (mine == NULL) return BM_ERR_MEMORY;
    pthread_mutex_lock(&ctx->tab_lock);
    if (ctx->rec_tab != nil && ctx->rec_k == k && ctx->rec_m == m &&
        ctx->rec_ne == ne &&
        memcmp(ctx->rec_er, erased, (size_t)ne * sizeof *erased) == 0) {
        memcpy(src, ctx->rec_src, (size_t)k * sizeof *src);
        memcpy(mine, ctx->rec_mat, (size_t)ne * k);
        *tab_out = ctx->rec_tab;
        pthread_mutex_unlock(&ctx->tab_lock);
        *mat_out = mine;
        return BM_OK;
    }
    bm_status st = bm_coding_rs_recon_plan(k, m, erased, ne, src, mine);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->tab_lock);
        free(mine);
        return st;
    }
    const uint64_t bytes = (uint64_t)((ne + 3u) / 4u) * k * 32u * 4u;
    uint8_t *keep = (uint8_t *)malloc((size_t)ne * k);
    id<MTLBuffer> t = [ctx->dev newBufferWithLength:(NSUInteger)bytes
                                            options:MTLResourceStorageModeShared];
    if (keep == NULL || t == nil) {
        pthread_mutex_unlock(&ctx->tab_lock);
        free(keep);
        free(mine);
        return BM_ERR_MEMORY;
    }
    build_mm_tab(ne, k, mine, (uint32_t *)t.contents);
    memcpy(keep, mine, (size_t)ne * k);
    free(ctx->rec_mat);
    ctx->rec_mat = keep;
    ctx->rec_tab = t;
    ctx->rec_k = k;
    ctx->rec_m = m;
    ctx->rec_ne = ne;
    memcpy(ctx->rec_er, erased, (size_t)ne * sizeof *erased);
    memcpy(ctx->rec_src, src, (size_t)k * sizeof *src);
    pthread_mutex_unlock(&ctx->tab_lock);
    *tab_out = t;
    *mat_out = mine;
    return BM_OK;
}

// Syndrome table of RS(n, k): row (g, i) entry l holds, in byte r,
// alpha^((4g + r + 1)(n - 1 - i)) times the nibble value of l.
static id<MTLBuffer> get_syn_tab(bm_gpu_coding *ctx, uint32_t n, uint32_t k)
{
    pthread_mutex_lock(&ctx->tab_lock);
    if (ctx->syn_tab != nil && ctx->syn_n == n && ctx->syn_k == k) {
        id<MTLBuffer> t = ctx->syn_tab;
        pthread_mutex_unlock(&ctx->tab_lock);
        return t;
    }
    const uint32_t nsym = n - k;
    const uint32_t groups = (nsym + 3u) / 4u;
    const uint8_t *ex = bm_coding_gf8_exp_table();
    const uint8_t *lg = bm_coding_gf8_log_table();
    id<MTLBuffer> t =
        [ctx->dev newBufferWithLength:(NSUInteger)groups * n * 32u * 4u
                              options:MTLResourceStorageModeShared];
    if (t != nil) {
        uint32_t *tab = (uint32_t *)t.contents;
        for (uint32_t g = 0u; g < groups; g++) {
            for (uint32_t i = 0u; i < n; i++) {
                uint32_t *row = tab + ((size_t)g * n + i) * 32u;
                for (uint32_t l = 0u; l < 32u; l++) {
                    const uint32_t nib = l < 16u ? l : ((l - 16u) << 4);
                    uint32_t v = 0u;
                    for (uint32_t r = 0u; r < 4u && nib != 0u; r++) {
                        const uint32_t j = 4u * g + r + 1u;
                        if (j > nsym) break;
                        const uint32_t e = (j * (n - 1u - i)) % 255u;
                        v |= (uint32_t)ex[e + lg[nib]] << (8u * r);
                    }
                    row[l] = v;
                }
            }
        }
        ctx->syn_tab = t;
        ctx->syn_n = n;
        ctx->syn_k = k;
    }
    pthread_mutex_unlock(&ctx->tab_lock);
    return t;
}

// ---------------------------------------------------------------------------
// Command encoding per operation
// ---------------------------------------------------------------------------

static void enc_mm(id<MTLComputeCommandEncoder> enc, cod_cache *c,
                   id<MTLBuffer> in, id<MTLBuffer> out, id<MTLBuffer> tab,
                   uint64_t tab_off, const uint64_t *rowoff, uint32_t rows_in,
                   uint32_t rows_out, uint64_t out_base, uint64_t out_stride,
                   uint64_t blk_in, uint64_t blk_out, uint32_t tab_blk,
                   uint64_t col0, uint64_t cols, uint64_t blocks, int aligned)
{
    const uint64_t cstep = (uint64_t)1u << 30;
    id<MTLComputePipelineState> pso = aligned ? c->mm_al : c->mm_un;
    const NSUInteger nt = tg_width(pso, 256u);
    [enc setComputePipelineState:pso];
    [enc setBuffer:in offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc setBytes:rowoff length:(NSUInteger)rows_in * sizeof(uint64_t) atIndex:3];
    for (uint64_t cc = 0u; cc < cols; cc += cstep) {
        const uint64_t cn = cols - cc < cstep ? cols - cc : cstep;
        const uint64_t words = (cn + 3u) / 4u;
        for (uint64_t b0 = 0u; b0 < blocks; b0 += COD_MAX_GROUPS) {
            const uint64_t nb =
                blocks - b0 < COD_MAX_GROUPS ? blocks - b0 : COD_MAX_GROUPS;
            cod_mm_p p;
            p.out_base = out_base + cc + b0 * blk_out;
            p.out_stride = out_stride;
            p.blk_in = blk_in;
            p.blk_out = blk_out;
            p.col0 = col0 + cc + b0 * blk_in;
            p.rows_in = rows_in;
            p.rows_out = rows_out;
            p.groups = (rows_out + 3u) / 4u;
            p.words = (uint32_t)words;
            p.cols = (uint32_t)cn;
            p.tab_blk = tab_blk;
            [enc setBuffer:tab
                    offset:(NSUInteger)(tab_off + b0 * tab_blk * 4u)
                   atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((words + 2u * nt - 1u) /
                                                               (2u * nt)),
                                                  (NSUInteger)nb, 1)
                threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        }
    }
}

static void enc_copy(id<MTLComputeCommandEncoder> enc, cod_cache *c,
                     id<MTLBuffer> src, uint64_t src_off, id<MTLBuffer> dst,
                     uint64_t dst_off, uint64_t bytes)
{
    const uint64_t step = (uint64_t)1u << 34;
    [enc setComputePipelineState:c->copy];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    for (uint64_t o = 0u; o < bytes; o += step) {
        const uint64_t nb = bytes - o < step ? bytes - o : step;
        cod_copy_p p;
        p.src_off = src_off + o;
        p.dst_off = dst_off + o;
        p.bytes = nb;
        p.wide = ((p.src_off | p.dst_off) & 15u) == 0u ? 1u : 0u;
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)((nb + 15u) / 16u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_width(c->copy, 256u), 1, 1)];
    }
}

typedef struct fft_groups {
    uint32_t count;
    uint32_t lo[4];
    uint32_t bits[4];
} fft_groups;

// Splits B butterfly layers into passes of at most five, low layers first.
static fft_groups fft_split(uint32_t B)
{
    fft_groups g;
    memset(&g, 0, sizeof g);
    if (B == 0u) {
        g.count = 1u;
        return g;
    }
    g.count = (B + 4u) / 5u;
    const uint32_t base = B / g.count;
    const uint32_t extra = B % g.count;
    uint32_t lo = 0u;
    for (uint32_t i = 0u; i < g.count; i++) {
        g.lo[i] = lo;
        g.bits[i] = base + (i < extra ? 1u : 0u);
        lo += g.bits[i];
    }
    return g;
}

typedef struct fpass_bind {
    __unsafe_unretained id<MTLBuffer> src;
    __unsafe_unretained id<MTLBuffer> dst;
    __unsafe_unretained id<MTLBuffer> dst2;
    __unsafe_unretained id<MTLBuffer> aux;
    uint64_t lmap_off;
    uint64_t lscale_off;
    uint64_t smap_off;
    uint64_t sscale_off;
    uint64_t act_off;
} fpass_bind;

static void enc_fpass(id<MTLComputeCommandEncoder> enc, cod_cache *c,
                      id<MTLComputePipelineState> pso, const fpass_bind *bd,
                      const cod_fp *p, uint32_t row_groups, uint32_t zc)
{
    id<MTLBuffer> d = c->dummy;
    [enc setComputePipelineState:pso];
    [enc setBuffer:bd->src != nil ? bd->src : d offset:0 atIndex:0];
    [enc setBuffer:bd->dst != nil ? bd->dst : d offset:0 atIndex:1];
    [enc setBuffer:bd->dst2 != nil ? bd->dst2 : d offset:0 atIndex:2];
    if (bd->aux != nil) {
        [enc setBuffer:bd->aux offset:(NSUInteger)bd->lmap_off atIndex:3];
        [enc setBuffer:bd->aux offset:(NSUInteger)bd->lscale_off atIndex:4];
        [enc setBuffer:bd->aux offset:(NSUInteger)bd->smap_off atIndex:5];
        [enc setBuffer:bd->aux offset:(NSUInteger)bd->sscale_off atIndex:6];
        [enc setBuffer:bd->aux offset:(NSUInteger)bd->act_off atIndex:7];
    } else {
        for (NSUInteger i = 3u; i <= 7u; i++) [enc setBuffer:d offset:0 atIndex:i];
    }
    [enc setBuffer:c->mt offset:0 atIndex:8];
    [enc setBytes:p length:sizeof *p atIndex:9];
    const NSUInteger tw = tg_width(pso, 256u);
    const NSUInteger gx = ((NSUInteger)p->pairs + tw - 1u) / tw;
    [enc dispatchThreadgroups:MTLSizeMake(gx, row_groups, zc)
        threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
}

typedef struct cod_gpu_prep {
    __unsafe_unretained id<MTLBuffer> tab;
    __unsafe_unretained id<MTLBuffer> res;
    size_t res_off;
    __unsafe_unretained id<MTLBuffer> aux;
    __unsafe_unretained id<MTLBuffer> w1;
    __unsafe_unretained id<MTLBuffer> w2;
    uint64_t smap_off;
    uint64_t lscale_off;
    uint64_t sscale_off;
    uint64_t act_off;
    uint64_t cw;
    uint64_t chunk;
    uint32_t mp;
    uint32_t n;
    uint32_t nch;
    fft_groups G;
} cod_gpu_prep;

static void enc_fft_encode(cod_cache *c, id<MTLComputeCommandEncoder> enc,
                           const cod_gpu_prep *pr, uint64_t len,
                           id<MTLBuffer> data, uint64_t data_off,
                           id<MTLBuffer> parity, uint64_t parity_off,
                           uint64_t c0, uint64_t c1)
{
    if (c1 <= c0) return;
    const uint32_t mp = pr->mp;
    const uint32_t nch = pr->nch;
    const fft_groups G = pr->G;
    const uint32_t P = G.count;
    const int al_data = (len % 4u) == 0u && (data_off % 4u) == 0u;
    const int al_par = (len % 4u) == 0u && (parity_off % 4u) == 0u;
    const uint64_t cw = pr->cw;
    id<MTLBuffer> W = pr->w1;
    fpass_bind bd;
    memset(&bd, 0, sizeof bd);
    bd.aux = pr->aux;
    bd.lmap_off = 0u;
    bd.lscale_off = 0u;
    bd.smap_off = pr->smap_off;
    bd.sscale_off = 0u;
    for (uint64_t cc = c0; cc < c1; cc += cw) {
        const uint64_t cn = c1 - cc < cw ? c1 - cc : cw;
        const uint64_t wrs = round_up_u64(cn, 4u);
        cod_fp p;
        memset(&p, 0, sizeof p);
        p.syms = (uint32_t)(cn / 2u);
        p.pairs = (p.syms + 1u) / 2u;
        p.col0 = cc;
        p.mapz = mp;
        p.nch = nch;
        p.pos0 = mp;
        p.posz = mp;
        if (P == 1u) {
            bd.src = data;
            bd.dst = parity;
            bd.dst2 = nil;
            p.lo = 0u;
            p.flags = F_LMAP | F_SMAP | (al_data ? F_ALS : 0u) |
                      (al_par ? F_ALD : 0u);
            enc_fpass(enc, c, c->fmid[G.bits[0]], &bd, &p, 1u, 1u);
            continue;
        }
        // Chunk IFFTs, low layer groups first, into W (chunk ch at rows
        // ch * mp).
        bd.src = data;
        bd.dst = W;
        bd.dst2 = nil;
        p.lo = 0u;
        p.dst_base = 0u;
        p.dst_rs = wrs;
        p.dst_zs = (uint64_t)mp * wrs;
        p.flags = F_INV | F_LMAP | (al_data ? F_ALS : 0u) | F_ALD;
        enc_fpass(enc, c, c->fpass[G.bits[0]], &bd, &p, mp >> G.bits[0], nch);
        bd.src = W;
        p.src_base = 0u;
        p.src_rs = wrs;
        p.src_zs = (uint64_t)mp * wrs;
        for (uint32_t g = 1u; g + 1u < P; g++) {
            p.lo = G.lo[g];
            p.flags = F_INV | F_ALS | F_ALD;
            enc_fpass(enc, c, c->fpass[G.bits[g]], &bd, &p, mp >> G.bits[g], nch);
        }
        // Top layer group: finish each chunk's IFFT, XOR the chunks, start
        // the FFT; the sum lands in chunk 0's rows.
        p.lo = G.lo[P - 1u];
        p.flags = F_ALS | F_ALD;
        enc_fpass(enc, c, c->fmid[G.bits[P - 1u]], &bd, &p,
                  mp >> G.bits[P - 1u], 1u);
        p.pos0 = 0u;
        p.posz = 0u;
        p.src_zs = 0u;
        p.dst_zs = 0u;
        for (uint32_t g = P - 1u; g-- > 0u;) {
            p.lo = G.lo[g];
            bd.act_off = pr->act_off + (uint64_t)g * mp;
            if (g == 0u) {
                bd.dst = parity;
                p.flags = F_ACT | F_SMAP | F_ALS | (al_par ? F_ALD : 0u);
            } else {
                p.flags = F_ACT | F_ALS | F_ALD;
            }
            enc_fpass(enc, c, c->fpass[G.bits[g]], &bd, &p, mp >> G.bits[g], 1u);
        }
    }
}

static inline int64_t fft_slot(uint32_t p, uint32_t k, uint32_t m, uint32_t mp)
{
    if (p < m) return (int64_t)k + p;
    if (p >= mp && p < mp + k) return (int64_t)(p - mp);
    return -1;
}

static void enc_fft_rec(cod_cache *c, id<MTLComputeCommandEncoder> enc,
                        const cod_gpu_prep *pr, uint64_t len,
                        id<MTLBuffer> shards, uint64_t shards_off, uint32_t ne,
                        id<MTLBuffer> out, uint64_t out_off, uint64_t c0,
                        uint64_t c1)
{
    if (c1 <= c0 || ne == 0u) return;
    const uint32_t n = pr->n;
    const fft_groups G = pr->G;
    const uint32_t P = G.count;
    const int al_sh = (len % 4u) == 0u && (shards_off % 4u) == 0u;
    const int al_out = (len % 4u) == 0u && (out_off % 4u) == 0u;
    const uint64_t cw = pr->cw;
    id<MTLBuffer> W = pr->w1;
    id<MTLBuffer> W2 = pr->w2;
    fpass_bind bd;
    memset(&bd, 0, sizeof bd);
    bd.aux = pr->aux;
    bd.lmap_off = 0u;
    bd.lscale_off = pr->lscale_off;
    bd.smap_off = pr->smap_off;
    bd.sscale_off = pr->sscale_off;
    for (uint64_t cc = c0; cc < c1; cc += cw) {
        const uint64_t cn = c1 - cc < cw ? c1 - cc : cw;
        const uint64_t wrs = round_up_u64(cn, 4u);
        cod_fp p;
        memset(&p, 0, sizeof p);
        p.syms = (uint32_t)(cn / 2u);
        p.pairs = (p.syms + 1u) / 2u;
        p.col0 = cc;
        p.src_rs = wrs;
        p.dst_rs = wrs;
        // Survivors times the locator, then the inverse transform.
        bd.src = shards;
        bd.dst = W;
        bd.dst2 = W2;
        bd.act_off = pr->act_off;
        p.lo = 0u;
        p.flags = F_INV | F_LMAP | F_LSCALE | (al_sh ? F_ALS : 0u) | F_ALD;
        if (P == 1u) p.flags |= F_DERIV | F_NOMAIN;
        enc_fpass(enc, c, c->fpass[G.bits[0]], &bd, &p, n >> G.bits[0], 1u);
        bd.src = W;
        for (uint32_t g = 1u; g < P; g++) {
            p.lo = G.lo[g];
            p.flags = F_INV | F_ALS | F_ALD;
            if (g + 1u < P) {
                p.flags |= F_ACT;
                bd.act_off = pr->act_off + (uint64_t)(P + g) * n;
            } else {
                p.flags |= F_DERIV;
            }
            enc_fpass(enc, c, c->fpass[G.bits[g]], &bd, &p, n >> G.bits[g], 1u);
        }
        // Formal derivative contributions of the lower layer groups.
        bd.src = W;
        bd.dst = W2;
        for (uint32_t g = 0u; g + 1u < P; g++) {
            p.lo = G.lo[g];
            p.flags = F_NOBF | F_DACC | F_ALS | F_ALD;
            enc_fpass(enc, c, c->fpass[G.bits[g]], &bd, &p, n >> G.bits[g], 1u);
        }
        // Forward transform of the rows an erased position needs; the last
        // pass divides by the locator derivative into out.
        bd.src = W2;
        bd.dst = W2;
        for (uint32_t g = P; g-- > 0u;) {
            p.lo = G.lo[g];
            bd.act_off = pr->act_off + (uint64_t)g * n;
            p.flags = F_ACT | F_ALS;
            if (g == 0u) {
                bd.dst = out;
                p.flags |= F_SMAP | F_SSCALE | (al_out ? F_ALD : 0u);
            } else {
                p.flags |= F_ALD;
            }
            enc_fpass(enc, c, c->fpass[G.bits[g]], &bd, &p, n >> G.bits[g], 1u);
        }
    }
}

static void enc_decode(cod_cache *c, id<MTLComputeCommandEncoder> enc,
                       const cod_gpu_prep *pr, uint32_t n, uint32_t k,
                       uint64_t cnt, id<MTLBuffer> in, uint64_t in_off,
                       id<MTLBuffer> mask, uint64_t mask_off,
                       id<MTLBuffer> out, uint64_t out_off)
{
    if (cnt == 0u) return;
    const uint32_t nsym = n - k;
    const uint32_t groups = (nsym + 3u) / 4u;
    const uint64_t chunk = pr->chunk;
    id<MTLBuffer> syn = pr->w1;
    id<MTLBuffer> syn_tab = pr->tab;
    id<MTLBuffer> corr = pr->res;
    const uint64_t corr_off = pr->res_off;
    if (out != in || out_off != in_off) {
        enc_copy(enc, c, in, in_off, out, out_off, cnt * n);
    }
    const uint32_t A = (uint32_t)round_up_u64(nsym + 2u, 4u);
    NSUInteger nt = COD_ALG_TG_BYTES / (4u * A);
    if (nt > 256u) nt = 256u;
    if (nt > c->alg.maxTotalThreadsPerThreadgroup) {
        nt = c->alg.maxTotalThreadsPerThreadgroup;
    }
    if (nt >= 32u) nt &= ~(NSUInteger)31u;
    if (nt == 0u) nt = 1u;
    for (uint64_t b0 = 0u; b0 < cnt; b0 += chunk) {
        const uint64_t bn = cnt - b0 < chunk ? cnt - b0 : chunk;
        cod_syn_p sp;
        sp.in_base = in_off + b0 * n;
        sp.n = n;
        sp.nsym = nsym;
        sp.groups = groups;
        sp.count = (uint32_t)bn;
        sp.nsp4 = groups;
        sp.pad = 0u;
        [enc setComputePipelineState:c->syn];
        [enc setBuffer:in offset:0 atIndex:0];
        [enc setBuffer:syn offset:0 atIndex:1];
        [enc setBuffer:syn_tab offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof sp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((bn + 127u) / 128u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        cod_alg_p ap;
        ap.mask_base = mask != nil ? mask_off + b0 * n : 0u;
        ap.out_base = out_off + b0 * n;
        ap.corr_base = corr_off + b0 * 4u;
        ap.n = n;
        ap.nsym = nsym;
        ap.count = (uint32_t)bn;
        ap.nsp4 = groups;
        ap.arr = A;
        ap.has_mask = mask != nil ? 1u : 0u;
        [enc setComputePipelineState:c->alg];
        [enc setBuffer:mask != nil ? mask : c->dummy offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc setBuffer:corr offset:0 atIndex:2];
        [enc setBuffer:syn offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof ap atIndex:4];
        [enc setThreadgroupMemoryLength:nt * 4u * A atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((bn + nt - 1u) / nt), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
    }
}

static void enc_rlnc(cod_cache *c, id<MTLComputeCommandEncoder> enc,
                     const cod_gpu_prep *pr, uint32_t k, uint64_t len,
                     uint64_t cnt, id<MTLBuffer> coef, uint64_t coef_off,
                     id<MTLBuffer> payload, uint64_t payload_off,
                     id<MTLBuffer> out, uint64_t out_off)
{
    if (cnt == 0u) return;
    const uint32_t groups = (k + 3u) / 4u;
    const uint32_t tab_blk = groups * k * 32u;
    const uint64_t chunk = pr->chunk;
    id<MTLBuffer> tab = pr->w1;
    id<MTLBuffer> rank = pr->res;
    const uint64_t rank_off = pr->res_off;
    uint64_t rowoff[BM_CODING_RLNC_MAX_K];
    for (uint32_t j = 0u; j < k; j++) rowoff[j] = payload_off + (uint64_t)j * len;
    const uint64_t blk = (uint64_t)k * len;
    const int al = (len % 4u) == 0u && (payload_off % 4u) == 0u &&
                   (out_off % 4u) == 0u;
    const NSUInteger nt = tg_width(c->inv, 256u);
    for (uint64_t b0 = 0u; b0 < cnt; b0 += chunk) {
        const uint64_t bn = cnt - b0 < chunk ? cnt - b0 : chunk;
        cod_inv_p ip;
        ip.coef_base = coef_off + b0 * k * k;
        ip.rank_base = rank_off + b0 * 4u;
        ip.k = k;
        ip.groups = groups;
        ip.tab_blk = tab_blk;
        ip.pad = 0u;
        [enc setComputePipelineState:c->inv];
        [enc setBuffer:coef offset:0 atIndex:0];
        [enc setBuffer:tab offset:0 atIndex:1];
        [enc setBuffer:rank offset:0 atIndex:2];
        [enc setBytes:&ip length:sizeof ip atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bn, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        if (len != 0u) {
            enc_mm(enc, c, payload, out, tab, 0u, rowoff, k, k,
                   out_off + b0 * blk, len, blk, blk, tab_blk, b0 * blk, len,
                   bn, al);
        }
    }
}

// ---------------------------------------------------------------------------
// Jobs: one description shared by the CPU, GPU, HETERO and encode paths
// ---------------------------------------------------------------------------

typedef struct cod_job {
    int op;
    uint32_t a;
    uint32_t b;
    uint64_t len;
    uint64_t batch;
    const uint32_t *erased;
    uint32_t n_erased;
    __unsafe_unretained id<MTLBuffer> in;
    __unsafe_unretained id<MTLBuffer> out;
    __unsafe_unretained id<MTLBuffer> mask;
    __unsafe_unretained id<MTLBuffer> coef;
    __unsafe_unretained id<MTLBuffer> res;
    __unsafe_unretained id<MTLBuffer> tab;
    size_t in_off;
    size_t out_off;
    size_t mask_off;
    size_t coef_off;
    size_t res_off;
    int32_t *corrected;
    uint32_t *rank;
    const uint32_t *src;
    const uint8_t *mat;
    const uint16_t *loc;
    const uint32_t *pos;
    uint64_t items;
    uint64_t step;
    uint64_t bytes_in;
    uint64_t bytes_out;
    double work;
    int small;
} cod_job;

static void job_finish_shape(cod_job *jb)
{
    switch (jb->op) {
    case OP_ENC:
    case OP_REC:
    case OP_FENC:
    case OP_FREC: {
        jb->items = jb->len;
        jb->step = (jb->len % COD_LINE) == 0u ? COD_LINE : 0u;
        const uint64_t bytes = jb->bytes_in + jb->bytes_out;
        double w = (double)bytes;
        if (jb->op == OP_FENC || jb->op == OP_FREC) {
            const uint32_t mp = next_pow2_u32(jb->b);
            w *= (double)(log2_u32(next_pow2_u32(mp + jb->a)) + 1u);
            jb->small = bytes < ((uint64_t)2u << 20);
        } else {
            jb->small = bytes < ((uint64_t)4u << 20);
        }
        jb->work = w;
        break;
    }
    case OP_DEC:
        jb->items = jb->batch;
        jb->step = lcm_u64(cacheline_step_u64(jb->a), 32u);
        jb->work = (double)jb->batch * (double)(jb->a - jb->b + 1u);
        jb->small = jb->batch * jb->a < ((uint64_t)1u << 20);
        break;
    default:
        jb->items = jb->batch;
        jb->step = lcm_u64(cacheline_step_u64((uint64_t)jb->a * jb->len), 32u);
        jb->work = (double)jb->batch * (double)jb->a *
                   ((double)jb->a * (double)jb->len + (double)jb->a * jb->a);
        jb->small = jb->batch * jb->a * jb->len < ((uint64_t)1u << 20);
        break;
    }
}

static uint64_t job_key(const cod_job *jb, uint32_t threads, int want_info)
{
    uint64_t eh = 0u;
    for (uint32_t q = 0u; q < jb->n_erased; q++) {
        eh = eh * 0x100000001b3ull + jb->erased[q] + 1u;
    }
    return mix_key((uint64_t)jb->op | ((uint64_t)jb->a << 8) |
                       ((uint64_t)jb->b << 32),
                   jb->len, jb->batch ^ (eh << 1),
                   (uint64_t)threads | ((uint64_t)(want_info != 0) << 8) |
                       ((uint64_t)(jb->mask != nil) << 9) |
                       ((uint64_t)jb->n_erased << 16));
}

static inline uint8_t *buf_ptr(id<MTLBuffer> b, size_t off)
{
    return b != nil ? (uint8_t *)b.contents + off : NULL;
}

static bm_status cpu_part(const cod_job *jb, uint64_t i0, uint64_t i1,
                          uint32_t nt, uint64_t *fails)
{
    if (i1 <= i0) return BM_OK;
    switch (jb->op) {
    case OP_ENC: {
        const uint32_t k = jb->a, m = jb->b;
        uint8_t *mat = (uint8_t *)malloc((size_t)k * m);
        const uint8_t *in[255];
        uint8_t *out[255];
        if (mat == NULL) return BM_ERR_MEMORY;
        (void)bm_coding_rs_matrix_u8(k, m, mat);
        for (uint32_t j = 0u; j < k; j++) in[j] = buf_ptr(jb->in, jb->in_off) + j * jb->len;
        for (uint32_t i = 0u; i < m; i++) out[i] = buf_ptr(jb->out, jb->out_off) + i * jb->len;
        bm_coding_cpu_gf8_mm(m, k, mat, in, out, i0, i1, nt);
        free(mat);
        return BM_OK;
    }
    case OP_REC: {
        const uint8_t *in[255];
        uint8_t *out[255];
        for (uint32_t j = 0u; j < jb->a; j++) {
            in[j] = buf_ptr(jb->in, jb->in_off) + (uint64_t)jb->src[j] * jb->len;
        }
        for (uint32_t q = 0u; q < jb->n_erased; q++) {
            out[q] = buf_ptr(jb->out, jb->out_off) + (uint64_t)q * jb->len;
        }
        bm_coding_cpu_gf8_mm(jb->n_erased, jb->a, jb->mat, in, out, i0, i1, nt);
        return BM_OK;
    }
    case OP_FENC:
        return bm_coding_cpu_fft_encode_cols(jb->a, jb->b, jb->len,
                                             buf_ptr(jb->in, jb->in_off),
                                             buf_ptr(jb->out, jb->out_off), i0,
                                             i1, nt);
    case OP_FREC:
        return bm_coding_cpu_fft_reconstruct_cols(
            jb->a, jb->b, jb->len, buf_ptr(jb->in, jb->in_off), jb->erased,
            jb->n_erased, jb->loc, jb->pos, buf_ptr(jb->out, jb->out_off), i0,
            i1, nt);
    case OP_DEC:
        *fails += bm_coding_cpu_rs_decode_range(
            jb->a, jb->b, buf_ptr(jb->in, jb->in_off),
            buf_ptr(jb->mask, jb->mask_off), buf_ptr(jb->out, jb->out_off),
            jb->corrected, i0, i1, nt);
        return BM_OK;
    default:
        *fails += bm_coding_cpu_rlnc_range(
            jb->a, jb->len, buf_ptr(jb->coef, jb->coef_off),
            buf_ptr(jb->in, jb->in_off), buf_ptr(jb->out, jb->out_off),
            jb->rank, i0, i1, nt);
        return BM_OK;
    }
}

// Reserves and fills every scratch buffer before opening a compute encoder so
// any allocation failure leaves the command buffer untouched.
static bm_status gpu_prep(bm_gpu_coding *ctx, BmCodScratch *sc,
                          const cod_job *jb, uint64_t gi, int sync,
                          cod_gpu_prep *pr)
{
    memset(pr, 0, sizeof *pr);
    id<MTLDevice> dev = ctx->dev;
    pr->res = jb->res;
    pr->res_off = jb->res_off;
    if (jb->op == OP_ENC) {
        pr->tab = get_enc_tab(ctx, jb->a, jb->b);
        if (pr->tab == nil) return BM_ERR_METAL;
    } else if (jb->op == OP_DEC) {
        pr->tab = get_syn_tab(ctx, jb->a, jb->b);
        if (pr->tab == nil) return BM_ERR_METAL;
    }
    if (sync && (jb->op == OP_DEC || jb->op == OP_RLNC)) {
        pr->res = ensure_sh(sc, dev, SC_S_OUT, gi * 4u);
        pr->res_off = 0u;
        if (pr->res == nil) return BM_ERR_METAL;
    }
    switch (jb->op) {
    case OP_ENC:
    case OP_REC:
        return BM_OK;
    case OP_FENC: {
        const uint32_t k = jb->a, m = jb->b;
        const uint32_t mp = next_pow2_u32(m);
        const uint32_t nch = (k + mp - 1u) / mp;
        const fft_groups G = fft_split(log2_u32(mp));
        const uint32_t P = G.count;
        const uint64_t rows = (uint64_t)nch * mp;
        const uint64_t smap_off = rows * 8u;
        const uint64_t act_off = smap_off + (uint64_t)mp * 8u;
        const uint64_t aux_bytes = act_off + (uint64_t)P * mp + 16u;
        id<MTLBuffer> aux = ensure_sh(sc, dev, SC_S_AUX, aux_bytes);
        if (aux == nil) return BM_ERR_METAL;
        int64_t *lmap = (int64_t *)aux.contents;
        int64_t *smap = (int64_t *)((uint8_t *)aux.contents + smap_off);
        uint8_t *act = (uint8_t *)aux.contents + act_off;
        for (uint64_t r = 0u; r < rows; r++) {
            lmap[r] = r < k ? (int64_t)(jb->in_off + r * jb->len) : -1;
        }
        for (uint32_t r = 0u; r < mp; r++) {
            smap[r] = r < m ? (int64_t)(jb->out_off + (uint64_t)r * jb->len) : -1;
        }
        for (uint32_t g = 0u; g < P; g++) {
            const uint32_t ng = mp >> G.bits[g];
            uint8_t *a = act + (uint64_t)g * mp;
            for (uint32_t gy = 0u; gy < ng; gy++) {
                const uint64_t high = (uint64_t)(gy >> G.lo[g]);
                a[gy] = (high << (G.lo[g] + G.bits[g])) < m ? 1u : 0u;
            }
        }
        uint64_t cw = gi;
        const uint64_t max_cw = (uint64_t)1u << 30;
        if (cw > max_cw) cw = max_cw;
        id<MTLBuffer> W = nil;
        if (P > 1u) {
            uint64_t cap =
                (COD_SCRATCH_BUDGET / rows) & ~(uint64_t)(COD_LINE - 1u);
            if (cap < COD_LINE) cap = COD_LINE;
            if (cw > cap) cw = cap;
            W = ensure_priv(sc, dev, SC_P_W, rows * round_up_u64(cw, 4u));
            if (W == nil) return BM_ERR_METAL;
        }
        pr->aux = aux;
        pr->w1 = W;
        pr->smap_off = smap_off;
        pr->act_off = act_off;
        pr->cw = cw;
        pr->mp = mp;
        pr->nch = nch;
        pr->G = G;
        return BM_OK;
    }
    case OP_FREC: {
        if (jb->n_erased == 0u) return BM_OK;
        const uint32_t k = jb->a, m = jb->b, ne = jb->n_erased;
        const uint16_t *gexp = bm_coding_gf16_exp_table();
        const uint32_t mp = next_pow2_u32(m);
        const uint32_t n = next_pow2_u32(mp + k);
        const uint32_t trunc = mp + k;
        const fft_groups G = fft_split(log2_u32(n));
        const uint32_t P = G.count;
        const uint64_t smap_off = (uint64_t)n * 8u;
        const uint64_t lscale_off = (uint64_t)n * 16u;
        const uint64_t sscale_off = (uint64_t)n * 18u;
        const uint64_t act_off = (uint64_t)n * 20u;
        const uint64_t aux_bytes = act_off + (uint64_t)2u * P * n + 16u;
        id<MTLBuffer> aux = ensure_sh(sc, dev, SC_S_AUX, aux_bytes);
        if (aux == nil) return BM_ERR_METAL;
        uint8_t *ab = (uint8_t *)aux.contents;
        int64_t *lmap = (int64_t *)ab;
        int64_t *smap = (int64_t *)(ab + smap_off);
        uint16_t *lscale = (uint16_t *)(ab + lscale_off);
        uint16_t *sscale = (uint16_t *)(ab + sscale_off);
        uint8_t *act = ab + act_off;
        for (uint32_t p = 0u; p < n; p++) {
            const int64_t slot = fft_slot(p, k, m, mp);
            lmap[p] = slot >= 0 ? (int64_t)(jb->in_off + (uint64_t)slot * jb->len)
                                : -1;
            lscale[p] = gexp[jb->loc[p]];
            smap[p] = -1;
            sscale[p] = 0u;
        }
        for (uint32_t q = 0u; q < ne; q++) {
            lmap[jb->pos[q]] = -1;
            smap[jb->pos[q]] = (int64_t)(jb->out_off + (uint64_t)q * jb->len);
            sscale[jb->pos[q]] = gexp[(65535u - jb->loc[jb->pos[q]]) % 65535u];
        }
        // Masks [0, P): forward passes, rows needed by an erased position.
        // Masks [P, 2P): inverse passes, rows below the truncation point.
        for (uint32_t g = 0u; g < P; g++) {
            const uint32_t ng = n >> G.bits[g];
            const uint32_t hi = G.lo[g] + G.bits[g];
            uint8_t *fa = act + (uint64_t)g * n;
            uint8_t *ia = act + (uint64_t)(P + g) * n;
            memset(fa, 0, ng);
            for (uint32_t q = 0u; q < ne; q++) {
                const uint32_t h = jb->pos[q] >> hi;
                const uint32_t s = h << G.lo[g];
                for (uint32_t gy = s; gy < s + (1u << G.lo[g]) && gy < ng; gy++) {
                    fa[gy] = 1u;
                }
            }
            for (uint32_t gy = 0u; gy < ng; gy++) {
                ia[gy] = ((uint64_t)(gy >> G.lo[g]) << hi) < trunc ? 1u : 0u;
            }
        }
        uint64_t cw = gi;
        const uint64_t max_cw = (uint64_t)1u << 30;
        if (cw > max_cw) cw = max_cw;
        uint64_t cap = (COD_SCRATCH_BUDGET / n) & ~(uint64_t)(COD_LINE - 1u);
        if (cap < COD_LINE) cap = COD_LINE;
        if (cw > cap) cw = cap;
        const uint64_t wbytes = (uint64_t)n * round_up_u64(cw, 4u);
        id<MTLBuffer> W = ensure_priv(sc, dev, SC_P_W, wbytes);
        id<MTLBuffer> W2 = ensure_priv(sc, dev, SC_P_W2, wbytes);
        if (W == nil || W2 == nil) return BM_ERR_METAL;
        pr->aux = aux;
        pr->w1 = W;
        pr->w2 = W2;
        pr->smap_off = smap_off;
        pr->lscale_off = lscale_off;
        pr->sscale_off = sscale_off;
        pr->act_off = act_off;
        pr->cw = cw;
        pr->n = n;
        pr->G = G;
        return BM_OK;
    }
    case OP_DEC: {
        const uint32_t nsym = jb->a - jb->b;
        const uint32_t groups = (nsym + 3u) / 4u;
        const uint64_t per = (uint64_t)groups * 4u;
        uint64_t chunk = (COD_SCRATCH_BUDGET / per) & ~(uint64_t)127u;
        if (chunk < 128u) chunk = 128u;
        if (chunk > 0x40000000u) chunk = 0x40000000u;
        id<MTLBuffer> syn =
            ensure_priv(sc, dev, SC_P_SYN, (gi < chunk ? gi : chunk) * per);
        if (syn == nil) return BM_ERR_METAL;
        pr->w1 = syn;
        pr->chunk = chunk;
        return BM_OK;
    }
    default: {
        const uint32_t groups = (jb->a + 3u) / 4u;
        const uint32_t tab_blk = groups * jb->a * 32u;
        const uint64_t per = (uint64_t)tab_blk * 4u;
        uint64_t chunk = COD_SCRATCH_BUDGET / per;
        if (chunk == 0u) chunk = 1u;
        if (chunk > 0x40000000u) chunk = 0x40000000u;
        id<MTLBuffer> tab =
            ensure_priv(sc, dev, SC_P_TAB, (gi < chunk ? gi : chunk) * per);
        if (tab == nil) return BM_ERR_METAL;
        pr->w1 = tab;
        pr->chunk = chunk;
        return BM_OK;
    }
    }
}

// Encodes the GPU share [0, gi) of a job. Per-item results go to the job's
// result buffer, or to scratch when sync is set.
static bm_status gpu_part(bm_gpu_coding *ctx, id<MTLCommandBuffer> cb,
                          BmCodScratch *sc, const cod_job *jb, uint64_t gi,
                          int sync)
{
    if (gi == 0u) return BM_OK;
    cod_cache *c = lazy_cache_get(ctx);
    cod_gpu_prep pr;
    const bm_status pst = gpu_prep(ctx, sc, jb, gi, sync, &pr);
    if (pst != BM_OK) return pst;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    switch (jb->op) {
    case OP_ENC:
    case OP_REC: {
        uint64_t rowoff[255];
        const uint32_t rows_out = jb->op == OP_ENC ? jb->b : jb->n_erased;
        for (uint32_t j = 0u; j < jb->a; j++) {
            const uint64_t row = jb->op == OP_ENC ? j : jb->src[j];
            rowoff[j] = jb->in_off + row * jb->len;
        }
        const int al = (jb->len % 4u) == 0u && (jb->in_off % 4u) == 0u &&
                       (jb->out_off % 4u) == 0u;
        enc_mm(enc, c, jb->in, jb->out, jb->op == OP_ENC ? pr.tab : jb->tab, 0u,
               rowoff, jb->a, rows_out, jb->out_off, jb->len, 0u, 0u, 0u, 0u,
               gi, 1u, al);
        break;
    }
    case OP_FENC:
        enc_fft_encode(c, enc, &pr, jb->len, jb->in, jb->in_off, jb->out,
                       jb->out_off, 0u, gi);
        break;
    case OP_FREC:
        enc_fft_rec(c, enc, &pr, jb->len, jb->in, jb->in_off, jb->n_erased,
                    jb->out, jb->out_off, 0u, gi);
        break;
    case OP_DEC:
        enc_decode(c, enc, &pr, jb->a, jb->b, gi, jb->in, jb->in_off, jb->mask,
                   jb->mask_off, jb->out, jb->out_off);
        break;
    default:
        enc_rlnc(c, enc, &pr, jb->a, jb->len, gi, jb->coef, jb->coef_off,
                 jb->in, jb->in_off, jb->out, jb->out_off);
        break;
    }
    [enc endEncoding];
    return BM_OK;
}

// Copies per-item GPU results of a synchronous call to the caller and
// counts the failed ones.
static uint64_t gather_results(const cod_job *jb, BmCodScratch *sc,
                               uint64_t gi)
{
    if (gi == 0u || (jb->op != OP_DEC && jb->op != OP_RLNC)) return 0u;
    const void *src = sc->_sh[SC_S_OUT].contents;
    uint64_t fails = 0u;
    if (jb->op == OP_DEC) {
        const int32_t *r = (const int32_t *)src;
        for (uint64_t i = 0u; i < gi; i++) fails += r[i] < 0;
        if (jb->corrected != NULL) memcpy(jb->corrected, r, gi * 4u);
    } else {
        const uint32_t *r = (const uint32_t *)src;
        for (uint64_t i = 0u; i < gi; i++) fails += r[i] < jb->a;
        if (jb->rank != NULL) memcpy(jb->rank, r, gi * 4u);
    }
    return fails;
}

static bm_status finish_status(const cod_job *jb, bm_status st, uint64_t fails)
{
    if (st != BM_OK) return st;
    if (jb->op == OP_DEC && jb->corrected == NULL && fails != 0u) {
        return BM_ERR_RANGE;
    }
    if (jb->op == OP_RLNC && jb->rank == NULL && fails != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static void fill_info(bm_coding_info *info, const cod_job *jb, double gpu_ns,
                      uint64_t gi, uint64_t ci)
{
    if (info == NULL) return;
    info->gpu_ns = gpu_ns;
    info->bytes_in = jb->bytes_in;
    info->bytes_out = jb->bytes_out;
    info->gpu_items = gi;
    info->cpu_items = ci;
}

static bm_status run_sync(bm_gpu_coding *ctx, const cod_job *jb,
                          const bm_coding_params *params, bm_coding_info *info,
                          int has_priv)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (jb->items == 0u) {
        fill_info(info, jb, 0.0, 0u, 0u);
        return BM_OK;
    }
    bm_coding_mode eff = ctx->mode;
    if (eff == BM_CODING_AUTO) {
        eff = (!has_priv && jb->small) ? BM_CODING_CPU : BM_CODING_GPU;
    }
    const uint32_t nt = resolve_threads(params, jb->bytes_in + jb->bytes_out);
    if (eff == BM_CODING_HETERO &&
        (jb->step == 0u || jb->items <= jb->step)) {
        eff = jb->small ? BM_CODING_CPU : BM_CODING_GPU;
    }
    if (eff == BM_CODING_CPU) {
        uint64_t fails = 0u;
        const bm_status st = cpu_part(jb, 0u, jb->items, nt, &fails);
        fill_info(info, jb, 0.0, 0u, jb->items);
        return finish_status(jb, st, fails);
    }

    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_CODING_HETERO) {
        const uint64_t key = job_key(jb, nt, info != NULL);
        const int cal_wait = want_hetero_cal_wait(ctx, jb->op, key);
        const double frac = hetero_choose_frac(ctx, jb->op, key, jb->work,
                                               COD_HETERO_INIT_FRAC);
        uint64_t split = split_items_step(jb->items, frac, jb->step);
        if (split != 0u &&
            hetero_alone_probe_due(ctx, jb->op, key, jb->work)) {
            split = 0u;
        }
        if (split == 0u) {
            uint64_t fails = 0u;
            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = cpu_part(jb, 0u, jb->items, nt, &fails);
            const uint64_t ct1 = bm_cpu_now_ns();
            if (cst == BM_OK) {
                hetero_record_cpu_only(ctx, jb->op, key, jb->work, ct1 - ct0);
            }
            pthread_mutex_unlock(&ctx->lock);
            fill_info(info, jb, 0.0, 0u, jb->items);
            return finish_status(jb, cst, fails);
        }
        const uint64_t t_call = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status st = gpu_part(ctx, cb, ctx->sync_scratch, jb, split, 1);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_submit = bm_cpu_now_ns();
        [cb commit];

        uint64_t fails = 0u;
        const uint64_t ct0 = bm_cpu_now_ns();
        const bm_status cst = cpu_part(jb, split, jb->items, nt, &fails);
        const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;

        bm_status gst = BM_OK;
        uint64_t gns = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_GPU;
            }
        }
        const uint64_t wall = bm_cpu_now_ns() - t_submit;
        bm_status fst = gst != BM_OK ? gst : cst;
        if (fst == BM_OK) {
            fails += gather_results(jb, ctx->sync_scratch, split);
            const uint64_t call_ns = bm_cpu_now_ns() - t_call;
            const double g_w = jb->work * ((double)split / (double)jb->items);
            const uint64_t lns =
                sig == 0ull ? measure_gpu_launch_ns(cb, wall, gns, cpu_ns) : 0ull;
            hetero_record(ctx, jb->op, key, g_w, jb->work - g_w, gns, cpu_ns,
                          lns, call_ns, sig == 0ull ? 1 : 0);
            fill_info(info, jb, (double)gns, split, jb->items - split);
        }
        pthread_mutex_unlock(&ctx->lock);
        return finish_status(jb, fst, fails);
    }

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    bm_status st = gpu_part(ctx, cb, ctx->sync_scratch, jb, jb->items, 1);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    double gpu_ns = 0.0;
    st = commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
    uint64_t fails = 0u;
    if (st == BM_OK) {
        fails = gather_results(jb, ctx->sync_scratch, jb->items);
        fill_info(info, jb, gpu_ns, jb->items, 0u);
    }
    pthread_mutex_unlock(&ctx->lock);
    return finish_status(jb, st, fails);
}

static bm_status run_encode(bm_gpu_coding *ctx, void *cb, const cod_job *jb)
{
    if (jb->items == 0u) return BM_OK;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    BmCodScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    const bm_status st = gpu_part(ctx, mcb, sc, jb, jb->items, 0);
    if (st == BM_OK) {
        const uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

static inline int check_cb(bm_gpu_coding *ctx, void *cb)
{
    if (cb == NULL) return 0;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    return mcb.device == ctx->dev;
}

static inline int cpu_only_mode(const bm_gpu_coding *ctx)
{
    return ctx->mode == BM_CODING_CPU || ctx->mode == BM_CODING_HETERO;
}

// ---------------------------------------------------------------------------
// Shape checks shared by the synchronous and encode entry points
// ---------------------------------------------------------------------------

static bm_status shape_rs(uint32_t k, uint32_t m, uint64_t len, uint32_t ne,
                          uint64_t *in_b, uint64_t *out_b, int rec)
{
    if (k == 0u || m == 0u || (uint64_t)k + m > BM_CODING_RS_MAX_SHARDS) {
        return BM_ERR_RANGE;
    }
    if (rec && ne > m) return BM_ERR_RANGE;
    if (mul_ovf(rec ? (uint64_t)k + m : k, len, in_b) ||
        mul_ovf(rec ? ne : m, len, out_b)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status shape_fft(uint32_t k, uint32_t m, uint64_t len, uint32_t ne,
                           uint64_t *in_b, uint64_t *out_b, int rec)
{
    if (bm_coding_fft_rs_layout(k, m, NULL, NULL) != BM_OK || (len & 1u) != 0u) {
        return BM_ERR_RANGE;
    }
    if (rec && ne > m) return BM_ERR_RANGE;
    if (mul_ovf(rec ? (uint64_t)k + m : k, len, in_b) ||
        mul_ovf(rec ? ne : m, len, out_b)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

static bm_status stripe_sync(int op, bm_gpu_coding *ctx, uint32_t k, uint32_t m,
                             uint64_t len, void *in_buf, void *out_buf,
                             const uint32_t *erased, uint32_t ne,
                             const bm_coding_params *params,
                             bm_coding_info *info)
{
    const int rec = op == OP_REC || op == OP_FREC;
    if (ctx == NULL || in_buf == NULL || out_buf == NULL ||
        (rec && erased == NULL && ne != 0u)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_coding_params_check(params);
    if (st != BM_OK) return st;
    uint64_t in_b = 0u, out_b = 0u;
    st = (op == OP_ENC || op == OP_REC)
             ? shape_rs(k, m, len, ne, &in_b, &out_b, rec)
             : shape_fft(k, m, len, ne, &in_b, &out_b, rec);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> in = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;
        const int has_priv = is_private_buf(in) || is_private_buf(out);
        if (cpu_only_mode(ctx) && has_priv) return BM_ERR_ARG;
        if (!check_buf_range(in, ctx->dev, 0u, in_b, 1u) ||
            !check_buf_range(out, ctx->dev, 0u, out_b, 1u) ||
            bufs_overlap(in, 0u, in_b, out, 0u, out_b)) {
            return BM_ERR_ARG;
        }
        if (rec) {
            st = bm_coding_check_erased(k + m, erased, ne);
            if (st != BM_OK) return st;
        }
        if (info != NULL) memset(info, 0, sizeof *info);
        if (len == 0u || (rec && ne == 0u)) return BM_OK;
        cod_job jb = {0};
        jb.op = op;
        jb.a = k;
        jb.b = m;
        jb.len = len;
        jb.erased = erased;
        jb.n_erased = ne;
        jb.in = in;
        jb.out = out;
        jb.bytes_in = rec ? (uint64_t)k * len : in_b;
        jb.bytes_out = out_b;
        job_finish_shape(&jb);
        uint32_t src[255];
        uint8_t *mat = NULL;
        id<MTLBuffer> tab = nil;
        uint16_t *loc = NULL;
        uint32_t *pos = NULL;
        if (op == OP_REC) {
            st = get_rec_plan(ctx, k, m, erased, ne, src, &mat, &tab);
            if (st != BM_OK) return st;
            jb.src = src;
            jb.mat = mat;
            jb.tab = tab;
        } else if (op == OP_FREC) {
            uint32_t n = 0u;
            (void)bm_coding_fft_rs_layout(k, m, NULL, &n);
            loc = (uint16_t *)malloc((size_t)n * sizeof *loc);
            pos = (uint32_t *)malloc((size_t)ne * sizeof *pos);
            st = (loc == NULL || pos == NULL)
                     ? BM_ERR_MEMORY
                     : bm_coding_fft_locator(k, m, erased, ne, loc, pos);
            if (st != BM_OK) {
                free(loc);
                free(pos);
                return st;
            }
            jb.loc = loc;
            jb.pos = pos;
        }
        st = run_sync(ctx, &jb, params, info, has_priv);
        free(mat);
        free(loc);
        free(pos);
        return st;
    }
}

static bm_status stripe_encode(int op, bm_gpu_coding *ctx, void *cb, uint32_t k,
                               uint32_t m, uint64_t len, void *in_buf,
                               size_t in_off, const uint32_t *erased,
                               uint32_t ne, void *out_buf, size_t out_off)
{
    const int rec = op == OP_REC || op == OP_FREC;
    if (ctx == NULL || in_buf == NULL || out_buf == NULL ||
        (rec && erased == NULL && ne != 0u) || !check_cb(ctx, cb)) {
        return BM_ERR_ARG;
    }
    uint64_t in_b = 0u, out_b = 0u;
    bm_status st = (op == OP_ENC || op == OP_REC)
                       ? shape_rs(k, m, len, ne, &in_b, &out_b, rec)
                       : shape_fft(k, m, len, ne, &in_b, &out_b, rec);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> in = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;
        if (!check_buf_range(in, ctx->dev, in_off, in_b, 4u) ||
            !check_buf_range(out, ctx->dev, out_off, out_b, 4u) ||
            bufs_overlap(in, in_off, in_b, out, out_off, out_b)) {
            return BM_ERR_ARG;
        }
        if (rec) {
            st = bm_coding_check_erased(k + m, erased, ne);
            if (st != BM_OK) return st;
        }
        if (len == 0u || (rec && ne == 0u)) return BM_OK;
        cod_job jb = {0};
        jb.op = op;
        jb.a = k;
        jb.b = m;
        jb.len = len;
        jb.erased = erased;
        jb.n_erased = ne;
        jb.in = in;
        jb.out = out;
        jb.in_off = in_off;
        jb.out_off = out_off;
        jb.bytes_in = in_b;
        jb.bytes_out = out_b;
        job_finish_shape(&jb);
        uint32_t src[255];
        uint8_t *mat = NULL;
        id<MTLBuffer> tab = nil;
        uint16_t *loc = NULL;
        uint32_t *pos = NULL;
        if (op == OP_REC) {
            st = get_rec_plan(ctx, k, m, erased, ne, src, &mat, &tab);
            if (st != BM_OK) return st;
            jb.src = src;
            jb.mat = mat;
            jb.tab = tab;
        } else if (op == OP_FREC) {
            uint32_t n = 0u;
            (void)bm_coding_fft_rs_layout(k, m, NULL, &n);
            loc = (uint16_t *)malloc((size_t)n * sizeof *loc);
            pos = (uint32_t *)malloc((size_t)ne * sizeof *pos);
            st = (loc == NULL || pos == NULL)
                     ? BM_ERR_MEMORY
                     : bm_coding_fft_locator(k, m, erased, ne, loc, pos);
            if (st != BM_OK) {
                free(loc);
                free(pos);
                return st;
            }
            jb.loc = loc;
            jb.pos = pos;
        }
        st = run_encode(ctx, cb, &jb);
        free(mat);
        free(loc);
        free(pos);
        return st;
    }
}

bm_status bm_gpu_coding_rs_encode_u8_encode(bm_gpu_coding *ctx, void *cb,
                                            uint32_t k, uint32_t m,
                                            uint64_t len, void *data_buf,
                                            size_t data_off, void *parity_buf,
                                            size_t parity_off)
{
    return stripe_encode(OP_ENC, ctx, cb, k, m, len, data_buf, data_off, NULL,
                         0u, parity_buf, parity_off);
}

bm_status bm_gpu_coding_rs_reconstruct_u8_encode(
    bm_gpu_coding *ctx, void *cb, uint32_t k, uint32_t m, uint64_t len,
    void *shards_buf, size_t shards_off, const uint32_t *erased,
    uint32_t n_erased, void *out_buf, size_t out_off)
{
    return stripe_encode(OP_REC, ctx, cb, k, m, len, shards_buf, shards_off,
                         erased, n_erased, out_buf, out_off);
}

bm_status bm_gpu_coding_fft_rs_encode_u16_encode(
    bm_gpu_coding *ctx, void *cb, uint32_t k, uint32_t m, uint64_t len,
    void *data_buf, size_t data_off, void *parity_buf, size_t parity_off)
{
    return stripe_encode(OP_FENC, ctx, cb, k, m, len, data_buf, data_off, NULL,
                         0u, parity_buf, parity_off);
}

bm_status bm_gpu_coding_fft_rs_reconstruct_u16_encode(
    bm_gpu_coding *ctx, void *cb, uint32_t k, uint32_t m, uint64_t len,
    void *shards_buf, size_t shards_off, const uint32_t *erased,
    uint32_t n_erased, void *out_buf, size_t out_off)
{
    return stripe_encode(OP_FREC, ctx, cb, k, m, len, shards_buf, shards_off,
                         erased, n_erased, out_buf, out_off);
}

bm_status bm_gpu_coding_rs_encode_u8(bm_gpu_coding *ctx, uint32_t k,
                                     uint32_t m, uint64_t len, void *data_buf,
                                     void *parity_buf,
                                     const bm_coding_params *params,
                                     bm_coding_info *info)
{
    return stripe_sync(OP_ENC, ctx, k, m, len, data_buf, parity_buf, NULL, 0u,
                       params, info);
}

bm_status bm_gpu_coding_rs_reconstruct_u8(
    bm_gpu_coding *ctx, uint32_t k, uint32_t m, uint64_t len, void *shards_buf,
    const uint32_t *erased, uint32_t n_erased, void *out_buf,
    const bm_coding_params *params, bm_coding_info *info)
{
    return stripe_sync(OP_REC, ctx, k, m, len, shards_buf, out_buf, erased,
                       n_erased, params, info);
}

bm_status bm_gpu_coding_fft_rs_encode_u16(bm_gpu_coding *ctx, uint32_t k,
                                          uint32_t m, uint64_t len,
                                          void *data_buf, void *parity_buf,
                                          const bm_coding_params *params,
                                          bm_coding_info *info)
{
    return stripe_sync(OP_FENC, ctx, k, m, len, data_buf, parity_buf, NULL, 0u,
                       params, info);
}

bm_status bm_gpu_coding_fft_rs_reconstruct_u16(
    bm_gpu_coding *ctx, uint32_t k, uint32_t m, uint64_t len, void *shards_buf,
    const uint32_t *erased, uint32_t n_erased, void *out_buf,
    const bm_coding_params *params, bm_coding_info *info)
{
    return stripe_sync(OP_FREC, ctx, k, m, len, shards_buf, out_buf, erased,
                       n_erased, params, info);
}

static bm_status decode_shape(uint32_t n, uint32_t k, uint64_t batch,
                              uint64_t *bytes, uint64_t *cbytes)
{
    if (k == 0u || n <= k || n > BM_CODING_DECODE_MAX_N) return BM_ERR_RANGE;
    if (mul_ovf(batch, n, bytes) || mul_ovf(batch, 4u, cbytes)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gpu_coding_rs_decode_errors_u8_encode(
    bm_gpu_coding *ctx, void *cb, uint32_t n, uint32_t k, uint64_t batch,
    void *in_buf, size_t in_off, void *mask_buf, size_t mask_off,
    void *out_buf, size_t out_off, void *corrected_buf, size_t corrected_off)
{
    if (ctx == NULL || in_buf == NULL || out_buf == NULL ||
        corrected_buf == NULL || !check_cb(ctx, cb)) {
        return BM_ERR_ARG;
    }
    uint64_t bytes = 0u, cbytes = 0u;
    bm_status st = decode_shape(n, k, batch, &bytes, &cbytes);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> in = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> mask = (__bridge id<MTLBuffer>)mask_buf;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;
        id<MTLBuffer> corr = (__bridge id<MTLBuffer>)corrected_buf;
        const int in_place = in == out && in_off == out_off;
        if (!check_buf_range(in, ctx->dev, in_off, bytes, 4u) ||
            !check_buf_range(out, ctx->dev, out_off, bytes, 4u) ||
            !check_buf_range(corr, ctx->dev, corrected_off, cbytes, 4u) ||
            (mask != nil &&
             !check_buf_range(mask, ctx->dev, mask_off, bytes, 4u)) ||
            (!in_place && bufs_overlap(in, in_off, bytes, out, out_off, bytes)) ||
            bufs_overlap(mask, mask_off, bytes, out, out_off, bytes) ||
            bufs_overlap(corr, corrected_off, cbytes, out, out_off, bytes) ||
            bufs_overlap(corr, corrected_off, cbytes, in, in_off, bytes) ||
            bufs_overlap(corr, corrected_off, cbytes, mask, mask_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (batch == 0u) return BM_OK;
        cod_job jb = {0};
        jb.op = OP_DEC;
        jb.a = n;
        jb.b = k;
        jb.batch = batch;
        jb.in = in;
        jb.out = out;
        jb.mask = mask;
        jb.res = corr;
        jb.in_off = in_off;
        jb.out_off = out_off;
        jb.mask_off = mask_off;
        jb.res_off = corrected_off;
        jb.bytes_in = bytes * (mask != nil ? 2u : 1u);
        jb.bytes_out = bytes + cbytes;
        job_finish_shape(&jb);
        return run_encode(ctx, cb, &jb);
    }
}

bm_status bm_gpu_coding_rs_decode_errors_u8(
    bm_gpu_coding *ctx, uint32_t n, uint32_t k, uint64_t batch, void *in_buf,
    void *mask_buf, void *out_buf, int32_t *corrected,
    const bm_coding_params *params, bm_coding_info *info)
{
    if (ctx == NULL || in_buf == NULL || out_buf == NULL) return BM_ERR_ARG;
    bm_status st = bm_coding_params_check(params);
    if (st != BM_OK) return st;
    uint64_t bytes = 0u, cbytes = 0u;
    st = decode_shape(n, k, batch, &bytes, &cbytes);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> in = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> mask = (__bridge id<MTLBuffer>)mask_buf;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;
        const int has_priv =
            is_private_buf(in) || is_private_buf(out) || is_private_buf(mask);
        if (cpu_only_mode(ctx) && has_priv) return BM_ERR_ARG;
        if (!check_buf_range(in, ctx->dev, 0u, bytes, 1u) ||
            !check_buf_range(out, ctx->dev, 0u, bytes, 1u) ||
            (mask != nil && !check_buf_range(mask, ctx->dev, 0u, bytes, 1u)) ||
            bufs_overlap(mask, 0u, bytes, out, 0u, bytes) ||
            host_overlaps_buf(corrected, cbytes, in, 0u, bytes) ||
            host_overlaps_buf(corrected, cbytes, out, 0u, bytes) ||
            host_overlaps_buf(corrected, cbytes, mask, 0u, bytes)) {
            return BM_ERR_ARG;
        }
        cod_job jb = {0};
        jb.op = OP_DEC;
        jb.a = n;
        jb.b = k;
        jb.batch = batch;
        jb.in = in;
        jb.out = out;
        jb.mask = mask;
        jb.corrected = corrected;
        jb.bytes_in = bytes * (mask != nil ? 2u : 1u);
        jb.bytes_out = bytes + (corrected != NULL ? cbytes : 0u);
        job_finish_shape(&jb);
        return run_sync(ctx, &jb, params, info, has_priv);
    }
}

static bm_status rlnc_shape(uint32_t k, uint64_t len, uint64_t batch,
                            uint64_t *cb_out, uint64_t *pb_out,
                            uint64_t *rb_out)
{
    if (k == 0u || k > BM_CODING_RLNC_MAX_K) return BM_ERR_RANGE;
    if (mul_ovf(batch, (uint64_t)k * k, cb_out) ||
        mul_ovf(batch, (uint64_t)k, pb_out) || mul_ovf(*pb_out, len, pb_out) ||
        mul_ovf(batch, 4u, rb_out)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gpu_coding_rlnc_solve_u8_encode(
    bm_gpu_coding *ctx, void *cb, uint32_t k, uint64_t len, uint64_t batch,
    void *coef_buf, size_t coef_off, void *payload_buf, size_t payload_off,
    void *out_buf, size_t out_off, void *rank_buf, size_t rank_off)
{
    if (ctx == NULL || coef_buf == NULL || payload_buf == NULL ||
        out_buf == NULL || rank_buf == NULL || !check_cb(ctx, cb)) {
        return BM_ERR_ARG;
    }
    uint64_t cbytes = 0u, pbytes = 0u, rbytes = 0u;
    bm_status st = rlnc_shape(k, len, batch, &cbytes, &pbytes, &rbytes);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> coef = (__bridge id<MTLBuffer>)coef_buf;
        id<MTLBuffer> pay = (__bridge id<MTLBuffer>)payload_buf;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;
        id<MTLBuffer> rank = (__bridge id<MTLBuffer>)rank_buf;
        if (!check_buf_range(coef, ctx->dev, coef_off, cbytes, 4u) ||
            !check_buf_range(pay, ctx->dev, payload_off, pbytes, 4u) ||
            !check_buf_range(out, ctx->dev, out_off, pbytes, 4u) ||
            !check_buf_range(rank, ctx->dev, rank_off, rbytes, 4u) ||
            bufs_overlap(coef, coef_off, cbytes, out, out_off, pbytes) ||
            bufs_overlap(pay, payload_off, pbytes, out, out_off, pbytes) ||
            bufs_overlap(rank, rank_off, rbytes, out, out_off, pbytes) ||
            bufs_overlap(rank, rank_off, rbytes, coef, coef_off, cbytes) ||
            bufs_overlap(rank, rank_off, rbytes, pay, payload_off, pbytes)) {
            return BM_ERR_ARG;
        }
        if (batch == 0u) return BM_OK;
        cod_job jb = {0};
        jb.op = OP_RLNC;
        jb.a = k;
        jb.len = len;
        jb.batch = batch;
        jb.coef = coef;
        jb.in = pay;
        jb.out = out;
        jb.res = rank;
        jb.coef_off = coef_off;
        jb.in_off = payload_off;
        jb.out_off = out_off;
        jb.res_off = rank_off;
        jb.bytes_in = cbytes + pbytes;
        jb.bytes_out = pbytes + rbytes;
        job_finish_shape(&jb);
        return run_encode(ctx, cb, &jb);
    }
}

bm_status bm_gpu_coding_rlnc_solve_u8(bm_gpu_coding *ctx, uint32_t k,
                                      uint64_t len, uint64_t batch,
                                      void *coef_buf, void *payload_buf,
                                      void *out_buf, uint32_t *rank_out,
                                      const bm_coding_params *params,
                                      bm_coding_info *info)
{
    if (ctx == NULL || coef_buf == NULL || payload_buf == NULL ||
        out_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_coding_params_check(params);
    if (st != BM_OK) return st;
    uint64_t cbytes = 0u, pbytes = 0u, rbytes = 0u;
    st = rlnc_shape(k, len, batch, &cbytes, &pbytes, &rbytes);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> coef = (__bridge id<MTLBuffer>)coef_buf;
        id<MTLBuffer> pay = (__bridge id<MTLBuffer>)payload_buf;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;
        const int has_priv =
            is_private_buf(coef) || is_private_buf(pay) || is_private_buf(out);
        if (cpu_only_mode(ctx) && has_priv) return BM_ERR_ARG;
        if (!check_buf_range(coef, ctx->dev, 0u, cbytes, 1u) ||
            !check_buf_range(pay, ctx->dev, 0u, pbytes, 1u) ||
            !check_buf_range(out, ctx->dev, 0u, pbytes, 1u) ||
            bufs_overlap(coef, 0u, cbytes, out, 0u, pbytes) ||
            bufs_overlap(pay, 0u, pbytes, out, 0u, pbytes) ||
            host_overlaps_buf(rank_out, rbytes, coef, 0u, cbytes) ||
            host_overlaps_buf(rank_out, rbytes, pay, 0u, pbytes) ||
            host_overlaps_buf(rank_out, rbytes, out, 0u, pbytes)) {
            return BM_ERR_ARG;
        }
        cod_job jb = {0};
        jb.op = OP_RLNC;
        jb.a = k;
        jb.len = len;
        jb.batch = batch;
        jb.coef = coef;
        jb.in = pay;
        jb.out = out;
        jb.rank = rank_out;
        jb.bytes_in = cbytes + pbytes;
        jb.bytes_out = pbytes + (rank_out != NULL ? rbytes : 0u);
        job_finish_shape(&jb);
        return run_sync(ctx, &jb, params, info, has_priv);
    }
}
