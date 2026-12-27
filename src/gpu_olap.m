// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/olap.h>
#include <baremetal/timing.h>

// Hidden CPU range helpers defined in src/cpu_olap.c for zero-copy
// whole-machine unified-memory execution.
__attribute__((visibility("hidden"))) bm_status bm_cpu_olap_filter_u32_range(
    const bm_olap_filter_u32_desc *desc, const uint32_t *col,
    const uint32_t *col2, const uint8_t *mask, uint32_t *out_idx,
    uint32_t *out_val, uint32_t r_start, uint32_t r_end, uint32_t *count_out,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_olap_filter_f32_range(
    const bm_olap_filter_f32_desc *desc, const float *col, const float *col2,
    const uint8_t *mask, uint32_t *out_idx, float *out_val, uint32_t r_start,
    uint32_t r_end, uint32_t *count_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_olap_group_agg_range(
    const bm_olap_group_desc *desc, const uint32_t *keys, const void *val,
    uint32_t r_start, uint32_t r_end, uint32_t *out_keys, uint64_t *out_count,
    void *out_sum, void *out_min, void *out_max, uint32_t *out_num_groups,
    uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_olap_copy_u32(uint32_t *dst, const uint32_t *src, size_t n);

__attribute__((visibility("hidden"))) bm_status bm_cpu_olap_hash_join_probe_raw(
    uint32_t mode, uint32_t cap, uint32_t has_spec, uint32_t spec_idx,
    const uint32_t *flat_ht, const uint32_t *csr_off, const uint32_t *csr_kv,
    bm_olap_join_kind kind, const uint32_t *probe_keys, uint32_t s_start,
    uint32_t s_end, uint32_t out_cap, uint32_t *out_build, uint32_t *out_probe,
    uint32_t *ext_tmp, uint64_t *count_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_olap_hash_join_probe_part_stage1(
    uint32_t p_bits, const uint32_t *p_ht_off, const uint32_t *p_cap,
    const uint32_t *part_ht, uint32_t has_spec, uint32_t spec_idx,
    const uint32_t *probe_keys, uint32_t s_start, uint32_t s_end,
    uint32_t *s_part, uint32_t *p_off_out, uint32_t *p_hits_out,
    uint32_t *nt_out, uint64_t *count_out, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_olap_hash_join_probe_part_stage2(
    uint32_t P, const uint32_t *s_part, const uint32_t *p_off,
    const uint32_t *p_hits, uint32_t nt, uint64_t base_dst, uint32_t out_cap,
    uint32_t *out_build, uint32_t *out_probe);

__attribute__((visibility("hidden"))) bm_status bm_cpu_olap_filter_agg_range(
    const bm_olap_filter_agg_desc *desc, const void *col_a, const void *col_b,
    const void *val, uint32_t r_start, uint32_t r_end, bm_olap_agg_result *out,
    uint32_t threads);

#define OLAP_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define OLAP_HETERO_RATE_WEIGHT 0.5
#define OLAP_HETERO_SNAP_RATIO 1.35
#define OLAP_HETERO_OH_CAP_NS 2000000ull
#define OLAP_HETERO_HYSTERESIS 0.015
#define OLAP_HETERO_MIN_FRAC 0.35
#define OLAP_HETERO_MAX_FRAC 0.96
#define OLAP_FILTER_TILE 4096u
#define OLAP_JOIN_TILE 4096u
#define OLAP_EMPTY_KEY 0xFFFFFFFFu

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_olap_mode m)
{
    return m >= BM_OLAP_AUTO && m <= BM_OLAP_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) {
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

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)(s * 1e9 + 0.5) : 0ull;
}

static inline int pso_supports_tg(id<MTLComputePipelineState> pso, uint32_t want)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= want;
}

static inline size_t align256(size_t v)
{
    return (v + 255u) & ~(size_t)255u;
}

static inline uint32_t next_pow2_u32(uint32_t v)
{
    if (v <= 1u) {
        return 1u;
    }
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

// ---------------------------------------------------------------------------
// Shared Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_filter_params {
    uint32_t r_start;
    uint32_t r_end;
    uint32_t num_tiles;
    uint32_t num_chunks;
    uint32_t is_f32;
    uint32_t cmp;
    uint32_t lo_bits;
    uint32_t hi_bits;
    uint32_t has_col2;
    uint32_t cmp2;
    uint32_t lo2_bits;
    uint32_t hi2_bits;
    uint32_t has_mask;
    uint32_t has_out_idx;
    uint32_t has_out_val;
    uint32_t pad0;
} gpu_filter_params;

typedef struct gpu_filter_agg_params {
    uint32_t r_start;
    uint32_t r_end;
    uint32_t num_tgs;
    uint32_t pred_dtype;
    uint32_t val_dtype;
    uint32_t cmp_a;
    uint32_t lo_a_bits;
    uint32_t hi_a_bits;
    uint32_t has_col_b;
    uint32_t cmp_b;
    uint32_t lo_b_bits;
    uint32_t hi_b_bits;
    uint32_t has_val;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_filter_agg_params;

typedef struct gpu_group_params {
    uint32_t r_start;
    uint32_t r_end;
    uint32_t num_groups; // DENSE: G; HASH: output capacity
    uint32_t val_dtype;  // 0=F32, 1=I32
    uint32_t replicas;   // Path A: num_tgs; Path B: sub_k
    uint32_t num_tgs;
    uint32_t has_out_keys;
    uint32_t has_out_count;
    uint32_t has_out_sum;
    uint32_t has_out_min;
    uint32_t has_out_max;
    uint32_t has_n_groups;
    uint32_t sort_shift;
    uint32_t sort_tiles;
    uint32_t sort_chunks;
    uint32_t sort_tpc;
    uint32_t p_bits;
    uint32_t p_count;
    uint32_t seg_tiles;
    uint32_t dense_scatter;
} gpu_group_params;

typedef struct gpu_join_params {
    uint32_t n_build;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t out_cap;
    uint32_t kind;       // 0=INNER, 1=SEMI, 2=ANTI
    uint32_t flat_cap;   // flat open-addressing slots (pow2)
    uint32_t csr_cap;    // CSR buckets (pow2)
    uint32_t num_tiles;
    uint32_t num_chunks;
    uint32_t p_bits;     // radix partition bits (6 or 7)
    uint32_t p_count;    // 1 << p_bits
    uint32_t p_start;    // wave partition start
    uint32_t p_end;      // wave partition end
    uint32_t tpc;        // tiles per chunk for radix scan
    uint32_t pad0;
    uint32_t pad1;
} gpu_join_params;

// ---------------------------------------------------------------------------
// Metal Library 1: Precision Helpers, Filter & Compaction, Fused Filter-Agg
// ---------------------------------------------------------------------------

static NSString *olap_filter_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct FilterP {\n"
        "    uint r_start, r_end, num_tiles, num_chunks;\n"
        "    uint is_f32, cmp, lo_bits, hi_bits;\n"
        "    uint has_col2, cmp2, lo2_bits, hi2_bits;\n"
        "    uint has_mask, has_out_idx, has_out_val, pad0;\n"
        "};\n"
        "\n"
        "struct FilterAggP {\n"
        "    uint r_start, r_end, num_tgs, pred_dtype;\n"
        "    uint val_dtype, cmp_a, lo_a_bits, hi_a_bits;\n"
        "    uint has_col_b, cmp_b, lo_b_bits, hi_b_bits;\n"
        "    uint has_val, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct AggPartial {\n"
        "    ulong count;\n"
        "    float sum_hi;\n"
        "    float sum_lo;\n"
        "    long sum_i64;\n"
        "    float min_f32;\n"
        "    float max_f32;\n"
        "    int min_i32;\n"
        "    int max_i32;\n"
        "};\n"
        "\n"
        "struct AggOut {\n"
        "    ulong count;\n"
        "    ulong sum_f64_bits;\n"
        "    long sum_i64;\n"
        "    float min_f32;\n"
        "    float max_f32;\n"
        "    int min_i32;\n"
        "    int max_i32;\n"
        "};\n"
        "\n"
        "static inline ulong f32_to_f64_bits(float x) {\n"
        "    uint u = as_type<uint>(x);\n"
        "    ulong sign = ulong(u >> 31) << 63;\n"
        "    uint exp = (u >> 23) & 0xFFu;\n"
        "    uint frac = u & 0x7FFFFFu;\n"
        "    if (exp == 0u) {\n"
        "        if (frac == 0u) return sign;\n"
        "        uint lz = clz(frac) - 8u;\n"
        "        ulong m = ulong(frac << lz) & 0x7FFFFFull;\n"
        "        ulong e = 897ull - ulong(lz);\n"
        "        return sign | (e << 52) | (m << 29);\n"
        "    }\n"
        "    if (exp == 0xFFu) {\n"
        "        return sign | (0x7FFull << 52) | (ulong(frac) << 29);\n"
        "    }\n"
        "    ulong e = ulong(exp) + 896ull;\n"
        "    return sign | (e << 52) | (ulong(frac) << 29);\n"
        "}\n"
        "\n"
        "static inline ulong f64_add_bits(ulong a, ulong b) {\n"
        "    if ((a << 1) == 0ull) return ((b << 1) == 0ull) ? (a & b) : b;\n"
        "    if ((b << 1) == 0ull) return a;\n"
        "    ulong sa = a >> 63, sb = b >> 63;\n"
        "    ulong ea = (a >> 52) & 0x7FFull, eb = (b >> 52) & 0x7FFull;\n"
        "    ulong fa = a & 0xFFFFFFFFFFFFFull, fb = b & 0xFFFFFFFFFFFFFull;\n"
        "    if (ea == 0x7FFull || eb == 0x7FFull) {\n"
        "        if ((ea == 0x7FFull && fa != 0ull) || (eb == 0x7FFull && fb != 0ull))\n"
        "            return 0x7FF8000000000000ull;\n"
        "        if (ea == 0x7FFull && eb == 0x7FFull && sa != sb)\n"
        "            return 0x7FF8000000000000ull;\n"
        "        return (ea == 0x7FFull) ? a : b;\n"
        "    }\n"
        "    ulong ma = (ea != 0ull ? (0x10000000000000ull | fa) : fa) << 3;\n"
        "    ulong mb = (eb != 0ull ? (0x10000000000000ull | fb) : fb) << 3;\n"
        "    ulong eae = ea != 0ull ? ea : 1ull;\n"
        "    ulong ebe = eb != 0ull ? eb : 1ull;\n"
        "    if (eae < ebe || (eae == ebe && ma < mb)) {\n"
        "        ulong ts = sa; sa = sb; sb = ts;\n"
        "        ulong te = eae; eae = ebe; ebe = te;\n"
        "        ulong tm = ma; ma = mb; mb = tm;\n"
        "    }\n"
        "    ulong diff = eae - ebe;\n"
        "    if (diff > 0ull) {\n"
        "        if (diff >= 57ull) {\n"
        "            mb = (mb != 0ull) ? 1ull : 0ull;\n"
        "        } else {\n"
        "            ulong st = ((mb & ((1ull << diff) - 1ull)) != 0ull) ? 1ull : 0ull;\n"
        "            mb = (mb >> diff) | st;\n"
        "        }\n"
        "    }\n"
        "    ulong m;\n"
        "    ulong er = eae;\n"
        "    if (sa == sb) {\n"
        "        m = ma + mb;\n"
        "        if ((m & (1ull << 56)) != 0ull) {\n"
        "            ulong st = m & 1ull;\n"
        "            m = (m >> 1) | st;\n"
        "            er++;\n"
        "        }\n"
        "    } else {\n"
        "        m = ma - mb;\n"
        "        if (m == 0ull) return 0ull;\n"
        "        ulong lz = clz(m);\n"
        "        ulong sh = (lz > 8ull) ? (lz - 8ull) : 0ull;\n"
        "        if (sh > 0ull) {\n"
        "            if (er > sh) {\n"
        "                m <<= sh;\n"
        "                er -= sh;\n"
        "            } else {\n"
        "                m <<= (er - 1ull);\n"
        "                er = 0ull;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    ulong grs = m & 7ull;\n"
        "    ulong inc = (grs > 4ull || (grs == 4ull && ((m >> 3) & 1ull) != 0ull)) ? 1ull : 0ull;\n"
        "    m = (m >> 3) + inc;\n"
        "    if ((m & (1ull << 53)) != 0ull) {\n"
        "        m >>= 1;\n"
        "        er++;\n"
        "    }\n"
        "    if (er == 0ull && (m & (1ull << 52)) != 0ull) er = 1ull;\n"
        "    if (er >= 0x7FFull) return (sa << 63) | (0x7FFull << 52);\n"
        "    return (sa << 63) | (er << 52) | (m & 0xFFFFFFFFFFFFFull);\n"
        "}\n"
        "\n"
        "static inline float2 two_sum_add(float2 acc, float x) {\n"
        "    float s = acc.x + x;\n"
        "    if (!isfinite(s)) return float2(s, 0.0f);\n"
        "    float v = s - acc.x;\n"
        "    float e = (acc.x - (s - v)) + (x - v);\n"
        "    return float2(s, acc.y + e);\n"
        "}\n"
        "\n"
        "static inline float2 two_sum_merge(float2 a, float2 b) {\n"
        "    float2 r = two_sum_add(a, b.x);\n"
        "    if (!isfinite(r.x)) return r;\n"
        "    r.y += b.y;\n"
        "    float s = r.x + r.y;\n"
        "    if (!isfinite(s)) return float2(s, 0.0f);\n"
        "    return float2(s, r.y - (s - r.x));\n"
        "}\n"
        "\n"
        "static inline bool eval_u32(uint x, uint cmp, uint lo, uint hi) {\n"
        "    switch (cmp) {\n"
        "        case 0u: return x >= lo && x <= hi;\n"
        "        case 1u: return x == lo;\n"
        "        case 2u: return x != lo;\n"
        "        case 3u: return x < lo;\n"
        "        case 4u: return x <= lo;\n"
        "        case 5u: return x > lo;\n"
        "        default: return x >= lo;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline bool eval_f32(float x, uint cmp, float lo, float hi) {\n"
        "    switch (cmp) {\n"
        "        case 0u: return x >= lo && x <= hi;\n"
        "        case 1u: return x == lo;\n"
        "        case 2u: return x != lo;\n"
        "        case 3u: return x < lo;\n"
        "        case 4u: return x <= lo;\n"
        "        case 5u: return x > lo;\n"
        "        default: return x >= lo;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline bool eval_filter_row(uint idx, constant FilterP &p,\n"
        "                                   device const uint *col,\n"
        "                                   device const uint *col2,\n"
        "                                   device const uchar *mask) {\n"
        "    bool ok;\n"
        "    if (p.is_f32 != 0u) {\n"
        "        float x = as_type<float>(col[idx]);\n"
        "        ok = eval_f32(x, p.cmp, as_type<float>(p.lo_bits), as_type<float>(p.hi_bits));\n"
        "        if (ok && p.has_col2 != 0u) {\n"
        "            float y = as_type<float>(col2[idx]);\n"
        "            ok = eval_f32(y, p.cmp2, as_type<float>(p.lo2_bits), as_type<float>(p.hi2_bits));\n"
        "        }\n"
        "    } else {\n"
        "        uint x = col[idx];\n"
        "        ok = eval_u32(x, p.cmp, p.lo_bits, p.hi_bits);\n"
        "        if (ok && p.has_col2 != 0u) {\n"
        "            ok = eval_u32(col2[idx], p.cmp2, p.lo2_bits, p.hi2_bits);\n"
        "        }\n"
        "    }\n"
        "    if (ok && p.has_mask != 0u) ok = (mask[idx] != 0u);\n"
        "    return ok;\n"
        "}\n"
        "\n"
        "// Pass 1: Evaluate predicates, write packed 1-bit bitmask (8 MiB @ 64M),\n"
        "// and record per-tile (4096-row) match count.\n"
        "kernel void olap_filter_count(\n"
        "    constant FilterP &p [[buffer(0)]],\n"
        "    device const uint *col [[buffer(1)]],\n"
        "    device const uint *col2 [[buffer(2)]],\n"
        "    device const uchar *mask [[buffer(3)]],\n"
        "    device uint *bitmask [[buffer(4)]],\n"
        "    device uint *tile_cnt [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint tile_off = tgid * 4096u;\n"
        "    uint total_n = p.r_end - p.r_start;\n"
        "    uint sg_cnt = 0u;\n"
        "    uint bm_base = tgid * 128u;\n"
        "    bool fast_f32_between = (p.is_f32 != 0u && p.cmp == 0u &&\n"
        "                             p.has_col2 == 0u && p.has_mask == 0u);\n"
        "    float flo = as_type<float>(p.lo_bits);\n"
        "    float fhi = as_type<float>(p.hi_bits);\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint rel = tile_off + w * 256u + lid;\n"
        "        bool ok = false;\n"
        "        if (rel < total_n) {\n"
        "            uint idx = p.r_start + rel;\n"
        "            if (fast_f32_between) {\n"
        "                float x = as_type<float>(col[idx]);\n"
        "                ok = (x >= flo && x <= fhi);\n"
        "            } else {\n"
        "                ok = eval_filter_row(idx, p, col, col2, mask);\n"
        "            }\n"
        "        }\n"
        "        uint vote = uint(simd_vote::vote_t(simd_ballot(ok)));\n"
        "        if (ln == 0u) {\n"
        "            bitmask[bm_base + w * 8u + sg] = vote;\n"
        "            sg_cnt += popcount(vote);\n"
        "        }\n"
        "    }\n"
        "    threadgroup uint s_sg[8];\n"
        "    if (ln == 0u) s_sg[sg] = sg_cnt;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        uint tot = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3] +\n"
        "                   s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7];\n"
        "        tile_cnt[tgid] = tot;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 2a: Intra-chunk exclusive prefix scan of 256 tile counts.\n"
        "kernel void olap_scan_chunks(\n"
        "    constant uint4 &dims [[buffer(0)]], // x=num_tiles, y=num_chunks\n"
        "    device uint *tile_cnt [[buffer(1)]],\n"
        "    device uint *chunk_sum [[buffer(2)]],\n"
        "    uint ch [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint t = ch * 256u + lid;\n"
        "    uint c = (t < dims.x) ? tile_cnt[t] : 0u;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint pre = simd_prefix_exclusive_sum(c);\n"
        "    threadgroup uint s_sg[8];\n"
        "    if (ln == 31u) s_sg[sg] = pre + c;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "        uint xp = simd_prefix_exclusive_sum(x);\n"
        "        if (ln < 8u) s_sg[ln] = xp;\n"
        "        if (ln == 7u) chunk_sum[ch] = xp + x;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (t < dims.x) tile_cnt[t] = s_sg[sg] + pre;\n"
        "}\n"
        "\n"
        "// Pass 2b: Global exclusive prefix scan over chunk_sum[0..num_chunks).\n"
        "// Writes exact uint32 total count to total_out[0] (4 bytes).\n"
        "kernel void olap_scan_global(\n"
        "    constant uint4 &dims [[buffer(0)]], // x=num_tiles, y=num_chunks\n"
        "    device uint *chunk_sum [[buffer(1)]],\n"
        "    device uint *total_out [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint s_sg[8];\n"
        "    uint carry = 0u;\n"
        "    uint n_ch = dims.y;\n"
        "    for (uint base = 0u; base < n_ch; base += 256u) {\n"
        "        uint idx = base + lid;\n"
        "        uint c = (idx < n_ch) ? chunk_sum[idx] : 0u;\n"
        "        uint pre = simd_prefix_exclusive_sum(c);\n"
        "        if (ln == 31u) s_sg[sg] = pre + c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) s_sg[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (idx < n_ch) chunk_sum[idx] = carry + s_sg[sg] + pre;\n"
        "        threadgroup uint block_tot;\n"
        "        if (lid == 255u) block_tot = s_sg[7] + pre + c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        carry += block_tot;\n"
        "    }\n"
        "    if (lid == 0u) total_out[0] = carry;\n"
        "}\n"
        "\n"
        "// Pass 3: Order-preserving coalesced compaction directly from 1-bit bitmask.\n"
        "// Never re-reads col when has_out_val == 0!\n"
        "kernel void olap_filter_scatter(\n"
        "    constant FilterP &p [[buffer(0)]],\n"
        "    device const uint *col [[buffer(1)]],\n"
        "    device const uint *bitmask [[buffer(2)]],\n"
        "    device const uint *tile_off_in [[buffer(3)]],\n"
        "    device const uint *chunk_off_in [[buffer(4)]],\n"
        "    device const uint *total_in [[buffer(5)]],\n"
        "    device uint *out_idx [[buffer(6)]],\n"
        "    device uint *out_val [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint base_out = chunk_off_in[tgid >> 8] + tile_off_in[tgid];\n"
        "    uint next_out = (tgid + 1u < p.num_tiles)\n"
        "                        ? (chunk_off_in[(tgid + 1u) >> 8] + tile_off_in[tgid + 1u])\n"
        "                        : total_in[0];\n"
        "    if (base_out == next_out) return;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint tile_row0 = p.r_start + tgid * 4096u;\n"
        "    uint bm_base = tgid * 128u;\n"
        "    threadgroup uint s_sg[9];\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint vote = bitmask[bm_base + w * 8u + sg];\n"
        "        uint sg_tot = popcount(vote);\n"
        "        if (ln == 0u) s_sg[sg] = sg_tot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) s_sg[ln] = xp;\n"
        "            if (ln == 7u) s_sg[8] = xp + x;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint wave_tot = s_sg[8];\n"
        "        if (wave_tot != 0u && ((vote >> ln) & 1u) != 0u) {\n"
        "            uint mask_before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "            uint rank = popcount(vote & mask_before);\n"
        "            uint dst = base_out + s_sg[sg] + rank;\n"
        "            uint idx = tile_row0 + w * 256u + lid;\n"
        "            if (p.has_out_idx != 0u) out_idx[dst] = idx;\n"
        "            if (p.has_out_val != 0u) out_val[dst] = col[idx];\n"
        "        }\n"
        "        base_out += wave_tot;\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Single-Pass Zero-Materialization Fused Filtered Aggregation\n"
        "// -------------------------------------------------------------------\n"
        "kernel void olap_filter_agg_pass1(\n"
        "    constant FilterAggP &p [[buffer(0)]],\n"
        "    device const uint *col_a [[buffer(1)]],\n"
        "    device const uint *col_b [[buffer(2)]],\n"
        "    device const uint *val [[buffer(3)]],\n"
        "    device AggPartial *parts [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint stride = p.num_tgs * 256u;\n"
        "    uint i0 = p.r_start + tgid * 256u + lid;\n"
        "    uint i_end = p.r_end;\n"
        "\n"
        "    ulong cnt = 0ull;\n"
        "    float2 sum_f = float2(0.0f, 0.0f);\n"
        "    long sum_i = 0l;\n"
        "    float mn_f = INFINITY;\n"
        "    float mx_f = -INFINITY;\n"
        "    int mn_i = INT_MAX;\n"
        "    int mx_i = INT_MIN;\n"
        "\n"
        "    bool fast_f32_ab = (p.pred_dtype == 0u && p.val_dtype == 0u &&\n"
        "                        p.cmp_a == 0u && p.has_col_b != 0u && p.cmp_b == 6u);\n"
        "    float loa = as_type<float>(p.lo_a_bits), hia = as_type<float>(p.hi_a_bits);\n"
        "    float lob = as_type<float>(p.lo_b_bits), hib = as_type<float>(p.hi_b_bits);\n"
        "\n"
        "    if (fast_f32_ab) {\n"
        "        device const float *af = (device const float *)col_a;\n"
        "        device const float *bf = (device const float *)col_b;\n"
        "        device const float *vf = (p.has_val != 0u) ? (device const float *)val : af;\n"
        "        for (uint i = i0; i < i_end; i += stride) {\n"
        "            float a = af[i];\n"
        "            float b = bf[i];\n"
        "            if (a >= loa && a <= hia && b >= lob) {\n"
        "                float v = (p.has_val != 0u) ? vf[i] : a;\n"
        "                cnt++;\n"
        "                sum_f = two_sum_add(sum_f, v);\n"
        "                mn_f = fmin(mn_f, v);\n"
        "                mx_f = fmax(mx_f, v);\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        for (uint i = i0; i < i_end; i += stride) {\n"
        "            bool ok;\n"
        "            if (p.pred_dtype == 0u) {\n"
        "                ok = eval_f32(as_type<float>(col_a[i]), p.cmp_a, loa, hia);\n"
        "                if (ok && p.has_col_b != 0u) {\n"
        "                    ok = eval_f32(as_type<float>(col_b[i]), p.cmp_b, lob, hib);\n"
        "                }\n"
        "            } else {\n"
        "                ok = eval_u32(col_a[i], p.cmp_a, p.lo_a_bits, p.hi_a_bits);\n"
        "                if (ok && p.has_col_b != 0u) {\n"
        "                    ok = eval_u32(col_b[i], p.cmp_b, p.lo_b_bits, p.hi_b_bits);\n"
        "                }\n"
        "            }\n"
        "            if (ok) {\n"
        "                cnt++;\n"
        "                if (p.val_dtype == 0u) {\n"
        "                    float v = as_type<float>((p.has_val != 0u) ? val[i] : col_a[i]);\n"
        "                    sum_f = two_sum_add(sum_f, v);\n"
        "                    mn_f = fmin(mn_f, v);\n"
        "                    mx_f = fmax(mx_f, v);\n"
        "                } else {\n"
        "                    int v = as_type<int>(val[i]);\n"
        "                    sum_i += long(v);\n"
        "                    mn_i = min(mn_i, v);\n"
        "                    mx_i = max(mx_i, v);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // SIMDgroup reduction via simd_shuffle_down.\n"
        "    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "        ulong oc = ulong(simd_shuffle_down(uint(cnt), d)) |\n"
        "                   (ulong(simd_shuffle_down(uint(cnt >> 32), d)) << 32);\n"
        "        cnt += oc;\n"
        "        if (p.val_dtype == 0u) {\n"
        "            float ohi = simd_shuffle_down(sum_f.x, d);\n"
        "            float olo = simd_shuffle_down(sum_f.y, d);\n"
        "            sum_f = two_sum_merge(sum_f, float2(ohi, olo));\n"
        "            mn_f = fmin(mn_f, simd_shuffle_down(mn_f, d));\n"
        "            mx_f = fmax(mx_f, simd_shuffle_down(mx_f, d));\n"
        "        } else {\n"
        "            ulong oi = ulong(simd_shuffle_down(uint(ulong(sum_i)), d)) |\n"
        "                       (ulong(simd_shuffle_down(uint(ulong(sum_i) >> 32), d)) << 32);\n"
        "            sum_i += long(oi);\n"
        "            mn_i = min(mn_i, simd_shuffle_down(mn_i, d));\n"
        "            mx_i = max(mx_i, simd_shuffle_down(mx_i, d));\n"
        "        }\n"
        "    }\n"
        "    threadgroup AggPartial s_sg[8];\n"
        "    if (ln == 0u) {\n"
        "        s_sg[sg].count = cnt;\n"
        "        s_sg[sg].sum_hi = sum_f.x;\n"
        "        s_sg[sg].sum_lo = sum_f.y;\n"
        "        s_sg[sg].sum_i64 = sum_i;\n"
        "        s_sg[sg].min_f32 = mn_f;\n"
        "        s_sg[sg].max_f32 = mx_f;\n"
        "        s_sg[sg].min_i32 = mn_i;\n"
        "        s_sg[sg].max_i32 = mx_i;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        ulong tc = 0ull;\n"
        "        float2 tf = float2(0.0f, 0.0f);\n"
        "        long ti = 0l;\n"
        "        float tmnf = INFINITY, tmxf = -INFINITY;\n"
        "        int tmni = INT_MAX, tmxi = INT_MIN;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            tc += s_sg[s].count;\n"
        "            tf = two_sum_merge(tf, float2(s_sg[s].sum_hi, s_sg[s].sum_lo));\n"
        "            ti += s_sg[s].sum_i64;\n"
        "            tmnf = fmin(tmnf, s_sg[s].min_f32);\n"
        "            tmxf = fmax(tmxf, s_sg[s].max_f32);\n"
        "            if (s_sg[s].count > 0ull) {\n"
        "                tmni = min(tmni, s_sg[s].min_i32);\n"
        "                tmxi = max(tmxi, s_sg[s].max_i32);\n"
        "            }\n"
        "        }\n"
        "        parts[tgid].count = tc;\n"
        "        parts[tgid].sum_hi = tf.x;\n"
        "        parts[tgid].sum_lo = tf.y;\n"
        "        parts[tgid].sum_i64 = ti;\n"
        "        parts[tgid].min_f32 = tmnf;\n"
        "        parts[tgid].max_f32 = tmxf;\n"
        "        parts[tgid].min_i32 = tmni;\n"
        "        parts[tgid].max_i32 = tmxi;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 2: Merge <= 256 TG partials into exact 40-byte AggOut (IEEE-754 double).\n"
        "kernel void olap_filter_agg_final(\n"
        "    constant FilterAggP &p [[buffer(0)]],\n"
        "    device const AggPartial *parts [[buffer(1)]],\n"
        "    device AggOut *out_res [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    if (lid != 0u) return;\n"
        "    ulong tc = 0ull;\n"
        "    ulong sum_f64 = 0ull;\n"
        "    long ti = 0l;\n"
        "    float tmnf = INFINITY, tmxf = -INFINITY;\n"
        "    int tmni = INT_MAX, tmxi = INT_MIN;\n"
        "    for (uint i = 0u; i < p.num_tgs; i++) {\n"
        "        AggPartial ap = parts[i];\n"
        "        tc += ap.count;\n"
        "        if (p.val_dtype == 0u) {\n"
        "            ulong s = f64_add_bits(f32_to_f64_bits(ap.sum_hi),\n"
        "                                   f32_to_f64_bits(ap.sum_lo));\n"
        "            sum_f64 = f64_add_bits(sum_f64, s);\n"
        "            tmnf = fmin(tmnf, ap.min_f32);\n"
        "            tmxf = fmax(tmxf, ap.max_f32);\n"
        "        } else if (ap.count > 0ull) {\n"
        "            ti += ap.sum_i64;\n"
        "            tmni = min(tmni, ap.min_i32);\n"
        "            tmxi = max(tmxi, ap.max_i32);\n"
        "        }\n"
        "    }\n"
        "    out_res[0].count = tc;\n"
        "    out_res[0].sum_f64_bits = sum_f64;\n"
        "    out_res[0].sum_i64 = ti;\n"
        "    out_res[0].min_f32 = tmnf;\n"
        "    out_res[0].max_f32 = tmxf;\n"
        "    out_res[0].min_i32 = tmni;\n"
        "    out_res[0].max_i32 = tmxi;\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Library 2: Group-Agg (Dense L2/TG + Hash Open-Addr + Radix Sort)
//                  and Exact Equi-Join (Flat + CSR Fallback + Radix Part)
// ---------------------------------------------------------------------------

static NSString *olap_group_join_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint EMPTY_KEY = 0xFFFFFFFFu;\n"
        "\n"
        "struct GroupP {\n"
        "    uint r_start, r_end, num_groups, val_dtype;\n"
        "    uint replicas, num_tgs, has_out_keys, has_out_count;\n"
        "    uint has_out_sum, has_out_min, has_out_max, has_n_groups;\n"
        "    uint sort_shift, sort_tiles, sort_chunks, sort_tpc;\n"
        "    uint p_bits, p_count, seg_tiles, dense_scatter;\n"
        "};\n"
        "\n"
        "struct JoinP {\n"
        "    uint n_build, s_start, s_end, out_cap;\n"
        "    uint kind, flat_cap, csr_cap, num_tiles;\n"
        "    uint num_chunks, p_bits, p_count, p_start;\n"
        "    uint p_end, tpc, pad0, pad1;\n"
        "};\n"
        "\n"
        "static inline uint hash_u32(uint x) {\n"
        "    x ^= x >> 16;\n"
        "    x *= 0x85ebca6bu;\n"
        "    x ^= x >> 13;\n"
        "    x *= 0xc2b2ae35u;\n"
        "    x ^= x >> 16;\n"
        "    return x;\n"
        "}\n"
        "\n"
        "static inline ulong f32_to_f64_bits(float x) {\n"
        "    uint u = as_type<uint>(x);\n"
        "    ulong sign = ulong(u >> 31) << 63;\n"
        "    uint exp = (u >> 23) & 0xFFu;\n"
        "    uint frac = u & 0x7FFFFFu;\n"
        "    if (exp == 0u) {\n"
        "        if (frac == 0u) return sign;\n"
        "        uint lz = clz(frac) - 8u;\n"
        "        ulong m = ulong(frac << lz) & 0x7FFFFFull;\n"
        "        ulong e = 897ull - ulong(lz);\n"
        "        return sign | (e << 52) | (m << 29);\n"
        "    }\n"
        "    if (exp == 0xFFu) return sign | (0x7FFull << 52) | (ulong(frac) << 29);\n"
        "    return sign | ((ulong(exp) + 896ull) << 52) | (ulong(frac) << 29);\n"
        "}\n"
        "\n"
        "static inline ulong f64_add_bits(ulong a, ulong b) {\n"
        "    if ((a << 1) == 0ull) return ((b << 1) == 0ull) ? (a & b) : b;\n"
        "    if ((b << 1) == 0ull) return a;\n"
        "    ulong sa = a >> 63, sb = b >> 63;\n"
        "    ulong ea = (a >> 52) & 0x7FFull, eb = (b >> 52) & 0x7FFull;\n"
        "    ulong fa = a & 0xFFFFFFFFFFFFFull, fb = b & 0xFFFFFFFFFFFFFull;\n"
        "    if (ea == 0x7FFull || eb == 0x7FFull) {\n"
        "        if ((ea == 0x7FFull && fa != 0ull) || (eb == 0x7FFull && fb != 0ull))\n"
        "            return 0x7FF8000000000000ull;\n"
        "        if (ea == 0x7FFull && eb == 0x7FFull && sa != sb)\n"
        "            return 0x7FF8000000000000ull;\n"
        "        return (ea == 0x7FFull) ? a : b;\n"
        "    }\n"
        "    ulong ma = (ea != 0ull ? (0x10000000000000ull | fa) : fa) << 3;\n"
        "    ulong mb = (eb != 0ull ? (0x10000000000000ull | fb) : fb) << 3;\n"
        "    ulong eae = ea != 0ull ? ea : 1ull;\n"
        "    ulong ebe = eb != 0ull ? eb : 1ull;\n"
        "    if (eae < ebe || (eae == ebe && ma < mb)) {\n"
        "        ulong ts = sa; sa = sb; sb = ts;\n"
        "        ulong te = eae; eae = ebe; ebe = te;\n"
        "        ulong tm = ma; ma = mb; mb = tm;\n"
        "    }\n"
        "    ulong diff = eae - ebe;\n"
        "    if (diff > 0ull) {\n"
        "        if (diff >= 57ull) mb = (mb != 0ull) ? 1ull : 0ull;\n"
        "        else {\n"
        "            ulong st = ((mb & ((1ull << diff) - 1ull)) != 0ull) ? 1ull : 0ull;\n"
        "            mb = (mb >> diff) | st;\n"
        "        }\n"
        "    }\n"
        "    ulong m, er = eae;\n"
        "    if (sa == sb) {\n"
        "        m = ma + mb;\n"
        "        if ((m & (1ull << 56)) != 0ull) {\n"
        "            ulong st = m & 1ull;\n"
        "            m = (m >> 1) | st;\n"
        "            er++;\n"
        "        }\n"
        "    } else {\n"
        "        m = ma - mb;\n"
        "        if (m == 0ull) return 0ull;\n"
        "        ulong lz = clz(m);\n"
        "        ulong sh = (lz > 8ull) ? (lz - 8ull) : 0ull;\n"
        "        if (sh > 0ull) {\n"
        "            if (er > sh) { m <<= sh; er -= sh; }\n"
        "            else { m <<= (er - 1ull); er = 0ull; }\n"
        "        }\n"
        "    }\n"
        "    ulong grs = m & 7ull;\n"
        "    ulong inc = (grs > 4ull || (grs == 4ull && ((m >> 3) & 1ull) != 0ull)) ? 1ull : 0ull;\n"
        "    m = (m >> 3) + inc;\n"
        "    if ((m & (1ull << 53)) != 0ull) { m >>= 1; er++; }\n"
        "    if (er == 0ull && (m & (1ull << 52)) != 0ull) er = 1ull;\n"
        "    if (er >= 0x7FFull) return (sa << 63) | (0x7FFull << 52);\n"
        "    return (sa << 63) | (er << 52) | (m & 0xFFFFFFFFFFFFFull);\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 2A. Dense GROUP BY (G <= 1024 & G <= 4096): Single-Pass In-TG\n"
        "//     2-Barrier Packed-16b Scan + Native FP32 TwoSum (Zero Atomics!)\n"
        "// -------------------------------------------------------------------\n"
        "static inline float2 two_sum_f(float2 s, float x) {\n"
        "    float t = s.x + x;\n"
        "    float v = t - s.x;\n"
        "    float e = (s.x - (t - v)) + (x - v);\n"
        "    float lo = s.y + e;\n"
        "    float hi = t + lo;\n"
        "    return float2(hi, isfinite(hi) ? ((t - hi) + lo) : 0.0f);\n"
        "}\n"
        "\n"
        "static inline float2 two_sum_merge_f(float2 a, float2 b) {\n"
        "    float t = a.x + b.x;\n"
        "    float v = t - a.x;\n"
        "    float e = (a.x - (t - v)) + (b.x - v);\n"
        "    float lo = a.y + b.y + e;\n"
        "    float hi = t + lo;\n"
        "    return float2(hi, isfinite(hi) ? ((t - hi) + lo) : 0.0f);\n"
        "}\n"
        "\n"
        "static inline ulong pack_f2(float2 f) {\n"
        "    return ulong(as_type<uint>(f.x)) | (ulong(as_type<uint>(f.y)) << 32);\n"
        "}\n"
        "\n"
        "static inline float2 unpack_f2(ulong u) {\n"
        "    return float2(as_type<float>(uint(u)), as_type<float>(uint(u >> 32)));\n"
        "}\n"
        "\n"
        "static inline void merge_slot_acc(\n"
        "    uint val_dtype, uint add_c, ulong add_s, uint add_mn, uint add_mx,\n"
        "    thread uint &rc, thread ulong &rs, thread uint &rmn, thread uint &rmx)\n"
        "{\n"
        "    if (add_c == 0u) return;\n"
        "    rc += add_c;\n"
        "    if (val_dtype == 0u) {\n"
        "        rs = pack_f2(two_sum_merge_f(unpack_f2(rs), unpack_f2(add_s)));\n"
        "        rmn = as_type<uint>(fmin(as_type<float>(rmn), as_type<float>(add_mn)));\n"
        "        rmx = as_type<uint>(fmax(as_type<float>(rmx), as_type<float>(add_mx)));\n"
        "    } else {\n"
        "        rs = ulong(long(rs) + long(add_s));\n"
        "        rmn = as_type<uint>(min(as_type<int>(rmn), as_type<int>(add_mn)));\n"
        "        rmx = as_type<uint>(max(as_type<int>(rmx), as_type<int>(add_mx)));\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void reduce_small_bucket(\n"
        "    uint dt, uint c, uint b, threadgroup const uint *tg_vs,\n"
        "    thread uint &rc, thread ulong &rs, thread uint &rmn, thread uint &rmx)\n"
        "{\n"
        "    rc += c;\n"
        "    if (dt == 0u) {\n"
        "        float2 s = unpack_f2(rs);\n"
        "        float fmn = as_type<float>(rmn), fmx = as_type<float>(rmx);\n"
        "        for (uint j = 0u; j < c; j++) {\n"
        "            float vf = as_type<float>(tg_vs[b + j]);\n"
        "            s = two_sum_f(s, vf);\n"
        "            if (!isnan(vf)) { fmn = fmin(fmn, vf); fmx = fmax(fmx, vf); }\n"
        "        }\n"
        "        rs = pack_f2(s);\n"
        "        rmn = as_type<uint>(fmn); rmx = as_type<uint>(fmx);\n"
        "    } else {\n"
        "        long si = long(rs);\n"
        "        int imn = as_type<int>(rmn), imx = as_type<int>(rmx);\n"
        "        for (uint j = 0u; j < c; j++) {\n"
        "            int vi = as_type<int>(tg_vs[b + j]);\n"
        "            si += long(vi);\n"
        "            imn = min(imn, vi); imx = max(imx, vi);\n"
        "        }\n"
        "        rs = ulong(si);\n"
        "        rmn = as_type<uint>(imn); rmx = as_type<uint>(imx);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Path A0: G <= 256, 256 threads/TG, 1 group/thread (4x reduction\n"
        "// parallelism, 5 acc regs, 9.5 KiB TG RAM -> 3 TGs/core!), 2048-row tiles.\n"
        "kernel void olap_group_dense_acc_tg256(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *keys [[buffer(1)]],\n"
        "    device const uint *val [[buffer(2)]],\n"
        "    device uint *rep_cnt [[buffer(3)]],\n"
        "    device ulong *rep_sum [[buffer(4)]],\n"
        "    device uint *rep_min [[buffer(5)]],\n"
        "    device uint *rep_max [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint G = p.num_groups;\n"
        "    uint dt = p.val_dtype;\n"
        "    uint min_init = (dt == 0u) ? as_type<uint>(INFINITY) : uint(INT_MAX);\n"
        "    uint max_init = (dt == 0u) ? as_type<uint>(-INFINITY) : uint(INT_MIN);\n"
        "    uint rc = 0u;\n"
        "    ulong rs = 0ull;\n"
        "    uint rmn = min_init;\n"
        "    uint rmx = max_init;\n"
        "\n"
        "    threadgroup atomic_uint tg_cnt[256];\n"
        "    threadgroup uint tg_vs[2048];\n"
        "    threadgroup uint heavy_g[16];\n"
        "    threadgroup uint heavy_c[16];\n"
        "    threadgroup atomic_uint heavy_n;\n"
        "    threadgroup uint st[8];\n"
        "    threadgroup ulong sg_sum[8];\n"
        "    threadgroup uint sg_min[8];\n"
        "    threadgroup uint sg_max[8];\n"
        "\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint tile_stride = p.num_tgs * 2048u;\n"
        "    for (uint tbase = p.r_start + tgid * 2048u; tbase < p.r_end; tbase += tile_stride) {\n"
        "        atomic_store_explicit(&tg_cnt[lid], 0u, memory_order_relaxed);\n"
        "        if (lid == 0u) atomic_store_explicit(&heavy_n, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint rk[8], rv[8];\n"
        "        ushort rpos[8];\n"
        "        for (uint w = 0u; w < 8u; w++) {\n"
        "            uint idx = tbase + w * 256u + lid;\n"
        "            if (idx < p.r_end) {\n"
        "                uint k = keys[idx];\n"
        "                if (k < G) {\n"
        "                    rk[w] = k;\n"
        "                    rv[w] = val[idx];\n"
        "                    rpos[w] = ushort(atomic_fetch_add_explicit(&tg_cnt[k], 1u, memory_order_relaxed));\n"
        "                } else {\n"
        "                    rk[w] = EMPTY_KEY; rv[w] = 0u; rpos[w] = 0;\n"
        "                }\n"
        "            } else {\n"
        "                rk[w] = EMPTY_KEY; rv[w] = 0u; rpos[w] = 0;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint c = (lid < G) ? atomic_load_explicit(&tg_cnt[lid], memory_order_relaxed) : 0u;\n"
        "        if (c > 128u) {\n"
        "            uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed);\n"
        "            if (hi < 16u) { heavy_g[hi] = lid; heavy_c[hi] = c; }\n"
        "        }\n"
        "        uint pre = simd_prefix_exclusive_sum(c);\n"
        "        if (ln == 31u) st[sg] = pre + c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) st[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint base = st[sg] + pre;\n"
        "        atomic_store_explicit(&tg_cnt[lid], base, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint w = 0u; w < 8u; w++) {\n"
        "            if (rk[w] != EMPTY_KEY) {\n"
        "                uint off = atomic_load_explicit(&tg_cnt[rk[w]], memory_order_relaxed);\n"
        "                tg_vs[off + uint(rpos[w])] = rv[w];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (c > 0u && c <= 128u) {\n"
        "            reduce_small_bucket(dt, c, base, tg_vs, rc, rs, rmn, rmx);\n"
        "        }\n"
        "\n"
        "        uint hn = atomic_load_explicit(&heavy_n, memory_order_relaxed);\n"
        "        for (uint h = 0u; h < hn; h++) {\n"
        "            uint hg = heavy_g[h];\n"
        "            uint hc = heavy_c[h];\n"
        "            uint hb = atomic_load_explicit(&tg_cnt[hg], memory_order_relaxed);\n"
        "            if (dt == 0u) {\n"
        "                float2 ls = float2(0.0f, 0.0f);\n"
        "                float fmn = INFINITY, fmx = -INFINITY;\n"
        "                for (uint j = lid; j < hc; j += 256u) {\n"
        "                    float vf = as_type<float>(tg_vs[hb + j]);\n"
        "                    ls = two_sum_f(ls, vf);\n"
        "                    if (!isnan(vf)) { fmn = fmin(fmn, vf); fmx = fmax(fmx, vf); }\n"
        "                }\n"
        "                for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                    float2 os = float2(simd_shuffle_xor(ls.x, d), simd_shuffle_xor(ls.y, d));\n"
        "                    ls = two_sum_merge_f(ls, os);\n"
        "                    fmn = fmin(fmn, simd_shuffle_xor(fmn, d));\n"
        "                    fmx = fmax(fmx, simd_shuffle_xor(fmx, d));\n"
        "                }\n"
        "                if (ln == 0u) {\n"
        "                    sg_sum[sg] = pack_f2(ls);\n"
        "                    sg_min[sg] = as_type<uint>(fmn);\n"
        "                    sg_max[sg] = as_type<uint>(fmx);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid == 0u) {\n"
        "                    float2 ts = unpack_f2(sg_sum[0]);\n"
        "                    float tmn = as_type<float>(sg_min[0]);\n"
        "                    float tmx = as_type<float>(sg_max[0]);\n"
        "                    for (uint s = 1u; s < 8u; s++) {\n"
        "                        ts = two_sum_merge_f(ts, unpack_f2(sg_sum[s]));\n"
        "                        tmn = fmin(tmn, as_type<float>(sg_min[s]));\n"
        "                        tmx = fmax(tmx, as_type<float>(sg_max[s]));\n"
        "                    }\n"
        "                    sg_sum[0] = pack_f2(ts);\n"
        "                    sg_min[0] = as_type<uint>(tmn);\n"
        "                    sg_max[0] = as_type<uint>(tmx);\n"
        "                }\n"
        "            } else {\n"
        "                long ls = 0l;\n"
        "                int imn = INT_MAX, imx = INT_MIN;\n"
        "                for (uint j = lid; j < hc; j += 256u) {\n"
        "                    int vi = as_type<int>(tg_vs[hb + j]);\n"
        "                    ls += long(vi);\n"
        "                    imn = min(imn, vi); imx = max(imx, vi);\n"
        "                }\n"
        "                for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                    ulong os = ulong(simd_shuffle_xor(uint(ulong(ls)), d)) |\n"
        "                               (ulong(simd_shuffle_xor(uint(ulong(ls) >> 32), d)) << 32);\n"
        "                    ls += long(os);\n"
        "                    imn = min(imn, simd_shuffle_xor(imn, d));\n"
        "                    imx = max(imx, simd_shuffle_xor(imx, d));\n"
        "                }\n"
        "                if (ln == 0u) {\n"
        "                    sg_sum[sg] = ulong(ls);\n"
        "                    sg_min[sg] = as_type<uint>(imn);\n"
        "                    sg_max[sg] = as_type<uint>(imx);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid == 0u) {\n"
        "                    long ts = long(sg_sum[0]);\n"
        "                    int tmn = as_type<int>(sg_min[0]);\n"
        "                    int tmx = as_type<int>(sg_max[0]);\n"
        "                    for (uint s = 1u; s < 8u; s++) {\n"
        "                        ts += long(sg_sum[s]);\n"
        "                        tmn = min(tmn, as_type<int>(sg_min[s]));\n"
        "                        tmx = max(tmx, as_type<int>(sg_max[s]));\n"
        "                    }\n"
        "                    sg_sum[0] = ulong(ts);\n"
        "                    sg_min[0] = as_type<uint>(tmn);\n"
        "                    sg_max[0] = as_type<uint>(tmx);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == hg) {\n"
        "                merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc, rs, rmn, rmx);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    if (lid < G) {\n"
        "        ulong o = ulong(tgid) * ulong(G) + lid;\n"
        "        rep_cnt[o] = rc; rep_sum[o] = rs; rep_min[o] = rmn; rep_max[o] = rmx;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Path A1: 256 < G <= 1024, 256 threads/TG, 3072-row tiles, 14.3 KiB TG RAM.\n"
        "kernel void olap_group_dense_acc_tg(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *keys [[buffer(1)]],\n"
        "    device const uint *val [[buffer(2)]],\n"
        "    device uint *rep_cnt [[buffer(3)]],\n"
        "    device ulong *rep_sum [[buffer(4)]],\n"
        "    device uint *rep_min [[buffer(5)]],\n"
        "    device uint *rep_max [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint G = p.num_groups;\n"
        "    uint pairs = (G + 1u) >> 1;\n"
        "    uint dt = p.val_dtype;\n"
        "    uint min_init = (dt == 0u) ? as_type<uint>(INFINITY) : uint(INT_MAX);\n"
        "    uint max_init = (dt == 0u) ? as_type<uint>(-INFINITY) : uint(INT_MIN);\n"
        "    uint rc0 = 0u, rc1 = 0u, rc2 = 0u, rc3 = 0u;\n"
        "    ulong rs0 = 0ull, rs1 = 0ull, rs2 = 0ull, rs3 = 0ull;\n"
        "    uint rmn0 = min_init, rmn1 = min_init, rmn2 = min_init, rmn3 = min_init;\n"
        "    uint rmx0 = max_init, rmx1 = max_init, rmx2 = max_init, rmx3 = max_init;\n"
        "\n"
        "    threadgroup atomic_uint tg_cnt[512];\n"
        "    threadgroup uint tg_vs[3072];\n"
        "    threadgroup uint heavy_g[16];\n"
        "    threadgroup uint heavy_c[16];\n"
        "    threadgroup atomic_uint heavy_n;\n"
        "    threadgroup uint st[8];\n"
        "    threadgroup ulong sg_sum[8];\n"
        "    threadgroup uint sg_min[8];\n"
        "    threadgroup uint sg_max[8];\n"
        "\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint g0 = lid * 4u;\n"
        "    uint tile_stride = p.num_tgs * 3072u;\n"
        "    for (uint tbase = p.r_start + tgid * 3072u; tbase < p.r_end; tbase += tile_stride) {\n"
        "        for (uint q = lid; q < pairs; q += 256u) {\n"
        "            atomic_store_explicit(&tg_cnt[q], 0u, memory_order_relaxed);\n"
        "        }\n"
        "        if (lid == 0u) atomic_store_explicit(&heavy_n, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint rk[12], rv[12];\n"
        "        ushort rpos[12];\n"
        "        for (uint w = 0u; w < 12u; w++) {\n"
        "            uint idx = tbase + w * 256u + lid;\n"
        "            if (idx < p.r_end) {\n"
        "                uint k = keys[idx];\n"
        "                if (k < G) {\n"
        "                    rk[w] = k;\n"
        "                    rv[w] = val[idx];\n"
        "                    uint sh = (k & 1u) << 4;\n"
        "                    uint old = atomic_fetch_add_explicit(&tg_cnt[k >> 1], 1u << sh, memory_order_relaxed);\n"
        "                    rpos[w] = ushort((old >> sh) & 0xFFFFu);\n"
        "                } else {\n"
        "                    rk[w] = EMPTY_KEY; rv[w] = 0u; rpos[w] = 0;\n"
        "                }\n"
        "            } else {\n"
        "                rk[w] = EMPTY_KEY; rv[w] = 0u; rpos[w] = 0;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint p0 = (g0 < G) ? atomic_load_explicit(&tg_cnt[lid * 2u], memory_order_relaxed) : 0u;\n"
        "        uint p1 = (g0 + 2u < G) ? atomic_load_explicit(&tg_cnt[lid * 2u + 1u], memory_order_relaxed) : 0u;\n"
        "        uint c0 = (g0 < G) ? (p0 & 0xFFFFu) : 0u;\n"
        "        uint c1 = (g0 + 1u < G) ? (p0 >> 16) : 0u;\n"
        "        uint c2 = (g0 + 2u < G) ? (p1 & 0xFFFFu) : 0u;\n"
        "        uint c3 = (g0 + 3u < G) ? (p1 >> 16) : 0u;\n"
        "        if (c0 > 256u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 16u) { heavy_g[hi] = g0; heavy_c[hi] = c0; } }\n"
        "        if (c1 > 256u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 16u) { heavy_g[hi] = g0 + 1u; heavy_c[hi] = c1; } }\n"
        "        if (c2 > 256u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 16u) { heavy_g[hi] = g0 + 2u; heavy_c[hi] = c2; } }\n"
        "        if (c3 > 256u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 16u) { heavy_g[hi] = g0 + 3u; heavy_c[hi] = c3; } }\n"
        "        uint tot = c0 + c1 + c2 + c3;\n"
        "        uint pre = simd_prefix_exclusive_sum(tot);\n"
        "        if (ln == 31u) st[sg] = pre + tot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) st[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint base = st[sg] + pre;\n"
        "        if (g0 < G) atomic_store_explicit(&tg_cnt[lid * 2u], (base & 0xFFFFu) | (((base + c0) & 0xFFFFu) << 16), memory_order_relaxed);\n"
        "        if (g0 + 2u < G) atomic_store_explicit(&tg_cnt[lid * 2u + 1u], ((base + c0 + c1) & 0xFFFFu) | (((base + c0 + c1 + c2) & 0xFFFFu) << 16), memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint w = 0u; w < 12u; w++) {\n"
        "            if (rk[w] != EMPTY_KEY) {\n"
        "                uint k = rk[w];\n"
        "                uint sh = (k & 1u) << 4;\n"
        "                uint off = (atomic_load_explicit(&tg_cnt[k >> 1], memory_order_relaxed) >> sh) & 0xFFFFu;\n"
        "                tg_vs[off + uint(rpos[w])] = rv[w];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (c0 > 0u && c0 <= 256u) reduce_small_bucket(dt, c0, base, tg_vs, rc0, rs0, rmn0, rmx0);\n"
        "        if (c1 > 0u && c1 <= 256u) reduce_small_bucket(dt, c1, base + c0, tg_vs, rc1, rs1, rmn1, rmx1);\n"
        "        if (c2 > 0u && c2 <= 256u) reduce_small_bucket(dt, c2, base + c0 + c1, tg_vs, rc2, rs2, rmn2, rmx2);\n"
        "        if (c3 > 0u && c3 <= 256u) reduce_small_bucket(dt, c3, base + c0 + c1 + c2, tg_vs, rc3, rs3, rmn3, rmx3);\n"
        "\n"
        "        uint hn = atomic_load_explicit(&heavy_n, memory_order_relaxed);\n"
        "        for (uint h = 0u; h < hn; h++) {\n"
        "            uint hg = heavy_g[h];\n"
        "            uint hc = heavy_c[h];\n"
        "            uint hp = atomic_load_explicit(&tg_cnt[hg >> 1], memory_order_relaxed);\n"
        "            uint hb = ((hg & 1u) != 0u) ? (hp >> 16) : (hp & 0xFFFFu);\n"
        "            if (dt == 0u) {\n"
        "                float2 ls = float2(0.0f, 0.0f);\n"
        "                float fmn = INFINITY, fmx = -INFINITY;\n"
        "                for (uint j = lid; j < hc; j += 256u) {\n"
        "                    float vf = as_type<float>(tg_vs[hb + j]);\n"
        "                    ls = two_sum_f(ls, vf);\n"
        "                    if (!isnan(vf)) { fmn = fmin(fmn, vf); fmx = fmax(fmx, vf); }\n"
        "                }\n"
        "                for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                    float2 os = float2(simd_shuffle_xor(ls.x, d), simd_shuffle_xor(ls.y, d));\n"
        "                    ls = two_sum_merge_f(ls, os);\n"
        "                    fmn = fmin(fmn, simd_shuffle_xor(fmn, d));\n"
        "                    fmx = fmax(fmx, simd_shuffle_xor(fmx, d));\n"
        "                }\n"
        "                if (ln == 0u) {\n"
        "                    sg_sum[sg] = pack_f2(ls);\n"
        "                    sg_min[sg] = as_type<uint>(fmn);\n"
        "                    sg_max[sg] = as_type<uint>(fmx);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid == 0u) {\n"
        "                    float2 ts = unpack_f2(sg_sum[0]);\n"
        "                    float tmn = as_type<float>(sg_min[0]);\n"
        "                    float tmx = as_type<float>(sg_max[0]);\n"
        "                    for (uint s = 1u; s < 8u; s++) {\n"
        "                        ts = two_sum_merge_f(ts, unpack_f2(sg_sum[s]));\n"
        "                        tmn = fmin(tmn, as_type<float>(sg_min[s]));\n"
        "                        tmx = fmax(tmx, as_type<float>(sg_max[s]));\n"
        "                    }\n"
        "                    sg_sum[0] = pack_f2(ts);\n"
        "                    sg_min[0] = as_type<uint>(tmn);\n"
        "                    sg_max[0] = as_type<uint>(tmx);\n"
        "                }\n"
        "            } else {\n"
        "                long ls = 0l;\n"
        "                int imn = INT_MAX, imx = INT_MIN;\n"
        "                for (uint j = lid; j < hc; j += 256u) {\n"
        "                    int vi = as_type<int>(tg_vs[hb + j]);\n"
        "                    ls += long(vi);\n"
        "                    imn = min(imn, vi); imx = max(imx, vi);\n"
        "                }\n"
        "                for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                    ulong os = ulong(simd_shuffle_xor(uint(ulong(ls)), d)) |\n"
        "                               (ulong(simd_shuffle_xor(uint(ulong(ls) >> 32), d)) << 32);\n"
        "                    ls += long(os);\n"
        "                    imn = min(imn, simd_shuffle_xor(imn, d));\n"
        "                    imx = max(imx, simd_shuffle_xor(imx, d));\n"
        "                }\n"
        "                if (ln == 0u) {\n"
        "                    sg_sum[sg] = ulong(ls);\n"
        "                    sg_min[sg] = as_type<uint>(imn);\n"
        "                    sg_max[sg] = as_type<uint>(imx);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid == 0u) {\n"
        "                    long ts = long(sg_sum[0]);\n"
        "                    int tmn = as_type<int>(sg_min[0]);\n"
        "                    int tmx = as_type<int>(sg_max[0]);\n"
        "                    for (uint s = 1u; s < 8u; s++) {\n"
        "                        ts += long(sg_sum[s]);\n"
        "                        tmn = min(tmn, as_type<int>(sg_min[s]));\n"
        "                        tmx = max(tmx, as_type<int>(sg_max[s]));\n"
        "                    }\n"
        "                    sg_sum[0] = ulong(ts);\n"
        "                    sg_min[0] = as_type<uint>(tmn);\n"
        "                    sg_max[0] = as_type<uint>(tmx);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == (hg >> 2)) {\n"
        "                uint hq = hg & 3u;\n"
        "                if (hq == 0u) merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc0, rs0, rmn0, rmx0);\n"
        "                else if (hq == 1u) merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc1, rs1, rmn1, rmx1);\n"
        "                else if (hq == 2u) merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc2, rs2, rmn2, rmx2);\n"
        "                else merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc3, rs3, rmn3, rmx3);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    ulong rbase = ulong(tgid) * ulong(G);\n"
        "    if (g0 < G) { ulong o = rbase + g0; rep_cnt[o] = rc0; rep_sum[o] = rs0; rep_min[o] = rmn0; rep_max[o] = rmx0; }\n"
        "    if (g0 + 1u < G) { ulong o = rbase + g0 + 1u; rep_cnt[o] = rc1; rep_sum[o] = rs1; rep_min[o] = rmn1; rep_max[o] = rmx1; }\n"
        "    if (g0 + 2u < G) { ulong o = rbase + g0 + 2u; rep_cnt[o] = rc2; rep_sum[o] = rs2; rep_min[o] = rmn2; rep_max[o] = rmx2; }\n"
        "    if (g0 + 3u < G) { ulong o = rbase + g0 + 3u; rep_cnt[o] = rc3; rep_sum[o] = rs3; rep_min[o] = rmn3; rep_max[o] = rmx3; }\n"
        "}\n"
        "\n"
        "// Path A2: 1024 < G <= 4096, 1024 threads/TG, 5120-row tiles, 29.5 KiB TG RAM!\n"
        "// Single-pass zero-partitioning streaming over 33M-67M rows (2.5x fewer tiles)!\n"
        "kernel void olap_group_dense_acc_tg4k(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *keys [[buffer(1)]],\n"
        "    device const uint *val [[buffer(2)]],\n"
        "    device uint *rep_cnt [[buffer(3)]],\n"
        "    device ulong *rep_sum [[buffer(4)]],\n"
        "    device uint *rep_min [[buffer(5)]],\n"
        "    device uint *rep_max [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint G = p.num_groups;\n"
        "    uint pairs = (G + 1u) >> 1;\n"
        "    uint dt = p.val_dtype;\n"
        "    uint min_init = (dt == 0u) ? as_type<uint>(INFINITY) : uint(INT_MAX);\n"
        "    uint max_init = (dt == 0u) ? as_type<uint>(-INFINITY) : uint(INT_MIN);\n"
        "    uint rc0 = 0u, rc1 = 0u, rc2 = 0u, rc3 = 0u;\n"
        "    ulong rs0 = 0ull, rs1 = 0ull, rs2 = 0ull, rs3 = 0ull;\n"
        "    uint rmn0 = min_init, rmn1 = min_init, rmn2 = min_init, rmn3 = min_init;\n"
        "    uint rmx0 = max_init, rmx1 = max_init, rmx2 = max_init, rmx3 = max_init;\n"
        "\n"
        "    threadgroup atomic_uint tg_cnt[2048];\n"
        "    threadgroup uint tg_vs[5120];\n"
        "    threadgroup uint heavy_g[24];\n"
        "    threadgroup uint heavy_c[24];\n"
        "    threadgroup atomic_uint heavy_n;\n"
        "    threadgroup uint st[32];\n"
        "    threadgroup ulong sg_sum[32];\n"
        "    threadgroup uint sg_min[32];\n"
        "    threadgroup uint sg_max[32];\n"
        "\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint g0 = lid * 4u;\n"
        "    uint tile_stride = p.num_tgs * 5120u;\n"
        "    for (uint tbase = p.r_start + tgid * 5120u; tbase < p.r_end; tbase += tile_stride) {\n"
        "        for (uint q = lid; q < pairs; q += 1024u) {\n"
        "            atomic_store_explicit(&tg_cnt[q], 0u, memory_order_relaxed);\n"
        "        }\n"
        "        if (lid == 0u) atomic_store_explicit(&heavy_n, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint rk[5], rv[5];\n"
        "        ushort rpos[5];\n"
        "        for (uint w = 0u; w < 5u; w++) {\n"
        "            uint idx = tbase + w * 1024u + lid;\n"
        "            if (idx < p.r_end) {\n"
        "                uint k = keys[idx];\n"
        "                if (k < G) {\n"
        "                    rk[w] = k;\n"
        "                    rv[w] = val[idx];\n"
        "                    uint sh = (k & 1u) << 4;\n"
        "                    uint old = atomic_fetch_add_explicit(&tg_cnt[k >> 1], 1u << sh, memory_order_relaxed);\n"
        "                    rpos[w] = ushort((old >> sh) & 0xFFFFu);\n"
        "                } else {\n"
        "                    rk[w] = EMPTY_KEY; rv[w] = 0u; rpos[w] = 0;\n"
        "                }\n"
        "            } else {\n"
        "                rk[w] = EMPTY_KEY; rv[w] = 0u; rpos[w] = 0;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint p0 = (g0 < G) ? atomic_load_explicit(&tg_cnt[lid * 2u], memory_order_relaxed) : 0u;\n"
        "        uint p1 = (g0 + 2u < G) ? atomic_load_explicit(&tg_cnt[lid * 2u + 1u], memory_order_relaxed) : 0u;\n"
        "        uint c0 = (g0 < G) ? (p0 & 0xFFFFu) : 0u;\n"
        "        uint c1 = (g0 + 1u < G) ? (p0 >> 16) : 0u;\n"
        "        uint c2 = (g0 + 2u < G) ? (p1 & 0xFFFFu) : 0u;\n"
        "        uint c3 = (g0 + 3u < G) ? (p1 >> 16) : 0u;\n"
        "        if (c0 > 256u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 24u) { heavy_g[hi] = g0; heavy_c[hi] = c0; } }\n"
        "        if (c1 > 256u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 24u) { heavy_g[hi] = g0 + 1u; heavy_c[hi] = c1; } }\n"
        "        if (c2 > 256u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 24u) { heavy_g[hi] = g0 + 2u; heavy_c[hi] = c2; } }\n"
        "        if (c3 > 256u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 24u) { heavy_g[hi] = g0 + 3u; heavy_c[hi] = c3; } }\n"
        "        uint tot = c0 + c1 + c2 + c3;\n"
        "        uint pre = simd_prefix_exclusive_sum(tot);\n"
        "        if (ln == 31u) st[sg] = pre + tot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = st[ln];\n"
        "            st[ln] = simd_prefix_exclusive_sum(x);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint base = st[sg] + pre;\n"
        "        if (g0 < G) atomic_store_explicit(&tg_cnt[lid * 2u], (base & 0xFFFFu) | (((base + c0) & 0xFFFFu) << 16), memory_order_relaxed);\n"
        "        if (g0 + 2u < G) atomic_store_explicit(&tg_cnt[lid * 2u + 1u], ((base + c0 + c1) & 0xFFFFu) | (((base + c0 + c1 + c2) & 0xFFFFu) << 16), memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint w = 0u; w < 5u; w++) {\n"
        "            if (rk[w] != EMPTY_KEY) {\n"
        "                uint k = rk[w];\n"
        "                uint sh = (k & 1u) << 4;\n"
        "                uint off = (atomic_load_explicit(&tg_cnt[k >> 1], memory_order_relaxed) >> sh) & 0xFFFFu;\n"
        "                tg_vs[off + uint(rpos[w])] = rv[w];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (c0 > 0u && c0 <= 256u) reduce_small_bucket(dt, c0, base, tg_vs, rc0, rs0, rmn0, rmx0);\n"
        "        if (c1 > 0u && c1 <= 256u) reduce_small_bucket(dt, c1, base + c0, tg_vs, rc1, rs1, rmn1, rmx1);\n"
        "        if (c2 > 0u && c2 <= 256u) reduce_small_bucket(dt, c2, base + c0 + c1, tg_vs, rc2, rs2, rmn2, rmx2);\n"
        "        if (c3 > 0u && c3 <= 256u) reduce_small_bucket(dt, c3, base + c0 + c1 + c2, tg_vs, rc3, rs3, rmn3, rmx3);\n"
        "\n"
        "        uint hn = atomic_load_explicit(&heavy_n, memory_order_relaxed);\n"
        "        for (uint h = 0u; h < hn; h++) {\n"
        "            uint hg = heavy_g[h];\n"
        "            uint hc = heavy_c[h];\n"
        "            uint hp = atomic_load_explicit(&tg_cnt[hg >> 1], memory_order_relaxed);\n"
        "            uint hb = ((hg & 1u) != 0u) ? (hp >> 16) : (hp & 0xFFFFu);\n"
        "            if (dt == 0u) {\n"
        "                float2 ls = float2(0.0f, 0.0f);\n"
        "                float fmn = INFINITY, fmx = -INFINITY;\n"
        "                for (uint j = lid; j < hc; j += 1024u) {\n"
        "                    float vf = as_type<float>(tg_vs[hb + j]);\n"
        "                    ls = two_sum_f(ls, vf);\n"
        "                    if (!isnan(vf)) { fmn = fmin(fmn, vf); fmx = fmax(fmx, vf); }\n"
        "                }\n"
        "                for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                    float2 os = float2(simd_shuffle_xor(ls.x, d), simd_shuffle_xor(ls.y, d));\n"
        "                    ls = two_sum_merge_f(ls, os);\n"
        "                    fmn = fmin(fmn, simd_shuffle_xor(fmn, d));\n"
        "                    fmx = fmax(fmx, simd_shuffle_xor(fmx, d));\n"
        "                }\n"
        "                if (ln == 0u) {\n"
        "                    sg_sum[sg] = pack_f2(ls);\n"
        "                    sg_min[sg] = as_type<uint>(fmn);\n"
        "                    sg_max[sg] = as_type<uint>(fmx);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (sg == 0u) {\n"
        "                    float2 ts = unpack_f2(sg_sum[ln]);\n"
        "                    float tmn = as_type<float>(sg_min[ln]);\n"
        "                    float tmx = as_type<float>(sg_max[ln]);\n"
        "                    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                        float2 os = float2(simd_shuffle_xor(ts.x, d), simd_shuffle_xor(ts.y, d));\n"
        "                        ts = two_sum_merge_f(ts, os);\n"
        "                        tmn = fmin(tmn, simd_shuffle_xor(tmn, d));\n"
        "                        tmx = fmax(tmx, simd_shuffle_xor(tmx, d));\n"
        "                    }\n"
        "                    if (ln == 0u) {\n"
        "                        sg_sum[0] = pack_f2(ts);\n"
        "                        sg_min[0] = as_type<uint>(tmn);\n"
        "                        sg_max[0] = as_type<uint>(tmx);\n"
        "                    }\n"
        "                }\n"
        "            } else {\n"
        "                long ls = 0l;\n"
        "                int imn = INT_MAX, imx = INT_MIN;\n"
        "                for (uint j = lid; j < hc; j += 1024u) {\n"
        "                    int vi = as_type<int>(tg_vs[hb + j]);\n"
        "                    ls += long(vi);\n"
        "                    imn = min(imn, vi); imx = max(imx, vi);\n"
        "                }\n"
        "                for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                    ulong os = ulong(simd_shuffle_xor(uint(ulong(ls)), d)) |\n"
        "                               (ulong(simd_shuffle_xor(uint(ulong(ls) >> 32), d)) << 32);\n"
        "                    ls += long(os);\n"
        "                    imn = min(imn, simd_shuffle_xor(imn, d));\n"
        "                    imx = max(imx, simd_shuffle_xor(imx, d));\n"
        "                }\n"
        "                if (ln == 0u) {\n"
        "                    sg_sum[sg] = ulong(ls);\n"
        "                    sg_min[sg] = as_type<uint>(imn);\n"
        "                    sg_max[sg] = as_type<uint>(imx);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (sg == 0u) {\n"
        "                    long ts = long(sg_sum[ln]);\n"
        "                    int tmn = as_type<int>(sg_min[ln]);\n"
        "                    int tmx = as_type<int>(sg_max[ln]);\n"
        "                    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                        ulong os = ulong(simd_shuffle_xor(uint(ulong(ts)), d)) |\n"
        "                                   (ulong(simd_shuffle_xor(uint(ulong(ts) >> 32), d)) << 32);\n"
        "                        ts += long(os);\n"
        "                        tmn = min(tmn, simd_shuffle_xor(tmn, d));\n"
        "                        tmx = max(tmx, simd_shuffle_xor(tmx, d));\n"
        "                    }\n"
        "                    if (ln == 0u) {\n"
        "                        sg_sum[0] = ulong(ts);\n"
        "                        sg_min[0] = as_type<uint>(tmn);\n"
        "                        sg_max[0] = as_type<uint>(tmx);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == (hg >> 2)) {\n"
        "                uint hq = hg & 3u;\n"
        "                if (hq == 0u) merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc0, rs0, rmn0, rmx0);\n"
        "                else if (hq == 1u) merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc1, rs1, rmn1, rmx1);\n"
        "                else if (hq == 2u) merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc2, rs2, rmn2, rmx2);\n"
        "                else merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc3, rs3, rmn3, rmx3);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    ulong rbase = ulong(tgid) * ulong(G);\n"
        "    if (g0 < G) { ulong o = rbase + g0; rep_cnt[o] = rc0; rep_sum[o] = rs0; rep_min[o] = rmn0; rep_max[o] = rmx0; }\n"
        "    if (g0 + 1u < G) { ulong o = rbase + g0 + 1u; rep_cnt[o] = rc1; rep_sum[o] = rs1; rep_min[o] = rmn1; rep_max[o] = rmx1; }\n"
        "    if (g0 + 2u < G) { ulong o = rbase + g0 + 2u; rep_cnt[o] = rc2; rep_sum[o] = rs2; rep_min[o] = rmn2; rep_max[o] = rmx2; }\n"
        "    if (g0 + 3u < G) { ulong o = rbase + g0 + 3u; rep_cnt[o] = rc3; rep_sum[o] = rs3; rep_min[o] = rmn3; rep_max[o] = rmx3; }\n"
        "}\n"
        "\n"
        "kernel void olap_group_dense_merge(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *rep_cnt [[buffer(1)]],\n"
        "    device const ulong *rep_sum [[buffer(2)]],\n"
        "    device const uint *rep_min [[buffer(3)]],\n"
        "    device const uint *rep_max [[buffer(4)]],\n"
        "    device uint *out_keys [[buffer(5)]],\n"
        "    device ulong *out_count [[buffer(6)]],\n"
        "    device ulong *out_sum [[buffer(7)]],\n"
        "    device uint *out_min [[buffer(8)]],\n"
        "    device uint *out_max [[buffer(9)]],\n"
        "    device uint *n_groups_out [[buffer(10)]],\n"
        "    uint g [[thread_position_in_grid]])\n"
        "{\n"
        "    uint G = p.num_groups;\n"
        "    if (g == 0u && p.has_n_groups != 0u) n_groups_out[0] = G;\n"
        "    if (g >= G) return;\n"
        "    if (p.has_out_keys != 0u) out_keys[g] = g;\n"
        "    ulong tc = 0ull;\n"
        "    if (p.val_dtype == 0u) {\n"
        "        ulong sm = 0ull;\n"
        "        float mn = INFINITY, mx = -INFINITY;\n"
        "        for (uint r = 0u; r < p.replicas; r++) {\n"
        "            ulong idx = ulong(r) * ulong(G) + g;\n"
        "            uint c = rep_cnt[idx];\n"
        "            if (c != 0u) {\n"
        "                tc += ulong(c);\n"
        "                float2 f = unpack_f2(rep_sum[idx]);\n"
        "                ulong fs = f64_add_bits(f32_to_f64_bits(f.x), f32_to_f64_bits(f.y));\n"
        "                sm = f64_add_bits(sm, fs);\n"
        "                mn = fmin(mn, as_type<float>(rep_min[idx]));\n"
        "                mx = fmax(mx, as_type<float>(rep_max[idx]));\n"
        "            }\n"
        "        }\n"
        "        if (p.has_out_count != 0u) out_count[g] = tc;\n"
        "        if (p.has_out_sum != 0u) out_sum[g] = sm;\n"
        "        if (p.has_out_min != 0u) out_min[g] = as_type<uint>(mn);\n"
        "        if (p.has_out_max != 0u) out_max[g] = as_type<uint>(mx);\n"
        "    } else {\n"
        "        long sm = 0l;\n"
        "        int mn = INT_MAX, mx = INT_MIN;\n"
        "        for (uint r = 0u; r < p.replicas; r++) {\n"
        "            ulong idx = ulong(r) * ulong(G) + g;\n"
        "            uint c = rep_cnt[idx];\n"
        "            if (c != 0u) {\n"
        "                tc += ulong(c);\n"
        "                sm += long(rep_sum[idx]);\n"
        "                mn = min(mn, as_type<int>(rep_min[idx]));\n"
        "                mx = max(mx, as_type<int>(rep_max[idx]));\n"
        "            }\n"
        "        }\n"
        "        if (p.has_out_count != 0u) out_count[g] = tc;\n"
        "        if (p.has_out_sum != 0u) out_sum[g] = ulong(sm);\n"
        "        if (p.has_out_min != 0u) out_min[g] = as_type<uint>(mn);\n"
        "        if (p.has_out_max != 0u) out_max[g] = as_type<uint>(mx);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 2B. Dense GROUP BY (1024 < G <= 262144): 2-Stage Low-Bit Partitioned\n"
        "//     Zero Global Atomics on Accumulators + Skew-Spreading Sub-TGs!\n"
        "// -------------------------------------------------------------------\n"
        "kernel void olap_gd_p_hist(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *keys [[buffer(1)]],\n"
        "    device uint *th [[buffer(2)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup atomic_uint h[256];\n"
        "    atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint pmask = p.p_count - 1u;\n"
        "    uint total_n = p.r_end - p.r_start;\n"
        "    uint base = tgid * 4096u;\n"
        "    uint end = min(base + 4096u, total_n);\n"
        "    for (uint i = base + lid; i < end; i += 256u) {\n"
        "        uint k = keys[p.r_start + i];\n"
        "        if (k < p.num_groups) {\n"
        "            atomic_fetch_add_explicit(&h[k & pmask], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < p.p_count) {\n"
        "        th[tgid * p.p_count + lid] = atomic_load_explicit(&h[lid], memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void olap_gd_p_scan_chunks(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device uint *th [[buffer(1)]],\n"
        "    device uint *cs [[buffer(2)]],\n"
        "    uint ch [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    if (lid >= p.p_count) return;\n"
        "    uint t0 = ch * p.sort_tpc;\n"
        "    uint t1 = min(t0 + p.sort_tpc, p.sort_tiles);\n"
        "    uint run = 0u;\n"
        "    for (uint t = t0; t < t1; t++) {\n"
        "        uint idx = t * p.p_count + lid;\n"
        "        uint c = th[idx];\n"
        "        th[idx] = run;\n"
        "        run += c;\n"
        "    }\n"
        "    cs[ch * p.p_count + lid] = run;\n"
        "}\n"
        "\n"
        "kernel void olap_gd_p_scan_global(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device uint *cs [[buffer(1)]],\n"
        "    device uint *boff [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint sum = 0u;\n"
        "    if (lid < p.p_count) {\n"
        "        for (uint ch = 0u; ch < p.sort_chunks; ch++) {\n"
        "            uint idx = ch * p.p_count + lid;\n"
        "            uint c = cs[idx];\n"
        "            cs[idx] = sum;\n"
        "            sum += c;\n"
        "        }\n"
        "    }\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint pre = simd_prefix_exclusive_sum(sum);\n"
        "    threadgroup uint st[8];\n"
        "    if (ln == 31u) st[sg] = pre + sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "        uint xp = simd_prefix_exclusive_sum(x);\n"
        "        if (ln < 8u) st[ln] = xp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < p.p_count) boff[lid] = st[sg] + pre;\n"
        "    if (lid == p.p_count - 1u) boff[p.p_count] = st[sg] + pre + sum;\n"
        "}\n"
        "\n"
        "kernel void olap_gd_p_scatter(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *keys [[buffer(1)]],\n"
        "    device const uint *val [[buffer(2)]],\n"
        "    device const uint *th [[buffer(3)]],\n"
        "    device const uint *cs [[buffer(4)]],\n"
        "    device const uint *boff [[buffer(5)]],\n"
        "    device uint2 *part_kv [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint total_n = p.r_end - p.r_start;\n"
        "    uint base = tgid * 4096u;\n"
        "    if (base >= total_n) return;\n"
        "    uint end = min(base + 4096u, total_n);\n"
        "    uint ch = tgid / p.sort_tpc;\n"
        "    uint pmask = p.p_count - 1u;\n"
        "    threadgroup atomic_uint cur[256];\n"
        "    if (lid < p.p_count) {\n"
        "        uint o = boff[lid] + cs[ch * p.p_count + lid] + th[tgid * p.p_count + lid];\n"
        "        atomic_store_explicit(&cur[lid], o, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = base + lid; i < end; i += 256u) {\n"
        "        uint gidx = p.r_start + i;\n"
        "        uint k = keys[gidx];\n"
        "        if (k < p.num_groups) {\n"
        "            uint part = k & pmask;\n"
        "            uint pos = atomic_fetch_add_explicit(&cur[part], 1u, memory_order_relaxed);\n"
        "            part_kv[pos] = uint2(k >> p.p_bits, val[gidx]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void olap_gd_p_reduce(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint2 *part_kv [[buffer(1)]],\n"
        "    device const uint *boff [[buffer(2)]],\n"
        "    device uint *rep_cnt [[buffer(3)]],\n"
        "    device ulong *rep_sum [[buffer(4)]],\n"
        "    device uint *rep_min [[buffer(5)]],\n"
        "    device uint *rep_max [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint part = tgid / p.replicas;\n"
        "    uint sub = tgid % p.replicas;\n"
        "    uint p0 = boff[part];\n"
        "    uint p1 = boff[part + 1u];\n"
        "    uint plen = p1 - p0;\n"
        "    uint active_k = (plen <= 4096u) ? 1u : p.replicas;\n"
        "    if (sub >= active_k) return;\n"
        "\n"
        "    uint G = p.num_groups;\n"
        "    uint G_part = ((G - 1u - part) >> p.p_bits) + 1u;\n"
        "    uint pairs = (G_part + 1u) >> 1;\n"
        "    uint dt = p.val_dtype;\n"
        "    uint min_init = (dt == 0u) ? as_type<uint>(INFINITY) : uint(INT_MAX);\n"
        "    uint max_init = (dt == 0u) ? as_type<uint>(-INFINITY) : uint(INT_MIN);\n"
        "    uint rc0 = 0u, rc1 = 0u, rc2 = 0u, rc3 = 0u;\n"
        "    ulong rs0 = 0ull, rs1 = 0ull, rs2 = 0ull, rs3 = 0ull;\n"
        "    uint rmn0 = min_init, rmn1 = min_init, rmn2 = min_init, rmn3 = min_init;\n"
        "    uint rmx0 = max_init, rmx1 = max_init, rmx2 = max_init, rmx3 = max_init;\n"
        "\n"
        "    threadgroup atomic_uint tg_cnt[512];\n"
        "    threadgroup ushort tg_off[1024];\n"
        "    threadgroup uint tg_vs[2048];\n"
        "    threadgroup uint heavy_g[16];\n"
        "    threadgroup atomic_uint heavy_n;\n"
        "    threadgroup uint st[8];\n"
        "    threadgroup ulong sg_sum[8];\n"
        "    threadgroup uint sg_min[8];\n"
        "    threadgroup uint sg_max[8];\n"
        "\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint g0 = lid * 4u;\n"
        "    uint tile_stride = active_k * 2048u;\n"
        "    for (uint tbase = p0 + sub * 2048u; tbase < p1; tbase += tile_stride) {\n"
        "        for (uint q = lid; q < pairs; q += 256u) {\n"
        "            atomic_store_explicit(&tg_cnt[q], 0u, memory_order_relaxed);\n"
        "        }\n"
        "        if (lid == 0u) atomic_store_explicit(&heavy_n, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint rk[8], rv[8];\n"
        "        ushort rpos[8];\n"
        "        for (uint w = 0u; w < 8u; w++) {\n"
        "            uint idx = tbase + w * 256u + lid;\n"
        "            if (idx < p1) {\n"
        "                uint2 kv = part_kv[idx];\n"
        "                rk[w] = kv.x;\n"
        "                rv[w] = kv.y;\n"
        "                uint sh = (kv.x & 1u) << 4;\n"
        "                uint old = atomic_fetch_add_explicit(&tg_cnt[kv.x >> 1], 1u << sh, memory_order_relaxed);\n"
        "                rpos[w] = ushort((old >> sh) & 0xFFFFu);\n"
        "            } else {\n"
        "                rk[w] = EMPTY_KEY; rv[w] = 0u; rpos[w] = 0;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint cp0 = (g0 < G_part) ? atomic_load_explicit(&tg_cnt[lid * 2u], memory_order_relaxed) : 0u;\n"
        "        uint cp1 = (g0 + 2u < G_part) ? atomic_load_explicit(&tg_cnt[lid * 2u + 1u], memory_order_relaxed) : 0u;\n"
        "        uint c0 = (g0 < G_part) ? (cp0 & 0xFFFFu) : 0u;\n"
        "        uint c1 = (g0 + 1u < G_part) ? (cp0 >> 16) : 0u;\n"
        "        uint c2 = (g0 + 2u < G_part) ? (cp1 & 0xFFFFu) : 0u;\n"
        "        uint c3 = (g0 + 3u < G_part) ? (cp1 >> 16) : 0u;\n"
        "        if (c0 > 128u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 16u) heavy_g[hi] = g0; }\n"
        "        if (c1 > 128u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 16u) heavy_g[hi] = g0 + 1u; }\n"
        "        if (c2 > 128u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 16u) heavy_g[hi] = g0 + 2u; }\n"
        "        if (c3 > 128u) { uint hi = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed); if (hi < 16u) heavy_g[hi] = g0 + 3u; }\n"
        "        uint tot = c0 + c1 + c2 + c3;\n"
        "        uint pre = simd_prefix_exclusive_sum(tot);\n"
        "        if (ln == 31u) st[sg] = pre + tot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) st[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint base = st[sg] + pre;\n"
        "        if (g0 < G_part) tg_off[g0] = ushort(base);\n"
        "        if (g0 + 1u < G_part) tg_off[g0 + 1u] = ushort(base + c0);\n"
        "        if (g0 + 2u < G_part) tg_off[g0 + 2u] = ushort(base + c0 + c1);\n"
        "        if (g0 + 3u < G_part) tg_off[g0 + 3u] = ushort(base + c0 + c1 + c2);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint w = 0u; w < 8u; w++) {\n"
        "            if (rk[w] != EMPTY_KEY) {\n"
        "                tg_vs[uint(tg_off[rk[w]]) + uint(rpos[w])] = rv[w];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (c0 > 0u && c0 <= 128u) reduce_small_bucket(dt, c0, base, tg_vs, rc0, rs0, rmn0, rmx0);\n"
        "        if (c1 > 0u && c1 <= 128u) reduce_small_bucket(dt, c1, base + c0, tg_vs, rc1, rs1, rmn1, rmx1);\n"
        "        if (c2 > 0u && c2 <= 128u) reduce_small_bucket(dt, c2, base + c0 + c1, tg_vs, rc2, rs2, rmn2, rmx2);\n"
        "        if (c3 > 0u && c3 <= 128u) reduce_small_bucket(dt, c3, base + c0 + c1 + c2, tg_vs, rc3, rs3, rmn3, rmx3);\n"
        "\n"
        "        uint hn = atomic_load_explicit(&heavy_n, memory_order_relaxed);\n"
        "        for (uint h = 0u; h < hn; h++) {\n"
        "            uint hg = heavy_g[h];\n"
        "            uint hp = atomic_load_explicit(&tg_cnt[hg >> 1], memory_order_relaxed);\n"
        "            uint hc = ((hg & 1u) != 0u) ? (hp >> 16) : (hp & 0xFFFFu);\n"
        "            uint hb = uint(tg_off[hg]);\n"
        "            if (dt == 0u) {\n"
        "                float2 ls = float2(0.0f, 0.0f);\n"
        "                float fmn = INFINITY, fmx = -INFINITY;\n"
        "                for (uint j = lid; j < hc; j += 256u) {\n"
        "                    float vf = as_type<float>(tg_vs[hb + j]);\n"
        "                    ls = two_sum_f(ls, vf);\n"
        "                    if (!isnan(vf)) { fmn = fmin(fmn, vf); fmx = fmax(fmx, vf); }\n"
        "                }\n"
        "                for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                    float2 os = float2(simd_shuffle_xor(ls.x, d), simd_shuffle_xor(ls.y, d));\n"
        "                    ls = two_sum_merge_f(ls, os);\n"
        "                    fmn = fmin(fmn, simd_shuffle_xor(fmn, d));\n"
        "                    fmx = fmax(fmx, simd_shuffle_xor(fmx, d));\n"
        "                }\n"
        "                if (ln == 0u) {\n"
        "                    sg_sum[sg] = pack_f2(ls);\n"
        "                    sg_min[sg] = as_type<uint>(fmn);\n"
        "                    sg_max[sg] = as_type<uint>(fmx);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid == 0u) {\n"
        "                    float2 ts = unpack_f2(sg_sum[0]);\n"
        "                    float tmn = as_type<float>(sg_min[0]);\n"
        "                    float tmx = as_type<float>(sg_max[0]);\n"
        "                    for (uint s = 1u; s < 8u; s++) {\n"
        "                        ts = two_sum_merge_f(ts, unpack_f2(sg_sum[s]));\n"
        "                        tmn = fmin(tmn, as_type<float>(sg_min[s]));\n"
        "                        tmx = fmax(tmx, as_type<float>(sg_max[s]));\n"
        "                    }\n"
        "                    sg_sum[0] = pack_f2(ts);\n"
        "                    sg_min[0] = as_type<uint>(tmn);\n"
        "                    sg_max[0] = as_type<uint>(tmx);\n"
        "                }\n"
        "            } else {\n"
        "                long ls = 0l;\n"
        "                int imn = INT_MAX, imx = INT_MIN;\n"
        "                for (uint j = lid; j < hc; j += 256u) {\n"
        "                    int vi = as_type<int>(tg_vs[hb + j]);\n"
        "                    ls += long(vi);\n"
        "                    imn = min(imn, vi); imx = max(imx, vi);\n"
        "                }\n"
        "                for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                    ulong os = ulong(simd_shuffle_xor(uint(ulong(ls)), d)) |\n"
        "                               (ulong(simd_shuffle_xor(uint(ulong(ls) >> 32), d)) << 32);\n"
        "                    ls += long(os);\n"
        "                    imn = min(imn, simd_shuffle_xor(imn, d));\n"
        "                    imx = max(imx, simd_shuffle_xor(imx, d));\n"
        "                }\n"
        "                if (ln == 0u) {\n"
        "                    sg_sum[sg] = ulong(ls);\n"
        "                    sg_min[sg] = as_type<uint>(imn);\n"
        "                    sg_max[sg] = as_type<uint>(imx);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid == 0u) {\n"
        "                    long ts = long(sg_sum[0]);\n"
        "                    int tmn = as_type<int>(sg_min[0]);\n"
        "                    int tmx = as_type<int>(sg_max[0]);\n"
        "                    for (uint s = 1u; s < 8u; s++) {\n"
        "                        ts += long(sg_sum[s]);\n"
        "                        tmn = min(tmn, as_type<int>(sg_min[s]));\n"
        "                        tmx = max(tmx, as_type<int>(sg_max[s]));\n"
        "                    }\n"
        "                    sg_sum[0] = ulong(ts);\n"
        "                    sg_min[0] = as_type<uint>(tmn);\n"
        "                    sg_max[0] = as_type<uint>(tmx);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == (hg >> 2)) {\n"
        "                uint hq = hg & 3u;\n"
        "                if (hq == 0u) merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc0, rs0, rmn0, rmx0);\n"
        "                else if (hq == 1u) merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc1, rs1, rmn1, rmx1);\n"
        "                else if (hq == 2u) merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc2, rs2, rmn2, rmx2);\n"
        "                else merge_slot_acc(dt, hc, sg_sum[0], sg_min[0], sg_max[0], rc3, rs3, rmn3, rmx3);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    ulong rbase = ulong(sub) * ulong(G);\n"
        "    if (g0 < G_part) { ulong o = rbase + ((g0 << p.p_bits) | part); rep_cnt[o] = rc0; rep_sum[o] = rs0; rep_min[o] = rmn0; rep_max[o] = rmx0; }\n"
        "    if (g0 + 1u < G_part) { ulong o = rbase + (((g0 + 1u) << p.p_bits) | part); rep_cnt[o] = rc1; rep_sum[o] = rs1; rep_min[o] = rmn1; rep_max[o] = rmx1; }\n"
        "    if (g0 + 2u < G_part) { ulong o = rbase + (((g0 + 2u) << p.p_bits) | part); rep_cnt[o] = rc2; rep_sum[o] = rs2; rep_min[o] = rmn2; rep_max[o] = rmx2; }\n"
        "    if (g0 + 3u < G_part) { ulong o = rbase + (((g0 + 3u) << p.p_bits) | part); rep_cnt[o] = rc3; rep_sum[o] = rs3; rep_min[o] = rmn3; rep_max[o] = rmx3; }\n"
        "}\n"
        "\n"
        "kernel void olap_gd_p_merge(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *boff [[buffer(1)]],\n"
        "    device const uint *rep_cnt [[buffer(2)]],\n"
        "    device const ulong *rep_sum [[buffer(3)]],\n"
        "    device const uint *rep_min [[buffer(4)]],\n"
        "    device const uint *rep_max [[buffer(5)]],\n"
        "    device uint *out_keys [[buffer(6)]],\n"
        "    device ulong *out_count [[buffer(7)]],\n"
        "    device ulong *out_sum [[buffer(8)]],\n"
        "    device uint *out_min [[buffer(9)]],\n"
        "    device uint *out_max [[buffer(10)]],\n"
        "    device uint *n_groups_out [[buffer(11)]],\n"
        "    uint g [[thread_position_in_grid]])\n"
        "{\n"
        "    uint G = p.num_groups;\n"
        "    if (g == 0u && p.has_n_groups != 0u) n_groups_out[0] = G;\n"
        "    if (g >= G) return;\n"
        "    if (p.has_out_keys != 0u) out_keys[g] = g;\n"
        "    uint part = g & (p.p_count - 1u);\n"
        "    uint plen = boff[part + 1u] - boff[part];\n"
        "    uint active_k = (plen <= 4096u) ? 1u : p.replicas;\n"
        "    ulong tc = 0ull;\n"
        "    if (p.val_dtype == 0u) {\n"
        "        ulong sm = 0ull;\n"
        "        float mn = INFINITY, mx = -INFINITY;\n"
        "        for (uint s = 0u; s < active_k; s++) {\n"
        "            ulong idx = ulong(s) * ulong(G) + g;\n"
        "            uint c = rep_cnt[idx];\n"
        "            if (c != 0u) {\n"
        "                tc += ulong(c);\n"
        "                float2 f = unpack_f2(rep_sum[idx]);\n"
        "                ulong fs = f64_add_bits(f32_to_f64_bits(f.x), f32_to_f64_bits(f.y));\n"
        "                sm = f64_add_bits(sm, fs);\n"
        "                mn = fmin(mn, as_type<float>(rep_min[idx]));\n"
        "                mx = fmax(mx, as_type<float>(rep_max[idx]));\n"
        "            }\n"
        "        }\n"
        "        if (p.has_out_count != 0u) out_count[g] = tc;\n"
        "        if (p.has_out_sum != 0u) out_sum[g] = sm;\n"
        "        if (p.has_out_min != 0u) out_min[g] = as_type<uint>(mn);\n"
        "        if (p.has_out_max != 0u) out_max[g] = as_type<uint>(mx);\n"
        "    } else {\n"
        "        long sm = 0l;\n"
        "        int mn = INT_MAX, mx = INT_MIN;\n"
        "        for (uint s = 0u; s < active_k; s++) {\n"
        "            ulong idx = ulong(s) * ulong(G) + g;\n"
        "            uint c = rep_cnt[idx];\n"
        "            if (c != 0u) {\n"
        "                tc += ulong(c);\n"
        "                sm += long(rep_sum[idx]);\n"
        "                mn = min(mn, as_type<int>(rep_min[idx]));\n"
        "                mx = max(mx, as_type<int>(rep_max[idx]));\n"
        "            }\n"
        "        }\n"
        "        if (p.has_out_count != 0u) out_count[g] = tc;\n"
        "        if (p.has_out_sum != 0u) out_sum[g] = ulong(sm);\n"
        "        if (p.has_out_min != 0u) out_min[g] = as_type<uint>(mn);\n"
        "        if (p.has_out_max != 0u) out_max[g] = as_type<uint>(mx);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 2C. Arbitrary-Key Hash GROUP BY & Huge-G Dense Fallback:\n"
        "//     4-Pass 8-Bit KV Radix Sort + Exact Segmented Reduce-By-Key\n"
        "//     Zero Sentinels (0x00000000..0xFFFFFFFF), Zero Overflow, Exact f64/i64!\n"
        "// -------------------------------------------------------------------\n"
        "kernel void olap_rkv_copy_in(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *keys [[buffer(1)]],\n"
        "    device const uint *val [[buffer(2)]],\n"
        "    device uint *ak0 [[buffer(3)]],\n"
        "    device uint *as0 [[buffer(4)]],\n"
        "    device atomic_uint *n_buf [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    uint len = p.r_end - p.r_start;\n"
        "    if (p.dense_scatter == 0u) {\n"
        "        if (gid == 0u) atomic_store_explicit(&n_buf[0], len, memory_order_relaxed);\n"
        "        if (gid < len) {\n"
        "            ak0[gid] = keys[p.r_start + gid];\n"
        "            as0[gid] = val[p.r_start + gid];\n"
        "        }\n"
        "    } else if (gid < len) {\n"
        "        uint k = keys[p.r_start + gid];\n"
        "        if (k < p.num_groups) {\n"
        "            uint pos = atomic_fetch_add_explicit(&n_buf[0], 1u, memory_order_relaxed);\n"
        "            ak0[pos] = k;\n"
        "            as0[pos] = val[p.r_start + gid];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Acyclic 8-bit KV radix sort reading dynamic length n = n_buf[0].\n"
        "kernel void olap_rkv_hist(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *in_k [[buffer(1)]],\n"
        "    device const uint *n_buf [[buffer(2)]],\n"
        "    device uint *th [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint n = n_buf[0];\n"
        "    threadgroup atomic_uint h[256];\n"
        "    atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint base = tgid * 1024u;\n"
        "    uint end = min(base + 1024u, n);\n"
        "    for (uint i = base + lid; i < end; i += 256u) {\n"
        "        uint d = (in_k[i] >> p.sort_shift) & 0xFFu;\n"
        "        atomic_fetch_add_explicit(&h[d], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    th[tgid * 256u + lid] = atomic_load_explicit(&h[lid], memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void olap_rkv_scan_chunks(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device uint *th [[buffer(1)]],\n"
        "    device uint *cs [[buffer(2)]],\n"
        "    uint ch [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint t0 = ch * p.sort_tpc;\n"
        "    uint t1 = min(t0 + p.sort_tpc, p.sort_tiles);\n"
        "    uint run = 0u;\n"
        "    for (uint t = t0; t < t1; t++) {\n"
        "        uint idx = t * 256u + lid;\n"
        "        uint c = th[idx];\n"
        "        th[idx] = run;\n"
        "        run += c;\n"
        "    }\n"
        "    cs[ch * 256u + lid] = run;\n"
        "}\n"
        "\n"
        "kernel void olap_rkv_scan_global(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device uint *cs [[buffer(1)]],\n"
        "    device uint *boff [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint sum = 0u;\n"
        "    for (uint ch = 0u; ch < p.sort_chunks; ch++) {\n"
        "        uint idx = ch * 256u + lid;\n"
        "        uint c = cs[idx];\n"
        "        cs[idx] = sum;\n"
        "        sum += c;\n"
        "    }\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint pre = simd_prefix_exclusive_sum(sum);\n"
        "    threadgroup uint st[8];\n"
        "    if (ln == 31u) st[sg] = pre + sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "        uint xp = simd_prefix_exclusive_sum(x);\n"
        "        if (ln < 8u) st[ln] = xp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    boff[lid] = st[sg] + pre;\n"
        "}\n"
        "\n"
        "kernel void olap_rkv_scatter(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *in_k [[buffer(1)]],\n"
        "    device const uint *in_v [[buffer(2)]],\n"
        "    device const uint *n_buf [[buffer(3)]],\n"
        "    device const uint *th [[buffer(4)]],\n"
        "    device const uint *cs [[buffer(5)]],\n"
        "    device const uint *boff [[buffer(6)]],\n"
        "    device uint *out_k [[buffer(7)]],\n"
        "    device uint *out_v [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint n = n_buf[0];\n"
        "    uint base = tgid * 1024u;\n"
        "    if (base >= n) return;\n"
        "    uint end = min(base + 1024u, n);\n"
        "    uint ch = tgid / p.sort_tpc;\n"
        "    threadgroup uint g_off[256];\n"
        "    g_off[lid] = boff[lid] + cs[ch * 256u + lid] + th[tgid * 256u + lid];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint sg_cnt[8 * 256];\n"
        "    for (uint w = 0u; w < 4u; w++) {\n"
        "        uint idx = base + w * 256u + lid;\n"
        "        bool valid = (idx < end);\n"
        "        uint k = valid ? in_k[idx] : 0u;\n"
        "        uint v = valid ? in_v[idx] : 0u;\n"
        "        uint d = valid ? ((k >> p.sort_shift) & 0xFFu) : 256u;\n"
        "        for (uint s = 0u; s < 8u; s++) sg_cnt[s * 256u + lid] = 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint m_eq = 0u;\n"
        "        for (uint t = 0u; t < 32u; t++) {\n"
        "            uint od = simd_broadcast(d, t);\n"
        "            if (od == d) m_eq |= (1u << t);\n"
        "        }\n"
        "        uint rank_sg = 0u;\n"
        "        if (valid) {\n"
        "            uint before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "            rank_sg = popcount(m_eq & before);\n"
        "            if (rank_sg == 0u) sg_cnt[sg * 256u + d] = popcount(m_eq);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint run = 0u;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            uint c = sg_cnt[s * 256u + lid];\n"
        "            sg_cnt[s * 256u + lid] = run;\n"
        "            run += c;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid) {\n"
        "            uint dst = g_off[d] + sg_cnt[sg * 256u + d] + rank_sg;\n"
        "            out_k[dst] = k;\n"
        "            out_v[dst] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        g_off[lid] += run;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void olap_seg_count(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *sk [[buffer(1)]],\n"
        "    device const uint *n_buf [[buffer(2)]],\n"
        "    device uint *tile_cnt [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint m = n_buf[0];\n"
        "    uint tile_off = tgid * 4096u;\n"
        "    uint loc = 0u;\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint i = tile_off + w * 256u + lid;\n"
        "        if (i < m && (i == 0u || sk[i] != sk[i - 1u])) loc++;\n"
        "    }\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint sgt = simd_sum(loc);\n"
        "    threadgroup uint s_sg[8];\n"
        "    if (ln == 0u) s_sg[sg] = sgt;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        tile_cnt[tgid] = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3] +\n"
        "                         s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void olap_seg_starts(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *sk [[buffer(1)]],\n"
        "    device const uint *n_buf [[buffer(2)]],\n"
        "    device const uint *tile_off_in [[buffer(3)]],\n"
        "    device const uint *chunk_off_in [[buffer(4)]],\n"
        "    device const uint *total_in [[buffer(5)]],\n"
        "    device uint *seg_start [[buffer(6)]],\n"
        "    device uint *n_groups_out [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint m = n_buf[0];\n"
        "    uint D = total_in[0];\n"
        "    if (tgid == 0u && lid == 0u) {\n"
        "        seg_start[D] = m;\n"
        "        if (p.has_n_groups != 0u) {\n"
        "            n_groups_out[0] = (p.dense_scatter != 0u) ? p.num_groups : D;\n"
        "        }\n"
        "    }\n"
        "    uint base_g = chunk_off_in[tgid >> 8] + tile_off_in[tgid];\n"
        "    uint next_g = (tgid + 1u < p.seg_tiles)\n"
        "                      ? (chunk_off_in[(tgid + 1u) >> 8] + tile_off_in[tgid + 1u])\n"
        "                      : D;\n"
        "    if (base_g == next_g) return;\n"
        "    uint tile_off = tgid * 4096u;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint s_sg[9];\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint i = tile_off + w * 256u + lid;\n"
        "        bool is_head = (i < m) && (i == 0u || sk[i] != sk[i - 1u]);\n"
        "        uint vote = uint(simd_vote::vote_t(simd_ballot(is_head)));\n"
        "        if (ln == 0u) s_sg[sg] = popcount(vote);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) s_sg[ln] = xp;\n"
        "            if (ln == 7u) s_sg[8] = xp + x;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (is_head) {\n"
        "            uint before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "            uint dst = base_g + s_sg[sg] + popcount(vote & before);\n"
        "            seg_start[dst] = i;\n"
        "        }\n"
        "        base_g += s_sg[8];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void olap_group_dense_zero_out(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device uint *out_keys [[buffer(1)]],\n"
        "    device ulong *out_count [[buffer(2)]],\n"
        "    device ulong *out_sum [[buffer(3)]],\n"
        "    device uint *out_min [[buffer(4)]],\n"
        "    device uint *out_max [[buffer(5)]],\n"
        "    uint g [[thread_position_in_grid]])\n"
        "{\n"
        "    if (g >= p.num_groups) return;\n"
        "    if (p.has_out_keys != 0u) out_keys[g] = g;\n"
        "    if (p.has_out_count != 0u) out_count[g] = 0ull;\n"
        "    if (p.has_out_sum != 0u) out_sum[g] = 0ull;\n"
        "    if (p.val_dtype == 0u) {\n"
        "        if (p.has_out_min != 0u) out_min[g] = as_type<uint>(INFINITY);\n"
        "        if (p.has_out_max != 0u) out_max[g] = as_type<uint>(-INFINITY);\n"
        "    } else {\n"
        "        if (p.has_out_min != 0u) out_min[g] = uint(INT_MAX);\n"
        "        if (p.has_out_max != 0u) out_max[g] = uint(INT_MIN);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void olap_seg_reduce(\n"
        "    constant GroupP &p [[buffer(0)]],\n"
        "    device const uint *sk [[buffer(1)]],\n"
        "    device const uint *sv [[buffer(2)]],\n"
        "    device const uint *seg_start [[buffer(3)]],\n"
        "    device const uint *total_in [[buffer(4)]],\n"
        "    device uint *out_keys [[buffer(5)]],\n"
        "    device ulong *out_count [[buffer(6)]],\n"
        "    device ulong *out_sum [[buffer(7)]],\n"
        "    device uint *out_min [[buffer(8)]],\n"
        "    device uint *out_max [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint g = tgid * 8u + sg;\n"
        "    uint D = total_in[0];\n"
        "    uint wn = min(D, p.num_groups);\n"
        "    if (g >= wn) return;\n"
        "    uint s0 = seg_start[g];\n"
        "    uint s1 = seg_start[g + 1u];\n"
        "    uint key_val = sk[s0];\n"
        "    uint dst = (p.dense_scatter != 0u) ? key_val : g;\n"
        "    if (p.val_dtype == 0u) {\n"
        "        float2 ls = float2(0.0f, 0.0f);\n"
        "        float fmn = INFINITY, fmx = -INFINITY;\n"
        "        for (uint i = s0 + ln; i < s1; i += 32u) {\n"
        "            float vf = as_type<float>(sv[i]);\n"
        "            ls = two_sum_f(ls, vf);\n"
        "            if (!isnan(vf)) { fmn = fmin(fmn, vf); fmx = fmax(fmx, vf); }\n"
        "        }\n"
        "        for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "            float2 os = float2(simd_shuffle_xor(ls.x, d), simd_shuffle_xor(ls.y, d));\n"
        "            ls = two_sum_merge_f(ls, os);\n"
        "            fmn = fmin(fmn, simd_shuffle_xor(fmn, d));\n"
        "            fmx = fmax(fmx, simd_shuffle_xor(fmx, d));\n"
        "        }\n"
        "        if (ln == 0u) {\n"
        "            ulong s64 = f64_add_bits(f32_to_f64_bits(ls.x), f32_to_f64_bits(ls.y));\n"
        "            if (p.has_out_keys != 0u) out_keys[dst] = key_val;\n"
        "            if (p.has_out_count != 0u) out_count[dst] = ulong(s1 - s0);\n"
        "            if (p.has_out_sum != 0u) out_sum[dst] = s64;\n"
        "            if (p.has_out_min != 0u) out_min[dst] = as_type<uint>(fmn);\n"
        "            if (p.has_out_max != 0u) out_max[dst] = as_type<uint>(fmx);\n"
        "        }\n"
        "    } else {\n"
        "        long ls = 0l;\n"
        "        int imn = INT_MAX, imx = INT_MIN;\n"
        "        for (uint i = s0 + ln; i < s1; i += 32u) {\n"
        "            int vi = as_type<int>(sv[i]);\n"
        "            ls += long(vi);\n"
        "            imn = min(imn, vi); imx = max(imx, vi);\n"
        "        }\n"
        "        for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "            ulong os = ulong(simd_shuffle_xor(uint(ulong(ls)), d)) |\n"
        "                       (ulong(simd_shuffle_xor(uint(ulong(ls) >> 32), d)) << 32);\n"
        "            ls += long(os);\n"
        "            imn = min(imn, simd_shuffle_xor(imn, d));\n"
        "            imx = max(imx, simd_shuffle_xor(imx, d));\n"
        "        }\n"
        "        if (ln == 0u) {\n"
        "            if (p.has_out_keys != 0u) out_keys[dst] = key_val;\n"
        "            if (p.has_out_count != 0u) out_count[dst] = ulong(s1 - s0);\n"
        "            if (p.has_out_sum != 0u) out_sum[dst] = ulong(ls);\n"
        "            if (p.has_out_min != 0u) out_min[dst] = as_type<uint>(imn);\n"
        "            if (p.has_out_max != 0u) out_max[dst] = as_type<uint>(imx);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 3. Exact Equi-Join (Flat + CSR Duplicate Fallback + L2-Hot Radix)\n"
        "// -------------------------------------------------------------------\n"
        "// meta[0]=has_dup, meta[1]=has_spec, meta[2]=spec_idx\n"
        "kernel void olap_join_flat_init(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device uint *ht [[buffer(1)]],\n"
        "    device uint *meta [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid < 8u) meta[gid] = 0u;\n"
        "    if (gid < p.flat_cap) {\n"
        "        ht[ulong(gid) * 2u] = EMPTY_KEY;\n"
        "        ht[ulong(gid) * 2u + 1u] = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void olap_join_flat_build(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *build_keys [[buffer(1)]],\n"
        "    device atomic_uint *ht [[buffer(2)]],\n"
        "    device atomic_uint *meta [[buffer(3)]],\n"
        "    uint r [[thread_position_in_grid]])\n"
        "{\n"
        "    if (r >= p.n_build) return;\n"
        "    uint k = build_keys[r];\n"
        "    if (k == EMPTY_KEY) {\n"
        "        if (atomic_exchange_explicit(&meta[1], 1u, memory_order_relaxed) != 0u) {\n"
        "            atomic_store_explicit(&meta[0], 1u, memory_order_relaxed);\n"
        "        } else {\n"
        "            atomic_store_explicit(&meta[2], r, memory_order_relaxed);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    uint mask = p.flat_cap - 1u;\n"
        "    uint s = hash_u32(k) & mask;\n"
        "    for (uint step = 0u; step < p.flat_cap; step++) {\n"
        "        if (atomic_load_explicit(&meta[0], memory_order_relaxed) != 0u) return;\n"
        "        uint exp = EMPTY_KEY;\n"
        "        bool won = false;\n"
        "        do {\n"
        "            if (atomic_compare_exchange_weak_explicit(\n"
        "                    &ht[ulong(s) * 2u], &exp, k,\n"
        "                    memory_order_relaxed, memory_order_relaxed)) {\n"
        "                won = true;\n"
        "                break;\n"
        "            }\n"
        "        } while (exp == EMPTY_KEY);\n"
        "        if (won) {\n"
        "            atomic_store_explicit(&ht[ulong(s) * 2u + 1u], r, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (exp == k) {\n"
        "            atomic_store_explicit(&meta[0], 1u, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        s = (s + 1u) & mask;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Conditional CSR fallback (runs only when meta[0] != 0).\n"
        "kernel void olap_join_csr_zero(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *meta [[buffer(1)]],\n"
        "    device uint *csr_cnt [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (meta[0] == 0u || gid > p.csr_cap) return;\n"
        "    csr_cnt[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void olap_join_csr_count(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *meta [[buffer(1)]],\n"
        "    device const uint *build_keys [[buffer(2)]],\n"
        "    device atomic_uint *csr_cnt [[buffer(3)]],\n"
        "    uint r [[thread_position_in_grid]])\n"
        "{\n"
        "    if (meta[0] == 0u || r >= p.n_build) return;\n"
        "    uint h = hash_u32(build_keys[r]) & (p.csr_cap - 1u);\n"
        "    atomic_fetch_add_explicit(&csr_cnt[h], 1u, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void olap_join_csr_prep(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *meta [[buffer(1)]],\n"
        "    device const uint *tile_off [[buffer(2)]],\n"
        "    device const uint *chunk_off [[buffer(3)]],\n"
        "    device const uint *tot_in [[buffer(4)]],\n"
        "    device uint *csr_off [[buffer(5)]],\n"
        "    device uint *csr_cur [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (meta[0] == 0u) return;\n"
        "    if (gid < p.csr_cap) {\n"
        "        uint o = chunk_off[gid >> 8] + tile_off[gid];\n"
        "        csr_off[gid] = o;\n"
        "        csr_cur[gid] = o;\n"
        "    } else if (gid == p.csr_cap) {\n"
        "        csr_off[gid] = tot_in[0];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void olap_join_csr_scatter(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *meta [[buffer(1)]],\n"
        "    device const uint *build_keys [[buffer(2)]],\n"
        "    device atomic_uint *csr_cur [[buffer(3)]],\n"
        "    device uint *csr_kv [[buffer(4)]],\n"
        "    uint r [[thread_position_in_grid]])\n"
        "{\n"
        "    if (meta[0] == 0u || r >= p.n_build) return;\n"
        "    uint k = build_keys[r];\n"
        "    uint h = hash_u32(k) & (p.csr_cap - 1u);\n"
        "    uint pos = atomic_fetch_add_explicit(&csr_cur[h], 1u, memory_order_relaxed);\n"
        "    csr_kv[ulong(pos) * 2u] = k;\n"
        "    csr_kv[ulong(pos) * 2u + 1u] = r;\n"
        "}\n"
        "\n"
        "// 64-bit tile count scan (handles > 2^32 many-to-many join counts safely).\n"
        "kernel void olap_scan_chunks_u64(\n"
        "    constant uint4 &dims [[buffer(0)]],\n"
        "    device ulong *tile_cnt [[buffer(1)]],\n"
        "    device ulong *chunk_sum [[buffer(2)]],\n"
        "    uint ch [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint t = ch * 256u + lid;\n"
        "    ulong c = (t < dims.x) ? tile_cnt[t] : 0ull;\n"
        "    threadgroup ulong s[256];\n"
        "    s[lid] = c;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 1u; off < 256u; off <<= 1) {\n"
        "        ulong v = (lid >= off) ? s[lid - off] : 0ull;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        s[lid] += v;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (t < dims.x) tile_cnt[t] = s[lid] - c;\n"
        "    if (lid == 255u) chunk_sum[ch] = s[255];\n"
        "}\n"
        "\n"
        "kernel void olap_scan_global_u64(\n"
        "    constant uint4 &dims [[buffer(0)]],\n"
        "    device ulong *chunk_sum [[buffer(1)]],\n"
        "    device ulong *total_out [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    if (lid != 0u) return;\n"
        "    ulong acc = 0ull;\n"
        "    for (uint i = 0u; i < dims.y; i++) {\n"
        "        ulong c = chunk_sum[i];\n"
        "        chunk_sum[i] = acc;\n"
        "        acc += c;\n"
        "    }\n"
        "    total_out[0] = acc;\n"
        "}\n"
        "\n"
        "static inline bool probe_flat_u32(device const uint *ht, uint mask,\n"
        "                                  uint has_spec, uint spec_idx, uint k,\n"
        "                                  thread uint &bidx_out) {\n"
        "    if (k == EMPTY_KEY) {\n"
        "        if (has_spec != 0u) { bidx_out = spec_idx; return true; }\n"
        "        return false;\n"
        "    }\n"
        "    uint s = hash_u32(k) & mask;\n"
        "    for (uint step = 0u; step <= mask; step++) {\n"
        "        uint cur = ht[ulong(s) * 2u];\n"
        "        if (cur == k) { bidx_out = ht[ulong(s) * 2u + 1u]; return true; }\n"
        "        if (cur == EMPTY_KEY) return false;\n"
        "        s = (s + 1u) & mask;\n"
        "    }\n"
        "    return false;\n"
        "}\n"
        "\n"
        "kernel void olap_join_probe_count(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *probe_keys [[buffer(1)]],\n"
        "    device const uint *ht [[buffer(2)]],\n"
        "    device const uint *meta [[buffer(3)]],\n"
        "    device const uint *csr_off [[buffer(4)]],\n"
        "    device const uint *csr_kv [[buffer(5)]],\n"
        "    device uint *tmp_match [[buffer(6)]],\n"
        "    device ulong *tile_cnt [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint has_dup = meta[0];\n"
        "    uint has_spec = meta[1];\n"
        "    uint spec_idx = meta[2];\n"
        "    uint tile_off = tgid * 4096u;\n"
        "    uint total_n = p.s_end - p.s_start;\n"
        "    ulong loc = 0ull;\n"
        "    if (p.n_build == 0u) {\n"
        "        uint valid_n = (tile_off < total_n) ? min(4096u, total_n - tile_off) : 0u;\n"
        "        if (lid == 0u) tile_cnt[tgid] = (p.kind == 2u) ? ulong(valid_n) : 0ull;\n"
        "        return;\n"
        "    }\n"
        "    if (has_dup == 0u) {\n"
        "        uint mask = p.flat_cap - 1u;\n"
        "        for (uint w = 0u; w < 16u; w++) {\n"
        "            uint rel = tile_off + w * 256u + lid;\n"
        "            if (rel < total_n) {\n"
        "                uint k = probe_keys[p.s_start + rel];\n"
        "                uint bidx = 0u;\n"
        "                bool hit = probe_flat_u32(ht, mask, has_spec, spec_idx, k, bidx);\n"
        "                if (p.kind == 2u) {\n"
        "                    tmp_match[rel] = hit ? 0u : 1u;\n"
        "                    loc += hit ? 0ull : 1ull;\n"
        "                } else {\n"
        "                    tmp_match[rel] = hit ? (bidx + 1u) : 0u;\n"
        "                    loc += hit ? 1ull : 0ull;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        uint mask = p.csr_cap - 1u;\n"
        "        for (uint w = 0u; w < 16u; w++) {\n"
        "            uint rel = tile_off + w * 256u + lid;\n"
        "            if (rel < total_n) {\n"
        "                uint k = probe_keys[p.s_start + rel];\n"
        "                uint h = hash_u32(k) & mask;\n"
        "                uint lo = csr_off[h], hi = csr_off[h + 1u];\n"
        "                uint hits = 0u;\n"
        "                for (uint q = lo; q < hi; q++) {\n"
        "                    if (csr_kv[ulong(q) * 2u] == k) {\n"
        "                        hits++;\n"
        "                        if (p.kind != 0u) break;\n"
        "                    }\n"
        "                }\n"
        "                if (p.kind == 0u) loc += ulong(hits);\n"
        "                else if (p.kind == 1u) loc += (hits > 0u) ? 1ull : 0ull;\n"
        "                else loc += (hits == 0u) ? 1ull : 0ull;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup ulong s[256];\n"
        "    s[lid] = loc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1) {\n"
        "        if (lid < off) s[lid] += s[lid + off];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) tile_cnt[tgid] = s[0];\n"
        "}\n"
        "\n"
        "kernel void olap_join_probe_scatter(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *probe_keys [[buffer(1)]],\n"
        "    device const uint *meta [[buffer(2)]],\n"
        "    device const uint *csr_off [[buffer(3)]],\n"
        "    device const uint *csr_kv [[buffer(4)]],\n"
        "    device const uint *tmp_match [[buffer(5)]],\n"
        "    device const ulong *tile_off_in [[buffer(6)]],\n"
        "    device const ulong *chunk_off_in [[buffer(7)]],\n"
        "    device const ulong *total_in [[buffer(8)]],\n"
        "    device uint *out_build [[buffer(9)]],\n"
        "    device uint *out_probe [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    ulong base_out = chunk_off_in[tgid >> 8] + tile_off_in[tgid];\n"
        "    ulong next_out = (tgid + 1u < p.num_tiles)\n"
        "                         ? (chunk_off_in[(tgid + 1u) >> 8] + tile_off_in[tgid + 1u])\n"
        "                         : total_in[0];\n"
        "    if (base_out == next_out || base_out >= ulong(p.out_cap)) return;\n"
        "    uint total_n = p.s_end - p.s_start;\n"
        "    uint tile_off = tgid * 4096u;\n"
        "    if (p.n_build == 0u) {\n"
        "        if (p.kind == 2u) {\n"
        "            for (uint w = 0u; w < 16u; w++) {\n"
        "                uint rel = tile_off + w * 256u + lid;\n"
        "                if (rel < total_n) {\n"
        "                    ulong dst = base_out + ulong(w * 256u + lid);\n"
        "                    if (dst < ulong(p.out_cap)) out_probe[dst] = p.s_start + rel;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint has_dup = meta[0];\n"
        "    if (has_dup == 0u) {\n"
        "        threadgroup uint s_sg[9];\n"
        "        for (uint w = 0u; w < 16u && base_out < ulong(p.out_cap); w++) {\n"
        "            uint rel = tile_off + w * 256u + lid;\n"
        "            uint mv = (rel < total_n) ? tmp_match[rel] : 0u;\n"
        "            bool ok = (mv != 0u);\n"
        "            uint vote = uint(simd_vote::vote_t(simd_ballot(ok)));\n"
        "            if (ln == 0u) s_sg[sg] = popcount(vote);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (sg == 0u) {\n"
        "                uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "                uint xp = simd_prefix_exclusive_sum(x);\n"
        "                if (ln < 8u) s_sg[ln] = xp;\n"
        "                if (ln == 7u) s_sg[8] = xp + x;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint wtot = s_sg[8];\n"
        "            if (ok) {\n"
        "                uint before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "                ulong dst = base_out + ulong(s_sg[sg] + popcount(vote & before));\n"
        "                if (dst < ulong(p.out_cap)) {\n"
        "                    if (p.kind == 0u) out_build[dst] = mv - 1u;\n"
        "                    out_probe[dst] = p.s_start + rel;\n"
        "                }\n"
        "            }\n"
        "            base_out += ulong(wtot);\n"
        "        }\n"
        "    } else {\n"
        "        uint mask = p.csr_cap - 1u;\n"
        "        threadgroup ulong s_pre[256];\n"
        "        for (uint w = 0u; w < 16u && base_out < ulong(p.out_cap); w++) {\n"
        "            uint rel = tile_off + w * 256u + lid;\n"
        "            uint k = 0u, lo = 0u, hi = 0u, hits = 0u;\n"
        "            if (rel < total_n) {\n"
        "                k = probe_keys[p.s_start + rel];\n"
        "                uint h = hash_u32(k) & mask;\n"
        "                lo = csr_off[h]; hi = csr_off[h + 1u];\n"
        "                for (uint q = lo; q < hi; q++) {\n"
        "                    if (csr_kv[ulong(q) * 2u] == k) {\n"
        "                        hits++;\n"
        "                        if (p.kind != 0u) break;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            ulong mc = 0ull;\n"
        "            if (rel < total_n) {\n"
        "                if (p.kind == 0u) mc = ulong(hits);\n"
        "                else if (p.kind == 1u) mc = (hits > 0u) ? 1ull : 0ull;\n"
        "                else mc = (hits == 0u) ? 1ull : 0ull;\n"
        "            }\n"
        "            s_pre[lid] = mc;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint off = 1u; off < 256u; off <<= 1) {\n"
        "                ulong v = (lid >= off) ? s_pre[lid - off] : 0ull;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                s_pre[lid] += v;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            ulong my_off = base_out + (s_pre[lid] - mc);\n"
        "            if (mc > 0ull && my_off < ulong(p.out_cap)) {\n"
        "                if (p.kind == 0u) {\n"
        "                    ulong dst = my_off;\n"
        "                    for (uint q = lo; q < hi && dst < ulong(p.out_cap); q++) {\n"
        "                        if (csr_kv[ulong(q) * 2u] == k) {\n"
        "                            out_build[dst] = csr_kv[ulong(q) * 2u + 1u];\n"
        "                            out_probe[dst] = p.s_start + rel;\n"
        "                            dst++;\n"
        "                        }\n"
        "                    }\n"
        "                } else {\n"
        "                    out_probe[my_off] = p.s_start + rel;\n"
        "                }\n"
        "            }\n"
        "            base_out += s_pre[255];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 3B. L2-Hot Radix-Partitioned Hash Join (64/128 Partitions, PK-FK INNER)\n"
        "// -------------------------------------------------------------------\n"
        "kernel void olap_jp_r_hist(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *build_keys [[buffer(1)]],\n"
        "    device atomic_uint *r_cnt [[buffer(2)]],\n"
        "    device atomic_uint *meta [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup atomic_uint h[256];\n"
        "    atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint shift = 32u - p.p_bits;\n"
        "    uint base = tgid * 4096u;\n"
        "    uint end = min(base + 4096u, p.n_build);\n"
        "    for (uint r = base + lid; r < end; r += 256u) {\n"
        "        uint k = build_keys[r];\n"
        "        if (k == EMPTY_KEY) {\n"
        "            if (atomic_exchange_explicit(&meta[1], 1u, memory_order_relaxed) != 0u)\n"
        "                atomic_store_explicit(&meta[0], 1u, memory_order_relaxed);\n"
        "            else\n"
        "                atomic_store_explicit(&meta[2], r, memory_order_relaxed);\n"
        "        } else {\n"
        "            uint part = hash_u32(k) >> shift;\n"
        "            atomic_fetch_add_explicit(&h[part], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < p.p_count) {\n"
        "        uint c = atomic_load_explicit(&h[lid], memory_order_relaxed);\n"
        "        if (c != 0u) atomic_fetch_add_explicit(&r_cnt[lid], c, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline uint next_pow2_gpu(uint v) {\n"
        "    if (v <= 1u) return 1u;\n"
        "    v--; v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16;\n"
        "    return v + 1u;\n"
        "}\n"
        "\n"
        "kernel void olap_jp_r_plan(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *r_cnt [[buffer(1)]],\n"
        "    device uint *p_ht_off [[buffer(2)]],\n"
        "    device uint *p_cap [[buffer(3)]],\n"
        "    device atomic_uint *meta [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    if (lid != 0u) return;\n"
        "    uint off = 0u;\n"
        "    for (uint i = 0u; i < p.p_count; i++) {\n"
        "        uint c = r_cnt[i];\n"
        "        uint want = (c == 0u) ? 0u : next_pow2_gpu(max(16u, (c * 3u) / 2u + 1u));\n"
        "        if (off + want > p.flat_cap) {\n"
        "            atomic_store_explicit(&meta[0], 1u, memory_order_relaxed);\n"
        "            want = 0u;\n"
        "        }\n"
        "        p_ht_off[i] = off;\n"
        "        p_cap[i] = want;\n"
        "        off += want;\n"
        "    }\n"
        "    p_ht_off[p.p_count] = off;\n"
        "}\n"
        "\n"
        "kernel void olap_jp_ht_init(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *p_ht_off [[buffer(1)]],\n"
        "    device uint *part_ht [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    uint active = p_ht_off[p.p_count];\n"
        "    if (gid >= active) return;\n"
        "    part_ht[ulong(gid) * 2u] = EMPTY_KEY;\n"
        "    part_ht[ulong(gid) * 2u + 1u] = 0u;\n"
        "}\n"
        "\n"
        "kernel void olap_jp_r_build(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *build_keys [[buffer(1)]],\n"
        "    device const uint *p_ht_off [[buffer(2)]],\n"
        "    device const uint *p_cap [[buffer(3)]],\n"
        "    device atomic_uint *part_ht [[buffer(4)]],\n"
        "    device atomic_uint *meta [[buffer(5)]],\n"
        "    uint r [[thread_position_in_grid]])\n"
        "{\n"
        "    if (r >= p.n_build) return;\n"
        "    if (atomic_load_explicit(&meta[0], memory_order_relaxed) != 0u) return;\n"
        "    uint k = build_keys[r];\n"
        "    if (k == EMPTY_KEY) return;\n"
        "    uint h = hash_u32(k);\n"
        "    uint part = h >> (32u - p.p_bits);\n"
        "    uint cap = p_cap[part];\n"
        "    if (cap == 0u) return;\n"
        "    ulong base = ulong(p_ht_off[part]) * 2u;\n"
        "    uint mask = cap - 1u;\n"
        "    uint s = h & mask;\n"
        "    for (uint step = 0u; step < cap; step++) {\n"
        "        if (atomic_load_explicit(&meta[0], memory_order_relaxed) != 0u) return;\n"
        "        uint exp = EMPTY_KEY;\n"
        "        bool won = false;\n"
        "        do {\n"
        "            if (atomic_compare_exchange_weak_explicit(\n"
        "                    &part_ht[base + ulong(s) * 2u], &exp, k,\n"
        "                    memory_order_relaxed, memory_order_relaxed)) {\n"
        "                won = true;\n"
        "                break;\n"
        "            }\n"
        "        } while (exp == EMPTY_KEY);\n"
        "        if (won) {\n"
        "            atomic_store_explicit(&part_ht[base + ulong(s) * 2u + 1u], r, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (exp == k) {\n"
        "            atomic_store_explicit(&meta[0], 1u, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        s = (s + 1u) & mask;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void olap_jp_s_hist(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *probe_keys [[buffer(1)]],\n"
        "    device uint *th [[buffer(2)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup atomic_uint h[256];\n"
        "    atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint shift = 32u - p.p_bits;\n"
        "    uint total_n = p.s_end - p.s_start;\n"
        "    uint base = tgid * 4096u;\n"
        "    uint end = min(base + 4096u, total_n);\n"
        "    for (uint i = base + lid; i < end; i += 256u) {\n"
        "        uint part = hash_u32(probe_keys[p.s_start + i]) >> shift;\n"
        "        atomic_fetch_add_explicit(&h[part], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < p.p_count) {\n"
        "        th[tgid * p.p_count + lid] = atomic_load_explicit(&h[lid], memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void olap_jp_s_scan_chunks(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device uint *th [[buffer(1)]],\n"
        "    device uint *cs [[buffer(2)]],\n"
        "    uint ch [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    if (lid >= p.p_count) return;\n"
        "    uint t0 = ch * p.tpc;\n"
        "    uint t1 = min(t0 + p.tpc, p.num_tiles);\n"
        "    uint run = 0u;\n"
        "    for (uint t = t0; t < t1; t++) {\n"
        "        uint idx = t * p.p_count + lid;\n"
        "        uint c = th[idx];\n"
        "        th[idx] = run;\n"
        "        run += c;\n"
        "    }\n"
        "    cs[ch * p.p_count + lid] = run;\n"
        "}\n"
        "\n"
        "kernel void olap_jp_s_scan_global(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device uint *cs [[buffer(1)]],\n"
        "    device uint *boff [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint sum = 0u;\n"
        "    if (lid < p.p_count) {\n"
        "        for (uint ch = 0u; ch < p.num_chunks; ch++) {\n"
        "            uint idx = ch * p.p_count + lid;\n"
        "            uint c = cs[idx];\n"
        "            cs[idx] = sum;\n"
        "            sum += c;\n"
        "        }\n"
        "    }\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint pre = simd_prefix_exclusive_sum(sum);\n"
        "    threadgroup uint st[8];\n"
        "    if (ln == 31u) st[sg] = pre + sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "        uint xp = simd_prefix_exclusive_sum(x);\n"
        "        if (ln < 8u) st[ln] = xp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < p.p_count) boff[lid] = st[sg] + pre;\n"
        "    if (lid == p.p_count - 1u) boff[p.p_count] = st[sg] + pre + sum;\n"
        "}\n"
        "\n"
        "// In-TG Coalesced Burst Scatter: sorts each 1024-row sub-tile by\n"
        "// partition inside 10.5 KiB TG RAM, then flushes contiguous bursts\n"
        "// into separate s_k[] and s_idx[] arrays (100% coalesced DRAM writes!).\n"
        "kernel void olap_jp_s_scatter(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *probe_keys [[buffer(1)]],\n"
        "    device const uint *th [[buffer(2)]],\n"
        "    device const uint *cs [[buffer(3)]],\n"
        "    device const uint *boff [[buffer(4)]],\n"
        "    device uint *s_k [[buffer(5)]],\n"
        "    device uint *s_idx [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint total_n = p.s_end - p.s_start;\n"
        "    uint base = tgid * 4096u;\n"
        "    if (base >= total_n) return;\n"
        "    uint end = min(base + 4096u, total_n);\n"
        "    uint ch = tgid / p.tpc;\n"
        "    uint shift = 32u - p.p_bits;\n"
        "    uint P = p.p_count;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint g_off[256];\n"
        "    threadgroup atomic_uint tg_cnt[256];\n"
        "    threadgroup uint tg_off[256];\n"
        "    threadgroup uint st[8];\n"
        "    threadgroup uint tg_k[1024];\n"
        "    threadgroup uint tg_i[1024];\n"
        "    threadgroup uchar tg_p[1024];\n"
        "    if (lid < P) {\n"
        "        g_off[lid] = boff[lid] + cs[ch * P + lid] + th[tgid * P + lid];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint sub = 0u; sub < 4u; sub++) {\n"
        "        uint sb = base + sub * 1024u;\n"
        "        if (sb >= end) break;\n"
        "        uint se = min(sb + 1024u, end);\n"
        "        uint sn = se - sb;\n"
        "        if (lid < P) atomic_store_explicit(&tg_cnt[lid], 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint rk[4], ri[4], rp[4], rpos[4];\n"
        "        for (uint w = 0u; w < 4u; w++) {\n"
        "            uint loc = w * 256u + lid;\n"
        "            if (loc < sn) {\n"
        "                uint gidx = p.s_start + sb + loc;\n"
        "                uint k = probe_keys[gidx];\n"
        "                uint part = hash_u32(k) >> shift;\n"
        "                rk[w] = k; ri[w] = gidx; rp[w] = part;\n"
        "                rpos[w] = atomic_fetch_add_explicit(&tg_cnt[part], 1u, memory_order_relaxed);\n"
        "            } else {\n"
        "                rk[w] = 0u; ri[w] = 0u; rp[w] = 256u; rpos[w] = 0u;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint c = (lid < P) ? atomic_load_explicit(&tg_cnt[lid], memory_order_relaxed) : 0u;\n"
        "        uint pre = simd_prefix_exclusive_sum(c);\n"
        "        if (ln == 31u) st[sg] = pre + c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) st[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < P) tg_off[lid] = st[sg] + pre;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint w = 0u; w < 4u; w++) {\n"
        "            if (rp[w] < P) {\n"
        "                uint dst = tg_off[rp[w]] + rpos[w];\n"
        "                tg_k[dst] = rk[w];\n"
        "                tg_i[dst] = ri[w];\n"
        "                tg_p[dst] = uchar(rp[w]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint w = 0u; w < 4u; w++) {\n"
        "            uint loc = w * 256u + lid;\n"
        "            if (loc < sn) {\n"
        "                uint part = uint(tg_p[loc]);\n"
        "                uint dst = g_off[part] + (loc - tg_off[part]);\n"
        "                s_k[dst] = tg_k[loc];\n"
        "                s_idx[dst] = tg_i[loc];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < P) g_off[lid] += c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// L2-hot partitioned probe: reads ONLY s_k[] (4B/row instead of 8B/row!).\n"
        "kernel void olap_jp_probe_l2(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *s_k [[buffer(1)]],\n"
        "    device const uint *p_ht_off [[buffer(2)]],\n"
        "    device const uint *p_cap [[buffer(3)]],\n"
        "    device const uint *part_ht [[buffer(4)]],\n"
        "    device const uint *meta [[buffer(5)]],\n"
        "    device uint *tmp_match [[buffer(6)]],\n"
        "    device ulong *tile_cnt [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    if (meta[0] != 0u) {\n"
        "        if (lid == 0u) tile_cnt[tgid] = 0ull;\n"
        "        return;\n"
        "    }\n"
        "    uint total_n = p.s_end - p.s_start;\n"
        "    uint tile_off = tgid * 4096u;\n"
        "    uint shift = 32u - p.p_bits;\n"
        "    uint has_spec = meta[1];\n"
        "    uint spec_idx = meta[2];\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint loc = 0u;\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint rel = tile_off + w * 256u + lid;\n"
        "        if (rel < total_n) {\n"
        "            uint k = s_k[rel];\n"
        "            uint bidx = 0u;\n"
        "            bool hit = false;\n"
        "            if (k == EMPTY_KEY) {\n"
        "                if (has_spec != 0u) { bidx = spec_idx; hit = true; }\n"
        "            } else {\n"
        "                uint h = hash_u32(k);\n"
        "                uint part = h >> shift;\n"
        "                uint cap = p_cap[part];\n"
        "                if (cap != 0u) {\n"
        "                    device const uint *ht = part_ht + ulong(p_ht_off[part]) * 2u;\n"
        "                    uint mask = cap - 1u;\n"
        "                    uint s = h & mask;\n"
        "                    for (uint step = 0u; step < cap; step++) {\n"
        "                        uint cur = ht[ulong(s) * 2u];\n"
        "                        if (cur == k) { bidx = ht[ulong(s) * 2u + 1u]; hit = true; break; }\n"
        "                        if (cur == EMPTY_KEY) break;\n"
        "                        s = (s + 1u) & mask;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            tmp_match[rel] = hit ? (bidx + 1u) : 0u;\n"
        "            loc += hit ? 1u : 0u;\n"
        "        }\n"
        "    }\n"
        "    uint sg_tot = simd_sum(loc);\n"
        "    threadgroup uint s_sg[8];\n"
        "    if (ln == 0u) s_sg[sg] = sg_tot;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        uint t = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3] +\n"
        "                 s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7];\n"
        "        tile_cnt[tgid] = ulong(t);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void olap_jp_compact(\n"
        "    constant JoinP &p [[buffer(0)]],\n"
        "    device const uint *s_idx [[buffer(1)]],\n"
        "    device const uint *tmp_match [[buffer(2)]],\n"
        "    device const ulong *tile_off_in [[buffer(3)]],\n"
        "    device const ulong *chunk_off_in [[buffer(4)]],\n"
        "    device const ulong *total_in [[buffer(5)]],\n"
        "    device uint *out_build [[buffer(6)]],\n"
        "    device uint *out_probe [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    ulong base_out = chunk_off_in[tgid >> 8] + tile_off_in[tgid];\n"
        "    ulong next_out = (tgid + 1u < p.num_tiles)\n"
        "                         ? (chunk_off_in[(tgid + 1u) >> 8] + tile_off_in[tgid + 1u])\n"
        "                         : total_in[0];\n"
        "    if (base_out == next_out || base_out >= ulong(p.out_cap)) return;\n"
        "    uint total_n = p.s_end - p.s_start;\n"
        "    uint tile_off = tgid * 4096u;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint s_sg[9];\n"
        "    for (uint w = 0u; w < 16u && base_out < ulong(p.out_cap); w++) {\n"
        "        uint rel = tile_off + w * 256u + lid;\n"
        "        uint mv = (rel < total_n) ? tmp_match[rel] : 0u;\n"
        "        bool ok = (mv != 0u);\n"
        "        uint vote = uint(simd_vote::vote_t(simd_ballot(ok)));\n"
        "        if (ln == 0u) s_sg[sg] = popcount(vote);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) s_sg[ln] = xp;\n"
        "            if (ln == 7u) s_sg[8] = xp + x;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint wtot = s_sg[8];\n"
        "        if (ok) {\n"
        "            uint before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "            ulong dst = base_out + ulong(s_sg[sg] + popcount(vote & before));\n"
        "            if (dst < ulong(p.out_cap)) {\n"
        "                out_build[dst] = mv - 1u;\n"
        "                out_probe[dst] = s_idx[rel];\n"
        "            }\n"
        "        }\n"
        "        base_out += ulong(wtot);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Libraries & Compute Pipelines (ARC Cleanup on Fail)
// ---------------------------------------------------------------------------

typedef struct olap_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> filter_lib;
    id<MTLLibrary> gj_lib;

    // Filter & scan & filter_agg
    id<MTLComputePipelineState> filter_count;
    id<MTLComputePipelineState> scan_chunks;
    id<MTLComputePipelineState> scan_global;
    id<MTLComputePipelineState> filter_scatter;
    id<MTLComputePipelineState> filter_agg_pass1;
    id<MTLComputePipelineState> filter_agg_final;

    // Group-agg (dense TG256 + TG1k + TG4k + partitioned dense + sort/segmented hash)
    id<MTLComputePipelineState> group_dense_acc_tg256;
    id<MTLComputePipelineState> group_dense_acc_tg;
    id<MTLComputePipelineState> group_dense_acc_tg4k;
    id<MTLComputePipelineState> group_dense_merge;
    id<MTLComputePipelineState> gd_p_hist;
    id<MTLComputePipelineState> gd_p_scan_chunks;
    id<MTLComputePipelineState> gd_p_scan_global;
    id<MTLComputePipelineState> gd_p_scatter;
    id<MTLComputePipelineState> gd_p_reduce;
    id<MTLComputePipelineState> gd_p_merge;
    id<MTLComputePipelineState> rkv_copy_in;
    id<MTLComputePipelineState> rkv_hist;
    id<MTLComputePipelineState> rkv_scan_chunks;
    id<MTLComputePipelineState> rkv_scan_global;
    id<MTLComputePipelineState> rkv_scatter;
    id<MTLComputePipelineState> seg_count;
    id<MTLComputePipelineState> seg_starts;
    id<MTLComputePipelineState> group_dense_zero_out;
    id<MTLComputePipelineState> seg_reduce;

    // Hash-join (flat + CSR fallback + L2-hot radix partitioned)
    id<MTLComputePipelineState> join_flat_init;
    id<MTLComputePipelineState> join_flat_build;
    id<MTLComputePipelineState> join_csr_zero;
    id<MTLComputePipelineState> join_csr_count;
    id<MTLComputePipelineState> join_csr_prep;
    id<MTLComputePipelineState> join_csr_scatter;
    id<MTLComputePipelineState> scan_chunks_u64;
    id<MTLComputePipelineState> scan_global_u64;
    id<MTLComputePipelineState> join_probe_count;
    id<MTLComputePipelineState> join_probe_scatter;
    id<MTLComputePipelineState> jp_r_hist;
    id<MTLComputePipelineState> jp_r_plan;
    id<MTLComputePipelineState> jp_ht_init;
    id<MTLComputePipelineState> jp_r_build;
    id<MTLComputePipelineState> jp_s_hist;
    id<MTLComputePipelineState> jp_s_scan_chunks;
    id<MTLComputePipelineState> jp_s_scan_global;
    id<MTLComputePipelineState> jp_s_scatter;
    id<MTLComputePipelineState> jp_probe_l2;
    id<MTLComputePipelineState> jp_compact;

    struct olap_gpu_cache *next;
} olap_gpu_cache;

static pthread_mutex_t g_olap_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static olap_gpu_cache *g_olap_cache_head = NULL;

static void clear_olap_cache(olap_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->dev = nil;
    c->filter_lib = nil;
    c->gj_lib = nil;
    c->filter_count = nil;
    c->scan_chunks = nil;
    c->scan_global = nil;
    c->filter_scatter = nil;
    c->filter_agg_pass1 = nil;
    c->filter_agg_final = nil;
    c->group_dense_acc_tg256 = nil;
    c->group_dense_acc_tg = nil;
    c->group_dense_acc_tg4k = nil;
    c->group_dense_merge = nil;
    c->gd_p_hist = nil;
    c->gd_p_scan_chunks = nil;
    c->gd_p_scan_global = nil;
    c->gd_p_scatter = nil;
    c->gd_p_reduce = nil;
    c->gd_p_merge = nil;
    c->rkv_copy_in = nil;
    c->rkv_hist = nil;
    c->rkv_scan_chunks = nil;
    c->rkv_scan_global = nil;
    c->rkv_scatter = nil;
    c->seg_count = nil;
    c->seg_starts = nil;
    c->group_dense_zero_out = nil;
    c->seg_reduce = nil;
    c->join_flat_init = nil;
    c->join_flat_build = nil;
    c->join_csr_zero = nil;
    c->join_csr_count = nil;
    c->join_csr_prep = nil;
    c->join_csr_scatter = nil;
    c->scan_chunks_u64 = nil;
    c->scan_global_u64 = nil;
    c->join_probe_count = nil;
    c->join_probe_scatter = nil;
    c->jp_r_hist = nil;
    c->jp_r_plan = nil;
    c->jp_ht_init = nil;
    c->jp_r_build = nil;
    c->jp_s_hist = nil;
    c->jp_s_scan_chunks = nil;
    c->jp_s_scan_global = nil;
    c->jp_s_scatter = nil;
    c->jp_probe_l2 = nil;
    c->jp_compact = nil;
}

static id<MTLComputePipelineState> load_olap_pso(id<MTLDevice> dev,
                                                 id<MTLLibrary> lib,
                                                 const char *name, char *msg,
                                                 size_t msg_sz)
{
    NSString *ns = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "missing Metal olap function %s", name);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal PSO %s failed: %s", name,
                     err != nil ? err.localizedDescription.UTF8String : "?");
        }
        return nil;
    }
    return pso;
}

static olap_gpu_cache *get_olap_cache(id<MTLDevice> dev, char *msg,
                                      size_t msg_sz)
{
    pthread_mutex_lock(&g_olap_cache_lock);
    for (olap_gpu_cache *c = g_olap_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_olap_cache_lock);
            return c;
        }
    }

    olap_gpu_cache *node = (olap_gpu_cache *)calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of host memory");
        pthread_mutex_unlock(&g_olap_cache_lock);
        return NULL;
    }
    node->dev = dev;

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_2;

    NSError *err = nil;
    node->filter_lib = [dev newLibraryWithSource:olap_filter_metal_source()
                                         options:opts
                                           error:&err];
    if (node->filter_lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal olap filter compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String : "?");
        }
        clear_olap_cache(node);
        free(node);
        pthread_mutex_unlock(&g_olap_cache_lock);
        return NULL;
    }

    err = nil;
    node->gj_lib = [dev newLibraryWithSource:olap_group_join_metal_source()
                                     options:opts
                                       error:&err];
    if (node->gj_lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal olap group/join compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String : "?");
        }
        clear_olap_cache(node);
        free(node);
        pthread_mutex_unlock(&g_olap_cache_lock);
        return NULL;
    }

    int ok = 1;
#define LOAD_PSO(lib, field, fname)                                            \
    do {                                                                       \
        if (ok) {                                                              \
            node->field = load_olap_pso(dev, node->lib, fname, msg, msg_sz);   \
            if (node->field == nil) {                                          \
                ok = 0;                                                        \
            }                                                                  \
        }                                                                      \
    } while (0)

    LOAD_PSO(filter_lib, filter_count, "olap_filter_count");
    LOAD_PSO(filter_lib, scan_chunks, "olap_scan_chunks");
    LOAD_PSO(filter_lib, scan_global, "olap_scan_global");
    LOAD_PSO(filter_lib, filter_scatter, "olap_filter_scatter");
    LOAD_PSO(filter_lib, filter_agg_pass1, "olap_filter_agg_pass1");
    LOAD_PSO(filter_lib, filter_agg_final, "olap_filter_agg_final");

    LOAD_PSO(gj_lib, group_dense_acc_tg256, "olap_group_dense_acc_tg256");
    LOAD_PSO(gj_lib, group_dense_acc_tg, "olap_group_dense_acc_tg");
    LOAD_PSO(gj_lib, group_dense_acc_tg4k, "olap_group_dense_acc_tg4k");
    LOAD_PSO(gj_lib, group_dense_merge, "olap_group_dense_merge");
    LOAD_PSO(gj_lib, gd_p_hist, "olap_gd_p_hist");
    LOAD_PSO(gj_lib, gd_p_scan_chunks, "olap_gd_p_scan_chunks");
    LOAD_PSO(gj_lib, gd_p_scan_global, "olap_gd_p_scan_global");
    LOAD_PSO(gj_lib, gd_p_scatter, "olap_gd_p_scatter");
    LOAD_PSO(gj_lib, gd_p_reduce, "olap_gd_p_reduce");
    LOAD_PSO(gj_lib, gd_p_merge, "olap_gd_p_merge");
    LOAD_PSO(gj_lib, rkv_copy_in, "olap_rkv_copy_in");
    LOAD_PSO(gj_lib, rkv_hist, "olap_rkv_hist");
    LOAD_PSO(gj_lib, rkv_scan_chunks, "olap_rkv_scan_chunks");
    LOAD_PSO(gj_lib, rkv_scan_global, "olap_rkv_scan_global");
    LOAD_PSO(gj_lib, rkv_scatter, "olap_rkv_scatter");
    LOAD_PSO(gj_lib, seg_count, "olap_seg_count");
    LOAD_PSO(gj_lib, seg_starts, "olap_seg_starts");
    LOAD_PSO(gj_lib, group_dense_zero_out, "olap_group_dense_zero_out");
    LOAD_PSO(gj_lib, seg_reduce, "olap_seg_reduce");

    LOAD_PSO(gj_lib, join_flat_init, "olap_join_flat_init");
    LOAD_PSO(gj_lib, join_flat_build, "olap_join_flat_build");
    LOAD_PSO(gj_lib, join_csr_zero, "olap_join_csr_zero");
    LOAD_PSO(gj_lib, join_csr_count, "olap_join_csr_count");
    LOAD_PSO(gj_lib, join_csr_prep, "olap_join_csr_prep");
    LOAD_PSO(gj_lib, join_csr_scatter, "olap_join_csr_scatter");
    LOAD_PSO(gj_lib, scan_chunks_u64, "olap_scan_chunks_u64");
    LOAD_PSO(gj_lib, scan_global_u64, "olap_scan_global_u64");
    LOAD_PSO(gj_lib, join_probe_count, "olap_join_probe_count");
    LOAD_PSO(gj_lib, join_probe_scatter, "olap_join_probe_scatter");
    LOAD_PSO(gj_lib, jp_r_hist, "olap_jp_r_hist");
    LOAD_PSO(gj_lib, jp_r_plan, "olap_jp_r_plan");
    LOAD_PSO(gj_lib, jp_ht_init, "olap_jp_ht_init");
    LOAD_PSO(gj_lib, jp_r_build, "olap_jp_r_build");
    LOAD_PSO(gj_lib, jp_s_hist, "olap_jp_s_hist");
    LOAD_PSO(gj_lib, jp_s_scan_chunks, "olap_jp_s_scan_chunks");
    LOAD_PSO(gj_lib, jp_s_scan_global, "olap_jp_s_scan_global");
    LOAD_PSO(gj_lib, jp_s_scatter, "olap_jp_s_scatter");
    LOAD_PSO(gj_lib, jp_probe_l2, "olap_jp_probe_l2");
    LOAD_PSO(gj_lib, jp_compact, "olap_jp_compact");
#undef LOAD_PSO

    if (!ok) {
        clear_olap_cache(node);
        free(node);
        pthread_mutex_unlock(&g_olap_cache_lock);
        return NULL;
    }

    node->next = g_olap_cache_head;
    g_olap_cache_head = node;
    pthread_mutex_unlock(&g_olap_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Callbacks, Zero Races)
// ---------------------------------------------------------------------------

@interface BmOlapScratch : NSObject
@property(nonatomic, strong) id<MTLBuffer> privBuf;
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmOlapScratch
@end

@interface BmOlapScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmOlapScratch *> *_slots;
}
- (instancetype)init;
- (BmOlapScratch *)borrowForDevice:(id<MTLDevice>)dev bytes:(size_t)bytes;
- (void)recycle:(BmOlapScratch *)sc;
@end

@implementation BmOlapScratchPool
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

- (BmOlapScratch *)borrowForDevice:(id<MTLDevice>)dev bytes:(size_t)bytes
{
    BmOlapScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmOlapScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmOlapScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    if (bytes > 0u && (sc.privBuf == nil || sc.privBuf.length < bytes)) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        sc.privBuf = [dev newBufferWithLength:alloc_b
                                      options:MTLResourceStorageModePrivate];
        if (sc.privBuf == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmOlapScratch *)sc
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
// Packed 256B-Aligned Scratch Layouts (Single Source of Truth, max(grid_a, b))
// ---------------------------------------------------------------------------

typedef struct olap_filter_layout {
    uint32_t num_tiles;
    uint32_t num_chunks;
    size_t off_bitmask;
    size_t off_tile_cnt;
    size_t off_chunk_sum;
    size_t off_sink_cnt;
    size_t off_sink_out;
    size_t total;
} olap_filter_layout;

static olap_filter_layout make_filter_layout(uint32_t n)
{
    olap_filter_layout l = {0};
    uint32_t nt = (n + OLAP_FILTER_TILE - 1u) / OLAP_FILTER_TILE;
    if (nt < 1u) nt = 1u;
    uint32_t nc = (nt + 255u) / 256u;
    if (nc < 1u) nc = 1u;
    l.num_tiles = nt;
    l.num_chunks = nc;
    size_t off = 0u;
    l.off_bitmask = off;
    off += align256((size_t)nt * 128u * sizeof(uint32_t));
    l.off_tile_cnt = off;
    off += align256((size_t)nt * sizeof(uint32_t));
    l.off_chunk_sum = off;
    off += align256((size_t)nc * sizeof(uint32_t));
    l.off_sink_cnt = off;
    off += 256u;
    l.off_sink_out = off;
    off += 256u;
    l.total = off;
    return l;
}

typedef struct olap_filter_agg_layout {
    uint32_t num_tgs;
    size_t off_parts;
    size_t total;
} olap_filter_agg_layout;

static olap_filter_agg_layout make_filter_agg_layout(uint32_t n)
{
    olap_filter_agg_layout l = {0};
    uint32_t want = (n + 4095u) / 4096u;
    if (want < 1u) want = 1u;
    if (want > 256u) want = 256u;
    l.num_tgs = want;
    l.off_parts = 0u;
    l.total = align256((size_t)want * 64u);
    return l;
}

typedef struct olap_group_dense_layout {
    uint32_t replicas;   // Path A: num_tgs; Path B: sub_k
    uint32_t num_tgs;    // Path A: num_tgs; Path B: p_count * sub_k
    uint32_t p_bits;
    uint32_t p_count;
    uint32_t sort_tiles;
    uint32_t sort_chunks;
    uint32_t sort_tpc;
    int use_tg;          // 1 = Path A (G <= 1024), 0 = Path B (1024 < G <= 262144)
    size_t off_th;
    size_t off_cs;
    size_t off_boff;
    size_t off_kv;
    size_t off_cnt;
    size_t off_sum;
    size_t off_min;
    size_t off_max;
    size_t off_sink;
    size_t total;
} olap_group_dense_layout;

static olap_group_dense_layout make_group_dense_layout(uint32_t n, uint32_t G,
                                                       int can_tg4k)
{
    olap_group_dense_layout l = {0};
    if (G <= 256u) {
        l.use_tg = 3;
        uint32_t ntgs = (n + 2047u) / 2048u;
        if (ntgs < 1u) ntgs = 1u;
        if (ntgs > 160u) ntgs = 160u;
        l.replicas = ntgs;
        l.num_tgs = ntgs;
        size_t slots = (size_t)ntgs * (size_t)G;
        size_t off = 0u;
        l.off_cnt = off;
        off += align256(slots * sizeof(uint32_t));
        l.off_sum = off;
        off += align256(slots * sizeof(uint64_t));
        l.off_min = off;
        off += align256(slots * sizeof(uint32_t));
        l.off_max = off;
        off += align256(slots * sizeof(uint32_t));
        l.off_sink = off;
        off += 256u;
        l.total = off;
        return l;
    }
    if (G <= 1024u) {
        l.use_tg = 1;
        uint32_t ntgs = (n + 3071u) / 3072u;
        if (ntgs < 1u) ntgs = 1u;
        if (ntgs > 120u) ntgs = 120u;
        l.replicas = ntgs;
        l.num_tgs = ntgs;
        size_t slots = (size_t)ntgs * (size_t)G;
        size_t off = 0u;
        l.off_cnt = off;
        off += align256(slots * sizeof(uint32_t));
        l.off_sum = off;
        off += align256(slots * sizeof(uint64_t));
        l.off_min = off;
        off += align256(slots * sizeof(uint32_t));
        l.off_max = off;
        off += align256(slots * sizeof(uint32_t));
        l.off_sink = off;
        off += 256u;
        l.total = off;
        return l;
    }
    if (G <= 4096u && can_tg4k) {
        l.use_tg = 2;
        uint32_t ntgs = (n + 5119u) / 5120u;
        if (ntgs < 1u) ntgs = 1u;
        if (ntgs > 80u) ntgs = 80u;
        l.replicas = ntgs;
        l.num_tgs = ntgs;
        size_t slots = (size_t)ntgs * (size_t)G;
        size_t off = 0u;
        l.off_cnt = off;
        off += align256(slots * sizeof(uint32_t));
        l.off_sum = off;
        off += align256(slots * sizeof(uint64_t));
        l.off_min = off;
        off += align256(slots * sizeof(uint32_t));
        l.off_max = off;
        off += align256(slots * sizeof(uint32_t));
        l.off_sink = off;
        off += 256u;
        l.total = off;
        return l;
    }

    l.use_tg = 0;
    uint32_t pbits = (G <= 8192u) ? 7u : 8u;
    uint32_t pcnt = 1u << pbits;
    uint32_t sub_k = (G <= 8192u) ? 8u : ((G <= 65536u) ? 4u : 2u);
    if (n <= 4096u) sub_k = 1u;
    uint32_t nt = (n + 4095u) / 4096u;
    if (nt < 1u) nt = 1u;
    uint32_t tpc = 64u;
    uint32_t nc = (nt + tpc - 1u) / tpc;
    if (nc < 1u) nc = 1u;

    l.p_bits = pbits;
    l.p_count = pcnt;
    l.replicas = sub_k;
    l.num_tgs = pcnt * sub_k;
    l.sort_tiles = nt;
    l.sort_chunks = nc;
    l.sort_tpc = tpc;

    size_t slots = (size_t)sub_k * (size_t)G;
    size_t off = 0u;
    l.off_th = off;
    off += align256((size_t)nt * (size_t)pcnt * sizeof(uint32_t));
    l.off_cs = off;
    off += align256((size_t)nc * (size_t)pcnt * sizeof(uint32_t));
    l.off_boff = off;
    off += align256(((size_t)pcnt + 1u) * sizeof(uint32_t));
    l.off_kv = off;
    off += align256((size_t)(n > 0u ? n : 1u) * 2u * sizeof(uint32_t));
    l.off_cnt = off;
    off += align256(slots * sizeof(uint32_t));
    l.off_sum = off;
    off += align256(slots * sizeof(uint64_t));
    l.off_min = off;
    off += align256(slots * sizeof(uint32_t));
    l.off_max = off;
    off += align256(slots * sizeof(uint32_t));
    l.off_sink = off;
    off += 256u;
    l.total = off;
    return l;
}

typedef struct olap_group_hash_layout {
    uint32_t sort_tiles;
    uint32_t sort_chunks;
    uint32_t sort_tpc;
    uint32_t seg_tiles;
    uint32_t seg_chunks;
    uint32_t max_out_g;
    size_t off_n_buf;
    size_t off_act_cnt;
    size_t off_ak0;
    size_t off_as0;
    size_t off_ak1;
    size_t off_as1;
    size_t off_th;
    size_t off_cs;
    size_t off_boff;
    size_t off_seg_cnt;
    size_t off_seg_chunk;
    size_t off_sink;
    size_t total;
} olap_group_hash_layout;

static olap_group_hash_layout make_group_hash_layout(uint32_t n,
                                                     uint32_t num_groups)
{
    olap_group_hash_layout l = {0};
    uint32_t m = n > 0u ? n : 1u;
    uint32_t stiles = (m + 1023u) / 1024u;
    if (stiles < 1u) stiles = 1u;
    uint32_t stpc = 64u;
    uint32_t schunks = (stiles + stpc - 1u) / stpc;
    if (schunks < 1u) schunks = 1u;
    uint32_t segt = (m + 4095u) / 4096u;
    if (segt < 1u) segt = 1u;
    uint32_t segc = (segt + 255u) / 256u;
    if (segc < 1u) segc = 1u;
    uint32_t max_g = (n < num_groups) ? n : num_groups;
    if (max_g < 1u) max_g = 1u;

    l.sort_tiles = stiles;
    l.sort_chunks = schunks;
    l.sort_tpc = stpc;
    l.seg_tiles = segt;
    l.seg_chunks = segc;
    l.max_out_g = max_g;

    size_t m1 = (size_t)m + 1u;
    size_t off = 0u;
    l.off_n_buf = off;
    off += 256u;
    l.off_act_cnt = off;
    off += 256u;
    l.off_ak0 = off;
    off += align256(m1 * sizeof(uint32_t));
    l.off_as0 = off;
    off += align256(m1 * sizeof(uint32_t));
    l.off_ak1 = off;
    off += align256(m1 * sizeof(uint32_t));
    l.off_as1 = off;
    off += align256(m1 * sizeof(uint32_t));
    l.off_th = off;
    off += align256((size_t)stiles * 256u * sizeof(uint32_t));
    l.off_cs = off;
    off += align256((size_t)schunks * 256u * sizeof(uint32_t));
    l.off_boff = off;
    off += align256(256u * sizeof(uint32_t));
    l.off_seg_cnt = off;
    off += align256((size_t)segt * sizeof(uint32_t));
    l.off_seg_chunk = off;
    off += align256((size_t)segc * sizeof(uint32_t));
    l.off_sink = off;
    off += 256u;
    l.total = off;
    return l;
}

typedef struct olap_join_flat_layout {
    uint32_t flat_cap;
    uint32_t csr_cap;
    uint32_t csr_chunks;
    uint32_t num_tiles;
    uint32_t num_chunks;
    size_t off_ht;
    size_t off_meta;
    size_t off_csr_cnt;
    size_t off_csr_chunk;
    size_t off_csr_tot;
    size_t off_csr_off;
    size_t off_csr_cur;
    size_t off_csr_kv;
    size_t off_tmp_match;
    size_t off_tile_cnt;
    size_t off_chunk_sum;
    size_t off_sink_cnt;
    size_t off_sink_out;
    size_t total;
} olap_join_flat_layout;

static olap_join_flat_layout make_join_flat_layout(uint32_t n_build,
                                                   uint32_t probe_len)
{
    olap_join_flat_layout l = {0};
    uint32_t fcap =
        n_build > 0u ? next_pow2_u32(n_build < 32u ? 64u : n_build * 2u) : 64u;
    uint32_t ccap =
        n_build > 0u ? next_pow2_u32(n_build < 32u ? 64u : n_build) : 64u;
    uint32_t cch = (ccap + 255u) / 256u;
    if (cch < 1u) cch = 1u;
    uint32_t nt = (probe_len + OLAP_JOIN_TILE - 1u) / OLAP_JOIN_TILE;
    if (nt < 1u) nt = 1u;
    uint32_t nc = (nt + 255u) / 256u;
    if (nc < 1u) nc = 1u;

    l.flat_cap = fcap;
    l.csr_cap = ccap;
    l.csr_chunks = cch;
    l.num_tiles = nt;
    l.num_chunks = nc;

    size_t off = 0u;
    l.off_ht = off;
    off += align256((size_t)fcap * 2u * sizeof(uint32_t));
    l.off_meta = off;
    off += 256u;
    l.off_csr_cnt = off;
    off += align256(((size_t)ccap + 1u) * sizeof(uint32_t));
    l.off_csr_chunk = off;
    off += align256((size_t)cch * sizeof(uint32_t));
    l.off_csr_tot = off;
    off += 256u;
    l.off_csr_off = off;
    off += align256(((size_t)ccap + 1u) * sizeof(uint32_t));
    l.off_csr_cur = off;
    off += align256((size_t)ccap * sizeof(uint32_t));
    l.off_csr_kv = off;
    off += align256((size_t)(n_build > 0u ? n_build : 1u) * 2u * sizeof(uint32_t));
    l.off_tmp_match = off;
    off += align256((size_t)(probe_len > 0u ? probe_len : 1u) * sizeof(uint32_t));
    // Size tile_cnt and chunk_sum to exact 64-bit counts.
    l.off_tile_cnt = off;
    off += align256((size_t)nt * sizeof(uint64_t));
    l.off_chunk_sum = off;
    off += align256((size_t)nc * sizeof(uint64_t));
    l.off_sink_cnt = off;
    off += 256u;
    l.off_sink_out = off;
    off += 256u;
    l.total = off;
    return l;
}

typedef struct olap_join_part_build_layout {
    uint32_t p_bits;
    uint32_t p_count;
    uint32_t ht_slots; // total allocated uint2 slots
    size_t off_meta;
    size_t off_r_cnt;
    size_t off_p_ht_off;
    size_t off_p_cap;
    size_t off_part_ht;
    size_t total;
} olap_join_part_build_layout;

static olap_join_part_build_layout make_join_part_build_layout(uint32_t n_build)
{
    olap_join_part_build_layout l = {0};
    uint32_t pbits = (n_build > 4194304u) ? 7u : 6u; // 64 or 128 partitions
    uint32_t pc = 1u << pbits;
    // Worst-case sum of next_pow2(1.5*c + 1) across P partitions is <= 3.5*n + 16*P.
    uint32_t slots = next_pow2_u32(n_build) * 4u;
    if (slots < n_build * 3u + pc * 32u) {
        slots = n_build * 4u + pc * 32u;
    }
    l.p_bits = pbits;
    l.p_count = pc;
    l.ht_slots = slots;

    size_t off = 0u;
    l.off_meta = off;
    off += 256u;
    l.off_r_cnt = off;
    off += align256((size_t)pc * sizeof(uint32_t));
    l.off_p_ht_off = off;
    off += align256(((size_t)pc + 1u) * sizeof(uint32_t));
    l.off_p_cap = off;
    off += align256((size_t)pc * sizeof(uint32_t));
    l.off_part_ht = off;
    off += align256((size_t)slots * 2u * sizeof(uint32_t));
    l.total = off;
    return l;
}

typedef struct olap_join_part_probe_layout {
    uint32_t num_tiles;
    uint32_t num_chunks;
    uint32_t tpc;
    uint32_t p_count;
    size_t off_th;
    size_t off_cs;
    size_t off_boff;
    size_t off_s_k;
    size_t off_s_idx;
    size_t off_tmp_match;
    size_t off_tile_cnt;
    size_t off_chunk_sum;
    size_t off_sink_cnt;
    size_t total;
} olap_join_part_probe_layout;

static olap_join_part_probe_layout make_join_part_probe_layout(uint32_t probe_len,
                                                               uint32_t p_count)
{
    olap_join_part_probe_layout l = {0};
    uint32_t nt = (probe_len + OLAP_JOIN_TILE - 1u) / OLAP_JOIN_TILE;
    if (nt < 1u) nt = 1u;
    uint32_t tpc = 64u;
    uint32_t nc_radix = (nt + tpc - 1u) / tpc;
    if (nc_radix < 1u) nc_radix = 1u;
    uint32_t nc_u64 = (nt + 255u) / 256u;
    if (nc_u64 < 1u) nc_u64 = 1u;
    // Multi-grid sizing rule: size chunk_sum to max(nc_radix, nc_u64).
    uint32_t nc_max = nc_radix > nc_u64 ? nc_radix : nc_u64;

    l.num_tiles = nt;
    l.num_chunks = nc_radix;
    l.tpc = tpc;
    l.p_count = p_count;

    size_t plen = (size_t)(probe_len > 0u ? probe_len : 1u);
    size_t off = 0u;
    l.off_th = off;
    off += align256((size_t)nt * (size_t)p_count * sizeof(uint32_t));
    l.off_cs = off;
    off += align256((size_t)nc_radix * (size_t)p_count * sizeof(uint32_t));
    l.off_boff = off;
    off += align256(((size_t)p_count + 1u) * sizeof(uint32_t));
    l.off_s_k = off;
    off += align256(plen * sizeof(uint32_t));
    l.off_s_idx = off;
    off += align256(plen * sizeof(uint32_t));
    l.off_tmp_match = off;
    off += align256(plen * sizeof(uint32_t));
    l.off_tile_cnt = off;
    off += align256((size_t)nt * sizeof(uint64_t));
    l.off_chunk_sum = off;
    off += align256((size_t)nc_max * sizeof(uint64_t));
    l.off_sink_cnt = off;
    off += 256u;
    l.total = off;
    return l;
}

// ---------------------------------------------------------------------------
// bm_gpu_olap Handle, Spin-Wait, & Key-Aware 128B-Aligned Hetero Tracker
// ---------------------------------------------------------------------------

typedef struct olap_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
} olap_hetero_track;

// Track slots: 0=filter_u32, 1=filter_f32, 2=group_agg, 3=hash_join, 4=filter_agg
#define OLAP_TRACK_COUNT 5

struct bm_gpu_olap {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    bm_olap_mode mode;
    float pinned_split;

    olap_gpu_cache *cache;
    BmOlapScratch *exec_scratch;
    BmOlapScratchPool *encode_pool;

    // Read-only placeholder for NULL optional INPUT slots ONLY (never bound writable!)
    id<MTLBuffer> ro_dummy_buf;
    // Host-readable shared buffer for scalar readbacks (counts, agg_result)
    id<MTLBuffer> shared_small;
    // Host-readable shared buffer for HETERO shared immutable hash-join build table
    id<MTLBuffer> shared_build;
    // Reusable host-side scratch for HETERO CPU partial outputs (zero mmap churn)
    void *cpu_tmp;
    size_t cpu_tmp_cap;

    olap_hetero_track track[OLAP_TRACK_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_olap *eng, id<MTLCommandBuffer> cb,
                                 uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + OLAP_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_olap *eng,
                                        id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        return BM_OK;
    }
    uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    return wait_event_spin(eng, cb, sig);
}

static bm_status ensure_exec_scratch_locked(bm_gpu_olap *eng, size_t bytes)
{
    if (bytes == 0u) return BM_OK;
    if (eng->exec_scratch == nil) {
        eng->exec_scratch = [[BmOlapScratch alloc] init];
    }
    if (eng->exec_scratch.privBuf == nil ||
        eng->exec_scratch.privBuf.length < bytes) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        eng->exec_scratch.privBuf =
            [eng->dev newBufferWithLength:alloc_b
                                  options:MTLResourceStorageModePrivate];
        if (eng->exec_scratch.privBuf == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static bm_status ensure_shared_buf_locked(bm_gpu_olap *eng,
                                          id<MTLBuffer> __strong *slot,
                                          size_t bytes)
{
    if (bytes == 0u) return BM_OK;
    if (*slot == nil || (*slot).length < bytes) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        *slot = [eng->dev newBufferWithLength:alloc_b
                                      options:MTLResourceStorageModeShared];
        if (*slot == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static bm_status ensure_cpu_tmp_locked(bm_gpu_olap *eng, size_t bytes)
{
    if (bytes == 0u) return BM_OK;
    if (eng->cpu_tmp == NULL || eng->cpu_tmp_cap < bytes) {
        size_t alloc_b = align256(bytes < 4096u ? 4096u : bytes);
        void *p = NULL;
        if (posix_memalign(&p, 128u, alloc_b) != 0 || p == NULL) {
            return BM_ERR_MEMORY;
        }
        free(eng->cpu_tmp);
        eng->cpu_tmp = p;
        eng->cpu_tmp_cap = alloc_b;
    }
    return BM_OK;
}

static uint32_t cacheline_step_u32(size_t item_bytes)
{
    size_t rem = item_bytes & 127u;
    if (rem == 0u) {
        return 1u;
    }
    size_t a = 128u, b = rem;
    while (b != 0u) {
        size_t t = a % b;
        a = b;
        b = t;
    }
    return (uint32_t)(128u / a);
}

static double default_hetero_frac(int kind)
{
    if (kind == 0 || kind == 1) return 0.78; // Filter compaction
    if (kind == 2) return 0.72;              // GROUP BY hash-agg
    if (kind == 3) return 0.88;              // Hash-join
    return 0.80;                             // Fused filter-agg
}

// Strict 128-byte cache-line aligned split with aligned max_g clamp.
static uint32_t choose_split_aligned(const bm_gpu_olap *eng, int kind,
                                     uint64_t key, uint32_t total,
                                     uint32_t step)
{
    if (step == 0u) step = 1u;
    if (total <= step) {
        return 0u;
    }
    uint32_t min_g = step;
    uint32_t max_g = ((total - step) / step) * step;
    if (max_g < min_g) {
        return 0u;
    }
    double frac = (eng->pinned_split > 0.0f)
                      ? (double)eng->pinned_split
                      : ((eng->track[kind].key == key &&
                          eng->track[kind].gpu_frac > 0.0)
                             ? eng->track[kind].gpu_frac
                             : default_hetero_frac(kind));
    uint32_t g = (uint32_t)(frac * (double)total + 0.5);
    if (step > 1u) {
        g = ((g + step / 2u) / step) * step;
    }
    if (g < min_g) g = min_g;
    if (g > max_g) g = max_g;
    return g;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * OLAP_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = OLAP_HETERO_RATE_WEIGHT * cur +
                (1.0 - OLAP_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > OLAP_HETERO_OH_CAP_NS) return;
    double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / OLAP_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = OLAP_HETERO_RATE_WEIGHT * cur +
                (1.0 - OLAP_HETERO_RATE_WEIGHT) * (*slot);
    }
}

// Shape-key-aware calibration wait on calls 0..3 for ALL BM_OLAP_HETERO ops.
static inline int want_hetero_cal_wait(const bm_gpu_olap *eng, int kind,
                                       uint64_t key, const double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) return 1;
    return eng->pinned_split == 0.0f &&
           (eng->track[kind].key != key || eng->track[kind].calls < 4u);
}

static void record_hetero_timing(bm_gpu_olap *eng, int kind, uint64_t key,
                                 uint32_t total, uint32_t gpu_n, uint32_t cpu_n,
                                 int had_ts, id<MTLCommandBuffer> cb,
                                 uint64_t t_commit, uint64_t t_cpu0,
                                 uint64_t t_cpu1, uint64_t t_wake,
                                 double *gpu_ns_out)
{
    olap_hetero_track *tr = &eng->track[kind];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_frac = default_hetero_frac(kind);
    }
    tr->calls++;
    uint64_t cpu_ns = t_cpu1 > t_cpu0 ? (t_cpu1 - t_cpu0) : 1ull;
    if (cpu_n > 0u) {
        update_rate(&tr->cpu_rate, (double)cpu_n, cpu_ns);
    }
    if (had_ts) {
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        double gpu_ns_d = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = gpu_ns_d;
        }
        uint64_t gpu_ns = gpu_ns_d > 0.0 ? (uint64_t)(gpu_ns_d + 0.5) : 0ull;
        if (gpu_ns > 0ull && gpu_n > 0u) {
            update_rate(&tr->gpu_rate, (double)gpu_n, gpu_ns);
            uint64_t gs_ns = host_sec_ns(gs);
            uint64_t ge_ns = host_sec_ns(ge);
            if (gs_ns > t_commit) {
                update_latency(&tr->gpu_launch_ns, gs_ns - t_commit);
            }
            if (t_wake > ge_ns) {
                update_latency(&tr->gpu_wake_ns, t_wake - ge_ns);
            }
        }
    }
    if (eng->pinned_split == 0.0f && tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
        double num = (double)total / tr->cpu_rate - oh;
        double den = (1.0 / tr->gpu_rate) + (1.0 / tr->cpu_rate);
        double f = (num / den) / (double)total;
        if (f < OLAP_HETERO_MIN_FRAC) f = OLAP_HETERO_MIN_FRAC;
        if (f > OLAP_HETERO_MAX_FRAC) f = OLAP_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > OLAP_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
}

bm_status bm_gpu_olap_create(void *device, void *queue, bm_olap_mode mode,
                             bm_gpu_olap **out, char *message,
                             size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_olap_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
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
            set_msg(message, message_size, "no default Metal device");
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
    olap_gpu_cache *cache = get_olap_cache(dev, message, message_size);
    if (cache == NULL) {
        return BM_ERR_METAL;
    }
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    id<MTLBuffer> ro_dummy =
        [dev newBufferWithLength:256u options:MTLResourceStorageModePrivate];
    BmOlapScratchPool *pool = [[BmOlapScratchPool alloc] init];
    if (ev == nil || ro_dummy == nil || pool == nil) {
        set_msg(message, message_size, "failed to allocate Metal olap handle");
        return BM_ERR_METAL;
    }

    bm_gpu_olap *eng = (bm_gpu_olap *)calloc(1u, sizeof *eng);
    if (eng == NULL) {
        set_msg(message, message_size, "out of host memory");
        return BM_ERR_MEMORY;
    }
    eng->dev = dev;
    eng->queue = q;
    eng->event = ev;
    eng->mode = mode;
    eng->cache = cache;
    eng->encode_pool = pool;
    eng->ro_dummy_buf = ro_dummy;
    pthread_mutex_init(&eng->lock, NULL);
    *out = eng;
    return BM_OK;
}

void bm_gpu_olap_free(bm_gpu_olap *eng)
{
    if (eng == NULL) {
        return;
    }
    pthread_mutex_destroy(&eng->lock);
    eng->dev = nil;
    eng->queue = nil;
    eng->event = nil;
    eng->exec_scratch = nil;
    eng->encode_pool = nil;
    eng->ro_dummy_buf = nil;
    eng->shared_small = nil;
    eng->shared_build = nil;
    free(eng->cpu_tmp);
    eng->cpu_tmp = NULL;
    eng->cpu_tmp_cap = 0u;
    free(eng);
}

bm_status bm_gpu_olap_set_split(bm_gpu_olap *eng, float gpu_frac)
{
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->pinned_split = gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB Encoders (Shared by _encode and Blocking GPU/HETERO)
// ---------------------------------------------------------------------------

static bm_status encode_filter_range_cb(
    bm_gpu_olap *eng, id<MTLCommandBuffer> cb, const gpu_filter_params *fp_in,
    id<MTLBuffer> col_buf, size_t col_off, id<MTLBuffer> col2_buf,
    size_t col2_off, id<MTLBuffer> mask_buf, size_t mask_off,
    id<MTLBuffer> out_idx_buf, size_t out_idx_off, id<MTLBuffer> out_val_buf,
    size_t out_val_off, id<MTLBuffer> count_buf, size_t count_off,
    id<MTLBuffer> priv_buf, const olap_filter_layout *lay)
{
    if (!pso_supports_tg(eng->cache->filter_count, 256u) ||
        !pso_supports_tg(eng->cache->scan_chunks, 256u) ||
        !pso_supports_tg(eng->cache->scan_global, 256u) ||
        !pso_supports_tg(eng->cache->filter_scatter, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    gpu_filter_params fp = *fp_in;
    fp.num_tiles = lay->num_tiles;
    fp.num_chunks = lay->num_chunks;

    id<MTLBuffer> c2_src = (col2_buf != nil) ? col2_buf : eng->ro_dummy_buf;
    size_t c2_off = (col2_buf != nil) ? col2_off : 0u;
    id<MTLBuffer> mk_src = (mask_buf != nil) ? mask_buf : eng->ro_dummy_buf;
    size_t mk_off = (mask_buf != nil) ? mask_off : 0u;
    id<MTLBuffer> oi_dst = (out_idx_buf != nil) ? out_idx_buf : priv_buf;
    size_t oi_off = (out_idx_buf != nil) ? out_idx_off : lay->off_sink_out;
    id<MTLBuffer> ov_dst = (out_val_buf != nil) ? out_val_buf : priv_buf;
    size_t ov_off = (out_val_buf != nil) ? out_val_off : lay->off_sink_out;
    id<MTLBuffer> cnt_dst = (count_buf != nil) ? count_buf : priv_buf;
    size_t cnt_off = (count_buf != nil) ? count_off : lay->off_sink_cnt;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    [enc setComputePipelineState:eng->cache->filter_count];
    [enc setBytes:&fp length:sizeof fp atIndex:0];
    [enc setBuffer:col_buf offset:col_off atIndex:1];
    [enc setBuffer:c2_src offset:c2_off atIndex:2];
    [enc setBuffer:mk_src offset:mk_off atIndex:3];
    [enc setBuffer:priv_buf offset:lay->off_bitmask atIndex:4];
    [enc setBuffer:priv_buf offset:lay->off_tile_cnt atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(lay->num_tiles, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    uint32_t dims[4] = {lay->num_tiles, lay->num_chunks, 0u, 0u};
    [enc setComputePipelineState:eng->cache->scan_chunks];
    [enc setBytes:dims length:sizeof dims atIndex:0];
    [enc setBuffer:priv_buf offset:lay->off_tile_cnt atIndex:1];
    [enc setBuffer:priv_buf offset:lay->off_chunk_sum atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(lay->num_chunks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc setComputePipelineState:eng->cache->scan_global];
    [enc setBytes:dims length:sizeof dims atIndex:0];
    [enc setBuffer:priv_buf offset:lay->off_chunk_sum atIndex:1];
    [enc setBuffer:cnt_dst offset:cnt_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc setComputePipelineState:eng->cache->filter_scatter];
    [enc setBytes:&fp length:sizeof fp atIndex:0];
    [enc setBuffer:col_buf offset:col_off atIndex:1];
    [enc setBuffer:priv_buf offset:lay->off_bitmask atIndex:2];
    [enc setBuffer:priv_buf offset:lay->off_tile_cnt atIndex:3];
    [enc setBuffer:priv_buf offset:lay->off_chunk_sum atIndex:4];
    [enc setBuffer:cnt_dst offset:cnt_off atIndex:5];
    [enc setBuffer:oi_dst offset:oi_off atIndex:6];
    [enc setBuffer:ov_dst offset:ov_off atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(lay->num_tiles, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_filter_agg_range_cb(
    bm_gpu_olap *eng, id<MTLCommandBuffer> cb,
    const bm_olap_filter_agg_desc *desc, uint32_t r_start, uint32_t r_end,
    id<MTLBuffer> col_a_buf, size_t col_a_off, id<MTLBuffer> col_b_buf,
    size_t col_b_off, id<MTLBuffer> val_buf, size_t val_off,
    id<MTLBuffer> out_buf, size_t out_off, id<MTLBuffer> priv_buf,
    const olap_filter_agg_layout *lay)
{
    if (!pso_supports_tg(eng->cache->filter_agg_pass1, 256u) ||
        !pso_supports_tg(eng->cache->filter_agg_final, 32u)) {
        return BM_ERR_UNSUPPORTED;
    }
    gpu_filter_agg_params fp = {0};
    fp.r_start = r_start;
    fp.r_end = r_end;
    fp.num_tgs = lay->num_tgs;
    fp.pred_dtype = (desc->pred_dtype == BM_OLAP_F32) ? 0u : 1u;
    fp.val_dtype = (desc->val_dtype == BM_OLAP_F32) ? 0u : 1u;
    fp.cmp_a = (uint32_t)desc->cmp_a;
    if (desc->pred_dtype == BM_OLAP_F32) {
        memcpy(&fp.lo_a_bits, &desc->lo_a_f32, 4u);
        memcpy(&fp.hi_a_bits, &desc->hi_a_f32, 4u);
        memcpy(&fp.lo_b_bits, &desc->lo_b_f32, 4u);
        memcpy(&fp.hi_b_bits, &desc->hi_b_f32, 4u);
    } else {
        fp.lo_a_bits = desc->lo_a_u32;
        fp.hi_a_bits = desc->hi_a_u32;
        fp.lo_b_bits = desc->lo_b_u32;
        fp.hi_b_bits = desc->hi_b_u32;
    }
    fp.has_col_b = desc->has_col_b;
    fp.cmp_b = (uint32_t)desc->cmp_b;
    fp.has_val = (val_buf != nil) ? 1u : 0u;

    id<MTLBuffer> cb_src =
        (desc->has_col_b != 0u && col_b_buf != nil) ? col_b_buf : eng->ro_dummy_buf;
    size_t cb_off = (desc->has_col_b != 0u && col_b_buf != nil) ? col_b_off : 0u;
    id<MTLBuffer> v_src = (val_buf != nil) ? val_buf : col_a_buf;
    size_t v_off = (val_buf != nil) ? val_off : col_a_off;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    [enc setComputePipelineState:eng->cache->filter_agg_pass1];
    [enc setBytes:&fp length:sizeof fp atIndex:0];
    [enc setBuffer:col_a_buf offset:col_a_off atIndex:1];
    [enc setBuffer:cb_src offset:cb_off atIndex:2];
    [enc setBuffer:v_src offset:v_off atIndex:3];
    [enc setBuffer:priv_buf offset:lay->off_parts atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(lay->num_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc setComputePipelineState:eng->cache->filter_agg_final];
    [enc setBytes:&fp length:sizeof fp atIndex:0];
    [enc setBuffer:priv_buf offset:lay->off_parts atIndex:1];
    [enc setBuffer:out_buf offset:out_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32u, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_group_dense_range_cb(
    bm_gpu_olap *eng, id<MTLCommandBuffer> cb, const bm_olap_group_desc *desc,
    uint32_t r_start, uint32_t r_end, id<MTLBuffer> keys_buf, size_t keys_off,
    id<MTLBuffer> val_buf, size_t val_off, id<MTLBuffer> out_keys_buf,
    size_t out_keys_off, id<MTLBuffer> out_count_buf, size_t out_count_off,
    id<MTLBuffer> out_sum_buf, size_t out_sum_off, id<MTLBuffer> out_min_buf,
    size_t out_min_off, id<MTLBuffer> out_max_buf, size_t out_max_off,
    id<MTLBuffer> n_groups_buf, size_t n_groups_off, id<MTLBuffer> priv_buf,
    const olap_group_dense_layout *lay)
{
    if (lay->use_tg == 3) {
        if (!pso_supports_tg(eng->cache->group_dense_acc_tg256, 256u) ||
            !pso_supports_tg(eng->cache->group_dense_merge, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
    } else if (lay->use_tg == 1) {
        if (!pso_supports_tg(eng->cache->group_dense_acc_tg, 256u) ||
            !pso_supports_tg(eng->cache->group_dense_merge, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
    } else if (lay->use_tg == 2) {
        if (!pso_supports_tg(eng->cache->group_dense_acc_tg4k, 1024u) ||
            !pso_supports_tg(eng->cache->group_dense_merge, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
    } else {
        if (!pso_supports_tg(eng->cache->gd_p_hist, 256u) ||
            !pso_supports_tg(eng->cache->gd_p_scan_chunks, 256u) ||
            !pso_supports_tg(eng->cache->gd_p_scan_global, 256u) ||
            !pso_supports_tg(eng->cache->gd_p_scatter, 256u) ||
            !pso_supports_tg(eng->cache->gd_p_reduce, 256u) ||
            !pso_supports_tg(eng->cache->gd_p_merge, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
    }

    gpu_group_params gp = {0};
    gp.r_start = r_start;
    gp.r_end = r_end;
    gp.num_groups = desc->num_groups;
    gp.val_dtype = (desc->val_dtype == BM_OLAP_F32) ? 0u : 1u;
    gp.replicas = lay->replicas;
    gp.num_tgs = lay->num_tgs;
    gp.has_out_keys = (out_keys_buf != nil) ? 1u : 0u;
    gp.has_out_count = (out_count_buf != nil) ? 1u : 0u;
    gp.has_out_sum = (out_sum_buf != nil) ? 1u : 0u;
    gp.has_out_min = (out_min_buf != nil) ? 1u : 0u;
    gp.has_out_max = (out_max_buf != nil) ? 1u : 0u;
    gp.has_n_groups = (n_groups_buf != nil) ? 1u : 0u;
    gp.sort_tiles = lay->sort_tiles;
    gp.sort_chunks = lay->sort_chunks;
    gp.sort_tpc = lay->sort_tpc;
    gp.p_bits = lay->p_bits;
    gp.p_count = lay->p_count;

    id<MTLBuffer> ok_dst = (out_keys_buf != nil) ? out_keys_buf : priv_buf;
    size_t ok_off = (out_keys_buf != nil) ? out_keys_off : lay->off_sink;
    id<MTLBuffer> oc_dst = (out_count_buf != nil) ? out_count_buf : priv_buf;
    size_t oc_off = (out_count_buf != nil) ? out_count_off : lay->off_sink;
    id<MTLBuffer> os_dst = (out_sum_buf != nil) ? out_sum_buf : priv_buf;
    size_t os_off = (out_sum_buf != nil) ? out_sum_off : lay->off_sink;
    id<MTLBuffer> omn_dst = (out_min_buf != nil) ? out_min_buf : priv_buf;
    size_t omn_off = (out_min_buf != nil) ? out_min_off : lay->off_sink;
    id<MTLBuffer> omx_dst = (out_max_buf != nil) ? out_max_buf : priv_buf;
    size_t omx_off = (out_max_buf != nil) ? out_max_off : lay->off_sink;
    id<MTLBuffer> ng_dst = (n_groups_buf != nil) ? n_groups_buf : priv_buf;
    size_t ng_off = (n_groups_buf != nil) ? n_groups_off : lay->off_sink;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    uint32_t merge_tgs = (desc->num_groups + 255u) / 256u;
    if (lay->use_tg != 0) {
        id<MTLComputePipelineState> apso =
            (lay->use_tg == 3) ? eng->cache->group_dense_acc_tg256
                               : ((lay->use_tg == 2)
                                      ? eng->cache->group_dense_acc_tg4k
                                      : eng->cache->group_dense_acc_tg);
        uint32_t atg = (lay->use_tg == 2) ? 1024u : 256u;
        [enc setComputePipelineState:apso];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:keys_buf offset:keys_off atIndex:1];
        [enc setBuffer:val_buf offset:val_off atIndex:2];
        [enc setBuffer:priv_buf offset:lay->off_cnt atIndex:3];
        [enc setBuffer:priv_buf offset:lay->off_sum atIndex:4];
        [enc setBuffer:priv_buf offset:lay->off_min atIndex:5];
        [enc setBuffer:priv_buf offset:lay->off_max atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(lay->num_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(atg, 1, 1)];

        [enc setComputePipelineState:eng->cache->group_dense_merge];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:priv_buf offset:lay->off_cnt atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_sum atIndex:2];
        [enc setBuffer:priv_buf offset:lay->off_min atIndex:3];
        [enc setBuffer:priv_buf offset:lay->off_max atIndex:4];
        [enc setBuffer:ok_dst offset:ok_off atIndex:5];
        [enc setBuffer:oc_dst offset:oc_off atIndex:6];
        [enc setBuffer:os_dst offset:os_off atIndex:7];
        [enc setBuffer:omn_dst offset:omn_off atIndex:8];
        [enc setBuffer:omx_dst offset:omx_off atIndex:9];
        [enc setBuffer:ng_dst offset:ng_off atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(merge_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    } else {
        [enc setComputePipelineState:eng->cache->gd_p_hist];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:keys_buf offset:keys_off atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_th atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        [enc setComputePipelineState:eng->cache->gd_p_scan_chunks];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:priv_buf offset:lay->off_th atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_cs atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_chunks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        [enc setComputePipelineState:eng->cache->gd_p_scan_global];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:priv_buf offset:lay->off_cs atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_boff atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        [enc setComputePipelineState:eng->cache->gd_p_scatter];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:keys_buf offset:keys_off atIndex:1];
        [enc setBuffer:val_buf offset:val_off atIndex:2];
        [enc setBuffer:priv_buf offset:lay->off_th atIndex:3];
        [enc setBuffer:priv_buf offset:lay->off_cs atIndex:4];
        [enc setBuffer:priv_buf offset:lay->off_boff atIndex:5];
        [enc setBuffer:priv_buf offset:lay->off_kv atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        [enc setComputePipelineState:eng->cache->gd_p_reduce];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:priv_buf offset:lay->off_kv atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_boff atIndex:2];
        [enc setBuffer:priv_buf offset:lay->off_cnt atIndex:3];
        [enc setBuffer:priv_buf offset:lay->off_sum atIndex:4];
        [enc setBuffer:priv_buf offset:lay->off_min atIndex:5];
        [enc setBuffer:priv_buf offset:lay->off_max atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(lay->num_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        [enc setComputePipelineState:eng->cache->gd_p_merge];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:priv_buf offset:lay->off_boff atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_cnt atIndex:2];
        [enc setBuffer:priv_buf offset:lay->off_sum atIndex:3];
        [enc setBuffer:priv_buf offset:lay->off_min atIndex:4];
        [enc setBuffer:priv_buf offset:lay->off_max atIndex:5];
        [enc setBuffer:ok_dst offset:ok_off atIndex:6];
        [enc setBuffer:oc_dst offset:oc_off atIndex:7];
        [enc setBuffer:os_dst offset:os_off atIndex:8];
        [enc setBuffer:omn_dst offset:omn_off atIndex:9];
        [enc setBuffer:omx_dst offset:omx_off atIndex:10];
        [enc setBuffer:ng_dst offset:ng_off atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(merge_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_group_hash_range_cb(
    bm_gpu_olap *eng, id<MTLCommandBuffer> cb, const bm_olap_group_desc *desc,
    uint32_t r_start, uint32_t r_end, int dense_scatter,
    id<MTLBuffer> keys_buf, size_t keys_off, id<MTLBuffer> val_buf,
    size_t val_off, id<MTLBuffer> out_keys_buf, size_t out_keys_off,
    id<MTLBuffer> out_count_buf, size_t out_count_off,
    id<MTLBuffer> out_sum_buf, size_t out_sum_off, id<MTLBuffer> out_min_buf,
    size_t out_min_off, id<MTLBuffer> out_max_buf, size_t out_max_off,
    id<MTLBuffer> n_groups_buf, size_t n_groups_off, id<MTLBuffer> priv_buf,
    const olap_group_hash_layout *lay)
{
    if (!pso_supports_tg(eng->cache->rkv_copy_in, 256u) ||
        !pso_supports_tg(eng->cache->rkv_hist, 256u) ||
        !pso_supports_tg(eng->cache->rkv_scan_chunks, 256u) ||
        !pso_supports_tg(eng->cache->rkv_scan_global, 256u) ||
        !pso_supports_tg(eng->cache->rkv_scatter, 256u) ||
        !pso_supports_tg(eng->cache->seg_count, 256u) ||
        !pso_supports_tg(eng->cache->scan_chunks, 256u) ||
        !pso_supports_tg(eng->cache->scan_global, 256u) ||
        !pso_supports_tg(eng->cache->seg_starts, 256u) ||
        !pso_supports_tg(eng->cache->group_dense_zero_out, 256u) ||
        !pso_supports_tg(eng->cache->seg_reduce, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    if (dense_scatter) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit == nil) return BM_ERR_METAL;
        [blit fillBuffer:priv_buf range:NSMakeRange(lay->off_n_buf, 4u) value:0];
        [blit endEncoding];
    }

    gpu_group_params gp = {0};
    gp.r_start = r_start;
    gp.r_end = r_end;
    gp.num_groups = desc->num_groups;
    gp.val_dtype = (desc->val_dtype == BM_OLAP_F32) ? 0u : 1u;
    gp.has_out_keys = (out_keys_buf != nil) ? 1u : 0u;
    gp.has_out_count = (out_count_buf != nil) ? 1u : 0u;
    gp.has_out_sum = (out_sum_buf != nil) ? 1u : 0u;
    gp.has_out_min = (out_min_buf != nil) ? 1u : 0u;
    gp.has_out_max = (out_max_buf != nil) ? 1u : 0u;
    gp.has_n_groups = (n_groups_buf != nil) ? 1u : 0u;
    gp.sort_tiles = lay->sort_tiles;
    gp.sort_chunks = lay->sort_chunks;
    gp.sort_tpc = lay->sort_tpc;
    gp.seg_tiles = lay->seg_tiles;
    gp.dense_scatter = dense_scatter ? 1u : 0u;

    id<MTLBuffer> ok_dst = (out_keys_buf != nil) ? out_keys_buf : priv_buf;
    size_t ok_off = (out_keys_buf != nil) ? out_keys_off : lay->off_sink;
    id<MTLBuffer> oc_dst = (out_count_buf != nil) ? out_count_buf : priv_buf;
    size_t oc_off = (out_count_buf != nil) ? out_count_off : lay->off_sink;
    id<MTLBuffer> os_dst = (out_sum_buf != nil) ? out_sum_buf : priv_buf;
    size_t os_off = (out_sum_buf != nil) ? out_sum_off : lay->off_sink;
    id<MTLBuffer> omn_dst = (out_min_buf != nil) ? out_min_buf : priv_buf;
    size_t omn_off = (out_min_buf != nil) ? out_min_off : lay->off_sink;
    id<MTLBuffer> omx_dst = (out_max_buf != nil) ? out_max_buf : priv_buf;
    size_t omx_off = (out_max_buf != nil) ? out_max_off : lay->off_sink;
    id<MTLBuffer> ng_dst = (n_groups_buf != nil) ? n_groups_buf : priv_buf;
    size_t ng_off = (n_groups_buf != nil) ? n_groups_off : lay->off_sink;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    uint32_t len = r_end - r_start;
    uint32_t cp_tgs = (len + 255u) / 256u;
    if (cp_tgs < 1u) cp_tgs = 1u;
    [enc setComputePipelineState:eng->cache->rkv_copy_in];
    [enc setBytes:&gp length:sizeof gp atIndex:0];
    [enc setBuffer:keys_buf offset:keys_off atIndex:1];
    [enc setBuffer:val_buf offset:val_off atIndex:2];
    [enc setBuffer:priv_buf offset:lay->off_ak0 atIndex:3];
    [enc setBuffer:priv_buf offset:lay->off_as0 atIndex:4];
    [enc setBuffer:priv_buf offset:lay->off_n_buf atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(cp_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    // 4-pass 8-bit KV radix sort (0, 8, 16, 24) -> sorted result in (ak0, as0).
    for (uint32_t pass = 0u; pass < 4u; pass++) {
        gp.sort_shift = pass * 8u;
        size_t ik = (pass & 1u) ? lay->off_ak1 : lay->off_ak0;
        size_t iv = (pass & 1u) ? lay->off_as1 : lay->off_as0;
        size_t ok = (pass & 1u) ? lay->off_ak0 : lay->off_ak1;
        size_t ov = (pass & 1u) ? lay->off_as0 : lay->off_as1;

        [enc setComputePipelineState:eng->cache->rkv_hist];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:priv_buf offset:ik atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_n_buf atIndex:2];
        [enc setBuffer:priv_buf offset:lay->off_th atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        [enc setComputePipelineState:eng->cache->rkv_scan_chunks];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:priv_buf offset:lay->off_th atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_cs atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_chunks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        [enc setComputePipelineState:eng->cache->rkv_scan_global];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:priv_buf offset:lay->off_cs atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_boff atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        [enc setComputePipelineState:eng->cache->rkv_scatter];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:priv_buf offset:ik atIndex:1];
        [enc setBuffer:priv_buf offset:iv atIndex:2];
        [enc setBuffer:priv_buf offset:lay->off_n_buf atIndex:3];
        [enc setBuffer:priv_buf offset:lay->off_th atIndex:4];
        [enc setBuffer:priv_buf offset:lay->off_cs atIndex:5];
        [enc setBuffer:priv_buf offset:lay->off_boff atIndex:6];
        [enc setBuffer:priv_buf offset:ok atIndex:7];
        [enc setBuffer:priv_buf offset:ov atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    }

    [enc setComputePipelineState:eng->cache->seg_count];
    [enc setBytes:&gp length:sizeof gp atIndex:0];
    [enc setBuffer:priv_buf offset:lay->off_ak0 atIndex:1];
    [enc setBuffer:priv_buf offset:lay->off_n_buf atIndex:2];
    [enc setBuffer:priv_buf offset:lay->off_seg_cnt atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(lay->seg_tiles, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    uint32_t sdims[4] = {lay->seg_tiles, lay->seg_chunks, 0u, 0u};
    [enc setComputePipelineState:eng->cache->scan_chunks];
    [enc setBytes:sdims length:sizeof sdims atIndex:0];
    [enc setBuffer:priv_buf offset:lay->off_seg_cnt atIndex:1];
    [enc setBuffer:priv_buf offset:lay->off_seg_chunk atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(lay->seg_chunks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc setComputePipelineState:eng->cache->scan_global];
    [enc setBytes:sdims length:sizeof sdims atIndex:0];
    [enc setBuffer:priv_buf offset:lay->off_seg_chunk atIndex:1];
    [enc setBuffer:priv_buf offset:lay->off_act_cnt atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    // Reuse off_ak1 (size >= len + 1 uints) as seg_start[0..D].
    [enc setComputePipelineState:eng->cache->seg_starts];
    [enc setBytes:&gp length:sizeof gp atIndex:0];
    [enc setBuffer:priv_buf offset:lay->off_ak0 atIndex:1];
    [enc setBuffer:priv_buf offset:lay->off_n_buf atIndex:2];
    [enc setBuffer:priv_buf offset:lay->off_seg_cnt atIndex:3];
    [enc setBuffer:priv_buf offset:lay->off_seg_chunk atIndex:4];
    [enc setBuffer:priv_buf offset:lay->off_act_cnt atIndex:5];
    [enc setBuffer:priv_buf offset:lay->off_ak1 atIndex:6];
    [enc setBuffer:ng_dst offset:ng_off atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(lay->seg_tiles, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    if (dense_scatter) {
        uint32_t z_tgs = (desc->num_groups + 255u) / 256u;
        [enc setComputePipelineState:eng->cache->group_dense_zero_out];
        [enc setBytes:&gp length:sizeof gp atIndex:0];
        [enc setBuffer:ok_dst offset:ok_off atIndex:1];
        [enc setBuffer:oc_dst offset:oc_off atIndex:2];
        [enc setBuffer:os_dst offset:os_off atIndex:3];
        [enc setBuffer:omn_dst offset:omn_off atIndex:4];
        [enc setBuffer:omx_dst offset:omx_off atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(z_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    }

    uint32_t red_tgs = (lay->max_out_g + 7u) / 8u;
    if (red_tgs < 1u) red_tgs = 1u;
    [enc setComputePipelineState:eng->cache->seg_reduce];
    [enc setBytes:&gp length:sizeof gp atIndex:0];
    [enc setBuffer:priv_buf offset:lay->off_ak0 atIndex:1];
    [enc setBuffer:priv_buf offset:lay->off_as0 atIndex:2];
    [enc setBuffer:priv_buf offset:lay->off_ak1 atIndex:3];
    [enc setBuffer:priv_buf offset:lay->off_act_cnt atIndex:4];
    [enc setBuffer:ok_dst offset:ok_off atIndex:5];
    [enc setBuffer:oc_dst offset:oc_off atIndex:6];
    [enc setBuffer:os_dst offset:os_off atIndex:7];
    [enc setBuffer:omn_dst offset:omn_off atIndex:8];
    [enc setBuffer:omx_dst offset:omx_off atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(red_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_join_flat_cb(
    bm_gpu_olap *eng, id<MTLCommandBuffer> cb, const bm_olap_join_desc *desc,
    uint32_t s_start, uint32_t s_end, uint32_t out_cap,
    id<MTLBuffer> build_buf, size_t build_off, id<MTLBuffer> probe_buf,
    size_t probe_off, id<MTLBuffer> out_build_buf, size_t out_build_off,
    id<MTLBuffer> out_probe_buf, size_t out_probe_off, id<MTLBuffer> count_buf,
    size_t count_off, id<MTLBuffer> priv_buf, const olap_join_flat_layout *lay,
    int do_build)
{
    if (!pso_supports_tg(eng->cache->join_flat_init, 256u) ||
        !pso_supports_tg(eng->cache->join_flat_build, 256u) ||
        !pso_supports_tg(eng->cache->join_csr_zero, 256u) ||
        !pso_supports_tg(eng->cache->join_csr_count, 256u) ||
        !pso_supports_tg(eng->cache->scan_chunks, 256u) ||
        !pso_supports_tg(eng->cache->scan_global, 256u) ||
        !pso_supports_tg(eng->cache->join_csr_prep, 256u) ||
        !pso_supports_tg(eng->cache->join_csr_scatter, 256u) ||
        !pso_supports_tg(eng->cache->join_probe_count, 256u) ||
        !pso_supports_tg(eng->cache->scan_chunks_u64, 256u) ||
        !pso_supports_tg(eng->cache->scan_global_u64, 32u) ||
        !pso_supports_tg(eng->cache->join_probe_scatter, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    gpu_join_params jp = {0};
    jp.n_build = desc->n_build;
    jp.s_start = s_start;
    jp.s_end = s_end;
    jp.out_cap = out_cap;
    jp.kind = (uint32_t)desc->kind;
    jp.flat_cap = lay->flat_cap;
    jp.csr_cap = lay->csr_cap;
    jp.num_tiles = lay->num_tiles;
    jp.num_chunks = lay->num_chunks;

    id<MTLBuffer> b_src =
        (desc->n_build > 0u && build_buf != nil) ? build_buf : eng->ro_dummy_buf;
    size_t b_off = (desc->n_build > 0u && build_buf != nil) ? build_off : 0u;
    id<MTLBuffer> ob_dst = (out_build_buf != nil) ? out_build_buf : priv_buf;
    size_t ob_off = (out_build_buf != nil) ? out_build_off : lay->off_sink_out;
    id<MTLBuffer> cnt_dst = (count_buf != nil) ? count_buf : priv_buf;
    size_t cnt_off = (count_buf != nil) ? count_off : lay->off_sink_cnt;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (do_build) {
        uint32_t init_tgs = (lay->flat_cap + 255u) / 256u;
        [enc setComputePipelineState:eng->cache->join_flat_init];
        [enc setBytes:&jp length:sizeof jp atIndex:0];
        [enc setBuffer:priv_buf offset:lay->off_ht atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_meta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(init_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        if (desc->n_build > 0u) {
            uint32_t b_tgs = (desc->n_build + 255u) / 256u;
            [enc setComputePipelineState:eng->cache->join_flat_build];
            [enc setBytes:&jp length:sizeof jp atIndex:0];
            [enc setBuffer:b_src offset:b_off atIndex:1];
            [enc setBuffer:priv_buf offset:lay->off_ht atIndex:2];
            [enc setBuffer:priv_buf offset:lay->off_meta atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(b_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

            uint32_t c_tgs = (lay->csr_cap + 1u + 255u) / 256u;
            [enc setComputePipelineState:eng->cache->join_csr_zero];
            [enc setBytes:&jp length:sizeof jp atIndex:0];
            [enc setBuffer:priv_buf offset:lay->off_meta atIndex:1];
            [enc setBuffer:priv_buf offset:lay->off_csr_cnt atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(c_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

            [enc setComputePipelineState:eng->cache->join_csr_count];
            [enc setBytes:&jp length:sizeof jp atIndex:0];
            [enc setBuffer:priv_buf offset:lay->off_meta atIndex:1];
            [enc setBuffer:b_src offset:b_off atIndex:2];
            [enc setBuffer:priv_buf offset:lay->off_csr_cnt atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(b_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

            uint32_t cdims[4] = {lay->csr_cap, lay->csr_chunks, 0u, 0u};
            [enc setComputePipelineState:eng->cache->scan_chunks];
            [enc setBytes:cdims length:sizeof cdims atIndex:0];
            [enc setBuffer:priv_buf offset:lay->off_csr_cnt atIndex:1];
            [enc setBuffer:priv_buf offset:lay->off_csr_chunk atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(lay->csr_chunks, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

            [enc setComputePipelineState:eng->cache->scan_global];
            [enc setBytes:cdims length:sizeof cdims atIndex:0];
            [enc setBuffer:priv_buf offset:lay->off_csr_chunk atIndex:1];
            [enc setBuffer:priv_buf offset:lay->off_csr_tot atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

            [enc setComputePipelineState:eng->cache->join_csr_prep];
            [enc setBytes:&jp length:sizeof jp atIndex:0];
            [enc setBuffer:priv_buf offset:lay->off_meta atIndex:1];
            [enc setBuffer:priv_buf offset:lay->off_csr_cnt atIndex:2];
            [enc setBuffer:priv_buf offset:lay->off_csr_chunk atIndex:3];
            [enc setBuffer:priv_buf offset:lay->off_csr_tot atIndex:4];
            [enc setBuffer:priv_buf offset:lay->off_csr_off atIndex:5];
            [enc setBuffer:priv_buf offset:lay->off_csr_cur atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(c_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

            [enc setComputePipelineState:eng->cache->join_csr_scatter];
            [enc setBytes:&jp length:sizeof jp atIndex:0];
            [enc setBuffer:priv_buf offset:lay->off_meta atIndex:1];
            [enc setBuffer:b_src offset:b_off atIndex:2];
            [enc setBuffer:priv_buf offset:lay->off_csr_cur atIndex:3];
            [enc setBuffer:priv_buf offset:lay->off_csr_kv atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(b_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
        }
    }

    if (s_end > s_start) {
        [enc setComputePipelineState:eng->cache->join_probe_count];
        [enc setBytes:&jp length:sizeof jp atIndex:0];
        [enc setBuffer:probe_buf offset:probe_off atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_ht atIndex:2];
        [enc setBuffer:priv_buf offset:lay->off_meta atIndex:3];
        [enc setBuffer:priv_buf offset:lay->off_csr_off atIndex:4];
        [enc setBuffer:priv_buf offset:lay->off_csr_kv atIndex:5];
        [enc setBuffer:priv_buf offset:lay->off_tmp_match atIndex:6];
        [enc setBuffer:priv_buf offset:lay->off_tile_cnt atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(lay->num_tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        uint32_t sdims[4] = {lay->num_tiles, lay->num_chunks, 0u, 0u};
        [enc setComputePipelineState:eng->cache->scan_chunks_u64];
        [enc setBytes:sdims length:sizeof sdims atIndex:0];
        [enc setBuffer:priv_buf offset:lay->off_tile_cnt atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_chunk_sum atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(lay->num_chunks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        [enc setComputePipelineState:eng->cache->scan_global_u64];
        [enc setBytes:sdims length:sizeof sdims atIndex:0];
        [enc setBuffer:priv_buf offset:lay->off_chunk_sum atIndex:1];
        [enc setBuffer:cnt_dst offset:cnt_off atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32u, 1, 1)];

        [enc setComputePipelineState:eng->cache->join_probe_scatter];
        [enc setBytes:&jp length:sizeof jp atIndex:0];
        [enc setBuffer:probe_buf offset:probe_off atIndex:1];
        [enc setBuffer:priv_buf offset:lay->off_meta atIndex:2];
        [enc setBuffer:priv_buf offset:lay->off_csr_off atIndex:3];
        [enc setBuffer:priv_buf offset:lay->off_csr_kv atIndex:4];
        [enc setBuffer:priv_buf offset:lay->off_tmp_match atIndex:5];
        [enc setBuffer:priv_buf offset:lay->off_tile_cnt atIndex:6];
        [enc setBuffer:priv_buf offset:lay->off_chunk_sum atIndex:7];
        [enc setBuffer:cnt_dst offset:cnt_off atIndex:8];
        [enc setBuffer:ob_dst offset:ob_off atIndex:9];
        [enc setBuffer:out_probe_buf offset:out_probe_off atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(lay->num_tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_join_part_build_cb(
    bm_gpu_olap *eng, id<MTLCommandBuffer> cb, uint32_t n_build,
    id<MTLBuffer> build_buf, size_t build_off, id<MTLBuffer> ht_buf,
    const olap_join_part_build_layout *bl)
{
    if (!pso_supports_tg(eng->cache->jp_r_hist, 256u) ||
        !pso_supports_tg(eng->cache->jp_r_plan, 32u) ||
        !pso_supports_tg(eng->cache->jp_ht_init, 256u) ||
        !pso_supports_tg(eng->cache->jp_r_build, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (blit == nil) return BM_ERR_METAL;
    [blit fillBuffer:ht_buf range:NSMakeRange(bl->off_meta, 32u) value:0];
    [blit fillBuffer:ht_buf
               range:NSMakeRange(bl->off_r_cnt,
                                 (size_t)bl->p_count * sizeof(uint32_t))
               value:0];
    [blit endEncoding];

    gpu_join_params jp = {0};
    jp.n_build = n_build;
    jp.flat_cap = bl->ht_slots;
    jp.p_bits = bl->p_bits;
    jp.p_count = bl->p_count;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    uint32_t h_tgs = (n_build + 4095u) / 4096u;
    [enc setComputePipelineState:eng->cache->jp_r_hist];
    [enc setBytes:&jp length:sizeof jp atIndex:0];
    [enc setBuffer:build_buf offset:build_off atIndex:1];
    [enc setBuffer:ht_buf offset:bl->off_r_cnt atIndex:2];
    [enc setBuffer:ht_buf offset:bl->off_meta atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(h_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc setComputePipelineState:eng->cache->jp_r_plan];
    [enc setBytes:&jp length:sizeof jp atIndex:0];
    [enc setBuffer:ht_buf offset:bl->off_r_cnt atIndex:1];
    [enc setBuffer:ht_buf offset:bl->off_p_ht_off atIndex:2];
    [enc setBuffer:ht_buf offset:bl->off_p_cap atIndex:3];
    [enc setBuffer:ht_buf offset:bl->off_meta atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32u, 1, 1)];

    uint32_t init_tgs = (bl->ht_slots + 255u) / 256u;
    [enc setComputePipelineState:eng->cache->jp_ht_init];
    [enc setBytes:&jp length:sizeof jp atIndex:0];
    [enc setBuffer:ht_buf offset:bl->off_p_ht_off atIndex:1];
    [enc setBuffer:ht_buf offset:bl->off_part_ht atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(init_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    uint32_t b_tgs = (n_build + 255u) / 256u;
    [enc setComputePipelineState:eng->cache->jp_r_build];
    [enc setBytes:&jp length:sizeof jp atIndex:0];
    [enc setBuffer:build_buf offset:build_off atIndex:1];
    [enc setBuffer:ht_buf offset:bl->off_p_ht_off atIndex:2];
    [enc setBuffer:ht_buf offset:bl->off_p_cap atIndex:3];
    [enc setBuffer:ht_buf offset:bl->off_part_ht atIndex:4];
    [enc setBuffer:ht_buf offset:bl->off_meta atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(b_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_join_part_probe_cb(
    bm_gpu_olap *eng, id<MTLCommandBuffer> cb, uint32_t n_build,
    uint32_t s_start, uint32_t s_end, uint32_t out_cap, id<MTLBuffer> probe_buf,
    size_t probe_off, id<MTLBuffer> ht_buf,
    const olap_join_part_build_layout *bl, id<MTLBuffer> out_build_buf,
    size_t out_build_off, id<MTLBuffer> out_probe_buf, size_t out_probe_off,
    id<MTLBuffer> count_buf, size_t count_off, id<MTLBuffer> priv_buf,
    const olap_join_part_probe_layout *pl)
{
    if (!pso_supports_tg(eng->cache->jp_s_hist, 256u) ||
        !pso_supports_tg(eng->cache->jp_s_scan_chunks, 256u) ||
        !pso_supports_tg(eng->cache->jp_s_scan_global, 256u) ||
        !pso_supports_tg(eng->cache->jp_s_scatter, 256u) ||
        !pso_supports_tg(eng->cache->jp_probe_l2, 256u) ||
        !pso_supports_tg(eng->cache->scan_chunks_u64, 256u) ||
        !pso_supports_tg(eng->cache->scan_global_u64, 32u) ||
        !pso_supports_tg(eng->cache->jp_compact, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    gpu_join_params jp = {0};
    jp.n_build = n_build;
    jp.s_start = s_start;
    jp.s_end = s_end;
    jp.out_cap = out_cap;
    jp.kind = (uint32_t)BM_OLAP_JOIN_INNER;
    jp.flat_cap = bl->ht_slots;
    jp.num_tiles = pl->num_tiles;
    jp.num_chunks = pl->num_chunks;
    jp.p_bits = bl->p_bits;
    jp.p_count = bl->p_count;
    jp.tpc = pl->tpc;

    id<MTLBuffer> cnt_dst = (count_buf != nil) ? count_buf : priv_buf;
    size_t cnt_off = (count_buf != nil) ? count_off : pl->off_sink_cnt;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    [enc setComputePipelineState:eng->cache->jp_s_hist];
    [enc setBytes:&jp length:sizeof jp atIndex:0];
    [enc setBuffer:probe_buf offset:probe_off atIndex:1];
    [enc setBuffer:priv_buf offset:pl->off_th atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(pl->num_tiles, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc setComputePipelineState:eng->cache->jp_s_scan_chunks];
    [enc setBytes:&jp length:sizeof jp atIndex:0];
    [enc setBuffer:priv_buf offset:pl->off_th atIndex:1];
    [enc setBuffer:priv_buf offset:pl->off_cs atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(pl->num_chunks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc setComputePipelineState:eng->cache->jp_s_scan_global];
    [enc setBytes:&jp length:sizeof jp atIndex:0];
    [enc setBuffer:priv_buf offset:pl->off_cs atIndex:1];
    [enc setBuffer:priv_buf offset:pl->off_boff atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc setComputePipelineState:eng->cache->jp_s_scatter];
    [enc setBytes:&jp length:sizeof jp atIndex:0];
    [enc setBuffer:probe_buf offset:probe_off atIndex:1];
    [enc setBuffer:priv_buf offset:pl->off_th atIndex:2];
    [enc setBuffer:priv_buf offset:pl->off_cs atIndex:3];
    [enc setBuffer:priv_buf offset:pl->off_boff atIndex:4];
    [enc setBuffer:priv_buf offset:pl->off_s_k atIndex:5];
    [enc setBuffer:priv_buf offset:pl->off_s_idx atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(pl->num_tiles, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc setComputePipelineState:eng->cache->jp_probe_l2];
    [enc setBytes:&jp length:sizeof jp atIndex:0];
    [enc setBuffer:priv_buf offset:pl->off_s_k atIndex:1];
    [enc setBuffer:ht_buf offset:bl->off_p_ht_off atIndex:2];
    [enc setBuffer:ht_buf offset:bl->off_p_cap atIndex:3];
    [enc setBuffer:ht_buf offset:bl->off_part_ht atIndex:4];
    [enc setBuffer:ht_buf offset:bl->off_meta atIndex:5];
    [enc setBuffer:priv_buf offset:pl->off_tmp_match atIndex:6];
    [enc setBuffer:priv_buf offset:pl->off_tile_cnt atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(pl->num_tiles, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    uint32_t u64_chunks = (pl->num_tiles + 255u) / 256u;
    if (u64_chunks < 1u) u64_chunks = 1u;
    uint32_t sdims[4] = {pl->num_tiles, u64_chunks, 0u, 0u};
    [enc setComputePipelineState:eng->cache->scan_chunks_u64];
    [enc setBytes:sdims length:sizeof sdims atIndex:0];
    [enc setBuffer:priv_buf offset:pl->off_tile_cnt atIndex:1];
    [enc setBuffer:priv_buf offset:pl->off_chunk_sum atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(u64_chunks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc setComputePipelineState:eng->cache->scan_global_u64];
    [enc setBytes:sdims length:sizeof sdims atIndex:0];
    [enc setBuffer:priv_buf offset:pl->off_chunk_sum atIndex:1];
    [enc setBuffer:cnt_dst offset:cnt_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32u, 1, 1)];

    [enc setComputePipelineState:eng->cache->jp_compact];
    [enc setBytes:&jp length:sizeof jp atIndex:0];
    [enc setBuffer:priv_buf offset:pl->off_s_idx atIndex:1];
    [enc setBuffer:priv_buf offset:pl->off_tmp_match atIndex:2];
    [enc setBuffer:priv_buf offset:pl->off_tile_cnt atIndex:3];
    [enc setBuffer:priv_buf offset:pl->off_chunk_sum atIndex:4];
    [enc setBuffer:cnt_dst offset:cnt_off atIndex:5];
    [enc setBuffer:out_build_buf offset:out_build_off atIndex:6];
    [enc setBuffer:out_probe_buf offset:out_probe_off atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(pl->num_tiles, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-Command-Buffer _encode APIs
// (Per-Slot MTLSharedEvent Scratch Pool, Zero Completion Callbacks)
// ---------------------------------------------------------------------------

static bm_status filter_encode_common(
    bm_gpu_olap *eng, void *command_buffer, const gpu_filter_params *fp,
    uint32_t n, void *col_buf, size_t col_off, void *col2_buf, size_t col2_off,
    void *mask_buf, size_t mask_off, void *out_idx_buf, size_t out_idx_off,
    void *out_val_buf, size_t out_val_off, void *count_buf, size_t count_off)
{
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    if (cb.device != eng->dev) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> col = (__bridge id<MTLBuffer>)col_buf;
    id<MTLBuffer> col2 = (__bridge id<MTLBuffer>)col2_buf;
    id<MTLBuffer> msk = (__bridge id<MTLBuffer>)mask_buf;
    id<MTLBuffer> oidx = (__bridge id<MTLBuffer>)out_idx_buf;
    id<MTLBuffer> oval = (__bridge id<MTLBuffer>)out_val_buf;
    id<MTLBuffer> cnt = (__bridge id<MTLBuffer>)count_buf;

    if (oidx == nil && oval == nil) {
        return BM_ERR_ARG;
    }
    size_t col_b = (size_t)n * 4u;
    size_t msk_b = (size_t)n;
    if (!check_range(col, col_off, col_b, 4u)) return BM_ERR_ARG;
    if (fp->has_col2 != 0u && !check_range(col2, col2_off, col_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (fp->has_mask != 0u && !check_range(msk, mask_off, msk_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (oidx != nil && !check_range(oidx, out_idx_off, col_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (oval != nil && !check_range(oval, out_val_off, col_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (cnt != nil &&
        !check_range(cnt, count_off, BM_OLAP_FILTER_COUNT_BYTES, 4u)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> outs[3] = {oidx, oval, cnt};
    size_t ooffs[3] = {out_idx_off, out_val_off, count_off};
    size_t olens[3] = {col_b, col_b, BM_OLAP_FILTER_COUNT_BYTES};
    for (int a = 0; a < 3; a++) {
        if (outs[a] == nil) continue;
        if (bufs_overlap(outs[a], ooffs[a], olens[a], col, col_off, col_b) ||
            (fp->has_col2 != 0u &&
             bufs_overlap(outs[a], ooffs[a], olens[a], col2, col2_off, col_b)) ||
            (fp->has_mask != 0u &&
             bufs_overlap(outs[a], ooffs[a], olens[a], msk, mask_off, msk_b))) {
            return BM_ERR_ARG;
        }
        for (int b = a + 1; b < 3; b++) {
            if (outs[b] != nil &&
                bufs_overlap(outs[a], ooffs[a], olens[a], outs[b], ooffs[b],
                             olens[b])) {
                return BM_ERR_ARG;
            }
        }
    }

    olap_filter_layout lay = make_filter_layout(n);
    BmOlapScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                    bytes:lay.total];
    if (sc == nil) {
        return BM_ERR_METAL;
    }
    bm_status st = encode_filter_range_cb(
        eng, cb, fp, col, col_off, fp->has_col2 ? col2 : nil, col2_off,
        fp->has_mask ? msk : nil, mask_off, oidx, out_idx_off, oval,
        out_val_off, cnt, count_off, sc.privBuf, &lay);
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [eng->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_olap_filter_u32_encode(
    bm_gpu_olap *eng, void *command_buffer, const bm_olap_filter_u32_desc *desc,
    void *col_buf, size_t col_off, void *col2_buf, size_t col2_off,
    void *mask_buf, size_t mask_off, void *out_idx_buf, size_t out_idx_off,
    void *out_val_buf, size_t out_val_off, void *count_buf, size_t count_off)
{
    bm_status st = bm_olap_filter_u32_desc_check(desc);
    if (st != BM_OK) return st;
    gpu_filter_params fp = {0};
    fp.r_start = 0u;
    fp.r_end = desc->n;
    fp.is_f32 = 0u;
    fp.cmp = (uint32_t)desc->cmp;
    fp.lo_bits = desc->lo;
    fp.hi_bits = desc->hi;
    fp.has_col2 = desc->has_col2;
    fp.cmp2 = (uint32_t)desc->cmp2;
    fp.lo2_bits = desc->lo2;
    fp.hi2_bits = desc->hi2;
    fp.has_mask = desc->has_mask;
    fp.has_out_idx = (out_idx_buf != NULL) ? 1u : 0u;
    fp.has_out_val = (out_val_buf != NULL) ? 1u : 0u;
    return filter_encode_common(eng, command_buffer, &fp, desc->n, col_buf,
                                col_off, col2_buf, col2_off, mask_buf, mask_off,
                                out_idx_buf, out_idx_off, out_val_buf,
                                out_val_off, count_buf, count_off);
}

bm_status bm_gpu_olap_filter_f32_encode(
    bm_gpu_olap *eng, void *command_buffer, const bm_olap_filter_f32_desc *desc,
    void *col_buf, size_t col_off, void *col2_buf, size_t col2_off,
    void *mask_buf, size_t mask_off, void *out_idx_buf, size_t out_idx_off,
    void *out_val_buf, size_t out_val_off, void *count_buf, size_t count_off)
{
    bm_status st = bm_olap_filter_f32_desc_check(desc);
    if (st != BM_OK) return st;
    gpu_filter_params fp = {0};
    fp.r_start = 0u;
    fp.r_end = desc->n;
    fp.is_f32 = 1u;
    fp.cmp = (uint32_t)desc->cmp;
    memcpy(&fp.lo_bits, &desc->lo, 4u);
    memcpy(&fp.hi_bits, &desc->hi, 4u);
    fp.has_col2 = desc->has_col2;
    fp.cmp2 = (uint32_t)desc->cmp2;
    memcpy(&fp.lo2_bits, &desc->lo2, 4u);
    memcpy(&fp.hi2_bits, &desc->hi2, 4u);
    fp.has_mask = desc->has_mask;
    fp.has_out_idx = (out_idx_buf != NULL) ? 1u : 0u;
    fp.has_out_val = (out_val_buf != NULL) ? 1u : 0u;
    return filter_encode_common(eng, command_buffer, &fp, desc->n, col_buf,
                                col_off, col2_buf, col2_off, mask_buf, mask_off,
                                out_idx_buf, out_idx_off, out_val_buf,
                                out_val_off, count_buf, count_off);
}

bm_status bm_gpu_olap_group_agg_encode(
    bm_gpu_olap *eng, void *command_buffer, const bm_olap_group_desc *desc,
    void *keys_buf, size_t keys_off, void *val_buf, size_t val_off,
    void *out_keys_buf, size_t out_keys_off, void *out_count_buf,
    size_t out_count_off, void *out_sum_buf, size_t out_sum_off,
    void *out_min_buf, size_t out_min_off, void *out_max_buf,
    size_t out_max_off, void *n_groups_buf, size_t n_groups_off)
{
    bm_status st = bm_olap_group_desc_check(desc);
    if (st != BM_OK) return st;
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    if (cb.device != eng->dev) return BM_ERR_ARG;

    id<MTLBuffer> kb = (__bridge id<MTLBuffer>)keys_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)val_buf;
    id<MTLBuffer> ok = (__bridge id<MTLBuffer>)out_keys_buf;
    id<MTLBuffer> oc = (__bridge id<MTLBuffer>)out_count_buf;
    id<MTLBuffer> os = (__bridge id<MTLBuffer>)out_sum_buf;
    id<MTLBuffer> omn = (__bridge id<MTLBuffer>)out_min_buf;
    id<MTLBuffer> omx = (__bridge id<MTLBuffer>)out_max_buf;
    id<MTLBuffer> ng = (__bridge id<MTLBuffer>)n_groups_buf;

    if (desc->mode == BM_OLAP_GROUP_HASH && ok == nil) return BM_ERR_ARG;
    if (oc == nil && os == nil && omn == nil && omx == nil) return BM_ERR_ARG;

    size_t in_b = (size_t)desc->n * 4u;
    size_t g4 = (size_t)desc->num_groups * 4u;
    size_t g8 = (size_t)desc->num_groups * 8u;
    if (!check_range(kb, keys_off, in_b, 4u) ||
        !check_range(vb, val_off, in_b, 4u)) {
        return BM_ERR_ARG;
    }
    if ((ok != nil && !check_range(ok, out_keys_off, g4, 4u)) ||
        (oc != nil && !check_range(oc, out_count_off, g8, 8u)) ||
        (os != nil && !check_range(os, out_sum_off, g8, 8u)) ||
        (omn != nil && !check_range(omn, out_min_off, g4, 4u)) ||
        (omx != nil && !check_range(omx, out_max_off, g4, 4u)) ||
        (ng != nil &&
         !check_range(ng, n_groups_off, BM_OLAP_GROUP_COUNT_BYTES, 4u))) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> outs[6] = {ok, oc, os, omn, omx, ng};
    size_t ooffs[6] = {out_keys_off, out_count_off, out_sum_off,
                       out_min_off,  out_max_off,   n_groups_off};
    size_t olens[6] = {g4, g8, g8, g4, g4, BM_OLAP_GROUP_COUNT_BYTES};
    for (int a = 0; a < 6; a++) {
        if (outs[a] == nil) continue;
        if (bufs_overlap(outs[a], ooffs[a], olens[a], kb, keys_off, in_b) ||
            bufs_overlap(outs[a], ooffs[a], olens[a], vb, val_off, in_b)) {
            return BM_ERR_ARG;
        }
        for (int b = a + 1; b < 6; b++) {
            if (outs[b] != nil &&
                bufs_overlap(outs[a], ooffs[a], olens[a], outs[b], ooffs[b],
                             olens[b])) {
                return BM_ERR_ARG;
            }
        }
    }

    if (desc->mode == BM_OLAP_GROUP_DENSE && desc->num_groups <= 262144u) {
        int can_4k = pso_supports_tg(eng->cache->group_dense_acc_tg4k, 1024u);
        olap_group_dense_layout lay =
            make_group_dense_layout(desc->n, desc->num_groups, can_4k);
        BmOlapScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                        bytes:lay.total];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_group_dense_range_cb(
            eng, cb, desc, 0u, desc->n, kb, keys_off, vb, val_off, ok,
            out_keys_off, oc, out_count_off, os, out_sum_off, omn, out_min_off,
            omx, out_max_off, ng, n_groups_off, sc.privBuf, &lay);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }

    olap_group_hash_layout lay =
        make_group_hash_layout(desc->n, desc->num_groups);
    BmOlapScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                    bytes:lay.total];
    if (sc == nil) return BM_ERR_METAL;
    int dense_sc = (desc->mode == BM_OLAP_GROUP_DENSE) ? 1 : 0;
    st = encode_group_hash_range_cb(
        eng, cb, desc, 0u, desc->n, dense_sc, kb, keys_off, vb, val_off, ok,
        out_keys_off, oc, out_count_off, os, out_sum_off, omn, out_min_off, omx,
        out_max_off, ng, n_groups_off, sc.privBuf, &lay);
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [eng->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_olap_hash_join_encode(
    bm_gpu_olap *eng, void *command_buffer, const bm_olap_join_desc *desc,
    void *build_keys_buf, size_t build_keys_off, void *probe_keys_buf,
    size_t probe_keys_off, void *out_build_buf, size_t out_build_off,
    void *out_probe_buf, size_t out_probe_off, void *count_buf,
    size_t count_off)
{
    bm_status st = bm_olap_join_desc_check(desc);
    if (st != BM_OK) return st;
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    if (cb.device != eng->dev) return BM_ERR_ARG;

    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)build_keys_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)probe_keys_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_build_buf;
    id<MTLBuffer> op = (__bridge id<MTLBuffer>)out_probe_buf;
    id<MTLBuffer> cnt = (__bridge id<MTLBuffer>)count_buf;

    size_t rb = (size_t)desc->n_build * 4u;
    size_t sb = (size_t)desc->n_probe * 4u;
    size_t out_b = (size_t)desc->out_cap * 4u;
    if (desc->n_build > 0u && !check_range(bb, build_keys_off, rb, 4u)) {
        return BM_ERR_ARG;
    }
    if (!check_range(pb, probe_keys_off, sb, 4u) ||
        !check_range(op, out_probe_off, out_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (desc->kind == BM_OLAP_JOIN_INNER &&
        !check_range(ob, out_build_off, out_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (cnt != nil &&
        !check_range(cnt, count_off, BM_OLAP_JOIN_COUNT_BYTES, 8u)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> outs[3] = {
        desc->kind == BM_OLAP_JOIN_INNER ? ob : nil, op, cnt};
    size_t ooffs[3] = {out_build_off, out_probe_off, count_off};
    size_t olens[3] = {out_b, out_b, BM_OLAP_JOIN_COUNT_BYTES};
    for (int a = 0; a < 3; a++) {
        if (outs[a] == nil) continue;
        if (bufs_overlap(outs[a], ooffs[a], olens[a], pb, probe_keys_off, sb) ||
            (desc->n_build > 0u &&
             bufs_overlap(outs[a], ooffs[a], olens[a], bb, build_keys_off, rb))) {
            return BM_ERR_ARG;
        }
        for (int b = a + 1; b < 3; b++) {
            if (outs[b] != nil &&
                bufs_overlap(outs[a], ooffs[a], olens[a], outs[b], ooffs[b],
                             olens[b])) {
                return BM_ERR_ARG;
            }
        }
    }

    olap_join_flat_layout lay =
        make_join_flat_layout(desc->n_build, desc->n_probe);
    BmOlapScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                    bytes:lay.total];
    if (sc == nil) return BM_ERR_METAL;
    st = encode_join_flat_cb(
        eng, cb, desc, 0u, desc->n_probe, desc->out_cap, bb, build_keys_off, pb,
        probe_keys_off, desc->kind == BM_OLAP_JOIN_INNER ? ob : nil,
        out_build_off, op, out_probe_off, cnt, count_off, sc.privBuf, &lay, 1);
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [eng->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_olap_filter_agg_encode(
    bm_gpu_olap *eng, void *command_buffer,
    const bm_olap_filter_agg_desc *desc, void *col_a_buf, size_t col_a_off,
    void *col_b_buf, size_t col_b_off, void *val_buf, size_t val_off,
    void *out_buf, size_t out_off)
{
    bm_status st = bm_olap_filter_agg_desc_check(desc);
    if (st != BM_OK) return st;
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    if (cb.device != eng->dev) return BM_ERR_ARG;

    id<MTLBuffer> ca = (__bridge id<MTLBuffer>)col_a_buf;
    id<MTLBuffer> cb_b = (__bridge id<MTLBuffer>)col_b_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)val_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;

    if (vb == nil &&
        (desc->pred_dtype != BM_OLAP_F32 || desc->val_dtype != BM_OLAP_F32)) {
        return BM_ERR_ARG;
    }
    size_t col_sz = (size_t)desc->n * 4u;
    if (!check_range(ca, col_a_off, col_sz, 4u) ||
        !check_range(ob, out_off, BM_OLAP_AGG_RESULT_BYTES, 8u)) {
        return BM_ERR_ARG;
    }
    if (desc->has_col_b != 0u && !check_range(cb_b, col_b_off, col_sz, 4u)) {
        return BM_ERR_ARG;
    }
    if (vb != nil && !check_range(vb, val_off, col_sz, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ob, out_off, BM_OLAP_AGG_RESULT_BYTES, ca, col_a_off,
                     col_sz) ||
        (desc->has_col_b != 0u &&
         bufs_overlap(ob, out_off, BM_OLAP_AGG_RESULT_BYTES, cb_b, col_b_off,
                      col_sz)) ||
        (vb != nil &&
         bufs_overlap(ob, out_off, BM_OLAP_AGG_RESULT_BYTES, vb, val_off,
                      col_sz))) {
        return BM_ERR_ARG;
    }

    olap_filter_agg_layout lay = make_filter_agg_layout(desc->n);
    BmOlapScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                    bytes:lay.total];
    if (sc == nil) return BM_ERR_METAL;
    st = encode_filter_agg_range_cb(eng, cb, desc, 0u, desc->n, ca, col_a_off,
                                    desc->has_col_b ? cb_b : nil, col_b_off, vb,
                                    val_off, ob, out_off, sc.privBuf, &lay);
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [eng->encode_pool recycle:sc];
    return st;
}

// ---------------------------------------------------------------------------
// Blocking Execution APIs (AUTO / GPU / CPU / HETERO + Strict Private Matrix)
// ---------------------------------------------------------------------------

// AUTO cannot see the key distribution from the descriptor, but the group-agg
// ranking turns on it: one hot key serialises the CPU's dense histogram while
// the GPU's per-threadgroup table spreads it, and the same hot key makes the
// GPU's hash path degenerate once the group table is a large fraction of the
// input. Read a fixed-stride sample of the keys (a few microseconds, at most
// 256 cache lines) to tell a hot key from a balanced one. The sample only
// steers the route; every engine still produces its own exact output.
#define OLAP_ROUTE_SAMPLE 256u

// One key holding at least a third of the sampled rows: the CPU dense
// histogram then serialises on that counter (0.31 ms -> 0.87 ms at 1M rows,
// G=16) while the GPU keeps per-threadgroup partials. Writes that key to
// key_out when the caller wants to compare it across two arrays.
static int olap_keys_one_hot_key(const uint32_t *k, uint32_t n,
                                 uint32_t *key_out)
{
    if (k == NULL || n == 0u) return 0;
    uint32_t stride = n / OLAP_ROUTE_SAMPLE;
    if (stride == 0u) stride = 1u;
    uint32_t cand = 0u, bal = 0u, seen = 0u;
    for (uint32_t i = 0u; i < OLAP_ROUTE_SAMPLE; i++) {
        uint32_t x = i * stride;
        if (x >= n) break;
        seen++;
        if (bal == 0u) {
            cand = k[x];
            bal = 1u;
        } else if (k[x] == cand) {
            bal++;
        } else {
            bal--;
        }
    }
    if (bal == 0u || seen == 0u) return 0;
    uint32_t hits = 0u;
    for (uint32_t i = 0u; i < OLAP_ROUTE_SAMPLE; i++) {
        uint32_t x = i * stride;
        if (x >= n) break;
        if (k[x] == cand) hits++;
    }
    if ((uint64_t)hits * 3ull < (uint64_t)seen) return 0;
    if (key_out != NULL) *key_out = cand;
    return 1;
}

static int olap_keys_one_hot(const uint32_t *k, uint32_t n)
{
    return olap_keys_one_hot_key(k, n, NULL);
}

// A hash join where both sides are one dominant key: every probe row matches a
// duplicate chain as long as the build side, so the cost is emitting the output
// (capped by out_cap), not the probe lookup. 65536 x 65536 on one key with
// out_cap 4M pairs takes 298.6 ms on the CPU and 90.8 ms on the GPU.
#define OLAP_JOIN_HOT_MIN_OUT (1u << 20)

static int olap_join_both_hot(const uint32_t *bk, uint32_t nb,
                              const uint32_t *pk, uint32_t np)
{
    uint32_t kb = 0u, kp = 0u;
    if (!olap_keys_one_hot_key(bk, nb, &kb)) return 0;
    if (!olap_keys_one_hot_key(pk, np, &kp)) return 0;
    return kb == kp;
}

static bm_status filter_blocking_common(
    bm_gpu_olap *eng, int is_f32, const void *desc_ptr, uint32_t n,
    uint32_t has_col2, uint32_t has_mask, const gpu_filter_params *fp_full,
    void *col_buf, void *col2_buf, void *mask_buf, void *out_idx_buf,
    void *out_val_buf, bm_olap_filter_info *info_out, double *gpu_ns_out)
{
    if (eng == NULL) return BM_ERR_ARG;
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;

    id<MTLBuffer> col = (__bridge id<MTLBuffer>)col_buf;
    id<MTLBuffer> col2 = (__bridge id<MTLBuffer>)col2_buf;
    id<MTLBuffer> msk = (__bridge id<MTLBuffer>)mask_buf;
    id<MTLBuffer> oidx = (__bridge id<MTLBuffer>)out_idx_buf;
    id<MTLBuffer> oval = (__bridge id<MTLBuffer>)out_val_buf;

    if (oidx == nil && oval == nil) return BM_ERR_ARG;
    size_t col_b = (size_t)n * 4u;
    size_t msk_b = (size_t)n;
    if (!check_range(col, 0u, col_b, 4u)) return BM_ERR_ARG;
    if (has_col2 != 0u && !check_range(col2, 0u, col_b, 4u)) return BM_ERR_ARG;
    if (has_mask != 0u && !check_range(msk, 0u, msk_b, 1u)) return BM_ERR_ARG;
    if (oidx != nil && !check_range(oidx, 0u, col_b, 4u)) return BM_ERR_ARG;
    if (oval != nil && !check_range(oval, 0u, col_b, 4u)) return BM_ERR_ARG;

    if (bufs_overlap(oidx, 0u, col_b, col, 0u, col_b) ||
        bufs_overlap(oval, 0u, col_b, col, 0u, col_b) ||
        bufs_overlap(oidx, 0u, col_b, oval, 0u, col_b) ||
        (has_col2 != 0u &&
         (bufs_overlap(oidx, 0u, col_b, col2, 0u, col_b) ||
          bufs_overlap(oval, 0u, col_b, col2, 0u, col_b))) ||
        (has_mask != 0u &&
         (bufs_overlap(oidx, 0u, col_b, msk, 0u, msk_b) ||
          bufs_overlap(oval, 0u, col_b, msk, 0u, msk_b)))) {
        return BM_ERR_ARG;
    }

    int any_priv = is_private_buf(col) ||
                   (has_col2 != 0u && is_private_buf(col2)) ||
                   (has_mask != 0u && is_private_buf(msk)) ||
                   (oidx != nil && is_private_buf(oidx)) ||
                   (oval != nil && is_private_buf(oval));

    bm_olap_mode run_mode = eng->mode;
    if ((run_mode == BM_OLAP_CPU || run_mode == BM_OLAP_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    if (run_mode == BM_OLAP_AUTO) {
        if (any_priv) {
            run_mode = BM_OLAP_GPU;
        } else if (n < 262144u) {
            run_mode = BM_OLAP_CPU;
        } else {
            run_mode = BM_OLAP_GPU;
        }
    }

    if (run_mode == BM_OLAP_CPU) {
        if (is_f32) {
            return bm_cpu_olap_filter_f32(
                (const bm_olap_filter_f32_desc *)desc_ptr,
                (const float *)col.contents,
                has_col2 ? (const float *)col2.contents : NULL,
                has_mask ? (const uint8_t *)msk.contents : NULL,
                oidx != nil ? (uint32_t *)oidx.contents : NULL,
                oval != nil ? (float *)oval.contents : NULL, info_out, 0u);
        }
        return bm_cpu_olap_filter_u32(
            (const bm_olap_filter_u32_desc *)desc_ptr,
            (const uint32_t *)col.contents,
            has_col2 ? (const uint32_t *)col2.contents : NULL,
            has_mask ? (const uint8_t *)msk.contents : NULL,
            oidx != nil ? (uint32_t *)oidx.contents : NULL,
            oval != nil ? (uint32_t *)oval.contents : NULL, info_out, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    if (run_mode == BM_OLAP_HETERO) {
        int kind = is_f32 ? 1 : 0;
        uint64_t key = ((uint64_t)n << 4) | ((uint64_t)has_col2 << 2) |
                       ((uint64_t)has_mask << 1) | (oval != nil ? 1ull : 0ull);
        uint32_t step = cacheline_step_u32(4u); // 32 elements = 128 B
        uint32_t g_n = choose_split_aligned(eng, kind, key, n, step);
        if (g_n > 0u && g_n < n) {
            olap_filter_layout lay = make_filter_layout(g_n);
            bm_status st = ensure_exec_scratch_locked(eng, lay.total);
            if (st == BM_OK) {
                st = ensure_shared_buf_locked(eng, &eng->shared_small, 256u);
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            gpu_filter_params fp = *fp_full;
            fp.r_start = 0u;
            fp.r_end = g_n;
            st = encode_filter_range_cb(
                eng, cb, &fp, col, 0u, has_col2 ? col2 : nil, 0u,
                has_mask ? msk : nil, 0u, oidx, 0u, oval, 0u, eng->shared_small,
                0u, eng->exec_scratch.privBuf, &lay);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            int cal_wait = want_hetero_cal_wait(eng, kind, key, gpu_ns_out);
            uint64_t sig = 0ull;
            uint64_t t_commit = bm_cpu_now_ns();
            if (!cal_wait) {
                sig = ++eng->signal;
                [cb encodeSignalEvent:eng->event value:sig];
            }
            [cb commit];

            // Concurrently filter [g_n, n) into strictly 128B-disjoint tail
            // [g_n, n) of out_idx / out_val!
            uint32_t cpu_cnt = 0u;
            uint32_t *c_idx =
                oidx != nil ? ((uint32_t *)oidx.contents + g_n) : NULL;
            uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_status cst;
            if (is_f32) {
                float *c_val =
                    oval != nil ? ((float *)oval.contents + g_n) : NULL;
                cst = bm_cpu_olap_filter_f32_range(
                    (const bm_olap_filter_f32_desc *)desc_ptr,
                    (const float *)col.contents,
                    has_col2 ? (const float *)col2.contents : NULL,
                    has_mask ? (const uint8_t *)msk.contents : NULL, c_idx,
                    c_val, g_n, n, &cpu_cnt, 0u);
            } else {
                uint32_t *c_val =
                    oval != nil ? ((uint32_t *)oval.contents + g_n) : NULL;
                cst = bm_cpu_olap_filter_u32_range(
                    (const bm_olap_filter_u32_desc *)desc_ptr,
                    (const uint32_t *)col.contents,
                    has_col2 ? (const uint32_t *)col2.contents : NULL,
                    has_mask ? (const uint8_t *)msk.contents : NULL, c_idx,
                    c_val, g_n, n, &cpu_cnt, 0u);
            }
            uint64_t t_cpu1 = bm_cpu_now_ns();

            bm_status gst;
            if (cal_wait) {
                [cb waitUntilCompleted];
                gst = (cb.status == MTLCommandBufferStatusCompleted)
                          ? BM_OK
                          : BM_ERR_GPU;
            } else {
                gst = wait_event_spin(eng, cb, sig);
            }
            uint64_t t_wake = bm_cpu_now_ns();
            if (gst != BM_OK || cst != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return gst != BM_OK ? gst : cst;
            }
            uint32_t gpu_cnt = *(const uint32_t *)eng->shared_small.contents;
            if (cpu_cnt > 0u && gpu_cnt < g_n) {
                if (oidx != nil) {
                    uint32_t *dst = (uint32_t *)oidx.contents;
                    memmove(dst + gpu_cnt, dst + g_n,
                            (size_t)cpu_cnt * sizeof(uint32_t));
                }
                if (oval != nil) {
                    uint32_t *dst = (uint32_t *)oval.contents;
                    memmove(dst + gpu_cnt, dst + g_n,
                            (size_t)cpu_cnt * sizeof(uint32_t));
                }
            }
            record_hetero_timing(eng, kind, key, n, g_n, n - g_n, cal_wait, cb,
                                 t_commit, t_cpu0, t_cpu1, t_wake, gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            if (info_out != NULL) {
                info_out->count = gpu_cnt + cpu_cnt;
                info_out->gpu_count = gpu_cnt;
                info_out->cpu_count = cpu_cnt;
            }
            return BM_OK;
        }
        // Small N <= 32: run cleanly on CPU.
        pthread_mutex_unlock(&eng->lock);
        if (is_f32) {
            return bm_cpu_olap_filter_f32(
                (const bm_olap_filter_f32_desc *)desc_ptr,
                (const float *)col.contents,
                has_col2 ? (const float *)col2.contents : NULL,
                has_mask ? (const uint8_t *)msk.contents : NULL,
                oidx != nil ? (uint32_t *)oidx.contents : NULL,
                oval != nil ? (float *)oval.contents : NULL, info_out, 0u);
        }
        return bm_cpu_olap_filter_u32(
            (const bm_olap_filter_u32_desc *)desc_ptr,
            (const uint32_t *)col.contents,
            has_col2 ? (const uint32_t *)col2.contents : NULL,
            has_mask ? (const uint8_t *)msk.contents : NULL,
            oidx != nil ? (uint32_t *)oidx.contents : NULL,
            oval != nil ? (uint32_t *)oval.contents : NULL, info_out, 0u);
    }

    // Pure GPU execution.
    olap_filter_layout lay = make_filter_layout(n);
    bm_status st = ensure_exec_scratch_locked(eng, lay.total);
    if (st == BM_OK) {
        st = ensure_shared_buf_locked(eng, &eng->shared_small, 256u);
    }
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_filter_range_cb(
        eng, cb, fp_full, col, 0u, has_col2 ? col2 : nil, 0u,
        has_mask ? msk : nil, 0u, oidx, 0u, oval, 0u, eng->shared_small, 0u,
        eng->exec_scratch.privBuf, &lay);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
    st = commit_and_wait_locked(eng, cb, gpu_ns_out);
    uint32_t cnt =
        (st == BM_OK) ? *(const uint32_t *)eng->shared_small.contents : 0u;
    pthread_mutex_unlock(&eng->lock);
    if (st == BM_OK && info_out != NULL) {
        info_out->count = cnt;
        info_out->gpu_count = cnt;
        info_out->cpu_count = 0u;
    }
    return st;
}

bm_status bm_gpu_olap_filter_u32(bm_gpu_olap *eng,
                                 const bm_olap_filter_u32_desc *desc,
                                 void *col_buf, void *col2_buf, void *mask_buf,
                                 void *out_idx_buf, void *out_val_buf,
                                 bm_olap_filter_info *info_out,
                                 double *gpu_ns_out)
{
    bm_status st = bm_olap_filter_u32_desc_check(desc);
    if (st != BM_OK) return st;
    gpu_filter_params fp = {0};
    fp.r_start = 0u;
    fp.r_end = desc->n;
    fp.is_f32 = 0u;
    fp.cmp = (uint32_t)desc->cmp;
    fp.lo_bits = desc->lo;
    fp.hi_bits = desc->hi;
    fp.has_col2 = desc->has_col2;
    fp.cmp2 = (uint32_t)desc->cmp2;
    fp.lo2_bits = desc->lo2;
    fp.hi2_bits = desc->hi2;
    fp.has_mask = desc->has_mask;
    fp.has_out_idx = (out_idx_buf != NULL) ? 1u : 0u;
    fp.has_out_val = (out_val_buf != NULL) ? 1u : 0u;
    return filter_blocking_common(eng, 0, desc, desc->n, desc->has_col2,
                                  desc->has_mask, &fp, col_buf, col2_buf,
                                  mask_buf, out_idx_buf, out_val_buf, info_out,
                                  gpu_ns_out);
}

bm_status bm_gpu_olap_filter_f32(bm_gpu_olap *eng,
                                 const bm_olap_filter_f32_desc *desc,
                                 void *col_buf, void *col2_buf, void *mask_buf,
                                 void *out_idx_buf, void *out_val_buf,
                                 bm_olap_filter_info *info_out,
                                 double *gpu_ns_out)
{
    bm_status st = bm_olap_filter_f32_desc_check(desc);
    if (st != BM_OK) return st;
    gpu_filter_params fp = {0};
    fp.r_start = 0u;
    fp.r_end = desc->n;
    fp.is_f32 = 1u;
    fp.cmp = (uint32_t)desc->cmp;
    memcpy(&fp.lo_bits, &desc->lo, 4u);
    memcpy(&fp.hi_bits, &desc->hi, 4u);
    fp.has_col2 = desc->has_col2;
    fp.cmp2 = (uint32_t)desc->cmp2;
    memcpy(&fp.lo2_bits, &desc->lo2, 4u);
    memcpy(&fp.hi2_bits, &desc->hi2, 4u);
    fp.has_mask = desc->has_mask;
    fp.has_out_idx = (out_idx_buf != NULL) ? 1u : 0u;
    fp.has_out_val = (out_val_buf != NULL) ? 1u : 0u;
    return filter_blocking_common(eng, 1, desc, desc->n, desc->has_col2,
                                  desc->has_mask, &fp, col_buf, col2_buf,
                                  mask_buf, out_idx_buf, out_val_buf, info_out,
                                  gpu_ns_out);
}

// Merge two sorted hash-agg results (GPU + CPU) in O(G_gpu + G_cpu).
static bm_status merge_sorted_hash_groups(
    bm_olap_dtype dtype, uint32_t out_cap, uint32_t ng_a, const uint32_t *ka,
    const uint64_t *ca, const void *sa, const void *mna, const void *mxa,
    uint32_t ng_b, const uint32_t *kb, const uint64_t *cb, const void *sb,
    const void *mnb, const void *mxb, uint32_t *ok, uint64_t *oc, void *os,
    void *omn, void *omx, uint32_t *out_num_groups)
{
    uint32_t ia = 0u, ib = 0u, tot = 0u;
    while (ia < ng_a || ib < ng_b) {
        int take_a = 0, take_b = 0;
        uint32_t k = 0u;
        if (ia < ng_a && ib < ng_b) {
            if (ka[ia] < kb[ib]) {
                take_a = 1;
                k = ka[ia];
            } else if (kb[ib] < ka[ia]) {
                take_b = 1;
                k = kb[ib];
            } else {
                take_a = 1;
                take_b = 1;
                k = ka[ia];
            }
        } else if (ia < ng_a) {
            take_a = 1;
            k = ka[ia];
        } else {
            take_b = 1;
            k = kb[ib];
        }
        uint64_t c = (take_a ? ca[ia] : 0ull) + (take_b ? cb[ib] : 0ull);
        if (tot < out_cap) {
            if (ok != NULL) ok[tot] = k;
            if (oc != NULL) oc[tot] = c;
            if (dtype == BM_OLAP_F32) {
                double sm = (take_a ? ((const double *)sa)[ia] : 0.0) +
                            (take_b ? ((const double *)sb)[ib] : 0.0);
                float mn = INFINITY, mx = -INFINITY;
                if (take_a) {
                    mn = fminf(mn, ((const float *)mna)[ia]);
                    mx = fmaxf(mx, ((const float *)mxa)[ia]);
                }
                if (take_b) {
                    mn = fminf(mn, ((const float *)mnb)[ib]);
                    mx = fmaxf(mx, ((const float *)mxb)[ib]);
                }
                if (os != NULL) ((double *)os)[tot] = sm;
                if (omn != NULL) ((float *)omn)[tot] = mn;
                if (omx != NULL) ((float *)omx)[tot] = mx;
            } else {
                int64_t sm = (take_a ? ((const int64_t *)sa)[ia] : 0ll) +
                             (take_b ? ((const int64_t *)sb)[ib] : 0ll);
                int32_t mn = INT32_MAX, mx = INT32_MIN;
                if (take_a) {
                    if (((const int32_t *)mna)[ia] < mn)
                        mn = ((const int32_t *)mna)[ia];
                    if (((const int32_t *)mxa)[ia] > mx)
                        mx = ((const int32_t *)mxa)[ia];
                }
                if (take_b) {
                    if (((const int32_t *)mnb)[ib] < mn)
                        mn = ((const int32_t *)mnb)[ib];
                    if (((const int32_t *)mxb)[ib] > mx)
                        mx = ((const int32_t *)mxb)[ib];
                }
                if (os != NULL) ((int64_t *)os)[tot] = sm;
                if (omn != NULL) ((int32_t *)omn)[tot] = mn;
                if (omx != NULL) ((int32_t *)omx)[tot] = mx;
            }
        }
        tot++;
        if (take_a) ia++;
        if (take_b) ib++;
    }
    if (out_num_groups != NULL) {
        *out_num_groups = tot;
    }
    return tot > out_cap ? BM_ERR_RANGE : BM_OK;
}

bm_status bm_gpu_olap_group_agg(bm_gpu_olap *eng,
                                const bm_olap_group_desc *desc, void *keys_buf,
                                void *val_buf, void *out_keys_buf,
                                void *out_count_buf, void *out_sum_buf,
                                void *out_min_buf, void *out_max_buf,
                                uint32_t *out_num_groups, double *gpu_ns_out)
{
    bm_status st = bm_olap_group_desc_check(desc);
    if (st != BM_OK) return st;
    if (eng == NULL) return BM_ERR_ARG;
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;

    id<MTLBuffer> kb = (__bridge id<MTLBuffer>)keys_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)val_buf;
    id<MTLBuffer> ok = (__bridge id<MTLBuffer>)out_keys_buf;
    id<MTLBuffer> oc = (__bridge id<MTLBuffer>)out_count_buf;
    id<MTLBuffer> os = (__bridge id<MTLBuffer>)out_sum_buf;
    id<MTLBuffer> omn = (__bridge id<MTLBuffer>)out_min_buf;
    id<MTLBuffer> omx = (__bridge id<MTLBuffer>)out_max_buf;

    if (desc->mode == BM_OLAP_GROUP_HASH && ok == nil) return BM_ERR_ARG;
    if (oc == nil && os == nil && omn == nil && omx == nil) return BM_ERR_ARG;

    size_t in_b = (size_t)desc->n * 4u;
    size_t g4 = (size_t)desc->num_groups * 4u;
    size_t g8 = (size_t)desc->num_groups * 8u;
    if (!check_range(kb, 0u, in_b, 4u) || !check_range(vb, 0u, in_b, 4u)) {
        return BM_ERR_ARG;
    }
    if ((ok != nil && !check_range(ok, 0u, g4, 4u)) ||
        (oc != nil && !check_range(oc, 0u, g8, 8u)) ||
        (os != nil && !check_range(os, 0u, g8, 8u)) ||
        (omn != nil && !check_range(omn, 0u, g4, 4u)) ||
        (omx != nil && !check_range(omx, 0u, g4, 4u))) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> outs[5] = {ok, oc, os, omn, omx};
    size_t olens[5] = {g4, g8, g8, g4, g4};
    for (int a = 0; a < 5; a++) {
        if (outs[a] == nil) continue;
        if (bufs_overlap(outs[a], 0u, olens[a], kb, 0u, in_b) ||
            bufs_overlap(outs[a], 0u, olens[a], vb, 0u, in_b)) {
            return BM_ERR_ARG;
        }
        for (int b = a + 1; b < 5; b++) {
            if (outs[b] != nil &&
                bufs_overlap(outs[a], 0u, olens[a], outs[b], 0u, olens[b])) {
                return BM_ERR_ARG;
            }
        }
    }

    int any_priv = is_private_buf(kb) || is_private_buf(vb) ||
                   (ok != nil && is_private_buf(ok)) ||
                   (oc != nil && is_private_buf(oc)) ||
                   (os != nil && is_private_buf(os)) ||
                   (omn != nil && is_private_buf(omn)) ||
                   (omx != nil && is_private_buf(omx));

    bm_olap_mode run_mode = eng->mode;
    if ((run_mode == BM_OLAP_CPU || run_mode == BM_OLAP_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    if (run_mode == BM_OLAP_AUTO) {
        if (any_priv) {
            run_mode = BM_OLAP_GPU;
        } else if (desc->n < 262144u) {
            run_mode = BM_OLAP_CPU;
        } else {
            // HETERO runs both engines, so it cannot beat the engine the data
            // favours; route to that engine where the work shape makes the
            // ranking one-sided, and leave HETERO everywhere else.
            uint32_t G = desc->num_groups;
            const uint32_t *ks = (const uint32_t *)kb.contents;
            int one_hot = olap_keys_one_hot(ks, desc->n);
            if (one_hot && G >= 262144u) {
                // A hot key with a group table as large as the input: the GPU's
                // hash path degenerates (46 ms at 4M rows, 184 ms at 16.7M
                // against the CPU's 12 ms and 40 ms) because every row lands in
                // one slot of a table it still has to write out.
                run_mode = BM_OLAP_CPU;
            } else if (G == 1u && desc->n >= 16777216u) {
                // One group for every row: the split's extra passes stop paying
                // off once the GPU's fixed cost is amortised (16.7M rows: 2.53
                // ms on the GPU against the split's 3.56 and the CPU's 7.10).
                // Below that the split is the faster engine - 1.5x at 4M (1.52
                // against the GPU's 2.19) - so the gate sits at 16M, not 2M.
                run_mode = BM_OLAP_GPU;
            } else {
                run_mode = BM_OLAP_HETERO;
            }
        }
    }

    if (run_mode == BM_OLAP_CPU) {
        return bm_cpu_olap_group_agg(
            desc, (const uint32_t *)kb.contents, vb.contents,
            ok != nil ? (uint32_t *)ok.contents : NULL,
            oc != nil ? (uint64_t *)oc.contents : NULL,
            os != nil ? os.contents : NULL, omn != nil ? omn.contents : NULL,
            omx != nil ? omx.contents : NULL, out_num_groups, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    if (run_mode == BM_OLAP_HETERO) {
        uint64_t key = ((uint64_t)desc->n << 24) ^
                       ((uint64_t)desc->num_groups << 4) ^
                       ((uint64_t)desc->mode << 2) ^
                       (uint64_t)desc->val_dtype;
        uint32_t step = cacheline_step_u32(4u);
        uint32_t g_n = choose_split_aligned(eng, 2, key, desc->n, step);
        if (g_n > 0u && g_n < desc->n) {
            uint32_t G = desc->num_groups;
            if (desc->mode == BM_OLAP_GROUP_DENSE) {
                int use_sort_dense = (G > 262144u);
                olap_group_dense_layout lay = {0};
                olap_group_hash_layout hlay = {0};
                size_t scratch_b;
                if (!use_sort_dense) {
                    int can_4k =
                        pso_supports_tg(eng->cache->group_dense_acc_tg4k, 1024u);
                    lay = make_group_dense_layout(g_n, G, can_4k);
                    scratch_b = lay.total;
                } else {
                    hlay = make_group_hash_layout(g_n, G);
                    scratch_b = hlay.total;
                }
                st = ensure_exec_scratch_locked(eng, scratch_b);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                // CPU writes strictly into disjoint cached cpu_tmp arrays.
                size_t sz_c = align256((size_t)G * 8u);
                size_t sz_s = align256((size_t)G * 8u);
                size_t sz_m = align256((size_t)G * 4u);
                st = ensure_cpu_tmp_locked(eng, sz_c + sz_s + 2u * sz_m);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                if (!use_sort_dense) {
                    st = encode_group_dense_range_cb(
                        eng, cb, desc, 0u, g_n, kb, 0u, vb, 0u, ok, 0u, oc, 0u,
                        os, 0u, omn, 0u, omx, 0u, nil, 0u,
                        eng->exec_scratch.privBuf, &lay);
                } else {
                    st = encode_group_hash_range_cb(
                        eng, cb, desc, 0u, g_n, 1, kb, 0u, vb, 0u, ok, 0u, oc,
                        0u, os, 0u, omn, 0u, omx, 0u, nil, 0u,
                        eng->exec_scratch.privBuf, &hlay);
                }
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                int cal_wait = want_hetero_cal_wait(eng, 2, key, gpu_ns_out);
                uint64_t sig = 0ull;
                uint64_t t_commit = bm_cpu_now_ns();
                if (!cal_wait) {
                    sig = ++eng->signal;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                [cb commit];

                uint8_t *cbuf = (uint8_t *)eng->cpu_tmp;
                uint64_t *c_cnt = (oc != nil) ? (uint64_t *)cbuf : NULL;
                void *c_sum = (os != nil) ? (void *)(cbuf + sz_c) : NULL;
                void *c_min = (omn != nil) ? (void *)(cbuf + sz_c + sz_s) : NULL;
                void *c_max =
                    (omx != nil) ? (void *)(cbuf + sz_c + sz_s + sz_m) : NULL;
                uint64_t t_cpu0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_olap_group_agg_range(
                    desc, (const uint32_t *)kb.contents, vb.contents, g_n,
                    desc->n, NULL, c_cnt, c_sum, c_min, c_max, NULL, 0u);
                uint64_t t_cpu1 = bm_cpu_now_ns();

                bm_status gst;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    gst = (cb.status == MTLCommandBufferStatusCompleted)
                              ? BM_OK
                              : BM_ERR_GPU;
                } else {
                    gst = wait_event_spin(eng, cb, sig);
                }
                uint64_t t_wake = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    if (oc != nil) {
                        uint64_t *dst = (uint64_t *)oc.contents;
                        for (uint32_t g = 0u; g < G; g++) dst[g] += c_cnt[g];
                    }
                    if (desc->val_dtype == BM_OLAP_F32) {
                        if (os != nil) {
                            double *dst = (double *)os.contents;
                            const double *src = (const double *)c_sum;
                            for (uint32_t g = 0u; g < G; g++) dst[g] += src[g];
                        }
                        if (omn != nil) {
                            float *dst = (float *)omn.contents;
                            const float *src = (const float *)c_min;
                            for (uint32_t g = 0u; g < G; g++)
                                dst[g] = fminf(dst[g], src[g]);
                        }
                        if (omx != nil) {
                            float *dst = (float *)omx.contents;
                            const float *src = (const float *)c_max;
                            for (uint32_t g = 0u; g < G; g++)
                                dst[g] = fmaxf(dst[g], src[g]);
                        }
                    } else {
                        if (os != nil) {
                            int64_t *dst = (int64_t *)os.contents;
                            const int64_t *src = (const int64_t *)c_sum;
                            for (uint32_t g = 0u; g < G; g++) dst[g] += src[g];
                        }
                        if (omn != nil) {
                            int32_t *dst = (int32_t *)omn.contents;
                            const int32_t *src = (const int32_t *)c_min;
                            for (uint32_t g = 0u; g < G; g++) {
                                if (src[g] < dst[g]) dst[g] = src[g];
                            }
                        }
                        if (omx != nil) {
                            int32_t *dst = (int32_t *)omx.contents;
                            const int32_t *src = (const int32_t *)c_max;
                            for (uint32_t g = 0u; g < G; g++) {
                                if (src[g] > dst[g]) dst[g] = src[g];
                            }
                        }
                    }
                    record_hetero_timing(eng, 2, key, desc->n, g_n,
                                         desc->n - g_n, cal_wait, cb, t_commit,
                                         t_cpu0, t_cpu1, t_wake, gpu_ns_out);
                    if (out_num_groups != NULL) *out_num_groups = G;
                }
                pthread_mutex_unlock(&eng->lock);
                return gst != BM_OK ? gst : cst;
            }

            // BM_OLAP_GROUP_HASH HETERO: disjoint GPU partial in shared_build +
            // CPU partial in cached cpu_tmp -> exact sorted O(G_gpu + G_cpu) merge.
            uint32_t part_cap = (g_n <= 262144u) ? g_n
                                                 : (G > 262144u ? (G < g_n ? G : g_n)
                                                                : 262144u);
            if (part_cap < 1u) part_cap = 1u;
            uint32_t cpu_n = desc->n - g_n;
            uint32_t cpu_cap = (cpu_n <= 262144u) ? cpu_n
                                                  : (G > 262144u ? (G < cpu_n ? G : cpu_n)
                                                                 : 262144u);
            if (cpu_cap < 1u) cpu_cap = 1u;

            olap_group_hash_layout lay = make_group_hash_layout(g_n, part_cap);
            size_t off_gk = 0u;
            size_t off_gc = align256((size_t)part_cap * 4u);
            size_t off_gs = off_gc + align256((size_t)part_cap * 8u);
            size_t off_gmn = off_gs + align256((size_t)part_cap * 8u);
            size_t off_gmx = off_gmn + align256((size_t)part_cap * 4u);
            size_t off_gng = off_gmx + align256((size_t)part_cap * 4u);
            size_t g_tot = off_gng + 256u;

            size_t c_sz_k = align256((size_t)cpu_cap * 4u);
            size_t c_sz_c = align256((size_t)cpu_cap * 8u);
            size_t c_sz_s = align256((size_t)cpu_cap * 8u);
            size_t c_sz_m = align256((size_t)cpu_cap * 4u);

            st = ensure_exec_scratch_locked(eng, lay.total);
            if (st == BM_OK) {
                st = ensure_shared_buf_locked(eng, &eng->shared_build, g_tot);
            }
            if (st == BM_OK) {
                st = ensure_cpu_tmp_locked(eng,
                                           c_sz_k + c_sz_c + c_sz_s + 2u * c_sz_m);
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            bm_olap_group_desc gdesc = *desc;
            gdesc.num_groups = part_cap;
            st = encode_group_hash_range_cb(
                eng, cb, &gdesc, 0u, g_n, 0, kb, 0u, vb, 0u, eng->shared_build,
                off_gk, eng->shared_build, off_gc, eng->shared_build, off_gs,
                eng->shared_build, off_gmn, eng->shared_build, off_gmx,
                eng->shared_build, off_gng, eng->exec_scratch.privBuf, &lay);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            int cal_wait = want_hetero_cal_wait(eng, 2, key, gpu_ns_out);
            uint64_t sig = 0ull;
            uint64_t t_commit = bm_cpu_now_ns();
            if (!cal_wait) {
                sig = ++eng->signal;
                [cb encodeSignalEvent:eng->event value:sig];
            }
            [cb commit];

            uint8_t *cbuf = (uint8_t *)eng->cpu_tmp;
            uint32_t *ck = (uint32_t *)cbuf;
            uint64_t *cc = (uint64_t *)(cbuf + c_sz_k);
            void *cs = (void *)(cbuf + c_sz_k + c_sz_c);
            void *cmn = (void *)(cbuf + c_sz_k + c_sz_c + c_sz_s);
            void *cmx = (void *)(cbuf + c_sz_k + c_sz_c + c_sz_s + c_sz_m);
            uint32_t c_ng = 0u;
            bm_olap_group_desc cdesc = *desc;
            cdesc.num_groups = cpu_cap;
            uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_olap_group_agg_range(
                &cdesc, (const uint32_t *)kb.contents, vb.contents, g_n,
                desc->n, ck, cc, cs, cmn, cmx, &c_ng, 0u);
            if (cst == BM_ERR_RANGE) {
                cst = BM_OK;
            }
            uint64_t t_cpu1 = bm_cpu_now_ns();

            bm_status gst;
            if (cal_wait) {
                [cb waitUntilCompleted];
                gst = (cb.status == MTLCommandBufferStatusCompleted)
                          ? BM_OK
                          : BM_ERR_GPU;
            } else {
                gst = wait_event_spin(eng, cb, sig);
            }
            uint64_t t_wake = bm_cpu_now_ns();
            bm_status mst = BM_OK;
            if (gst == BM_OK && cst == BM_OK) {
                const uint8_t *gb = (const uint8_t *)eng->shared_build.contents;
                uint32_t g_ng = *(const uint32_t *)(gb + off_gng);
                uint32_t g_have = g_ng < part_cap ? g_ng : part_cap;
                uint32_t c_have = c_ng < cpu_cap ? c_ng : cpu_cap;
                uint32_t merged_ng = 0u;
                mst = merge_sorted_hash_groups(
                    desc->val_dtype, G, g_have, (const uint32_t *)(gb + off_gk),
                    (const uint64_t *)(gb + off_gc), gb + off_gs, gb + off_gmn,
                    gb + off_gmx, c_have, ck, cc, cs, cmn, cmx,
                    ok != nil ? (uint32_t *)ok.contents : NULL,
                    oc != nil ? (uint64_t *)oc.contents : NULL,
                    os != nil ? os.contents : NULL,
                    omn != nil ? omn.contents : NULL,
                    omx != nil ? omx.contents : NULL, &merged_ng);
                if (g_ng > part_cap || c_ng > cpu_cap) {
                    if (g_ng > merged_ng) merged_ng = g_ng;
                    if (c_ng > merged_ng) merged_ng = c_ng;
                    if (merged_ng > G) mst = BM_ERR_RANGE;
                }
                if (out_num_groups != NULL) *out_num_groups = merged_ng;
                record_hetero_timing(eng, 2, key, desc->n, g_n, desc->n - g_n,
                                     cal_wait, cb, t_commit, t_cpu0, t_cpu1,
                                     t_wake, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return gst != BM_OK ? gst : (cst != BM_OK ? cst : mst);
        }
        pthread_mutex_unlock(&eng->lock);
        return bm_cpu_olap_group_agg(
            desc, (const uint32_t *)kb.contents, vb.contents,
            ok != nil ? (uint32_t *)ok.contents : NULL,
            oc != nil ? (uint64_t *)oc.contents : NULL,
            os != nil ? os.contents : NULL, omn != nil ? omn.contents : NULL,
            omx != nil ? omx.contents : NULL, out_num_groups, 0u);
    }

    // Pure GPU execution.
    st = ensure_shared_buf_locked(eng, &eng->shared_small, 256u);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
    if (desc->mode == BM_OLAP_GROUP_DENSE && desc->num_groups <= 262144u) {
        int can_4k = pso_supports_tg(eng->cache->group_dense_acc_tg4k, 1024u);
        olap_group_dense_layout lay =
            make_group_dense_layout(desc->n, desc->num_groups, can_4k);
        st = ensure_exec_scratch_locked(eng, lay.total);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_group_dense_range_cb(
            eng, cb, desc, 0u, desc->n, kb, 0u, vb, 0u, ok, 0u, oc, 0u, os, 0u,
            omn, 0u, omx, 0u, eng->shared_small, 0u, eng->exec_scratch.privBuf,
            &lay);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        }
        if (st == BM_OK && out_num_groups != NULL) {
            *out_num_groups = desc->num_groups;
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    olap_group_hash_layout lay =
        make_group_hash_layout(desc->n, desc->num_groups);
    st = ensure_exec_scratch_locked(eng, lay.total);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    int dense_sc = (desc->mode == BM_OLAP_GROUP_DENSE) ? 1 : 0;
    st = encode_group_hash_range_cb(
        eng, cb, desc, 0u, desc->n, dense_sc, kb, 0u, vb, 0u, ok, 0u, oc, 0u,
        os, 0u, omn, 0u, omx, 0u, eng->shared_small, 0u,
        eng->exec_scratch.privBuf, &lay);
    if (st == BM_OK) {
        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
    }
    uint32_t ng =
        (st == BM_OK) ? *(const uint32_t *)eng->shared_small.contents : 0u;
    pthread_mutex_unlock(&eng->lock);
    if (st != BM_OK) return st;
    if (out_num_groups != NULL) *out_num_groups = ng;
    return (!dense_sc && ng > desc->num_groups) ? BM_ERR_RANGE : BM_OK;
}

bm_status bm_gpu_olap_hash_join(bm_gpu_olap *eng, const bm_olap_join_desc *desc,
                                void *build_keys_buf, void *probe_keys_buf,
                                void *out_build_buf, void *out_probe_buf,
                                uint64_t *out_count, double *gpu_ns_out)
{
    bm_status st = bm_olap_join_desc_check(desc);
    if (st != BM_OK) return st;
    if (eng == NULL || out_count == NULL) return BM_ERR_ARG;
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;

    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)build_keys_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)probe_keys_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_build_buf;
    id<MTLBuffer> op = (__bridge id<MTLBuffer>)out_probe_buf;

    size_t rb = (size_t)desc->n_build * 4u;
    size_t sb = (size_t)desc->n_probe * 4u;
    size_t out_b = (size_t)desc->out_cap * 4u;
    if (desc->n_build > 0u && !check_range(bb, 0u, rb, 4u)) return BM_ERR_ARG;
    if (!check_range(pb, 0u, sb, 4u) || !check_range(op, 0u, out_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (desc->kind == BM_OLAP_JOIN_INNER && !check_range(ob, 0u, out_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(op, 0u, out_b, pb, 0u, sb) ||
        (desc->n_build > 0u && bufs_overlap(op, 0u, out_b, bb, 0u, rb))) {
        return BM_ERR_ARG;
    }
    if (desc->kind == BM_OLAP_JOIN_INNER) {
        if (bufs_overlap(ob, 0u, out_b, pb, 0u, sb) ||
            bufs_overlap(ob, 0u, out_b, op, 0u, out_b) ||
            (desc->n_build > 0u && bufs_overlap(ob, 0u, out_b, bb, 0u, rb))) {
            return BM_ERR_ARG;
        }
    }

    int any_priv = (desc->n_build > 0u && is_private_buf(bb)) ||
                   is_private_buf(pb) || is_private_buf(op) ||
                   (desc->kind == BM_OLAP_JOIN_INNER && is_private_buf(ob));

    bm_olap_mode run_mode = eng->mode;
    if ((run_mode == BM_OLAP_CPU || run_mode == BM_OLAP_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    if (run_mode == BM_OLAP_AUTO) {
        if (any_priv) {
            run_mode = BM_OLAP_GPU;
        } else if (desc->n_probe < 262144u) {
            // Below 262144 probe rows neither engine leads consistently on
            // ordinary keys, so they stay on the CPU. The exception is an INNER
            // join with one dominant key on both sides and an output buffer
            // large enough to be filled: every probe row then matches a
            // duplicate chain as long as the build side, so the cost is the
            // parallel emit of the output rather than the lookup (65536 x
            // 65536 on one key, out_cap 4M pairs: 298.6 ms on the CPU against
            // 90.8 ms). SEMI and ANTI emit one index per probe row and stay on
            // the CPU, where the same keys cost 0.203 ms against the GPU's
            // 0.708.
            run_mode = (desc->kind == BM_OLAP_JOIN_INNER &&
                        desc->out_cap >= OLAP_JOIN_HOT_MIN_OUT &&
                        olap_join_both_hot((const uint32_t *)bb.contents,
                                           desc->n_build,
                                           (const uint32_t *)pb.contents,
                                           desc->n_probe))
                           ? BM_OLAP_GPU
                           : BM_OLAP_CPU;
        } else {
            run_mode = BM_OLAP_HETERO;
        }
    }

    if (run_mode == BM_OLAP_CPU) {
        return bm_cpu_olap_hash_join(
            desc, desc->n_build > 0u ? (const uint32_t *)bb.contents : NULL,
            (const uint32_t *)pb.contents,
            desc->kind == BM_OLAP_JOIN_INNER ? (uint32_t *)ob.contents : NULL,
            (uint32_t *)op.contents, out_count, 0u);
    }

    // Empty build table fast path.
    if (desc->n_build == 0u && run_mode == BM_OLAP_HETERO) {
        return bm_cpu_olap_hash_join(
            desc, NULL, (const uint32_t *)pb.contents,
            desc->kind == BM_OLAP_JOIN_INNER ? (uint32_t *)ob.contents : NULL,
            (uint32_t *)op.contents, out_count, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    st = ensure_shared_buf_locked(eng, &eng->shared_small, 256u);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    int use_part =
        (desc->n_build >= 524288u && desc->kind == BM_OLAP_JOIN_INNER);

    if (run_mode == BM_OLAP_HETERO) {
        uint64_t key = ((uint64_t)desc->n_build << 28) ^
                       ((uint64_t)desc->n_probe << 4) ^ (uint64_t)desc->kind;
        uint32_t step = cacheline_step_u32(4u);
        uint32_t g_s = choose_split_aligned(eng, 3, key, desc->n_probe, step);
        if (g_s > 0u && g_s < desc->n_probe) {
            if (use_part) {
                olap_join_part_build_layout bl =
                    make_join_part_build_layout(desc->n_build);
                olap_join_part_probe_layout pl =
                    make_join_part_probe_layout(g_s, bl.p_count);
                st = ensure_shared_buf_locked(eng, &eng->shared_build, bl.total);
                if (st == BM_OK) {
                    st = ensure_exec_scratch_locked(eng, pl.total);
                }
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                // CB 1: Build shared immutable L2-hot partitioned build table.
                id<MTLCommandBuffer> cb1 = [eng->queue commandBuffer];
                if (cb1 == nil) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_join_part_build_cb(eng, cb1, desc->n_build, bb, 0u,
                                               eng->shared_build, &bl);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                double build_gpu_ns = 0.0;
                st = commit_and_wait_locked(
                    eng, cb1, gpu_ns_out != NULL ? &build_gpu_ns : NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                const uint8_t *hb =
                    (const uint8_t *)eng->shared_build.contents;
                const uint32_t *meta = (const uint32_t *)(hb + bl.off_meta);
                if (meta[0] == 0u) {
                    uint32_t cpu_n = desc->n_probe - g_s;
                    size_t sp_bytes =
                        align256((size_t)cpu_n * 2u * sizeof(uint32_t));
                    st = ensure_cpu_tmp_locked(eng, sp_bytes);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&eng->lock);
                        return st;
                    }
                    // CB 2: GPU probes [0, g_s) concurrently with 10-core CPU
                    // probing [g_s, n_probe) over the EXACT SAME immutable table!
                    id<MTLCommandBuffer> cb2 = [eng->queue commandBuffer];
                    if (cb2 == nil) {
                        pthread_mutex_unlock(&eng->lock);
                        return BM_ERR_METAL;
                    }
                    st = encode_join_part_probe_cb(
                        eng, cb2, desc->n_build, 0u, g_s, desc->out_cap, pb, 0u,
                        eng->shared_build, &bl, ob, 0u, op, 0u,
                        eng->shared_small, 0u, eng->exec_scratch.privBuf, &pl);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&eng->lock);
                        return st;
                    }
                    int cal_wait = want_hetero_cal_wait(eng, 3, key, gpu_ns_out);
                    uint64_t sig = 0ull;
                    uint64_t t_commit = bm_cpu_now_ns();
                    if (!cal_wait) {
                        sig = ++eng->signal;
                        [cb2 encodeSignalEvent:eng->event value:sig];
                    }
                    [cb2 commit];

                    uint32_t *c_sp = (uint32_t *)eng->cpu_tmp;
                    uint32_t c_poff[257];
                    uint32_t c_phits[256];
                    uint32_t c_nt = 0u;
                    uint64_t cpu_cnt = 0ull;
                    uint64_t t_cpu0 = bm_cpu_now_ns();
                    bm_status cst = bm_cpu_olap_hash_join_probe_part_stage1(
                        bl.p_bits, (const uint32_t *)(hb + bl.off_p_ht_off),
                        (const uint32_t *)(hb + bl.off_p_cap),
                        (const uint32_t *)(hb + bl.off_part_ht), meta[1],
                        meta[2], (const uint32_t *)pb.contents, g_s,
                        desc->n_probe, c_sp, c_poff, c_phits, &c_nt, &cpu_cnt,
                        0u);
                    uint64_t t_cpu1 = bm_cpu_now_ns();

                    bm_status gst;
                    if (cal_wait) {
                        [cb2 waitUntilCompleted];
                        gst = (cb2.status == MTLCommandBufferStatusCompleted)
                                  ? BM_OK
                                  : BM_ERR_GPU;
                    } else {
                        gst = wait_event_spin(eng, cb2, sig);
                    }
                    uint64_t t_wake = bm_cpu_now_ns();
                    if (gst == BM_OK && cst == BM_OK) {
                        uint64_t gpu_cnt =
                            *(const uint64_t *)eng->shared_small.contents;
                        uint64_t total = gpu_cnt + cpu_cnt;
                        if (cpu_cnt > 0ull && gpu_cnt < (uint64_t)desc->out_cap) {
                            bm_cpu_olap_hash_join_probe_part_stage2(
                                bl.p_count, c_sp, c_poff, c_phits, c_nt,
                                gpu_cnt, desc->out_cap, (uint32_t *)ob.contents,
                                (uint32_t *)op.contents);
                        }
                        double probe_gpu_ns = 0.0;
                        record_hetero_timing(
                            eng, 3, key, desc->n_probe, g_s, cpu_n, cal_wait,
                            cb2, t_commit, t_cpu0, t_cpu1, t_wake,
                            gpu_ns_out != NULL ? &probe_gpu_ns : NULL);
                        if (gpu_ns_out != NULL) {
                            *gpu_ns_out = build_gpu_ns + probe_gpu_ns;
                        }
                        *out_count = total;
                        pthread_mutex_unlock(&eng->lock);
                        return total > (uint64_t)desc->out_cap ? BM_ERR_RANGE
                                                               : BM_OK;
                    }
                    pthread_mutex_unlock(&eng->lock);
                    return gst != BM_OK ? gst : cst;
                }
                // Duplicate build keys detected -> fall through to exact flat+CSR!
            }

            // Shared immutable flat + conditional CSR build table for HETERO.
            olap_join_flat_layout fl =
                make_join_flat_layout(desc->n_build, g_s);
            st = ensure_shared_buf_locked(eng, &eng->shared_build, fl.total);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            // CB 1: Build shared immutable table into eng->shared_build.
            id<MTLCommandBuffer> cb1 = [eng->queue commandBuffer];
            if (cb1 == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_join_flat_cb(eng, cb1, desc, 0u, 0u, desc->out_cap, bb,
                                     0u, pb, 0u, nil, 0u, op, 0u, nil, 0u,
                                     eng->shared_build, &fl, 1);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            double build_gpu_ns = 0.0;
            st = commit_and_wait_locked(
                eng, cb1, gpu_ns_out != NULL ? &build_gpu_ns : NULL);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            const uint8_t *hb = (const uint8_t *)eng->shared_build.contents;
            const uint32_t *meta = (const uint32_t *)(hb + fl.off_meta);
            uint32_t has_dup = meta[0];
            uint32_t cpu_n = desc->n_probe - g_s;
            uint32_t cpu_cap =
                (has_dup != 0u && desc->kind == BM_OLAP_JOIN_INNER)
                    ? desc->out_cap
                    : cpu_n;
            size_t c_out_b = align256((size_t)cpu_cap * sizeof(uint32_t));
            size_t c_tmp_b =
                (has_dup == 0u) ? align256((size_t)cpu_n * sizeof(uint32_t)) : 0u;
            size_t c_tot_b =
                (desc->kind == BM_OLAP_JOIN_INNER ? 2u : 1u) * c_out_b + c_tmp_b;
            st = ensure_cpu_tmp_locked(eng, c_tot_b);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }

            // CB 2: GPU probes [0, g_s) while CPU concurrently probes [g_s, N_s)
            // reading the immutable ht / csr_off / csr_kv in eng->shared_build.
            id<MTLCommandBuffer> cb2 = [eng->queue commandBuffer];
            if (cb2 == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_join_flat_cb(
                eng, cb2, desc, 0u, g_s, desc->out_cap, bb, 0u, pb, 0u,
                desc->kind == BM_OLAP_JOIN_INNER ? ob : nil, 0u, op, 0u,
                eng->shared_small, 0u, eng->shared_build, &fl, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            int cal_wait = want_hetero_cal_wait(eng, 3, key, gpu_ns_out);
            uint64_t sig = 0ull;
            uint64_t t_commit = bm_cpu_now_ns();
            if (!cal_wait) {
                sig = ++eng->signal;
                [cb2 encodeSignalEvent:eng->event value:sig];
            }
            [cb2 commit];

            uint8_t *ct = (uint8_t *)eng->cpu_tmp;
            uint32_t *c_op = (uint32_t *)ct;
            uint32_t *c_ob = (desc->kind == BM_OLAP_JOIN_INNER)
                                 ? (uint32_t *)(ct + c_out_b)
                                 : NULL;
            uint32_t *c_tmp =
                (has_dup == 0u)
                    ? (uint32_t *)(ct +
                                   (desc->kind == BM_OLAP_JOIN_INNER ? 2u : 1u) *
                                       c_out_b)
                    : NULL;
            uint64_t cpu_cnt = 0ull;
            uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_olap_hash_join_probe_raw(
                has_dup ? 1u : 0u, has_dup ? fl.csr_cap : fl.flat_cap, meta[1],
                meta[2], (const uint32_t *)(hb + fl.off_ht),
                (const uint32_t *)(hb + fl.off_csr_off),
                (const uint32_t *)(hb + fl.off_csr_kv), desc->kind,
                (const uint32_t *)pb.contents, g_s, desc->n_probe, cpu_cap,
                c_ob, c_op, c_tmp, &cpu_cnt, 0u);
            if (cst == BM_ERR_RANGE) {
                cst = BM_OK;
            }
            uint64_t t_cpu1 = bm_cpu_now_ns();

            bm_status gst;
            if (cal_wait) {
                [cb2 waitUntilCompleted];
                gst = (cb2.status == MTLCommandBufferStatusCompleted)
                          ? BM_OK
                          : BM_ERR_GPU;
            } else {
                gst = wait_event_spin(eng, cb2, sig);
            }
            uint64_t t_wake = bm_cpu_now_ns();
            if (gst == BM_OK && cst == BM_OK) {
                uint64_t gpu_cnt =
                    *(const uint64_t *)eng->shared_small.contents;
                uint64_t total = gpu_cnt + cpu_cnt;
                if (cpu_cnt > 0ull && gpu_cnt < (uint64_t)desc->out_cap) {
                    uint64_t rem = (uint64_t)desc->out_cap - gpu_cnt;
                    uint64_t wn = cpu_cnt < rem ? cpu_cnt : rem;
                    if (wn > (uint64_t)cpu_cap) wn = (uint64_t)cpu_cap;
                    if (desc->kind == BM_OLAP_JOIN_INNER) {
                        bm_cpu_olap_copy_u32((uint32_t *)ob.contents + gpu_cnt,
                                             c_ob, (size_t)wn);
                    }
                    bm_cpu_olap_copy_u32((uint32_t *)op.contents + gpu_cnt,
                                         c_op, (size_t)wn);
                }
                double probe_gpu_ns = 0.0;
                record_hetero_timing(eng, 3, key, desc->n_probe, g_s,
                                     desc->n_probe - g_s, cal_wait, cb2,
                                     t_commit, t_cpu0, t_cpu1, t_wake,
                                     gpu_ns_out != NULL ? &probe_gpu_ns : NULL);
                if (gpu_ns_out != NULL) {
                    *gpu_ns_out = build_gpu_ns + probe_gpu_ns;
                }
                *out_count = total;
                pthread_mutex_unlock(&eng->lock);
                return total > (uint64_t)desc->out_cap ? BM_ERR_RANGE : BM_OK;
            }
            pthread_mutex_unlock(&eng->lock);
            return gst != BM_OK ? gst : cst;
        }
        pthread_mutex_unlock(&eng->lock);
        return bm_cpu_olap_hash_join(
            desc, (const uint32_t *)bb.contents, (const uint32_t *)pb.contents,
            desc->kind == BM_OLAP_JOIN_INNER ? (uint32_t *)ob.contents : NULL,
            (uint32_t *)op.contents, out_count, 0u);
    }

    // Pure GPU execution (uses L2-hot partitioned join on large PK-FK INNER!).
    if (use_part) {
        olap_join_part_build_layout bl =
            make_join_part_build_layout(desc->n_build);
        olap_join_part_probe_layout pl =
            make_join_part_probe_layout(desc->n_probe, bl.p_count);
        st = ensure_exec_scratch_locked(eng, pl.total);
        if (st == BM_OK) {
            st = ensure_shared_buf_locked(eng, &eng->shared_build, bl.total);
        }
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_join_part_build_cb(eng, cb, desc->n_build, bb, 0u,
                                       eng->shared_build, &bl);
        if (st == BM_OK) {
            st = encode_join_part_probe_cb(
                eng, cb, desc->n_build, 0u, desc->n_probe, desc->out_cap, pb,
                0u, eng->shared_build, &bl, ob, 0u, op, 0u, eng->shared_small,
                0u, eng->exec_scratch.privBuf, &pl);
        }
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        }
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        const uint8_t *hb = (const uint8_t *)eng->shared_build.contents;
        const uint32_t *meta = (const uint32_t *)(hb + bl.off_meta);
        if (meta[0] == 0u) {
            uint64_t total = *(const uint64_t *)eng->shared_small.contents;
            pthread_mutex_unlock(&eng->lock);
            *out_count = total;
            return total > (uint64_t)desc->out_cap ? BM_ERR_RANGE : BM_OK;
        }
        // Duplicate build keys found -> fall through to exact flat+CSR!
    }

    olap_join_flat_layout fl =
        make_join_flat_layout(desc->n_build, desc->n_probe);
    st = ensure_exec_scratch_locked(eng, fl.total);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_join_flat_cb(
        eng, cb, desc, 0u, desc->n_probe, desc->out_cap, bb, 0u, pb, 0u,
        desc->kind == BM_OLAP_JOIN_INNER ? ob : nil, 0u, op, 0u,
        eng->shared_small, 0u, eng->exec_scratch.privBuf, &fl, 1);
    if (st == BM_OK) {
        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
    }
    uint64_t total =
        (st == BM_OK) ? *(const uint64_t *)eng->shared_small.contents : 0ull;
    pthread_mutex_unlock(&eng->lock);
    if (st != BM_OK) return st;
    *out_count = total;
    return total > (uint64_t)desc->out_cap ? BM_ERR_RANGE : BM_OK;
}

bm_status bm_gpu_olap_filter_agg(bm_gpu_olap *eng,
                                 const bm_olap_filter_agg_desc *desc,
                                 void *col_a_buf, void *col_b_buf,
                                 void *val_buf, bm_olap_agg_result *out,
                                 double *gpu_ns_out)
{
    bm_status st = bm_olap_filter_agg_desc_check(desc);
    if (st != BM_OK) return st;
    if (eng == NULL || out == NULL) return BM_ERR_ARG;
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;

    id<MTLBuffer> ca = (__bridge id<MTLBuffer>)col_a_buf;
    id<MTLBuffer> cb_b = (__bridge id<MTLBuffer>)col_b_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)val_buf;

    if (vb == nil &&
        (desc->pred_dtype != BM_OLAP_F32 || desc->val_dtype != BM_OLAP_F32)) {
        return BM_ERR_ARG;
    }
    size_t col_sz = (size_t)desc->n * 4u;
    if (!check_range(ca, 0u, col_sz, 4u)) return BM_ERR_ARG;
    if (desc->has_col_b != 0u && !check_range(cb_b, 0u, col_sz, 4u)) {
        return BM_ERR_ARG;
    }
    if (vb != nil && !check_range(vb, 0u, col_sz, 4u)) return BM_ERR_ARG;

    int any_priv = is_private_buf(ca) ||
                   (desc->has_col_b != 0u && is_private_buf(cb_b)) ||
                   (vb != nil && is_private_buf(vb));

    bm_olap_mode run_mode = eng->mode;
    if ((run_mode == BM_OLAP_CPU || run_mode == BM_OLAP_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    if (run_mode == BM_OLAP_AUTO) {
        if (any_priv) {
            run_mode = BM_OLAP_GPU;
        } else if (desc->n < 262144u) {
            run_mode = BM_OLAP_CPU;
        } else {
            run_mode = BM_OLAP_HETERO;
        }
    }

    if (run_mode == BM_OLAP_CPU) {
        return bm_cpu_olap_filter_agg(
            desc, ca.contents, desc->has_col_b ? cb_b.contents : NULL,
            vb != nil ? vb.contents : NULL, out, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    st = ensure_shared_buf_locked(eng, &eng->shared_small, 256u);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (run_mode == BM_OLAP_HETERO) {
        uint64_t key = ((uint64_t)desc->n << 6) |
                       ((uint64_t)desc->pred_dtype << 4) |
                       ((uint64_t)desc->val_dtype << 2) |
                       ((uint64_t)desc->has_col_b << 1) |
                       (vb != nil ? 1ull : 0ull);
        uint32_t step = cacheline_step_u32(4u);
        uint32_t g_n = choose_split_aligned(eng, 4, key, desc->n, step);
        if (g_n > 0u && g_n < desc->n) {
            olap_filter_agg_layout lay = make_filter_agg_layout(g_n);
            st = ensure_exec_scratch_locked(eng, lay.total);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = encode_filter_agg_range_cb(
                eng, cb, desc, 0u, g_n, ca, 0u, desc->has_col_b ? cb_b : nil,
                0u, vb, 0u, eng->shared_small, 0u, eng->exec_scratch.privBuf,
                &lay);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            int cal_wait = want_hetero_cal_wait(eng, 4, key, gpu_ns_out);
            uint64_t sig = 0ull;
            uint64_t t_commit = bm_cpu_now_ns();
            if (!cal_wait) {
                sig = ++eng->signal;
                [cb encodeSignalEvent:eng->event value:sig];
            }
            [cb commit];

            bm_olap_agg_result cpu_res;
            uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_olap_filter_agg_range(
                desc, ca.contents, desc->has_col_b ? cb_b.contents : NULL,
                vb != nil ? vb.contents : NULL, g_n, desc->n, &cpu_res, 0u);
            uint64_t t_cpu1 = bm_cpu_now_ns();

            bm_status gst;
            if (cal_wait) {
                [cb waitUntilCompleted];
                gst = (cb.status == MTLCommandBufferStatusCompleted)
                          ? BM_OK
                          : BM_ERR_GPU;
            } else {
                gst = wait_event_spin(eng, cb, sig);
            }
            uint64_t t_wake = bm_cpu_now_ns();
            if (gst != BM_OK || cst != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return gst != BM_OK ? gst : cst;
            }
            bm_olap_agg_result gpu_res;
            memcpy(&gpu_res, eng->shared_small.contents, sizeof gpu_res);
            bm_olap_agg_result tot = gpu_res;
            tot.count += cpu_res.count;
            tot.sum_f64 += cpu_res.sum_f64;
            tot.sum_i64 += cpu_res.sum_i64;
            tot.min_f32 = fminf(tot.min_f32, cpu_res.min_f32);
            tot.max_f32 = fmaxf(tot.max_f32, cpu_res.max_f32);
            if (cpu_res.count > 0ull) {
                if (gpu_res.count == 0ull || cpu_res.min_i32 < tot.min_i32) {
                    tot.min_i32 = cpu_res.min_i32;
                }
                if (gpu_res.count == 0ull || cpu_res.max_i32 > tot.max_i32) {
                    tot.max_i32 = cpu_res.max_i32;
                }
            }
            *out = tot;
            record_hetero_timing(eng, 4, key, desc->n, g_n, desc->n - g_n,
                                 cal_wait, cb, t_commit, t_cpu0, t_cpu1, t_wake,
                                 gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            return BM_OK;
        }
        pthread_mutex_unlock(&eng->lock);
        return bm_cpu_olap_filter_agg(
            desc, ca.contents, desc->has_col_b ? cb_b.contents : NULL,
            vb != nil ? vb.contents : NULL, out, 0u);
    }

    // Pure GPU execution.
    olap_filter_agg_layout lay = make_filter_agg_layout(desc->n);
    st = ensure_exec_scratch_locked(eng, lay.total);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_filter_agg_range_cb(
        eng, cb, desc, 0u, desc->n, ca, 0u, desc->has_col_b ? cb_b : nil, 0u,
        vb, 0u, eng->shared_small, 0u, eng->exec_scratch.privBuf, &lay);
    if (st == BM_OK) {
        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
    }
    if (st == BM_OK) {
        memcpy(out, eng->shared_small.contents, sizeof *out);
    }
    pthread_mutex_unlock(&eng->lock);
    return st;
}
