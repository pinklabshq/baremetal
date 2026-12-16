// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/gbdt.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice and subsampling helpers from src/cpu_gbdt.c.
__attribute__((visibility("hidden"))) void
bm_cpu_gbdt_colsample_mask(uint32_t n_features, float colsample_bytree,
                           uint64_t seed, uint32_t tree_idx,
                           const uint8_t *base_mask, uint8_t *out_mask);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gbdt_quantize_rows_range(const bm_gbdt_quantize_desc *desc,
                                const float *x, const float *edges,
                                const uint32_t *n_bins, uint8_t *x_bin_col,
                                uint8_t *x_bin_row, uint32_t row_start,
                                uint32_t row_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gbdt_hist_feats_range(const bm_gbdt_hist_desc *desc,
                             const uint8_t *x_bin_col, const float *grad,
                             const float *hess, const uint32_t *sample_idx,
                             bm_gbdt_hist_bin *hist_out, uint32_t f_start,
                             uint32_t f_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gbdt_predict_packed_rows_range(const bm_gbdt_predict_desc *desc,
                                      const void *packed_model,
                                      size_t packed_bytes, const float *x,
                                      float *pred_out, uint32_t row_start,
                                      uint32_t row_end, uint32_t threads);

#define GBDT_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define GBDT_HETERO_CAL_CALLS 4u
#define GBDT_HETERO_RATE_WEIGHT 0.5
#define GBDT_HETERO_SNAP_RATIO 1.35
#define GBDT_HETERO_OH_CAP_NS 250000ull
#define GBDT_HETERO_HYSTERESIS 0.004
#define GBDT_HETERO_MIN_FRAC 0.20
#define GBDT_HETERO_MAX_FRAC 0.985

#define GBDT_PACKED_MAGIC 0x47424454u
#define GBDT_PACKED_VERSION 1u
#define GBDT_PACKED_HEADER_BYTES 64u
#define GBDT_TRAIN_HIST_BIN_BYTES 24u // float2 g, float2 h, uint c, uint p
#define GBDT_TRAIN_MAX_HIST_BYTES (64u * 1024u * 1024u)

typedef struct gpu_packed_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t n_trees;
    uint32_t n_features;
    uint32_t max_depth;
    uint32_t is_level_order;
    uint32_t nodes_per_tree;
    uint32_t total_nodes;
    uint32_t objective;
    uint32_t base_score_bits;
    uint32_t nodes_byte_off;
    uint32_t pad[5];
} gpu_packed_hdr;

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_gbdt_mode m)
{
    return m >= BM_GBDT_AUTO && m <= BM_GBDT_HETERO;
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

static inline int bufs_partial_overlap(id<MTLBuffer> a, size_t a_off,
                                       size_t a_len, id<MTLBuffer> b,
                                       size_t b_off, size_t b_len)
{
    if (a == b && a_off == b_off) {
        return 0;
    }
    return bufs_overlap(a, a_off, a_len, b, b_off, b_len);
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t a = stride_bytes & 127ull;
    uint64_t b = 128ull;
    while (a != 0ull) {
        uint64_t t = b % a;
        b = a;
        a = t;
    }
    return 128ull / b;
}

static inline uint64_t shape_key_4(uint32_t a, uint32_t b, uint32_t c,
                                   uint32_t d)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0x517CC1B727220A95ull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_quant_params {
    uint32_t n_samples;
    uint32_t n_features;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t has_col;
    uint32_t has_row;
    uint32_t rows_per_tg;
    uint32_t pad0;
} gpu_quant_params;

typedef struct gpu_hist_params {
    uint32_t n_samples;
    uint32_t n_features;
    uint32_t n_active;
    uint32_t f_start;
    uint32_t f_count;
    uint32_t n_tiles;
    uint32_t has_idx;
    uint32_t pad0;
} gpu_hist_params;

typedef struct gpu_hist_sub_params {
    uint32_t n_bins_tot;
    uint32_t pad0;
} gpu_hist_sub_params;

typedef struct gpu_split_params {
    uint32_t n_nodes;
    uint32_t n_features;
    uint32_t min_child_samples;
    uint32_t has_mask;
    float reg_lambda;
    float reg_alpha;
    float min_child_weight;
    float min_split_gain;
} gpu_split_params;

typedef struct gpu_part_params {
    uint32_t n_samples;
    uint32_t n_active;
    uint32_t feature;
    uint32_t split_bin;
    uint32_t default_left;
    uint32_t has_in_idx;
    uint32_t num_tiles;
    uint32_t num_chunks;
} gpu_part_params;

typedef struct gpu_predict_params {
    uint32_t n_samples;
    uint32_t n_features;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t apply_sigmoid;
    uint32_t f_pad;
    uint32_t trees_per_blk;
    uint32_t pad0;
} gpu_predict_params;

typedef struct gpu_train_params {
    uint32_t n_samples;
    uint32_t n_features;
    uint32_t max_depth;
    uint32_t depth;
    uint32_t tree_idx;
    uint32_t npt;
    uint32_t objective;
    uint32_t min_child_samples;
    uint32_t has_edges;
    uint32_t max_hist_chunks;
    uint32_t max_part_tiles;
    uint32_t loss_tgs;
    float base_score;
    float learning_rate;
    float reg_lambda;
    float reg_alpha;
    float min_child_weight;
    float min_split_gain;
} gpu_train_params;

// ---------------------------------------------------------------------------
// MSL Shared Exact IEEE-754 f64 + TwoSum Prefix
// ---------------------------------------------------------------------------

static const char kGbdtF64CommonMsl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "static inline float2 two_sum_add(float2 acc, float x) {\n"
    "    float s = acc.x + x;\n"
    "    float v = s - acc.x;\n"
    "    float e = (acc.x - (s - v)) + (x - v);\n"
    "    return isfinite(s) ? float2(s, acc.y + e) : float2(s, 0.0f);\n"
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
    "// Hardware FP32 48-bit double-float arithmetic (exact under MTLMathModeSafe).\n"
    "static inline float2 df_quick_two_sum(float a, float b) {\n"
    "    float s = a + b;\n"
    "    if (!isfinite(s)) return float2(s, 0.0f);\n"
    "    return float2(s, b - (s - a));\n"
    "}\n"
    "\n"
    "static inline float2 df_two_sum(float a, float b) {\n"
    "    float s = a + b;\n"
    "    if (!isfinite(s)) return float2(s, 0.0f);\n"
    "    float v = s - a;\n"
    "    return float2(s, (a - (s - v)) + (b - v));\n"
    "}\n"
    "\n"
    "static inline float2 df_add(float2 a, float2 b) {\n"
    "    float2 s = df_two_sum(a.x, b.x);\n"
    "    if (!isfinite(s.x)) return s;\n"
    "    float2 t = df_two_sum(a.y, b.y);\n"
    "    s.y += t.x;\n"
    "    s = df_quick_two_sum(s.x, s.y);\n"
    "    s.y += t.y;\n"
    "    return df_quick_two_sum(s.x, s.y);\n"
    "}\n"
    "\n"
    "static inline float2 df_sub(float2 a, float2 b) {\n"
    "    return df_add(a, float2(-b.x, -b.y));\n"
    "}\n"
    "\n"
    "static inline float2 df_two_prod(float a, float b) {\n"
    "    float p = a * b;\n"
    "    if (!isfinite(p)) return float2(p, 0.0f);\n"
    "    return float2(p, fma(a, b, -p));\n"
    "}\n"
    "\n"
    "static inline float2 df_mul(float2 a, float2 b) {\n"
    "    float2 p = df_two_prod(a.x, b.x);\n"
    "    if (!isfinite(p.x)) return p;\n"
    "    p.y += fma(a.x, b.y, a.y * b.x);\n"
    "    return df_quick_two_sum(p.x, p.y);\n"
    "}\n"
    "\n"
    "static inline float2 df_div(float2 a, float2 b) {\n"
    "    float q1 = a.x / b.x;\n"
    "    if (!isfinite(q1)) return float2(q1, 0.0f);\n"
    "    float2 r = df_sub(a, df_mul(b, float2(q1, 0.0f)));\n"
    "    float q2 = r.x / b.x;\n"
    "    return df_quick_two_sum(q1, q2);\n"
    "}\n"
    "\n"
    "static inline bool df_gt(float2 a, float2 b) {\n"
    "    return (a.x > b.x) || (a.x == b.x && a.y > b.y);\n"
    "}\n"
    "\n"
    "static inline bool df_ge(float2 a, float2 b) {\n"
    "    return (a.x > b.x) || (a.x == b.x && a.y >= b.y);\n"
    "}\n"
    "\n"
    "static inline float2 df_soft_thresh(float2 g, float2 alp) {\n"
    "    if (df_gt(g, alp)) return df_sub(g, alp);\n"
    "    float2 na = float2(-alp.x, -alp.y);\n"
    "    if (df_gt(na, g)) return df_add(g, alp);\n"
    "    return float2(0.0f, 0.0f);\n"
    "}\n"
    "\n"
    "static inline float2 df_leaf_weight(float2 g, float2 h, float2 lam, float2 alp) {\n"
    "    float2 denom = df_add(h, lam);\n"
    "    if (!df_gt(denom, float2(0.0f, 0.0f))) return float2(0.0f, 0.0f);\n"
    "    float2 st = df_soft_thresh(g, alp);\n"
    "    if (st.x == 0.0f && st.y == 0.0f) return float2(0.0f, 0.0f);\n"
    "    float2 w = df_div(st, denom);\n"
    "    return float2(-w.x, -w.y);\n"
    "}\n"
    "\n"
    "static inline float2 df_leaf_score(float2 g, float2 h, float2 lam, float2 alp) {\n"
    "    float2 denom = df_add(h, lam);\n"
    "    if (!df_gt(denom, float2(0.0f, 0.0f))) return float2(0.0f, 0.0f);\n"
    "    float2 st = df_soft_thresh(g, alp);\n"
    "    if (st.x == 0.0f && st.y == 0.0f) return float2(0.0f, 0.0f);\n"
    "    float2 q = df_div(st, denom);\n"
    "    float2 p = df_mul(st, q);\n"
    "    return float2(0.5f * p.x, 0.5f * p.y);\n"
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
    "    if (exp == 0xFFu) {\n"
    "        return sign | (0x7FFull << 52) | (ulong(frac) << 29);\n"
    "    }\n"
    "    ulong e = ulong(exp) + 896ull;\n"
    "    return sign | (e << 52) | (ulong(frac) << 29);\n"
    "}\n"
    "\n"
    "static inline float f64_to_f32(ulong a) {\n"
    "    uint sign = uint(a >> 63) << 31;\n"
    "    ulong ea = (a >> 52) & 0x7FFull;\n"
    "    ulong fa = a & 0xFFFFFFFFFFFFFull;\n"
    "    if (ea == 0x7FFull) {\n"
    "        if (fa != 0ull) return as_type<float>(0x7FC00000u);\n"
    "        return as_type<float>(sign | 0x7F800000u);\n"
    "    }\n"
    "    if (ea == 0ull && fa == 0ull) return as_type<float>(sign);\n"
    "    int e32 = int(ea) - 896;\n"
    "    if (e32 >= 255) return as_type<float>(sign | 0x7F800000u);\n"
    "    if (e32 <= 0) {\n"
    "        if (e32 < -24) return as_type<float>(sign);\n"
    "        ulong sig = (ea != 0ull ? (0x10000000000000ull | fa) : fa);\n"
    "        uint sh = uint(1 - e32) + 29u;\n"
    "        if (sh >= 63u) return as_type<float>(sign);\n"
    "        ulong q = sig >> sh;\n"
    "        ulong rem = sig & ((1ull << sh) - 1ull);\n"
    "        ulong half_b = 1ull << (sh - 1u);\n"
    "        if (rem > half_b || (rem == half_b && (q & 1ull) != 0ull)) q++;\n"
    "        return as_type<float>(sign | uint(q));\n"
    "    }\n"
    "    uint m23 = uint(fa >> 29);\n"
    "    ulong rem = fa & 0x1FFFFFFFull;\n"
    "    if (rem > 0x10000000ull || (rem == 0x10000000ull && (m23 & 1u) != 0u)) {\n"
    "        m23++;\n"
    "        if (m23 == 0x800000u) { m23 = 0u; e32++; if (e32 >= 255) return as_type<float>(sign | 0x7F800000u); }\n"
    "    }\n"
    "    return as_type<float>(sign | (uint(e32) << 23) | m23);\n"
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
    "static inline ulong f64_sub_bits(ulong a, ulong b) {\n"
    "    return f64_add_bits(a, b ^ (1ull << 63));\n"
    "}\n"
    "\n"
    "static inline ulong f64_mul_bits(ulong a, ulong b) {\n"
    "    ulong sr = (a ^ b) & (1ull << 63);\n"
    "    ulong ea = (a >> 52) & 0x7FFull, eb = (b >> 52) & 0x7FFull;\n"
    "    ulong fa = a & 0xFFFFFFFFFFFFFull, fb = b & 0xFFFFFFFFFFFFFull;\n"
    "    if (ea == 0x7FFull || eb == 0x7FFull) {\n"
    "        if ((ea == 0x7FFull && fa != 0ull) || (eb == 0x7FFull && fb != 0ull))\n"
    "            return 0x7FF8000000000000ull;\n"
    "        if ((a << 1) == 0ull || (b << 1) == 0ull) return 0x7FF8000000000000ull;\n"
    "        return sr | (0x7FFull << 52);\n"
    "    }\n"
    "    if ((a << 1) == 0ull || (b << 1) == 0ull) return sr;\n"
    "    ulong ma = ea != 0ull ? (0x10000000000000ull | fa) : fa;\n"
    "    ulong mb = eb != 0ull ? (0x10000000000000ull | fb) : fb;\n"
    "    int eae = ea != 0ull ? int(ea) : 1;\n"
    "    int ebe = eb != 0ull ? int(eb) : 1;\n"
    "    if (ea == 0ull) { uint lz = uint(clz(ma)) - 11u; ma <<= lz; eae -= int(lz); }\n"
    "    if (eb == 0ull) { uint lz = uint(clz(mb)) - 11u; mb <<= lz; ebe -= int(lz); }\n"
    "    // Exact 53x53 -> 106-bit product via 32-bit limbs.\n"
    "    ulong al = ma & 0xFFFFFFFFull, ah = ma >> 32;\n"
    "    ulong bl = mb & 0xFFFFFFFFull, bh = mb >> 32;\n"
    "    ulong p0 = al * bl;\n"
    "    ulong p1 = al * bh;\n"
    "    ulong p2 = ah * bl;\n"
    "    ulong p3 = ah * bh;\n"
    "    ulong mid = (p0 >> 32) + (p1 & 0xFFFFFFFFull) + (p2 & 0xFFFFFFFFull);\n"
    "    ulong hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);\n"
    "    ulong lo = (mid << 32) | (p0 & 0xFFFFFFFFull);\n"
    "    // Product sits in bits [104..105] -> hi bits [40..41].\n"
    "    int er = eae + ebe - 1023;\n"
    "    ulong sig;\n"
    "    ulong sticky;\n"
    "    if ((hi & (1ull << 41)) != 0ull) {\n"
    "        er++;\n"
    "        sig = (hi << 14) | (lo >> 50);\n"
    "        sticky = ((lo & ((1ull << 50) - 1ull)) != 0ull) ? 1ull : 0ull;\n"
    "    } else {\n"
    "        sig = (hi << 15) | (lo >> 49);\n"
    "        sticky = ((lo & ((1ull << 49) - 1ull)) != 0ull) ? 1ull : 0ull;\n"
    "    }\n"
    "    // sig has 56 bits (bits [55..3] = 53-bit mantissa, [2..0] = GRS).\n"
    "    sig |= sticky;\n"
    "    if (er <= 0) {\n"
    "        uint sh = uint(1 - er);\n"
    "        if (sh >= 58u) return sr;\n"
    "        ulong st = ((sig & ((1ull << sh) - 1ull)) != 0ull) ? 1ull : 0ull;\n"
    "        sig = (sig >> sh) | st;\n"
    "        er = 0;\n"
    "    }\n"
    "    ulong grs = sig & 7ull;\n"
    "    ulong inc = (grs > 4ull || (grs == 4ull && ((sig >> 3) & 1ull) != 0ull)) ? 1ull : 0ull;\n"
    "    ulong m = (sig >> 3) + inc;\n"
    "    if ((m & (1ull << 53)) != 0ull) { m >>= 1; er++; }\n"
    "    if (er == 0 && (m & (1ull << 52)) != 0ull) er = 1;\n"
    "    if (er >= 0x7FF) return sr | (0x7FFull << 52);\n"
    "    return sr | (ulong(er) << 52) | (m & 0xFFFFFFFFFFFFFull);\n"
    "}\n"
    "\n"
    "static inline ulong f64_div_bits(ulong a, ulong b) {\n"
    "    ulong sr = (a ^ b) & (1ull << 63);\n"
    "    ulong ea = (a >> 52) & 0x7FFull, eb = (b >> 52) & 0x7FFull;\n"
    "    ulong fa = a & 0xFFFFFFFFFFFFFull, fb = b & 0xFFFFFFFFFFFFFull;\n"
    "    if (ea == 0x7FFull || eb == 0x7FFull) {\n"
    "        if ((ea == 0x7FFull && fa != 0ull) || (eb == 0x7FFull && fb != 0ull))\n"
    "            return 0x7FF8000000000000ull;\n"
    "        if (ea == 0x7FFull && eb == 0x7FFull) return 0x7FF8000000000000ull;\n"
    "        return (ea == 0x7FFull) ? (sr | (0x7FFull << 52)) : sr;\n"
    "    }\n"
    "    if ((b << 1) == 0ull) return ((a << 1) == 0ull) ? 0x7FF8000000000000ull : (sr | (0x7FFull << 52));\n"
    "    if ((a << 1) == 0ull) return sr;\n"
    "    ulong ma = ea != 0ull ? (0x10000000000000ull | fa) : fa;\n"
    "    ulong mb = eb != 0ull ? (0x10000000000000ull | fb) : fb;\n"
    "    int eae = ea != 0ull ? int(ea) : 1;\n"
    "    int ebe = eb != 0ull ? int(eb) : 1;\n"
    "    if (ea == 0ull) { uint lz = uint(clz(ma)) - 11u; ma <<= lz; eae -= int(lz); }\n"
    "    if (eb == 0ull) { uint lz = uint(clz(mb)) - 11u; mb <<= lz; ebe -= int(lz); }\n"
    "    int er = eae - ebe + 1023;\n"
    "    if (ma < mb) { ma <<= 1; er--; }\n"
    "    ulong q = 0ull;\n"
    "    ulong rem = ma;\n"
    "    for (uint i = 0u; i < 55u; i++) {\n"
    "        q <<= 1;\n"
    "        if (rem >= mb) { rem -= mb; q |= 1ull; }\n"
    "        rem <<= 1;\n"
    "    }\n"
    "    ulong sig = (q << 1) | (rem != 0ull ? 1ull : 0ull);\n"
    "    if (er <= 0) {\n"
    "        uint sh = uint(1 - er);\n"
    "        if (sh >= 58u) return sr;\n"
    "        ulong st = ((sig & ((1ull << sh) - 1ull)) != 0ull) ? 1ull : 0ull;\n"
    "        sig = (sig >> sh) | st;\n"
    "        er = 0;\n"
    "    }\n"
    "    ulong grs = sig & 7ull;\n"
    "    ulong inc = (grs > 4ull || (grs == 4ull && ((sig >> 3) & 1ull) != 0ull)) ? 1ull : 0ull;\n"
    "    ulong m = (sig >> 3) + inc;\n"
    "    if ((m & (1ull << 53)) != 0ull) { m >>= 1; er++; }\n"
    "    if (er == 0 && (m & (1ull << 52)) != 0ull) er = 1;\n"
    "    if (er >= 0x7FF) return sr | (0x7FFull << 52);\n"
    "    return sr | (ulong(er) << 52) | (m & 0xFFFFFFFFFFFFFull);\n"
    "}\n"
    "\n"
    "static inline bool f64_is_nan(ulong a) {\n"
    "    return ((a >> 52) & 0x7FFull) == 0x7FFull && (a & 0xFFFFFFFFFFFFFull) != 0ull;\n"
    "}\n"
    "\n"
    "static inline long f64_ord_key(ulong a) {\n"
    "    if ((a << 1) == 0ull) return 0l;\n"
    "    return (a >> 63) != 0ull ? -long(a & 0x7FFFFFFFFFFFFFFFull) : long(a);\n"
    "}\n"
    "\n"
    "static inline bool f64_gt(ulong a, ulong b) {\n"
    "    if (f64_is_nan(a) || f64_is_nan(b)) return false;\n"
    "    return f64_ord_key(a) > f64_ord_key(b);\n"
    "}\n"
    "\n"
    "static inline bool f64_ge(ulong a, ulong b) {\n"
    "    if (f64_is_nan(a) || f64_is_nan(b)) return false;\n"
    "    return f64_ord_key(a) >= f64_ord_key(b);\n"
    "}\n"
    "\n"
    "static inline ulong f64_soft_thresh(ulong g, ulong alpha) {\n"
    "    if (f64_gt(g, alpha)) return f64_sub_bits(g, alpha);\n"
    "    ulong neg_a = alpha ^ (1ull << 63);\n"
    "    if (f64_gt(neg_a, g)) return f64_add_bits(g, alpha);\n"
    "    return 0ull;\n"
    "}\n"
    "\n"
    "static inline ulong f64_leaf_score(ulong g, ulong h, ulong lambda, ulong alpha) {\n"
    "    ulong denom = f64_add_bits(h, lambda);\n"
    "    if (!f64_gt(denom, 0ull)) return 0ull;\n"
    "    ulong st = f64_soft_thresh(g, alpha);\n"
    "    if ((st << 1) == 0ull) return 0ull;\n"
    "    ulong num = f64_mul_bits(0x3FE0000000000000ull, f64_mul_bits(st, st));\n"
    "    return f64_div_bits(num, denom);\n"
    "}\n"
    "\n"
    "static inline ulong f64_leaf_weight(ulong g, ulong h, ulong lambda, ulong alpha) {\n"
    "    ulong denom = f64_add_bits(h, lambda);\n"
    "    if (!f64_gt(denom, 0ull)) return 0ull;\n"
    "    ulong st = f64_soft_thresh(g, alpha);\n"
    "    if ((st << 1) == 0ull) return 0ull;\n"
    "    return f64_div_bits(st ^ (1ull << 63), denom);\n"
    "}\n"
    "\n"
    "static inline ulong two_sum_to_f64(float2 ts) {\n"
    "    return f64_add_bits(f32_to_f64_bits(ts.x), f32_to_f64_bits(ts.y));\n"
    "}\n"
    "\n"
    "static inline float stable_sigmoid(float x) {\n"
    "    if (x >= 0.0f) { float e = exp(-x); return 1.0f / (1.0f + e); }\n"
    "    float e = exp(x); return e / (1.0f + e);\n"
    "}\n"
    "\n";

// ---------------------------------------------------------------------------
// MSL Library 1: Quantize, 256-Bin Histogram + Subtraction, Split, Partition
// ---------------------------------------------------------------------------

static NSString *gbdt_core_metal_source(void)
{
    static const char body[] =
        "struct QuantP {\n"
        "    uint n_samples, n_features, row_start, row_end;\n"
        "    uint has_col, has_row, rows_per_tg, pad0;\n"
        "};\n"
        "struct HistP {\n"
        "    uint n_samples, n_features, n_active, f_start;\n"
        "    uint f_count, n_tiles, has_idx, pad0;\n"
        "};\n"
        "struct HistSubP { uint n_bins_tot, pad0; };\n"
        "struct SplitP {\n"
        "    uint n_nodes, n_features, min_child_samples, has_mask;\n"
        "    float reg_lambda, reg_alpha, min_child_weight, min_split_gain;\n"
        "};\n"
        "struct PartP {\n"
        "    uint n_samples, n_active, feature, split_bin;\n"
        "    uint default_left, has_in_idx, num_tiles, num_chunks;\n"
        "};\n"
        "struct HistBin {\n"
        "    float sum_g;\n"
        "    float sum_h;\n"
        "    uint count;\n"
        "    uint reserved;\n"
        "};\n"
        "struct HistPart {\n"
        "    float g_hi, g_lo;\n"
        "    float h_hi, h_lo;\n"
        "    uint count, pad0;\n"
        "};\n"
        "struct SplitRes {\n"
        "    int feature;\n"
        "    uint bin;\n"
        "    uint default_left;\n"
        "    uint valid;\n"
        "    float gain;\n"
        "    float left_weight;\n"
        "    float right_weight;\n"
        "    float parent_weight;\n"
        "};\n"
        "\n"
        "static inline uchar bsearch_tg_256(float x, threadgroup const float *e) {\n"
        "    uint b = 0u;\n"
        "    b += (x > e[b + 127u]) ? 128u : 0u;\n"
        "    b += (x > e[b + 63u])  ?  64u : 0u;\n"
        "    b += (x > e[b + 31u])  ?  32u : 0u;\n"
        "    b += (x > e[b + 15u])  ?  16u : 0u;\n"
        "    b += (x > e[b + 7u])   ?   8u : 0u;\n"
        "    b += (x > e[b + 3u])   ?   4u : 0u;\n"
        "    b += (x > e[b + 1u])   ?   2u : 0u;\n"
        "    b += (x > e[b + 0u])   ?   1u : 0u;\n"
        "    return isnan(x) ? uchar(255u) : uchar(b);\n"
        "}\n"
        "\n"
        "// 8 features x 32-row coalesced TG-tiled quantize + transpose.\n"
        "// 256 threads/TG (8 simdgroups): 9.5 KiB TG SRAM (3 TGs/core).\n"
        "kernel void gbdt_quantize_tile(\n"
        "    device const float *x [[buffer(0)]],\n"
        "    device const float *edges [[buffer(1)]],\n"
        "    device const uint *n_bins [[buffer(2)]],\n"
        "    device uchar *x_bin_col [[buffer(3)]],\n"
        "    device uchar *x_bin_row [[buffer(4)]],\n"
        "    constant QuantP &P [[buffer(5)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint f0 = tgid.x * 8u;\n"
        "    uint r_chunk0 = P.row_start + tgid.y * P.rows_per_tg;\n"
        "    uint r_chunk1 = min(r_chunk0 + P.rows_per_tg, P.row_end);\n"
        "    if (f0 >= P.n_features || r_chunk0 >= r_chunk1) return;\n"
        "    uint nf_tg = min(8u, P.n_features - f0);\n"
        "    threadgroup float s_edges[8 * 256];\n"
        "    threadgroup float s_x[32 * 9];\n"
        "    threadgroup uchar s_b[32 * 9];\n"
        "    for (uint lf = 0u; lf < nf_tg; lf++) {\n"
        "        uint nb = clamp(n_bins[f0 + lf], 1u, 255u);\n"
        "        uint ne = nb - 1u;\n"
        "        float ev = (lid < ne) ? edges[ulong(f0 + lf) * 256ul + lid] : INFINITY;\n"
        "        s_edges[lf * 256u + lid] = ev;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint lr = lid >> 3, lc = lid & 7u;\n"
        "    uint F = P.n_features, N = P.n_samples;\n"
        "    for (uint r0 = r_chunk0; r0 < r_chunk1; r0 += 32u) {\n"
        "        uint r = r0 + lr;\n"
        "        float v = (r < r_chunk1 && lc < nf_tg) ? x[ulong(r) * F + (f0 + lc)] : 0.0f;\n"
        "        s_x[lr * 9u + lc] = v;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg < nf_tg) {\n"
        "            uint rr = r0 + ln;\n"
        "            if (rr < r_chunk1) {\n"
        "                uchar bin = bsearch_tg_256(s_x[ln * 9u + sg], s_edges + sg * 256u);\n"
        "                if (P.has_col != 0u) {\n"
        "                    x_bin_col[ulong(f0 + sg) * N + rr] = bin;\n"
        "                }\n"
        "                if (P.has_row != 0u) {\n"
        "                    s_b[ln * 9u + sg] = bin;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (P.has_row != 0u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (r < r_chunk1 && lc < nf_tg) {\n"
        "                x_bin_row[ulong(r) * F + (f0 + lc)] = s_b[lr * 9u + lc];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// 256-bin histogram Pass 1: 128T (4 private SIMDgroup banks, zero bank\n"
        "// sharing, 12.5 KiB TG = high occupancy) + 1024-sample bucket-scatter +\n"
        "// branchless 48-bit TwoSum (zero global atomics, zero atomic_float).\n"
        "kernel void gbdt_hist_pass1(\n"
        "    device const uchar *x_bin_col [[buffer(0)]],\n"
        "    device const float *grad [[buffer(1)]],\n"
        "    device const float *hess [[buffer(2)]],\n"
        "    device const uint *sample_idx [[buffer(3)]],\n"
        "    device HistPart *parts [[buffer(4)]],\n"
        "    constant HistP &P [[buffer(5)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint lf = tgid.x, tile = tgid.y;\n"
        "    if (lf >= P.f_count || tile >= P.n_tiles) return;\n"
        "    uint f = P.f_start + lf;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint bank = sg * 256u;\n"
        "    uint b0 = lid, b1 = lid + 128u;\n"
        "    float2 rg0 = float2(0.0f, 0.0f), rh0 = float2(0.0f, 0.0f);\n"
        "    float2 rg1 = float2(0.0f, 0.0f), rh1 = float2(0.0f, 0.0f);\n"
        "    uint rc0 = 0u, rc1 = 0u;\n"
        "\n"
        "    threadgroup atomic_uint tg_cnt[1024];\n"
        "    threadgroup float tg_g[1024];\n"
        "    threadgroup float tg_h[1024];\n"
        "    threadgroup uint s_sg[4];\n"
        "    threadgroup atomic_uint heavy_n;\n"
        "    threadgroup uint heavy_b[16], heavy_c[16], heavy_base[16];\n"
        "    threadgroup float2 sg_g[4], sg_h[4];\n"
        "    threadgroup float2 bc_g, bc_h;\n"
        "\n"
        "    uint chunk = (P.n_active + P.n_tiles - 1u) / P.n_tiles;\n"
        "    uint lo = tile * chunk;\n"
        "    uint hi = min(lo + chunk, P.n_active);\n"
        "    device const uchar *col = x_bin_col + ulong(f) * P.n_samples;\n"
        "\n"
        "    for (uint tbase = lo; tbase < hi; tbase += 1024u) {\n"
        "        for (uint i = lid; i < 1024u; i += 128u) {\n"
        "            atomic_store_explicit(&tg_cnt[i], 0u, memory_order_relaxed);\n"
        "        }\n"
        "        if (lid == 0u) atomic_store_explicit(&heavy_n, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        ushort rb[8], rpos[8];\n"
        "        float gv[8], hv[8];\n"
        "        if (P.has_idx == 0u) {\n"
        "            if (tbase + 1024u <= hi) {\n"
        "                uint base_i = tbase + lid * 4u;\n"
        "                uchar4 ba = uchar4(((device const packed_uchar4 *)(col + base_i))[0]);\n"
        "                float4 ga = float4(((device const packed_float4 *)(grad + base_i))[0]);\n"
        "                float4 ha = float4(((device const packed_float4 *)(hess + base_i))[0]);\n"
        "                uint base_b = base_i + 512u;\n"
        "                uchar4 bb = uchar4(((device const packed_uchar4 *)(col + base_b))[0]);\n"
        "                float4 gb = float4(((device const packed_float4 *)(grad + base_b))[0]);\n"
        "                float4 hb = float4(((device const packed_float4 *)(hess + base_b))[0]);\n"
        "                rb[0]=ba.x; gv[0]=ga.x; hv[0]=ha.x; rb[1]=ba.y; gv[1]=ga.y; hv[1]=ha.y;\n"
        "                rb[2]=ba.z; gv[2]=ga.z; hv[2]=ha.z; rb[3]=ba.w; gv[3]=ga.w; hv[3]=ha.w;\n"
        "                rb[4]=bb.x; gv[4]=gb.x; hv[4]=hb.x; rb[5]=bb.y; gv[5]=gb.y; hv[5]=hb.y;\n"
        "                rb[6]=bb.z; gv[6]=gb.z; hv[6]=hb.z; rb[7]=bb.w; gv[7]=gb.w; hv[7]=hb.w;\n"
        "                for (uint w = 0u; w < 8u; w++) {\n"
        "                    rpos[w] = ushort(atomic_fetch_add_explicit(&tg_cnt[bank + uint(rb[w])], 1u, memory_order_relaxed));\n"
        "                }\n"
        "            } else {\n"
        "                for (uint w = 0u; w < 8u; w++) {\n"
        "                    uint idx = tbase + w * 128u + lid;\n"
        "                    if (idx < hi) {\n"
        "                        uint bv = uint(col[idx]);\n"
        "                        rb[w] = ushort(bv); gv[w] = grad[idx]; hv[w] = hess[idx];\n"
        "                        rpos[w] = ushort(atomic_fetch_add_explicit(&tg_cnt[bank + bv], 1u, memory_order_relaxed));\n"
        "                    } else { rb[w] = 256u; gv[w] = 0.0f; hv[w] = 0.0f; rpos[w] = 0u; }\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint w = 0u; w < 8u; w++) {\n"
        "                uint k = tbase + w * 128u + lid;\n"
        "                if (k < hi) {\n"
        "                    uint row = sample_idx[k];\n"
        "                    if (row < P.n_samples) {\n"
        "                        uint bv = uint(col[row]);\n"
        "                        rb[w] = ushort(bv); gv[w] = grad[row]; hv[w] = hess[row];\n"
        "                        rpos[w] = ushort(atomic_fetch_add_explicit(&tg_cnt[bank + bv], 1u, memory_order_relaxed));\n"
        "                    } else { rb[w] = 256u; gv[w] = 0.0f; hv[w] = 0.0f; rpos[w] = 0u; }\n"
        "                } else { rb[w] = 256u; gv[w] = 0.0f; hv[w] = 0.0f; rpos[w] = 0u; }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint c0_0 = atomic_load_explicit(&tg_cnt[b0], memory_order_relaxed);\n"
        "        uint c0_1 = atomic_load_explicit(&tg_cnt[256u + b0], memory_order_relaxed);\n"
        "        uint c0_2 = atomic_load_explicit(&tg_cnt[512u + b0], memory_order_relaxed);\n"
        "        uint c0_3 = atomic_load_explicit(&tg_cnt[768u + b0], memory_order_relaxed);\n"
        "        uint c1_0 = atomic_load_explicit(&tg_cnt[b1], memory_order_relaxed);\n"
        "        uint c1_1 = atomic_load_explicit(&tg_cnt[256u + b1], memory_order_relaxed);\n"
        "        uint c1_2 = atomic_load_explicit(&tg_cnt[512u + b1], memory_order_relaxed);\n"
        "        uint c1_3 = atomic_load_explicit(&tg_cnt[768u + b1], memory_order_relaxed);\n"
        "        uint tot0 = c0_0 + c0_1 + c0_2 + c0_3;\n"
        "        uint tot1 = c1_0 + c1_1 + c1_2 + c1_3;\n"
        "        uint pair = tot0 + tot1;\n"
        "        uint pre = simd_prefix_exclusive_sum(pair);\n"
        "        if (ln == 31u) s_sg[sg] = pre + pair;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 4u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 4u) s_sg[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint base0 = s_sg[sg] + pre;\n"
        "        uint base1 = base0 + tot0;\n"
        "        atomic_store_explicit(&tg_cnt[b0], base0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[256u + b0], base0 + c0_0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[512u + b0], base0 + c0_0 + c0_1, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[768u + b0], base0 + c0_0 + c0_1 + c0_2, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[b1], base1, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[256u + b1], base1 + c1_0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[512u + b1], base1 + c1_0 + c1_1, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[768u + b1], base1 + c1_0 + c1_1 + c1_2, memory_order_relaxed);\n"
        "        if (tot0 > 64u) {\n"
        "            uint hidx = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed);\n"
        "            if (hidx < 16u) { heavy_b[hidx] = b0; heavy_c[hidx] = tot0; heavy_base[hidx] = base0; }\n"
        "        }\n"
        "        if (tot1 > 64u) {\n"
        "            uint hidx = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed);\n"
        "            if (hidx < 16u) { heavy_b[hidx] = b1; heavy_c[hidx] = tot1; heavy_base[hidx] = base1; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint w = 0u; w < 8u; w++) {\n"
        "            if (rb[w] < 256u) {\n"
        "                uint dst = atomic_load_explicit(&tg_cnt[bank + uint(rb[w])], memory_order_relaxed) + uint(rpos[w]);\n"
        "                tg_g[dst] = gv[w];\n"
        "                tg_h[dst] = hv[w];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint hn = atomic_load_explicit(&heavy_n, memory_order_relaxed);\n"
        "\n"
        "        if (tot0 > 0u && tot0 <= 64u) {\n"
        "            rc0 += tot0;\n"
        "            for (uint j = 0u; j < tot0; j++) {\n"
        "                rg0 = two_sum_add(rg0, tg_g[base0 + j]);\n"
        "                rh0 = two_sum_add(rh0, tg_h[base0 + j]);\n"
        "            }\n"
        "        }\n"
        "        if (tot1 > 0u && tot1 <= 64u) {\n"
        "            rc1 += tot1;\n"
        "            for (uint j = 0u; j < tot1; j++) {\n"
        "                rg1 = two_sum_add(rg1, tg_g[base1 + j]);\n"
        "                rh1 = two_sum_add(rh1, tg_h[base1 + j]);\n"
        "            }\n"
        "        }\n"
        "        for (uint h = 0u; h < hn; h++) {\n"
        "            uint hb_id = heavy_b[h], hc = heavy_c[h], hbase = heavy_base[h];\n"
        "            float2 lg = float2(0.0f, 0.0f), lh = float2(0.0f, 0.0f);\n"
        "            for (uint j = lid; j < hc; j += 128u) {\n"
        "                lg = two_sum_add(lg, tg_g[hbase + j]);\n"
        "                lh = two_sum_add(lh, tg_h[hbase + j]);\n"
        "            }\n"
        "            for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                lg = two_sum_merge(lg, float2(simd_shuffle_xor(lg.x, d), simd_shuffle_xor(lg.y, d)));\n"
        "                lh = two_sum_merge(lh, float2(simd_shuffle_xor(lh.x, d), simd_shuffle_xor(lh.y, d)));\n"
        "            }\n"
        "            if (ln == 0u) { sg_g[sg] = lg; sg_h[sg] = lh; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == 0u) {\n"
        "                float2 ag = sg_g[0], ah = sg_h[0];\n"
        "                for (uint s = 1u; s < 4u; s++) {\n"
        "                    ag = two_sum_merge(ag, sg_g[s]);\n"
        "                    ah = two_sum_merge(ah, sg_h[s]);\n"
        "                }\n"
        "                bc_g = ag; bc_h = ah;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (b0 == hb_id) { rg0 = two_sum_merge(rg0, bc_g); rh0 = two_sum_merge(rh0, bc_h); rc0 += hc; }\n"
        "            if (b1 == hb_id) { rg1 = two_sum_merge(rg1, bc_g); rh1 = two_sum_merge(rh1, bc_h); rc1 += hc; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    ulong pout = (ulong(tile) * P.f_count + lf) * 256ul;\n"
        "    HistPart hp0 = {rg0.x, rg0.y, rh0.x, rh0.y, rc0, 0u};\n"
        "    HistPart hp1 = {rg1.x, rg1.y, rh1.x, rh1.y, rc1, 0u};\n"
        "    parts[pout + b0] = hp0;\n"
        "    parts[pout + b1] = hp1;\n"
        "}\n"
        "\n"
        "// Pass 2: Hardware 48-bit double-float merge across threadgroup partials.\n"
        "kernel void gbdt_hist_merge(\n"
        "    device const HistPart *parts [[buffer(0)]],\n"
        "    device HistBin *hist_out [[buffer(1)]],\n"
        "    constant HistP &P [[buffer(2)]],\n"
        "    uint lf [[threadgroup_position_in_grid]],\n"
        "    uint b [[thread_index_in_threadgroup]]) {\n"
        "    if (lf >= P.f_count) return;\n"
        "    float2 sg = float2(0.0f, 0.0f), sh = float2(0.0f, 0.0f);\n"
        "    uint sc = 0u;\n"
        "    for (uint t = 0u; t < P.n_tiles; t++) {\n"
        "        HistPart hp = parts[(ulong(t) * P.f_count + lf) * 256ul + b];\n"
        "        sg = df_add(sg, float2(hp.g_hi, hp.g_lo));\n"
        "        sh = df_add(sh, float2(hp.h_hi, hp.h_lo));\n"
        "        sc += hp.count;\n"
        "    }\n"
        "    uint f = P.f_start + lf;\n"
        "    HistBin hb;\n"
        "    hb.sum_g = sg.x + sg.y;\n"
        "    hb.sum_h = sh.x + sh.y;\n"
        "    hb.count = sc;\n"
        "    hb.reserved = 0u;\n"
        "    hist_out[ulong(f) * 256ul + b] = hb;\n"
        "}\n"
        "\n"
        "kernel void gbdt_hist_zero(\n"
        "    device HistBin *hist_out [[buffer(0)]],\n"
        "    constant HistSubP &P [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_bins_tot) return;\n"
        "    HistBin z = {0.0f, 0.0f, 0u, 0u};\n"
        "    hist_out[gid] = z;\n"
        "}\n"
        "\n"
        "kernel void gbdt_hist_sub(\n"
        "    device const HistBin *hp [[buffer(0)]],\n"
        "    device const HistBin *hs [[buffer(1)]],\n"
        "    device HistBin *hout [[buffer(2)]],\n"
        "    constant HistSubP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_bins_tot) return;\n"
        "    HistBin a = hp[gid], b = hs[gid];\n"
        "    HistBin o;\n"
        "    o.sum_g = a.sum_g - b.sum_g;\n"
        "    o.sum_h = a.sum_h - b.sum_h;\n"
        "    o.count = (a.count >= b.count) ? (a.count - b.count) : 0u;\n"
        "    o.reserved = 0u;\n"
        "    hout[gid] = o;\n"
        "}\n"
        "\n"
        "// Hardware 48-bit double-float regularized best-split finder (1 TG = 128T per node).\n"
        "static inline bool split_better(float2 g1, int f1, uint b1, uint dl1,\n"
        "                                float2 g2, int f2, uint b2, uint dl2) {\n"
        "    if (f1 < 0) return false;\n"
        "    if (f2 < 0) return true;\n"
        "    if (df_gt(g1, g2)) return true;\n"
        "    if (df_gt(g2, g1)) return false;\n"
        "    if (f1 != f2) return f1 < f2;\n"
        "    if (b1 != b2) return b1 < b2;\n"
        "    return dl1 > dl2;\n"
        "}\n"
        "\n"
        "kernel void gbdt_find_splits(\n"
        "    device const HistBin *hist [[buffer(0)]],\n"
        "    device const uchar *fmask [[buffer(1)]],\n"
        "    device SplitRes *out [[buffer(2)]],\n"
        "    constant SplitP &P [[buffer(3)]],\n"
        "    uint node [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (node >= P.n_nodes) return;\n"
        "    float2 lam = float2(P.reg_lambda, 0.0f);\n"
        "    float2 alp = float2(P.reg_alpha, 0.0f);\n"
        "    float2 mcw = float2(P.min_child_weight, 0.0f);\n"
        "    float2 gam = float2(P.min_split_gain, 0.0f);\n"
        "    float2 z0 = float2(0.0f, 0.0f);\n"
        "    uint mcs = P.min_child_samples;\n"
        "    device const HistBin *nh = hist + ulong(node) * ulong(P.n_features) * 256ul;\n"
        "\n"
        "    int best_f = -1;\n"
        "    uint best_b = 0u, best_dl = 1u;\n"
        "    float2 best_gain = z0, best_lw = z0, best_rw = z0;\n"
        "    float2 local_pw = z0;\n"
        "    uint local_pw_f = 0xFFFFFFFFu;\n"
        "\n"
        "    for (uint f = lid; f < P.n_features; f += 128u) {\n"
        "        if (P.has_mask != 0u && fmask[f] == 0u) continue;\n"
        "        device const HistBin *hb = nh + ulong(f) * 256ul;\n"
        "        float2 g_fin = z0, h_fin = z0;\n"
        "        uint c_fin = 0u;\n"
        "        for (uint b = 0u; b < 255u; b++) {\n"
        "            g_fin = two_sum_add(g_fin, hb[b].sum_g);\n"
        "            h_fin = two_sum_add(h_fin, hb[b].sum_h);\n"
        "            c_fin += hb[b].count;\n"
        "        }\n"
        "        g_fin = df_quick_two_sum(g_fin.x, g_fin.y);\n"
        "        h_fin = df_quick_two_sum(h_fin.x, h_fin.y);\n"
        "        float2 g_miss = float2(hb[255].sum_g, 0.0f);\n"
        "        float2 h_miss = float2(hb[255].sum_h, 0.0f);\n"
        "        uint c_miss = hb[255].count;\n"
        "        float2 g_tot = df_add(g_fin, g_miss);\n"
        "        float2 h_tot = df_add(h_fin, h_miss);\n"
        "        if (local_pw_f == 0xFFFFFFFFu) {\n"
        "            local_pw = df_leaf_weight(g_tot, h_tot, lam, alp);\n"
        "            local_pw_f = f;\n"
        "        }\n"
        "        float2 p_score = df_leaf_score(g_tot, h_tot, lam, alp);\n"
        "        float2 g0 = z0, h0 = z0;\n"
        "        uint c0 = 0u;\n"
        "        for (uint b = 0u; b < 255u; b++) {\n"
        "            g0 = df_add(g0, float2(hb[b].sum_g, 0.0f));\n"
        "            h0 = df_add(h0, float2(hb[b].sum_h, 0.0f));\n"
        "            c0 += hb[b].count;\n"
        "            float2 g1 = df_sub(g_fin, g0);\n"
        "            float2 h1 = df_sub(h_fin, h0);\n"
        "            uint c1 = c_fin - c0;\n"
        "            if (b < 254u) {\n"
        "                uint cl = c0 + c_miss, cr = c1;\n"
        "                float2 hl = df_add(h0, h_miss), hr = h1;\n"
        "                if (cl >= mcs && cr >= mcs && df_ge(hl, mcw) && df_ge(hr, mcw)) {\n"
        "                    float2 gl = df_add(g0, g_miss), gr = g1;\n"
        "                    float2 sc = df_add(df_leaf_score(gl, hl, lam, alp),\n"
        "                                       df_leaf_score(gr, hr, lam, alp));\n"
        "                    float2 gain = df_sub(df_sub(sc, p_score), gam);\n"
        "                    if (df_gt(gain, z0) && split_better(gain, int(f), b, 1u, best_gain, best_f, best_b, best_dl)) {\n"
        "                        best_gain = gain; best_f = int(f); best_b = b; best_dl = 1u;\n"
        "                        best_lw = df_leaf_weight(gl, hl, lam, alp);\n"
        "                        best_rw = df_leaf_weight(gr, hr, lam, alp);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (c_miss > 0u) {\n"
        "                uint cl = c0, cr = c1 + c_miss;\n"
        "                float2 hl = h0, hr = df_add(h1, h_miss);\n"
        "                if (cl >= mcs && cr >= mcs && df_ge(hl, mcw) && df_ge(hr, mcw)) {\n"
        "                    float2 gl = g0, gr = df_add(g1, g_miss);\n"
        "                    float2 sc = df_add(df_leaf_score(gl, hl, lam, alp),\n"
        "                                       df_leaf_score(gr, hr, lam, alp));\n"
        "                    float2 gain = df_sub(df_sub(sc, p_score), gam);\n"
        "                    if (df_gt(gain, z0) && split_better(gain, int(f), b, 0u, best_gain, best_f, best_b, best_dl)) {\n"
        "                        best_gain = gain; best_f = int(f); best_b = b; best_dl = 0u;\n"
        "                        best_lw = df_leaf_weight(gl, hl, lam, alp);\n"
        "                        best_rw = df_leaf_weight(gr, hr, lam, alp);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 s_gain[128], s_lw[128], s_rw[128], s_pw[128];\n"
        "    threadgroup int s_f[128];\n"
        "    threadgroup uint s_b[128], s_dl[128], s_pwf[128];\n"
        "    s_gain[lid] = best_gain; s_lw[lid] = best_lw; s_rw[lid] = best_rw;\n"
        "    s_f[lid] = best_f; s_b[lid] = best_b; s_dl[lid] = best_dl;\n"
        "    s_pw[lid] = local_pw; s_pwf[lid] = local_pw_f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint stride = 64u; stride > 0u; stride >>= 1) {\n"
        "        if (lid < stride) {\n"
        "            uint o = lid + stride;\n"
        "            if (split_better(s_gain[o], s_f[o], s_b[o], s_dl[o],\n"
        "                             s_gain[lid], s_f[lid], s_b[lid], s_dl[lid])) {\n"
        "                s_gain[lid] = s_gain[o]; s_lw[lid] = s_lw[o]; s_rw[lid] = s_rw[o];\n"
        "                s_f[lid] = s_f[o]; s_b[lid] = s_b[o]; s_dl[lid] = s_dl[o];\n"
        "            }\n"
        "            if (s_pwf[o] < s_pwf[lid]) {\n"
        "                s_pwf[lid] = s_pwf[o]; s_pw[lid] = s_pw[o];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        SplitRes sr;\n"
        "        if (s_f[0] >= 0) {\n"
        "            sr.feature = s_f[0]; sr.bin = s_b[0]; sr.default_left = s_dl[0]; sr.valid = 1u;\n"
        "            sr.gain = s_gain[0].x + s_gain[0].y;\n"
        "            sr.left_weight = s_lw[0].x + s_lw[0].y;\n"
        "            sr.right_weight = s_rw[0].x + s_rw[0].y;\n"
        "            sr.parent_weight = s_pw[0].x + s_pw[0].y;\n"
        "        } else {\n"
        "            sr.feature = -1; sr.bin = 0u; sr.default_left = 1u; sr.valid = 0u;\n"
        "            sr.gain = 0.0f; sr.left_weight = 0.0f; sr.right_weight = 0.0f;\n"
        "            sr.parent_weight = s_pw[0].x + s_pw[0].y;\n"
        "        }\n"
        "        out[node] = sr;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1-bit simd_ballot order-preserving 2-way sample partition.\n"
        "kernel void gbdt_part_count(\n"
        "    device const uchar *x_bin_col [[buffer(0)]],\n"
        "    device const uint *in_idx [[buffer(1)]],\n"
        "    device uint *bitmask [[buffer(2)]],\n"
        "    device uint *tile_cnt [[buffer(3)]],\n"
        "    constant PartP &P [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (tgid >= P.num_tiles) return;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint tile_off = tgid * 4096u;\n"
        "    uint bm_base = tgid * 128u;\n"
        "    device const uchar *col = x_bin_col + ulong(P.feature) * P.n_samples;\n"
        "    uint sg_cnt = 0u;\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint rel = tile_off + w * 256u + lid;\n"
        "        bool go_l = false;\n"
        "        if (rel < P.n_active) {\n"
        "            uint row = (P.has_in_idx != 0u) ? in_idx[rel] : rel;\n"
        "            uchar b = (row < P.n_samples) ? col[row] : uchar(255u);\n"
        "            go_l = (b == 255u) ? (P.default_left != 0u) : (uint(b) <= P.split_bin);\n"
        "        }\n"
        "        uint vote = uint(simd_vote::vote_t(simd_ballot(go_l)));\n"
        "        if (ln == 0u) {\n"
        "            bitmask[bm_base + w * 8u + sg] = vote;\n"
        "            sg_cnt += popcount(vote);\n"
        "        }\n"
        "    }\n"
        "    threadgroup uint s_sg[8];\n"
        "    if (ln == 0u) s_sg[sg] = sg_cnt;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        tile_cnt[tgid] = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3] +\n"
        "                         s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gbdt_part_scan_chunks(\n"
        "    constant uint4 &dims [[buffer(0)]],\n"
        "    device uint *tile_cnt [[buffer(1)]],\n"
        "    device uint *chunk_sum [[buffer(2)]],\n"
        "    uint ch [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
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
        "kernel void gbdt_part_scan_global(\n"
        "    constant uint4 &dims [[buffer(0)]],\n"
        "    device uint *chunk_sum [[buffer(1)]],\n"
        "    device uint *total_out [[buffer(2)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint s_sg[8];\n"
        "    threadgroup uint block_tot;\n"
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
        "        if (lid == 255u) block_tot = s_sg[7] + pre + c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        carry += block_tot;\n"
        "    }\n"
        "    if (lid == 0u) total_out[0] = carry;\n"
        "}\n"
        "\n"
        "kernel void gbdt_part_scatter(\n"
        "    device const uint *in_idx [[buffer(0)]],\n"
        "    device const uint *bitmask [[buffer(1)]],\n"
        "    device const uint *tile_off_in [[buffer(2)]],\n"
        "    device const uint *chunk_off_in [[buffer(3)]],\n"
        "    device const uint *total_left_in [[buffer(4)]],\n"
        "    device uint *out_idx [[buffer(5)]],\n"
        "    constant PartP &P [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (tgid >= P.num_tiles) return;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint tot_left = total_left_in[0];\n"
        "    uint left_base = chunk_off_in[tgid >> 8] + tile_off_in[tgid];\n"
        "    uint tile_row0 = tgid * 4096u;\n"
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
        "        uint rel = tile_row0 + w * 256u + lid;\n"
        "        if (rel < P.n_active) {\n"
        "            uint mask_before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "            uint l_before = left_base + s_sg[sg] + popcount(vote & mask_before);\n"
        "            bool go_l = ((vote >> ln) & 1u) != 0u;\n"
        "            uint dst = go_l ? l_before : (tot_left + (rel - l_before));\n"
        "            out_idx[dst] = (P.has_in_idx != 0u) ? in_idx[rel] : rel;\n"
        "        }\n"
        "        left_base += wave_tot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithFormat:@"%s%s", kGbdtF64CommonMsl, body];
}

// ---------------------------------------------------------------------------
// MSL Library 2: Single-CB Multi-Tree GPU Trainer & Batched Forest Inference
// ---------------------------------------------------------------------------

static NSString *gbdt_train_predict_metal_source(void)
{
    static const char body[] =
        "struct TrainP {\n"
        "    uint n_samples, n_features, max_depth, depth;\n"
        "    uint tree_idx, npt, objective, min_child_samples;\n"
        "    uint has_edges, max_hist_chunks, max_part_tiles, loss_tgs;\n"
        "    float base_score, learning_rate, reg_lambda, reg_alpha;\n"
        "    float min_child_weight, min_split_gain;\n"
        "};\n"
        "struct TrainHistBin {\n"
        "    float2 g;\n"
        "    float2 h;\n"
        "    uint count;\n"
        "    uint pad0;\n"
        "};\n"
        "struct FeatSplit {\n"
        "    float2 gain;\n"
        "    float2 lw;\n"
        "    float2 rw;\n"
        "    float2 pw;\n"
        "    uint bin;\n"
        "    uint dl;\n"
        "    uint valid;\n"
        "    uint pad0;\n"
        "};\n"
        "struct HistPart {\n"
        "    float g_hi, g_lo;\n"
        "    float h_hi, h_lo;\n"
        "    uint count, pad0;\n"
        "};\n"
        "struct NodeRange {\n"
        "    uint start, end, active, pad0;\n"
        "};\n"
        "struct PredictP {\n"
        "    uint n_samples, n_features, row_start, row_end;\n"
        "    uint apply_sigmoid, f_pad, trees_per_blk, pad0;\n"
        "};\n"
        "struct PackedHdr {\n"
        "    uint magic, version, n_trees, n_features;\n"
        "    uint max_depth, is_level_order, nodes_per_tree, total_nodes;\n"
        "    uint objective, base_score_bits, nodes_byte_off;\n"
        "    uint pad[5];\n"
        "};\n"
        "struct FlatNode { float val; uint meta; };\n"
        "struct GenNode { float val; uint meta; int left; int right; };\n"
        "\n"
        "static inline bool tr_split_better(float2 g1, int f1, uint b1, uint dl1,\n"
        "                                   float2 g2, int f2, uint b2, uint dl2) {\n"
        "    if (f1 < 0) return false;\n"
        "    if (f2 < 0) return true;\n"
        "    if (df_gt(g1, g2)) return true;\n"
        "    if (df_gt(g2, g1)) return false;\n"
        "    if (f1 != f2) return f1 < f2;\n"
        "    if (b1 != b2) return b1 < b2;\n"
        "    return dl1 > dl2;\n"
        "}\n"
        "\n"
        "kernel void gbdt_train_init_pred_gh(\n"
        "    device const float *y [[buffer(0)]],\n"
        "    device float *pred [[buffer(1)]],\n"
        "    device float2 *gh [[buffer(2)]],\n"
        "    constant TrainP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_samples) return;\n"
        "    float pr = P.base_score;\n"
        "    float yi = y[gid];\n"
        "    pred[gid] = pr;\n"
        "    if (P.objective == 0u) {\n"
        "        gh[gid] = float2(pr - yi, 1.0f);\n"
        "    } else {\n"
        "        float p = stable_sigmoid(pr);\n"
        "        gh[gid] = float2(p - yi, p * (1.0f - p));\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gbdt_train_init_tree(\n"
        "    device NodeRange *ranges [[buffer(0)]],\n"
        "    device int *split_feat [[buffer(1)]],\n"
        "    device uchar *split_bin [[buffer(2)]],\n"
        "    device uchar *def_left [[buffer(3)]],\n"
        "    device float *split_thr [[buffer(4)]],\n"
        "    device int *left_c [[buffer(5)]],\n"
        "    device int *right_c [[buffer(6)]],\n"
        "    device float *leaf_v [[buffer(7)]],\n"
        "    device uint4 *hist_jobs [[buffer(8)]],\n"
        "    device uint2 *small_spans [[buffer(9)]],\n"
        "    constant TrainP &P [[buffer(10)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < P.npt) {\n"
        "        NodeRange r = {0u, 0u, 0u, 0u};\n"
        "        if (gid == 0u) { r.start = 0u; r.end = P.n_samples; r.active = 1u; }\n"
        "        ranges[gid] = r;\n"
        "        ulong u = ulong(P.tree_idx) * P.npt + gid;\n"
        "        split_feat[u] = -1;\n"
        "        split_bin[u] = uchar(0u);\n"
        "        def_left[u] = uchar(1u);\n"
        "        split_thr[u] = 0.0f;\n"
        "        left_c[u] = -1;\n"
        "        right_c[u] = -1;\n"
        "        leaf_v[u] = 0.0f;\n"
        "    }\n"
        "    uint chunk = (P.n_samples + P.max_hist_chunks - 1u) / P.max_hist_chunks;\n"
        "    if (chunk == 0u) chunk = 1u;\n"
        "    if (gid < P.max_hist_chunks) {\n"
        "        uint lo = gid * chunk;\n"
        "        uint hi = min(lo + chunk, P.n_samples);\n"
        "        hist_jobs[gid] = (lo < hi) ? uint4(0u, lo, hi, 1u) : uint4(0u, 0u, 0u, 0u);\n"
        "    }\n"
        "    if (gid == 0u) {\n"
        "        uint act = (P.n_samples + chunk - 1u) / chunk;\n"
        "        small_spans[0] = uint2(0u, min(act, P.max_hist_chunks));\n"
        "    }\n"
        "}\n"
        "\n"
        "// Plans small-child histogram chunks and subtraction pairs for depth >= 1.\n"
        "kernel void gbdt_train_plan_level(\n"
        "    device const NodeRange *ranges [[buffer(0)]],\n"
        "    device uint4 *hist_jobs [[buffer(1)]],\n"
        "    device uint2 *small_spans [[buffer(2)]],\n"
        "    device uint4 *sub_pairs [[buffer(3)]],\n"
        "    constant TrainP &P [[buffer(4)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (lid != 0u) return;\n"
        "    uint k_prev = 1u << (P.depth - 1u);\n"
        "    uint k_cur = k_prev << 1;\n"
        "    uint p_base = k_prev - 1u;\n"
        "    for (uint i = 0u; i < k_cur; i++) small_spans[i] = uint2(0u, 0u);\n"
        "    for (uint i = 0u; i < k_prev; i++) sub_pairs[i] = uint4(0u, 0u, 0u, 0u);\n"
        "    for (uint i = 0u; i < P.max_hist_chunks; i++) hist_jobs[i] = uint4(0u, 0u, 0u, 0u);\n"
        "\n"
        "    uint tot_small = 0u;\n"
        "    uint n_active_small = 0u;\n"
        "    for (uint pl = 0u; pl < k_prev; pl++) {\n"
        "        uint pu = p_base + pl;\n"
        "        if (ranges[pu].active != 2u) continue;\n"
        "        uint lu = 2u * pu + 1u;\n"
        "        uint ru = 2u * pu + 2u;\n"
        "        uint len_l = ranges[lu].end - ranges[lu].start;\n"
        "        uint len_r = ranges[ru].end - ranges[ru].start;\n"
        "        uint sl = (len_l <= len_r) ? (2u * pl) : (2u * pl + 1u);\n"
        "        uint ll = sl ^ 1u;\n"
        "        uint slen = (len_l <= len_r) ? len_l : len_r;\n"
        "        sub_pairs[pl] = uint4(pl, sl, ll, 1u);\n"
        "        if (slen > 0u) { tot_small += slen; n_active_small++; }\n"
        "    }\n"
        "    if (n_active_small == 0u) return;\n"
        "    uint extra_budget = (P.max_hist_chunks > n_active_small)\n"
        "                            ? (P.max_hist_chunks - n_active_small) : 0u;\n"
        "    uint c_cur = 0u;\n"
        "    for (uint pl = 0u; pl < k_prev; pl++) {\n"
        "        uint4 sp = sub_pairs[pl];\n"
        "        if (sp.w == 0u) continue;\n"
        "        uint su = (k_cur - 1u) + sp.y;\n"
        "        uint s0 = ranges[su].start, s1 = ranges[su].end;\n"
        "        uint slen = s1 - s0;\n"
        "        if (slen == 0u) continue;\n"
        "        uint extra = (tot_small > 0u) ? uint((ulong(slen) * ulong(extra_budget)) / ulong(tot_small)) : 0u;\n"
        "        uint nc = 1u + extra;\n"
        "        if (c_cur + nc > P.max_hist_chunks) nc = P.max_hist_chunks - c_cur;\n"
        "        if (nc == 0u) continue;\n"
        "        uint c_start = c_cur;\n"
        "        uint step = (slen + nc - 1u) / nc;\n"
        "        for (uint q = 0u; q < nc; q++) {\n"
        "            uint lo = s0 + q * step;\n"
        "            uint hi = min(lo + step, s1);\n"
        "            if (lo < hi) {\n"
        "                hist_jobs[c_cur++] = uint4(sp.y, lo, hi, 1u);\n"
        "            }\n"
        "        }\n"
        "        small_spans[sp.y] = uint2(c_start, c_cur);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Batched 128T (4 private SIMDgroup banks, 12.5 KiB TG) bucket-scatter + TwoSum.\n"
        "kernel void gbdt_train_hist_batch(\n"
        "    device const uchar *x_bin_col [[buffer(0)]],\n"
        "    device const float2 *gh [[buffer(1)]],\n"
        "    device const uint *sample_idx [[buffer(2)]],\n"
        "    device const uchar *tmask [[buffer(3)]],\n"
        "    device const uint4 *hist_jobs [[buffer(4)]],\n"
        "    device HistPart *parts [[buffer(5)]],\n"
        "    constant TrainP &P [[buffer(6)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint f = tgid.x, job_id = tgid.y;\n"
        "    if (f >= P.n_features || job_id >= P.max_hist_chunks) return;\n"
        "    if (tmask[f] == 0u) return;\n"
        "    uint4 jb = hist_jobs[job_id];\n"
        "    if (jb.w == 0u || jb.y >= jb.z) return;\n"
        "    uint lo = jb.y, hi = jb.z;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint bank = sg * 256u;\n"
        "    uint b0 = lid, b1 = lid + 128u;\n"
        "    float2 rg0 = float2(0.0f, 0.0f), rh0 = float2(0.0f, 0.0f);\n"
        "    float2 rg1 = float2(0.0f, 0.0f), rh1 = float2(0.0f, 0.0f);\n"
        "    uint rc0 = 0u, rc1 = 0u;\n"
        "\n"
        "    threadgroup atomic_uint tg_cnt[1024];\n"
        "    threadgroup float tg_g[1024];\n"
        "    threadgroup float tg_h[1024];\n"
        "    threadgroup uint s_sg[4];\n"
        "    threadgroup atomic_uint heavy_n;\n"
        "    threadgroup uint heavy_b[16], heavy_c[16], heavy_base[16];\n"
        "    threadgroup float2 sg_g[4], sg_h[4];\n"
        "    threadgroup float2 bc_g, bc_h;\n"
        "    device const uchar *col = x_bin_col + ulong(f) * P.n_samples;\n"
        "\n"
        "    for (uint tbase = lo; tbase < hi; tbase += 1024u) {\n"
        "        for (uint i = lid; i < 1024u; i += 128u) {\n"
        "            atomic_store_explicit(&tg_cnt[i], 0u, memory_order_relaxed);\n"
        "        }\n"
        "        if (lid == 0u) atomic_store_explicit(&heavy_n, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        ushort rb[8], rpos[8];\n"
        "        float gv[8], hv[8];\n"
        "        if (P.depth == 0u) {\n"
        "            if (tbase + 1024u <= hi) {\n"
        "                uint base_i = tbase + lid * 4u;\n"
        "                uchar4 ba = uchar4(((device const packed_uchar4 *)(col + base_i))[0]);\n"
        "                uchar4 bb = uchar4(((device const packed_uchar4 *)(col + base_i + 512u))[0]);\n"
        "                float2 v0 = gh[base_i+0u], v1 = gh[base_i+1u], v2 = gh[base_i+2u], v3 = gh[base_i+3u];\n"
        "                float2 v4 = gh[base_i+512u], v5 = gh[base_i+513u], v6 = gh[base_i+514u], v7 = gh[base_i+515u];\n"
        "                rb[0]=ba.x; gv[0]=v0.x; hv[0]=v0.y; rb[1]=ba.y; gv[1]=v1.x; hv[1]=v1.y;\n"
        "                rb[2]=ba.z; gv[2]=v2.x; hv[2]=v2.y; rb[3]=ba.w; gv[3]=v3.x; hv[3]=v3.y;\n"
        "                rb[4]=bb.x; gv[4]=v4.x; hv[4]=v4.y; rb[5]=bb.y; gv[5]=v5.x; hv[5]=v5.y;\n"
        "                rb[6]=bb.z; gv[6]=v6.x; hv[6]=v6.y; rb[7]=bb.w; gv[7]=v7.x; hv[7]=v7.y;\n"
        "                for (uint w = 0u; w < 8u; w++) {\n"
        "                    rpos[w] = ushort(atomic_fetch_add_explicit(&tg_cnt[bank + uint(rb[w])], 1u, memory_order_relaxed));\n"
        "                }\n"
        "            } else {\n"
        "                for (uint w = 0u; w < 8u; w++) {\n"
        "                    uint idx = tbase + w * 128u + lid;\n"
        "                    if (idx < hi) {\n"
        "                        uint bv = uint(col[idx]); float2 v = gh[idx];\n"
        "                        rb[w] = ushort(bv); gv[w] = v.x; hv[w] = v.y;\n"
        "                        rpos[w] = ushort(atomic_fetch_add_explicit(&tg_cnt[bank + bv], 1u, memory_order_relaxed));\n"
        "                    } else { rb[w] = 256u; gv[w] = 0.0f; hv[w] = 0.0f; rpos[w] = 0u; }\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint w = 0u; w < 8u; w++) {\n"
        "                uint k = tbase + w * 128u + lid;\n"
        "                if (k < hi) {\n"
        "                    uint row = sample_idx[k];\n"
        "                    uint bv = uint(col[row]); float2 v = gh[row];\n"
        "                    rb[w] = ushort(bv); gv[w] = v.x; hv[w] = v.y;\n"
        "                    rpos[w] = ushort(atomic_fetch_add_explicit(&tg_cnt[bank + bv], 1u, memory_order_relaxed));\n"
        "                } else { rb[w] = 256u; gv[w] = 0.0f; hv[w] = 0.0f; rpos[w] = 0u; }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint c0_0 = atomic_load_explicit(&tg_cnt[b0], memory_order_relaxed);\n"
        "        uint c0_1 = atomic_load_explicit(&tg_cnt[256u + b0], memory_order_relaxed);\n"
        "        uint c0_2 = atomic_load_explicit(&tg_cnt[512u + b0], memory_order_relaxed);\n"
        "        uint c0_3 = atomic_load_explicit(&tg_cnt[768u + b0], memory_order_relaxed);\n"
        "        uint c1_0 = atomic_load_explicit(&tg_cnt[b1], memory_order_relaxed);\n"
        "        uint c1_1 = atomic_load_explicit(&tg_cnt[256u + b1], memory_order_relaxed);\n"
        "        uint c1_2 = atomic_load_explicit(&tg_cnt[512u + b1], memory_order_relaxed);\n"
        "        uint c1_3 = atomic_load_explicit(&tg_cnt[768u + b1], memory_order_relaxed);\n"
        "        uint tot0 = c0_0 + c0_1 + c0_2 + c0_3;\n"
        "        uint tot1 = c1_0 + c1_1 + c1_2 + c1_3;\n"
        "        uint pair = tot0 + tot1;\n"
        "        uint pre = simd_prefix_exclusive_sum(pair);\n"
        "        if (ln == 31u) s_sg[sg] = pre + pair;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 4u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 4u) s_sg[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint base0 = s_sg[sg] + pre;\n"
        "        uint base1 = base0 + tot0;\n"
        "        atomic_store_explicit(&tg_cnt[b0], base0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[256u + b0], base0 + c0_0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[512u + b0], base0 + c0_0 + c0_1, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[768u + b0], base0 + c0_0 + c0_1 + c0_2, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[b1], base1, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[256u + b1], base1 + c1_0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[512u + b1], base1 + c1_0 + c1_1, memory_order_relaxed);\n"
        "        atomic_store_explicit(&tg_cnt[768u + b1], base1 + c1_0 + c1_1 + c1_2, memory_order_relaxed);\n"
        "        if (tot0 > 64u) {\n"
        "            uint hidx = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed);\n"
        "            if (hidx < 16u) { heavy_b[hidx] = b0; heavy_c[hidx] = tot0; heavy_base[hidx] = base0; }\n"
        "        }\n"
        "        if (tot1 > 64u) {\n"
        "            uint hidx = atomic_fetch_add_explicit(&heavy_n, 1u, memory_order_relaxed);\n"
        "            if (hidx < 16u) { heavy_b[hidx] = b1; heavy_c[hidx] = tot1; heavy_base[hidx] = base1; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint w = 0u; w < 8u; w++) {\n"
        "            if (rb[w] < 256u) {\n"
        "                uint dst = atomic_load_explicit(&tg_cnt[bank + uint(rb[w])], memory_order_relaxed) + uint(rpos[w]);\n"
        "                tg_g[dst] = gv[w]; tg_h[dst] = hv[w];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint hn = atomic_load_explicit(&heavy_n, memory_order_relaxed);\n"
        "\n"
        "        if (tot0 > 0u && tot0 <= 64u) {\n"
        "            rc0 += tot0;\n"
        "            for (uint j = 0u; j < tot0; j++) {\n"
        "                rg0 = two_sum_add(rg0, tg_g[base0 + j]);\n"
        "                rh0 = two_sum_add(rh0, tg_h[base0 + j]);\n"
        "            }\n"
        "        }\n"
        "        if (tot1 > 0u && tot1 <= 64u) {\n"
        "            rc1 += tot1;\n"
        "            for (uint j = 0u; j < tot1; j++) {\n"
        "                rg1 = two_sum_add(rg1, tg_g[base1 + j]);\n"
        "                rh1 = two_sum_add(rh1, tg_h[base1 + j]);\n"
        "            }\n"
        "        }\n"
        "        for (uint h = 0u; h < hn; h++) {\n"
        "            uint hb_id = heavy_b[h], hc = heavy_c[h], hbase = heavy_base[h];\n"
        "            float2 lg = float2(0.0f, 0.0f), lh = float2(0.0f, 0.0f);\n"
        "            for (uint j = lid; j < hc; j += 128u) {\n"
        "                lg = two_sum_add(lg, tg_g[hbase + j]);\n"
        "                lh = two_sum_add(lh, tg_h[hbase + j]);\n"
        "            }\n"
        "            for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "                lg = two_sum_merge(lg, float2(simd_shuffle_xor(lg.x, d), simd_shuffle_xor(lg.y, d)));\n"
        "                lh = two_sum_merge(lh, float2(simd_shuffle_xor(lh.x, d), simd_shuffle_xor(lh.y, d)));\n"
        "            }\n"
        "            if (ln == 0u) { sg_g[sg] = lg; sg_h[sg] = lh; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == 0u) {\n"
        "                float2 ag = sg_g[0], ah = sg_h[0];\n"
        "                for (uint s = 1u; s < 4u; s++) {\n"
        "                    ag = two_sum_merge(ag, sg_g[s]);\n"
        "                    ah = two_sum_merge(ah, sg_h[s]);\n"
        "                }\n"
        "                bc_g = ag; bc_h = ah;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (b0 == hb_id) { rg0 = two_sum_merge(rg0, bc_g); rh0 = two_sum_merge(rh0, bc_h); rc0 += hc; }\n"
        "            if (b1 == hb_id) { rg1 = two_sum_merge(rg1, bc_g); rh1 = two_sum_merge(rh1, bc_h); rc1 += hc; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    ulong pout = (ulong(job_id) * P.n_features + f) * 256ul;\n"
        "    HistPart hp0 = {rg0.x, rg0.y, rh0.x, rh0.y, rc0, 0u};\n"
        "    HistPart hp1 = {rg1.x, rg1.y, rh1.x, rh1.y, rc1, 0u};\n"
        "    parts[pout + b0] = hp0;\n"
        "    parts[pout + b1] = hp1;\n"
        "}\n"
        "\n"
        "// Merges partials into hardware 48-bit double-float internal node histograms.\n"
        "kernel void gbdt_train_hist_merge(\n"
        "    device const HistPart *parts [[buffer(0)]],\n"
        "    device const uchar *tmask [[buffer(1)]],\n"
        "    device const uint2 *small_spans [[buffer(2)]],\n"
        "    device TrainHistBin *hist_cur [[buffer(3)]],\n"
        "    constant TrainP &P [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint b [[thread_index_in_threadgroup]]) {\n"
        "    uint f = tgid.x, loc = tgid.y;\n"
        "    uint k_cur = 1u << P.depth;\n"
        "    if (f >= P.n_features || loc >= k_cur) return;\n"
        "    uint2 sp = small_spans[loc];\n"
        "    if (sp.x >= sp.y) return;\n"
        "    float2 sg = float2(0.0f, 0.0f), sh = float2(0.0f, 0.0f);\n"
        "    uint sc = 0u;\n"
        "    if (tmask[f] != 0u) {\n"
        "        for (uint c = sp.x; c < sp.y; c++) {\n"
        "            HistPart hp = parts[(ulong(c) * P.n_features + f) * 256ul + b];\n"
        "            sg = df_add(sg, float2(hp.g_hi, hp.g_lo));\n"
        "            sh = df_add(sh, float2(hp.h_hi, hp.h_lo));\n"
        "            sc += hp.count;\n"
        "        }\n"
        "    }\n"
        "    TrainHistBin tb = {sg, sh, sc, 0u};\n"
        "    hist_cur[(ulong(loc) * P.n_features + f) * 256ul + b] = tb;\n"
        "}\n"
        "\n"
        "// Hardware 48-bit double-float sibling subtraction H[large] = H[parent] - H[small].\n"
        "kernel void gbdt_train_hist_sub(\n"
        "    device const TrainHistBin *hist_prev [[buffer(0)]],\n"
        "    device const uchar *tmask [[buffer(1)]],\n"
        "    device const uint4 *sub_pairs [[buffer(2)]],\n"
        "    device TrainHistBin *hist_cur [[buffer(3)]],\n"
        "    constant TrainP &P [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint b [[thread_index_in_threadgroup]]) {\n"
        "    uint f = tgid.x, pl = tgid.y;\n"
        "    uint k_prev = 1u << (P.depth - 1u);\n"
        "    if (f >= P.n_features || pl >= k_prev) return;\n"
        "    if (tmask[f] == 0u) return;\n"
        "    uint4 sp = sub_pairs[pl];\n"
        "    if (sp.w == 0u) return;\n"
        "    TrainHistBin hp = hist_prev[(ulong(sp.x) * P.n_features + f) * 256ul + b];\n"
        "    TrainHistBin hs = hist_cur[(ulong(sp.y) * P.n_features + f) * 256ul + b];\n"
        "    TrainHistBin hl;\n"
        "    hl.g = df_sub(hp.g, hs.g);\n"
        "    hl.h = df_sub(hp.h, hs.h);\n"
        "    hl.count = (hp.count >= hs.count) ? (hp.count - hs.count) : 0u;\n"
        "    hl.pad0 = 0u;\n"
        "    hist_cur[(ulong(sp.z) * P.n_features + f) * 256ul + b] = hl;\n"
        "}\n"
        "\n"
        "// Stage 1 parallel split scan: 1 TG (256T = 1 thread/bin) per (feature, node).\n"
        "// 100% coalesced reads + 8-step 48-bit parallel prefix scan + 1-step gain eval.\n"
        "kernel void gbdt_train_find_splits_feat(\n"
        "    device const TrainHistBin *hist_cur [[buffer(0)]],\n"
        "    device const uchar *tmask [[buffer(1)]],\n"
        "    device const NodeRange *ranges [[buffer(2)]],\n"
        "    device FeatSplit *feat_out [[buffer(3)]],\n"
        "    constant TrainP &P [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint b [[thread_index_in_threadgroup]]) {\n"
        "    uint f = tgid.x, loc = tgid.y;\n"
        "    uint k_cur = 1u << P.depth;\n"
        "    if (f >= P.n_features || loc >= k_cur) return;\n"
        "    uint u = (k_cur - 1u) + loc;\n"
        "    if (ranges[u].active != 1u) return;\n"
        "    ulong fo = ulong(loc) * P.n_features + f;\n"
        "    float2 z0 = float2(0.0f, 0.0f);\n"
        "    if (tmask[f] == 0u) {\n"
        "        if (b == 0u) { FeatSplit fs = {z0, z0, z0, z0, 0u, 1u, 0u, 0u}; feat_out[fo] = fs; }\n"
        "        return;\n"
        "    }\n"
        "    TrainHistBin my_b = hist_cur[(ulong(loc) * P.n_features + f) * 256ul + b];\n"
        "    float2 gv = (b < 255u) ? my_b.g : z0;\n"
        "    float2 hv = (b < 255u) ? my_b.h : z0;\n"
        "    uint cv = (b < 255u) ? my_b.count : 0u;\n"
        "    uint sg = b >> 5, ln = b & 31u;\n"
        "    for (ushort d = 1u; d < 32u; d <<= 1) {\n"
        "        float2 pg = float2(simd_shuffle_up(gv.x, d), simd_shuffle_up(gv.y, d));\n"
        "        float2 ph = float2(simd_shuffle_up(hv.x, d), simd_shuffle_up(hv.y, d));\n"
        "        uint pc = simd_shuffle_up(cv, d);\n"
        "        if (ln >= d) { gv = df_add(gv, pg); hv = df_add(hv, ph); cv += pc; }\n"
        "    }\n"
        "    threadgroup float2 s_pg[8], s_ph[8];\n"
        "    threadgroup uint s_pc[8];\n"
        "    threadgroup float2 tg_gfin, tg_hfin, tg_gmiss, tg_hmiss;\n"
        "    threadgroup uint tg_cfin, tg_cmiss;\n"
        "    if (ln == 31u) { s_pg[sg] = gv; s_ph[sg] = hv; s_pc[sg] = cv; }\n"
        "    if (b == 255u) { tg_gmiss = my_b.g; tg_hmiss = my_b.h; tg_cmiss = my_b.count; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 eg = (ln < 8u) ? s_pg[ln] : z0;\n"
        "        float2 eh = (ln < 8u) ? s_ph[ln] : z0;\n"
        "        uint ec = (ln < 8u) ? s_pc[ln] : 0u;\n"
        "        for (ushort d = 1u; d < 8u; d <<= 1) {\n"
        "            float2 pg = float2(simd_shuffle_up(eg.x, d), simd_shuffle_up(eg.y, d));\n"
        "            float2 ph = float2(simd_shuffle_up(eh.x, d), simd_shuffle_up(eh.y, d));\n"
        "            uint pc = simd_shuffle_up(ec, d);\n"
        "            if (ln >= d) { eg = df_add(eg, pg); eh = df_add(eh, ph); ec += pc; }\n"
        "        }\n"
        "        if (ln == 7u) { tg_gfin = eg; tg_hfin = eh; tg_cfin = ec; }\n"
        "        float2 xg = (ln == 0u) ? z0 : float2(simd_shuffle_up(eg.x, 1u), simd_shuffle_up(eg.y, 1u));\n"
        "        float2 xh = (ln == 0u) ? z0 : float2(simd_shuffle_up(eh.x, 1u), simd_shuffle_up(eh.y, 1u));\n"
        "        uint xc = (ln == 0u) ? 0u : simd_shuffle_up(ec, 1u);\n"
        "        if (ln < 8u) { s_pg[ln] = xg; s_ph[ln] = xh; s_pc[ln] = xc; }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float2 lam = float2(P.reg_lambda, 0.0f);\n"
        "    float2 alp = float2(P.reg_alpha, 0.0f);\n"
        "    float2 mcw = float2(P.min_child_weight, 0.0f);\n"
        "    float2 gam = float2(P.min_split_gain, 0.0f);\n"
        "    uint mcs = P.min_child_samples;\n"
        "    float2 g_fin = tg_gfin, h_fin = tg_hfin;\n"
        "    uint c_fin = tg_cfin;\n"
        "    float2 g_miss = tg_gmiss, h_miss = tg_hmiss;\n"
        "    uint c_miss = tg_cmiss;\n"
        "    float2 g_tot = df_add(g_fin, g_miss);\n"
        "    float2 h_tot = df_add(h_fin, h_miss);\n"
        "    float2 p_score = df_leaf_score(g_tot, h_tot, lam, alp);\n"
        "\n"
        "    float2 bg = z0, blw = z0, brw = z0;\n"
        "    uint bvalid = 0u, bdl = 1u;\n"
        "    if (b < 255u) {\n"
        "        float2 g0 = df_add(s_pg[sg], gv);\n"
        "        float2 h0 = df_add(s_ph[sg], hv);\n"
        "        uint c0 = s_pc[sg] + cv;\n"
        "        float2 g1 = df_sub(g_fin, g0);\n"
        "        float2 h1 = df_sub(h_fin, h0);\n"
        "        uint c1 = c_fin - c0;\n"
        "        if (b < 254u) {\n"
        "            uint cl = c0 + c_miss, cr = c1;\n"
        "            float2 hl = df_add(h0, h_miss), hr = h1;\n"
        "            if (cl >= mcs && cr >= mcs && df_ge(hl, mcw) && df_ge(hr, mcw)) {\n"
        "                float2 gl = df_add(g0, g_miss), gr = g1;\n"
        "                float2 sc = df_add(df_leaf_score(gl, hl, lam, alp),\n"
        "                                   df_leaf_score(gr, hr, lam, alp));\n"
        "                float2 gain = df_sub(df_sub(sc, p_score), gam);\n"
        "                if (df_gt(gain, z0)) {\n"
        "                    bg = gain; bdl = 1u; bvalid = 1u;\n"
        "                    blw = df_leaf_weight(gl, hl, lam, alp);\n"
        "                    brw = df_leaf_weight(gr, hr, lam, alp);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (c_miss > 0u) {\n"
        "            uint cl = c0, cr = c1 + c_miss;\n"
        "            float2 hl = h0, hr = df_add(h1, h_miss);\n"
        "            if (cl >= mcs && cr >= mcs && df_ge(hl, mcw) && df_ge(hr, mcw)) {\n"
        "                float2 gl = g0, gr = df_add(g1, g_miss);\n"
        "                float2 sc = df_add(df_leaf_score(gl, hl, lam, alp),\n"
        "                                   df_leaf_score(gr, hr, lam, alp));\n"
        "                float2 gain = df_sub(df_sub(sc, p_score), gam);\n"
        "                if (df_gt(gain, z0) && (bvalid == 0u || df_gt(gain, bg))) {\n"
        "                    bg = gain; bdl = 0u; bvalid = 1u;\n"
        "                    blw = df_leaf_weight(gl, hl, lam, alp);\n"
        "                    brw = df_leaf_weight(gr, hr, lam, alp);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 r_g[256], r_lw[256], r_rw[256];\n"
        "    threadgroup uint r_b[256], r_dl[256], r_v[256];\n"
        "    r_g[b] = bg; r_lw[b] = blw; r_rw[b] = brw;\n"
        "    r_b[b] = b; r_dl[b] = bdl; r_v[b] = bvalid;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint stride = 128u; stride > 0u; stride >>= 1) {\n"
        "        if (b < stride) {\n"
        "            uint o = b + stride;\n"
        "            bool take = false;\n"
        "            if (r_v[o] != 0u) {\n"
        "                if (r_v[b] == 0u || df_gt(r_g[o], r_g[b])) take = true;\n"
        "                else if (!df_gt(r_g[b], r_g[o])) {\n"
        "                    if (r_b[o] < r_b[b] || (r_b[o] == r_b[b] && r_dl[o] > r_dl[b])) take = true;\n"
        "                }\n"
        "            }\n"
        "            if (take) {\n"
        "                r_g[b] = r_g[o]; r_lw[b] = r_lw[o]; r_rw[b] = r_rw[o];\n"
        "                r_b[b] = r_b[o]; r_dl[b] = r_dl[o]; r_v[b] = 1u;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (b == 0u) {\n"
        "        float2 pw = df_leaf_weight(g_tot, h_tot, lam, alp);\n"
        "        FeatSplit fs = {r_g[0], r_lw[0], r_rw[0], pw, r_b[0], r_dl[0], r_v[0], 0u};\n"
        "        feat_out[fo] = fs;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Stage 2 split reduce: reduces F per-feature bests per active node.\n"
        "kernel void gbdt_train_find_splits(\n"
        "    device const FeatSplit *feat_in [[buffer(0)]],\n"
        "    device const uchar *tmask [[buffer(1)]],\n"
        "    device const float *edges [[buffer(2)]],\n"
        "    device NodeRange *ranges [[buffer(3)]],\n"
        "    device int *split_feat [[buffer(4)]],\n"
        "    device uchar *split_bin [[buffer(5)]],\n"
        "    device uchar *def_left [[buffer(6)]],\n"
        "    device float *split_thr [[buffer(7)]],\n"
        "    device int *left_c [[buffer(8)]],\n"
        "    device int *right_c [[buffer(9)]],\n"
        "    device float *leaf_v [[buffer(10)]],\n"
        "    constant TrainP &P [[buffer(11)]],\n"
        "    uint loc [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint k_cur = 1u << P.depth;\n"
        "    if (loc >= k_cur) return;\n"
        "    uint u = (k_cur - 1u) + loc;\n"
        "    if (ranges[u].active != 1u) return;\n"
        "\n"
        "    float2 eta = float2(P.learning_rate, 0.0f);\n"
        "    float2 z0 = float2(0.0f, 0.0f);\n"
        "    device const FeatSplit *nf = feat_in + ulong(loc) * P.n_features;\n"
        "\n"
        "    int best_f = -1;\n"
        "    uint best_b = 0u, best_dl = 1u;\n"
        "    float2 best_gain = z0, best_lw = z0, best_rw = z0;\n"
        "    float2 local_pw = z0;\n"
        "    uint local_pw_f = 0xFFFFFFFFu;\n"
        "\n"
        "    for (uint f = lid; f < P.n_features; f += 128u) {\n"
        "        if (tmask[f] == 0u) continue;\n"
        "        FeatSplit fs = nf[f];\n"
        "        if (local_pw_f == 0xFFFFFFFFu) { local_pw = fs.pw; local_pw_f = f; }\n"
        "        if (fs.valid != 0u && tr_split_better(fs.gain, int(f), fs.bin, fs.dl, best_gain, best_f, best_b, best_dl)) {\n"
        "            best_gain = fs.gain; best_f = int(f); best_b = fs.bin; best_dl = fs.dl;\n"
        "            best_lw = fs.lw; best_rw = fs.rw;\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 s_gain[128], s_lw[128], s_rw[128], s_pw[128];\n"
        "    threadgroup int s_f[128];\n"
        "    threadgroup uint s_b[128], s_dl[128], s_pwf[128];\n"
        "    s_gain[lid] = best_gain; s_lw[lid] = best_lw; s_rw[lid] = best_rw;\n"
        "    s_f[lid] = best_f; s_b[lid] = best_b; s_dl[lid] = best_dl;\n"
        "    s_pw[lid] = local_pw; s_pwf[lid] = local_pw_f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint stride = 64u; stride > 0u; stride >>= 1) {\n"
        "        if (lid < stride) {\n"
        "            uint o = lid + stride;\n"
        "            if (tr_split_better(s_gain[o], s_f[o], s_b[o], s_dl[o],\n"
        "                                s_gain[lid], s_f[lid], s_b[lid], s_dl[lid])) {\n"
        "                s_gain[lid] = s_gain[o]; s_lw[lid] = s_lw[o]; s_rw[lid] = s_rw[o];\n"
        "                s_f[lid] = s_f[o]; s_b[lid] = s_b[o]; s_dl[lid] = s_dl[o];\n"
        "            }\n"
        "            if (s_pwf[o] < s_pwf[lid]) { s_pwf[lid] = s_pwf[o]; s_pw[lid] = s_pw[o]; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        ulong mu = ulong(P.tree_idx) * P.npt + u;\n"
        "        if (s_f[0] >= 0) {\n"
        "            uint f_b = uint(s_f[0]), b_b = s_b[0], dl_b = s_dl[0];\n"
        "            uint lu = 2u * u + 1u, ru = 2u * u + 2u;\n"
        "            split_feat[mu] = int(f_b);\n"
        "            split_bin[mu] = uchar(b_b);\n"
        "            def_left[mu] = uchar(dl_b);\n"
        "            split_thr[mu] = (P.has_edges != 0u && b_b < 254u)\n"
        "                                ? edges[ulong(f_b) * 256ul + b_b] : INFINITY;\n"
        "            left_c[mu] = int(lu);\n"
        "            right_c[mu] = int(ru);\n"
        "            ranges[u].active = 2u;\n"
        "            if (P.depth + 1u >= P.max_depth) {\n"
        "                float2 lw = df_mul(eta, s_lw[0]);\n"
        "                float2 rw = df_mul(eta, s_rw[0]);\n"
        "                leaf_v[ulong(P.tree_idx) * P.npt + lu] = lw.x + lw.y;\n"
        "                leaf_v[ulong(P.tree_idx) * P.npt + ru] = rw.x + rw.y;\n"
        "            }\n"
        "        } else {\n"
        "            ranges[u].active = 0u;\n"
        "            float2 pw = df_mul(eta, s_pw[0]);\n"
        "            leaf_v[mu] = pw.x + pw.y;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Plans batched 4096-row partition tiles for all splitting nodes at depth d.\n"
        "kernel void gbdt_train_plan_part(\n"
        "    device const NodeRange *ranges [[buffer(0)]],\n"
        "    device uint4 *part_tiles [[buffer(1)]],\n"
        "    device uint2 *node_tile_spans [[buffer(2)]],\n"
        "    constant TrainP &P [[buffer(3)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (lid != 0u) return;\n"
        "    uint k_cur = 1u << P.depth;\n"
        "    uint u_base = k_cur - 1u;\n"
        "    for (uint t = 0u; t < P.max_part_tiles; t++) part_tiles[t] = uint4(0u, 0u, 0u, 0u);\n"
        "    uint tc = 0u;\n"
        "    for (uint loc = 0u; loc < k_cur; loc++) {\n"
        "        uint u = u_base + loc;\n"
        "        if (ranges[u].active != 2u) {\n"
        "            node_tile_spans[loc] = uint2(0u, 0u);\n"
        "            continue;\n"
        "        }\n"
        "        uint s0 = ranges[u].start, s1 = ranges[u].end;\n"
        "        uint t0 = tc;\n"
        "        for (uint pos = s0; pos < s1; pos += 4096u) {\n"
        "            uint pe = min(pos + 4096u, s1);\n"
        "            part_tiles[tc++] = uint4(loc, pos, pe, 1u);\n"
        "        }\n"
        "        node_tile_spans[loc] = uint2(t0, tc);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gbdt_train_part_count(\n"
        "    device const uchar *x_bin_col [[buffer(0)]],\n"
        "    device const uint *in_idx [[buffer(1)]],\n"
        "    device const int *split_feat [[buffer(2)]],\n"
        "    device const uchar *split_bin [[buffer(3)]],\n"
        "    device const uchar *def_left [[buffer(4)]],\n"
        "    device const uint4 *part_tiles [[buffer(5)]],\n"
        "    device uint *bitmask [[buffer(6)]],\n"
        "    device uint *tile_cnt [[buffer(7)]],\n"
        "    constant TrainP &P [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (tgid >= P.max_part_tiles) return;\n"
        "    uint4 td = part_tiles[tgid];\n"
        "    if (td.w == 0u) return;\n"
        "    uint u = ((1u << P.depth) - 1u) + td.x;\n"
        "    ulong mu = ulong(P.tree_idx) * P.npt + u;\n"
        "    uint f = uint(split_feat[mu]);\n"
        "    uint sb = uint(split_bin[mu]);\n"
        "    uint dl = uint(def_left[mu]);\n"
        "    device const uchar *col = x_bin_col + ulong(f) * P.n_samples;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint bm_base = tgid * 128u;\n"
        "    uint sg_cnt = 0u;\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint pos = td.y + w * 256u + lid;\n"
        "        bool go_l = false;\n"
        "        if (pos < td.z) {\n"
        "            uint row = (P.depth == 0u) ? pos : in_idx[pos];\n"
        "            uchar b = col[row];\n"
        "            go_l = (b == 255u) ? (dl != 0u) : (uint(b) <= sb);\n"
        "        }\n"
        "        uint vote = uint(simd_vote::vote_t(simd_ballot(go_l)));\n"
        "        if (ln == 0u) {\n"
        "            bitmask[bm_base + w * 8u + sg] = vote;\n"
        "            sg_cnt += popcount(vote);\n"
        "        }\n"
        "    }\n"
        "    threadgroup uint s_sg[8];\n"
        "    if (ln == 0u) s_sg[sg] = sg_cnt;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        tile_cnt[tgid] = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3] +\n"
        "                         s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gbdt_train_part_scan(\n"
        "    device const uint2 *node_tile_spans [[buffer(0)]],\n"
        "    device uint *tile_cnt [[buffer(1)]],\n"
        "    device NodeRange *ranges [[buffer(2)]],\n"
        "    device uint *node_left_tot [[buffer(3)]],\n"
        "    constant TrainP &P [[buffer(4)]],\n"
        "    uint loc [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint k_cur = 1u << P.depth;\n"
        "    if (loc >= k_cur) return;\n"
        "    uint2 sp = node_tile_spans[loc];\n"
        "    if (sp.x >= sp.y) return;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint s_sg[8];\n"
        "    threadgroup uint blk_tot;\n"
        "    uint carry = 0u;\n"
        "    for (uint base = sp.x; base < sp.y; base += 256u) {\n"
        "        uint t = base + lid;\n"
        "        uint c = (t < sp.y) ? tile_cnt[t] : 0u;\n"
        "        uint pre = simd_prefix_exclusive_sum(c);\n"
        "        if (ln == 31u) s_sg[sg] = pre + c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) s_sg[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (t < sp.y) tile_cnt[t] = carry + s_sg[sg] + pre;\n"
        "        if (lid == 255u) blk_tot = s_sg[7] + pre + c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        carry += blk_tot;\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        node_left_tot[loc] = carry;\n"
        "        uint u = (k_cur - 1u) + loc;\n"
        "        uint s0 = ranges[u].start, s1 = ranges[u].end;\n"
        "        uint mid = s0 + carry;\n"
        "        NodeRange rl = {s0, mid, 1u, 0u};\n"
        "        NodeRange rr = {mid, s1, 1u, 0u};\n"
        "        ranges[2u * u + 1u] = rl;\n"
        "        ranges[2u * u + 2u] = rr;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gbdt_train_part_scatter(\n"
        "    device const uint *in_idx [[buffer(0)]],\n"
        "    device const uint *bitmask [[buffer(1)]],\n"
        "    device const uint *tile_off [[buffer(2)]],\n"
        "    device const NodeRange *ranges [[buffer(3)]],\n"
        "    device const uint *node_left_tot [[buffer(4)]],\n"
        "    device const uint4 *part_tiles [[buffer(5)]],\n"
        "    device uint *out_idx [[buffer(6)]],\n"
        "    constant TrainP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (tgid >= P.max_part_tiles) return;\n"
        "    uint4 td = part_tiles[tgid];\n"
        "    if (td.w == 0u) return;\n"
        "    uint loc = td.x;\n"
        "    uint u = ((1u << P.depth) - 1u) + loc;\n"
        "    uint node_s0 = ranges[u].start;\n"
        "    uint tot_l = node_left_tot[loc];\n"
        "    uint left_base = tile_off[tgid];\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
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
        "        uint pos = td.y + w * 256u + lid;\n"
        "        if (pos < td.z) {\n"
        "            uint rel = pos - node_s0;\n"
        "            uint mask_before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "            uint l_before = left_base + s_sg[sg] + popcount(vote & mask_before);\n"
        "            bool go_l = ((vote >> ln) & 1u) != 0u;\n"
        "            uint dst = node_s0 + (go_l ? l_before : (tot_l + (rel - l_before)));\n"
        "            out_idx[dst] = (P.depth == 0u) ? pos : in_idx[pos];\n"
        "        }\n"
        "        left_base += wave_tot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Applies newly trained tree t to pred[i], refreshes gh[i], and optionally\n"
        "// accumulates per-TG TwoSum training loss.\n"
        "kernel void gbdt_train_apply_tree_gh(\n"
        "    device const uchar *x_bin_col [[buffer(0)]],\n"
        "    device const float *y [[buffer(1)]],\n"
        "    device const int *split_feat [[buffer(2)]],\n"
        "    device const uchar *split_bin [[buffer(3)]],\n"
        "    device const uchar *def_left [[buffer(4)]],\n"
        "    device const float *leaf_v [[buffer(5)]],\n"
        "    device float *pred [[buffer(6)]],\n"
        "    device float2 *gh [[buffer(7)]],\n"
        "    device float2 *loss_parts [[buffer(8)]],\n"
        "    constant TrainP &P [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    ulong toff = ulong(P.tree_idx) * P.npt;\n"
        "    device const int *sf = split_feat + toff;\n"
        "    device const uchar *sb = split_bin + toff;\n"
        "    device const uchar *dl = def_left + toff;\n"
        "    device const float *lv = leaf_v + toff;\n"
        "    uint stride = P.loss_tgs * 256u;\n"
        "    float2 ls = float2(0.0f, 0.0f);\n"
        "    for (uint i = tgid * 256u + lid; i < P.n_samples; i += stride) {\n"
        "        uint u = 0u;\n"
        "        for (uint d = 0u; d < P.max_depth; d++) {\n"
        "            int f = sf[u];\n"
        "            if (f < 0) break;\n"
        "            uchar b = x_bin_col[ulong(f) * P.n_samples + i];\n"
        "            bool go_l = (b == 255u) ? (dl[u] != 0u) : (b <= sb[u]);\n"
        "            u = 2u * u + 1u + (go_l ? 0u : 1u);\n"
        "        }\n"
        "        float pr = pred[i] + lv[u];\n"
        "        pred[i] = pr;\n"
        "        float yi = y[i];\n"
        "        if (P.objective == 0u) {\n"
        "            float diff = pr - yi;\n"
        "            gh[i] = float2(diff, 1.0f);\n"
        "            if (P.depth != 0u) ls = two_sum_add(ls, 0.5f * diff * diff);\n"
        "        } else {\n"
        "            float p = stable_sigmoid(pr);\n"
        "            gh[i] = float2(p - yi, p * (1.0f - p));\n"
        "            if (P.depth != 0u) {\n"
        "                float ax = fabs(pr);\n"
        "                float e = exp(-ax);\n"
        "                float l1p = (e < 1e-4f) ? (e * (1.0f - 0.5f * e)) : log(1.0f + e);\n"
        "                float ll = (pr > 0.0f ? pr : 0.0f) + l1p - yi * pr;\n"
        "                ls = two_sum_add(ls, ll);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (P.depth == 0u) return;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
        "        float2 o = float2(simd_shuffle_xor(ls.x, d), simd_shuffle_xor(ls.y, d));\n"
        "        ls = two_sum_merge(ls, o);\n"
        "    }\n"
        "    threadgroup float2 s_sg[8];\n"
        "    if (ln == 0u) s_sg[sg] = ls;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = s_sg[0];\n"
        "        for (uint s = 1u; s < 8u; s++) tot = two_sum_merge(tot, s_sg[s]);\n"
        "        loss_parts[tgid] = tot;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gbdt_train_reduce_loss(\n"
        "    device const float2 *loss_parts [[buffer(0)]],\n"
        "    device ulong *loss_out_f64 [[buffer(1)]],\n"
        "    constant TrainP &P [[buffer(2)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (lid != 0u) return;\n"
        "    ulong sum = 0ull;\n"
        "    for (uint i = 0u; i < P.loss_tgs; i++) {\n"
        "        sum = f64_add_bits(sum, two_sum_to_f64(loss_parts[i]));\n"
        "    }\n"
        "    ulong nf = f32_to_f64_bits(float(P.n_samples));\n"
        "    // Exact ulong->f64 for n_samples > 2^24 via high/low split.\n"
        "    if (P.n_samples >= 16777216u) {\n"
        "        ulong hi = f32_to_f64_bits(float(P.n_samples & 0xFFFF0000u));\n"
        "        ulong lo = f32_to_f64_bits(float(P.n_samples & 0x0000FFFFu));\n"
        "        nf = f64_add_bits(hi, lo);\n"
        "    }\n"
        "    loss_out_f64[0] = f64_div_bits(sum, nf);\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// High-Throughput Batched Forest Inference Kernels\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "// Fast path (F <= 128): 128T (4 simdgroups) owns 32 rows staged in\n"
        "// bank-free TG SRAM sx[32 * f_pad]. Reads PackedHdr in device memory\n"
        "// so MTLStorageModePrivate packed_model buffers work seamlessly!\n"
        "kernel void gbdt_predict_tgx(\n"
        "    device const uchar *packed [[buffer(0)]],\n"
        "    device const float *x [[buffer(1)]],\n"
        "    device float *pred_out [[buffer(2)]],\n"
        "    constant PredictP &P [[buffer(3)]],\n"
        "    threadgroup float *sx [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint r0 = P.row_start + tgid * 32u;\n"
        "    if (r0 >= P.row_end) return;\n"
        "    uint rc = min(32u, P.row_end - r0);\n"
        "    uint F = P.n_features;\n"
        "    uint f_pad = P.f_pad;\n"
        "    uint tot_elems = rc * F;\n"
        "    if ((F & 3u) == 0u) {\n"
        "        uint tot_v = tot_elems >> 2;\n"
        "        uint fv = F >> 2;\n"
        "        for (uint idx = lid; idx < tot_v; idx += 128u) {\n"
        "            uint lr = idx / fv;\n"
        "            uint lf = (idx - lr * fv) << 2;\n"
        "            float4 v = float4(((device const packed_float4 *)(x + ulong(r0 + lr) * F + lf))[0]);\n"
        "            uint sbase = lr * f_pad + lf;\n"
        "            sx[sbase + 0u] = v.x; sx[sbase + 1u] = v.y;\n"
        "            sx[sbase + 2u] = v.z; sx[sbase + 3u] = v.w;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint idx = lid; idx < tot_elems; idx += 128u) {\n"
        "            uint lr = idx / F;\n"
        "            uint lf = idx - lr * F;\n"
        "            sx[lr * f_pad + lf] = x[ulong(r0 + lr) * F + lf];\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    device const PackedHdr *hdr = (device const PackedHdr *)packed;\n"
        "    uint T = hdr->n_trees;\n"
        "    uint D = hdr->max_depth;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    float acc = 0.0f;\n"
        "    if (ln < rc) {\n"
        "        threadgroup const float *xr = sx + ln * f_pad;\n"
        "        if (hdr->is_level_order != 0u) {\n"
        "            device const FlatNode *nodes = (device const FlatNode *)(packed + hdr->nodes_byte_off);\n"
        "            uint npt = hdr->nodes_per_tree;\n"
        "            uint t = sg;\n"
        "            for (; t + 4u < T; t += 8u) {\n"
        "                device const FlatNode *tn0 = nodes + ulong(t) * npt;\n"
        "                device const FlatNode *tn1 = nodes + ulong(t + 4u) * npt;\n"
        "                uint u0 = 0u, u1 = 0u;\n"
        "                for (uint d = 0u; d < D; d++) {\n"
        "                    FlatNode nd0 = tn0[u0];\n"
        "                    FlatNode nd1 = tn1[u1];\n"
        "                    uint m0 = nd0.meta, m1 = nd1.meta;\n"
        "                    float x0 = xr[m0 & 0x3FFFFFFFu];\n"
        "                    float x1 = xr[m1 & 0x3FFFFFFFu];\n"
        "                    uint gr0 = isnan(x0) ? (((m0 >> 30) & 1u) ^ 1u) : uint(x0 > nd0.val);\n"
        "                    uint gr1 = isnan(x1) ? (((m1 >> 30) & 1u) ^ 1u) : uint(x1 > nd1.val);\n"
        "                    u0 += ((m0 >> 31) != 0u) ? 0u : (u0 + 1u + gr0);\n"
        "                    u1 += ((m1 >> 31) != 0u) ? 0u : (u1 + 1u + gr1);\n"
        "                }\n"
        "                acc += tn0[u0].val + tn1[u1].val;\n"
        "            }\n"
        "            for (; t < T; t += 4u) {\n"
        "                device const FlatNode *tn = nodes + ulong(t) * npt;\n"
        "                uint u = 0u;\n"
        "                for (uint d = 0u; d < D; d++) {\n"
        "                    FlatNode nd = tn[u];\n"
        "                    uint meta = nd.meta;\n"
        "                    float xv = xr[meta & 0x3FFFFFFFu];\n"
        "                    uint go_r = isnan(xv) ? (((meta >> 30) & 1u) ^ 1u) : uint(xv > nd.val);\n"
        "                    uint is_leaf = meta >> 31;\n"
        "                    u += (is_leaf != 0u) ? 0u : (u + 1u + go_r);\n"
        "                }\n"
        "                acc += tn[u].val;\n"
        "            }\n"
        "        } else {\n"
        "            device const uint *toff = (device const uint *)(packed + 64u);\n"
        "            device const GenNode *gnodes = (device const GenNode *)(packed + hdr->nodes_byte_off);\n"
        "            for (uint t = sg; t < T; t += 4u) {\n"
        "                device const GenNode *tn = gnodes + toff[t];\n"
        "                uint u = 0u;\n"
        "                for (uint d = 0u; d < D; d++) {\n"
        "                    GenNode nd = tn[u];\n"
        "                    if ((nd.meta & 0x80000000u) != 0u) break;\n"
        "                    float xv = xr[nd.meta & 0x3FFFFFFFu];\n"
        "                    uint go_r = isnan(xv) ? (((nd.meta >> 30) & 1u) ^ 1u) : uint(xv > nd.val);\n"
        "                    u = uint(go_r != 0u ? nd.right : nd.left);\n"
        "                }\n"
        "                acc += tn[u].val;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sp[4 * 32];\n"
        "    sp[sg * 32u + ln] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u && ln < rc) {\n"
        "        float tot = as_type<float>(hdr->base_score_bits) +\n"
        "                    sp[ln] + sp[32u + ln] + sp[64u + ln] + sp[96u + ln];\n"
        "        pred_out[r0 + ln] = (P.apply_sigmoid != 0u) ? stable_sigmoid(tot) : tot;\n"
        "    }\n"
        "}\n"
        "\n"
        "// General / wide-F path (F > 128): 128 rows/TG with optional TG tree caching.\n"
        "kernel void gbdt_predict_wide(\n"
        "    device const uchar *packed [[buffer(0)]],\n"
        "    device const float *x [[buffer(1)]],\n"
        "    device float *pred_out [[buffer(2)]],\n"
        "    constant PredictP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint r = P.row_start + tgid * 128u + lid;\n"
        "    device const PackedHdr *hdr = (device const PackedHdr *)packed;\n"
        "    uint T = hdr->n_trees;\n"
        "    uint D = hdr->max_depth;\n"
        "    uint F = P.n_features;\n"
        "    bool valid = (r < P.row_end);\n"
        "    float acc = as_type<float>(hdr->base_score_bits);\n"
        "    if (hdr->is_level_order != 0u) {\n"
        "        device const FlatNode *nodes = (device const FlatNode *)(packed + hdr->nodes_byte_off);\n"
        "        uint npt = hdr->nodes_per_tree;\n"
        "        threadgroup FlatNode st[2048];\n"
        "        if (npt <= 2048u) {\n"
        "            uint tb = 2048u / npt;\n"
        "            for (uint t0 = 0u; t0 < T; t0 += tb) {\n"
        "                uint cnt = min(tb, T - t0);\n"
        "                uint tot_n = cnt * npt;\n"
        "                for (uint i = lid; i < tot_n; i += 128u) {\n"
        "                    st[i] = nodes[ulong(t0) * npt + i];\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (valid) {\n"
        "                    device const float *xr = x + ulong(r) * F;\n"
        "                    for (uint lt = 0u; lt < cnt; lt++) {\n"
        "                        threadgroup const FlatNode *tn = st + lt * npt;\n"
        "                        uint u = 0u;\n"
        "                        for (uint d = 0u; d < D; d++) {\n"
        "                            FlatNode nd = tn[u];\n"
        "                            uint meta = nd.meta;\n"
        "                            float xv = xr[meta & 0x3FFFFFFFu];\n"
        "                            uint go_r = isnan(xv) ? (((meta >> 30) & 1u) ^ 1u) : uint(xv > nd.val);\n"
        "                            uint is_leaf = meta >> 31;\n"
        "                            u += (is_leaf != 0u) ? 0u : (u + 1u + go_r);\n"
        "                        }\n"
        "                        acc += tn[u].val;\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        } else if (valid) {\n"
        "            device const float *xr = x + ulong(r) * F;\n"
        "            for (uint t = 0u; t < T; t++) {\n"
        "                device const FlatNode *tn = nodes + ulong(t) * npt;\n"
        "                uint u = 0u;\n"
        "                for (uint d = 0u; d < D; d++) {\n"
        "                    FlatNode nd = tn[u];\n"
        "                    uint meta = nd.meta;\n"
        "                    float xv = xr[meta & 0x3FFFFFFFu];\n"
        "                    uint go_r = isnan(xv) ? (((meta >> 30) & 1u) ^ 1u) : uint(xv > nd.val);\n"
        "                    uint is_leaf = meta >> 31;\n"
        "                    u += (is_leaf != 0u) ? 0u : (u + 1u + go_r);\n"
        "                }\n"
        "                acc += tn[u].val;\n"
        "            }\n"
        "        }\n"
        "    } else if (valid) {\n"
        "        device const uint *toff = (device const uint *)(packed + 64u);\n"
        "        device const GenNode *gnodes = (device const GenNode *)(packed + hdr->nodes_byte_off);\n"
        "        device const float *xr = x + ulong(r) * F;\n"
        "        for (uint t = 0u; t < T; t++) {\n"
        "            device const GenNode *tn = gnodes + toff[t];\n"
        "            uint u = 0u;\n"
        "            for (uint d = 0u; d < D; d++) {\n"
        "                GenNode nd = tn[u];\n"
        "                if ((nd.meta & 0x80000000u) != 0u) break;\n"
        "                float xv = xr[nd.meta & 0x3FFFFFFFu];\n"
        "                uint go_r = isnan(xv) ? (((nd.meta >> 30) & 1u) ^ 1u) : uint(xv > nd.val);\n"
        "                u = uint(go_r != 0u ? nd.right : nd.left);\n"
        "            }\n"
        "            acc += tn[u].val;\n"
        "        }\n"
        "    }\n"
        "    if (valid) {\n"
        "        pred_out[r] = (P.apply_sigmoid != 0u) ? stable_sigmoid(acc) : acc;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithFormat:@"%s%s", kGbdtF64CommonMsl, body];
}

// ---------------------------------------------------------------------------
// Per-Device PSO Cache & ARC Cleanup on Partial Failure
// ---------------------------------------------------------------------------

typedef struct gbdt_gpu_cache {
    uint64_t registry_id;
    id<MTLComputePipelineState> pso_quant;
    id<MTLComputePipelineState> pso_hist_pass1;
    id<MTLComputePipelineState> pso_hist_merge;
    id<MTLComputePipelineState> pso_hist_zero;
    id<MTLComputePipelineState> pso_hist_sub;
    id<MTLComputePipelineState> pso_find_splits;
    id<MTLComputePipelineState> pso_part_count;
    id<MTLComputePipelineState> pso_part_scan_chunks;
    id<MTLComputePipelineState> pso_part_scan_global;
    id<MTLComputePipelineState> pso_part_scatter;
    id<MTLComputePipelineState> pso_tr_init_pred_gh;
    id<MTLComputePipelineState> pso_tr_init_tree;
    id<MTLComputePipelineState> pso_tr_plan_level;
    id<MTLComputePipelineState> pso_tr_hist_batch;
    id<MTLComputePipelineState> pso_tr_hist_merge;
    id<MTLComputePipelineState> pso_tr_hist_sub;
    id<MTLComputePipelineState> pso_tr_find_splits_feat;
    id<MTLComputePipelineState> pso_tr_find_splits;
    id<MTLComputePipelineState> pso_tr_plan_part;
    id<MTLComputePipelineState> pso_tr_part_count;
    id<MTLComputePipelineState> pso_tr_part_scan;
    id<MTLComputePipelineState> pso_tr_part_scatter;
    id<MTLComputePipelineState> pso_tr_apply_gh;
    id<MTLComputePipelineState> pso_tr_reduce_loss;
    id<MTLComputePipelineState> pso_pred_tgx;
    id<MTLComputePipelineState> pso_pred_wide;
    id<MTLBuffer> dummy_buf; // Read-only 64B zero dummy; NEVER bound writable!
    int ready;
} gbdt_gpu_cache;

static pthread_mutex_t g_gbdt_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static gbdt_gpu_cache g_gbdt_caches[4];
static uint32_t g_gbdt_cache_count = 0u;

static void clear_gbdt_cache(gbdt_gpu_cache *c)
{
    c->pso_quant = nil;
    c->pso_hist_pass1 = nil;
    c->pso_hist_merge = nil;
    c->pso_hist_zero = nil;
    c->pso_hist_sub = nil;
    c->pso_find_splits = nil;
    c->pso_part_count = nil;
    c->pso_part_scan_chunks = nil;
    c->pso_part_scan_global = nil;
    c->pso_part_scatter = nil;
    c->pso_tr_init_pred_gh = nil;
    c->pso_tr_init_tree = nil;
    c->pso_tr_plan_level = nil;
    c->pso_tr_hist_batch = nil;
    c->pso_tr_hist_merge = nil;
    c->pso_tr_hist_sub = nil;
    c->pso_tr_find_splits_feat = nil;
    c->pso_tr_find_splits = nil;
    c->pso_tr_plan_part = nil;
    c->pso_tr_part_count = nil;
    c->pso_tr_part_scan = nil;
    c->pso_tr_part_scatter = nil;
    c->pso_tr_apply_gh = nil;
    c->pso_tr_reduce_loss = nil;
    c->pso_pred_tgx = nil;
    c->pso_pred_wide = nil;
    c->dummy_buf = nil;
    c->ready = 0;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            NSString *fn_name, char *msg,
                                            size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "gbdt Metal function missing");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "gbdt Metal PSO creation failed");
        }
        return nil;
    }
    return pso;
}

static bm_status get_or_build_cache(id<MTLDevice> dev, gbdt_gpu_cache **out,
                                    char *msg, size_t msg_sz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_gbdt_cache_lock);
    for (uint32_t i = 0u; i < g_gbdt_cache_count; i++) {
        if (g_gbdt_caches[i].ready && g_gbdt_caches[i].registry_id == rid) {
            *out = &g_gbdt_caches[i];
            pthread_mutex_unlock(&g_gbdt_cache_lock);
            return BM_OK;
        }
    }
    if (g_gbdt_cache_count >= 4u) {
        pthread_mutex_unlock(&g_gbdt_cache_lock);
        set_msg(msg, msg_sz, "gbdt device cache full");
        return BM_ERR_MEMORY;
    }
    gbdt_gpu_cache *c = &g_gbdt_caches[g_gbdt_cache_count];
    clear_gbdt_cache(c);
    c->registry_id = rid;

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib1 = [dev newLibraryWithSource:gbdt_core_metal_source()
                                            options:opts
                                              error:&err];
    if (lib1 == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "gbdt core Metal library compile failed");
        }
        clear_gbdt_cache(c);
        pthread_mutex_unlock(&g_gbdt_cache_lock);
        return BM_ERR_METAL;
    }
    id<MTLLibrary> lib2 =
        [dev newLibraryWithSource:gbdt_train_predict_metal_source()
                          options:opts
                            error:&err];
    if (lib2 == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "gbdt train/predict Metal compile failed");
        }
        clear_gbdt_cache(c);
        pthread_mutex_unlock(&g_gbdt_cache_lock);
        return BM_ERR_METAL;
    }

    c->pso_quant = make_pso(dev, lib1, @"gbdt_quantize_tile", msg, msg_sz);
    c->pso_hist_pass1 = make_pso(dev, lib1, @"gbdt_hist_pass1", msg, msg_sz);
    c->pso_hist_merge = make_pso(dev, lib1, @"gbdt_hist_merge", msg, msg_sz);
    c->pso_hist_zero = make_pso(dev, lib1, @"gbdt_hist_zero", msg, msg_sz);
    c->pso_hist_sub = make_pso(dev, lib1, @"gbdt_hist_sub", msg, msg_sz);
    c->pso_find_splits = make_pso(dev, lib1, @"gbdt_find_splits", msg, msg_sz);
    c->pso_part_count = make_pso(dev, lib1, @"gbdt_part_count", msg, msg_sz);
    c->pso_part_scan_chunks =
        make_pso(dev, lib1, @"gbdt_part_scan_chunks", msg, msg_sz);
    c->pso_part_scan_global =
        make_pso(dev, lib1, @"gbdt_part_scan_global", msg, msg_sz);
    c->pso_part_scatter =
        make_pso(dev, lib1, @"gbdt_part_scatter", msg, msg_sz);

    c->pso_tr_init_pred_gh =
        make_pso(dev, lib2, @"gbdt_train_init_pred_gh", msg, msg_sz);
    c->pso_tr_init_tree =
        make_pso(dev, lib2, @"gbdt_train_init_tree", msg, msg_sz);
    c->pso_tr_plan_level =
        make_pso(dev, lib2, @"gbdt_train_plan_level", msg, msg_sz);
    c->pso_tr_hist_batch =
        make_pso(dev, lib2, @"gbdt_train_hist_batch", msg, msg_sz);
    c->pso_tr_hist_merge =
        make_pso(dev, lib2, @"gbdt_train_hist_merge", msg, msg_sz);
    c->pso_tr_hist_sub =
        make_pso(dev, lib2, @"gbdt_train_hist_sub", msg, msg_sz);
    c->pso_tr_find_splits_feat =
        make_pso(dev, lib2, @"gbdt_train_find_splits_feat", msg, msg_sz);
    c->pso_tr_find_splits =
        make_pso(dev, lib2, @"gbdt_train_find_splits", msg, msg_sz);
    c->pso_tr_plan_part =
        make_pso(dev, lib2, @"gbdt_train_plan_part", msg, msg_sz);
    c->pso_tr_part_count =
        make_pso(dev, lib2, @"gbdt_train_part_count", msg, msg_sz);
    c->pso_tr_part_scan =
        make_pso(dev, lib2, @"gbdt_train_part_scan", msg, msg_sz);
    c->pso_tr_part_scatter =
        make_pso(dev, lib2, @"gbdt_train_part_scatter", msg, msg_sz);
    c->pso_tr_apply_gh =
        make_pso(dev, lib2, @"gbdt_train_apply_tree_gh", msg, msg_sz);
    c->pso_tr_reduce_loss =
        make_pso(dev, lib2, @"gbdt_train_reduce_loss", msg, msg_sz);
    c->pso_pred_tgx = make_pso(dev, lib2, @"gbdt_predict_tgx", msg, msg_sz);
    c->pso_pred_wide = make_pso(dev, lib2, @"gbdt_predict_wide", msg, msg_sz);

    c->dummy_buf = [dev newBufferWithLength:64u
                                    options:MTLResourceStorageModeShared];
    if (c->dummy_buf != nil) {
        memset(c->dummy_buf.contents, 0, 64u);
    }

    if (c->pso_quant == nil || c->pso_hist_pass1 == nil ||
        c->pso_hist_merge == nil || c->pso_hist_zero == nil ||
        c->pso_hist_sub == nil || c->pso_find_splits == nil ||
        c->pso_part_count == nil || c->pso_part_scan_chunks == nil ||
        c->pso_part_scan_global == nil || c->pso_part_scatter == nil ||
        c->pso_tr_init_pred_gh == nil || c->pso_tr_init_tree == nil ||
        c->pso_tr_plan_level == nil || c->pso_tr_hist_batch == nil ||
        c->pso_tr_hist_merge == nil || c->pso_tr_hist_sub == nil ||
        c->pso_tr_find_splits_feat == nil || c->pso_tr_find_splits == nil ||
        c->pso_tr_plan_part == nil ||
        c->pso_tr_part_count == nil || c->pso_tr_part_scan == nil ||
        c->pso_tr_part_scatter == nil || c->pso_tr_apply_gh == nil ||
        c->pso_tr_reduce_loss == nil || c->pso_pred_tgx == nil ||
        c->pso_pred_wide == nil || c->dummy_buf == nil) {
        clear_gbdt_cache(c);
        pthread_mutex_unlock(&g_gbdt_cache_lock);
        return BM_ERR_METAL;
    }

    c->ready = 1;
    g_gbdt_cache_count++;
    *out = c;
    pthread_mutex_unlock(&g_gbdt_cache_lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler!)
// ---------------------------------------------------------------------------

#define GBDT_PRIV_SLOTS 17
#define GBDT_SH_SLOTS 10

@interface BmGbdtScratch : NSObject {
  @public
    id<MTLBuffer> _priv[GBDT_PRIV_SLOTS];
    id<MTLBuffer> _sh[GBDT_SH_SLOTS];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmGbdtScratch
@end

static int ensure_priv(BmGbdtScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmGbdtScratch *sc, id<MTLDevice> dev, int slot,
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

@interface BmGbdtScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmGbdtScratch *> *_slots;
}
- (BmGbdtScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmGbdtScratch *)sc;
@end

@implementation BmGbdtScratchPool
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
- (BmGbdtScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmGbdtScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmGbdtScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmGbdtScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmGbdtScratch *)sc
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
// Engine Handle, Sync, & Shape-Key-Aware Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    GBDT_OP_QUANTIZE = 0,
    GBDT_OP_HIST = 1,
    GBDT_OP_PREDICT = 2,
    GBDT_OP_COUNT = 3
};

typedef struct gbdt_hetero_state {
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
} gbdt_hetero_state;

struct bm_gpu_gbdt {
    bm_gbdt_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    gbdt_gpu_cache *cache;
    BmGbdtScratch *sync_scratch;
    BmGbdtScratchPool *encode_pool;
    float user_split_frac;
    gbdt_hetero_state hetero[GBDT_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_gbdt *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + GBDT_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_gbdt *eng,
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
    if (*slot <= 0.0 || cur > (*slot) * GBDT_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = GBDT_HETERO_RATE_WEIGHT * cur +
                (1.0 - GBDT_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > GBDT_HETERO_OH_CAP_NS) {
        return;
    }
    if (*slot <= 0.0 || (double)ns * GBDT_HETERO_SNAP_RATIO < *slot) {
        *slot = (double)ns;
    } else {
        *slot = GBDT_HETERO_RATE_WEIGHT * (double)ns +
                (1.0 - GBDT_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_gbdt *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) {
        return 0;
    }
    gbdt_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < GBDT_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_gbdt *eng, int op, uint64_t key,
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
    gbdt_hetero_state *tr = &eng->hetero[op];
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
        if (f < GBDT_HETERO_MIN_FRAC) {
            f = GBDT_HETERO_MIN_FRAC;
        }
        if (f > GBDT_HETERO_MAX_FRAC) {
            f = GBDT_HETERO_MAX_FRAC;
        }
        if (fabs(f - tr->gpu_frac) > GBDT_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_gbdt *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) {
        return;
    }
    gbdt_hetero_state *tr = &eng->hetero[op];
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
        if (tr->gpu_frac < GBDT_HETERO_MAX_FRAC - 0.002) {
            double step = 0.25 * (1.0 - tr->gpu_frac);
            if (step < 0.004) {
                step = 0.004;
            }
            if (step > 0.04) {
                step = 0.04;
            }
            double nf = tr->gpu_frac + step;
            if (nf > GBDT_HETERO_MAX_FRAC) {
                nf = GBDT_HETERO_MAX_FRAC;
            }
            tr->gpu_frac = nf;
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        tr->recal_done = 1u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= GBDT_HETERO_MIN_FRAC + 1e-6 && tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double rem = 1.0 - tr->gpu_frac;
            if (rem < 0.015) {
                rem = 0.015;
            }
            double step = -0.35 * rem * (diff / scale);
            if (step < -0.06) {
                step = -0.06;
            }
            double nf = tr->gpu_frac + step;
            if (nf < GBDT_HETERO_MIN_FRAC) {
                nf = GBDT_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = nf;
        }
    }
}

// ---------------------------------------------------------------------------
// Strict 128B Cache-Line-Disjoint Hetero Split Planners
// ---------------------------------------------------------------------------

typedef struct gbdt_linear_split {
    int can_split;
    uint32_t gpu_s0;
    uint32_t gpu_s1;
    uint32_t cpu_s0;
    uint32_t cpu_s1;
    uint32_t guard;
} gbdt_linear_split;

static gbdt_linear_split plan_aligned_split(uint32_t total,
                                            uint64_t elem_stride_bytes,
                                            double frac)
{
    gbdt_linear_split sp;
    memset(&sp, 0, sizeof sp);
    if (total < 2u || frac <= 0.0 || frac >= 1.0) {
        return sp;
    }
    const uint64_t step = cacheline_step_u64(elem_stride_bytes);
    if ((uint64_t)total < 2ull * step) {
        return sp;
    }
    const uint64_t max_gpu = (((uint64_t)total - step) / step) * step;
    if (max_gpu < step) {
        return sp;
    }
    uint64_t raw = (uint64_t)llround(frac * (double)total);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) {
        g = step;
    }
    if (g > max_gpu) {
        g = max_gpu;
    }
    sp.can_split = 1;
    sp.gpu_s0 = 0u;
    sp.gpu_s1 = (uint32_t)g;
    sp.cpu_s0 = (uint32_t)g;
    sp.cpu_s1 = total;
    sp.guard = 0u;
    return sp;
}

// Plans 128B cache-line-disjoint row splits for quantize (handles feature-major
// multi-plane x_bin_col[F * N] and optional row-major x_bin_row[N * F]).
static gbdt_linear_split plan_quant_row_split(uint32_t n_samples,
                                              uint32_t n_features, int has_col,
                                              int has_row, double frac)
{
    gbdt_linear_split sp;
    memset(&sp, 0, sizeof sp);
    if (n_samples < 2u || frac <= 0.0 || frac >= 1.0) {
        return sp;
    }
    if (!has_col) {
        // Row-major only: each row is n_features bytes.
        return plan_aligned_split(n_samples, (uint64_t)n_features, frac);
    }
    // Feature-major multi-plane x_bin_col[f * N + row]: plane_bytes == N.
    if ((n_samples & 127u) == 0u) {
        // When N % 128 == 0, any g % 128 == 0 makes both x_bin_col planes AND
        // x_bin_row[g * F] (since 128 * F % 128 == 0) strictly 128B-disjoint!
        (void)has_row;
        return plan_aligned_split(n_samples, 1ull, frac);
    }
    // Odd N multi-plane buffer: reserve 128-row guard seams at [0, 128) and
    // [g, g + 128) so inter-plane and intra-plane boundaries stay >= 128B apart!
    const uint32_t g_seam = 128u;
    if (n_samples < 2u * g_seam + 2u) {
        return sp;
    }
    const uint32_t avail = n_samples - 2u * g_seam;
    uint32_t g_cnt = (uint32_t)llround(frac * (double)avail);
    if (g_cnt < 1u) {
        g_cnt = 1u;
    }
    if (g_cnt >= avail) {
        g_cnt = avail - 1u;
    }
    sp.can_split = 1;
    sp.gpu_s0 = g_seam;
    sp.gpu_s1 = g_seam + g_cnt;
    sp.cpu_s0 = g_seam + g_cnt + g_seam;
    sp.cpu_s1 = n_samples;
    sp.guard = g_seam;
    return sp;
}

static inline uint32_t choose_hist_tiles(uint32_t n_active, uint32_t f_count)
{
    if (n_active == 0u || f_count == 0u) {
        return 1u;
    }
    // Target ~32K samples/tile (256 KiB grad+hess -> hot in 6.7 MiB GPU L2),
    // and ensure at least 160 total TGs to saturate 20 GPU cores.
    uint32_t by_l2 = (n_active + 32767u) / 32768u;
    uint32_t by_cores = (160u + f_count - 1u) / f_count;
    uint32_t nt = by_l2 > by_cores ? by_l2 : by_cores;
    uint32_t max_useful = (n_active + 511u) / 512u;
    if (max_useful < 1u) {
        max_useful = 1u;
    }
    if (nt > max_useful) {
        nt = max_useful;
    }
    if (nt > 256u) {
        nt = 256u;
    }
    if (nt < 1u) {
        nt = 1u;
    }
    return nt;
}

// ---------------------------------------------------------------------------
// Lifecycle API
// ---------------------------------------------------------------------------

bm_status bm_gpu_gbdt_create(void *device, void *queue, bm_gbdt_mode mode,
                             bm_gpu_gbdt **out, char *message,
                             size_t message_size)
{
    if (message != NULL && message_size > 0u) {
        message[0] = '\0';
    }
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_gbdt_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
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
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "failed to create Metal queue");
                return BM_ERR_METAL;
            }
        }
        gbdt_gpu_cache *cache = NULL;
        bm_status st = get_or_build_cache(dev, &cache, message, message_size);
        if (st != BM_OK) {
            return st;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmGbdtScratch *sync_sc = [[BmGbdtScratch alloc] init];
        BmGbdtScratchPool *pool = [[BmGbdtScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal sync state");
            return BM_ERR_MEMORY;
        }
        bm_gpu_gbdt *eng = (bm_gpu_gbdt *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->cache = cache;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_gbdt_free(bm_gpu_gbdt *ctx)
{
    if (ctx == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->dev = nil;
        ctx->queue = nil;
        ctx->event = nil;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        free(ctx);
    }
}

bm_status bm_gpu_gbdt_set_split(bm_gpu_gbdt *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Composable GPU Encoders (Pre-Validate & Pre-Alloc BEFORE Encoder!)
// ---------------------------------------------------------------------------

static bm_status encode_quant_range(bm_gpu_gbdt *ctx, id<MTLCommandBuffer> cb,
                                    BmGbdtScratch *sc,
                                    const bm_gbdt_quantize_desc *desc,
                                    uint32_t row_start, uint32_t row_end,
                                    id<MTLBuffer> x_b, size_t x_off,
                                    id<MTLBuffer> e_b, size_t e_off,
                                    id<MTLBuffer> nb_b, size_t nb_off,
                                    id<MTLBuffer> col_b, size_t col_off,
                                    id<MTLBuffer> row_b, size_t row_off)
{
    if (row_start >= row_end) {
        return BM_OK;
    }
    id<MTLComputePipelineState> pso = ctx->cache->pso_quant;
    if (pso.maxTotalThreadsPerThreadgroup < 256u) {
        return BM_ERR_UNSUPPORTED;
    }
    // Never bind handle-shared dummy_buf as a writable output!
    if (col_b == nil || row_b == nil) {
        if (!ensure_priv(sc, ctx->dev, 0, 64u)) {
            return BM_ERR_MEMORY;
        }
    }
    id<MTLBuffer> cb_out = col_b != nil ? col_b : sc->_priv[0];
    size_t cb_off = col_b != nil ? col_off : 0u;
    id<MTLBuffer> rb_out = row_b != nil ? row_b : sc->_priv[0];
    size_t rb_off = row_b != nil ? row_off : 0u;

    uint32_t rows = row_end - row_start;
    uint32_t fg = (desc->n_features + 7u) / 8u;
    uint32_t rows_per_tg = 4096u;
    if (fg * ((rows + rows_per_tg - 1u) / rows_per_tg) < 160u) {
        uint32_t want_y = (160u + fg - 1u) / fg;
        rows_per_tg = (rows + want_y - 1u) / want_y;
        rows_per_tg = ((rows_per_tg + 31u) / 32u) * 32u;
        if (rows_per_tg < 32u) {
            rows_per_tg = 32u;
        }
    }
    uint32_t gy = (rows + rows_per_tg - 1u) / rows_per_tg;

    gpu_quant_params qp;
    qp.n_samples = desc->n_samples;
    qp.n_features = desc->n_features;
    qp.row_start = row_start;
    qp.row_end = row_end;
    qp.has_col = col_b != nil ? 1u : 0u;
    qp.has_row = row_b != nil ? 1u : 0u;
    qp.rows_per_tg = rows_per_tg;
    qp.pad0 = 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:x_b offset:x_off atIndex:0];
    [enc setBuffer:e_b offset:e_off atIndex:1];
    [enc setBuffer:nb_b offset:nb_off atIndex:2];
    [enc setBuffer:cb_out offset:cb_off atIndex:3];
    [enc setBuffer:rb_out offset:rb_off atIndex:4];
    [enc setBytes:&qp length:sizeof qp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(fg, gy, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_hist_feats(bm_gpu_gbdt *ctx, id<MTLCommandBuffer> cb,
                                   BmGbdtScratch *sc,
                                   const bm_gbdt_hist_desc *desc,
                                   uint32_t f_start, uint32_t f_count,
                                   id<MTLBuffer> xb_b, size_t xb_off,
                                   id<MTLBuffer> g_b, size_t g_off,
                                   id<MTLBuffer> h_b, size_t h_off,
                                   id<MTLBuffer> idx_b, size_t idx_off,
                                   id<MTLBuffer> out_b, size_t out_off)
{
    if (f_count == 0u) {
        return BM_OK;
    }
    if (desc->n_active == 0u) {
        id<MTLComputePipelineState> pz = ctx->cache->pso_hist_zero;
        if (pz.maxTotalThreadsPerThreadgroup < 256u) {
            return BM_ERR_UNSUPPORTED;
        }
        uint32_t tot = f_count * BM_GBDT_MAX_BINS;
        gpu_hist_sub_params zp = {tot, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:pz];
        [enc setBuffer:out_b
                offset:out_off +
                       (size_t)f_start * BM_GBDT_MAX_BINS * BM_GBDT_HIST_BIN_BYTES
               atIndex:0];
        [enc setBytes:&zp length:sizeof zp atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    id<MTLComputePipelineState> p1 = ctx->cache->pso_hist_pass1;
    id<MTLComputePipelineState> p2 = ctx->cache->pso_hist_merge;
    if (p1.maxTotalThreadsPerThreadgroup < 128u ||
        p2.maxTotalThreadsPerThreadgroup < 256u) {
        return BM_ERR_UNSUPPORTED;
    }
    uint32_t n_tiles = choose_hist_tiles(desc->n_active, f_count);
    size_t parts_bytes = 0u;
    if (mul_sz_ovf((size_t)n_tiles * f_count, 256u * 24u, &parts_bytes)) {
        return BM_ERR_RANGE;
    }
    if (!ensure_priv(sc, ctx->dev, 1, parts_bytes)) {
        return BM_ERR_MEMORY;
    }

    gpu_hist_params hp;
    hp.n_samples = desc->n_samples;
    hp.n_features = desc->n_features;
    hp.n_active = desc->n_active;
    hp.f_start = f_start;
    hp.f_count = f_count;
    hp.n_tiles = n_tiles;
    hp.has_idx = idx_b != nil ? 1u : 0u;
    hp.pad0 = 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:p1];
    [enc setBuffer:xb_b offset:xb_off atIndex:0];
    [enc setBuffer:g_b offset:g_off atIndex:1];
    [enc setBuffer:h_b offset:h_off atIndex:2];
    [enc setBuffer:(idx_b != nil ? idx_b : ctx->cache->dummy_buf)
            offset:(idx_b != nil ? idx_off : 0u)
           atIndex:3];
    [enc setBuffer:sc->_priv[1] offset:0u atIndex:4];
    [enc setBytes:&hp length:sizeof hp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(f_count, n_tiles, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:p2];
    [enc setBuffer:sc->_priv[1] offset:0u atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBytes:&hp length:sizeof hp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(f_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_partition_core(bm_gpu_gbdt *ctx,
                                       id<MTLCommandBuffer> cb,
                                       BmGbdtScratch *sc,
                                       const bm_gbdt_part_desc *desc,
                                       id<MTLBuffer> xb_b, size_t xb_off,
                                       id<MTLBuffer> in_b, size_t in_off,
                                       id<MTLBuffer> out_b, size_t out_off,
                                       id<MTLBuffer> nl_b, size_t nl_off)
{
    id<MTLComputePipelineState> pc = ctx->cache->pso_part_count;
    id<MTLComputePipelineState> psc = ctx->cache->pso_part_scan_chunks;
    id<MTLComputePipelineState> psg = ctx->cache->pso_part_scan_global;
    id<MTLComputePipelineState> ps = ctx->cache->pso_part_scatter;
    if (pc.maxTotalThreadsPerThreadgroup < 256u ||
        psc.maxTotalThreadsPerThreadgroup < 256u ||
        psg.maxTotalThreadsPerThreadgroup < 256u ||
        ps.maxTotalThreadsPerThreadgroup < 256u) {
        return BM_ERR_UNSUPPORTED;
    }

    if (desc->n_active == 0u) {
        // Write 0u to n_left_out via scan_global with num_chunks = 0.
        if (!ensure_priv(sc, ctx->dev, 3, 64u)) {
            return BM_ERR_MEMORY;
        }
        uint32_t dims[4] = {0u, 0u, 0u, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:psg];
        [enc setBytes:dims length:sizeof dims atIndex:0];
        [enc setBuffer:sc->_priv[3] offset:0u atIndex:1];
        [enc setBuffer:nl_b offset:nl_off atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    uint32_t num_tiles = (desc->n_active + 4095u) / 4096u;
    uint32_t num_chunks = (num_tiles + 255u) / 256u;
    size_t bm_bytes = (size_t)num_tiles * 128u * sizeof(uint32_t);
    size_t tc_bytes = (size_t)num_tiles * sizeof(uint32_t);
    size_t cs_bytes = (size_t)num_chunks * sizeof(uint32_t);
    int in_place = (in_b != nil && in_b == out_b && in_off == out_off);
    size_t tmp_bytes = in_place ? ((size_t)desc->n_active * sizeof(uint32_t)) : 64u;

    if (!ensure_priv(sc, ctx->dev, 2, bm_bytes) ||
        !ensure_priv(sc, ctx->dev, 3, tc_bytes) ||
        !ensure_priv(sc, ctx->dev, 4, cs_bytes) ||
        (in_place && !ensure_priv(sc, ctx->dev, 5, tmp_bytes))) {
        return BM_ERR_MEMORY;
    }

    id<MTLBuffer> scatter_dst = in_place ? sc->_priv[5] : out_b;
    size_t scatter_off = in_place ? 0u : out_off;

    gpu_part_params pp;
    pp.n_samples = desc->n_samples;
    pp.n_active = desc->n_active;
    pp.feature = desc->feature;
    pp.split_bin = desc->split_bin;
    pp.default_left = desc->default_left;
    pp.has_in_idx = in_b != nil ? 1u : 0u;
    pp.num_tiles = num_tiles;
    pp.num_chunks = num_chunks;
    uint32_t dims[4] = {num_tiles, num_chunks, 0u, 0u};

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pc];
    [enc setBuffer:xb_b offset:xb_off atIndex:0];
    [enc setBuffer:(in_b != nil ? in_b : ctx->cache->dummy_buf)
            offset:(in_b != nil ? in_off : 0u)
           atIndex:1];
    [enc setBuffer:sc->_priv[2] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[3] offset:0u atIndex:3];
    [enc setBytes:&pp length:sizeof pp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:psc];
    [enc setBytes:dims length:sizeof dims atIndex:0];
    [enc setBuffer:sc->_priv[3] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[4] offset:0u atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(num_chunks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:psg];
    [enc setBytes:dims length:sizeof dims atIndex:0];
    [enc setBuffer:sc->_priv[4] offset:0u atIndex:1];
    [enc setBuffer:nl_b offset:nl_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:ps];
    [enc setBuffer:(in_b != nil ? in_b : ctx->cache->dummy_buf)
            offset:(in_b != nil ? in_off : 0u)
           atIndex:0];
    [enc setBuffer:sc->_priv[2] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[3] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[4] offset:0u atIndex:3];
    [enc setBuffer:nl_b offset:nl_off atIndex:4];
    [enc setBuffer:scatter_dst offset:scatter_off atIndex:5];
    [enc setBytes:&pp length:sizeof pp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];

    if (in_place) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit == nil) {
            return BM_ERR_METAL;
        }
        [blit copyFromBuffer:sc->_priv[5]
                sourceOffset:0u
                    toBuffer:out_b
           destinationOffset:out_off
                        size:(size_t)desc->n_active * sizeof(uint32_t)];
        [blit endEncoding];
    }
    return BM_OK;
}

static bm_status encode_predict_range(bm_gpu_gbdt *ctx, id<MTLCommandBuffer> cb,
                                      const bm_gbdt_predict_desc *desc,
                                      uint32_t row_start, uint32_t row_end,
                                      id<MTLBuffer> pm_b, size_t pm_off,
                                      id<MTLBuffer> x_b, size_t x_off,
                                      id<MTLBuffer> out_b, size_t out_off)
{
    if (row_start >= row_end) {
        return BM_OK;
    }
    const uint32_t rows = row_end - row_start;
    const uint32_t F = desc->n_features;
    if (F <= 128u) {
        id<MTLComputePipelineState> pso = ctx->cache->pso_pred_tgx;
        if (pso.maxTotalThreadsPerThreadgroup < 128u) {
            return BM_ERR_UNSUPPORTED;
        }
        uint32_t f_pad = (F & 1u) != 0u ? F : (F + 1u);
        size_t tg_bytes = (size_t)32u * f_pad * sizeof(float);
        gpu_predict_params pp = {desc->n_samples, F, row_start, row_end,
                                 desc->apply_sigmoid, f_pad, 0u, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:pm_b offset:pm_off atIndex:0];
        [enc setBuffer:x_b offset:x_off atIndex:1];
        [enc setBuffer:out_b offset:out_off atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 31u) / 32u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    id<MTLComputePipelineState> pso = ctx->cache->pso_pred_wide;
    if (pso.maxTotalThreadsPerThreadgroup < 128u) {
        return BM_ERR_UNSUPPORTED;
    }
    gpu_predict_params pp = {desc->n_samples, F, row_start, row_end,
                             desc->apply_sigmoid, F, 0u, 0u};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:pm_b offset:pm_off atIndex:0];
    [enc setBuffer:x_b offset:x_off atIndex:1];
    [enc setBuffer:out_b offset:out_off atIndex:2];
    [enc setBytes:&pp length:sizeof pp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((rows + 127u) / 128u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_gbdt_quantize_f32_encode(
    bm_gpu_gbdt *ctx, void *cb_ptr, const bm_gbdt_quantize_desc *desc,
    void *x_buf, size_t x_off, void *edges_buf, size_t edges_off,
    void *n_bins_buf, size_t n_bins_off, void *x_bin_col_buf,
    size_t x_bin_col_off, void *x_bin_row_buf, size_t x_bin_row_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_quantize_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> eb = (__bridge id<MTLBuffer>)edges_buf;
        id<MTLBuffer> nbb = (__bridge id<MTLBuffer>)n_bins_buf;
        id<MTLBuffer> colb = (__bridge id<MTLBuffer>)x_bin_col_buf;
        id<MTLBuffer> rowb = (__bridge id<MTLBuffer>)x_bin_row_buf;
        if (colb == nil && rowb == nil) {
            return BM_ERR_ARG;
        }
        size_t nf = (size_t)desc->n_samples * desc->n_features;
        size_t x_bytes = nf * sizeof(float);
        size_t e_bytes =
            (size_t)desc->n_features * BM_GBDT_EDGE_STRIDE * sizeof(float);
        size_t nb_bytes = (size_t)desc->n_features * sizeof(uint32_t);
        if (!check_range(xb, x_off, x_bytes, 4u) ||
            !check_range(eb, edges_off, e_bytes, 4u) ||
            !check_range(nbb, n_bins_off, nb_bytes, 4u)) {
            return BM_ERR_RANGE;
        }
        if (colb != nil && !check_range(colb, x_bin_col_off, nf, 1u)) {
            return BM_ERR_RANGE;
        }
        if (rowb != nil && !check_range(rowb, x_bin_row_off, nf, 1u)) {
            return BM_ERR_RANGE;
        }
        if (colb != nil &&
            (bufs_overlap(colb, x_bin_col_off, nf, xb, x_off, x_bytes) ||
             bufs_overlap(colb, x_bin_col_off, nf, eb, edges_off, e_bytes) ||
             bufs_overlap(colb, x_bin_col_off, nf, nbb, n_bins_off, nb_bytes))) {
            return BM_ERR_ARG;
        }
        if (rowb != nil &&
            (bufs_overlap(rowb, x_bin_row_off, nf, xb, x_off, x_bytes) ||
             bufs_overlap(rowb, x_bin_row_off, nf, eb, edges_off, e_bytes) ||
             bufs_overlap(rowb, x_bin_row_off, nf, nbb, n_bins_off, nb_bytes))) {
            return BM_ERR_ARG;
        }
        if (colb != nil && rowb != nil &&
            bufs_overlap(colb, x_bin_col_off, nf, rowb, x_bin_row_off, nf)) {
            return BM_ERR_ARG;
        }

        int need_sc = (colb == nil || rowb == nil);
        BmGbdtScratch *sc =
            need_sc ? [ctx->encode_pool borrowForDevice:ctx->dev] : nil;
        if (need_sc && sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_quant_range(ctx, cb, sc, desc, 0u, desc->n_samples, xb,
                                x_off, eb, edges_off, nbb, n_bins_off, colb,
                                x_bin_col_off, rowb, x_bin_row_off);
        if (sc != nil) {
            if (st == BM_OK) {
                uint64_t sig = sc.doneSig + 1ull;
                sc.doneSig = sig;
                [cb encodeSignalEvent:sc.doneEvent value:sig];
            }
            [ctx->encode_pool recycle:sc];
        }
        return st;
    }
}

bm_status bm_gpu_gbdt_hist_f32_encode(
    bm_gpu_gbdt *ctx, void *cb_ptr, const bm_gbdt_hist_desc *desc,
    void *x_bin_col_buf, size_t x_bin_col_off, void *grad_buf, size_t grad_off,
    void *hess_buf, size_t hess_off, void *sample_idx_buf,
    size_t sample_idx_off, void *hist_out_buf, size_t hist_out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_hist_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xbb = (__bridge id<MTLBuffer>)x_bin_col_buf;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)grad_buf;
        id<MTLBuffer> hb = (__bridge id<MTLBuffer>)hess_buf;
        id<MTLBuffer> idxb = (__bridge id<MTLBuffer>)sample_idx_buf;
        id<MTLBuffer> outb = (__bridge id<MTLBuffer>)hist_out_buf;
        if (idxb == nil && desc->n_active != desc->n_samples) {
            return BM_ERR_ARG;
        }
        size_t xb_bytes = (size_t)desc->n_samples * desc->n_features;
        size_t gh_bytes = (size_t)desc->n_samples * sizeof(float);
        size_t idx_bytes = (size_t)desc->n_active * sizeof(uint32_t);
        size_t out_bytes = bm_gbdt_hist_bytes(1u, desc->n_features);
        if (!check_range(xbb, x_bin_col_off, xb_bytes, 1u) ||
            !check_range(gb, grad_off, gh_bytes, 4u) ||
            !check_range(hb, hess_off, gh_bytes, 4u) ||
            !check_range(outb, hist_out_off, out_bytes, 4u)) {
            return BM_ERR_RANGE;
        }
        if (idxb != nil && !check_range(idxb, sample_idx_off, idx_bytes, 4u)) {
            return BM_ERR_RANGE;
        }
        if (bufs_overlap(outb, hist_out_off, out_bytes, xbb, x_bin_col_off,
                         xb_bytes) ||
            bufs_overlap(outb, hist_out_off, out_bytes, gb, grad_off,
                         gh_bytes) ||
            bufs_overlap(outb, hist_out_off, out_bytes, hb, hess_off,
                         gh_bytes) ||
            (idxb != nil && bufs_overlap(outb, hist_out_off, out_bytes, idxb,
                                         sample_idx_off, idx_bytes))) {
            return BM_ERR_ARG;
        }

        BmGbdtScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_hist_feats(ctx, cb, sc, desc, 0u, desc->n_features, xbb,
                               x_bin_col_off, gb, grad_off, hb, hess_off, idxb,
                               sample_idx_off, outb, hist_out_off);
        if (st == BM_OK && desc->n_active > 0u) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gbdt_hist_sub_f32_encode(
    bm_gpu_gbdt *ctx, void *cb_ptr, uint32_t n_features, void *hist_parent_buf,
    size_t hist_parent_off, void *hist_small_buf, size_t hist_small_off,
    void *hist_out_buf, size_t hist_out_off)
{
    if (ctx == NULL || cb_ptr == NULL || n_features == 0u) {
        return BM_ERR_ARG;
    }
    size_t bytes = bm_gbdt_hist_bytes(1u, n_features);
    if (bytes == 0u) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)hist_parent_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)hist_small_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)hist_out_buf;
        if (!check_range(pb, hist_parent_off, bytes, 4u) ||
            !check_range(sb, hist_small_off, bytes, 4u) ||
            !check_range(ob, hist_out_off, bytes, 4u)) {
            return BM_ERR_RANGE;
        }
        if (bufs_partial_overlap(ob, hist_out_off, bytes, pb, hist_parent_off,
                                 bytes) ||
            bufs_partial_overlap(ob, hist_out_off, bytes, sb, hist_small_off,
                                 bytes)) {
            return BM_ERR_ARG;
        }
        id<MTLComputePipelineState> pso = ctx->cache->pso_hist_sub;
        if (pso.maxTotalThreadsPerThreadgroup < 256u) {
            return BM_ERR_UNSUPPORTED;
        }
        uint32_t tot = n_features * BM_GBDT_MAX_BINS;
        gpu_hist_sub_params sp = {tot, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:pb offset:hist_parent_off atIndex:0];
        [enc setBuffer:sb offset:hist_small_off atIndex:1];
        [enc setBuffer:ob offset:hist_out_off atIndex:2];
        [enc setBytes:&sp length:sizeof sp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_gbdt_find_splits_f32_encode(
    bm_gpu_gbdt *ctx, void *cb_ptr, const bm_gbdt_split_desc *desc,
    void *hist_buf, size_t hist_off, void *feature_mask_buf,
    size_t feature_mask_off, void *splits_out_buf, size_t splits_out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_split_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> hb = (__bridge id<MTLBuffer>)hist_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)feature_mask_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)splits_out_buf;
        size_t h_bytes = bm_gbdt_hist_bytes(desc->n_nodes, desc->n_features);
        size_t o_bytes = (size_t)desc->n_nodes * BM_GBDT_SPLIT_RESULT_BYTES;
        if (!check_range(hb, hist_off, h_bytes, 4u) ||
            !check_range(ob, splits_out_off, o_bytes, 4u)) {
            return BM_ERR_RANGE;
        }
        if (mb != nil &&
            !check_range(mb, feature_mask_off, desc->n_features, 1u)) {
            return BM_ERR_RANGE;
        }
        if (bufs_overlap(ob, splits_out_off, o_bytes, hb, hist_off, h_bytes) ||
            (mb != nil && bufs_overlap(ob, splits_out_off, o_bytes, mb,
                                       feature_mask_off, desc->n_features))) {
            return BM_ERR_ARG;
        }
        id<MTLComputePipelineState> pso = ctx->cache->pso_find_splits;
        if (pso.maxTotalThreadsPerThreadgroup < 128u) {
            return BM_ERR_UNSUPPORTED;
        }
        gpu_split_params sp;
        sp.n_nodes = desc->n_nodes;
        sp.n_features = desc->n_features;
        sp.min_child_samples = desc->min_child_samples;
        sp.has_mask = mb != nil ? 1u : 0u;
        sp.reg_lambda = desc->reg_lambda;
        sp.reg_alpha = desc->reg_alpha;
        sp.min_child_weight = desc->min_child_weight;
        sp.min_split_gain = desc->min_split_gain;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:hb offset:hist_off atIndex:0];
        [enc setBuffer:(mb != nil ? mb : ctx->cache->dummy_buf)
                offset:(mb != nil ? feature_mask_off : 0u)
               atIndex:1];
        [enc setBuffer:ob offset:splits_out_off atIndex:2];
        [enc setBytes:&sp length:sizeof sp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(desc->n_nodes, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_gbdt_partition_encode(
    bm_gpu_gbdt *ctx, void *cb_ptr, const bm_gbdt_part_desc *desc,
    void *x_bin_col_buf, size_t x_bin_col_off, void *in_idx_buf,
    size_t in_idx_off, void *out_idx_buf, size_t out_idx_off,
    void *n_left_out_buf, size_t n_left_out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_part_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xbb = (__bridge id<MTLBuffer>)x_bin_col_buf;
        id<MTLBuffer> inb = (__bridge id<MTLBuffer>)in_idx_buf;
        id<MTLBuffer> outb = (__bridge id<MTLBuffer>)out_idx_buf;
        id<MTLBuffer> nlb = (__bridge id<MTLBuffer>)n_left_out_buf;
        if (inb == nil && desc->n_active != desc->n_samples) {
            return BM_ERR_ARG;
        }
        size_t xb_bytes = (size_t)desc->n_samples * desc->n_features;
        size_t idx_bytes = (size_t)desc->n_active * sizeof(uint32_t);
        if (!check_range(xbb, x_bin_col_off, xb_bytes, 1u) ||
            !check_range(outb, out_idx_off, idx_bytes, 4u) ||
            !check_range(nlb, n_left_out_off, BM_GBDT_PART_COUNT_BYTES, 4u)) {
            return BM_ERR_RANGE;
        }
        if (inb != nil && !check_range(inb, in_idx_off, idx_bytes, 4u)) {
            return BM_ERR_RANGE;
        }
        if (bufs_overlap(outb, out_idx_off, idx_bytes, xbb, x_bin_col_off,
                         xb_bytes) ||
            bufs_overlap(outb, out_idx_off, idx_bytes, nlb, n_left_out_off,
                         BM_GBDT_PART_COUNT_BYTES) ||
            bufs_overlap(nlb, n_left_out_off, BM_GBDT_PART_COUNT_BYTES, xbb,
                         x_bin_col_off, xb_bytes) ||
            (inb != nil &&
             (bufs_partial_overlap(outb, out_idx_off, idx_bytes, inb,
                                   in_idx_off, idx_bytes) ||
              bufs_overlap(nlb, n_left_out_off, BM_GBDT_PART_COUNT_BYTES, inb,
                           in_idx_off, idx_bytes)))) {
            return BM_ERR_ARG;
        }

        BmGbdtScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_partition_core(ctx, cb, sc, desc, xbb, x_bin_col_off, inb,
                                   in_idx_off, outb, out_idx_off, nlb,
                                   n_left_out_off);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

static bm_status validate_packed_hdr_gpu(id<MTLBuffer> pmb, size_t off,
                                         uint32_t n_features,
                                         gpu_packed_hdr *hdr_out,
                                         size_t *pm_len_out)
{
    gpu_packed_hdr hdr;
    memcpy(&hdr, (const uint8_t *)pmb.contents + off, sizeof hdr);
    if (hdr.magic != GBDT_PACKED_MAGIC || hdr.version != GBDT_PACKED_VERSION ||
        hdr.n_trees == 0u || hdr.n_features == 0u ||
        hdr.n_features != n_features || hdr.max_depth == 0u ||
        hdr.max_depth > BM_GBDT_MAX_DEPTH || hdr.total_nodes == 0u ||
        hdr.is_level_order > 1u) {
        return BM_ERR_FORMAT;
    }
    size_t pm_len = 0u;
    if (hdr.is_level_order != 0u) {
        uint32_t exp_npt = (1u << (hdr.max_depth + 1u)) - 1u;
        size_t tot = 0u, nb = 0u;
        if (hdr.nodes_per_tree != exp_npt ||
            hdr.nodes_byte_off != GBDT_PACKED_HEADER_BYTES ||
            mul_sz_ovf(hdr.n_trees, exp_npt, &tot) ||
            tot != hdr.total_nodes || mul_sz_ovf(hdr.total_nodes, 8u, &nb) ||
            nb > SIZE_MAX - GBDT_PACKED_HEADER_BYTES) {
            return BM_ERR_FORMAT;
        }
        pm_len = GBDT_PACKED_HEADER_BYTES + nb;
    } else {
        size_t off_raw = 0u, nb = 0u;
        if (mul_sz_ovf((size_t)hdr.n_trees + 1u, sizeof(uint32_t), &off_raw) ||
            off_raw > SIZE_MAX - 15u) {
            return BM_ERR_FORMAT;
        }
        size_t off_bytes = (off_raw + 15u) & ~(size_t)15u;
        if (off_bytes > SIZE_MAX - GBDT_PACKED_HEADER_BYTES ||
            (size_t)hdr.nodes_byte_off !=
                GBDT_PACKED_HEADER_BYTES + off_bytes ||
            mul_sz_ovf(hdr.total_nodes, 16u, &nb) ||
            (size_t)hdr.nodes_byte_off > SIZE_MAX - nb) {
            return BM_ERR_FORMAT;
        }
        pm_len = (size_t)hdr.nodes_byte_off + nb;
    }
    if (!check_range(pmb, off, pm_len, 4u)) {
        return BM_ERR_RANGE;
    }
    if (hdr.is_level_order == 0u) {
        const uint8_t *toff_raw =
            (const uint8_t *)pmb.contents + off + GBDT_PACKED_HEADER_BYTES;
        uint32_t prev = 0u, last = 0u;
        memcpy(&prev, toff_raw, sizeof prev);
        memcpy(&last, toff_raw + (size_t)hdr.n_trees * sizeof(uint32_t),
               sizeof last);
        if (prev != 0u || last != hdr.total_nodes) {
            return BM_ERR_FORMAT;
        }
        for (uint32_t t = 0u; t < hdr.n_trees; t++) {
            uint32_t next = 0u;
            memcpy(&next, toff_raw + (size_t)(t + 1u) * sizeof(uint32_t),
                   sizeof next);
            if (prev >= next) {
                return BM_ERR_FORMAT;
            }
            prev = next;
        }
    }
    if (hdr_out != NULL) {
        *hdr_out = hdr;
    }
    if (pm_len_out != NULL) {
        *pm_len_out = pm_len;
    }
    return BM_OK;
}

bm_status bm_gpu_gbdt_predict_f32_encode(
    bm_gpu_gbdt *ctx, void *cb_ptr, const bm_gbdt_predict_desc *desc,
    void *packed_model_buf, size_t packed_model_off, void *x_buf, size_t x_off,
    void *pred_out_buf, size_t pred_out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_predict_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> pmb = (__bridge id<MTLBuffer>)packed_model_buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)pred_out_buf;
        size_t x_bytes =
            (size_t)desc->n_samples * desc->n_features * sizeof(float);
        size_t o_bytes = (size_t)desc->n_samples * sizeof(float);
        if (!check_range(pmb, packed_model_off, GBDT_PACKED_HEADER_BYTES, 4u) ||
            !check_range(xb, x_off, x_bytes, 4u) ||
            !check_range(ob, pred_out_off, o_bytes, 4u)) {
            return BM_ERR_RANGE;
        }
        size_t pm_len = GBDT_PACKED_HEADER_BYTES;
        if (!is_private_buf(pmb)) {
            st = validate_packed_hdr_gpu(pmb, packed_model_off,
                                         desc->n_features, NULL, &pm_len);
            if (st != BM_OK) {
                return st;
            }
        }
        if (bufs_overlap(ob, pred_out_off, o_bytes, xb, x_off, x_bytes) ||
            bufs_overlap(ob, pred_out_off, o_bytes, pmb, packed_model_off,
                         pm_len) ||
            (is_private_buf(pmb) && ob == pmb)) {
            return BM_ERR_ARG;
        }
        return encode_predict_range(ctx, cb, desc, 0u, desc->n_samples, pmb,
                                    packed_model_off, xb, x_off, ob,
                                    pred_out_off);
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous GPU / CPU / AUTO / HETERO APIs
// ---------------------------------------------------------------------------

static bm_status blit_copy_sync(bm_gpu_gbdt *ctx, id<MTLBuffer> src,
                                size_t src_off, id<MTLBuffer> dst,
                                size_t dst_off, size_t bytes,
                                double *gpu_ns_out)
{
    if (bytes == 0u) {
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (blit == nil) {
        return BM_ERR_METAL;
    }
    [blit copyFromBuffer:src
            sourceOffset:src_off
                toBuffer:dst
       destinationOffset:dst_off
                    size:bytes];
    [blit endEncoding];
    return commit_and_wait_locked(ctx, cb, 0, gpu_ns_out);
}

bm_status bm_gpu_gbdt_fit_bins_f32(bm_gpu_gbdt *ctx,
                                   const bm_gbdt_fit_bins_desc *desc,
                                   void *x_buf, void *edges_out_buf,
                                   void *n_bins_out_buf,
                                   const bm_gbdt_params *params,
                                   bm_gbdt_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_fit_bins_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> eb = (__bridge id<MTLBuffer>)edges_out_buf;
        id<MTLBuffer> nbb = (__bridge id<MTLBuffer>)n_bins_out_buf;
        size_t x_bytes =
            (size_t)desc->n_samples * desc->n_features * sizeof(float);
        size_t e_bytes =
            (size_t)desc->n_features * BM_GBDT_EDGE_STRIDE * sizeof(float);
        size_t nb_bytes = (size_t)desc->n_features * sizeof(uint32_t);
        if (!check_range(xb, 0u, x_bytes, 4u) ||
            !check_range(eb, 0u, e_bytes, 4u) ||
            !check_range(nbb, 0u, nb_bytes, 4u)) {
            return BM_ERR_RANGE;
        }
        if (xb == eb || xb == nbb || eb == nbb) {
            return BM_ERR_ARG;
        }
        int any_priv =
            is_private_buf(xb) || is_private_buf(eb) || is_private_buf(nbb);
        if (any_priv &&
            (ctx->mode == BM_GBDT_CPU || ctx->mode == BM_GBDT_HETERO)) {
            return BM_ERR_ARG;
        }
        if (info != NULL) {
            info->bytes_in = x_bytes;
            info->bytes_out = e_bytes + nb_bytes;
        }
        if (!any_priv) {
            return bm_cpu_gbdt_fit_bins_f32(desc, (const float *)xb.contents,
                                            (float *)eb.contents,
                                            (uint32_t *)nbb.contents, params);
        }

        // Private buffer(s) under GPU / AUTO: stage via Metal blit encoder.
        pthread_mutex_lock(&ctx->lock);
        BmGbdtScratch *sc = ctx->sync_scratch;
        double gpu_ns = 0.0;
        double *gptr = info != NULL ? &gpu_ns : NULL;
        const float *x_ptr = NULL;
        float *e_ptr = NULL;
        uint32_t *nb_ptr = NULL;

        if (is_private_buf(xb)) {
            if (!ensure_sh(sc, ctx->dev, 0, x_bytes)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            st = blit_copy_sync(ctx, xb, 0u, sc->_sh[0], 0u, x_bytes, gptr);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            x_ptr = (const float *)sc->_sh[0].contents;
        } else {
            x_ptr = (const float *)xb.contents;
        }
        if (is_private_buf(eb)) {
            if (!ensure_sh(sc, ctx->dev, 1, e_bytes)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            e_ptr = (float *)sc->_sh[1].contents;
        } else {
            e_ptr = (float *)eb.contents;
        }
        if (is_private_buf(nbb)) {
            if (!ensure_sh(sc, ctx->dev, 2, nb_bytes)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            nb_ptr = (uint32_t *)sc->_sh[2].contents;
        } else {
            nb_ptr = (uint32_t *)nbb.contents;
        }

        st = bm_cpu_gbdt_fit_bins_f32(desc, x_ptr, e_ptr, nb_ptr, params);
        if (st == BM_OK && is_private_buf(eb)) {
            st = blit_copy_sync(ctx, sc->_sh[1], 0u, eb, 0u, e_bytes, gptr);
        }
        if (st == BM_OK && is_private_buf(nbb)) {
            st = blit_copy_sync(ctx, sc->_sh[2], 0u, nbb, 0u, nb_bytes, gptr);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (info != NULL) {
            info->gpu_ns = gpu_ns;
        }
        return st;
    }
}

bm_status bm_gpu_gbdt_quantize_f32(bm_gpu_gbdt *ctx,
                                   const bm_gbdt_quantize_desc *desc,
                                   void *x_buf, void *edges_buf,
                                   void *n_bins_buf, void *x_bin_col_buf,
                                   void *x_bin_row_buf,
                                   const bm_gbdt_params *params,
                                   bm_gbdt_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_quantize_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> eb = (__bridge id<MTLBuffer>)edges_buf;
        id<MTLBuffer> nbb = (__bridge id<MTLBuffer>)n_bins_buf;
        id<MTLBuffer> colb = (__bridge id<MTLBuffer>)x_bin_col_buf;
        id<MTLBuffer> rowb = (__bridge id<MTLBuffer>)x_bin_row_buf;
        if (colb == nil && rowb == nil) {
            return BM_ERR_ARG;
        }
        size_t nf = (size_t)desc->n_samples * desc->n_features;
        size_t x_bytes = nf * sizeof(float);
        size_t e_bytes =
            (size_t)desc->n_features * BM_GBDT_EDGE_STRIDE * sizeof(float);
        size_t nb_bytes = (size_t)desc->n_features * sizeof(uint32_t);
        if (!check_range(xb, 0u, x_bytes, 4u) ||
            !check_range(eb, 0u, e_bytes, 4u) ||
            !check_range(nbb, 0u, nb_bytes, 4u) ||
            (colb != nil && !check_range(colb, 0u, nf, 1u)) ||
            (rowb != nil && !check_range(rowb, 0u, nf, 1u))) {
            return BM_ERR_RANGE;
        }
        if ((colb != nil && (colb == xb || colb == eb || colb == nbb)) ||
            (rowb != nil && (rowb == xb || rowb == eb || rowb == nbb)) ||
            (colb != nil && rowb != nil && colb == rowb)) {
            return BM_ERR_ARG;
        }
        int any_priv = is_private_buf(xb) || is_private_buf(eb) ||
                       is_private_buf(nbb) ||
                       (colb != nil && is_private_buf(colb)) ||
                       (rowb != nil && is_private_buf(rowb));
        if (any_priv &&
            (ctx->mode == BM_GBDT_CPU || ctx->mode == BM_GBDT_HETERO)) {
            return BM_ERR_ARG;
        }
        if (info != NULL) {
            info->bytes_in = x_bytes + e_bytes + nb_bytes;
            info->bytes_out = (colb != nil ? nf : 0u) + (rowb != nil ? nf : 0u);
        }

        bm_gbdt_mode eff = ctx->mode;
        if (eff == BM_GBDT_AUTO) {
            if (any_priv) {
                eff = BM_GBDT_GPU;
            } else if (nf < 262144u) {
                eff = BM_GBDT_CPU;
            } else {
                eff = BM_GBDT_HETERO;
            }
        }
        uint32_t req = params != NULL ? params->threads : 0u;
        if (eff == BM_GBDT_CPU) {
            return bm_cpu_gbdt_quantize_f32(
                desc, (const float *)xb.contents, (const float *)eb.contents,
                (const uint32_t *)nbb.contents,
                colb != nil ? (uint8_t *)colb.contents : NULL,
                rowb != nil ? (uint8_t *)rowb.contents : NULL, params);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_GBDT_HETERO) {
            uint64_t key = shape_key_4(desc->n_samples, desc->n_features,
                                       colb != nil ? 1u : 0u,
                                       rowb != nil ? 1u : 0u);
            double frac = hetero_choose_frac(ctx, GBDT_OP_QUANTIZE, key,
                                             (double)nf, 0.72);
            if (frac <= 0.0 && ctx->user_split_frac <= 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_gbdt_quantize_f32(
                    desc, (const float *)xb.contents,
                    (const float *)eb.contents, (const uint32_t *)nbb.contents,
                    colb != nil ? (uint8_t *)colb.contents : NULL,
                    rowb != nil ? (uint8_t *)rowb.contents : NULL, params);
            }
            gbdt_linear_split sp = plan_quant_row_split(
                desc->n_samples, desc->n_features, colb != nil, rowb != nil,
                frac);
            if (sp.can_split) {
                int cal_wait =
                    want_hetero_cal_wait(ctx, GBDT_OP_QUANTIZE, key) ||
                    (info != NULL);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_quant_range(ctx, cb, ctx->sync_scratch, desc,
                                        sp.gpu_s0, sp.gpu_s1, xb, 0u, eb, 0u,
                                        nbb, 0u, colb, 0u, rowb, 0u);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                uint64_t t_commit = bm_cpu_now_ns();
                uint64_t commit_up = host_sec_ns(
                    [[NSProcessInfo processInfo] systemUptime]);
                [cb commit];

                uint64_t t_cpu0 = bm_cpu_now_ns();
                bm_status cpu_st = bm_cpu_gbdt_quantize_rows_range(
                    desc, (const float *)xb.contents,
                    (const float *)eb.contents, (const uint32_t *)nbb.contents,
                    colb != nil ? (uint8_t *)colb.contents : NULL,
                    rowb != nil ? (uint8_t *)rowb.contents : NULL, sp.cpu_s0,
                    sp.cpu_s1, req);
                uint64_t t_cpu1 = bm_cpu_now_ns();

                int gpu_early = 0;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_GPU;
                    }
                    if (info != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        info->gpu_ns =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    st = wait_event_spin(ctx, sig);
                    if (st == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        st = BM_ERR_GPU;
                    }
                }
                uint64_t t_done = bm_cpu_now_ns();
                if (st == BM_OK && cpu_st == BM_OK && sp.guard > 0u) {
                    cpu_st = bm_cpu_gbdt_quantize_rows_range(
                        desc, (const float *)xb.contents,
                        (const float *)eb.contents,
                        (const uint32_t *)nbb.contents,
                        colb != nil ? (uint8_t *)colb.contents : NULL,
                        rowb != nil ? (uint8_t *)rowb.contents : NULL, 0u,
                        sp.guard, req);
                    if (cpu_st == BM_OK) {
                        cpu_st = bm_cpu_gbdt_quantize_rows_range(
                            desc, (const float *)xb.contents,
                            (const float *)eb.contents,
                            (const uint32_t *)nbb.contents,
                            colb != nil ? (uint8_t *)colb.contents : NULL,
                            rowb != nil ? (uint8_t *)rowb.contents : NULL,
                            sp.gpu_s1, sp.cpu_s0, req);
                    }
                }
                if (st == BM_OK && cpu_st == BM_OK) {
                    double gw =
                        (double)(sp.gpu_s1 - sp.gpu_s0) * desc->n_features;
                    double cw =
                        (double)(sp.cpu_s1 - sp.cpu_s0) * desc->n_features;
                    hetero_record(ctx, GBDT_OP_QUANTIZE, key, gw, cw, commit_up,
                                  cb, t_cpu1 - t_cpu0, t_done - t_commit,
                                  cal_wait, gpu_early);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st != BM_OK ? st : cpu_st;
            }
        }

        // Pure GPU fallback.
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_quant_range(ctx, cb, ctx->sync_scratch, desc, 0u,
                                desc->n_samples, xb, 0u, eb, 0u, nbb, 0u, colb,
                                0u, rowb, 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &info->gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_gbdt_hist_f32(bm_gpu_gbdt *ctx, const bm_gbdt_hist_desc *desc,
                               void *x_bin_col_buf, void *grad_buf,
                               void *hess_buf, void *sample_idx_buf,
                               void *hist_out_buf,
                               const bm_gbdt_params *params,
                               bm_gbdt_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_hist_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    @autoreleasepool {
        id<MTLBuffer> xbb = (__bridge id<MTLBuffer>)x_bin_col_buf;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)grad_buf;
        id<MTLBuffer> hb = (__bridge id<MTLBuffer>)hess_buf;
        id<MTLBuffer> idxb = (__bridge id<MTLBuffer>)sample_idx_buf;
        id<MTLBuffer> outb = (__bridge id<MTLBuffer>)hist_out_buf;
        if (idxb == nil && desc->n_active != desc->n_samples) {
            return BM_ERR_ARG;
        }
        size_t xb_bytes = (size_t)desc->n_samples * desc->n_features;
        size_t gh_bytes = (size_t)desc->n_samples * sizeof(float);
        size_t idx_bytes = (size_t)desc->n_active * sizeof(uint32_t);
        size_t out_bytes = bm_gbdt_hist_bytes(1u, desc->n_features);
        if (!check_range(xbb, 0u, xb_bytes, 1u) ||
            !check_range(gb, 0u, gh_bytes, 4u) ||
            !check_range(hb, 0u, gh_bytes, 4u) ||
            !check_range(outb, 0u, out_bytes, 4u) ||
            (idxb != nil && !check_range(idxb, 0u, idx_bytes, 4u))) {
            return BM_ERR_RANGE;
        }
        if (outb == xbb || outb == gb || outb == hb ||
            (idxb != nil && outb == idxb)) {
            return BM_ERR_ARG;
        }
        int any_priv = is_private_buf(xbb) || is_private_buf(gb) ||
                       is_private_buf(hb) || is_private_buf(outb) ||
                       (idxb != nil && is_private_buf(idxb));
        if (any_priv &&
            (ctx->mode == BM_GBDT_CPU || ctx->mode == BM_GBDT_HETERO)) {
            return BM_ERR_ARG;
        }
        if (info != NULL) {
            info->bytes_in = (uint64_t)desc->n_active * desc->n_features +
                             2ull * (uint64_t)desc->n_active * sizeof(float) +
                             (idxb != nil ? idx_bytes : 0u);
            info->bytes_out = out_bytes;
        }

        bm_gbdt_mode eff = ctx->mode;
        uint64_t entries = (uint64_t)desc->n_active * desc->n_features;
        if (eff == BM_GBDT_AUTO) {
            if (any_priv) {
                eff = BM_GBDT_GPU;
            } else if (entries < 524288ull) {
                eff = BM_GBDT_CPU;
            } else if (desc->n_features >= 8u && entries >= 4194304ull) {
                eff = BM_GBDT_HETERO;
            } else {
                eff = BM_GBDT_GPU;
            }
        }
        uint32_t req = params != NULL ? params->threads : 0u;
        if (eff == BM_GBDT_CPU) {
            return bm_cpu_gbdt_hist_f32(
                desc, (const uint8_t *)xbb.contents, (const float *)gb.contents,
                (const float *)hb.contents,
                idxb != nil ? (const uint32_t *)idxb.contents : NULL,
                (bm_gbdt_hist_bin *)outb.contents, params);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_GBDT_HETERO && desc->n_features >= 2u &&
            desc->n_active > 0u) {
            // Every feature histogram is 256 * 16 = 4096 B (32 x 128B lines) ->
            // cacheline_step_u64(4096) == 1 feature: 100% cache-line disjoint,
            // ZERO merge overhead!
            uint64_t key = shape_key_4(desc->n_samples, desc->n_features,
                                       desc->n_active, idxb != nil ? 1u : 0u);
            double frac = hetero_choose_frac(ctx, GBDT_OP_HIST, key,
                                             (double)entries, 0.65);
            if (frac <= 0.0 && ctx->user_split_frac <= 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_gbdt_hist_f32(
                    desc, (const uint8_t *)xbb.contents,
                    (const float *)gb.contents, (const float *)hb.contents,
                    idxb != nil ? (const uint32_t *)idxb.contents : NULL,
                    (bm_gbdt_hist_bin *)outb.contents, params);
            }
            gbdt_linear_split sp = plan_aligned_split(
                desc->n_features,
                (uint64_t)BM_GBDT_MAX_BINS * BM_GBDT_HIST_BIN_BYTES, frac);
            if (sp.can_split) {
                int cal_wait =
                    want_hetero_cal_wait(ctx, GBDT_OP_HIST, key) ||
                    (info != NULL);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_hist_feats(
                    ctx, cb, ctx->sync_scratch, desc, sp.gpu_s0,
                    sp.gpu_s1 - sp.gpu_s0, xbb, 0u, gb, 0u, hb, 0u, idxb, 0u,
                    outb, 0u);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                uint64_t t_commit = bm_cpu_now_ns();
                uint64_t commit_up = host_sec_ns(
                    [[NSProcessInfo processInfo] systemUptime]);
                [cb commit];

                uint64_t t_cpu0 = bm_cpu_now_ns();
                bm_status cpu_st = bm_cpu_gbdt_hist_feats_range(
                    desc, (const uint8_t *)xbb.contents,
                    (const float *)gb.contents, (const float *)hb.contents,
                    idxb != nil ? (const uint32_t *)idxb.contents : NULL,
                    (bm_gbdt_hist_bin *)outb.contents, sp.cpu_s0, sp.cpu_s1,
                    req);
                uint64_t t_cpu1 = bm_cpu_now_ns();

                int gpu_early = 0;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_GPU;
                    }
                    if (info != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        info->gpu_ns =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    st = wait_event_spin(ctx, sig);
                    if (st == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        st = BM_ERR_GPU;
                    }
                }
                uint64_t t_done = bm_cpu_now_ns();
                if (st == BM_OK && cpu_st == BM_OK) {
                    double gw =
                        (double)(sp.gpu_s1 - sp.gpu_s0) * desc->n_active;
                    double cw =
                        (double)(sp.cpu_s1 - sp.cpu_s0) * desc->n_active;
                    hetero_record(ctx, GBDT_OP_HIST, key, gw, cw, commit_up, cb,
                                  t_cpu1 - t_cpu0, t_done - t_commit, cal_wait,
                                  gpu_early);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st != BM_OK ? st : cpu_st;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_hist_feats(ctx, cb, ctx->sync_scratch, desc, 0u,
                               desc->n_features, xbb, 0u, gb, 0u, hb, 0u, idxb,
                               0u, outb, 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &info->gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_gbdt_hist_sub_f32(bm_gpu_gbdt *ctx, uint32_t n_features,
                                   void *hist_parent_buf, void *hist_small_buf,
                                   void *hist_out_buf,
                                   const bm_gbdt_params *params,
                                   bm_gbdt_info *info)
{
    if (ctx == NULL || n_features == 0u) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    size_t bytes = bm_gbdt_hist_bytes(1u, n_features);
    if (bytes == 0u) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)hist_parent_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)hist_small_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)hist_out_buf;
        if (!check_range(pb, 0u, bytes, 4u) ||
            !check_range(sb, 0u, bytes, 4u) ||
            !check_range(ob, 0u, bytes, 4u)) {
            return BM_ERR_RANGE;
        }
        int any_priv =
            is_private_buf(pb) || is_private_buf(sb) || is_private_buf(ob);
        if (any_priv &&
            (ctx->mode == BM_GBDT_CPU || ctx->mode == BM_GBDT_HETERO)) {
            return BM_ERR_ARG;
        }
        if (info != NULL) {
            info->bytes_in = 2ull * bytes;
            info->bytes_out = bytes;
        }
        if (ctx->mode == BM_GBDT_CPU ||
            (ctx->mode == BM_GBDT_AUTO && !any_priv && n_features < 256u)) {
            return bm_cpu_gbdt_hist_sub_f32(
                n_features, (const bm_gbdt_hist_bin *)pb.contents,
                (const bm_gbdt_hist_bin *)sb.contents,
                (bm_gbdt_hist_bin *)ob.contents, params);
        }
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = bm_gpu_gbdt_hist_sub_f32_encode(ctx, (__bridge void *)cb,
                                             n_features, hist_parent_buf, 0u,
                                             hist_small_buf, 0u, hist_out_buf,
                                             0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &info->gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_gbdt_find_splits_f32(bm_gpu_gbdt *ctx,
                                      const bm_gbdt_split_desc *desc,
                                      void *hist_buf, void *feature_mask_buf,
                                      void *splits_out_buf,
                                      const bm_gbdt_params *params,
                                      bm_gbdt_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_split_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    @autoreleasepool {
        id<MTLBuffer> hb = (__bridge id<MTLBuffer>)hist_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)feature_mask_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)splits_out_buf;
        size_t h_bytes = bm_gbdt_hist_bytes(desc->n_nodes, desc->n_features);
        size_t o_bytes = (size_t)desc->n_nodes * BM_GBDT_SPLIT_RESULT_BYTES;
        if (!check_range(hb, 0u, h_bytes, 4u) ||
            !check_range(ob, 0u, o_bytes, 4u) ||
            (mb != nil && !check_range(mb, 0u, desc->n_features, 1u))) {
            return BM_ERR_RANGE;
        }
        if (ob == hb || (mb != nil && ob == mb)) {
            return BM_ERR_ARG;
        }
        int any_priv = is_private_buf(hb) || is_private_buf(ob) ||
                       (mb != nil && is_private_buf(mb));
        if (any_priv &&
            (ctx->mode == BM_GBDT_CPU || ctx->mode == BM_GBDT_HETERO)) {
            return BM_ERR_ARG;
        }
        if (info != NULL) {
            info->bytes_in = h_bytes + (mb != nil ? desc->n_features : 0u);
            info->bytes_out = o_bytes;
        }
        if (ctx->mode == BM_GBDT_CPU ||
            (ctx->mode == BM_GBDT_AUTO && !any_priv &&
             (uint64_t)desc->n_nodes * desc->n_features < 256ull)) {
            return bm_cpu_gbdt_find_splits_f32(
                desc, (const bm_gbdt_hist_bin *)hb.contents,
                mb != nil ? (const uint8_t *)mb.contents : NULL,
                (bm_gbdt_split_result *)ob.contents, params);
        }
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = bm_gpu_gbdt_find_splits_f32_encode(
            ctx, (__bridge void *)cb, desc, hist_buf, 0u, feature_mask_buf, 0u,
            splits_out_buf, 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &info->gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_gbdt_partition(bm_gpu_gbdt *ctx, const bm_gbdt_part_desc *desc,
                                void *x_bin_col_buf, void *in_idx_buf,
                                void *out_idx_buf, uint32_t *n_left_out,
                                const bm_gbdt_params *params,
                                bm_gbdt_info *info)
{
    if (ctx == NULL || n_left_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_part_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    @autoreleasepool {
        id<MTLBuffer> xbb = (__bridge id<MTLBuffer>)x_bin_col_buf;
        id<MTLBuffer> inb = (__bridge id<MTLBuffer>)in_idx_buf;
        id<MTLBuffer> outb = (__bridge id<MTLBuffer>)out_idx_buf;
        if (inb == nil && desc->n_active != desc->n_samples) {
            return BM_ERR_ARG;
        }
        size_t xb_bytes = (size_t)desc->n_samples * desc->n_features;
        size_t idx_bytes = (size_t)desc->n_active * sizeof(uint32_t);
        if (!check_range(xbb, 0u, xb_bytes, 1u) ||
            !check_range(outb, 0u, idx_bytes, 4u) ||
            (inb != nil && !check_range(inb, 0u, idx_bytes, 4u))) {
            return BM_ERR_RANGE;
        }
        if (outb == xbb) {
            return BM_ERR_ARG;
        }
        int any_priv = is_private_buf(xbb) || is_private_buf(outb) ||
                       (inb != nil && is_private_buf(inb));
        if (any_priv &&
            (ctx->mode == BM_GBDT_CPU || ctx->mode == BM_GBDT_HETERO)) {
            return BM_ERR_ARG;
        }
        if (info != NULL) {
            info->bytes_in =
                (uint64_t)desc->n_active + (inb != nil ? idx_bytes : 0u);
            info->bytes_out = idx_bytes;
        }
        if (ctx->mode == BM_GBDT_CPU ||
            (ctx->mode == BM_GBDT_AUTO && !any_priv &&
             desc->n_active < 65536u)) {
            return bm_cpu_gbdt_partition(
                desc, (const uint8_t *)xbb.contents,
                inb != nil ? (const uint32_t *)inb.contents : NULL,
                (uint32_t *)outb.contents, n_left_out, params);
        }

        pthread_mutex_lock(&ctx->lock);
        if (!ensure_sh(ctx->sync_scratch, ctx->dev, 0, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_partition_core(ctx, cb, ctx->sync_scratch, desc, xbb, 0u,
                                   inb, 0u, outb, 0u,
                                   ctx->sync_scratch->_sh[0], 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &info->gpu_ns : NULL);
        }
        if (st == BM_OK) {
            *n_left_out = *(const uint32_t *)ctx->sync_scratch->_sh[0].contents;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// Single-CB end-to-end GPU multi-tree histogram GBDT trainer.
static bm_status train_gpu_single_cb(bm_gpu_gbdt *ctx,
                                     const bm_gbdt_train_desc *desc,
                                     id<MTLBuffer> xbb, id<MTLBuffer> eb,
                                     id<MTLBuffer> yb,
                                     const uint8_t *base_fmask,
                                     float base_score, bm_gbdt_model *model_out,
                                     id<MTLBuffer> pred_out_b,
                                     double *gpu_ns_out)
{
    const uint32_t N = desc->n_samples;
    const uint32_t F = desc->n_features;
    const uint32_t T = desc->n_trees;
    const uint32_t D = desc->max_depth;
    const uint32_t npt = (1u << (D + 1u)) - 1u;
    const uint32_t tot_nodes = T * npt;
    const uint32_t max_level_nodes = 1u << (D - 1u);
    uint32_t target_ch = (N + 8191u) / 8192u;
    if (target_ch < 1u) {
        target_ch = 1u;
    }
    if (target_ch > 64u) {
        target_ch = 64u;
    }
    const uint32_t max_hist_chunks =
        max_level_nodes > target_ch ? max_level_nodes : target_ch;
    const uint32_t max_part_tiles = (N + 4095u) / 4096u + max_level_nodes;
    uint32_t loss_tgs = (N + 255u) / 256u;
    if (loss_tgs > 256u) {
        loss_tgs = 256u;
    }
    if (loss_tgs < 1u) {
        loss_tgs = 1u;
    }

    gbdt_gpu_cache *c = ctx->cache;
    if (c->pso_tr_init_pred_gh.maxTotalThreadsPerThreadgroup < 256u ||
        c->pso_tr_init_tree.maxTotalThreadsPerThreadgroup < 128u ||
        c->pso_tr_plan_level.maxTotalThreadsPerThreadgroup < 1u ||
        c->pso_tr_hist_batch.maxTotalThreadsPerThreadgroup < 128u ||
        c->pso_tr_hist_merge.maxTotalThreadsPerThreadgroup < 256u ||
        c->pso_tr_hist_sub.maxTotalThreadsPerThreadgroup < 256u ||
        c->pso_tr_find_splits_feat.maxTotalThreadsPerThreadgroup < 256u ||
        c->pso_tr_find_splits.maxTotalThreadsPerThreadgroup < 128u ||
        c->pso_tr_plan_part.maxTotalThreadsPerThreadgroup < 1u ||
        c->pso_tr_part_count.maxTotalThreadsPerThreadgroup < 256u ||
        c->pso_tr_part_scan.maxTotalThreadsPerThreadgroup < 256u ||
        c->pso_tr_part_scatter.maxTotalThreadsPerThreadgroup < 256u ||
        c->pso_tr_apply_gh.maxTotalThreadsPerThreadgroup < 256u ||
        c->pso_tr_reduce_loss.maxTotalThreadsPerThreadgroup < 1u) {
        return BM_ERR_UNSUPPORTED;
    }

    BmGbdtScratch *sc = ctx->sync_scratch;
    size_t hist_one_bytes = (size_t)max_level_nodes * F * BM_GBDT_MAX_BINS *
                            GBDT_TRAIN_HIST_BIN_BYTES;
    size_t parts_bytes =
        (size_t)max_hist_chunks * F * BM_GBDT_MAX_BINS * 24u;
    size_t pred_bytes = (size_t)N * sizeof(float);
    size_t gh_bytes = (size_t)N * 2u * sizeof(float);
    size_t idx_bytes = (size_t)N * sizeof(uint32_t);
    size_t ranges_bytes = (size_t)npt * 16u;
    size_t hj_bytes = (size_t)max_hist_chunks * 16u;
    size_t sp_bytes = (size_t)(1u << D) * 8u;
    size_t sub_bytes = (size_t)max_level_nodes * 16u;
    size_t pt_bytes = (size_t)max_part_tiles * 16u;
    size_t bm_bytes = (size_t)max_part_tiles * 128u * sizeof(uint32_t);
    size_t tc_bytes = (size_t)max_part_tiles * sizeof(uint32_t);
    size_t nl_bytes = (size_t)max_level_nodes * sizeof(uint32_t);
    size_t lp_bytes = (size_t)loss_tgs * 2u * sizeof(float);
    size_t fs_bytes = (size_t)max_level_nodes * F * 48u;

    if (!ensure_priv(sc, ctx->dev, 0, pred_bytes) ||
        !ensure_priv(sc, ctx->dev, 1, gh_bytes) ||
        !ensure_priv(sc, ctx->dev, 2, idx_bytes) ||
        !ensure_priv(sc, ctx->dev, 3, idx_bytes) ||
        !ensure_priv(sc, ctx->dev, 4, ranges_bytes) ||
        !ensure_priv(sc, ctx->dev, 5, hist_one_bytes) ||
        !ensure_priv(sc, ctx->dev, 6, hist_one_bytes) ||
        !ensure_priv(sc, ctx->dev, 7, parts_bytes) ||
        !ensure_priv(sc, ctx->dev, 8, hj_bytes) ||
        !ensure_priv(sc, ctx->dev, 9, sp_bytes) ||
        !ensure_priv(sc, ctx->dev, 10, sub_bytes) ||
        !ensure_priv(sc, ctx->dev, 11, pt_bytes) ||
        !ensure_priv(sc, ctx->dev, 12, bm_bytes) ||
        !ensure_priv(sc, ctx->dev, 13, tc_bytes) ||
        !ensure_priv(sc, ctx->dev, 14, nl_bytes) ||
        !ensure_priv(sc, ctx->dev, 15, lp_bytes) ||
        !ensure_priv(sc, ctx->dev, 16, fs_bytes)) {
        return BM_ERR_MEMORY;
    }

    // Shared buffers for per-tree masks & compact model readback.
    if (!ensure_sh(sc, ctx->dev, 0, (size_t)tot_nodes * sizeof(int32_t)) ||
        !ensure_sh(sc, ctx->dev, 1, (size_t)tot_nodes * sizeof(uint8_t)) ||
        !ensure_sh(sc, ctx->dev, 2, (size_t)tot_nodes * sizeof(uint8_t)) ||
        !ensure_sh(sc, ctx->dev, 3, (size_t)tot_nodes * sizeof(float)) ||
        !ensure_sh(sc, ctx->dev, 4, (size_t)tot_nodes * sizeof(int32_t)) ||
        !ensure_sh(sc, ctx->dev, 5, (size_t)tot_nodes * sizeof(int32_t)) ||
        !ensure_sh(sc, ctx->dev, 6, (size_t)tot_nodes * sizeof(float)) ||
        !ensure_sh(sc, ctx->dev, 7, (size_t)T * F) ||
        !ensure_sh(sc, ctx->dev, 8, 64u)) {
        return BM_ERR_MEMORY;
    }
    uint8_t *masks_all = (uint8_t *)sc->_sh[7].contents;
    for (uint32_t t = 0u; t < T; t++) {
        bm_cpu_gbdt_colsample_mask(F, desc->colsample_bytree, desc->seed, t,
                                   base_fmask, masks_all + (size_t)t * F);
    }

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    gpu_train_params tp;
    tp.n_samples = N;
    tp.n_features = F;
    tp.max_depth = D;
    tp.depth = 0u;
    tp.tree_idx = 0u;
    tp.npt = npt;
    tp.objective = (uint32_t)desc->objective;
    tp.min_child_samples = desc->min_child_samples;
    tp.has_edges = eb != nil ? 1u : 0u;
    tp.max_hist_chunks = max_hist_chunks;
    tp.max_part_tiles = max_part_tiles;
    tp.loss_tgs = loss_tgs;
    tp.base_score = base_score;
    tp.learning_rate = desc->learning_rate;
    tp.reg_lambda = desc->reg_lambda;
    tp.reg_alpha = desc->reg_alpha;
    tp.min_child_weight = desc->min_child_weight;
    tp.min_split_gain = desc->min_split_gain;

    // 1. Initialize pred[i] = base_score and initial gh[i].
    [enc setComputePipelineState:c->pso_tr_init_pred_gh];
    [enc setBuffer:yb offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[0] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[1] offset:0u atIndex:2];
    [enc setBytes:&tp length:sizeof tp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t init_n = npt > max_hist_chunks ? npt : max_hist_chunks;
    id<MTLBuffer> edges_bind = eb != nil ? eb : c->dummy_buf;

    for (uint32_t t = 0u; t < T; t++) {
        tp.tree_idx = t;
        tp.depth = 0u;
        size_t mask_off = (size_t)t * F;

        [enc setComputePipelineState:c->pso_tr_init_tree];
        [enc setBuffer:sc->_priv[4] offset:0u atIndex:0];
        [enc setBuffer:sc->_sh[0] offset:0u atIndex:1];
        [enc setBuffer:sc->_sh[1] offset:0u atIndex:2];
        [enc setBuffer:sc->_sh[2] offset:0u atIndex:3];
        [enc setBuffer:sc->_sh[3] offset:0u atIndex:4];
        [enc setBuffer:sc->_sh[4] offset:0u atIndex:5];
        [enc setBuffer:sc->_sh[5] offset:0u atIndex:6];
        [enc setBuffer:sc->_sh[6] offset:0u atIndex:7];
        [enc setBuffer:sc->_priv[8] offset:0u atIndex:8];
        [enc setBuffer:sc->_priv[9] offset:0u atIndex:9];
        [enc setBytes:&tp length:sizeof tp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((init_n + 127u) / 128u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        for (uint32_t d = 0u; d < D; d++) {
            tp.depth = d;
            uint32_t k_cur = 1u << d;
            id<MTLBuffer> idx_in = sc->_priv[2 + (d & 1u)];
            id<MTLBuffer> idx_out = sc->_priv[2 + ((d + 1u) & 1u)];
            id<MTLBuffer> hist_cur = sc->_priv[5 + (d & 1u)];
            id<MTLBuffer> hist_prev = sc->_priv[5 + ((d + 1u) & 1u)];

            if (d > 0u) {
                [enc setComputePipelineState:c->pso_tr_plan_level];
                [enc setBuffer:sc->_priv[4] offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[8] offset:0u atIndex:1];
                [enc setBuffer:sc->_priv[9] offset:0u atIndex:2];
                [enc setBuffer:sc->_priv[10] offset:0u atIndex:3];
                [enc setBytes:&tp length:sizeof tp atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
            }

            // Batched 128T 4-private-bank SIMDgroup histograms for all small nodes at depth d.
            [enc setComputePipelineState:c->pso_tr_hist_batch];
            [enc setBuffer:xbb offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[1] offset:0u atIndex:1];
            [enc setBuffer:idx_in offset:0u atIndex:2];
            [enc setBuffer:sc->_sh[7] offset:mask_off atIndex:3];
            [enc setBuffer:sc->_priv[8] offset:0u atIndex:4];
            [enc setBuffer:sc->_priv[7] offset:0u atIndex:5];
            [enc setBytes:&tp length:sizeof tp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(F, max_hist_chunks, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            [enc setComputePipelineState:c->pso_tr_hist_merge];
            [enc setBuffer:sc->_priv[7] offset:0u atIndex:0];
            [enc setBuffer:sc->_sh[7] offset:mask_off atIndex:1];
            [enc setBuffer:sc->_priv[9] offset:0u atIndex:2];
            [enc setBuffer:hist_cur offset:0u atIndex:3];
            [enc setBytes:&tp length:sizeof tp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(F, k_cur, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            if (d > 0u) {
                uint32_t k_prev = 1u << (d - 1u);
                [enc setComputePipelineState:c->pso_tr_hist_sub];
                [enc setBuffer:hist_prev offset:0u atIndex:0];
                [enc setBuffer:sc->_sh[7] offset:mask_off atIndex:1];
                [enc setBuffer:sc->_priv[10] offset:0u atIndex:2];
                [enc setBuffer:hist_cur offset:0u atIndex:3];
                [enc setBytes:&tp length:sizeof tp atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(F, k_prev, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }

            [enc setComputePipelineState:c->pso_tr_find_splits_feat];
            [enc setBuffer:hist_cur offset:0u atIndex:0];
            [enc setBuffer:sc->_sh[7] offset:mask_off atIndex:1];
            [enc setBuffer:sc->_priv[4] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[16] offset:0u atIndex:3];
            [enc setBytes:&tp length:sizeof tp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(F, k_cur, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:c->pso_tr_find_splits];
            [enc setBuffer:sc->_priv[16] offset:0u atIndex:0];
            [enc setBuffer:sc->_sh[7] offset:mask_off atIndex:1];
            [enc setBuffer:edges_bind offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[4] offset:0u atIndex:3];
            [enc setBuffer:sc->_sh[0] offset:0u atIndex:4];
            [enc setBuffer:sc->_sh[1] offset:0u atIndex:5];
            [enc setBuffer:sc->_sh[2] offset:0u atIndex:6];
            [enc setBuffer:sc->_sh[3] offset:0u atIndex:7];
            [enc setBuffer:sc->_sh[4] offset:0u atIndex:8];
            [enc setBuffer:sc->_sh[5] offset:0u atIndex:9];
            [enc setBuffer:sc->_sh[6] offset:0u atIndex:10];
            [enc setBytes:&tp length:sizeof tp atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(k_cur, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            if (d + 1u < D) {
                [enc setComputePipelineState:c->pso_tr_plan_part];
                [enc setBuffer:sc->_priv[4] offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[11] offset:0u atIndex:1];
                [enc setBuffer:sc->_priv[9] offset:0u atIndex:2];
                [enc setBytes:&tp length:sizeof tp atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

                [enc setComputePipelineState:c->pso_tr_part_count];
                [enc setBuffer:xbb offset:0u atIndex:0];
                [enc setBuffer:idx_in offset:0u atIndex:1];
                [enc setBuffer:sc->_sh[0] offset:0u atIndex:2];
                [enc setBuffer:sc->_sh[1] offset:0u atIndex:3];
                [enc setBuffer:sc->_sh[2] offset:0u atIndex:4];
                [enc setBuffer:sc->_priv[11] offset:0u atIndex:5];
                [enc setBuffer:sc->_priv[12] offset:0u atIndex:6];
                [enc setBuffer:sc->_priv[13] offset:0u atIndex:7];
                [enc setBytes:&tp length:sizeof tp atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(max_part_tiles, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                [enc setComputePipelineState:c->pso_tr_part_scan];
                [enc setBuffer:sc->_priv[9] offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[13] offset:0u atIndex:1];
                [enc setBuffer:sc->_priv[4] offset:0u atIndex:2];
                [enc setBuffer:sc->_priv[14] offset:0u atIndex:3];
                [enc setBytes:&tp length:sizeof tp atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(k_cur, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                [enc setComputePipelineState:c->pso_tr_part_scatter];
                [enc setBuffer:idx_in offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[12] offset:0u atIndex:1];
                [enc setBuffer:sc->_priv[13] offset:0u atIndex:2];
                [enc setBuffer:sc->_priv[4] offset:0u atIndex:3];
                [enc setBuffer:sc->_priv[14] offset:0u atIndex:4];
                [enc setBuffer:sc->_priv[11] offset:0u atIndex:5];
                [enc setBuffer:idx_out offset:0u atIndex:6];
                [enc setBytes:&tp length:sizeof tp atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(max_part_tiles, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
        }

        // Update pred[i] and gh[i]; compute exact f64 loss on the final tree.
        tp.depth = (t + 1u == T) ? 1u : 0u;
        [enc setComputePipelineState:c->pso_tr_apply_gh];
        [enc setBuffer:xbb offset:0u atIndex:0];
        [enc setBuffer:yb offset:0u atIndex:1];
        [enc setBuffer:sc->_sh[0] offset:0u atIndex:2];
        [enc setBuffer:sc->_sh[1] offset:0u atIndex:3];
        [enc setBuffer:sc->_sh[2] offset:0u atIndex:4];
        [enc setBuffer:sc->_sh[6] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[0] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[1] offset:0u atIndex:7];
        [enc setBuffer:sc->_priv[15] offset:0u atIndex:8];
        [enc setBytes:&tp length:sizeof tp atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(loss_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso_tr_reduce_loss];
    [enc setBuffer:sc->_priv[15] offset:0u atIndex:0];
    [enc setBuffer:sc->_sh[8] offset:0u atIndex:1];
    [enc setBytes:&tp length:sizeof tp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc endEncoding];

    if (pred_out_b != nil) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit == nil) {
            return BM_ERR_METAL;
        }
        [blit copyFromBuffer:sc->_priv[0]
                sourceOffset:0u
                    toBuffer:pred_out_b
           destinationOffset:0u
                        size:pred_bytes];
        [blit endEncoding];
    }

    bm_status st = commit_and_wait_locked(ctx, cb, 0, gpu_ns_out);
    if (st != BM_OK) {
        return st;
    }

    // Materialize caller-owned bm_gbdt_model.
    bm_gbdt_model m;
    memset(&m, 0, sizeof m);
    m.n_trees = T;
    m.n_features = F;
    m.max_depth = D;
    m.total_nodes = tot_nodes;
    m.objective = desc->objective;
    m.base_score = base_score;
    m.learning_rate = desc->learning_rate;
    m.is_level_order = 1u;
    uint64_t loss_bits = *(const uint64_t *)sc->_sh[8].contents;
    memcpy(&m.train_loss, &loss_bits, sizeof m.train_loss);

    m.tree_offsets = (uint32_t *)malloc(((size_t)T + 1u) * sizeof(uint32_t));
    m.split_feature = (int32_t *)malloc((size_t)tot_nodes * sizeof(int32_t));
    m.split_bin = (uint8_t *)malloc(tot_nodes);
    m.default_left = (uint8_t *)malloc(tot_nodes);
    m.split_threshold = (float *)malloc((size_t)tot_nodes * sizeof(float));
    m.left_child = (int32_t *)malloc((size_t)tot_nodes * sizeof(int32_t));
    m.right_child = (int32_t *)malloc((size_t)tot_nodes * sizeof(int32_t));
    m.leaf_value = (float *)malloc((size_t)tot_nodes * sizeof(float));
    if (m.tree_offsets == NULL || m.split_feature == NULL ||
        m.split_bin == NULL || m.default_left == NULL ||
        m.split_threshold == NULL || m.left_child == NULL ||
        m.right_child == NULL || m.leaf_value == NULL) {
        bm_gbdt_model_free(&m);
        return BM_ERR_MEMORY;
    }
    for (uint32_t t = 0u; t <= T; t++) {
        m.tree_offsets[t] = t * npt;
    }
    memcpy(m.split_feature, sc->_sh[0].contents,
           (size_t)tot_nodes * sizeof(int32_t));
    memcpy(m.split_bin, sc->_sh[1].contents, tot_nodes);
    memcpy(m.default_left, sc->_sh[2].contents, tot_nodes);
    memcpy(m.split_threshold, sc->_sh[3].contents,
           (size_t)tot_nodes * sizeof(float));
    memcpy(m.left_child, sc->_sh[4].contents,
           (size_t)tot_nodes * sizeof(int32_t));
    memcpy(m.right_child, sc->_sh[5].contents,
           (size_t)tot_nodes * sizeof(int32_t));
    memcpy(m.leaf_value, sc->_sh[6].contents,
           (size_t)tot_nodes * sizeof(float));
    *model_out = m;
    return BM_OK;
}

bm_status bm_gpu_gbdt_train_f32(bm_gpu_gbdt *ctx,
                                const bm_gbdt_train_desc *desc,
                                void *x_bin_col_buf, void *edges_buf,
                                void *y_buf, void *feature_mask_buf,
                                bm_gbdt_model *model_out, void *pred_out_buf,
                                const bm_gbdt_params *params,
                                bm_gbdt_info *info)
{
    if (ctx == NULL || model_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_train_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    @autoreleasepool {
        id<MTLBuffer> xbb = (__bridge id<MTLBuffer>)x_bin_col_buf;
        id<MTLBuffer> eb = (__bridge id<MTLBuffer>)edges_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)feature_mask_buf;
        id<MTLBuffer> pob = (__bridge id<MTLBuffer>)pred_out_buf;
        size_t xb_bytes = (size_t)desc->n_samples * desc->n_features;
        size_t y_bytes = (size_t)desc->n_samples * sizeof(float);
        size_t e_bytes =
            (size_t)desc->n_features * BM_GBDT_EDGE_STRIDE * sizeof(float);
        if (!check_range(xbb, 0u, xb_bytes, 1u) ||
            !check_range(yb, 0u, y_bytes, 4u) ||
            (eb != nil && !check_range(eb, 0u, e_bytes, 4u)) ||
            (mb != nil && !check_range(mb, 0u, desc->n_features, 1u)) ||
            (pob != nil && !check_range(pob, 0u, y_bytes, 4u))) {
            return BM_ERR_RANGE;
        }
        if (pob != nil &&
            (pob == xbb || pob == yb || (eb != nil && pob == eb) ||
             (mb != nil && pob == mb))) {
            return BM_ERR_ARG;
        }
        int any_priv = is_private_buf(xbb) || is_private_buf(yb) ||
                       (eb != nil && is_private_buf(eb)) ||
                       (mb != nil && is_private_buf(mb)) ||
                       (pob != nil && is_private_buf(pob));
        if (any_priv &&
            (ctx->mode == BM_GBDT_CPU || ctx->mode == BM_GBDT_HETERO)) {
            return BM_ERR_ARG;
        }
        if (info != NULL) {
            info->bytes_in = (uint64_t)xb_bytes * desc->n_trees + y_bytes;
            info->bytes_out = pob != nil ? y_bytes : 0u;
        }

        bm_gbdt_mode eff = ctx->mode;
        if (eff == BM_GBDT_AUTO) {
            if (any_priv) {
                eff = BM_GBDT_GPU;
            } else if ((uint64_t)desc->n_samples * desc->n_features <
                       1048576ull) {
                eff = BM_GBDT_CPU;
            } else {
                eff = BM_GBDT_GPU;
            }
        }
        if (eff == BM_GBDT_CPU) {
            return bm_cpu_gbdt_train_f32(
                desc, (const uint8_t *)xbb.contents,
                eb != nil ? (const float *)eb.contents : NULL,
                (const float *)yb.contents,
                mb != nil ? (const uint8_t *)mb.contents : NULL, model_out,
                pob != nil ? (float *)pob.contents : NULL, params);
        }

        // Check whether full level-wide single-CB GPU histograms fit in <=128 MiB.
        uint32_t max_ln = 1u << (desc->max_depth - 1u);
        size_t hist_one_b = 0u, hist_two_b = 0u;
        int fits_1cb = !mul_sz_ovf((size_t)max_ln * desc->n_features,
                                   BM_GBDT_MAX_BINS * GBDT_TRAIN_HIST_BIN_BYTES,
                                   &hist_one_b) &&
                       !mul_sz_ovf(hist_one_b, 2u, &hist_two_b) &&
                       hist_two_b <= 2u * GBDT_TRAIN_MAX_HIST_BYTES;

        pthread_mutex_lock(&ctx->lock);
        double gpu_ns = 0.0;
        double *gptr = info != NULL ? &gpu_ns : NULL;

        if (!fits_1cb) {
            // Very deep/wide tree (e.g. max_depth 11..12 with wide F): use
            // O(max_depth * F) exact CPU DFS trainer, staging private bufs if any.
            BmGbdtScratch *sc = ctx->sync_scratch;
            const uint8_t *x_p = NULL;
            const float *e_p = NULL;
            const float *y_p = NULL;
            const uint8_t *m_p = NULL;
            float *po_p = NULL;
            if (is_private_buf(xbb)) {
                if (!ensure_sh(sc, ctx->dev, 0, xb_bytes)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                st = blit_copy_sync(ctx, xbb, 0u, sc->_sh[0], 0u, xb_bytes,
                                    gptr);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                x_p = (const uint8_t *)sc->_sh[0].contents;
            } else {
                x_p = (const uint8_t *)xbb.contents;
            }
            if (eb != nil) {
                if (is_private_buf(eb)) {
                    if (!ensure_sh(sc, ctx->dev, 1, e_bytes)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_MEMORY;
                    }
                    st = blit_copy_sync(ctx, eb, 0u, sc->_sh[1], 0u, e_bytes,
                                        gptr);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                    e_p = (const float *)sc->_sh[1].contents;
                } else {
                    e_p = (const float *)eb.contents;
                }
            }
            if (is_private_buf(yb)) {
                if (!ensure_sh(sc, ctx->dev, 2, y_bytes)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                st = blit_copy_sync(ctx, yb, 0u, sc->_sh[2], 0u, y_bytes, gptr);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                y_p = (const float *)sc->_sh[2].contents;
            } else {
                y_p = (const float *)yb.contents;
            }
            if (mb != nil) {
                if (is_private_buf(mb)) {
                    if (!ensure_sh(sc, ctx->dev, 3, desc->n_features)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_MEMORY;
                    }
                    st = blit_copy_sync(ctx, mb, 0u, sc->_sh[3], 0u,
                                        desc->n_features, gptr);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                    m_p = (const uint8_t *)sc->_sh[3].contents;
                } else {
                    m_p = (const uint8_t *)mb.contents;
                }
            }
            if (pob != nil) {
                if (is_private_buf(pob)) {
                    if (!ensure_sh(sc, ctx->dev, 4, y_bytes)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_MEMORY;
                    }
                    po_p = (float *)sc->_sh[4].contents;
                } else {
                    po_p = (float *)pob.contents;
                }
            }
            st = bm_cpu_gbdt_train_f32(desc, x_p, e_p, y_p, m_p, model_out,
                                       po_p, params);
            if (st == BM_OK && pob != nil && is_private_buf(pob)) {
                st = blit_copy_sync(ctx, sc->_sh[4], 0u, pob, 0u, y_bytes,
                                    gptr);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (info != NULL) {
                info->gpu_ns = gpu_ns;
            }
            return st;
        }

        // Validate labels y and compute exact double base_score (blit y/mask
        // only if private).
        BmGbdtScratch *sc = ctx->sync_scratch;
        const float *y_host = NULL;
        if (is_private_buf(yb)) {
            if (!ensure_sh(sc, ctx->dev, 9, y_bytes)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            st = blit_copy_sync(ctx, yb, 0u, sc->_sh[9], 0u, y_bytes, gptr);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            y_host = (const float *)sc->_sh[9].contents;
        } else {
            y_host = (const float *)yb.contents;
        }
        double sum_y = 0.0;
        for (uint32_t i = 0u; i < desc->n_samples; i++) {
            float yi = y_host[i];
            if (!isfinite(yi)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_NONFINITE;
            }
            if (desc->objective == BM_GBDT_OBJ_LOGISTIC &&
                (yi < 0.0f || yi > 1.0f)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_RANGE;
            }
            sum_y += (double)yi;
        }
        double mean_y = sum_y / (double)desc->n_samples;
        float base_score = 0.0f;
        if (desc->objective == BM_GBDT_OBJ_L2) {
            base_score = (float)mean_y;
        } else {
            double p0 = mean_y;
            if (p0 < 1e-6) {
                p0 = 1e-6;
            }
            if (p0 > 1.0 - 1e-6) {
                p0 = 1.0 - 1e-6;
            }
            base_score = (float)log(p0 / (1.0 - p0));
        }

        uint8_t *fmask_copy = NULL;
        if (mb != nil) {
            fmask_copy = (uint8_t *)malloc(desc->n_features);
            if (fmask_copy == NULL) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            if (is_private_buf(mb)) {
                if (!ensure_sh(sc, ctx->dev, 8, desc->n_features)) {
                    free(fmask_copy);
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                st = blit_copy_sync(ctx, mb, 0u, sc->_sh[8], 0u,
                                    desc->n_features, gptr);
                if (st != BM_OK) {
                    free(fmask_copy);
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                memcpy(fmask_copy, sc->_sh[8].contents, desc->n_features);
            } else {
                memcpy(fmask_copy, mb.contents, desc->n_features);
            }
        }

        st = train_gpu_single_cb(ctx, desc, xbb, eb, yb, fmask_copy, base_score,
                                 model_out, pob, gptr);
        free(fmask_copy);
        pthread_mutex_unlock(&ctx->lock);
        if (info != NULL) {
            info->gpu_ns = gpu_ns;
        }
        return st;
    }
}

static bm_status predict_packed_sync_impl(bm_gpu_gbdt *ctx,
                                          const bm_gbdt_predict_desc *desc,
                                          id<MTLBuffer> pmb, id<MTLBuffer> xb,
                                          id<MTLBuffer> ob,
                                          const bm_gbdt_params *params,
                                          bm_gbdt_info *info)
{
    size_t x_bytes = (size_t)desc->n_samples * desc->n_features * sizeof(float);
    size_t o_bytes = (size_t)desc->n_samples * sizeof(float);
    if (!check_range(pmb, 0u, GBDT_PACKED_HEADER_BYTES, 4u) ||
        !check_range(xb, 0u, x_bytes, 4u) ||
        !check_range(ob, 0u, o_bytes, 4u)) {
        return BM_ERR_RANGE;
    }
    if (ob == xb || ob == pmb) {
        return BM_ERR_ARG;
    }
    int any_priv =
        is_private_buf(pmb) || is_private_buf(xb) || is_private_buf(ob);
    if (any_priv &&
        (ctx->mode == BM_GBDT_CPU || ctx->mode == BM_GBDT_HETERO)) {
        return BM_ERR_ARG;
    }

    uint32_t n_trees_est = 1u;
    uint32_t max_depth_est = 1u;
    size_t pm_len = pmb.length;
    if (!is_private_buf(pmb)) {
        gpu_packed_hdr hdr;
        bm_status st =
            validate_packed_hdr_gpu(pmb, 0u, desc->n_features, &hdr, &pm_len);
        if (st != BM_OK) {
            return st;
        }
        n_trees_est = hdr.n_trees;
        max_depth_est = hdr.max_depth;
    }
    if (info != NULL) {
        info->bytes_in = x_bytes + pm_len;
        info->bytes_out = o_bytes;
    }

    bm_gbdt_mode eff = ctx->mode;
    uint64_t work_evals =
        (uint64_t)desc->n_samples * n_trees_est * max_depth_est;
    if (eff == BM_GBDT_AUTO) {
        if (any_priv) {
            eff = BM_GBDT_GPU;
        } else if (work_evals < 2000000ull) {
            eff = BM_GBDT_CPU;
        } else if (work_evals >= 32000000ull) {
            eff = BM_GBDT_HETERO;
        } else {
            eff = BM_GBDT_GPU;
        }
    }
    uint32_t req = params != NULL ? params->threads : 0u;
    if (eff == BM_GBDT_CPU) {
        return bm_cpu_gbdt_predict_packed_rows_range(
            desc, pmb.contents, pm_len, (const float *)xb.contents,
            (float *)ob.contents, 0u, desc->n_samples, req);
    }

    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_GBDT_HETERO) {
        uint64_t key = shape_key_4(desc->n_samples, desc->n_features,
                                   n_trees_est, max_depth_est);
        double init_f = (max_depth_est >= 7u) ? 0.962 : 0.952;
        double frac = hetero_choose_frac(ctx, GBDT_OP_PREDICT, key,
                                         (double)work_evals, init_f);
        if (frac <= 0.0 && ctx->user_split_frac <= 0.0f) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_gbdt_predict_packed_rows_range(
                desc, pmb.contents, pm_len, (const float *)xb.contents,
                (float *)ob.contents, 0u, desc->n_samples, req);
        }
        // pred_out[N] is float32 -> cacheline_step_u64(4) == 32 rows (128 B).
        gbdt_linear_split sp =
            plan_aligned_split(desc->n_samples, sizeof(float), frac);
        if (sp.can_split) {
            int cal_wait =
                want_hetero_cal_wait(ctx, GBDT_OP_PREDICT, key) ||
                (info != NULL);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status st =
                encode_predict_range(ctx, cb, desc, sp.gpu_s0, sp.gpu_s1, pmb,
                                     0u, xb, 0u, ob, 0u);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            uint64_t sig = 0ull;
            if (!cal_wait) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            uint64_t t_commit = bm_cpu_now_ns();
            uint64_t commit_up =
                host_sec_ns([[NSProcessInfo processInfo] systemUptime]);
            [cb commit];

            uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_status cpu_st = bm_cpu_gbdt_predict_packed_rows_range(
                desc, pmb.contents, pm_len, (const float *)xb.contents,
                (float *)ob.contents, sp.cpu_s0, sp.cpu_s1, req);
            uint64_t t_cpu1 = bm_cpu_now_ns();

            int gpu_early = 0;
            if (cal_wait) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    st = BM_ERR_GPU;
                }
                if (info != NULL) {
                    CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    info->gpu_ns =
                        (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                st = wait_event_spin(ctx, sig);
                if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
            uint64_t t_done = bm_cpu_now_ns();
            if (st == BM_OK && cpu_st == BM_OK) {
                double gw = (double)(sp.gpu_s1 - sp.gpu_s0) * n_trees_est *
                            max_depth_est;
                double cw = (double)(sp.cpu_s1 - sp.cpu_s0) * n_trees_est *
                            max_depth_est;
                hetero_record(ctx, GBDT_OP_PREDICT, key, gw, cw, commit_up, cb,
                              t_cpu1 - t_cpu0, t_done - t_commit, cal_wait,
                              gpu_early);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st != BM_OK ? st : cpu_st;
        }
    }

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    bm_status st = encode_predict_range(ctx, cb, desc, 0u, desc->n_samples, pmb,
                                        0u, xb, 0u, ob, 0u);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_gbdt_predict_packed_f32(bm_gpu_gbdt *ctx,
                                         const bm_gbdt_predict_desc *desc,
                                         void *packed_model_buf, void *x_buf,
                                         void *pred_out_buf,
                                         const bm_gbdt_params *params,
                                         bm_gbdt_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_predict_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    @autoreleasepool {
        return predict_packed_sync_impl(
            ctx, desc, (__bridge id<MTLBuffer>)packed_model_buf,
            (__bridge id<MTLBuffer>)x_buf, (__bridge id<MTLBuffer>)pred_out_buf,
            params, info);
    }
}

bm_status bm_gpu_gbdt_predict_f32(bm_gpu_gbdt *ctx,
                                  const bm_gbdt_predict_desc *desc,
                                  const bm_gbdt_model *model, void *x_buf,
                                  void *pred_out_buf,
                                  const bm_gbdt_params *params,
                                  bm_gbdt_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gbdt_predict_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_model_check(model);
    if (st != BM_OK) {
        return st;
    }
    if (model->n_features != desc->n_features) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)pred_out_buf;
        size_t x_bytes =
            (size_t)desc->n_samples * desc->n_features * sizeof(float);
        size_t o_bytes = (size_t)desc->n_samples * sizeof(float);
        if (!check_range(xb, 0u, x_bytes, 4u) ||
            !check_range(ob, 0u, o_bytes, 4u)) {
            return BM_ERR_RANGE;
        }
        if (ob == xb) {
            return BM_ERR_ARG;
        }
        int any_priv = is_private_buf(xb) || is_private_buf(ob);
        if (any_priv &&
            (ctx->mode == BM_GBDT_CPU || ctx->mode == BM_GBDT_HETERO)) {
            return BM_ERR_ARG;
        }
        size_t p_sz = bm_gbdt_packed_model_bytes(model);
        if (p_sz == 0u) {
            return BM_ERR_FORMAT;
        }
        // Pack model into a caller-safe shared Metal buffer (use a dedicated
        // pooled scratch slot so concurrent callers sharing ctx never race on
        // sync_scratch before locking!).
        BmGbdtScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !ensure_sh(sc, ctx->dev, 0, p_sz)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        st = bm_gbdt_pack_model(model, sc->_sh[0].contents, p_sz);
        if (st == BM_OK) {
            st = predict_packed_sync_impl(ctx, desc, sc->_sh[0], xb, ob, params,
                                          info);
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}
