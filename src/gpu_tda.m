// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/tda.h>
#include <baremetal/timing.h>

#define TDA_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_tda.c
TDA_HIDDEN uint32_t bm_tda_pcores(void);
TDA_HIDDEN bm_status bm_tda_cpu_h0_range(
    const float *points, const uint32_t *edge_uv, const float *edge_w,
    float *death_out, uint32_t *beta0_out, float *total_pers_out,
    uint32_t *edges_out, const bm_tda_h0_params *params, uint32_t b0,
    uint32_t b1, double *sum_pers_out, double *ssq_out, double *peak_out,
    uint32_t *tot_bars_out, uint32_t *tot_beta0_out);
TDA_HIDDEN bm_status bm_tda_cpu_vec_range(
    const float *diagrams, const uint32_t *bar_counts, float *pi_out,
    float *pl_out, uint32_t *betti_out, const bm_tda_vec_params *params,
    uint32_t b0, uint32_t b1, double *sum_out, double *ssq_out,
    double *peak_out);
TDA_HIDDEN bm_status bm_tda_validate_diagrams_cpu(
    const float *diagrams, const uint32_t *bar_counts, uint32_t B, uint32_t M);
TDA_HIDDEN bm_status bm_tda_cpu_dist_pairs_range(
    const float *diagrams, const uint32_t *bar_counts, float *pair_out,
    const bm_tda_dist_params *params, uint32_t p0, uint32_t p1,
    double *sum_out, double *ssq_out, double *peak_out);
TDA_HIDDEN void bm_tda_scatter_sym_matrix(const float *pair_d, uint32_t B,
                                          float *dist_out);

#define TDA_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define TDA_POOL_KEEP 8u
#define TDA_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define TDA_TG 256u
#define TDA_SCAN_ELEMS 512u
#define TDA_RADIX_BLKS 256u
#define TDA_SUM_BYTES ((size_t)BM_TDA_SUMMARY_WORDS * sizeof(uint32_t))
#define TDA_ST_NONFINITE 1u
#define TDA_ST_RANGE 2u
#define TDA_ST_ARENA_OVF 4u

#define TDA_HETERO_CAL_CALLS 4u
#define TDA_HETERO_WINDOW 64u
#define TDA_HETERO_ALONE_TICK 32u
#define TDA_HETERO_MIN_FRAC 0.05
#define TDA_HETERO_MAX_FRAC 0.97
#define TDA_HETERO_HYSTERESIS 0.02
#define TDA_HETERO_RATE_ALPHA 0.50
#define TDA_HETERO_SNAP_RATIO 1.25
#define TDA_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_tda_mode m)
{
    return m >= BM_TDA_AUTO && m <= BM_TDA_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// 4-byte alignment, bounds, and 32-bit shader-offset wraparound guard.
static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct tda_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} tda_mtl_range;

static inline int mtl_ranges_overlap(tda_mtl_range a, tda_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const tda_mtl_range *outs, size_t n_outs,
                              const tda_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline uint32_t div_up(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return a > b ? a : b;
    return (a / gcd_u64(a, b)) * b;
}

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & TDA_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & TDA_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

// Shared host/device status structure (64 bytes)
typedef struct TdaSsq {
    float sc;
    float ss;
} TdaSsq;

typedef struct TdaStatHost {
    uint32_t status_flags;
    uint32_t counts[4];
    uint32_t pair_counts[3];
    uint32_t apparent_pairs;
    uint32_t cleared_cols;
    float total;
    float aux;
    TdaSsq ssq;
    float peak;
    float scale;
} TdaStatHost;

_Static_assert(sizeof(TdaSsq) == 8u, "TdaSsq size");
_Static_assert(sizeof(TdaStatHost) == 64u, "TdaStatHost size");

typedef struct TdaH0P {
    uint32_t batch;
    uint32_t n;
    uint32_t dim;
    uint32_t m_edges;
    uint32_t use_rad;
    float max_rad;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t has_tot;
    uint32_t has_edges;
    uint32_t has_sum;
    uint32_t pad0;
} TdaH0P;

typedef struct TdaRipsP {
    uint32_t n;
    uint32_t dim;
    float max_rad;
    uint32_t max_edges;
    uint32_t max_tris;
    uint32_t has_emac;
    uint32_t has_tdiam;
    uint32_t has_tverts;
    uint32_t has_tmac;
    uint32_t has_sum;
    uint32_t pad0, pad1;
} TdaRipsP;

typedef struct TdaPhP {
    uint32_t V, E, F, T;
    uint32_t max_h0, max_h1, max_h2;
    uint32_t has_h0, has_h1, has_h2;
    uint32_t has_sum;
    uint32_t arena_cap;
} TdaPhP;

typedef struct TdaCubP {
    uint32_t nx, ny, nz;
    uint32_t max_h0, max_h1, max_h2;
    uint32_t has_h0, has_h1, has_h2;
    float min_pers;
    uint32_t has_sum;
    uint32_t max_crit_cap;
} TdaCubP;

typedef struct TdaVecP {
    uint32_t batch, max_bars;
    uint32_t b_start, b_count;
    uint32_t pi_h, pi_w;
    float pi_b_min, pi_b_max;
    float pi_p_min, pi_p_max;
    float pi_sigma, pi_wscale;
    uint32_t pi_wkind;
    uint32_t pl_layers, grid_n;
    float grid_min, grid_max;
    uint32_t has_bc, has_pi, has_pl, has_bt, has_sum;
    uint32_t pad0, pad1;
} TdaVecP;

typedef struct TdaDistP {
    uint32_t batch, max_bars;
    uint32_t metric;
    uint32_t p_start, p_count;
    uint32_t has_bc, write_matrix, has_sum;
} TdaDistP;

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 1:
// Common Utilities, 3-Level Scan, 8-Bit Radix Sort, H0 Persistence, Rips Build
// ---------------------------------------------------------------------------

static NSString *tda_metal_source_part1(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint TDA_ST_NONFINITE = 1u;\n"
        "constant uint TDA_ST_RANGE = 2u;\n"
        "constant uint TDA_ST_ARENA_OVF = 4u;\n"
        "constant uint TDA_NONE = 0xFFFFFFFFu;\n"
        "\n"
        "struct TdaSsq { float sc; float ss; };\n"
        "struct TdaStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint counts[4];\n"
        "    atomic_uint pair_counts[3];\n"
        "    atomic_uint apparent_pairs;\n"
        "    atomic_uint cleared_cols;\n"
        "    float total;\n"
        "    float aux;\n"
        "    TdaSsq ssq;\n"
        "    float peak;\n"
        "    float scale;\n"
        "};\n"
        "\n"
        "static inline TdaSsq ssq_add(TdaSsq a, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return a;\n"
        "    if (!isfinite(ax)) return {ax, 1.0f};\n"
        "    if (!isfinite(a.sc)) return a;\n"
        "    if (a.sc == 0.0f) return {ax, 1.0f};\n"
        "    if (ax <= a.sc) { float r = ax / a.sc; return {a.sc, fma(r, r, a.ss)}; }\n"
        "    float r = a.sc / ax;\n"
        "    return {ax, fma(a.ss, r * r, 1.0f)};\n"
        "}\n"
        "static inline TdaSsq ssq_merge(TdaSsq a, TdaSsq b) {\n"
        "    if (b.sc == 0.0f) return a;\n"
        "    if (a.sc == 0.0f) return b;\n"
        "    if (!isfinite(a.sc)) return a;\n"
        "    if (!isfinite(b.sc)) return b;\n"
        "    if (a.sc >= b.sc) { float r = b.sc / a.sc; return {a.sc, fma(b.ss, r * r, a.ss)}; }\n"
        "    float r = a.sc / b.sc;\n"
        "    return {b.sc, fma(a.ss, r * r, b.ss)};\n"
        "}\n"
        "\n"
        "static inline uint f32_to_ord(float x) {\n"
        "    return (x == 0.0f) ? 0u : as_type<uint>(x);\n"
        "}\n"
        "\n"
        "static inline void write_summary(device uint *sum_out, uint fl,\n"
        "                                 float total, float aux, float peak,\n"
        "                                 uint c0, uint c1, uint c2, uint c3,\n"
        "                                 uint p0, uint p1, uint p2) {\n"
        "    float scode = ((fl & TDA_ST_NONFINITE) != 0u) ? 1.0f :\n"
        "                  (((fl & TDA_ST_RANGE) != 0u) ? 2.0f :\n"
        "                  (((fl & TDA_ST_ARENA_OVF) != 0u) ? 3.0f : 0.0f));\n"
        "    sum_out[0] = as_type<uint>(total);\n"
        "    sum_out[1] = as_type<uint>(aux);\n"
        "    sum_out[2] = as_type<uint>(peak);\n"
        "    sum_out[3] = as_type<uint>(scode);\n"
        "    sum_out[4] = c0; sum_out[5] = c1; sum_out[6] = c2; sum_out[7] = c3;\n"
        "    sum_out[8] = p0; sum_out[9] = p1; sum_out[10] = p2;\n"
        "    sum_out[11] = fl;\n"
        "}\n"
        "\n"
        "kernel void tda_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                         constant uint &n [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    uint base = gid * 4u;\n"
        "    for (uint k = 0u; k < 4u && base + k < n; k++) dst[base + k] = 0u;\n"
        "}\n"
        "\n"
        "kernel void tda_fill_u32(device uint *dst [[buffer(0)]],\n"
        "                         constant uint2 &nv [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    uint base = gid * 4u;\n"
        "    for (uint k = 0u; k < 4u && base + k < nv.x; k++) dst[base + k] = nv.y;\n"
        "}\n"
        "\n"
        "// Exclusive prefix scan (512 elems per 256-thread TG)\n"
        "kernel void tda_scan_blocks(device const uint *in_a [[buffer(0)]],\n"
        "                            device uint *out_a [[buffer(1)]],\n"
        "                            device uint *blk_sum [[buffer(2)]],\n"
        "                            constant uint &n [[buffer(3)]],\n"
        "                            uint lid [[thread_position_in_threadgroup]],\n"
        "                            uint bid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint sm[512];\n"
        "    uint base = bid * 512u;\n"
        "    uint i0 = base + lid, i1 = base + lid + 256u;\n"
        "    sm[lid] = i0 < n ? in_a[i0] : 0u;\n"
        "    sm[lid + 256u] = i1 < n ? in_a[i1] : 0u;\n"
        "    uint off = 1u;\n"
        "    for (uint d = 256u; d > 0u; d >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < d) {\n"
        "            uint ai = off * (2u * lid + 1u) - 1u;\n"
        "            uint bi = off * (2u * lid + 2u) - 1u;\n"
        "            sm[bi] += sm[ai];\n"
        "        }\n"
        "        off <<= 1u;\n"
        "    }\n"
        "    if (lid == 0u) { blk_sum[bid] = sm[511]; sm[511] = 0u; }\n"
        "    for (uint d = 1u; d < 512u; d <<= 1u) {\n"
        "        off >>= 1u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < d) {\n"
        "            uint ai = off * (2u * lid + 1u) - 1u;\n"
        "            uint bi = off * (2u * lid + 2u) - 1u;\n"
        "            uint t = sm[ai]; sm[ai] = sm[bi]; sm[bi] += t;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (i0 < n) out_a[i0] = sm[lid];\n"
        "    if (i1 < n) out_a[i1] = sm[lid + 256u];\n"
        "}\n"
        "\n"
        "kernel void tda_scan_add(device uint *out_a [[buffer(0)]],\n"
        "                         device const uint *blk_off [[buffer(1)]],\n"
        "                         constant uint &n [[buffer(2)]],\n"
        "                         uint lid [[thread_position_in_threadgroup]],\n"
        "                         uint bid [[threadgroup_position_in_grid]]) {\n"
        "    uint add = blk_off[bid];\n"
        "    uint base = bid * 512u;\n"
        "    uint i0 = base + lid, i1 = base + lid + 256u;\n"
        "    if (i0 < n) out_a[i0] += add;\n"
        "    if (i1 < n) out_a[i1] += add;\n"
        "}\n"
        "\n"
        "// 8-bit GPU LSB Radix Sort (keys: uint2 or uint3, payload: uint index)\n"
        "struct RadixP { uint n; uint n_blks; uint word_idx; uint bit_shift; };\n"
        "\n"
        "static inline uint radix_digit(device const uint *keys, uint idx,\n"
        "                               uint stride, uint word_idx, uint shift) {\n"
        "    return (keys[idx * stride + word_idx] >> shift) & 255u;\n"
        "}\n"
        "\n"
        "kernel void tda_radix_hist(\n"
        "    device const uint *keys [[buffer(0)]],\n"
        "    device const uint *idx_in [[buffer(1)]],\n"
        "    device uint *hist [[buffer(2)]],\n"
        "    device const TdaStat *stat [[buffer(3)]],\n"
        "    constant RadixP &R [[buffer(4)]],\n"
        "    constant uint &kstride [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint n = atomic_load_explicit(&stat->counts[R.n], memory_order_relaxed);\n"
        "    threadgroup atomic_uint h[256];\n"
        "    atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint chunk = (n + R.n_blks - 1u) / R.n_blks;\n"
        "    uint s0 = bid * chunk;\n"
        "    uint s1 = min(s0 + chunk, n);\n"
        "    for (uint i = s0 + lid; i < s1; i += 256u) {\n"
        "        uint id = idx_in[i];\n"
        "        uint d = radix_digit(keys, id, kstride, R.word_idx, R.bit_shift);\n"
        "        atomic_fetch_add_explicit(&h[d], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Column-major layout [digit * n_blks + bid] so prefix scan gives exact scatter offsets!\n"
        "    hist[lid * R.n_blks + bid] = atomic_load_explicit(&h[lid], memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void tda_radix_scatter(\n"
        "    device const uint *keys [[buffer(0)]],\n"
        "    device const uint *idx_in [[buffer(1)]],\n"
        "    device uint *idx_out [[buffer(2)]],\n"
        "    device const uint *hist_off [[buffer(3)]],\n"
        "    device const TdaStat *stat [[buffer(4)]],\n"
        "    constant RadixP &R [[buffer(5)]],\n"
        "    constant uint &kstride [[buffer(6)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint n = atomic_load_explicit(&stat->counts[R.n], memory_order_relaxed);\n"
        "    threadgroup uint base_off[256];\n"
        "    threadgroup uint local_cnt[256];\n"
        "    base_off[lid] = hist_off[lid * R.n_blks + bid];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint chunk = (n + R.n_blks - 1u) / R.n_blks;\n"
        "    uint s0 = bid * chunk;\n"
        "    uint s1 = min(s0 + chunk, n);\n"
        "    // Stable scatter in chunks of 256 elements (preserving relative order within block)\n"
        "    threadgroup uint sh_id[256];\n"
        "    threadgroup ushort sh_dig[256];\n"
        "    for (uint pos = s0; pos < s1; pos += 256u) {\n"
        "        uint cnt = min(256u, s1 - pos);\n"
        "        uint my_id = lid < cnt ? idx_in[pos + lid] : 0u;\n"
        "        uint my_d = lid < cnt ? radix_digit(keys, my_id, kstride, R.word_idx, R.bit_shift) : 256u;\n"
        "        sh_id[lid] = my_id;\n"
        "        sh_dig[lid] = ushort(my_d);\n"
        "        local_cnt[lid] = 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Exact rank within this 256-item sub-chunk (each thread counts its digit)\n"
        "        uint d_tot = 0u;\n"
        "        for (uint k = 0u; k < cnt; k++) {\n"
        "            if (uint(sh_dig[k]) == lid) {\n"
        "                idx_out[base_off[lid] + d_tot] = sh_id[k];\n"
        "                d_tot++;\n"
        "            }\n"
        "        }\n"
        "        base_off[lid] += d_tot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 1. Batched Exact H0 Persistence ----------------\n"
        "struct TdaH0P {\n"
        "    uint batch, n, dim, m_edges, use_rad;\n"
        "    float max_rad;\n"
        "    uint b_start, b_count, has_tot, has_edges, has_sum, pad0;\n"
        "};\n"
        "\n"
        "static inline float dev_dist_nd(device const float *a, device const float *b,\n"
        "                                uint dim, float scale) {\n"
        "    float s = 0.0f;\n"
        "    if (scale == 0.0f) {\n"
        "        for (uint d = 0u; d < dim; d++) {\n"
        "            float df = a[d] - b[d];\n"
        "            s = fma(df, df, s);\n"
        "        }\n"
        "        return sqrt(s);\n"
        "    }\n"
        "    for (uint d = 0u; d < dim; d++) {\n"
        "        float df = (a[d] / scale) - (b[d] / scale);\n"
        "        s = fma(df, df, s);\n"
        "    }\n"
        "    return scale * sqrt(s);\n"
        "}\n"
        "\n"
        "static inline float dev_dist_nd_tg(threadgroup const float *a, device const float *b,\n"
        "                                   uint dim, float scale) {\n"
        "    float s = 0.0f;\n"
        "    if (scale == 0.0f) {\n"
        "        for (uint d = 0u; d < dim; d++) {\n"
        "            float df = a[d] - b[d];\n"
        "            s = fma(df, df, s);\n"
        "        }\n"
        "        return sqrt(s);\n"
        "    }\n"
        "    for (uint d = 0u; d < dim; d++) {\n"
        "        float df = (a[d] / scale) - (b[d] / scale);\n"
        "        s = fma(df, df, s);\n"
        "    }\n"
        "    return scale * sqrt(s);\n"
        "}\n"
        "\n"
        "static inline bool h0_edge_lt(float wa, uint ua, uint va,\n"
        "                              float wb, uint ub, uint vb) {\n"
        "    if (wa != wb) return wa < wb;\n"
        "    if (ua != ub) return ua < ub;\n"
        "    return va < vb;\n"
        "}\n"
        "\n"
        "// Fast register-cached Prim for N <= 512 (1 TG per cloud: 128T for N<=256, 256T for N<=512)\n"
        "// Each thread owns <= 2 vertices; for D <= 16 & normal scale, ZERO DRAM loads inside Prim loop!\n"
        "kernel void tda_h0_prim_sg32(\n"
        "    device const float *points [[buffer(0)]],\n"
        "    device float *death_out [[buffer(1)]],\n"
        "    device uint *beta0_out [[buffer(2)]],\n"
        "    device float *tot_out [[buffer(3)]],\n"
        "    device uint2 *edges_out [[buffer(4)]],\n"
        "    device TdaStat *stat [[buffer(5)]],\n"
        "    constant TdaH0P &P [[buffer(6)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_lid [[thread_index_in_simdgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (bid >= P.b_count) return;\n"
        "    uint b = P.b_start + bid;\n"
        "    uint n = P.n, dim = P.dim;\n"
        "    uint n_sg = tg_sz >> 5;\n"
        "    device const float *pts = points + ulong(b) * ulong(n) * ulong(dim);\n"
        "\n"
        "    threadgroup float sm_cur[64];\n"
        "    threadgroup float rw[8];\n"
        "    threadgroup uint ru[8], rv[8], rid[8], runv[8];\n"
        "    threadgroup float sd[512];\n"
        "    threadgroup uint se[512];\n"
        "    threadgroup uint sh_meta[3]; // [0]=added, [1]=k_emit, [2]=beta0\n"
        "\n"
        "    // Validate all coordinates & find max_abs\n"
        "    float lmax = 0.0f;\n"
        "    uint lfl = 0u;\n"
        "    uint tot_f = n * dim;\n"
        "    for (uint i = lid; i < tot_f; i += tg_sz) {\n"
        "        float v = pts[i];\n"
        "        if (!isfinite(v)) lfl |= TDA_ST_NONFINITE;\n"
        "        else lmax = max(lmax, fabs(v));\n"
        "    }\n"
        "    lfl = simd_or(lfl);\n"
        "    lmax = simd_max(lmax);\n"
        "    if (sg_lid == 0u) { ru[sg_id] = lfl; rw[sg_id] = lmax; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        uint af = 0u; float am = 0.0f;\n"
        "        for (uint s = 0u; s < n_sg; s++) { af |= ru[s]; am = max(am, rw[s]); }\n"
        "        ru[0] = af; rw[0] = am;\n"
        "        sh_meta[1] = 0u; sh_meta[2] = 1u;\n"
        "    }\n"
        "    for (uint d = lid; d < dim; d += tg_sz) sm_cur[d] = pts[d];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (ru[0] != 0u) {\n"
        "        if (lid == 0u) atomic_fetch_or_explicit(&stat->status_flags, ru[0], memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    float sc = (rw[0] > 1e12f || (rw[0] > 0.0f && rw[0] < 1e-12f)) ? rw[0] : 0.0f;\n"
        "\n"
        "    // Each thread owns v0 = lid and v1 = lid + tg_sz (covers up to N = 512!)\n"
        "    uint v0 = lid, v1 = lid + tg_sz;\n"
        "    float md0 = -1.0f, md1 = -1.0f;\n"
        "    uint ms0 = 0u, ms1 = 0u;\n"
        "    uint lrg = 0u;\n"
        "    bool reg_fast = (dim <= 16u && sc == 0.0f);\n"
        "    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);\n"
        "    float4 b0(0.0f), b1(0.0f), b2(0.0f), b3(0.0f);\n"
        "    if (reg_fast) {\n"
        "        if (lid >= dim && lid < 16u) sm_cur[lid] = 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float4 c0(sm_cur[0], sm_cur[1], sm_cur[2], sm_cur[3]);\n"
        "        float4 c1(sm_cur[4], sm_cur[5], sm_cur[6], sm_cur[7]);\n"
        "        float4 c2(sm_cur[8], sm_cur[9], sm_cur[10], sm_cur[11]);\n"
        "        float4 c3(sm_cur[12], sm_cur[13], sm_cur[14], sm_cur[15]);\n"
        "        if (v0 < n) {\n"
        "            device const float *pv = pts + ulong(v0) * ulong(dim);\n"
        "            a0 = float4(0u < dim ? pv[0] : 0.0f, 1u < dim ? pv[1] : 0.0f, 2u < dim ? pv[2] : 0.0f, 3u < dim ? pv[3] : 0.0f);\n"
        "            a1 = float4(4u < dim ? pv[4] : 0.0f, 5u < dim ? pv[5] : 0.0f, 6u < dim ? pv[6] : 0.0f, 7u < dim ? pv[7] : 0.0f);\n"
        "            a2 = float4(8u < dim ? pv[8] : 0.0f, 9u < dim ? pv[9] : 0.0f, 10u < dim ? pv[10] : 0.0f, 11u < dim ? pv[11] : 0.0f);\n"
        "            a3 = float4(12u < dim ? pv[12] : 0.0f, 13u < dim ? pv[13] : 0.0f, 14u < dim ? pv[14] : 0.0f, 15u < dim ? pv[15] : 0.0f);\n"
        "            if (v0 > 0u) {\n"
        "                float4 d0 = c0 - a0, d1 = c1 - a1, d2 = c2 - a2, d3 = c3 - a3;\n"
        "                float s = dot(d0, d0) + dot(d1, d1) + dot(d2, d2) + dot(d3, d3);\n"
        "                md0 = sqrt(s); if (!isfinite(md0)) lrg |= TDA_ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "        if (v1 < n) {\n"
        "            device const float *pv = pts + ulong(v1) * ulong(dim);\n"
        "            b0 = float4(0u < dim ? pv[0] : 0.0f, 1u < dim ? pv[1] : 0.0f, 2u < dim ? pv[2] : 0.0f, 3u < dim ? pv[3] : 0.0f);\n"
        "            b1 = float4(4u < dim ? pv[4] : 0.0f, 5u < dim ? pv[5] : 0.0f, 6u < dim ? pv[6] : 0.0f, 7u < dim ? pv[7] : 0.0f);\n"
        "            b2 = float4(8u < dim ? pv[8] : 0.0f, 9u < dim ? pv[9] : 0.0f, 10u < dim ? pv[10] : 0.0f, 11u < dim ? pv[11] : 0.0f);\n"
        "            b3 = float4(12u < dim ? pv[12] : 0.0f, 13u < dim ? pv[13] : 0.0f, 14u < dim ? pv[14] : 0.0f, 15u < dim ? pv[15] : 0.0f);\n"
        "            float4 d0 = c0 - b0, d1 = c1 - b1, d2 = c2 - b2, d3 = c3 - b3;\n"
        "            float s = dot(d0, d0) + dot(d1, d1) + dot(d2, d2) + dot(d3, d3);\n"
        "            md1 = sqrt(s); if (!isfinite(md1)) lrg |= TDA_ST_RANGE;\n"
        "        }\n"
        "    } else {\n"
        "        if (v0 > 0u && v0 < n) {\n"
        "            md0 = dev_dist_nd_tg(sm_cur, pts + ulong(v0) * ulong(dim), dim, sc);\n"
        "            if (!isfinite(md0)) lrg |= TDA_ST_RANGE;\n"
        "        }\n"
        "        if (v1 < n) {\n"
        "            md1 = dev_dist_nd_tg(sm_cur, pts + ulong(v1) * ulong(dim), dim, sc);\n"
        "            if (!isfinite(md1)) lrg |= TDA_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    for (uint step = 1u; step < n; step++) {\n"
        "        float bw = INFINITY;\n"
        "        uint bu = TDA_NONE, bv = TDA_NONE, bvert = TDA_NONE, funv = TDA_NONE;\n"
        "        if (md0 >= 0.0f) {\n"
        "            funv = v0;\n"
        "            bw = md0; bu = min(ms0, v0); bv = max(ms0, v0); bvert = v0;\n"
        "        }\n"
        "        if (md1 >= 0.0f) {\n"
        "            if (funv == TDA_NONE) funv = v1;\n"
        "            uint lo = min(ms1, v1), hi = max(ms1, v1);\n"
        "            if (bvert == TDA_NONE || h0_edge_lt(md1, lo, hi, bw, bu, bv)) {\n"
        "                bw = md1; bu = lo; bv = hi; bvert = v1;\n"
        "            }\n"
        "        }\n"
        "        float smin = simd_min(bw);\n"
        "        uint mu = simd_min((bw == smin && bvert != TDA_NONE) ? bu : TDA_NONE);\n"
        "        uint mv = simd_min((bw == smin && bu == mu && bvert != TDA_NONE) ? bv : TDA_NONE);\n"
        "        uint wv = simd_min((bw == smin && bu == mu && bv == mv) ? bvert : TDA_NONE);\n"
        "        uint su = simd_min(funv);\n"
        "        if (sg_lid == 0u) {\n"
        "            rw[sg_id] = smin; ru[sg_id] = mu; rv[sg_id] = mv; rid[sg_id] = wv; runv[sg_id] = su;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            float gw = INFINITY; uint gu = TDA_NONE, gv = TDA_NONE, gvert = TDA_NONE, gunv = TDA_NONE;\n"
        "            for (uint s = 0u; s < n_sg; s++) {\n"
        "                gunv = min(gunv, runv[s]);\n"
        "                if (rid[s] != TDA_NONE && (gvert == TDA_NONE || h0_edge_lt(rw[s], ru[s], rv[s], gw, gu, gv))) {\n"
        "                    gw = rw[s]; gu = ru[s]; gv = rv[s]; gvert = rid[s];\n"
        "                }\n"
        "            }\n"
        "            uint added = gvert;\n"
        "            if (added != TDA_NONE) {\n"
        "                if (P.use_rad != 0u && gw > P.max_rad) {\n"
        "                    sh_meta[2]++;\n"
        "                    added = gunv;\n"
        "                } else {\n"
        "                    uint ke = sh_meta[1]++;\n"
        "                    sd[ke] = gw;\n"
        "                    se[ke] = (gu << 16) | gv;\n"
        "                }\n"
        "                device const float *pa = pts + ulong(added) * ulong(dim);\n"
        "                for (uint d = 0u; d < dim; d++) sm_cur[d] = pa[d];\n"
        "            }\n"
        "            sh_meta[0] = added;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint added = sh_meta[0];\n"
        "        if (added == TDA_NONE) break;\n"
        "        if (v0 == added) md0 = -1.0f;\n"
        "        if (v1 == added) md1 = -1.0f;\n"
        "        if (reg_fast) {\n"
        "            float4 c0(sm_cur[0], sm_cur[1], sm_cur[2], sm_cur[3]);\n"
        "            float4 c1(sm_cur[4], sm_cur[5], sm_cur[6], sm_cur[7]);\n"
        "            float4 c2(sm_cur[8], sm_cur[9], sm_cur[10], sm_cur[11]);\n"
        "            float4 c3(sm_cur[12], sm_cur[13], sm_cur[14], sm_cur[15]);\n"
        "            if (md0 >= 0.0f) {\n"
        "                float4 d0 = c0 - a0, d1 = c1 - a1, d2 = c2 - a2, d3 = c3 - a3;\n"
        "                float dist = sqrt(dot(d0, d0) + dot(d1, d1) + dot(d2, d2) + dot(d3, d3));\n"
        "                if (!isfinite(dist)) lrg |= TDA_ST_RANGE;\n"
        "                if (dist < md0 || (dist == md0 && added < ms0)) { md0 = dist; ms0 = added; }\n"
        "            }\n"
        "            if (md1 >= 0.0f) {\n"
        "                float4 d0 = c0 - b0, d1 = c1 - b1, d2 = c2 - b2, d3 = c3 - b3;\n"
        "                float dist = sqrt(dot(d0, d0) + dot(d1, d1) + dot(d2, d2) + dot(d3, d3));\n"
        "                if (!isfinite(dist)) lrg |= TDA_ST_RANGE;\n"
        "                if (dist < md1 || (dist == md1 && added < ms1)) { md1 = dist; ms1 = added; }\n"
        "            }\n"
        "        } else {\n"
        "            if (md0 >= 0.0f) {\n"
        "                float dist = dev_dist_nd_tg(sm_cur, pts + ulong(v0) * ulong(dim), dim, sc);\n"
        "                if (!isfinite(dist)) lrg |= TDA_ST_RANGE;\n"
        "                if (dist < md0 || (dist == md0 && added < ms0)) { md0 = dist; ms0 = added; }\n"
        "            }\n"
        "            if (md1 >= 0.0f) {\n"
        "                float dist = dev_dist_nd_tg(sm_cur, pts + ulong(v1) * ulong(dim), dim, sc);\n"
        "                if (!isfinite(dist)) lrg |= TDA_ST_RANGE;\n"
        "                if (dist < md1 || (dist == md1 && added < ms1)) { md1 = dist; ms1 = added; }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    lrg = simd_or(lrg);\n"
        "    if (sg_lid == 0u) ru[sg_id] = lrg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        uint ar = 0u; for (uint s = 0u; s < n_sg; s++) ar |= ru[s];\n"
        "        ru[0] = ar;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (ru[0] != 0u) {\n"
        "        if (lid == 0u) atomic_fetch_or_explicit(&stat->status_flags, ru[0], memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    uint k_emit = sh_meta[1], beta0 = sh_meta[2];\n"
        "    uint p2 = 1u; while (p2 < k_emit) p2 <<= 1u;\n"
        "    if (p2 > 512u) p2 = 512u;\n"
        "    for (uint i = k_emit + lid; i < p2; i += tg_sz) { sd[i] = INFINITY; se[i] = TDA_NONE; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = 2u; k <= p2; k <<= 1u) {\n"
        "        for (uint j = k >> 1u; j > 0u; j >>= 1u) {\n"
        "            for (uint i = lid; i < p2; i += tg_sz) {\n"
        "                uint ixj = i ^ j;\n"
        "                if (ixj > i) {\n"
        "                    float wi = sd[i], wj = sd[ixj];\n"
        "                    uint ei = se[i], ej = se[ixj];\n"
        "                    bool asc = ((i & k) == 0u);\n"
        "                    bool gt = (wi != wj) ? (wi > wj) : (ei > ej);\n"
        "                    if (asc ? gt : !gt) { sd[i] = wj; sd[ixj] = wi; se[i] = ej; se[ixj] = ei; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    device float *d_out = death_out + ulong(b) * ulong(n - 1u);\n"
        "    device uint2 *e_out = edges_out + ulong(b) * ulong(n - 1u);\n"
        "    float ltot = 0.0f;\n"
        "    for (uint i = lid; i < n - 1u; i += tg_sz) {\n"
        "        float w = i < k_emit ? sd[i] : 0.0f;\n"
        "        d_out[i] = w;\n"
        "        ltot += w;\n"
        "        if (P.has_edges != 0u) {\n"
        "            uint ep = i < k_emit ? se[i] : 0u;\n"
        "            e_out[i] = uint2(ep >> 16, ep & 0xFFFFu);\n"
        "        }\n"
        "    }\n"
        "    ltot = simd_sum(ltot);\n"
        "    if (sg_lid == 0u) rw[sg_id] = ltot;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float at = 0.0f; for (uint s = 0u; s < n_sg; s++) at += rw[s];\n"
        "        beta0_out[b] = beta0;\n"
        "        if (P.has_tot != 0u) {\n"
        "            if (!isfinite(at)) atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_RANGE, memory_order_relaxed);\n"
        "            tot_out[b] = at;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General 256-thread TG Prim for N > 512 (arbitrary N using device scratch)\n"
        "kernel void tda_h0_prim_tg256(\n"
        "    device const float *points [[buffer(0)]],\n"
        "    device float *death_out [[buffer(1)]],\n"
        "    device uint *beta0_out [[buffer(2)]],\n"
        "    device float *tot_out [[buffer(3)]],\n"
        "    device uint2 *edges_out [[buffer(4)]],\n"
        "    device float *scr_d [[buffer(5)]],\n"
        "    device uint *scr_s [[buffer(6)]],\n"
        "    device TdaStat *stat [[buffer(7)]],\n"
        "    constant TdaH0P &P [[buffer(8)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (bid >= P.b_count) return;\n"
        "    uint b = P.b_start + bid;\n"
        "    uint n = P.n, dim = P.dim;\n"
        "    device const float *pts = points + ulong(b) * ulong(n) * ulong(dim);\n"
        "    device float *md = scr_d + ulong(bid) * ulong(n);\n"
        "    device uint *ms = scr_s + ulong(bid) * ulong(n);\n"
        "    threadgroup float sm_cur[64];\n"
        "    threadgroup float r_w[256];\n"
        "    threadgroup uint r_u[256], r_v[256], r_id[256], r_unv[256];\n"
        "    threadgroup uint sh_fl;\n"
        "    if (lid == 0u) sh_fl = 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float lmax = 0.0f;\n"
        "    uint lfl = 0u;\n"
        "    for (uint i = lid; i < n * dim; i += 256u) {\n"
        "        float v = pts[i];\n"
        "        if (!isfinite(v)) lfl |= TDA_ST_NONFINITE;\n"
        "        else lmax = max(lmax, fabs(v));\n"
        "    }\n"
        "    r_w[lid] = lmax; r_u[lid] = lfl;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) { r_w[lid] = max(r_w[lid], r_w[lid + s]); r_u[lid] |= r_u[lid + s]; }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (r_u[0] != 0u) {\n"
        "        if (lid == 0u) atomic_fetch_or_explicit(&stat->status_flags, r_u[0], memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    float sc = (r_w[0] > 1e12f || (r_w[0] > 0.0f && r_w[0] < 1e-12f)) ? r_w[0] : 0.0f;\n"
        "    for (uint d = lid; d < dim; d += 256u) sm_cur[d] = pts[d];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint lrg = 0u;\n"
        "    for (uint v = lid; v < n; v += 256u) {\n"
        "        if (v == 0u) { md[0] = -1.0f; ms[0] = 0u; }\n"
        "        else {\n"
        "            float dist = dev_dist_nd_tg(sm_cur, pts + ulong(v) * ulong(dim), dim, sc);\n"
        "            if (!isfinite(dist)) lrg |= TDA_ST_RANGE;\n"
        "            md[v] = dist; ms[v] = 0u;\n"
        "        }\n"
        "    }\n"
        "    r_u[lid] = lrg;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) r_u[lid] |= r_u[lid + s];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (r_u[0] != 0u) {\n"
        "        if (lid == 0u) atomic_fetch_or_explicit(&stat->status_flags, r_u[0], memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    device float *d_out = death_out + ulong(b) * ulong(n - 1u);\n"
        "    device uint2 *e_out = edges_out + ulong(b) * ulong(n - 1u);\n"
        "    uint beta0 = 1u, k_emit = 0u;\n"
        "    for (uint step = 1u; step < n; step++) {\n"
        "        float bw = INFINITY;\n"
        "        uint bu = TDA_NONE, bv = TDA_NONE, bvert = TDA_NONE, funv = TDA_NONE;\n"
        "        for (uint v = lid; v < n; v += 256u) {\n"
        "            float w = md[v];\n"
        "            if (w < 0.0f) continue;\n"
        "            if (funv == TDA_NONE) funv = v;\n"
        "            uint s = ms[v]; uint lo = min(s, v), hi = max(s, v);\n"
        "            if (bvert == TDA_NONE || h0_edge_lt(w, lo, hi, bw, bu, bv)) {\n"
        "                bw = w; bu = lo; bv = hi; bvert = v;\n"
        "            }\n"
        "        }\n"
        "        r_w[lid] = bw; r_u[lid] = bu; r_v[lid] = bv; r_id[lid] = bvert; r_unv[lid] = funv;\n"
        "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid < s) {\n"
        "                r_unv[lid] = min(r_unv[lid], r_unv[lid + s]);\n"
        "                if (r_id[lid + s] != TDA_NONE &&\n"
        "                    (r_id[lid] == TDA_NONE || h0_edge_lt(r_w[lid + s], r_u[lid + s], r_v[lid + s],\n"
        "                                                         r_w[lid], r_u[lid], r_v[lid]))) {\n"
        "                    r_w[lid] = r_w[lid + s]; r_u[lid] = r_u[lid + s];\n"
        "                    r_v[lid] = r_v[lid + s]; r_id[lid] = r_id[lid + s];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint added = r_id[0];\n"
        "        if (added == TDA_NONE) break;\n"
        "        if (P.use_rad != 0u && r_w[0] > P.max_rad) {\n"
        "            beta0++; added = r_unv[0];\n"
        "        } else {\n"
        "            if (lid == 0u) {\n"
        "                d_out[k_emit] = r_w[0];\n"
        "                if (P.has_edges != 0u) e_out[k_emit] = uint2(r_u[0], r_v[0]);\n"
        "            }\n"
        "            k_emit++;\n"
        "        }\n"
        "        if (lid == 0u) md[added] = -1.0f;\n"
        "        device const float *pa = pts + ulong(added) * ulong(dim);\n"
        "        for (uint d = lid; d < dim; d += 256u) sm_cur[d] = pa[d];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint v = lid; v < n; v += 256u) {\n"
        "            float cur = md[v];\n"
        "            if (cur < 0.0f) continue;\n"
        "            float dist = dev_dist_nd_tg(sm_cur, pts + ulong(v) * ulong(dim), dim, sc);\n"
        "            if (!isfinite(dist)) lrg |= TDA_ST_RANGE;\n"
        "            if (dist < cur || (dist == cur && added < ms[v])) { md[v] = dist; ms[v] = added; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    r_u[lid] = lrg;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) r_u[lid] |= r_u[lid + s];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (r_u[0] != 0u) {\n"
        "        if (lid == 0u) atomic_fetch_or_explicit(&stat->status_flags, r_u[0], memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    // Exact parallel Batcher odd-even mergesort of k_emit deaths in d_out/e_out\n"
        "    for (uint i = k_emit + lid; i < n - 1u; i += 256u) {\n"
        "        d_out[i] = 0.0f;\n"
        "        if (P.has_edges != 0u) e_out[i] = uint2(0u, 0u);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    for (uint p = 1u; p < k_emit; p <<= 1u) {\n"
        "        uint mask = ~(2u * p - 1u);\n"
        "        for (uint k = p; k >= 1u; k >>= 1u) {\n"
        "            uint off = (k == p) ? 0u : k;\n"
        "            for (uint i = off + lid; i + k < k_emit; i += 256u) {\n"
        "                if ((((i - off) & k) == 0u) && ((i & mask) == ((i + k) & mask))) {\n"
        "                    uint j = i + k;\n"
        "                    float wi = d_out[i], wj = d_out[j];\n"
        "                    bool gt = (wi != wj) ? (wi > wj) : false;\n"
        "                    if (wi == wj && P.has_edges != 0u) {\n"
        "                        uint2 ei = e_out[i], ej = e_out[j];\n"
        "                        gt = (ei.x != ej.x) ? (ei.x > ej.x) : (ei.y > ej.y);\n"
        "                    }\n"
        "                    if (gt) {\n"
        "                        d_out[i] = wj; d_out[j] = wi;\n"
        "                        if (P.has_edges != 0u) {\n"
        "                            uint2 tmp = e_out[i]; e_out[i] = e_out[j]; e_out[j] = tmp;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "    float ltot = 0.0f;\n"
        "    for (uint i = lid; i < k_emit; i += 256u) ltot += d_out[i];\n"
        "    r_w[lid] = ltot;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) r_w[lid] += r_w[lid + s];\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        beta0_out[b] = beta0;\n"
        "        if (P.has_tot != 0u) {\n"
        "            if (!isfinite(r_w[0])) atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_RANGE, memory_order_relaxed);\n"
        "            tot_out[b] = r_w[0];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Parallel Boruvka for explicit sparse weighted edge lists (BM_TDA_H0_EDGES)\n"
        "kernel void tda_h0_boruvka_tg256(\n"
        "    device const uint2 *euv [[buffer(0)]],\n"
        "    device const float *ew [[buffer(1)]],\n"
        "    device float *death_out [[buffer(2)]],\n"
        "    device uint *beta0_out [[buffer(3)]],\n"
        "    device float *tot_out [[buffer(4)]],\n"
        "    device uint2 *edges_out [[buffer(5)]],\n"
        "    device atomic_uint *scr_u [[buffer(6)]],\n"
        "    device TdaStat *stat [[buffer(7)]],\n"
        "    constant TdaH0P &P [[buffer(8)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (bid >= P.b_count) return;\n"
        "    uint b = P.b_start + bid;\n"
        "    uint n = P.n, m = P.m_edges;\n"
        "    device const uint2 *uv = euv + ulong(b) * ulong(m);\n"
        "    device const float *w_in = ew + ulong(b) * ulong(m);\n"
        "    // Per-graph scratch layout: 5*n uints (par, best_w, best_u, best_v, best_other)\n"
        "    device atomic_uint *base = scr_u + ulong(bid) * ulong(5u * n);\n"
        "    device atomic_uint *par = base;\n"
        "    device atomic_uint *bw = base + n;\n"
        "    device atomic_uint *bu = base + 2u * n;\n"
        "    device atomic_uint *bv = base + 3u * n;\n"
        "    device atomic_uint *bo = base + 4u * n;\n"
        "\n"
        "    threadgroup uint sh_fl[256];\n"
        "    threadgroup atomic_uint sh_k;\n"
        "    threadgroup uint sh_any;\n"
        "    uint lfl = 0u;\n"
        "    for (uint e = lid; e < m; e += 256u) {\n"
        "        float w = w_in[e]; uint2 p = uv[e];\n"
        "        if (!isfinite(w)) lfl |= TDA_ST_NONFINITE;\n"
        "        else if (w < 0.0f) lfl |= TDA_ST_RANGE;\n"
        "        if (p.x >= n || p.y >= n) lfl |= TDA_ST_RANGE;\n"
        "    }\n"
        "    sh_fl[lid] = lfl;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) sh_fl[lid] |= sh_fl[lid + s];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sh_fl[0] != 0u) {\n"
        "        if (lid == 0u) atomic_fetch_or_explicit(&stat->status_flags, sh_fl[0], memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    for (uint i = lid; i < n; i += 256u) atomic_store_explicit(&par[i], i, memory_order_relaxed);\n"
        "    if (lid == 0u) atomic_store_explicit(&sh_k, 0u, memory_order_relaxed);\n"
        "    device float *d_out = death_out + ulong(b) * ulong(n - 1u);\n"
        "    device uint2 *e_out = edges_out + ulong(b) * ulong(n - 1u);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint pass = 0u; pass < 32u; pass++) {\n"
        "        for (uint i = lid; i < n; i += 256u) {\n"
        "            atomic_store_explicit(&bw[i], TDA_NONE, memory_order_relaxed);\n"
        "            atomic_store_explicit(&bu[i], TDA_NONE, memory_order_relaxed);\n"
        "            atomic_store_explicit(&bv[i], TDA_NONE, memory_order_relaxed);\n"
        "            atomic_store_explicit(&bo[i], TDA_NONE, memory_order_relaxed);\n"
        "        }\n"
        "        if (lid == 0u) sh_any = 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Pass A: min weight per component\n"
        "        for (uint e = lid; e < m; e += 256u) {\n"
        "            float w = w_in[e];\n"
        "            if (P.use_rad != 0u && w > P.max_rad) continue;\n"
        "            uint2 p = uv[e];\n"
        "            uint ru = atomic_load_explicit(&par[p.x], memory_order_relaxed);\n"
        "            uint rv = atomic_load_explicit(&par[p.y], memory_order_relaxed);\n"
        "            if (ru == rv) continue;\n"
        "            uint wo = f32_to_ord(w);\n"
        "            atomic_fetch_min_explicit(&bw[ru], wo, memory_order_relaxed);\n"
        "            atomic_fetch_min_explicit(&bw[rv], wo, memory_order_relaxed);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        // Pass B1: min u_min among min-weight edges\n"
        "        for (uint e = lid; e < m; e += 256u) {\n"
        "            float w = w_in[e];\n"
        "            if (P.use_rad != 0u && w > P.max_rad) continue;\n"
        "            uint2 p = uv[e];\n"
        "            uint ru = atomic_load_explicit(&par[p.x], memory_order_relaxed);\n"
        "            uint rv = atomic_load_explicit(&par[p.y], memory_order_relaxed);\n"
        "            if (ru == rv) continue;\n"
        "            uint wo = f32_to_ord(w), lo = min(p.x, p.y);\n"
        "            if (wo == atomic_load_explicit(&bw[ru], memory_order_relaxed))\n"
        "                atomic_fetch_min_explicit(&bu[ru], lo, memory_order_relaxed);\n"
        "            if (wo == atomic_load_explicit(&bw[rv], memory_order_relaxed))\n"
        "                atomic_fetch_min_explicit(&bu[rv], lo, memory_order_relaxed);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        // Pass B2: min v_max among (min_w, min_u) edges + record other root\n"
        "        for (uint e = lid; e < m; e += 256u) {\n"
        "            float w = w_in[e];\n"
        "            if (P.use_rad != 0u && w > P.max_rad) continue;\n"
        "            uint2 p = uv[e];\n"
        "            uint ru = atomic_load_explicit(&par[p.x], memory_order_relaxed);\n"
        "            uint rv = atomic_load_explicit(&par[p.y], memory_order_relaxed);\n"
        "            if (ru == rv) continue;\n"
        "            uint wo = f32_to_ord(w), lo = min(p.x, p.y), hi = max(p.x, p.y);\n"
        "            if (wo == atomic_load_explicit(&bw[ru], memory_order_relaxed) &&\n"
        "                lo == atomic_load_explicit(&bu[ru], memory_order_relaxed))\n"
        "                atomic_fetch_min_explicit(&bv[ru], hi, memory_order_relaxed);\n"
        "            if (wo == atomic_load_explicit(&bw[rv], memory_order_relaxed) &&\n"
        "                lo == atomic_load_explicit(&bu[rv], memory_order_relaxed))\n"
        "                atomic_fetch_min_explicit(&bv[rv], hi, memory_order_relaxed);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        for (uint e = lid; e < m; e += 256u) {\n"
        "            float w = w_in[e];\n"
        "            if (P.use_rad != 0u && w > P.max_rad) continue;\n"
        "            uint2 p = uv[e];\n"
        "            uint ru = atomic_load_explicit(&par[p.x], memory_order_relaxed);\n"
        "            uint rv = atomic_load_explicit(&par[p.y], memory_order_relaxed);\n"
        "            if (ru == rv) continue;\n"
        "            uint wo = f32_to_ord(w), lo = min(p.x, p.y), hi = max(p.x, p.y);\n"
        "            if (wo == atomic_load_explicit(&bw[ru], memory_order_relaxed) &&\n"
        "                lo == atomic_load_explicit(&bu[ru], memory_order_relaxed) &&\n"
        "                hi == atomic_load_explicit(&bv[ru], memory_order_relaxed))\n"
        "                atomic_store_explicit(&bo[ru], rv, memory_order_relaxed);\n"
        "            if (wo == atomic_load_explicit(&bw[rv], memory_order_relaxed) &&\n"
        "                lo == atomic_load_explicit(&bu[rv], memory_order_relaxed) &&\n"
        "                hi == atomic_load_explicit(&bv[rv], memory_order_relaxed))\n"
        "                atomic_store_explicit(&bo[rv], ru, memory_order_relaxed);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        // Pass C: emit non-duplicate edges & hook components (breaking 2-cycles on ru < rv)\n"
        "        uint l_any = 0u;\n"
        "        for (uint c = lid; c < n; c += 256u) {\n"
        "            if (atomic_load_explicit(&par[c], memory_order_relaxed) != c) continue;\n"
        "            uint wo = atomic_load_explicit(&bw[c], memory_order_relaxed);\n"
        "            if (wo == TDA_NONE) continue;\n"
        "            uint oth = atomic_load_explicit(&bo[c], memory_order_relaxed);\n"
        "            uint u0 = atomic_load_explicit(&bu[c], memory_order_relaxed);\n"
        "            uint v0 = atomic_load_explicit(&bv[c], memory_order_relaxed);\n"
        "            bool mutual = (atomic_load_explicit(&bo[oth], memory_order_relaxed) == c &&\n"
        "                           atomic_load_explicit(&bu[oth], memory_order_relaxed) == u0 &&\n"
        "                           atomic_load_explicit(&bv[oth], memory_order_relaxed) == v0);\n"
        "            if (mutual && c > oth) continue;\n"
        "            uint pos = atomic_fetch_add_explicit(&sh_k, 1u, memory_order_relaxed);\n"
        "            d_out[pos] = as_type<float>(wo);\n"
        "            if (P.has_edges != 0u) e_out[pos] = uint2(u0, v0);\n"
        "            atomic_store_explicit(&par[c], oth, memory_order_relaxed);\n"
        "            l_any = 1u;\n"
        "        }\n"
        "        sh_fl[lid] = l_any;\n"
        "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid < s) sh_fl[lid] |= sh_fl[lid + s];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        uint cont = sh_fl[0];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (cont == 0u) break;\n"
        "        // Pointer jumping to flatten components to canonical root\n"
        "        for (uint j = 0u; j < 26u; j++) {\n"
        "            uint lchg = 0u;\n"
        "            for (uint i = lid; i < n; i += 256u) {\n"
        "                uint p = atomic_load_explicit(&par[i], memory_order_relaxed);\n"
        "                uint gp = atomic_load_explicit(&par[p], memory_order_relaxed);\n"
        "                if (gp != p) { atomic_store_explicit(&par[i], gp, memory_order_relaxed); lchg = 1u; }\n"
        "            }\n"
        "            sh_fl[lid] = lchg;\n"
        "            for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid < s) sh_fl[lid] |= sh_fl[lid + s];\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            uint any_chg = sh_fl[0];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (any_chg == 0u) break;\n"
        "        }\n"
        "    }\n"
        "    uint k_emit = atomic_load_explicit(&sh_k, memory_order_relaxed);\n"
        "    for (uint i = k_emit + lid; i < n - 1u; i += 256u) {\n"
        "        d_out[i] = 0.0f;\n"
        "        if (P.has_edges != 0u) e_out[i] = uint2(0u, 0u);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    for (uint p = 1u; p < k_emit; p <<= 1u) {\n"
        "        uint mask = ~(2u * p - 1u);\n"
        "        for (uint k = p; k >= 1u; k >>= 1u) {\n"
        "            uint off = (k == p) ? 0u : k;\n"
        "            for (uint i = off + lid; i + k < k_emit; i += 256u) {\n"
        "                if ((((i - off) & k) == 0u) && ((i & mask) == ((i + k) & mask))) {\n"
        "                    uint j = i + k;\n"
        "                    float wi = d_out[i], wj = d_out[j];\n"
        "                    bool gt = (wi != wj) ? (wi > wj) : false;\n"
        "                    if (wi == wj && P.has_edges != 0u) {\n"
        "                        uint2 ei = e_out[i], ej = e_out[j];\n"
        "                        gt = (ei.x != ej.x) ? (ei.x > ej.x) : (ei.y > ej.y);\n"
        "                    }\n"
        "                    if (gt) {\n"
        "                        d_out[i] = wj; d_out[j] = wi;\n"
        "                        if (P.has_edges != 0u) {\n"
        "                            uint2 tmp = e_out[i]; e_out[i] = e_out[j]; e_out[j] = tmp;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float r_w[256];\n"
        "    float ltot = 0.0f;\n"
        "    for (uint i = lid; i < k_emit; i += 256u) ltot += d_out[i];\n"
        "    r_w[lid] = ltot;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) r_w[lid] += r_w[lid + s];\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        beta0_out[b] = n - k_emit;\n"
        "        if (P.has_tot != 0u) {\n"
        "            if (!isfinite(r_w[0])) atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_RANGE, memory_order_relaxed);\n"
        "            tot_out[b] = r_w[0];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_h0_summary(\n"
        "    device const float *death_out [[buffer(0)]],\n"
        "    device const uint *beta0_out [[buffer(1)]],\n"
        "    device TdaStat *stat [[buffer(2)]],\n"
        "    device uint *sum_out [[buffer(3)]],\n"
        "    constant TdaH0P &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    float lsum = 0.0f, lpk = 0.0f;\n"
        "    TdaSsq lssq = {0.0f, 0.0f};\n"
        "    uint lb0 = 0u, lbars = 0u;\n"
        "    if (fl == 0u) {\n"
        "        for (uint bl = lid; bl < P.b_count; bl += 256u) {\n"
        "            uint b = P.b_start + bl;\n"
        "            uint b0v = beta0_out[b];\n"
        "            uint k = P.n - b0v;\n"
        "            lb0 += b0v; lbars += k;\n"
        "            device const float *d = death_out + ulong(b) * ulong(P.n - 1u);\n"
        "            for (uint i = 0u; i < k; i++) {\n"
        "                float w = d[i];\n"
        "                lsum += w; lpk = max(lpk, w); lssq = ssq_add(lssq, w);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float ts[256], tp[256];\n"
        "    threadgroup TdaSsq tq[256];\n"
        "    threadgroup uint tb0[256], tbr[256];\n"
        "    ts[lid] = lsum; tp[lid] = lpk; tq[lid] = lssq; tb0[lid] = lb0; tbr[lid] = lbars;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            ts[lid] += ts[lid + s]; tp[lid] = max(tp[lid], tp[lid + s]);\n"
        "            tq[lid] = ssq_merge(tq[lid], tq[lid + s]);\n"
        "            tb0[lid] += tb0[lid + s]; tbr[lid] += tbr[lid + s];\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        stat->total = ts[0]; stat->aux = tp[0]; stat->ssq = tq[0]; stat->peak = tp[0];\n"
        "        atomic_store_explicit(&stat->counts[0], tbr[0], memory_order_relaxed);\n"
        "        atomic_store_explicit(&stat->counts[1], tb0[0], memory_order_relaxed);\n"
        "        atomic_store_explicit(&stat->pair_counts[0], tbr[0], memory_order_relaxed);\n"
        "        if (P.has_sum != 0u) {\n"
        "            write_summary(sum_out, fl, ts[0], tp[0], tp[0], tbr[0], tb0[0], 0u, 0u, tbr[0], 0u, 0u);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 2. Vietoris-Rips Filtered Clique Complex ----------------\n"
        "struct TdaRipsP {\n"
        "    uint n, dim;\n"
        "    float max_rad;\n"
        "    uint max_edges, max_tris;\n"
        "    uint has_emac, has_tdiam, has_tverts, has_tmac, has_sum, pad0, pad1;\n"
        "};\n"
        "\n"
        "kernel void tda_rips_val_scale(\n"
        "    device const float *pts [[buffer(0)]],\n"
        "    device TdaStat *stat [[buffer(1)]],\n"
        "    constant TdaRipsP &P [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint tot = P.n * P.dim;\n"
        "    uint lfl = 0u; float lmax = 0.0f;\n"
        "    for (uint i = lid; i < tot; i += 256u) {\n"
        "        float v = pts[i];\n"
        "        if (!isfinite(v)) lfl |= TDA_ST_NONFINITE;\n"
        "        else lmax = max(lmax, fabs(v));\n"
        "    }\n"
        "    threadgroup uint tf[256]; threadgroup float tm[256];\n"
        "    tf[lid] = lfl; tm[lid] = lmax;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) { tf[lid] |= tf[lid + s]; tm[lid] = max(tm[lid], tm[lid + s]); }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        if (tf[0] != 0u) atomic_fetch_or_explicit(&stat->status_flags, tf[0], memory_order_relaxed);\n"
        "        stat->scale = (tm[0] > 1e12f || (tm[0] > 0.0f && tm[0] < 1e-12f)) ? tm[0] : 0.0f;\n"
        "        atomic_store_explicit(&stat->counts[0], P.n, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// 8 simdgroups per 256-thread TG; 1 simdgroup owns 1 row i, atomic-free!\n"
        "kernel void tda_rips_deg_sg32(\n"
        "    device const float *pts [[buffer(0)]],\n"
        "    device uint *deg_out [[buffer(1)]],\n"
        "    device TdaStat *stat [[buffer(2)]],\n"
        "    constant TdaRipsP &P [[buffer(3)]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_lid [[thread_index_in_simdgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint i = bid * 8u + sg_id;\n"
        "    if (i >= P.n) return;\n"
        "    uint dim = P.dim;\n"
        "    float sc = stat->scale;\n"
        "    threadgroup float sm_i[8][64];\n"
        "    device const float *pi = pts + ulong(i) * ulong(dim);\n"
        "    for (uint d = sg_lid; d < dim; d += 32u) sm_i[sg_id][d] = pi[d];\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint cnt = 0u, lrg = 0u;\n"
        "    float r2_hi = (sc == 0.0f) ? (P.max_rad * P.max_rad * 1.00001f + 1e-12f) : INFINITY;\n"
        "    for (uint j = i + 1u + sg_lid; j < P.n; j += 32u) {\n"
        "        if (sc == 0.0f) {\n"
        "            device const float *pj = pts + ulong(j) * ulong(dim);\n"
        "            float s = 0.0f;\n"
        "            for (uint d = 0u; d < dim; d++) { float df = sm_i[sg_id][d] - pj[d]; s = fma(df, df, s); }\n"
        "            if (!isfinite(s)) lrg |= TDA_ST_RANGE;\n"
        "            else if (s <= r2_hi && sqrt(s) <= P.max_rad) cnt++;\n"
        "        } else {\n"
        "            float dist = dev_dist_nd_tg(sm_i[sg_id], pts + ulong(j) * ulong(dim), dim, sc);\n"
        "            if (!isfinite(dist)) lrg |= TDA_ST_RANGE;\n"
        "            else if (dist <= P.max_rad) cnt++;\n"
        "        }\n"
        "    }\n"
        "    cnt = simd_sum(cnt);\n"
        "    lrg = simd_or(lrg);\n"
        "    if (sg_lid == 0u) {\n"
        "        if (lrg != 0u) atomic_fetch_or_explicit(&stat->status_flags, lrg, memory_order_relaxed);\n"
        "        deg_out[i] = cnt;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_rips_check_e(\n"
        "    device const uint *deg [[buffer(0)]],\n"
        "    device uint *row_off [[buffer(1)]],\n"
        "    device TdaStat *stat [[buffer(2)]],\n"
        "    constant TdaRipsP &P [[buffer(3)]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint E = row_off[P.n - 1u] + deg[P.n - 1u];\n"
        "    row_off[P.n] = E;\n"
        "    atomic_store_explicit(&stat->counts[1], E, memory_order_relaxed);\n"
        "    if (E > P.max_edges) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_RANGE, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Atomic-free strictly-ascending CSR fill + 64-bit edge sort key (diam_ord, (j<<16)|i)\n"
        "kernel void tda_rips_fill_sg32(\n"
        "    device const float *pts [[buffer(0)]],\n"
        "    device const uint *row_off [[buffer(1)]],\n"
        "    device uint *csr_col [[buffer(2)]],\n"
        "    device uint *csr_src [[buffer(3)]],\n"
        "    device float *csr_dist [[buffer(4)]],\n"
        "    device uint2 *edge_keys [[buffer(5)]],\n"
        "    device uint *edge_idx [[buffer(6)]],\n"
        "    device const TdaStat *stat [[buffer(7)]],\n"
        "    constant TdaRipsP &P [[buffer(8)]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_lid [[thread_index_in_simdgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint i = bid * 8u + sg_id;\n"
        "    if (i >= P.n) return;\n"
        "    uint dim = P.dim;\n"
        "    float sc = stat->scale;\n"
        "    threadgroup float sm_i[8][64];\n"
        "    device const float *pi = pts + ulong(i) * ulong(dim);\n"
        "    for (uint d = sg_lid; d < dim; d += 32u) sm_i[sg_id][d] = pi[d];\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint cur = row_off[i];\n"
        "    float r2_hi = (sc == 0.0f) ? (P.max_rad * P.max_rad * 1.00001f + 1e-12f) : INFINITY;\n"
        "    for (uint j0 = i + 1u; j0 < P.n; j0 += 32u) {\n"
        "        uint j = j0 + sg_lid;\n"
        "        float dist = 0.0f;\n"
        "        uint hit = 0u;\n"
        "        if (j < P.n) {\n"
        "            if (sc == 0.0f) {\n"
        "                device const float *pj = pts + ulong(j) * ulong(dim);\n"
        "                float s = 0.0f;\n"
        "                for (uint d = 0u; d < dim; d++) { float df = sm_i[sg_id][d] - pj[d]; s = fma(df, df, s); }\n"
        "                if (s <= r2_hi) { dist = sqrt(s); hit = (dist <= P.max_rad) ? 1u : 0u; }\n"
        "            } else {\n"
        "                dist = dev_dist_nd_tg(sm_i[sg_id], pts + ulong(j) * ulong(dim), dim, sc);\n"
        "                hit = (dist <= P.max_rad) ? 1u : 0u;\n"
        "            }\n"
        "        }\n"
        "        uint off = simd_prefix_exclusive_sum(hit);\n"
        "        uint tot = simd_sum(hit);\n"
        "        if (hit != 0u) {\n"
        "            uint pos = cur + off;\n"
        "            csr_col[pos] = j;\n"
        "            csr_src[pos] = i;\n"
        "            csr_dist[pos] = dist;\n"
        "            edge_keys[pos] = uint2((j << 16) | i, f32_to_ord(dist));\n"
        "            edge_idx[pos] = pos;\n"
        "        }\n"
        "        cur += tot;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_rips_scatter_edges(\n"
        "    device const uint *sorted_idx [[buffer(0)]],\n"
        "    device const uint *csr_src [[buffer(1)]],\n"
        "    device const uint *csr_col [[buffer(2)]],\n"
        "    device const float *csr_dist [[buffer(3)]],\n"
        "    device uint *orig_to_sorted [[buffer(4)]],\n"
        "    device uint2 *edge_bdy_out [[buffer(5)]],\n"
        "    device float *edge_diam_out [[buffer(6)]],\n"
        "    device ulong *edge_mac_out [[buffer(7)]],\n"
        "    device const TdaStat *stat [[buffer(8)]],\n"
        "    constant TdaRipsP &P [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint E = atomic_load_explicit(&stat->counts[1], memory_order_relaxed);\n"
        "    if (gid >= E) return;\n"
        "    uint orig = sorted_idx[gid];\n"
        "    orig_to_sorted[orig] = gid;\n"
        "    uint i = csr_src[orig], j = csr_col[orig];\n"
        "    edge_bdy_out[gid] = uint2(i, j);\n"
        "    edge_diam_out[gid] = csr_dist[orig];\n"
        "    if (P.has_emac != 0u) {\n"
        "        ulong jj = ulong(j);\n"
        "        edge_mac_out[gid] = (jj * (jj - 1ul)) / 2ul + ulong(i);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline uint bsearch_csr(device const uint *col, uint lo, uint hi, uint key) {\n"
        "    while (lo < hi) {\n"
        "        uint mid = lo + ((hi - lo) >> 1);\n"
        "        uint v = col[mid];\n"
        "        if (v == key) return mid;\n"
        "        if (v < key) lo = mid + 1u;\n"
        "        else hi = mid;\n"
        "    }\n"
        "    return TDA_NONE;\n"
        "}\n"
        "\n"
        "kernel void tda_rips_tri_deg_sg32(\n"
        "    device const uint *row_off [[buffer(0)]],\n"
        "    device const uint *csr_src [[buffer(1)]],\n"
        "    device const uint *csr_col [[buffer(2)]],\n"
        "    device uint *tri_deg [[buffer(3)]],\n"
        "    device const TdaStat *stat [[buffer(4)]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_lid [[thread_index_in_simdgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint E = atomic_load_explicit(&stat->counts[1], memory_order_relaxed);\n"
        "    uint e = bid * 8u + sg_id;\n"
        "    if (e >= E) return;\n"
        "    uint i = csr_src[e], j = csr_col[e];\n"
        "    uint pi = e + 1u, pe = row_off[i + 1u];\n"
        "    uint pj = row_off[j], qj = row_off[j + 1u];\n"
        "    uint li = pe - pi, lj = qj - pj;\n"
        "    uint cnt = 0u;\n"
        "    if (li > 0u && lj > 0u) {\n"
        "        if (li <= lj) {\n"
        "            for (uint t = sg_lid; t < li; t += 32u) {\n"
        "                if (bsearch_csr(csr_col, pj, qj, csr_col[pi + t]) != TDA_NONE) cnt++;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint t = sg_lid; t < lj; t += 32u) {\n"
        "                if (bsearch_csr(csr_col, pi, pe, csr_col[pj + t]) != TDA_NONE) cnt++;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    cnt = simd_sum(cnt);\n"
        "    if (sg_lid == 0u) tri_deg[e] = cnt;\n"
        "}\n"
        "\n"
        "kernel void tda_rips_check_f(\n"
        "    device const uint *tri_deg [[buffer(0)]],\n"
        "    device uint *tri_off [[buffer(1)]],\n"
        "    device TdaStat *stat [[buffer(2)]],\n"
        "    constant TdaRipsP &P [[buffer(3)]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint E = atomic_load_explicit(&stat->counts[1], memory_order_relaxed);\n"
        "    uint F = (E > 0u) ? (tri_off[E - 1u] + tri_deg[E - 1u]) : 0u;\n"
        "    tri_off[E] = F;\n"
        "    atomic_store_explicit(&stat->counts[2], F, memory_order_relaxed);\n"
        "    if (F > P.max_tris) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_RANGE, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Emit unsorted triangles with 3-word radix key: {mac_lo, mac_hi, diam_ord}\n"
        "struct TriRaw { uint e0, e1, e2, i, j, k; float diam; uint pad; };\n"
        "\n"
        "kernel void tda_rips_tri_emit_sg32(\n"
        "    device const uint *row_off [[buffer(0)]],\n"
        "    device const uint *csr_src [[buffer(1)]],\n"
        "    device const uint *csr_col [[buffer(2)]],\n"
        "    device const float *csr_dist [[buffer(3)]],\n"
        "    device const uint *orig_to_sorted [[buffer(4)]],\n"
        "    device const uint *tri_off [[buffer(5)]],\n"
        "    device TriRaw *tri_raw [[buffer(6)]],\n"
        "    device uint *tri_keys [[buffer(7)]],\n"
        "    device uint *tri_idx [[buffer(8)]],\n"
        "    device const TdaStat *stat [[buffer(9)]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_lid [[thread_index_in_simdgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint E = atomic_load_explicit(&stat->counts[1], memory_order_relaxed);\n"
        "    uint e = bid * 8u + sg_id;\n"
        "    if (e >= E) return;\n"
        "    uint i = csr_src[e], j = csr_col[e];\n"
        "    uint pi = e + 1u, pe = row_off[i + 1u];\n"
        "    uint pj = row_off[j], qj = row_off[j + 1u];\n"
        "    uint li = pe - pi, lj = qj - pj;\n"
        "    if (li == 0u || lj == 0u) return;\n"
        "    float dij = csr_dist[e];\n"
        "    uint se_ij = orig_to_sorted[e];\n"
        "    uint cur = tri_off[e];\n"
        "    bool scan_i = (li <= lj);\n"
        "    uint len = scan_i ? li : lj;\n"
        "    for (uint t0 = 0u; t0 < len; t0 += 32u) {\n"
        "        uint t = t0 + sg_lid;\n"
        "        uint idx_ik = TDA_NONE, idx_jk = TDA_NONE, kv = 0u;\n"
        "        uint hit = 0u;\n"
        "        if (t < len) {\n"
        "            if (scan_i) {\n"
        "                idx_ik = pi + t; kv = csr_col[idx_ik];\n"
        "                idx_jk = bsearch_csr(csr_col, pj, qj, kv);\n"
        "            } else {\n"
        "                idx_jk = pj + t; kv = csr_col[idx_jk];\n"
        "                idx_ik = bsearch_csr(csr_col, pi, pe, kv);\n"
        "            }\n"
        "            hit = (idx_ik != TDA_NONE && idx_jk != TDA_NONE) ? 1u : 0u;\n"
        "        }\n"
        "        uint off = simd_prefix_exclusive_sum(hit);\n"
        "        uint tot = simd_sum(hit);\n"
        "        if (hit != 0u) {\n"
        "            uint pos = cur + off;\n"
        "            float dm = max(dij, max(csr_dist[idx_ik], csr_dist[idx_jk]));\n"
        "            uint s0 = se_ij, s1 = orig_to_sorted[idx_ik], s2 = orig_to_sorted[idx_jk];\n"
        "            if (s0 > s1) { uint tmp = s0; s0 = s1; s1 = tmp; }\n"
        "            if (s1 > s2) { uint tmp = s1; s1 = s2; s2 = tmp; }\n"
        "            if (s0 > s1) { uint tmp = s0; s0 = s1; s1 = tmp; }\n"
        "            ulong kk = ulong(kv), jj = ulong(j);\n"
        "            ulong mac = (kk * (kk - 1ul) * (kk - 2ul)) / 6ul + (jj * (jj - 1ul)) / 2ul + ulong(i);\n"
        "            tri_raw[pos] = {s0, s1, s2, i, j, kv, dm, 0u};\n"
        "            tri_keys[pos * 3u + 0u] = uint(mac & 0xFFFFFFFFul);\n"
        "            tri_keys[pos * 3u + 1u] = uint(mac >> 32);\n"
        "            tri_keys[pos * 3u + 2u] = f32_to_ord(dm);\n"
        "            tri_idx[pos] = pos;\n"
        "        }\n"
        "        cur += tot;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_rips_scatter_tris(\n"
        "    device const uint *sorted_idx [[buffer(0)]],\n"
        "    device const TriRaw *tri_raw [[buffer(1)]],\n"
        "    device uint *tri_bdy_out [[buffer(2)]],\n"
        "    device float *tri_diam_out [[buffer(3)]],\n"
        "    device uint *tri_verts_out [[buffer(4)]],\n"
        "    device ulong *tri_mac_out [[buffer(5)]],\n"
        "    device const TdaStat *stat [[buffer(6)]],\n"
        "    constant TdaRipsP &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint F = atomic_load_explicit(&stat->counts[2], memory_order_relaxed);\n"
        "    if (gid >= F) return;\n"
        "    TriRaw tr = tri_raw[sorted_idx[gid]];\n"
        "    tri_bdy_out[gid * 3u + 0u] = tr.e0;\n"
        "    tri_bdy_out[gid * 3u + 1u] = tr.e1;\n"
        "    tri_bdy_out[gid * 3u + 2u] = tr.e2;\n"
        "    if (P.has_tdiam != 0u) tri_diam_out[gid] = tr.diam;\n"
        "    if (P.has_tverts != 0u) {\n"
        "        tri_verts_out[gid * 3u + 0u] = tr.i;\n"
        "        tri_verts_out[gid * 3u + 1u] = tr.j;\n"
        "        tri_verts_out[gid * 3u + 2u] = tr.k;\n"
        "    }\n"
        "    if (P.has_tmac != 0u) {\n"
        "        ulong kk = ulong(tr.k), jj = ulong(tr.j);\n"
        "        tri_mac_out[gid] = (kk * (kk - 1ul) * (kk - 2ul)) / 6ul + (jj * (jj - 1ul)) / 2ul + ulong(tr.i);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_rips_finalize(\n"
        "    device const float *edge_diam [[buffer(0)]],\n"
        "    device uint *counts_out [[buffer(1)]],\n"
        "    device TdaStat *stat [[buffer(2)]],\n"
        "    device uint *sum_out [[buffer(3)]],\n"
        "    constant TdaRipsP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    uint V = P.n;\n"
        "    uint E = atomic_load_explicit(&stat->counts[1], memory_order_relaxed);\n"
        "    uint F = atomic_load_explicit(&stat->counts[2], memory_order_relaxed);\n"
        "    float lsum = 0.0f, lpk = 0.0f;\n"
        "    TdaSsq lssq = {0.0f, 0.0f};\n"
        "    if (fl == 0u) {\n"
        "        for (uint e = lid; e < E; e += 256u) {\n"
        "            float d = edge_diam[e];\n"
        "            lsum += d; lpk = max(lpk, d); lssq = ssq_add(lssq, d);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float ts[256], tp[256]; threadgroup TdaSsq tq[256];\n"
        "    ts[lid] = lsum; tp[lid] = lpk; tq[lid] = lssq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            ts[lid] += ts[lid + s]; tp[lid] = max(tp[lid], tp[lid + s]);\n"
        "            tq[lid] = ssq_merge(tq[lid], tq[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        if (fl == 0u) { counts_out[0] = V; counts_out[1] = E; counts_out[2] = F; }\n"
        "        float euler = float(int(V) - int(E) + int(F));\n"
        "        stat->total = ts[0]; stat->aux = euler; stat->ssq = tq[0]; stat->peak = tp[0];\n"
        "        if (P.has_sum != 0u) {\n"
        "            write_summary(sum_out, fl, ts[0], euler, tp[0], V, E, F, 0u, 0u, 0u, 0u);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 2:
// Op 3: Ripser Apparent-Pairs & Clearing F2 Reducer
// Op 4: 2D/3D Robins-Wood-Sheppard Cubical Discrete Morse Persistence
// ---------------------------------------------------------------------------

static NSString *tda_metal_source_part2(void)
{
    static const char src[] =
        "// ---------------- 3. Ripser-Style F2 Persistent Homology ----------------\n"
        "struct TdaPhP {\n"
        "    uint V, E, F, T;\n"
        "    uint max_h0, max_h1, max_h2;\n"
        "    uint has_h0, has_h1, has_h2;\n"
        "    uint has_sum, arena_cap;\n"
        "};\n"
        "struct PhDimP {\n"
        "    uint n_rows, n_cols, k_bdy, has_clr_in, has_clr_out, arena_cap, pad0, pad1;\n"
        "};\n"
        "\n"
        "kernel void tda_ph_val_all(\n"
        "    device const uint *edge_bdy [[buffer(0)]],\n"
        "    device const uint *tri_bdy [[buffer(1)]],\n"
        "    device const uint *tet_bdy [[buffer(2)]],\n"
        "    device TdaStat *stat [[buffer(3)]],\n"
        "    constant TdaPhP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    if (gid < P.E) {\n"
        "        uint u = edge_bdy[gid * 2u], v = edge_bdy[gid * 2u + 1u];\n"
        "        if (u >= P.V || v >= P.V || u == v) fl |= TDA_ST_RANGE;\n"
        "    }\n"
        "    if (gid < P.F) {\n"
        "        uint a = tri_bdy[gid * 3u], b = tri_bdy[gid * 3u + 1u], c = tri_bdy[gid * 3u + 2u];\n"
        "        if (a >= P.E || b >= P.E || c >= P.E || a == b || b == c || a == c) fl |= TDA_ST_RANGE;\n"
        "    }\n"
        "    if (gid < P.T) {\n"
        "        uint v0 = tet_bdy[gid * 4u], v1 = tet_bdy[gid * 4u + 1u];\n"
        "        uint v2 = tet_bdy[gid * 4u + 2u], v3 = tet_bdy[gid * 4u + 3u];\n"
        "        if (v0 >= P.F || v1 >= P.F || v2 >= P.F || v3 >= P.F ||\n"
        "            v0 == v1 || v0 == v2 || v0 == v3 || v1 == v2 || v1 == v3 || v2 == v3)\n"
        "            fl |= TDA_ST_RANGE;\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// True Ripser Bottom-Up Cohomology (d_k^perp) CSR Count + Apparent Facet Prep:\n"
        "// Columns u = (n_rows - 1) - r, Rows v = (n_cols - 1) - f\n"
        "kernel void tda_ph_prep_dim(\n"
        "    device const uint *bdy [[buffer(0)]],\n"
        "    device const uint *clr_in [[buffer(1)]],\n"
        "    device uint *max_face [[buffer(2)]],\n"
        "    device atomic_uint *min_cof [[buffer(3)]],\n"
        "    device atomic_uint *deg_u [[buffer(4)]],\n"
        "    device const TdaStat *stat [[buffer(5)]],\n"
        "    constant PhDimP &D [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= D.n_cols) return;\n"
        "    uint rmax = 0u;\n"
        "    for (uint j = 0u; j < D.k_bdy; j++) {\n"
        "        uint r = bdy[gid * D.k_bdy + j];\n"
        "        if (r > rmax) rmax = r;\n"
        "        uint u = (D.n_rows - 1u) - r;\n"
        "        atomic_fetch_min_explicit(&min_cof[u], gid, memory_order_relaxed);\n"
        "        if (D.has_clr_in == 0u || clr_in[r] == 0u) {\n"
        "            atomic_fetch_add_explicit(&deg_u[u], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    max_face[gid] = rmax;\n"
        "}\n"
        "\n"
        "// Phase 0: init csr_cur[u] = col_off[u] & arena_head; Phase 1: scatter cofacets v = (n_cols-1)-f\n"
        "kernel void tda_ph_co_fill(\n"
        "    device const uint *bdy [[buffer(0)]],\n"
        "    device const uint *clr_in [[buffer(1)]],\n"
        "    device const uint *col_off [[buffer(2)]],\n"
        "    device const uint *col_len [[buffer(3)]],\n"
        "    device atomic_uint *csr_cur [[buffer(4)]],\n"
        "    device uint *arena [[buffer(5)]],\n"
        "    device atomic_uint *ctrl [[buffer(6)]],\n"
        "    device TdaStat *stat [[buffer(7)]],\n"
        "    constant PhDimP &D [[buffer(8)]],\n"
        "    constant uint &phase [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (phase == 0u) {\n"
        "        if (gid >= D.n_rows) return;\n"
        "        atomic_store_explicit(&csr_cur[gid], col_off[gid], memory_order_relaxed);\n"
        "        if (gid == D.n_rows - 1u) {\n"
        "            uint tot = col_off[gid] + col_len[gid];\n"
        "            atomic_store_explicit(&ctrl[1], tot, memory_order_relaxed);\n"
        "            if (tot > D.arena_cap) {\n"
        "                atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (gid >= D.n_cols) return;\n"
        "    uint v = (D.n_cols - 1u) - gid;\n"
        "    for (uint j = 0u; j < D.k_bdy; j++) {\n"
        "        uint r = bdy[gid * D.k_bdy + j];\n"
        "        if (D.has_clr_in == 0u || clr_in[r] == 0u) {\n"
        "            uint u = (D.n_rows - 1u) - r;\n"
        "            uint pos = atomic_fetch_add_explicit(&csr_cur[u], 1u, memory_order_relaxed);\n"
        "            if (pos < D.arena_cap) arena[pos] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Parallel Cohomology Sort + Bottom-Up Clearing + Apparent-Pair Commit + Active Compaction\n"
        "kernel void tda_ph_apparent(\n"
        "    device const uint *max_face [[buffer(0)]],\n"
        "    device const uint *min_cof [[buffer(1)]],\n"
        "    device const uint *clr_in [[buffer(2)]],\n"
        "    device uint *clr_out [[buffer(3)]],\n"
        "    device uint *piv_of_row [[buffer(4)]],\n"
        "    device uint *pair_of_col [[buffer(5)]],\n"
        "    device uint *act_cols [[buffer(6)]],\n"
        "    device const uint *col_off [[buffer(7)]],\n"
        "    device const uint *col_len [[buffer(8)]],\n"
        "    device uint *arena [[buffer(9)]],\n"
        "    device atomic_uint *ctrl [[buffer(10)]],\n"
        "    device TdaStat *stat [[buffer(11)]],\n"
        "    constant PhDimP &D [[buffer(12)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= D.n_rows) return;\n"
        "    uint u = gid;\n"
        "    uint r = (D.n_rows - 1u) - u;\n"
        "    if (D.has_clr_in != 0u && clr_in[r] != 0u) {\n"
        "        atomic_fetch_add_explicit(&stat->cleared_cols, 1u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    uint len = col_len[u];\n"
        "    if (len == 0u) return;\n"
        "    uint off = col_off[u];\n"
        "    // Sort cofacet rows v ascending (fast path for len==2 + shell sort for general deg)\n"
        "    if (len == 2u) {\n"
        "        uint a = arena[off], b = arena[off + 1u];\n"
        "        if (a > b) { arena[off] = b; arena[off + 1u] = a; }\n"
        "    } else if (len > 2u) {\n"
        "        uint gap = 1u;\n"
        "        while (gap < len / 3u) gap = gap * 3u + 1u;\n"
        "        while (gap > 0u) {\n"
        "            for (uint i = gap; i < len; i++) {\n"
        "                uint val = arena[off + i], j = i;\n"
        "                while (j >= gap && arena[off + j - gap] > val) {\n"
        "                    arena[off + j] = arena[off + j - gap];\n"
        "                    j -= gap;\n"
        "                }\n"
        "                arena[off + j] = val;\n"
        "            }\n"
        "            gap /= 3u;\n"
        "        }\n"
        "    }\n"
        "    uint f = min_cof[u];\n"
        "    if (f != TDA_NONE && max_face[f] == r) {\n"
        "        uint v = (D.n_cols - 1u) - f;\n"
        "        piv_of_row[v] = u;\n"
        "        pair_of_col[f] = r;\n"
        "        if (D.has_clr_out != 0u) clr_out[f] = 1u;\n"
        "        atomic_fetch_add_explicit(&stat->apparent_pairs, 1u, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&ctrl[4], 1u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    uint slot = atomic_fetch_add_explicit(&ctrl[0], 1u, memory_order_relaxed);\n"
        "    act_cols[slot] = u;\n"
        "}\n"
        "\n"
        "kernel void tda_ph_set_ind(\n"
        "    device uint *ctrl [[buffer(0)]],\n"
        "    device const TdaStat *stat [[buffer(1)]],\n"
        "    constant uint2 &io_idx [[buffer(2)]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    uint act = (fl == 0u) ? ctrl[io_idx.x] : 0u;\n"
        "    ctrl[io_idx.y] = 0u;\n"
        "    ctrl[8] = (act + 255u) >> 8;\n"
        "    ctrl[9] = 1u;\n"
        "    ctrl[10] = 1u;\n"
        "}\n"
        "\n"
        "// Exact Zhang-Xiao-Wang Swap-Enabled Parallel Wavefront Step 1 (Cohomology Columns u):\n"
        "kernel void tda_ph_wave_reduce(\n"
        "    device const uint *piv_of_row [[buffer(0)]],\n"
        "    device const uint *src_act [[buffer(1)]],\n"
        "    device uint *col_off [[buffer(2)]],\n"
        "    device uint *col_len [[buffer(3)]],\n"
        "    device uint *arena [[buffer(4)]],\n"
        "    device atomic_uint *claim_col [[buffer(5)]],\n"
        "    device atomic_uint *ctrl [[buffer(6)]],\n"
        "    device TdaStat *stat [[buffer(7)]],\n"
        "    constant PhDimP &D [[buffer(8)]],\n"
        "    constant uint2 &io_idx [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint act_n = atomic_load_explicit(&ctrl[io_idx.x], memory_order_relaxed);\n"
        "    if (gid >= act_n) return;\n"
        "    uint u = src_act[gid];\n"
        "    uint len = col_len[u];\n"
        "    if (len == 0u) return;\n"
        "    uint off = col_off[u];\n"
        "\n"
        "    uint loc[16], tmp[16];\n"
        "    bool in_reg = (len <= 16u);\n"
        "    if (in_reg) { for (uint i = 0u; i < len; i++) loc[i] = arena[off + i]; }\n"
        "    bool changed = false;\n"
        "    for (uint iter = 0u; iter < 256u && len > 0u; iter++) {\n"
        "        uint low = in_reg ? loc[len - 1u] : arena[off + len - 1u];\n"
        "        uint p = piv_of_row[low];\n"
        "        if (p == TDA_NONE || p >= u) break;\n"
        "        uint plen = col_len[p];\n"
        "        uint poff = col_off[p];\n"
        "        if (in_reg && len + plen <= 16u) {\n"
        "            uint ia = 0u, ib = 0u, k = 0u;\n"
        "            while (ia < len && ib < plen) {\n"
        "                uint va = loc[ia], vb = arena[poff + ib];\n"
        "                if (va < vb) { tmp[k++] = va; ia++; }\n"
        "                else if (vb < va) { tmp[k++] = vb; ib++; }\n"
        "                else { ia++; ib++; }\n"
        "            }\n"
        "            while (ia < len) tmp[k++] = loc[ia++];\n"
        "            while (ib < plen) tmp[k++] = arena[poff + ib++];\n"
        "            for (uint i = 0u; i < k; i++) loc[i] = tmp[i];\n"
        "            len = k;\n"
        "            changed = true;\n"
        "        } else {\n"
        "            if (in_reg && changed) {\n"
        "                uint noff = atomic_fetch_add_explicit(&ctrl[1], len, memory_order_relaxed);\n"
        "                if (noff >= D.arena_cap || len > D.arena_cap - noff) {\n"
        "                    atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "                    return;\n"
        "                }\n"
        "                for (uint i = 0u; i < len; i++) arena[noff + i] = loc[i];\n"
        "                off = noff; col_off[u] = off; col_len[u] = len;\n"
        "            }\n"
        "            in_reg = false;\n"
        "            uint noff = atomic_fetch_add_explicit(&ctrl[1], len + plen, memory_order_relaxed);\n"
        "            if (noff >= D.arena_cap || len + plen > D.arena_cap - noff) {\n"
        "                atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "                return;\n"
        "            }\n"
        "            uint ia = 0u, ib = 0u, k = 0u;\n"
        "            while (ia < len && ib < plen) {\n"
        "                uint va = arena[off + ia], vb = arena[poff + ib];\n"
        "                if (va < vb) { arena[noff + k++] = va; ia++; }\n"
        "                else if (vb < va) { arena[noff + k++] = vb; ib++; }\n"
        "                else { ia++; ib++; }\n"
        "            }\n"
        "            while (ia < len) arena[noff + k++] = arena[off + ia++];\n"
        "            while (ib < plen) arena[noff + k++] = arena[poff + ib++];\n"
        "            off = noff; len = k; col_off[u] = off; col_len[u] = len;\n"
        "            changed = false;\n"
        "        }\n"
        "    }\n"
        "    if (in_reg && changed) {\n"
        "        if (len > 0u) {\n"
        "            uint noff = atomic_fetch_add_explicit(&ctrl[1], len, memory_order_relaxed);\n"
        "            if (noff >= D.arena_cap || len > D.arena_cap - noff) {\n"
        "                atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "                return;\n"
        "            }\n"
        "            for (uint i = 0u; i < len; i++) arena[noff + i] = loc[i];\n"
        "            off = noff; col_off[u] = off;\n"
        "        }\n"
        "        col_len[u] = len;\n"
        "    }\n"
        "    if (len == 0u) return;\n"
        "    uint low = arena[off + len - 1u];\n"
        "    uint p = piv_of_row[low];\n"
        "    if (p == TDA_NONE || p > u) {\n"
        "        atomic_fetch_min_explicit(&claim_col[low], u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Wavefront Step 2: commit EVERY unique cohomology pivot (swapping any displaced old > u!)\n"
        "kernel void tda_ph_wave_finalize(\n"
        "    device const uint *src_act [[buffer(0)]],\n"
        "    device uint *dst_act [[buffer(1)]],\n"
        "    device const uint *col_off [[buffer(2)]],\n"
        "    device const uint *col_len [[buffer(3)]],\n"
        "    device const uint *arena [[buffer(4)]],\n"
        "    device const uint *claim_col [[buffer(5)]],\n"
        "    device uint *piv_of_row [[buffer(6)]],\n"
        "    device uint *pair_of_col [[buffer(7)]],\n"
        "    device uint *clr_out [[buffer(8)]],\n"
        "    device atomic_uint *ctrl [[buffer(9)]],\n"
        "    device const TdaStat *stat [[buffer(10)]],\n"
        "    constant PhDimP &D [[buffer(11)]],\n"
        "    constant uint2 &io_idx [[buffer(12)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint act_n = atomic_load_explicit(&ctrl[io_idx.x], memory_order_relaxed);\n"
        "    if (gid >= act_n) return;\n"
        "    uint u = src_act[gid];\n"
        "    uint len = col_len[u];\n"
        "    if (len == 0u) return;\n"
        "    uint v = arena[col_off[u] + len - 1u];\n"
        "    if (claim_col[v] == u) {\n"
        "        uint orig_r = (D.n_rows - 1u) - u;\n"
        "        uint orig_f = (D.n_cols - 1u) - v;\n"
        "        uint old = piv_of_row[v];\n"
        "        piv_of_row[v] = u;\n"
        "        pair_of_col[orig_f] = orig_r;\n"
        "        if (D.has_clr_out != 0u) clr_out[orig_f] = 1u;\n"
        "        if (old == TDA_NONE) {\n"
        "            atomic_fetch_add_explicit(&ctrl[4], 1u, memory_order_relaxed);\n"
        "        } else {\n"
        "            uint pos = atomic_fetch_add_explicit(&ctrl[io_idx.y], 1u, memory_order_relaxed);\n"
        "            dst_act[pos] = old;\n"
        "        }\n"
        "    } else {\n"
        "        uint pos = atomic_fetch_add_explicit(&ctrl[io_idx.y], 1u, memory_order_relaxed);\n"
        "        dst_act[pos] = u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_ph_wave_reset(\n"
        "    device const uint *src_act [[buffer(0)]],\n"
        "    device const uint *col_off [[buffer(1)]],\n"
        "    device const uint *col_len [[buffer(2)]],\n"
        "    device const uint *arena [[buffer(3)]],\n"
        "    device uint *claim_col [[buffer(4)]],\n"
        "    device const atomic_uint *ctrl [[buffer(5)]],\n"
        "    device const TdaStat *stat [[buffer(6)]],\n"
        "    constant uint2 &io_idx [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint act_n = atomic_load_explicit(&ctrl[io_idx.x], memory_order_relaxed);\n"
        "    if (gid >= act_n) return;\n"
        "    uint u = src_act[gid];\n"
        "    uint len = col_len[u];\n"
        "    if (len > 0u) claim_col[arena[col_off[u] + len - 1u]] = TDA_NONE;\n"
        "}\n"
        "\n"
        "// Exact single-TG fallback tail if any pathological chain survives 32 parallel wavefronts\n"
        "kernel void tda_ph_tail_exact(\n"
        "    device uint *col_off [[buffer(0)]],\n"
        "    device uint *col_len [[buffer(1)]],\n"
        "    device uint *arena [[buffer(2)]],\n"
        "    device uint *piv_of_row [[buffer(3)]],\n"
        "    device uint *pair_of_col [[buffer(4)]],\n"
        "    device uint *clr_out [[buffer(5)]],\n"
        "    device atomic_uint *ctrl [[buffer(6)]],\n"
        "    device TdaStat *stat [[buffer(7)]],\n"
        "    constant PhDimP &D [[buffer(8)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (lid != 0u) return;\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint rem = atomic_load_explicit(&ctrl[0], memory_order_relaxed);\n"
        "    if (rem == 0u) return;\n"
        "    uint head = atomic_load_explicit(&ctrl[1], memory_order_relaxed);\n"
        "    uint np = atomic_load_explicit(&ctrl[4], memory_order_relaxed);\n"
        "    for (uint u = 0u; u < D.n_rows; u++) {\n"
        "        uint len = col_len[u];\n"
        "        if (len == 0u) continue;\n"
        "        uint off = col_off[u];\n"
        "        if (piv_of_row[arena[off + len - 1u]] == u) continue;\n"
        "        while (len > 0u) {\n"
        "            uint v = arena[off + len - 1u];\n"
        "            uint p = piv_of_row[v];\n"
        "            if (p == TDA_NONE || p > u) {\n"
        "                uint orig_r = (D.n_rows - 1u) - u;\n"
        "                uint orig_f = (D.n_cols - 1u) - v;\n"
        "                piv_of_row[v] = u;\n"
        "                pair_of_col[orig_f] = orig_r;\n"
        "                if (D.has_clr_out != 0u) clr_out[orig_f] = 1u;\n"
        "                col_off[u] = off; col_len[u] = len;\n"
        "                if (p == TDA_NONE) np++;\n"
        "                break;\n"
        "            }\n"
        "            uint plen = col_len[p], poff = col_off[p];\n"
        "            if (head >= D.arena_cap || len + plen > D.arena_cap - head) {\n"
        "                atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "                return;\n"
        "            }\n"
        "            uint ia = 0u, ib = 0u, k = 0u;\n"
        "            while (ia < len && ib < plen) {\n"
        "                uint va = arena[off + ia], vb = arena[poff + ib];\n"
        "                if (va < vb) { arena[head + k++] = va; ia++; }\n"
        "                else if (vb < va) { arena[head + k++] = vb; ib++; }\n"
        "                else { ia++; ib++; }\n"
        "            }\n"
        "            while (ia < len) arena[head + k++] = arena[off + ia++];\n"
        "            while (ib < plen) arena[head + k++] = arena[poff + ib++];\n"
        "            off = head; head += k; len = k;\n"
        "        }\n"
        "        if (len == 0u) col_len[u] = 0u;\n"
        "    }\n"
        "    atomic_store_explicit(&ctrl[1], head, memory_order_relaxed);\n"
        "    atomic_store_explicit(&ctrl[4], np, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Parallel pair emission: phase 0 marks flags + checks cap; phase 1 scatters via prefix offs\n"
        "kernel void tda_ph_emit_pairs(\n"
        "    device const uint *pair_of_col [[buffer(0)]],\n"
        "    device uint *flags_or_offs [[buffer(1)]],\n"
        "    device uint2 *pairs_out [[buffer(2)]],\n"
        "    device const uint *ctrl [[buffer(3)]],\n"
        "    device TdaStat *stat [[buffer(4)]],\n"
        "    constant uint4 &meta [[buffer(5)]], // {n_cols, dim_idx, has_out, max_pairs}\n"
        "    constant uint &phase [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (phase == 0u) {\n"
        "        if (gid == 0u) {\n"
        "            uint np = ctrl[4];\n"
        "            atomic_store_explicit(&stat->pair_counts[meta.y], np, memory_order_relaxed);\n"
        "            if (meta.z != 0u && np > meta.w) {\n"
        "                atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_RANGE, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        if (meta.z != 0u && gid < meta.x) {\n"
        "            flags_or_offs[gid] = (pair_of_col[gid] != TDA_NONE) ? 1u : 0u;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (meta.z == 0u || gid >= meta.x) return;\n"
        "    uint r = pair_of_col[gid];\n"
        "    if (r != TDA_NONE) pairs_out[flags_or_offs[gid]] = uint2(r, gid);\n"
        "}\n"
        "\n"
        "// Parallel d_1 (H0) apparent-pair pre-hook + pointer-jump + Directed Elder-Rule Boruvka\n"
        "kernel void tda_ph_h0_prep(\n"
        "    device const uint2 *edge_bdy [[buffer(0)]],\n"
        "    device atomic_uint *min_cof_v [[buffer(1)]],\n"
        "    device uint *par [[buffer(2)]],\n"
        "    device uint *hook_par [[buffer(3)]],\n"
        "    device const TdaStat *stat [[buffer(4)]],\n"
        "    constant uint2 &EV [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid < EV.y) { par[gid] = gid; hook_par[gid] = gid; }\n"
        "    if (gid < EV.x) {\n"
        "        uint2 uv = edge_bdy[gid];\n"
        "        atomic_fetch_min_explicit(&min_cof_v[uv.x], gid, memory_order_relaxed);\n"
        "        atomic_fetch_min_explicit(&min_cof_v[uv.y], gid, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_ph_h0_app(\n"
        "    device const uint2 *edge_bdy [[buffer(0)]],\n"
        "    device const uint *min_cof_v [[buffer(1)]],\n"
        "    device uint *clr_edge [[buffer(2)]],\n"
        "    device uint *par [[buffer(3)]],\n"
        "    device uint *pair_of_e [[buffer(4)]],\n"
        "    device uint *rem_e [[buffer(5)]],\n"
        "    device atomic_uint *rem_cnt [[buffer(6)]],\n"
        "    device TdaStat *stat [[buffer(7)]],\n"
        "    constant uint2 &EC [[buffer(8)]], // {E, has_clr_out}\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= EC.x) return;\n"
        "    uint2 uv = edge_bdy[gid];\n"
        "    uint lo = min(uv.x, uv.y), hi = max(uv.x, uv.y);\n"
        "    if (min_cof_v[hi] == gid) {\n"
        "        par[hi] = lo;\n"
        "        pair_of_e[gid] = hi;\n"
        "        if (EC.y != 0u) clr_edge[gid] = 1u;\n"
        "        atomic_fetch_add_explicit(&stat->apparent_pairs, 1u, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&rem_cnt[1], 1u, memory_order_relaxed);\n"
        "    } else {\n"
        "        uint pos = atomic_fetch_add_explicit(&rem_cnt[0], 1u, memory_order_relaxed);\n"
        "        rem_e[pos] = gid;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_ph_h0_jump(\n"
        "    device const uint *par_in [[buffer(0)]],\n"
        "    device uint *par_out [[buffer(1)]],\n"
        "    device const TdaStat *stat [[buffer(2)]],\n"
        "    constant uint &V [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= V) return;\n"
        "    uint p = par_in[gid];\n"
        "    p = par_in[p];\n"
        "    p = par_in[p];\n"
        "    p = par_in[p];\n"
        "    par_out[gid] = par_in[p];\n"
        "}\n"
        "\n"
        "kernel void tda_ph_h0_filter(\n"
        "    device const uint2 *edge_bdy [[buffer(0)]],\n"
        "    device const uint *par [[buffer(1)]],\n"
        "    device const uint *rem_e [[buffer(2)]],\n"
        "    device uint *cross_e [[buffer(3)]],\n"
        "    device atomic_uint *rem_cnt [[buffer(4)]],\n"
        "    device const TdaStat *stat [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint nr = atomic_load_explicit(&rem_cnt[0], memory_order_relaxed);\n"
        "    if (gid >= nr) return;\n"
        "    uint e = rem_e[gid];\n"
        "    uint2 uv = edge_bdy[e];\n"
        "    if (par[uv.x] != par[uv.y]) {\n"
        "        uint pos = atomic_fetch_add_explicit(&rem_cnt[2], 1u, memory_order_relaxed);\n"
        "        cross_e[pos] = e;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_ph_h0_bor_ind(\n"
        "    device uint *ctrl [[buffer(0)]],\n"
        "    device const TdaStat *stat [[buffer(1)]],\n"
        "    constant uint3 &meta [[buffer(2)]]) { // {in_idx, out_idx, V}\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    uint nc = (fl == 0u) ? ctrl[meta.x] : 0u;\n"
        "    ctrl[meta.y] = 0u;\n"
        "    ctrl[8] = (nc + 255u) >> 8;\n"
        "    ctrl[9] = 1u;\n"
        "    ctrl[10] = 1u;\n"
        "    ctrl[11] = (nc > 0u) ? ((meta.z + 255u) >> 8) : 0u;\n"
        "    ctrl[12] = 1u;\n"
        "    ctrl[13] = 1u;\n"
        "}\n"
        "\n"
        "kernel void tda_ph_h0_bor_reset(\n"
        "    device const uint2 *edge_bdy [[buffer(0)]],\n"
        "    device const uint *par [[buffer(1)]],\n"
        "    device const uint *src_ce [[buffer(2)]],\n"
        "    device uint *best_e [[buffer(3)]],\n"
        "    device const uint *ctrl [[buffer(4)]],\n"
        "    constant uint &in_idx [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint nc = ctrl[in_idx];\n"
        "    if (gid >= nc) return;\n"
        "    uint2 uv = edge_bdy[src_ce[gid]];\n"
        "    best_e[par[uv.x]] = TDA_NONE;\n"
        "    best_e[par[uv.y]] = TDA_NONE;\n"
        "}\n"
        "\n"
        "kernel void tda_ph_h0_bor_min(\n"
        "    device const uint2 *edge_bdy [[buffer(0)]],\n"
        "    device const uint *par [[buffer(1)]],\n"
        "    device const uint *src_ce [[buffer(2)]],\n"
        "    device atomic_uint *best_e [[buffer(3)]],\n"
        "    device const uint *ctrl [[buffer(4)]],\n"
        "    constant uint &in_idx [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint nc = ctrl[in_idx];\n"
        "    if (gid >= nc) return;\n"
        "    uint e = src_ce[gid];\n"
        "    uint2 uv = edge_bdy[e];\n"
        "    uint ru = par[uv.x], rv = par[uv.y];\n"
        "    if (ru != rv) {\n"
        "        atomic_fetch_min_explicit(&best_e[ru], e, memory_order_relaxed);\n"
        "        atomic_fetch_min_explicit(&best_e[rv], e, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_ph_h0_bor_hook(\n"
        "    device const uint2 *edge_bdy [[buffer(0)]],\n"
        "    device const uint *par [[buffer(1)]],\n"
        "    device const uint *src_ce [[buffer(2)]],\n"
        "    device const uint *best_e [[buffer(3)]],\n"
        "    device uint *hook_par [[buffer(4)]],\n"
        "    device uint *pair_of_e [[buffer(5)]],\n"
        "    device uint *clr_edge [[buffer(6)]],\n"
        "    device atomic_uint *ctrl [[buffer(7)]],\n"
        "    constant uint2 &meta [[buffer(8)]], // {in_idx, has_clr_out}\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint nc = atomic_load_explicit(&ctrl[meta.x], memory_order_relaxed);\n"
        "    if (gid >= nc) return;\n"
        "    uint e = src_ce[gid];\n"
        "    uint2 uv = edge_bdy[e];\n"
        "    uint ru = par[uv.x], rv = par[uv.y];\n"
        "    if (ru == rv) return;\n"
        "    uint older = min(ru, rv), younger = max(ru, rv);\n"
        "    if (best_e[younger] == e) {\n"
        "        hook_par[younger] = older;\n"
        "        pair_of_e[e] = younger;\n"
        "        if (meta.y != 0u) clr_edge[e] = 1u;\n"
        "        atomic_fetch_add_explicit(&ctrl[1], 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_ph_h0_bor_apply(\n"
        "    device uint *par [[buffer(0)]],\n"
        "    device const uint *hook_par [[buffer(1)]],\n"
        "    constant uint &V [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= V) return;\n"
        "    uint r = par[gid];\n"
        "    while (hook_par[r] != r) r = hook_par[r];\n"
        "    par[gid] = r;\n"
        "}\n"
        "\n"
        "kernel void tda_ph_h0_bor_compact(\n"
        "    device const uint2 *edge_bdy [[buffer(0)]],\n"
        "    device const uint *par [[buffer(1)]],\n"
        "    device const uint *src_ce [[buffer(2)]],\n"
        "    device uint *dst_ce [[buffer(3)]],\n"
        "    device atomic_uint *ctrl [[buffer(4)]],\n"
        "    constant uint2 &io [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint nc = atomic_load_explicit(&ctrl[io.x], memory_order_relaxed);\n"
        "    if (gid >= nc) return;\n"
        "    uint e = src_ce[gid];\n"
        "    uint2 uv = edge_bdy[e];\n"
        "    if (par[uv.x] != par[uv.y]) {\n"
        "        uint pos = atomic_fetch_add_explicit(&ctrl[io.y], 1u, memory_order_relaxed);\n"
        "        dst_ce[pos] = e;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline uint dev_uf_find(device uint *par, uint x) {\n"
        "    while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }\n"
        "    return x;\n"
        "}\n"
        "\n"
        "kernel void tda_ph_h0_finish(\n"
        "    device const uint2 *edge_bdy [[buffer(0)]],\n"
        "    device uint *cross_e [[buffer(1)]],\n"
        "    device uint *par [[buffer(2)]],\n"
        "    device uint *pair_of_e [[buffer(3)]],\n"
        "    device uint *clr_edge [[buffer(4)]],\n"
        "    device uint *rem_cnt [[buffer(5)]],\n"
        "    device const TdaStat *stat [[buffer(6)]],\n"
        "    constant uint &has_clr_out [[buffer(7)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint nc = rem_cnt[2];\n"
        "    if (nc == 0u) { if (lid == 0u) rem_cnt[4] = rem_cnt[1]; return; }\n"
        "    // Exact parallel Batcher odd-even mergesort of cross-component edges ascending\n"
        "    for (uint p = 1u; p < nc; p <<= 1u) {\n"
        "        uint mask = ~(2u * p - 1u);\n"
        "        for (uint k = p; k >= 1u; k >>= 1u) {\n"
        "            uint off = (k == p) ? 0u : k;\n"
        "            for (uint i = off + lid; i + k < nc; i += 256u) {\n"
        "                if ((((i - off) & k) == 0u) && ((i & mask) == ((i + k) & mask))) {\n"
        "                    uint j = i + k;\n"
        "                    uint ea = cross_e[i], eb = cross_e[j];\n"
        "                    if (ea > eb) { cross_e[i] = eb; cross_e[j] = ea; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "    if (lid != 0u) return;\n"
        "    uint n_h0 = rem_cnt[1];\n"
        "    for (uint i = 0u; i < nc; i++) {\n"
        "        uint e = cross_e[i];\n"
        "        uint2 uv = edge_bdy[e];\n"
        "        uint ru = dev_uf_find(par, uv.x);\n"
        "        uint rv = dev_uf_find(par, uv.y);\n"
        "        if (ru == rv) continue;\n"
        "        uint older = min(ru, rv), younger = max(ru, rv);\n"
        "        par[younger] = older;\n"
        "        pair_of_e[e] = younger;\n"
        "        if (has_clr_out != 0u) clr_edge[e] = 1u;\n"
        "        n_h0++;\n"
        "    }\n"
        "    rem_cnt[4] = n_h0;\n"
        "}\n"
        "\n"
        "kernel void tda_ph_finalize(\n"
        "    device uint *betti_out [[buffer(0)]],\n"
        "    device uint *pcounts_out [[buffer(1)]],\n"
        "    device TdaStat *stat [[buffer(2)]],\n"
        "    device uint *sum_out [[buffer(3)]],\n"
        "    constant TdaPhP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (lid != 0u) return;\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    uint p0 = atomic_load_explicit(&stat->pair_counts[0], memory_order_relaxed);\n"
        "    uint p1 = atomic_load_explicit(&stat->pair_counts[1], memory_order_relaxed);\n"
        "    uint p2 = atomic_load_explicit(&stat->pair_counts[2], memory_order_relaxed);\n"
        "    uint b0 = P.V - p0;\n"
        "    uint b1 = (P.E - p0) - p1;\n"
        "    uint b2 = (P.F - p1) - p2;\n"
        "    uint b3 = P.T - p2;\n"
        "    atomic_store_explicit(&stat->counts[0], b0, memory_order_relaxed);\n"
        "    atomic_store_explicit(&stat->counts[1], b1, memory_order_relaxed);\n"
        "    atomic_store_explicit(&stat->counts[2], b2, memory_order_relaxed);\n"
        "    atomic_store_explicit(&stat->counts[3], b3, memory_order_relaxed);\n"
        "    float euler = float(int(b0) - int(b1) + int(b2) - int(b3));\n"
        "    stat->aux = euler;\n"
        "    if (fl == 0u) {\n"
        "        betti_out[0] = b0; betti_out[1] = b1; betti_out[2] = b2;\n"
        "        pcounts_out[0] = p0; pcounts_out[1] = p1; pcounts_out[2] = p2;\n"
        "    }\n"
        "    if (P.has_sum != 0u) {\n"
        "        write_summary(sum_out, fl, float(p0 + p1 + p2), euler, 0.0f,\n"
        "                      b0, b1, b2, b3, p0, p1, p2);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 4. 2D/3D Cubical Discrete Morse Persistence ----------------\n"
        "struct TdaCubP {\n"
        "    uint nx, ny, nz;\n"
        "    uint max_h0, max_h1, max_h2;\n"
        "    uint has_h0, has_h1, has_h2;\n"
        "    float min_pers;\n"
        "    uint has_sum, max_crit_cap;\n"
        "};\n"
        "struct CubCrit { float val; uint vid; uint xyz_m; uint extra; };\n"
        "\n"
        "constant int8_t k_dx[27] = {-1,0,1,-1,0,1,-1,0,1, -1,0,1,-1,0,1,-1,0,1, -1,0,1,-1,0,1,-1,0,1};\n"
        "constant int8_t k_dy[27] = {-1,-1,-1,0,0,0,1,1,1, -1,-1,-1,0,0,0,1,1,1, -1,-1,-1,0,0,0,1,1,1};\n"
        "constant int8_t k_dz[27] = {-1,-1,-1,-1,-1,-1,-1,-1,-1, 0,0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,1};\n"
        "constant uint8_t k_dim[27] = {3,2,3,2,1,2,3,2,3, 2,1,2,1,0,1,2,1,2, 3,2,3,2,1,2,3,2,3};\n"
        "constant uint8_t k_d2m[6] = {12, 14, 10, 16, 4, 22};\n"
        "\n"
        "static inline uint lm(int sx, int sy, int sz) {\n"
        "    return uint((sz + 1) * 9 + (sy + 1) * 3 + (sx + 1));\n"
        "}\n"
        "static inline uint cf_mask(uint m) {\n"
        "    int sx = k_dx[m], sy = k_dy[m], sz = k_dz[m];\n"
        "    uint fm = 0u;\n"
        "    if (sx != 0) fm |= 1u << lm(0, sy, sz);\n"
        "    if (sy != 0) fm |= 1u << lm(sx, 0, sz);\n"
        "    if (sz != 0) fm |= 1u << lm(sx, sy, 0);\n"
        "    return fm;\n"
        "}\n"
        "static inline uint cc_mask(uint m) {\n"
        "    int sx = k_dx[m], sy = k_dy[m], sz = k_dz[m];\n"
        "    uint cm = 0u;\n"
        "    if (sx == 0) { cm |= (1u << lm(-1, sy, sz)) | (1u << lm(1, sy, sz)); }\n"
        "    if (sy == 0) { cm |= (1u << lm(sx, -1, sz)) | (1u << lm(sx, 1, sz)); }\n"
        "    if (sz == 0) { cm |= (1u << lm(sx, sy, -1)) | (1u << lm(sx, sy, 1)); }\n"
        "    return cm;\n"
        "}\n"
        "static inline uint m_dir6(uint m) {\n"
        "    if (m == 12u) return 0u; if (m == 14u) return 1u;\n"
        "    if (m == 10u) return 2u; if (m == 16u) return 3u;\n"
        "    if (m == 4u) return 4u;  if (m == 22u) return 5u;\n"
        "    return 6u;\n"
        "}\n"
        "\n"
        "kernel void tda_cub_validate(\n"
        "    device const float *field [[buffer(0)]],\n"
        "    device TdaStat *stat [[buffer(1)]],\n"
        "    constant TdaCubP &P [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = P.nx * P.ny * P.nz;\n"
        "    uint base = gid * 4u, fl = 0u;\n"
        "    for (uint k = 0u; k < 4u && base + k < n; k++) {\n"
        "        if (!isfinite(field[base + k])) fl |= TDA_ST_NONFINITE;\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Halo-tiled exact Robins-Wood-Sheppard ProcessLowerStars (8x8x4 = 256 threads/TG)\n"
        "kernel void tda_cub_rws(\n"
        "    device const float *field [[buffer(0)]],\n"
        "    device uchar *steep_dir [[buffer(1)]],\n"
        "    device uchar *dual_dir [[buffer(2)]],\n"
        "    device uint *pair_1to2 [[buffer(3)]],\n"
        "    device CubCrit *crit0 [[buffer(4)]],\n"
        "    device CubCrit *crit1 [[buffer(5)]],\n"
        "    device CubCrit *crit2 [[buffer(6)]],\n"
        "    device CubCrit *crit3 [[buffer(7)]],\n"
        "    device TdaStat *stat [[buffer(8)]],\n"
        "    constant TdaCubP &P [[buffer(9)]],\n"
        "    uint3 lid [[thread_position_in_threadgroup]],\n"
        "    uint3 bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz;\n"
        "    uint plane = nx * ny;\n"
        "    // 10x10x6 halo tile in TG SRAM (2.4 KiB -> 1 global read per interior voxel!)\n"
        "    threadgroup float tile[6][10][10];\n"
        "    uint tlin = (lid.z * 8u + lid.y) * 8u + lid.x;\n"
        "    int bx0 = int(bid.x * 8u) - 1, by0 = int(bid.y * 8u) - 1, bz0 = int(bid.z * 4u) - 1;\n"
        "    for (uint i = tlin; i < 600u; i += 256u) {\n"
        "        uint tz = i / 100u, rem = i - tz * 100u, ty = rem / 10u, tx = rem - ty * 10u;\n"
        "        int gx = bx0 + int(tx), gy = by0 + int(ty), gz = bz0 + int(tz);\n"
        "        float v = 0.0f;\n"
        "        if (gx >= 0 && gx < int(nx) && gy >= 0 && gy < int(ny) && gz >= 0 && gz < int(nz)) {\n"
        "            v = field[uint(gz) * plane + uint(gy) * nx + uint(gx)];\n"
        "        }\n"
        "        tile[tz][ty][tx] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint x = bid.x * 8u + lid.x;\n"
        "    uint y = bid.y * 8u + lid.y;\n"
        "    uint z = bid.z * 4u + lid.z;\n"
        "    uint lc0 = 0u, lc1 = 0u, lc2 = 0u, lc3 = 0u;\n"
        "    if (x < nx && y < ny && z < nz) {\n"
        "        uint vid = z * plane + y * nx + x;\n"
        "        int lx = int(lid.x) + 1, ly = int(lid.y) + 1, lz = int(lid.z) + 1;\n"
        "        float fv = tile[lz][ly][lx];\n"
        "        uint lower_nb = (1u << 13);\n"
        "        uchar pair_of[27];\n"
        "        for (uint nb = 0u; nb < 27u; nb++) {\n"
        "            pair_of[nb] = 255u;\n"
        "            if (nb == 13u) continue;\n"
        "            int dx = int(k_dx[nb]), dy = int(k_dy[nb]), dz = int(k_dz[nb]);\n"
        "            int ix = int(x) + dx, iy = int(y) + dy, iz = int(z) + dz;\n"
        "            if (ix < 0 || ix >= int(nx) || iy < 0 || iy >= int(ny) || iz < 0 || iz >= int(nz)) continue;\n"
        "            uint nid = uint(int(vid) + dx + dy * int(nx) + dz * int(plane));\n"
        "            float nf = tile[lz + dz][ly + dy][lx + dx];\n"
        "            if (nf < fv || (nf == fv && nid < vid)) lower_nb |= (1u << nb);\n"
        "        }\n"
        "        uint in_L = (1u << 13);\n"
        "        for (uint m = 0u; m < 27u; m++) {\n"
        "            if (m == 13u) continue;\n"
        "            int sx = k_dx[m], sy = k_dy[m], sz = k_dz[m];\n"
        "            uint req = (1u << m);\n"
        "            if (sx != 0 && sy != 0) req |= (1u << lm(sx,0,0)) | (1u << lm(0,sy,0));\n"
        "            if (sx != 0 && sz != 0) req |= (1u << lm(sx,0,0)) | (1u << lm(0,0,sz));\n"
        "            if (sy != 0 && sz != 0) req |= (1u << lm(0,sy,0)) | (1u << lm(0,0,sz));\n"
        "            if (sx != 0 && sy != 0 && sz != 0) req |= (1u << lm(sx,sy,0)) | (1u << lm(sx,0,sz)) | (1u << lm(0,sy,sz));\n"
        "            if ((lower_nb & req) == req) in_L |= (1u << m);\n"
        "        }\n"
        "        const uint emask = (1u<<12)|(1u<<14)|(1u<<10)|(1u<<16)|(1u<<4)|(1u<<22);\n"
        "        uint ledges = in_L & emask;\n"
        "        uint cm = 0u;\n"
        "        uchar sdir = 6u;\n"
        "        if (ledges == 0u) {\n"
        "            cm = (1u << 13);\n"
        "        } else {\n"
        "            uchar rk[27];\n"
        "            uint nbb = in_L & ~(1u << 13);\n"
        "            for (uint t1 = nbb; t1 != 0u; t1 &= t1 - 1u) {\n"
        "                uint a = ctz(t1); uchar r = 0u;\n"
        "                int dax = int(k_dx[a]), day = int(k_dy[a]), daz = int(k_dz[a]);\n"
        "                float fa = tile[lz + daz][ly + day][lx + dax];\n"
        "                uint ida = uint(int(vid) + dax + day * int(nx) + daz * int(plane));\n"
        "                for (uint t2 = nbb; t2 != 0u; t2 &= t2 - 1u) {\n"
        "                    uint b = ctz(t2);\n"
        "                    int dbx = int(k_dx[b]), dby = int(k_dy[b]), dbz = int(k_dz[b]);\n"
        "                    float fb = tile[lz + dbz][ly + dby][lx + dbx];\n"
        "                    uint idb = uint(int(vid) + dbx + dby * int(nx) + dbz * int(plane));\n"
        "                    if (fb < fa || (fb == fa && idb < ida)) r++;\n"
        "                }\n"
        "                rk[a] = r;\n"
        "            }\n"
        "            uint key[27]; key[13] = 0u;\n"
        "            for (uint t1 = in_L & ~(1u << 13); t1 != 0u; t1 &= t1 - 1u) {\n"
        "                uint m = ctz(t1); uint dm = k_dim[m];\n"
        "                if (dm == 1u) key[m] = (uint(rk[m] + 1u) << 20) | 1u;\n"
        "                else if (dm == 2u) {\n"
        "                    int sx = k_dx[m], sy = k_dy[m], sz = k_dz[m];\n"
        "                    uint r0 = rk[m], r1, r2;\n"
        "                    if (sx == 0) { r1 = rk[lm(0,sy,0)]; r2 = rk[lm(0,0,sz)]; }\n"
        "                    else if (sy == 0) { r1 = rk[lm(sx,0,0)]; r2 = rk[lm(0,0,sz)]; }\n"
        "                    else { r1 = rk[lm(sx,0,0)]; r2 = rk[lm(0,sy,0)]; }\n"
        "                    if (r0 < r1) { uint t = r0; r0 = r1; r1 = t; }\n"
        "                    if (r1 < r2) { uint t = r1; r1 = r2; r2 = t; }\n"
        "                    if (r0 < r1) { uint t = r0; r0 = r1; r1 = t; }\n"
        "                    key[m] = ((r0+1u)<<20) | ((r1+1u)<<15) | ((r2+1u)<<10) | 2u;\n"
        "                } else {\n"
        "                    int sx = k_dx[m], sy = k_dy[m], sz = k_dz[m];\n"
        "                    uint vs[7] = {rk[m], rk[lm(sx,sy,0)], rk[lm(sx,0,sz)], rk[lm(0,sy,sz)],\n"
        "                                  rk[lm(sx,0,0)], rk[lm(0,sy,0)], rk[lm(0,0,sz)]};\n"
        "                    for (uint a = 0u; a < 4u; a++) {\n"
        "                        for (uint b = a + 1u; b < 7u; b++) {\n"
        "                            if (vs[b] > vs[a]) { uint t = vs[a]; vs[a] = vs[b]; vs[b] = t; }\n"
        "                        }\n"
        "                    }\n"
        "                    key[m] = ((vs[0]+1u)<<20)|((vs[1]+1u)<<15)|((vs[2]+1u)<<10)|((vs[3]+1u)<<5)|3u;\n"
        "                }\n"
        "            }\n"
        "            uint delta = 0u, bk = TDA_NONE;\n"
        "            for (uint t1 = ledges; t1 != 0u; t1 &= t1 - 1u) {\n"
        "                uint e = ctz(t1); if (key[e] < bk) { bk = key[e]; delta = e; }\n"
        "            }\n"
        "            uint res = (1u << 13) | (1u << delta);\n"
        "            pair_of[13] = uchar(delta); pair_of[delta] = 13u;\n"
        "            sdir = uchar(m_dir6(delta));\n"
        "            uint pq0 = ledges & ~(1u << delta), pq1 = 0u;\n"
        "            for (uint t1 = cc_mask(delta) & in_L; t1 != 0u; t1 &= t1 - 1u) {\n"
        "                uint b = ctz(t1);\n"
        "                if (popcount(cf_mask(b) & in_L & ~res) == 1u) pq1 |= (1u << b);\n"
        "            }\n"
        "            while ((pq1 | pq0) != 0u) {\n"
        "                while (pq1 != 0u) {\n"
        "                    uint al = 0u, ak = TDA_NONE;\n"
        "                    for (uint t1 = pq1; t1 != 0u; t1 &= t1 - 1u) {\n"
        "                        uint c = ctz(t1); if (key[c] < ak) { ak = key[c]; al = c; }\n"
        "                    }\n"
        "                    pq1 &= ~(1u << al);\n"
        "                    if ((res & (1u << al)) != 0u) continue;\n"
        "                    uint unp = cf_mask(al) & in_L & ~res;\n"
        "                    uint cnt = popcount(unp);\n"
        "                    if (cnt == 0u) pq0 |= (1u << al);\n"
        "                    else if (cnt == 1u) {\n"
        "                        uint tau = ctz(unp);\n"
        "                        res |= (1u << tau) | (1u << al);\n"
        "                        pq0 &= ~(1u << tau);\n"
        "                        pair_of[tau] = uchar(al); pair_of[al] = uchar(tau);\n"
        "                        uint cofs = (cc_mask(tau) | cc_mask(al)) & in_L & ~res;\n"
        "                        for (uint t1 = cofs; t1 != 0u; t1 &= t1 - 1u) {\n"
        "                            uint b = ctz(t1);\n"
        "                            if (popcount(cf_mask(b) & in_L & ~res) == 1u) pq1 |= (1u << b);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                if (pq0 != 0u) {\n"
        "                    uint ga = 0u, gk = TDA_NONE;\n"
        "                    for (uint t1 = pq0; t1 != 0u; t1 &= t1 - 1u) {\n"
        "                        uint c = ctz(t1); if (key[c] < gk) { gk = key[c]; ga = c; }\n"
        "                    }\n"
        "                    pq0 &= ~(1u << ga);\n"
        "                    if ((res & (1u << ga)) != 0u) continue;\n"
        "                    res |= (1u << ga); cm |= (1u << ga);\n"
        "                    uint cofs = cc_mask(ga) & in_L & ~res;\n"
        "                    for (uint t1 = cofs; t1 != 0u; t1 &= t1 - 1u) {\n"
        "                        uint b = ctz(t1);\n"
        "                        if (popcount(cf_mask(b) & in_L & ~res) == 1u) pq1 |= (1u << b);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        steep_dir[vid] = sdir;\n"
        "        uint cap = P.max_crit_cap;\n"
        "        for (uint t1 = cm; t1 != 0u; t1 &= t1 - 1u) {\n"
        "            uint m = ctz(t1); uint dm = k_dim[m];\n"
        "            uint packed = (x & 511u) | ((y & 511u) << 9) | ((z & 511u) << 18) | (m << 27);\n"
        "            CubCrit rec = {fv, vid, packed, 0u};\n"
        "            if (dm == 0u) {\n"
        "                uint idx = atomic_fetch_add_explicit(&stat->counts[0], 1u, memory_order_relaxed);\n"
        "                if (idx < cap) crit0[idx] = rec;\n"
        "                else atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "                lc0++;\n"
        "            } else if (dm == 1u) {\n"
        "                uint idx = atomic_fetch_add_explicit(&stat->counts[1], 1u, memory_order_relaxed);\n"
        "                if (idx < cap) crit1[idx] = rec;\n"
        "                else atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "                lc1++;\n"
        "            } else if (dm == 2u) {\n"
        "                uint idx = atomic_fetch_add_explicit(&stat->counts[2], 1u, memory_order_relaxed);\n"
        "                if (idx < cap) crit2[idx] = rec;\n"
        "                else atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "                lc2++;\n"
        "            } else {\n"
        "                uint idx = atomic_fetch_add_explicit(&stat->counts[3], 1u, memory_order_relaxed);\n"
        "                if (idx < cap) crit3[idx] = rec;\n"
        "                else atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "                lc3++;\n"
        "            }\n"
        "        }\n"
        "        if (nz == 1u && P.has_h1 != 0u) {\n"
        "            const uint m2s[4] = {9u, 11u, 15u, 17u};\n"
        "            for (uint qi = 0u; qi < 4u; qi++) {\n"
        "                uint m = m2s[qi];\n"
        "                if ((cm & (1u << m)) == 0u && pair_of[m] == 255u) continue;\n"
        "                int sx = k_dx[m], sy = k_dy[m];\n"
        "                uint cx = sx < 0 ? x - 1u : x, cy = sy < 0 ? y - 1u : y;\n"
        "                uint cid = cy * (nx - 1u) + cx;\n"
        "                if ((cm & (1u << m)) != 0u) dual_dir[cid] = 6u;\n"
        "                else {\n"
        "                    uint p1 = pair_of[m];\n"
        "                    dual_dir[cid] = uchar((k_dx[p1] != 0) ? (sy > 0 ? 2u : 3u) : (sx > 0 ? 0u : 1u));\n"
        "                }\n"
        "            }\n"
        "        } else if (nz >= 2u && P.has_h2 != 0u) {\n"
        "            const uint m3s[8] = {0u, 2u, 6u, 8u, 18u, 20u, 24u, 26u};\n"
        "            for (uint qi = 0u; qi < 8u; qi++) {\n"
        "                uint m = m3s[qi];\n"
        "                if ((cm & (1u << m)) == 0u && pair_of[m] == 255u) continue;\n"
        "                int sx = k_dx[m], sy = k_dy[m], sz = k_dz[m];\n"
        "                uint cx = sx < 0 ? x - 1u : x, cy = sy < 0 ? y - 1u : y, cz = sz < 0 ? z - 1u : z;\n"
        "                uint cid = (cz * (ny - 1u) + cy) * (nx - 1u) + cx;\n"
        "                if ((cm & (1u << m)) != 0u) dual_dir[cid] = 6u;\n"
        "                else {\n"
        "                    uint p2 = pair_of[m];\n"
        "                    uchar d = (k_dx[p2] == 0) ? uchar(sx > 0 ? 0u : 1u) :\n"
        "                              ((k_dy[p2] == 0) ? uchar(sy > 0 ? 2u : 3u) : uchar(sz > 0 ? 4u : 5u));\n"
        "                    dual_dir[cid] = d;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (nz >= 2u && P.has_h1 != 0u) {\n"
        "            for (uint di = 0u; di < 6u; di++) {\n"
        "                uint m1 = k_d2m[di]; uchar p = pair_of[m1];\n"
        "                if (p != 255u && k_dim[p] == 2u) {\n"
        "                    int sx = k_dx[m1], sy = k_dy[m1], sz = k_dz[m1];\n"
        "                    uint ex = sx < 0 ? x - 1u : x, ey = sy < 0 ? y - 1u : y, ez = sz < 0 ? z - 1u : z;\n"
        "                    uint ax = sx != 0 ? 0u : (sy != 0 ? 1u : 2u);\n"
        "                    uint eid = ((ez * ny + ey) * nx + ex) * 3u + ax;\n"
        "                    int fx = k_dx[p], fy = k_dy[p], fz = k_dz[p];\n"
        "                    uint gx = fx < 0 ? x - 1u : x, gy = fy < 0 ? y - 1u : y, gz = fz < 0 ? z - 1u : z;\n"
        "                    uint nax = fx == 0 ? 0u : (fy == 0 ? 1u : 2u);\n"
        "                    uint fid = ((gz * ny + gy) * nx + gx) * 3u + nax;\n"
        "                    pair_1to2[eid] = fid;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    (void)lc0; (void)lc1; (void)lc2; (void)lc3;\n"
        "}\n"
        "\n"
        "// Parallel steepest-descent trace for all critical 1-cells -> endpoints (m0_vid, m1_vid)\n"
        "kernel void tda_cub_trace_h0(\n"
        "    device const uchar *steep_dir [[buffer(0)]],\n"
        "    device const CubCrit *crit0 [[buffer(1)]],\n"
        "    device const CubCrit *crit1 [[buffer(2)]],\n"
        "    device uint *vid_to_c0 [[buffer(3)]],\n"
        "    device uint2 *edge_ends [[buffer(4)]],\n"
        "    device const TdaStat *stat [[buffer(5)]],\n"
        "    constant TdaCubP &P [[buffer(6)]],\n"
        "    constant uint &phase [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (phase == 0u) {\n"
        "        uint c0 = atomic_load_explicit(&stat->counts[0], memory_order_relaxed);\n"
        "        if (gid < c0) vid_to_c0[crit0[gid].vid] = gid;\n"
        "        return;\n"
        "    }\n"
        "    uint c1 = atomic_load_explicit(&stat->counts[1], memory_order_relaxed);\n"
        "    if (gid >= c1) return;\n"
        "    uint nx = P.nx, plane = P.nx * P.ny;\n"
        "    CubCrit r = crit1[gid];\n"
        "    uint x = r.xyz_m & 511u, y = (r.xyz_m >> 9) & 511u, z = (r.xyz_m >> 18) & 511u, m = r.xyz_m >> 27;\n"
        "    uint v0 = r.vid;\n"
        "    uint v1 = uint(int(z) + int(k_dz[m])) * plane + uint(int(y) + int(k_dy[m])) * nx + uint(int(x) + int(k_dx[m]));\n"
        "    uint max_steps = P.nx * P.ny * P.nz;\n"
        "    for (uint s = 0u; s < max_steps; s++) {\n"
        "        uchar d = steep_dir[v0]; if (d >= 6u) break;\n"
        "        if (d == 0u) v0 -= 1u; else if (d == 1u) v0 += 1u;\n"
        "        else if (d == 2u) v0 -= nx; else if (d == 3u) v0 += nx;\n"
        "        else if (d == 4u) v0 -= plane; else v0 += plane;\n"
        "    }\n"
        "    for (uint s = 0u; s < max_steps; s++) {\n"
        "        uchar d = steep_dir[v1]; if (d >= 6u) break;\n"
        "        if (d == 0u) v1 -= 1u; else if (d == 1u) v1 += 1u;\n"
        "        else if (d == 2u) v1 -= nx; else if (d == 3u) v1 += nx;\n"
        "        else if (d == 4u) v1 -= plane; else v1 += plane;\n"
        "    }\n"
        "    edge_ends[gid] = uint2(vid_to_c0[v0], vid_to_c0[v1]);\n"
        "}\n"
        "\n"
        "// Parallel dual co-gradient trace (2D H1 or 3D H2)\n"
        "static inline uint dev_trace_dual(device const uchar *dd, uint cx, uint cy, uint cz,\n"
        "                                  uint dnx, uint dny, uint dnz) {\n"
        "    uint dp = dnx * dny;\n"
        "    uint max_steps = dp * dnz;\n"
        "    for (uint s = 0u; s < max_steps; s++) {\n"
        "        uint cid = cz * dp + cy * dnx + cx;\n"
        "        uchar d = dd[cid]; if (d >= 6u) return cid;\n"
        "        if (d == 0u) { if (cx == 0u) return TDA_NONE; cx--; }\n"
        "        else if (d == 1u) { if (cx + 1u >= dnx) return TDA_NONE; cx++; }\n"
        "        else if (d == 2u) { if (cy == 0u) return TDA_NONE; cy--; }\n"
        "        else if (d == 3u) { if (cy + 1u >= dny) return TDA_NONE; cy++; }\n"
        "        else if (d == 4u) { if (cz == 0u) return TDA_NONE; cz--; }\n"
        "        else { if (cz + 1u >= dnz) return TDA_NONE; cz++; }\n"
        "    }\n"
        "    return TDA_NONE;\n"
        "}\n"
        "\n"
        "kernel void tda_cub_trace_dual(\n"
        "    device const uchar *dual_dir [[buffer(0)]],\n"
        "    device const CubCrit *crit_top [[buffer(1)]],\n"
        "    device const CubCrit *crit_sep [[buffer(2)]],\n"
        "    device uint *cid_to_top [[buffer(3)]],\n"
        "    device uint2 *dual_ends [[buffer(4)]],\n"
        "    device const TdaStat *stat [[buffer(5)]],\n"
        "    constant TdaCubP &P [[buffer(6)]],\n"
        "    constant uint &phase [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    bool is2d = (P.nz == 1u);\n"
        "    uint dnx = P.nx - 1u, dny = P.ny - 1u, dnz = is2d ? 1u : (P.nz - 1u);\n"
        "    uint n_top = atomic_load_explicit(&stat->counts[is2d ? 2 : 3], memory_order_relaxed);\n"
        "    if (phase == 0u) {\n"
        "        if (gid >= n_top) return;\n"
        "        CubCrit r = crit_top[gid];\n"
        "        uint x = r.xyz_m & 511u, y = (r.xyz_m >> 9) & 511u, z = (r.xyz_m >> 18) & 511u, m = r.xyz_m >> 27;\n"
        "        uint cx = k_dx[m] < 0 ? x - 1u : x, cy = k_dy[m] < 0 ? y - 1u : y, cz = k_dz[m] < 0 ? z - 1u : z;\n"
        "        cid_to_top[(cz * dny + cy) * dnx + cx] = gid;\n"
        "        return;\n"
        "    }\n"
        "    uint n_sep = atomic_load_explicit(&stat->counts[is2d ? 1 : 2], memory_order_relaxed);\n"
        "    if (gid >= n_sep) return;\n"
        "    CubCrit r = crit_sep[gid];\n"
        "    uint x = r.xyz_m & 511u, y = (r.xyz_m >> 9) & 511u, z = (r.xyz_m >> 18) & 511u, m = r.xyz_m >> 27;\n"
        "    int sx = k_dx[m], sy = k_dy[m], sz = k_dz[m];\n"
        "    uint fx = sx < 0 ? x - 1u : x, fy = sy < 0 ? y - 1u : y, fz = sz < 0 ? z - 1u : z;\n"
        "    uint q0 = n_top, q1 = n_top;\n"
        "    if (is2d) {\n"
        "        if (sx != 0) {\n"
        "            if (fy > 0u) { uint t = dev_trace_dual(dual_dir, fx, fy - 1u, 0u, dnx, dny, 1u); q0 = t == TDA_NONE ? n_top : cid_to_top[t]; }\n"
        "            if (fy < dny) { uint t = dev_trace_dual(dual_dir, fx, fy, 0u, dnx, dny, 1u); q1 = t == TDA_NONE ? n_top : cid_to_top[t]; }\n"
        "        } else {\n"
        "            if (fx > 0u) { uint t = dev_trace_dual(dual_dir, fx - 1u, fy, 0u, dnx, dny, 1u); q0 = t == TDA_NONE ? n_top : cid_to_top[t]; }\n"
        "            if (fx < dnx) { uint t = dev_trace_dual(dual_dir, fx, fy, 0u, dnx, dny, 1u); q1 = t == TDA_NONE ? n_top : cid_to_top[t]; }\n"
        "        }\n"
        "    } else {\n"
        "        if (sx == 0) {\n"
        "            if (fx > 0u) { uint t = dev_trace_dual(dual_dir, fx - 1u, fy, fz, dnx, dny, dnz); q0 = t == TDA_NONE ? n_top : cid_to_top[t]; }\n"
        "            if (fx < dnx) { uint t = dev_trace_dual(dual_dir, fx, fy, fz, dnx, dny, dnz); q1 = t == TDA_NONE ? n_top : cid_to_top[t]; }\n"
        "        } else if (sy == 0) {\n"
        "            if (fy > 0u) { uint t = dev_trace_dual(dual_dir, fx, fy - 1u, fz, dnx, dny, dnz); q0 = t == TDA_NONE ? n_top : cid_to_top[t]; }\n"
        "            if (fy < dny) { uint t = dev_trace_dual(dual_dir, fx, fy, fz, dnx, dny, dnz); q1 = t == TDA_NONE ? n_top : cid_to_top[t]; }\n"
        "        } else {\n"
        "            if (fz > 0u) { uint t = dev_trace_dual(dual_dir, fx, fy, fz - 1u, dnx, dny, dnz); q0 = t == TDA_NONE ? n_top : cid_to_top[t]; }\n"
        "            if (fz < dnz) { uint t = dev_trace_dual(dual_dir, fx, fy, fz, dnx, dny, dnz); q1 = t == TDA_NONE ? n_top : cid_to_top[t]; }\n"
        "        }\n"
        "    }\n"
        "    dual_ends[gid] = uint2(q0, q1);\n"
        "}\n"
        "\n"
        "// Bitonic sort helper on device arrays + exact elder-rule UF on sparse critical complex\n"
        "static inline bool cub_crit_lt(CubCrit a, CubCrit b) {\n"
        "    if (a.val != b.val) return a.val < b.val;\n"
        "    if (a.vid != b.vid) return a.vid < b.vid;\n"
        "    return (a.xyz_m >> 27) < (b.xyz_m >> 27);\n"
        "}\n"
        "\n"
        "// Single-TG parallel bitonic sort of indices [0..n) + exact UF & bar sort\n"
        "kernel void tda_cub_uf_solve(\n"
        "    device const CubCrit *nodes [[buffer(0)]],\n"
        "    device const CubCrit *edges [[buffer(1)]],\n"
        "    device const uint2 *edge_ends [[buffer(2)]],\n"
        "    device uint *ord_idx [[buffer(3)]],\n"
        "    device uint *par [[buffer(4)]],\n"
        "    device float2 *bars_tmp [[buffer(5)]],\n"
        "    device float2 *pairs_out [[buffer(6)]],\n"
        "    device TdaStat *stat [[buffer(7)]],\n"
        "    constant TdaCubP &P [[buffer(8)]],\n"
        "    constant uint4 &mode [[buffer(9)]], // {node_dim, edge_dim, pair_dim, is_dual}\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint nn = atomic_load_explicit(&stat->counts[mode.x], memory_order_relaxed);\n"
        "    uint ne = atomic_load_explicit(&stat->counts[mode.y], memory_order_relaxed);\n"
        "    bool is_dual = (mode.w != 0u);\n"
        "    uint has_out = (mode.z == 0u) ? P.has_h0 : ((mode.z == 1u) ? P.has_h1 : P.has_h2);\n"
        "    uint max_out = (mode.z == 0u) ? P.max_h0 : ((mode.z == 1u) ? P.max_h1 : P.max_h2);\n"
        "    if ((is_dual && nn == 0u) || (!is_dual && nn <= 1u) || ne == 0u) {\n"
        "        if (lid == 0u) atomic_store_explicit(&stat->pair_counts[mode.z], 0u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    for (uint i = lid; i < ne; i += 256u) ord_idx[i] = i;\n"
        "    for (uint i = lid; i <= nn; i += 256u) par[i] = i;\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    // Exact parallel Batcher odd-even mergesort of critical edge indices\n"
        "    for (uint p = 1u; p < ne; p <<= 1u) {\n"
        "        uint mask = ~(2u * p - 1u);\n"
        "        for (uint k = p; k >= 1u; k >>= 1u) {\n"
        "            uint off = (k == p) ? 0u : k;\n"
        "            for (uint i = off + lid; i + k < ne; i += 256u) {\n"
        "                if ((((i - off) & k) == 0u) && ((i & mask) == ((i + k) & mask))) {\n"
        "                    uint j = i + k;\n"
        "                    uint ia = ord_idx[i], ib = ord_idx[j];\n"
        "                    bool gt = is_dual ? cub_crit_lt(edges[ia], edges[ib])\n"
        "                                      : cub_crit_lt(edges[ib], edges[ia]);\n"
        "                    if (gt) { ord_idx[i] = ib; ord_idx[j] = ia; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "    threadgroup uint sh_nb[1];\n"
        "    if (lid == 0u) {\n"
        "        uint nb = 0u;\n"
        "        for (uint s = 0u; s < ne; s++) {\n"
        "            uint e = ord_idx[s];\n"
        "            uint2 ab = edge_ends[e];\n"
        "            uint r0 = dev_uf_find(par, ab.x);\n"
        "            uint r1 = dev_uf_find(par, ab.y);\n"
        "            if (r0 == r1) continue;\n"
        "            bool r0_old;\n"
        "            if (is_dual) {\n"
        "                if (r0 == nn) r0_old = true;\n"
        "                else if (r1 == nn) r0_old = false;\n"
        "                else r0_old = cub_crit_lt(nodes[r1], nodes[r0]);\n"
        "            } else {\n"
        "                r0_old = cub_crit_lt(nodes[r0], nodes[r1]);\n"
        "            }\n"
        "            uint old_r = r0_old ? r0 : r1;\n"
        "            uint yng_r = r0_old ? r1 : r0;\n"
        "            par[yng_r] = old_r;\n"
        "            float b = is_dual ? edges[e].val : nodes[yng_r].val;\n"
        "            float d = is_dual ? nodes[yng_r].val : edges[e].val;\n"
        "            float hp = 0.5f * d - 0.5f * b;\n"
        "            if ((P.min_pers == 0.0f && d > b) || (P.min_pers > 0.0f && hp >= 0.5f * P.min_pers)) {\n"
        "                bars_tmp[nb++] = float2(b, d);\n"
        "            }\n"
        "        }\n"
        "        sh_nb[0] = nb;\n"
        "        atomic_store_explicit(&stat->pair_counts[mode.z], nb, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    uint nb = sh_nb[0];\n"
        "    if (nb == 0u) return;\n"
        "    // Sort bars ascending by (death, birth) via exact odd-even mergesort\n"
        "    for (uint p = 1u; p < nb; p <<= 1u) {\n"
        "        uint mask = ~(2u * p - 1u);\n"
        "        for (uint k = p; k >= 1u; k >>= 1u) {\n"
        "            uint off = (k == p) ? 0u : k;\n"
        "            for (uint i = off + lid; i + k < nb; i += 256u) {\n"
        "                if ((((i - off) & k) == 0u) && ((i & mask) == ((i + k) & mask))) {\n"
        "                    uint j = i + k;\n"
        "                    float2 a = bars_tmp[i], b = bars_tmp[j];\n"
        "                    bool gt = (a.y != b.y) ? (a.y > b.y) : (a.x > b.x);\n"
        "                    if (gt) { bars_tmp[i] = b; bars_tmp[j] = a; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "    if (has_out != 0u) {\n"
        "        if (nb > max_out) {\n"
        "            if (lid == 0u) atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_RANGE, memory_order_relaxed);\n"
        "        } else {\n"
        "            for (uint i = lid; i < nb; i += 256u) pairs_out[i] = bars_tmp[i];\n"
        "        }\n"
        "    }\n"
        "    if (mode.z == 0u) {\n"
        "        float lsum = 0.0f, lpk = 0.0f; TdaSsq lsq = {0.0f, 0.0f};\n"
        "        for (uint i = lid; i < nb; i += 256u) {\n"
        "            float p = bars_tmp[i].y - bars_tmp[i].x;\n"
        "            lsum += p; lpk = max(lpk, p); lsq = ssq_add(lsq, p);\n"
        "        }\n"
        "        threadgroup float ts[256], tp[256]; threadgroup TdaSsq tq[256];\n"
        "        ts[lid] = lsum; tp[lid] = lpk; tq[lid] = lsq;\n"
        "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid < s) {\n"
        "                ts[lid] += ts[lid + s]; tp[lid] = max(tp[lid], tp[lid + s]);\n"
        "                tq[lid] = ssq_merge(tq[lid], tq[lid + s]);\n"
        "            }\n"
        "        }\n"
        "        if (lid == 0u) { stat->total = ts[0]; stat->peak = tp[0]; stat->ssq = tq[0]; }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_cub_finalize(\n"
        "    device uint *crit_out [[buffer(0)]],\n"
        "    device uint *pair_out [[buffer(1)]],\n"
        "    device TdaStat *stat [[buffer(2)]],\n"
        "    device uint *sum_out [[buffer(3)]],\n"
        "    constant TdaCubP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (lid != 0u) return;\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    uint c0 = atomic_load_explicit(&stat->counts[0], memory_order_relaxed);\n"
        "    uint c1 = atomic_load_explicit(&stat->counts[1], memory_order_relaxed);\n"
        "    uint c2 = atomic_load_explicit(&stat->counts[2], memory_order_relaxed);\n"
        "    uint c3 = atomic_load_explicit(&stat->counts[3], memory_order_relaxed);\n"
        "    uint p0 = atomic_load_explicit(&stat->pair_counts[0], memory_order_relaxed);\n"
        "    uint p1 = atomic_load_explicit(&stat->pair_counts[1], memory_order_relaxed);\n"
        "    uint p2 = atomic_load_explicit(&stat->pair_counts[2], memory_order_relaxed);\n"
        "    float euler = float(int(c0) - int(c1) + int(c2) - int(c3));\n"
        "    stat->aux = euler;\n"
        "    if (fl == 0u) {\n"
        "        crit_out[0] = c0; crit_out[1] = c1; crit_out[2] = c2; crit_out[3] = c3;\n"
        "        pair_out[0] = p0; pair_out[1] = p1; pair_out[2] = p2;\n"
        "    }\n"
        "    if (P.has_sum != 0u) {\n"
        "        write_summary(sum_out, fl, stat->total, euler, stat->peak,\n"
        "                      c0, c1, c2, c3, p0, p1, p2);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 3:
// 3D Cubical H1 Morse Solver, Op 5 MMA Vectorize, Op 6 Simdgroup Diagram Dist
// ---------------------------------------------------------------------------

static NSString *tda_metal_source_part3(void)
{
    static const char src[] =
        "// Exact 3D Cubical H1 via Morse d_2 Heap Trace + F2 Reduction (single TG)\n"
        "struct M3Node { float fval; uint max_vid; uint fid; };\n"
        "static inline bool m3_gt(M3Node a, M3Node b) {\n"
        "    if (a.fval != b.fval) return a.fval > b.fval;\n"
        "    if (a.max_vid != b.max_vid) return a.max_vid > b.max_vid;\n"
        "    return a.fid > b.fid;\n"
        "}\n"
        "static inline M3Node dev_face_node(device const float *field, uint fid, uint nx, uint ny) {\n"
        "    uint nax = fid % 3u, base = fid / 3u, plane = nx * ny;\n"
        "    uint vs[4];\n"
        "    if (nax == 0u) { vs[0]=base; vs[1]=base+nx; vs[2]=base+plane; vs[3]=base+plane+nx; }\n"
        "    else if (nax == 1u) { vs[0]=base; vs[1]=base+1u; vs[2]=base+plane; vs[3]=base+plane+1u; }\n"
        "    else { vs[0]=base; vs[1]=base+1u; vs[2]=base+nx; vs[3]=base+nx+1u; }\n"
        "    float mf = field[vs[0]]; uint mv = vs[0];\n"
        "    for (uint i = 1u; i < 4u; i++) {\n"
        "        float f = field[vs[i]];\n"
        "        if (f > mf || (f == mf && vs[i] > mv)) { mf = f; mv = vs[i]; }\n"
        "    }\n"
        "    return {mf, mv, fid};\n"
        "}\n"
        "\n"
        "kernel void tda_cub_3d_h1_solve(\n"
        "    device const float *field [[buffer(0)]],\n"
        "    device const uint *pair_1to2 [[buffer(1)]],\n"
        "    device const CubCrit *crit1 [[buffer(2)]],\n"
        "    device const CubCrit *crit2 [[buffer(3)]],\n"
        "    device uint *e_to_c1 [[buffer(4)]],\n"
        "    device uint *ord1 [[buffer(5)]],\n"
        "    device uint *ord2 [[buffer(6)]],\n"
        "    device uint *piv_off_len [[buffer(7)]], // [0..c1): piv, [c1..c1+c2): off, [c1+c2..c1+2*c2): len\n"
        "    device uint *arena [[buffer(8)]],\n"
        "    device M3Node *heap [[buffer(9)]],\n"
        "    device float2 *bars_tmp [[buffer(10)]],\n"
        "    device float2 *h1_out [[buffer(11)]],\n"
        "    device TdaStat *stat [[buffer(12)]],\n"
        "    constant TdaCubP &P [[buffer(13)]],\n"
        "    constant uint2 &caps [[buffer(14)]], // {arena_cap, heap_cap}\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint c1 = atomic_load_explicit(&stat->counts[1], memory_order_relaxed);\n"
        "    uint c2 = atomic_load_explicit(&stat->counts[2], memory_order_relaxed);\n"
        "    if (c1 == 0u || c2 == 0u) {\n"
        "        if (lid == 0u) atomic_store_explicit(&stat->pair_counts[1], 0u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    uint nx = P.nx, ny = P.ny, plane = nx * ny;\n"
        "    for (uint i = lid; i < c1; i += 256u) { ord1[i] = i; piv_off_len[i] = TDA_NONE; }\n"
        "    for (uint i = lid; i < c2; i += 256u) { ord2[i] = i; piv_off_len[c1 + i] = 0u; piv_off_len[c1 + c2 + i] = 0u; }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    // Sort ord1 and ord2 ascending by (val, vid, m) via exact odd-even mergesort\n"
        "    for (uint p = 1u; p < c1; p <<= 1u) {\n"
        "        uint mask = ~(2u * p - 1u);\n"
        "        for (uint k = p; k >= 1u; k >>= 1u) {\n"
        "            uint off = (k == p) ? 0u : k;\n"
        "            for (uint i = off + lid; i + k < c1; i += 256u) {\n"
        "                if ((((i - off) & k) == 0u) && ((i & mask) == ((i + k) & mask))) {\n"
        "                    uint j = i + k;\n"
        "                    uint a = ord1[i], b = ord1[j];\n"
        "                    if (cub_crit_lt(crit1[b], crit1[a])) { ord1[i] = b; ord1[j] = a; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "    for (uint p = 1u; p < c2; p <<= 1u) {\n"
        "        uint mask = ~(2u * p - 1u);\n"
        "        for (uint k = p; k >= 1u; k >>= 1u) {\n"
        "            uint off = (k == p) ? 0u : k;\n"
        "            for (uint i = off + lid; i + k < c2; i += 256u) {\n"
        "                if ((((i - off) & k) == 0u) && ((i & mask) == ((i + k) & mask))) {\n"
        "                    uint j = i + k;\n"
        "                    uint a = ord2[i], b = ord2[j];\n"
        "                    if (cub_crit_lt(crit2[b], crit2[a])) { ord2[i] = b; ord2[j] = a; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "    for (uint s = lid; s < c1; s += 256u) {\n"
        "        CubCrit r = crit1[ord1[s]];\n"
        "        uint x = r.xyz_m & 511u, y = (r.xyz_m >> 9) & 511u, z = (r.xyz_m >> 18) & 511u, m = r.xyz_m >> 27;\n"
        "        int sx = k_dx[m], sy = k_dy[m], sz = k_dz[m];\n"
        "        uint ex = sx < 0 ? x - 1u : x, ey = sy < 0 ? y - 1u : y, ez = sz < 0 ? z - 1u : z;\n"
        "        uint ax = sx != 0 ? 0u : (sy != 0 ? 1u : 2u);\n"
        "        e_to_c1[((ez * ny + ey) * nx + ex) * 3u + ax] = s;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    threadgroup uint sh_nb[1];\n"
        "    if (lid == 0u) {\n"
        "        uint head = 0u, nb = 0u;\n"
        "        bool ovf = false;\n"
        "        uint hcap = caps.y, acap = caps.x;\n"
        "        device uint *piv = piv_off_len;\n"
        "        device uint *coff = piv_off_len + c1;\n"
        "        device uint *clen = piv_off_len + c1 + c2;\n"
        "        for (uint f = 0u; f < c2 && !ovf; f++) {\n"
        "            CubCrit r = crit2[ord2[f]];\n"
        "            uint x0 = r.xyz_m & 511u, y0 = (r.xyz_m >> 9) & 511u, z0 = (r.xyz_m >> 18) & 511u, m0 = r.xyz_m >> 27;\n"
        "            int sx = k_dx[m0], sy = k_dy[m0], sz = k_dz[m0];\n"
        "            uint fx = sx < 0 ? x0 - 1u : x0, fy = sy < 0 ? y0 - 1u : y0, fz = sz < 0 ? z0 - 1u : z0;\n"
        "            uint nax0 = sx == 0 ? 0u : (sy == 0 ? 1u : 2u);\n"
        "            uint fid0 = ((fz * ny + fy) * nx + fx) * 3u + nax0;\n"
        "            uint hsz = 0u;\n"
        "            heap[hsz++] = dev_face_node(field, fid0, nx, ny);\n"
        "            uint col_start = head, col_n = 0u;\n"
        "            while (hsz > 0u) {\n"
        "                M3Node top = heap[0];\n"
        "                hsz--;\n"
        "                if (hsz > 0u) {\n"
        "                    heap[0] = heap[hsz];\n"
        "                    uint i = 0u;\n"
        "                    for (;;) {\n"
        "                        uint l = (i << 1) + 1u, rr = l + 1u, bst = i;\n"
        "                        if (l < hsz && m3_gt(heap[l], heap[bst])) bst = l;\n"
        "                        if (rr < hsz && m3_gt(heap[rr], heap[bst])) bst = rr;\n"
        "                        if (bst == i) break;\n"
        "                        M3Node t = heap[i]; heap[i] = heap[bst]; heap[bst] = t; i = bst;\n"
        "                    }\n"
        "                }\n"
        "                uint parity = 1u;\n"
        "                while (hsz > 0u && heap[0].fid == top.fid) {\n"
        "                    hsz--;\n"
        "                    if (hsz > 0u) {\n"
        "                        heap[0] = heap[hsz];\n"
        "                        uint i = 0u;\n"
        "                        for (;;) {\n"
        "                            uint l = (i << 1) + 1u, rr = l + 1u, bst = i;\n"
        "                            if (l < hsz && m3_gt(heap[l], heap[bst])) bst = l;\n"
        "                            if (rr < hsz && m3_gt(heap[rr], heap[bst])) bst = rr;\n"
        "                            if (bst == i) break;\n"
        "                            M3Node t = heap[i]; heap[i] = heap[bst]; heap[bst] = t; i = bst;\n"
        "                        }\n"
        "                    }\n"
        "                    parity ^= 1u;\n"
        "                }\n"
        "                if (parity == 0u) continue;\n"
        "                uint nax = top.fid % 3u, base = top.fid / 3u;\n"
        "                uint z = base / plane, rem = base - z * plane, y = rem / nx, x = rem - y * nx;\n"
        "                uint be[4];\n"
        "                if (nax == 0u) {\n"
        "                    be[0]=((z*ny+y)*nx+x)*3u+1u; be[1]=(((z+1u)*ny+y)*nx+x)*3u+1u;\n"
        "                    be[2]=((z*ny+y)*nx+x)*3u+2u; be[3]=((z*ny+(y+1u))*nx+x)*3u+2u;\n"
        "                } else if (nax == 1u) {\n"
        "                    be[0]=((z*ny+y)*nx+x)*3u+0u; be[1]=(((z+1u)*ny+y)*nx+x)*3u+0u;\n"
        "                    be[2]=((z*ny+y)*nx+x)*3u+2u; be[3]=((z*ny+y)*nx+(x+1u))*3u+2u;\n"
        "                } else {\n"
        "                    be[0]=((z*ny+y)*nx+x)*3u+0u; be[1]=((z*ny+(y+1u))*nx+x)*3u+0u;\n"
        "                    be[2]=((z*ny+y)*nx+x)*3u+1u; be[3]=((z*ny+y)*nx+(x+1u))*3u+1u;\n"
        "                }\n"
        "                for (uint bi = 0u; bi < 4u && !ovf; bi++) {\n"
        "                    uint c1i = e_to_c1[be[bi]];\n"
        "                    if (c1i != TDA_NONE) {\n"
        "                        if (col_start + col_n >= acap) {\n"
        "                            atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "                            ovf = true; break;\n"
        "                        }\n"
        "                        arena[col_start + col_n++] = c1i;\n"
        "                    } else {\n"
        "                        uint nf = pair_1to2[be[bi]];\n"
        "                        if (nf != TDA_NONE && nf != top.fid) {\n"
        "                            if (hsz >= hcap) {\n"
        "                                atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "                                ovf = true; break;\n"
        "                            }\n"
        "                            uint idx = hsz++;\n"
        "                            heap[idx] = dev_face_node(field, nf, nx, ny);\n"
        "                            while (idx > 0u) {\n"
        "                                uint pp = (idx - 1u) >> 1;\n"
        "                                if (!m3_gt(heap[idx], heap[pp])) break;\n"
        "                                M3Node t = heap[idx]; heap[idx] = heap[pp]; heap[pp] = t; idx = pp;\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                if (ovf) break;\n"
        "            }\n"
        "            if (ovf) break;\n"
        "            // Insertion-sort + mod-2 dedup col_start..col_start+col_n\n"
        "            for (uint a = 1u; a < col_n; a++) {\n"
        "                uint key = arena[col_start + a];\n"
        "                uint b = a;\n"
        "                while (b > 0u && arena[col_start + b - 1u] > key) {\n"
        "                    arena[col_start + b] = arena[col_start + b - 1u]; b--;\n"
        "                }\n"
        "                arena[col_start + b] = key;\n"
        "            }\n"
        "            uint ww = 0u;\n"
        "            for (uint i = 0u; i < col_n;) {\n"
        "                uint j = i + 1u;\n"
        "                while (j < col_n && arena[col_start + j] == arena[col_start + i]) j++;\n"
        "                if (((j - i) & 1u) != 0u) arena[col_start + ww++] = arena[col_start + i];\n"
        "                i = j;\n"
        "            }\n"
        "            col_n = ww;\n"
        "            head = col_start + col_n;\n"
        "            uint cur_off = col_start;\n"
        "            while (col_n > 0u) {\n"
        "                uint low = arena[cur_off + col_n - 1u];\n"
        "                uint pp = piv[low];\n"
        "                if (pp == TDA_NONE) {\n"
        "                    piv[low] = f; coff[f] = cur_off; clen[f] = col_n;\n"
        "                    float bv = crit1[ord1[low]].val, dv = crit2[ord2[f]].val;\n"
        "                    float hp = 0.5f * dv - 0.5f * bv;\n"
        "                    if ((P.min_pers == 0.0f && dv > bv) || (P.min_pers > 0.0f && hp >= 0.5f * P.min_pers)) {\n"
        "                        bars_tmp[nb++] = float2(bv, dv);\n"
        "                    }\n"
        "                    break;\n"
        "                }\n"
        "                uint poff = coff[pp], plen = clen[pp];\n"
        "                if (head + col_n + plen > acap) {\n"
        "                    atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_ARENA_OVF, memory_order_relaxed);\n"
        "                    ovf = true; break;\n"
        "                }\n"
        "                uint ia = 0u, ib = 0u, k = 0u;\n"
        "                while (ia < col_n && ib < plen) {\n"
        "                    uint va = arena[cur_off + ia], vb = arena[poff + ib];\n"
        "                    if (va < vb) { arena[head + k++] = va; ia++; }\n"
        "                    else if (vb < va) { arena[head + k++] = vb; ib++; }\n"
        "                    else { ia++; ib++; }\n"
        "                }\n"
        "                while (ia < col_n) arena[head + k++] = arena[cur_off + ia++];\n"
        "                while (ib < plen) arena[head + k++] = arena[poff + ib++];\n"
        "                cur_off = head; head += k; col_n = k;\n"
        "            }\n"
        "        }\n"
        "        sh_nb[0] = ovf ? 0u : nb;\n"
        "        atomic_store_explicit(&stat->pair_counts[1], ovf ? 0u : nb, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    uint nb = sh_nb[0];\n"
        "    if (nb == 0u) return;\n"
        "    for (uint p = 1u; p < nb; p <<= 1u) {\n"
        "        uint mask = ~(2u * p - 1u);\n"
        "        for (uint k = p; k >= 1u; k >>= 1u) {\n"
        "            uint off = (k == p) ? 0u : k;\n"
        "            for (uint i = off + lid; i + k < nb; i += 256u) {\n"
        "                if ((((i - off) & k) == 0u) && ((i & mask) == ((i + k) & mask))) {\n"
        "                    uint j = i + k;\n"
        "                    float2 a = bars_tmp[i], b = bars_tmp[j];\n"
        "                    bool gt = (a.y != b.y) ? (a.y > b.y) : (a.x > b.x);\n"
        "                    if (gt) { bars_tmp[i] = b; bars_tmp[j] = a; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "    if (P.has_h1 != 0u) {\n"
        "        if (nb > P.max_h1) {\n"
        "            if (lid == 0u) atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_RANGE, memory_order_relaxed);\n"
        "        } else {\n"
        "            for (uint i = lid; i < nb; i += 256u) h1_out[i] = bars_tmp[i];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 5. Persistence Vectorization (MMA PI + PL + Betti) ----------------\n"
        "struct TdaVecP {\n"
        "    uint batch, max_bars, b_start, b_count;\n"
        "    uint pi_h, pi_w;\n"
        "    float pi_b_min, pi_b_max, pi_p_min, pi_p_max;\n"
        "    float pi_sigma, pi_wscale;\n"
        "    uint pi_wkind, pl_layers, grid_n;\n"
        "    float grid_min, grid_max;\n"
        "    uint has_bc, has_pi, has_pl, has_bt, has_sum, pad0, pad1;\n"
        "};\n"
        "\n"
        "static inline float dev_pi_w(float p, uint kind, float wsc) {\n"
        "    if (p <= 0.0f) return 0.0f;\n"
        "    if (kind == 0u) return p;\n"
        "    if (kind == 1u) return min(1.0f, p / wsc);\n"
        "    return atan(p / wsc);\n"
        "}\n"
        "\n"
        "kernel void tda_vec_validate(\n"
        "    device const float2 *diagrams [[buffer(0)]],\n"
        "    device const uint *bar_counts [[buffer(1)]],\n"
        "    device float *w_scales [[buffer(2)]],\n"
        "    device TdaStat *stat [[buffer(3)]],\n"
        "    constant TdaVecP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (bid >= P.b_count) return;\n"
        "    uint b = P.b_start + bid;\n"
        "    uint mb = P.max_bars;\n"
        "    uint lfl = 0u;\n"
        "    if (P.has_bc != 0u) {\n"
        "        mb = bar_counts[b];\n"
        "        if (mb > P.max_bars) { lfl |= TDA_ST_RANGE; mb = 0u; }\n"
        "    }\n"
        "    device const float2 *dg = diagrams + ulong(b) * ulong(P.max_bars);\n"
        "    float lw = 0.0f;\n"
        "    for (uint i = lid; i < mb; i += 128u) {\n"
        "        float2 bd = dg[i];\n"
        "        if (!isfinite(bd.x) || !isfinite(bd.y)) lfl |= TDA_ST_NONFINITE;\n"
        "        else if (bd.y < bd.x) lfl |= TDA_ST_RANGE;\n"
        "        else if (P.has_pi != 0u) {\n"
        "            float pr = bd.y - bd.x;\n"
        "            if (!isfinite(pr)) lfl |= TDA_ST_RANGE;\n"
        "            else lw = max(lw, dev_pi_w(pr, P.pi_wkind, P.pi_wscale));\n"
        "        }\n"
        "    }\n"
        "    threadgroup uint tf[128]; threadgroup float tw[128];\n"
        "    tf[lid] = lfl; tw[lid] = lw;\n"
        "    for (uint s = 64u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) { tf[lid] |= tf[lid + s]; tw[lid] = max(tw[lid], tw[lid + s]); }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        if (tf[0] != 0u) atomic_fetch_or_explicit(&stat->status_flags, tf[0], memory_order_relaxed);\n"
        "        float wm = tw[0];\n"
        "        w_scales[bid] = (wm > 1e15f || (wm > 0.0f && wm < 1e-15f)) ? wm : 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused Separable simdgroup_float8x8 MMA Persistence Image Kernel (32x32 pixel tile per 128-thread TG)\n"
        "kernel void tda_vec_pi_mma_sg32(\n"
        "    device const float2 *diagrams [[buffer(0)]],\n"
        "    device const uint *bar_counts [[buffer(1)]],\n"
        "    device const float *w_scales [[buffer(2)]],\n"
        "    device float *pi_out [[buffer(3)]],\n"
        "    device TdaStat *stat [[buffer(4)]],\n"
        "    constant TdaVecP &P [[buffer(5)]],\n"
        "    uint3 lid3 [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint3 bid [[threadgroup_position_in_grid]]) {\n"
        "    uint lid = lid3.x;\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint bl = bid.z;\n"
        "    if (bl >= P.b_count) return;\n"
        "    uint b = P.b_start + bl;\n"
        "    uint x0 = bid.x * 32u, y0 = bid.y * 32u;\n"
        "    uint H = P.pi_h, W = P.pi_w;\n"
        "    if (x0 >= W || y0 >= H) return;\n"
        "    uint mb = P.has_bc != 0u ? bar_counts[b] : P.max_bars;\n"
        "    float wsc = w_scales[bl];\n"
        "    device const float2 *dg = diagrams + ulong(b) * ulong(P.max_bars);\n"
        "\n"
        "    // Ey[32][32] stored as [y_loc][k] (row-major 32x32), Ex[32][32] as [k][x_loc]\n"
        "    // Plus 32x32 staging tile = 12 KiB total TG SRAM!\n"
        "    threadgroup float sm_ey[32][32];\n"
        "    threadgroup float sm_ex[32][32];\n"
        "    threadgroup float2 sm_bar[32];\n"
        "    threadgroup float sm_w[32];\n"
        "    threadgroup float sm_ux[32];\n"
        "    threadgroup float sm_vy[32];\n"
        "\n"
        "    float bspan = P.pi_b_max - P.pi_b_min;\n"
        "    float pspan = P.pi_p_max - P.pi_p_min;\n"
        "    bool bfin = isfinite(bspan), pfin = isfinite(pspan);\n"
        "    if (lid < 32u) {\n"
        "        uint gx = x0 + lid;\n"
        "        float t = (float(gx) + 0.5f) / float(W);\n"
        "        sm_ux[lid] = gx < W ? (bfin ? (P.pi_b_min + t * bspan) : ((1.0f - t) * P.pi_b_min + t * P.pi_b_max)) : 0.0f;\n"
        "    } else if (lid < 64u) {\n"
        "        uint gy = y0 + (lid - 32u);\n"
        "        float t = (float(gy) + 0.5f) / float(H);\n"
        "        sm_vy[lid - 32u] = gy < H ? (pfin ? (P.pi_p_min + t * pspan) : ((1.0f - t) * P.pi_p_min + t * P.pi_p_max)) : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // 4 simdgroups cover 2x2 quadrants of 16x16 each (2x2 simdgroup_float8x8 tiles per SG)\n"
        "    uint qy = (sg_id >> 1) * 16u;\n"
        "    uint qx = (sg_id & 1u) * 16u;\n"
        "    simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);\n"
        "    float sig = P.pi_sigma;\n"
        "\n"
        "    for (uint i0 = 0u; i0 < mb; i0 += 32u) {\n"
        "        uint cnt = min(32u, mb - i0);\n"
        "        if (lid < 32u) {\n"
        "            if (lid < cnt) {\n"
        "                float2 bd = dg[i0 + lid];\n"
        "                float pr = bd.y - bd.x;\n"
        "                float wi = dev_pi_w(pr, P.pi_wkind, P.pi_wscale);\n"
        "                if (wsc != 0.0f) wi = wi / wsc;\n"
        "                sm_bar[lid] = float2(bd.x, pr);\n"
        "                sm_w[lid] = wi;\n"
        "            } else {\n"
        "                sm_bar[lid] = float2(0.0f, 0.0f);\n"
        "                sm_w[lid] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // 128 threads fill 1024 entries of sm_ex and 1024 entries of sm_ey (8 each!)\n"
        "        for (uint e = lid; e < 1024u; e += 128u) {\n"
        "            uint k = e >> 5, j = e & 31u;\n"
        "            float ex_v = 0.0f, ey_v = 0.0f;\n"
        "            if (k < cnt) {\n"
        "                float2 bp = sm_bar[k];\n"
        "                if (x0 + j < W) {\n"
        "                    float du = (sm_ux[j] - bp.x) / sig;\n"
        "                    float zx = -0.5f * du * du;\n"
        "                    ex_v = zx < -88.0f ? 0.0f : exp(zx);\n"
        "                }\n"
        "                if (y0 + j < H) {\n"
        "                    float dv = (sm_vy[j] - bp.y) / sig;\n"
        "                    float zy = -0.5f * dv * dv;\n"
        "                    ey_v = zy < -88.0f ? 0.0f : (sm_w[k] * exp(zy));\n"
        "                }\n"
        "            }\n"
        "            sm_ex[k][j] = ex_v;\n"
        "            sm_ey[j][k] = ey_v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, b0, b1;\n"
        "            simdgroup_load(a0, &sm_ey[qy][kk], 32u);\n"
        "            simdgroup_load(a1, &sm_ey[qy + 8u][kk], 32u);\n"
        "            simdgroup_load(b0, &sm_ex[kk][qx], 32u);\n"
        "            simdgroup_load(b1, &sm_ex[kk][qx + 8u], 32u);\n"
        "            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
        "            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
        "            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
        "            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Reuse sm_ey as 32x32 output staging buffer\n"
        "    simdgroup_store(acc00, &sm_ey[qy][qx], 32u);\n"
        "    simdgroup_store(acc01, &sm_ey[qy][qx + 8u], 32u);\n"
        "    simdgroup_store(acc10, &sm_ey[qy + 8u][qx], 32u);\n"
        "    simdgroup_store(acc11, &sm_ey[qy + 8u][qx + 8u], 32u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float *img = pi_out + ulong(b) * ulong(H) * ulong(W);\n"
        "    uint lrg = 0u;\n"
        "    for (uint e = lid; e < 1024u; e += 128u) {\n"
        "        uint ly = e >> 5, lx = e & 31u;\n"
        "        uint gy = y0 + ly, gx = x0 + lx;\n"
        "        if (gy < H && gx < W) {\n"
        "            float v = sm_ey[ly][lx];\n"
        "            if (wsc != 0.0f) v *= wsc;\n"
        "            if (!isfinite(v)) lrg |= TDA_ST_RANGE;\n"
        "            img[gy * W + gx] = v;\n"
        "        }\n"
        "    }\n"
        "    if (lrg != 0u) atomic_fetch_or_explicit(&stat->status_flags, lrg, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Fused Persistence Landscapes + Betti Curves (1 TG per diagram, bars tiled in TG SRAM)\n"
        "kernel void tda_vec_pl_betti(\n"
        "    device const float2 *diagrams [[buffer(0)]],\n"
        "    device const uint *bar_counts [[buffer(1)]],\n"
        "    device float *pl_out [[buffer(2)]],\n"
        "    device uint *betti_out [[buffer(3)]],\n"
        "    device const TdaStat *stat [[buffer(4)]],\n"
        "    constant TdaVecP &P [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (bid >= P.b_count) return;\n"
        "    uint b = P.b_start + bid;\n"
        "    uint mb = P.has_bc != 0u ? bar_counts[b] : P.max_bars;\n"
        "    uint G = P.grid_n, K = P.pl_layers;\n"
        "    device const float2 *dg = diagrams + ulong(b) * ulong(P.max_bars);\n"
        "    float gspan = P.grid_max - P.grid_min;\n"
        "    bool gfin = isfinite(gspan);\n"
        "    threadgroup float2 sm_b[256];\n"
        "\n"
        "    for (uint j0 = 0u; j0 < G; j0 += 256u) {\n"
        "        uint j = j0 + lid;\n"
        "        float tj = 0.0f;\n"
        "        if (j < G) {\n"
        "            if (G <= 1u) tj = P.grid_min;\n"
        "            else {\n"
        "                float t = float(j) / float(G - 1u);\n"
        "                tj = gfin ? (P.grid_min + t * gspan) : ((1.0f - t) * P.grid_min + t * P.grid_max);\n"
        "            }\n"
        "        }\n"
        "        float top[16];\n"
        "        if (P.has_pl != 0u) { for (uint k = 0u; k < K; k++) top[k] = 0.0f; }\n"
        "        uint bc = 0u;\n"
        "        for (uint i0 = 0u; i0 < mb; i0 += 256u) {\n"
        "            uint cnt = min(256u, mb - i0);\n"
        "            if (lid < cnt) sm_b[lid] = dg[i0 + lid];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (j < G) {\n"
        "                for (uint i = 0u; i < cnt; i++) {\n"
        "                    float2 bd = sm_b[i];\n"
        "                    if (bd.x <= tj && tj < bd.y) bc++;\n"
        "                    if (P.has_pl != 0u && tj > bd.x && tj < bd.y) {\n"
        "                        float v = min(tj - bd.x, bd.y - tj);\n"
        "                        if (v > top[K - 1u]) {\n"
        "                            uint pos = K - 1u;\n"
        "                            while (pos > 0u && v > top[pos - 1u]) { top[pos] = top[pos - 1u]; pos--; }\n"
        "                            top[pos] = v;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (j < G) {\n"
        "            if (P.has_bt != 0u) betti_out[ulong(b) * ulong(G) + j] = bc;\n"
        "            if (P.has_pl != 0u) {\n"
        "                device float *dst = pl_out + ulong(b) * ulong(K) * ulong(G);\n"
        "                for (uint k = 0u; k < K; k++) dst[ulong(k) * ulong(G) + j] = top[k];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_vec_summary(\n"
        "    device const float *arr [[buffer(0)]],\n"
        "    device TdaStat *stat [[buffer(1)]],\n"
        "    device uint *sum_out [[buffer(2)]],\n"
        "    constant TdaVecP &P [[buffer(3)]],\n"
        "    constant uint2 &range [[buffer(4)]], // {start_elem, count_elem}\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    float ls = 0.0f, lpk = 0.0f; TdaSsq lsq = {0.0f, 0.0f};\n"
        "    if (fl == 0u && range.y > 0u) {\n"
        "        for (uint i = lid; i < range.y; i += 256u) {\n"
        "            float v = arr[ulong(range.x) + ulong(i)];\n"
        "            ls += v; lpk = max(lpk, fabs(v)); lsq = ssq_add(lsq, v);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float ts[256], tp[256]; threadgroup TdaSsq tq[256];\n"
        "    ts[lid] = ls; tp[lid] = lpk; tq[lid] = lsq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            ts[lid] += ts[lid + s]; tp[lid] = max(tp[lid], tp[lid + s]);\n"
        "            tq[lid] = ssq_merge(tq[lid], tq[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        stat->total = ts[0]; stat->aux = tp[0]; stat->ssq = tq[0]; stat->peak = tp[0];\n"
        "        atomic_store_explicit(&stat->counts[0], P.b_count, memory_order_relaxed);\n"
        "        if (P.has_sum != 0u) {\n"
        "            write_summary(sum_out, fl, ts[0], tp[0], tp[0], P.b_count, 0u, 0u, 0u, 0u, 0u, 0u);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 6. Batched Exact Bottleneck & Wasserstein Distances ----------------\n"
        "struct TdaDistP {\n"
        "    uint batch, max_bars, metric, p_start, p_count, has_bc, write_matrix, has_sum;\n"
        "};\n"
        "\n"
        "kernel void tda_dist_validate(\n"
        "    device const float2 *diagrams [[buffer(0)]],\n"
        "    device const uint *bar_counts [[buffer(1)]],\n"
        "    device TdaStat *stat [[buffer(2)]],\n"
        "    constant TdaDistP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.batch) return;\n"
        "    uint mb = P.max_bars, fl = 0u;\n"
        "    if (P.has_bc != 0u) {\n"
        "        mb = bar_counts[gid];\n"
        "        if (mb > P.max_bars) { fl |= TDA_ST_RANGE; mb = 0u; }\n"
        "    }\n"
        "    device const float2 *dg = diagrams + ulong(gid) * ulong(P.max_bars);\n"
        "    for (uint i = 0u; i < mb; i++) {\n"
        "        float2 bd = dg[i];\n"
        "        if (!isfinite(bd.x) || !isfinite(bd.y)) fl |= TDA_ST_NONFINITE;\n"
        "        else if (bd.y < bd.x || !isfinite(bd.y - bd.x)) fl |= TDA_ST_RANGE;\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "static inline uint2 dev_decode_ut(uint p, uint B) {\n"
        "    float fb = float(2u * B - 1u);\n"
        "    float disc = max(0.0f, fb * fb - 8.0f * float(p));\n"
        "    uint a = uint(max(0.0f, floor(0.5f * (fb - sqrt(disc)))));\n"
        "    while (a + 1u < B) {\n"
        "        ulong ns = (ulong(a + 1u) * ulong(2u * B - 2u - a)) >> 1;\n"
        "        if (ns <= ulong(p)) a++; else break;\n"
        "    }\n"
        "    while (a > 0u) {\n"
        "        ulong cs = (ulong(a) * ulong(2u * B - 1u - a)) >> 1;\n"
        "        if (cs > ulong(p)) a--; else break;\n"
        "    }\n"
        "    ulong s = (ulong(a) * ulong(2u * B - 1u - a)) >> 1;\n"
        "    return uint2(a, a + 1u + uint(ulong(p) - s));\n"
        "}\n"
        "\n"
        "// Iterative (zero-recursion!) bitmask Hopcroft-Karp for M <= 64 (fast path) and M <= 256\n"
        "// Fast simdgroup-32 Bottleneck kernel for M <= 64 (4 pairs per 128-thread TG, ZERO TG barriers!)\n"
        "static inline bool hk64_covers_sg(\n"
        "    threadgroup ulong *adj, threadgroup uchar *must_l, uint n_must, uint R,\n"
        "    threadgroup uchar *mu, threadgroup uchar *mv, threadgroup char *du,\n"
        "    threadgroup uchar *qu, threadgroup uchar *st_u, threadgroup uchar *st_v, uint sg_lid) {\n"
        "    if (n_must == 0u) return true;\n"
        "    if (n_must > R) return false;\n"
        "    uint ok = 0u;\n"
        "    if (sg_lid == 0u) {\n"
        "        for (uint i = 0u; i < n_must; i++) mu[i] = 255u;\n"
        "        for (uint j = 0u; j < R; j++) mv[j] = 255u;\n"
        "        uint matched = 0u;\n"
        "        for (uint i = 0u; i < n_must; i++) {\n"
        "            ulong m = adj[must_l[i]];\n"
        "            while (m != 0ul) {\n"
        "                uint v = ctz(m);\n"
        "                if (mv[v] == 255u) { mu[i] = uchar(v); mv[v] = uchar(i); matched++; break; }\n"
        "                m &= m - 1ul;\n"
        "            }\n"
        "        }\n"
        "        ulong full_r = (R == 64u) ? ~0ul : ((1ul << R) - 1ul);\n"
        "        while (matched < n_must) {\n"
        "            uint qh = 0u, qt = 0u;\n"
        "            for (uint i = 0u; i < n_must; i++) {\n"
        "                if (mu[i] == 255u) { du[i] = 0; qu[qt++] = uchar(i); }\n"
        "                else du[i] = -1;\n"
        "            }\n"
        "            ulong av = full_r;\n"
        "            bool found = false;\n"
        "            while (qh < qt) {\n"
        "                uint u = qu[qh++];\n"
        "                ulong c = adj[must_l[u]] & av;\n"
        "                while (c != 0ul) {\n"
        "                    uint v = ctz(c);\n"
        "                    av &= ~(1ul << v);\n"
        "                    uint u2 = mv[v];\n"
        "                    if (u2 == 255u) found = true;\n"
        "                    else if (du[u2] < 0) { du[u2] = du[u] + 1; qu[qt++] = uchar(u2); }\n"
        "                    c &= c - 1ul;\n"
        "                }\n"
        "            }\n"
        "            if (!found) break;\n"
        "            // Iterative DFS augmenting paths on the BFS level graph\n"
        "            av = full_r;\n"
        "            uint aug = 0u;\n"
        "            for (uint start = 0u; start < n_must; start++) {\n"
        "                if (mu[start] != 255u) continue;\n"
        "                int sp = 0;\n"
        "                st_u[0] = uchar(start); st_v[0] = 0u;\n"
        "                while (sp >= 0) {\n"
        "                    uint u = st_u[sp];\n"
        "                    ulong c = adj[must_l[u]] & av;\n"
        "                    if (c == 0ul) { du[u] = -1; sp--; continue; }\n"
        "                    uint v = ctz(c);\n"
        "                    av &= ~(1ul << v);\n"
        "                    uint u2 = mv[v];\n"
        "                    if (u2 == 255u) {\n"
        "                        // Augment along stack\n"
        "                        uint cur_v = v;\n"
        "                        while (sp >= 0) {\n"
        "                            uint pu = st_u[sp];\n"
        "                            uint prev_v = mu[pu];\n"
        "                            mu[pu] = uchar(cur_v); mv[cur_v] = uchar(pu);\n"
        "                            cur_v = prev_v; sp--;\n"
        "                        }\n"
        "                        aug++;\n"
        "                        break;\n"
        "                    } else if (du[u2] == du[u] + 1) {\n"
        "                        st_v[sp] = uchar(v);\n"
        "                        sp++;\n"
        "                        st_u[sp] = uchar(u2);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (aug == 0u) break;\n"
        "            matched += aug;\n"
        "        }\n"
        "        ok = (matched == n_must) ? 1u : 0u;\n"
        "    }\n"
        "    return simd_broadcast(ok, 0u) != 0u;\n"
        "}\n"
        "\n"
        "kernel void tda_dist_bn64_sg32(\n"
        "    device const float2 *diagrams [[buffer(0)]],\n"
        "    device const uint *bar_counts [[buffer(1)]],\n"
        "    device float *out_buf [[buffer(2)]],\n"
        "    device const TdaStat *stat [[buffer(3)]],\n"
        "    constant TdaDistP &P [[buffer(4)]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_lid [[thread_index_in_simdgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint pl = bid * 4u + sg_id;\n"
        "    if (pl >= P.p_count) return;\n"
        "    uint p = P.p_start + pl;\n"
        "    uint2 ab = dev_decode_ut(p, P.batch);\n"
        "    uint ma = P.has_bc != 0u ? bar_counts[ab.x] : P.max_bars;\n"
        "    uint mb = P.has_bc != 0u ? bar_counts[ab.y] : P.max_bars;\n"
        "    device const float2 *Xd = diagrams + ulong(ab.x) * ulong(P.max_bars);\n"
        "    device const float2 *Yd = diagrams + ulong(ab.y) * ulong(P.max_bars);\n"
        "\n"
        "    // Disjoint per-SG SRAM (~2.4 KiB/SG -> 9.6 KiB/TG)\n"
        "    threadgroup float2 sX[4][64], sY[4][64];\n"
        "    threadgroup ulong sAdj[4][64];\n"
        "    threadgroup uchar sMust[4][64], sMu[4][64], sMv[4][64], sQu[4][64], sSu[4][64], sSv[4][64];\n"
        "    threadgroup char sDu[4][64];\n"
        "\n"
        "    for (uint i = sg_lid; i < ma; i += 32u) sX[sg_id][i] = Xd[i];\n"
        "    for (uint j = sg_lid; j < mb; j += 32u) sY[sg_id][j] = Yd[j];\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float l_hi = 0.0f, l_lo = 0.0f;\n"
        "    for (uint i = sg_lid; i < ma; i += 32u) {\n"
        "        float2 xi = sX[sg_id][i];\n"
        "        float dg = 0.5f * (xi.y - xi.x);\n"
        "        l_hi = max(l_hi, dg);\n"
        "        float bst = dg;\n"
        "        for (uint j = 0u; j < mb; j++) {\n"
        "            float2 yj = sY[sg_id][j];\n"
        "            bst = min(bst, max(fabs(xi.x - yj.x), fabs(xi.y - yj.y)));\n"
        "        }\n"
        "        l_lo = max(l_lo, bst);\n"
        "    }\n"
        "    for (uint j = sg_lid; j < mb; j += 32u) {\n"
        "        float2 yj = sY[sg_id][j];\n"
        "        float dg = 0.5f * (yj.y - yj.x);\n"
        "        l_hi = max(l_hi, dg);\n"
        "        float bst = dg;\n"
        "        for (uint i = 0u; i < ma; i++) {\n"
        "            float2 xi = sX[sg_id][i];\n"
        "            bst = min(bst, max(fabs(xi.x - yj.x), fabs(xi.y - yj.y)));\n"
        "        }\n"
        "        l_lo = max(l_lo, bst);\n"
        "    }\n"
        "    float d_lo = simd_max(l_lo), d_hi = simd_max(l_hi);\n"
        "    float ans = d_lo;\n"
        "    if (d_lo < d_hi) {\n"
        "        uint lo = f32_to_ord(d_lo), hi = f32_to_ord(d_hi);\n"
        "        for (uint iter = 0u; iter < 33u; iter++) {\n"
        "            uint mid = (iter == 0u) ? lo : (lo + ((hi - lo) >> 1));\n"
        "            float dm = as_type<float>(mid);\n"
        "            // Test 1: X_must -> Y\n"
        "            uint nxm = 0u, bad1 = 0u;\n"
        "            if (sg_lid == 0u) {\n"
        "                for (uint i = 0u; i < ma; i++) {\n"
        "                    if (0.5f * (sX[sg_id][i].y - sX[sg_id][i].x) > dm) sMust[sg_id][nxm++] = uchar(i);\n"
        "                }\n"
        "            }\n"
        "            nxm = simd_broadcast(nxm, 0u);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            bool feas = (nxm <= mb);\n"
        "            if (feas && nxm > 0u) {\n"
        "                for (uint k = sg_lid; k < nxm; k += 32u) {\n"
        "                    uint i = sMust[sg_id][k]; float2 xi = sX[sg_id][i];\n"
        "                    ulong mask = 0ul;\n"
        "                    for (uint j = 0u; j < mb; j++) {\n"
        "                        float2 yj = sY[sg_id][j];\n"
        "                        if (max(fabs(xi.x - yj.x), fabs(xi.y - yj.y)) <= dm) mask |= (1ul << j);\n"
        "                    }\n"
        "                    sAdj[sg_id][i] = mask;\n"
        "                    if (mask == 0ul) bad1 = 1u;\n"
        "                }\n"
        "                bad1 = simd_or(bad1);\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                feas = (bad1 == 0u) && hk64_covers_sg(sAdj[sg_id], sMust[sg_id], nxm, mb,\n"
        "                                                      sMu[sg_id], sMv[sg_id], sDu[sg_id],\n"
        "                                                      sQu[sg_id], sSu[sg_id], sSv[sg_id], sg_lid);\n"
        "            }\n"
        "            // Test 2: Y_must -> X\n"
        "            if (feas) {\n"
        "                uint nym = 0u, bad2 = 0u;\n"
        "                if (sg_lid == 0u) {\n"
        "                    for (uint j = 0u; j < mb; j++) {\n"
        "                        if (0.5f * (sY[sg_id][j].y - sY[sg_id][j].x) > dm) sMust[sg_id][nym++] = uchar(j);\n"
        "                    }\n"
        "                }\n"
        "                nym = simd_broadcast(nym, 0u);\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                feas = (nym <= ma);\n"
        "                if (feas && nym > 0u) {\n"
        "                    for (uint k = sg_lid; k < nym; k += 32u) {\n"
        "                        uint j = sMust[sg_id][k]; float2 yj = sY[sg_id][j];\n"
        "                        ulong mask = 0ul;\n"
        "                        for (uint i = 0u; i < ma; i++) {\n"
        "                            float2 xi = sX[sg_id][i];\n"
        "                            if (max(fabs(xi.x - yj.x), fabs(xi.y - yj.y)) <= dm) mask |= (1ul << i);\n"
        "                        }\n"
        "                        sAdj[sg_id][j] = mask;\n"
        "                        if (mask == 0ul) bad2 = 1u;\n"
        "                    }\n"
        "                    bad2 = simd_or(bad2);\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    feas = (bad2 == 0u) && hk64_covers_sg(sAdj[sg_id], sMust[sg_id], nym, ma,\n"
        "                                                          sMu[sg_id], sMv[sg_id], sDu[sg_id],\n"
        "                                                          sQu[sg_id], sSu[sg_id], sSv[sg_id], sg_lid);\n"
        "                }\n"
        "            }\n"
        "            if (iter == 0u) { if (feas) { ans = d_lo; break; } lo = lo + 1u; if (lo >= hi) { ans = as_type<float>(lo); break; } }\n"
        "            else { if (feas) hi = mid; else lo = mid + 1u; if (lo >= hi) { ans = as_type<float>(lo); break; } }\n"
        "        }\n"
        "    }\n"
        "    if (sg_lid == 0u) {\n"
        "        if (P.write_matrix != 0u) {\n"
        "            out_buf[ulong(ab.x) * ulong(P.batch) + ab.y] = ans;\n"
        "            out_buf[ulong(ab.y) * ulong(P.batch) + ab.x] = ans;\n"
        "            if (ab.y == ab.x + 1u) out_buf[ulong(ab.x) * ulong(P.batch) + ab.x] = 0.0f;\n"
        "            if (ab.x == 0u && ab.y == P.batch - 1u) out_buf[ulong(ab.y) * ulong(P.batch) + ab.y] = 0.0f;\n"
        "        } else {\n"
        "            out_buf[p] = ans;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General Bottleneck kernel for M in 65..256 (1 TG per pair using 4-word uint64 bitmasks)\n"
        "static inline bool hk256_covers_tg(\n"
        "    threadgroup ulong *adj, threadgroup ushort *must_l, uint n_must, uint R,\n"
        "    threadgroup ushort *mu, threadgroup ushort *mv, threadgroup short *du,\n"
        "    threadgroup ushort *qu, threadgroup ushort *st_u, threadgroup uint *sh_ok, uint lid) {\n"
        "    if (n_must == 0u) return true;\n"
        "    if (n_must > R) return false;\n"
        "    if (lid == 0u) {\n"
        "        uint nw = (R + 63u) >> 6;\n"
        "        for (uint i = 0u; i < n_must; i++) mu[i] = 65535u;\n"
        "        for (uint j = 0u; j < R; j++) mv[j] = 65535u;\n"
        "        uint matched = 0u;\n"
        "        for (uint i = 0u; i < n_must; i++) {\n"
        "            uint u = must_l[i];\n"
        "            bool got = false;\n"
        "            for (uint wi = 0u; wi < nw && !got; wi++) {\n"
        "                ulong m = adj[u * 4u + wi];\n"
        "                while (m != 0ul) {\n"
        "                    uint v = (wi << 6) | ctz(m);\n"
        "                    if (mv[v] == 65535u) { mu[i] = ushort(v); mv[v] = ushort(i); matched++; got = true; break; }\n"
        "                    m &= m - 1ul;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        ulong full_w[4];\n"
        "        for (uint wi = 0u; wi < 4u; wi++) {\n"
        "            if (wi < nw) {\n"
        "                uint rem = R - (wi << 6);\n"
        "                full_w[wi] = rem >= 64u ? ~0ul : ((1ul << rem) - 1ul);\n"
        "            } else full_w[wi] = 0ul;\n"
        "        }\n"
        "        while (matched < n_must) {\n"
        "            uint qh = 0u, qt = 0u;\n"
        "            for (uint i = 0u; i < n_must; i++) {\n"
        "                if (mu[i] == 65535u) { du[i] = 0; qu[qt++] = ushort(i); } else du[i] = -1;\n"
        "            }\n"
        "            ulong av[4] = {full_w[0], full_w[1], full_w[2], full_w[3]};\n"
        "            bool found = false;\n"
        "            while (qh < qt) {\n"
        "                uint u = qu[qh++], uu = must_l[u];\n"
        "                for (uint wi = 0u; wi < nw; wi++) {\n"
        "                    ulong c = adj[uu * 4u + wi] & av[wi];\n"
        "                    while (c != 0ul) {\n"
        "                        uint bit = ctz(c), v = (wi << 6) | bit;\n"
        "                        av[wi] &= ~(1ul << bit);\n"
        "                        uint u2 = mv[v];\n"
        "                        if (u2 == 65535u) found = true;\n"
        "                        else if (du[u2] < 0) { du[u2] = du[u] + 1; qu[qt++] = ushort(u2); }\n"
        "                        c &= c - 1ul;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (!found) break;\n"
        "            for (uint wi = 0u; wi < 4u; wi++) av[wi] = full_w[wi];\n"
        "            uint aug = 0u;\n"
        "            for (uint start = 0u; start < n_must; start++) {\n"
        "                if (mu[start] != 65535u) continue;\n"
        "                int sp = 0; st_u[0] = ushort(start);\n"
        "                while (sp >= 0) {\n"
        "                    uint u = st_u[sp], uu = must_l[u];\n"
        "                    uint v = 65535u;\n"
        "                    for (uint wi = 0u; wi < nw; wi++) {\n"
        "                        ulong c = adj[uu * 4u + wi] & av[wi];\n"
        "                        if (c != 0ul) { uint bit = ctz(c); av[wi] &= ~(1ul << bit); v = (wi << 6) | bit; break; }\n"
        "                    }\n"
        "                    if (v == 65535u) { du[u] = -1; sp--; continue; }\n"
        "                    uint u2 = mv[v];\n"
        "                    if (u2 == 65535u) {\n"
        "                        uint cur_v = v;\n"
        "                        while (sp >= 0) {\n"
        "                            uint pu = st_u[sp], prev_v = mu[pu];\n"
        "                            mu[pu] = ushort(cur_v); mv[cur_v] = ushort(pu);\n"
        "                            cur_v = prev_v; sp--;\n"
        "                        }\n"
        "                        aug++; break;\n"
        "                    } else if (du[u2] == du[u] + 1) { sp++; st_u[sp] = ushort(u2); }\n"
        "                }\n"
        "            }\n"
        "            if (aug == 0u) break;\n"
        "            matched += aug;\n"
        "        }\n"
        "        sh_ok[0] = (matched == n_must) ? 1u : 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    bool res = (sh_ok[0] != 0u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return res;\n"
        "}\n"
        "\n"
        "kernel void tda_dist_bn256_tg(\n"
        "    device const float2 *diagrams [[buffer(0)]],\n"
        "    device const uint *bar_counts [[buffer(1)]],\n"
        "    device float *out_buf [[buffer(2)]],\n"
        "    device const TdaStat *stat [[buffer(3)]],\n"
        "    constant TdaDistP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (bid >= P.p_count) return;\n"
        "    uint p = P.p_start + bid;\n"
        "    uint2 ab = dev_decode_ut(p, P.batch);\n"
        "    uint ma = P.has_bc != 0u ? bar_counts[ab.x] : P.max_bars;\n"
        "    uint mb = P.has_bc != 0u ? bar_counts[ab.y] : P.max_bars;\n"
        "    device const float2 *Xd = diagrams + ulong(ab.x) * ulong(P.max_bars);\n"
        "    device const float2 *Yd = diagrams + ulong(ab.y) * ulong(P.max_bars);\n"
        "    threadgroup float2 sX[256], sY[256];\n"
        "    threadgroup ulong sAdj[1024]; // 256 * 4 = 8 KiB\n"
        "    threadgroup ushort sMust[256], sMu[256], sMv[256], sQu[256], sSu[256];\n"
        "    threadgroup short sDu[256];\n"
        "    threadgroup float rlo[256], rhi[256];\n"
        "    threadgroup uint sh_cnt, sh_bad, sh_ok[1];\n"
        "    if (lid < ma) sX[lid] = Xd[lid];\n"
        "    if (lid < mb) sY[lid] = Yd[lid];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float llo = 0.0f, lhi = 0.0f;\n"
        "    if (lid < ma) {\n"
        "        float2 xi = sX[lid]; float dg = 0.5f * (xi.y - xi.x); lhi = max(lhi, dg);\n"
        "        float bst = dg;\n"
        "        for (uint j = 0u; j < mb; j++) bst = min(bst, max(fabs(xi.x - sY[j].x), fabs(xi.y - sY[j].y)));\n"
        "        llo = max(llo, bst);\n"
        "    }\n"
        "    if (lid < mb) {\n"
        "        float2 yj = sY[lid]; float dg = 0.5f * (yj.y - yj.x); lhi = max(lhi, dg);\n"
        "        float bst = dg;\n"
        "        for (uint i = 0u; i < ma; i++) bst = min(bst, max(fabs(sX[i].x - yj.x), fabs(sX[i].y - yj.y)));\n"
        "        llo = max(llo, bst);\n"
        "    }\n"
        "    rlo[lid] = llo; rhi[lid] = lhi;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) { rlo[lid] = max(rlo[lid], rlo[lid + s]); rhi[lid] = max(rhi[lid], rhi[lid + s]); }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float d_lo = rlo[0], d_hi = rhi[0], ans = d_lo;\n"
        "    if (d_lo < d_hi) {\n"
        "        uint lo = f32_to_ord(d_lo), hi = f32_to_ord(d_hi);\n"
        "        for (uint iter = 0u; iter < 33u; iter++) {\n"
        "            uint mid = (iter == 0u) ? lo : (lo + ((hi - lo) >> 1));\n"
        "            float dm = as_type<float>(mid);\n"
        "            if (lid == 0u) {\n"
        "                uint c = 0u;\n"
        "                for (uint i = 0u; i < ma; i++) if (0.5f * (sX[i].y - sX[i].x) > dm) sMust[c++] = ushort(i);\n"
        "                sh_cnt = c; sh_bad = 0u;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint nxm = sh_cnt;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            bool feas = (nxm <= mb);\n"
        "            if (feas && nxm > 0u) {\n"
        "                if (lid < nxm) {\n"
        "                    uint i = sMust[lid]; float2 xi = sX[i];\n"
        "                    ulong w0=0ul,w1=0ul,w2=0ul,w3=0ul;\n"
        "                    for (uint j = 0u; j < mb; j++) {\n"
        "                        if (max(fabs(xi.x - sY[j].x), fabs(xi.y - sY[j].y)) <= dm) {\n"
        "                            uint wi = j >> 6, bit = j & 63u;\n"
        "                            if (wi == 0u) w0 |= (1ul << bit); else if (wi == 1u) w1 |= (1ul << bit);\n"
        "                            else if (wi == 2u) w2 |= (1ul << bit); else w3 |= (1ul << bit);\n"
        "                        }\n"
        "                    }\n"
        "                    sAdj[i*4u+0u]=w0; sAdj[i*4u+1u]=w1; sAdj[i*4u+2u]=w2; sAdj[i*4u+3u]=w3;\n"
        "                    if ((w0|w1|w2|w3) == 0ul) sh_bad = 1u;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint bad = sh_bad;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                feas = (bad == 0u) && hk256_covers_tg(sAdj, sMust, nxm, mb, sMu, sMv, sDu, sQu, sSu, sh_ok, lid);\n"
        "            }\n"
        "            if (feas) {\n"
        "                if (lid == 0u) {\n"
        "                    uint c = 0u;\n"
        "                    for (uint j = 0u; j < mb; j++) if (0.5f * (sY[j].y - sY[j].x) > dm) sMust[c++] = ushort(j);\n"
        "                    sh_cnt = c; sh_bad = 0u;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint nym = sh_cnt;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                feas = (nym <= ma);\n"
        "                if (feas && nym > 0u) {\n"
        "                    if (lid < nym) {\n"
        "                        uint j = sMust[lid]; float2 yj = sY[j];\n"
        "                        ulong w0=0ul,w1=0ul,w2=0ul,w3=0ul;\n"
        "                        for (uint i = 0u; i < ma; i++) {\n"
        "                            if (max(fabs(sX[i].x - yj.x), fabs(sX[i].y - yj.y)) <= dm) {\n"
        "                                uint wi = i >> 6, bit = i & 63u;\n"
        "                                if (wi == 0u) w0 |= (1ul << bit); else if (wi == 1u) w1 |= (1ul << bit);\n"
        "                                else if (wi == 2u) w2 |= (1ul << bit); else w3 |= (1ul << bit);\n"
        "                            }\n"
        "                        }\n"
        "                        sAdj[j*4u+0u]=w0; sAdj[j*4u+1u]=w1; sAdj[j*4u+2u]=w2; sAdj[j*4u+3u]=w3;\n"
        "                        if ((w0|w1|w2|w3) == 0ul) sh_bad = 1u;\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    uint bad = sh_bad;\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    feas = (bad == 0u) && hk256_covers_tg(sAdj, sMust, nym, ma, sMu, sMv, sDu, sQu, sSu, sh_ok, lid);\n"
        "                }\n"
        "            }\n"
        "            if (iter == 0u) { if (feas) { ans = d_lo; break; } lo = lo + 1u; if (lo >= hi) { ans = as_type<float>(lo); break; } }\n"
        "            else { if (feas) hi = mid; else lo = mid + 1u; if (lo >= hi) { ans = as_type<float>(lo); break; } }\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        if (P.write_matrix != 0u) {\n"
        "            out_buf[ulong(ab.x) * ulong(P.batch) + ab.y] = ans;\n"
        "            out_buf[ulong(ab.y) * ulong(P.batch) + ab.x] = ans;\n"
        "            if (ab.y == ab.x + 1u) out_buf[ulong(ab.x) * ulong(P.batch) + ab.x] = 0.0f;\n"
        "            if (ab.x == 0u && ab.y == P.batch - 1u) out_buf[ulong(ab.y) * ulong(P.batch) + ab.y] = 0.0f;\n"
        "        } else out_buf[p] = ans;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fast Simdgroup-32 Reduced Jonker-Volgenant p-Wasserstein for M <= 64 (4 pairs/TG, ZERO TG barriers!)\n"
        "kernel void tda_dist_wass64_sg32(\n"
        "    device const float2 *diagrams [[buffer(0)]],\n"
        "    device const uint *bar_counts [[buffer(1)]],\n"
        "    device float *out_buf [[buffer(2)]],\n"
        "    device TdaStat *stat [[buffer(3)]],\n"
        "    constant TdaDistP &P [[buffer(4)]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_lid [[thread_index_in_simdgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint pl = bid * 4u + sg_id;\n"
        "    if (pl >= P.p_count) return;\n"
        "    uint p = P.p_start + pl;\n"
        "    uint2 ab = dev_decode_ut(p, P.batch);\n"
        "    uint ma = P.has_bc != 0u ? bar_counts[ab.x] : P.max_bars;\n"
        "    uint mb = P.has_bc != 0u ? bar_counts[ab.y] : P.max_bars;\n"
        "    bool is_w2 = (P.metric == 2u);\n"
        "    device const float2 *Xd = diagrams + ulong(ab.x) * ulong(P.max_bars);\n"
        "    device const float2 *Yd = diagrams + ulong(ab.y) * ulong(P.max_bars);\n"
        "\n"
        "    // Disjoint per-SG SRAM (~3.4 KiB/SG -> 13.6 KiB/TG)\n"
        "    threadgroup float2 sX[4][64], sY[4][64];\n"
        "    threadgroup float sDx[4][64], sDy[4][64];\n"
        "    threadgroup float sU[4][65], sV[4][65], sMinv[4][65];\n"
        "    threadgroup uchar sPcol[4][65], sWay[4][65], sUsed[4][65];\n"
        "\n"
        "    float lmax = 0.0f;\n"
        "    for (uint i = sg_lid; i < ma; i += 32u) { float2 v = Xd[i]; sX[sg_id][i] = v; lmax = max(lmax, max(fabs(v.x), fabs(v.y))); }\n"
        "    for (uint j = sg_lid; j < mb; j += 32u) { float2 v = Yd[j]; sY[sg_id][j] = v; lmax = max(lmax, max(fabs(v.x), fabs(v.y))); }\n"
        "    float sc = simd_max(lmax);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float ans = 0.0f;\n"
        "    if (sc > 0.0f && (ma > 0u || mb > 0u)) {\n"
        "        for (uint i = sg_lid; i < ma; i += 32u) {\n"
        "            float2 v = sX[sg_id][i] / sc;\n"
        "            sX[sg_id][i] = v;\n"
        "            float dg = 0.5f * (v.y - v.x);\n"
        "            sDx[sg_id][i] = is_w2 ? (dg * dg) : dg;\n"
        "        }\n"
        "        for (uint j = sg_lid; j < mb; j += 32u) {\n"
        "            float2 v = sY[sg_id][j] / sc;\n"
        "            sY[sg_id][j] = v;\n"
        "            float dg = 0.5f * (v.y - v.x);\n"
        "            sDy[sg_id][j] = is_w2 ? (dg * dg) : dg;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint K = max(ma, mb);\n"
        "        if (ma == 0u || mb == 0u) {\n"
        "            float ls = 0.0f;\n"
        "            for (uint i = sg_lid; i < ma; i += 32u) ls += sDx[sg_id][i];\n"
        "            for (uint j = sg_lid; j < mb; j += 32u) ls += sDy[sg_id][j];\n"
        "            ls = simd_sum(ls);\n"
        "            ans = sc * (is_w2 ? sqrt(ls) : ls);\n"
        "        } else {\n"
        "            for (uint i = sg_lid; i <= K; i += 32u) {\n"
        "                sU[sg_id][i] = 0.0f; sV[sg_id][i] = 0.0f;\n"
        "                sPcol[sg_id][i] = 0u; sWay[sg_id][i] = 0u;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint i = 1u; i <= K; i++) {\n"
        "                if (sg_lid == 0u) sPcol[sg_id][0] = uchar(i);\n"
        "                uint j0 = 0u;\n"
        "                for (uint j = sg_lid; j <= K; j += 32u) {\n"
        "                    sMinv[sg_id][j] = FLT_MAX; sUsed[sg_id][j] = 0u;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint step = 0u; step <= K; step++) {\n"
        "                    if (sg_lid == 0u) sUsed[sg_id][j0] = 1u;\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    uint i0 = sPcol[sg_id][j0];\n"
        "                    bool vi = (i0 <= ma);\n"
        "                    float2 xi = vi ? sX[sg_id][i0 - 1u] : float2(0.0f);\n"
        "                    float dxi = vi ? sDx[sg_id][i0 - 1u] : 0.0f;\n"
        "                    float ui0 = sU[sg_id][i0];\n"
        "                    float ldel = FLT_MAX;\n"
        "                    uint lj1 = TDA_NONE;\n"
        "                    for (uint j = 1u + sg_lid; j <= K; j += 32u) {\n"
        "                        if (sUsed[sg_id][j] != 0u) continue;\n"
        "                        float a_ij = 0.0f;\n"
        "                        if (vi && j <= mb) {\n"
        "                            float2 yj = sY[sg_id][j - 1u];\n"
        "                            float c = max(fabs(xi.x - yj.x), fabs(xi.y - yj.y));\n"
        "                            float cp = is_w2 ? (c * c) : c;\n"
        "                            a_ij = min(0.0f, cp - dxi - sDy[sg_id][j - 1u]);\n"
        "                        }\n"
        "                        float cur = a_ij - ui0 - sV[sg_id][j];\n"
        "                        float mv = sMinv[sg_id][j];\n"
        "                        if (cur < mv) { mv = cur; sMinv[sg_id][j] = mv; sWay[sg_id][j] = uchar(j0); }\n"
        "                        if (mv < ldel || (mv == ldel && j < lj1)) { ldel = mv; lj1 = j; }\n"
        "                    }\n"
        "                    float delta = simd_min(ldel);\n"
        "                    uint j1 = simd_min((ldel == delta) ? lj1 : TDA_NONE);\n"
        "                    for (uint j = sg_lid; j <= K; j += 32u) {\n"
        "                        if (sUsed[sg_id][j] != 0u) {\n"
        "                            sU[sg_id][sPcol[sg_id][j]] += delta;\n"
        "                            sV[sg_id][j] -= delta;\n"
        "                        } else {\n"
        "                            sMinv[sg_id][j] -= delta;\n"
        "                        }\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    j0 = j1;\n"
        "                    if (sPcol[sg_id][j0] == 0u) break;\n"
        "                }\n"
        "                if (sg_lid == 0u) {\n"
        "                    while (j0 != 0u) {\n"
        "                        uint j1 = sWay[sg_id][j0];\n"
        "                        sPcol[sg_id][j0] = sPcol[sg_id][j1];\n"
        "                        j0 = j1;\n"
        "                    }\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            // Zero-cancellation positive cost sum\n"
        "            for (uint j = sg_lid; j < mb; j += 32u) sUsed[sg_id][j] = 0u;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float ls = 0.0f;\n"
        "            for (uint j = 1u + sg_lid; j <= K; j += 32u) {\n"
        "                uint i = sPcol[sg_id][j];\n"
        "                if (i == 0u || i > ma) continue;\n"
        "                uint ii = i - 1u;\n"
        "                if (j <= mb) {\n"
        "                    uint jj = j - 1u;\n"
        "                    float2 xi = sX[sg_id][ii], yj = sY[sg_id][jj];\n"
        "                    float c = max(fabs(xi.x - yj.x), fabs(xi.y - yj.y));\n"
        "                    float cp = is_w2 ? (c * c) : c;\n"
        "                    if (cp < sDx[sg_id][ii] + sDy[sg_id][jj]) {\n"
        "                        ls += cp; sUsed[sg_id][jj] = 1u; continue;\n"
        "                    }\n"
        "                }\n"
        "                ls += sDx[sg_id][ii];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint j = sg_lid; j < mb; j += 32u) {\n"
        "                if (sUsed[sg_id][j] == 0u) ls += sDy[sg_id][j];\n"
        "            }\n"
        "            ls = simd_sum(ls);\n"
        "            ans = sc * (is_w2 ? sqrt(ls) : ls);\n"
        "        }\n"
        "    }\n"
        "    if (sg_lid == 0u) {\n"
        "        if (!isfinite(ans)) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (P.write_matrix != 0u) {\n"
        "            out_buf[ulong(ab.x) * ulong(P.batch) + ab.y] = ans;\n"
        "            out_buf[ulong(ab.y) * ulong(P.batch) + ab.x] = ans;\n"
        "            if (ab.y == ab.x + 1u) out_buf[ulong(ab.x) * ulong(P.batch) + ab.x] = 0.0f;\n"
        "            if (ab.x == 0u && ab.y == P.batch - 1u) out_buf[ulong(ab.y) * ulong(P.batch) + ab.y] = 0.0f;\n"
        "        } else out_buf[p] = ans;\n"
        "    }\n"
        "}\n"
        "\n"
        "// General 1-TG-per-pair Jonker-Volgenant Wasserstein for M in 65..256\n"
        "kernel void tda_dist_wass256_tg(\n"
        "    device const float2 *diagrams [[buffer(0)]],\n"
        "    device const uint *bar_counts [[buffer(1)]],\n"
        "    device float *out_buf [[buffer(2)]],\n"
        "    device TdaStat *stat [[buffer(3)]],\n"
        "    constant TdaDistP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (bid >= P.p_count) return;\n"
        "    uint p = P.p_start + bid;\n"
        "    uint2 ab = dev_decode_ut(p, P.batch);\n"
        "    uint ma = P.has_bc != 0u ? bar_counts[ab.x] : P.max_bars;\n"
        "    uint mb = P.has_bc != 0u ? bar_counts[ab.y] : P.max_bars;\n"
        "    bool is_w2 = (P.metric == 2u);\n"
        "    device const float2 *Xd = diagrams + ulong(ab.x) * ulong(P.max_bars);\n"
        "    device const float2 *Yd = diagrams + ulong(ab.y) * ulong(P.max_bars);\n"
        "    threadgroup float2 sX[256], sY[256];\n"
        "    threadgroup float sDx[256], sDy[256], sU[257], sV[257], sMinv[257], rval[256];\n"
        "    threadgroup ushort sPcol[257], sWay[257], ridx[256];\n"
        "    threadgroup uchar sUsed[257];\n"
        "    float lmax = 0.0f;\n"
        "    if (lid < ma) { float2 v = Xd[lid]; sX[lid] = v; lmax = max(lmax, max(fabs(v.x), fabs(v.y))); }\n"
        "    if (lid < mb) { float2 v = Yd[lid]; sY[lid] = v; lmax = max(lmax, max(fabs(v.x), fabs(v.y))); }\n"
        "    rval[lid] = lmax;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) rval[lid] = max(rval[lid], rval[lid + s]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float sc = rval[0], ans = 0.0f;\n"
        "    if (sc > 0.0f && (ma > 0u || mb > 0u)) {\n"
        "        if (lid < ma) { float2 v = sX[lid] / sc; sX[lid] = v; float dg = 0.5f * (v.y - v.x); sDx[lid] = is_w2 ? dg * dg : dg; }\n"
        "        if (lid < mb) { float2 v = sY[lid] / sc; sY[lid] = v; float dg = 0.5f * (v.y - v.x); sDy[lid] = is_w2 ? dg * dg : dg; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint K = max(ma, mb);\n"
        "        if (ma == 0u || mb == 0u) {\n"
        "            float ls = (lid < ma ? sDx[lid] : 0.0f) + (lid < mb ? sDy[lid] : 0.0f);\n"
        "            rval[lid] = ls;\n"
        "            for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid < s) rval[lid] += rval[lid + s];\n"
        "            }\n"
        "            ans = sc * (is_w2 ? sqrt(rval[0]) : rval[0]);\n"
        "        } else {\n"
        "            for (uint i = lid; i <= K; i += 256u) { sU[i] = 0.0f; sV[i] = 0.0f; sPcol[i] = 0u; sWay[i] = 0u; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint i = 1u; i <= K; i++) {\n"
        "                if (lid == 0u) sPcol[0] = ushort(i);\n"
        "                uint j0 = 0u;\n"
        "                for (uint j = lid; j <= K; j += 256u) { sMinv[j] = FLT_MAX; sUsed[j] = 0u; }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint step = 0u; step <= K; step++) {\n"
        "                    if (lid == 0u) sUsed[j0] = 1u;\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    uint i0 = sPcol[j0]; bool vi = (i0 <= ma);\n"
        "                    float2 xi = vi ? sX[i0 - 1u] : float2(0.0f);\n"
        "                    float dxi = vi ? sDx[i0 - 1u] : 0.0f;\n"
        "                    float ui0 = sU[i0];\n"
        "                    float ldel = FLT_MAX; uint lj1 = 65535u;\n"
        "                    uint j = 1u + lid;\n"
        "                    if (j <= K && sUsed[j] == 0u) {\n"
        "                        float a_ij = 0.0f;\n"
        "                        if (vi && j <= mb) {\n"
        "                            float2 yj = sY[j - 1u];\n"
        "                            float c = max(fabs(xi.x - yj.x), fabs(xi.y - yj.y));\n"
        "                            float cp = is_w2 ? c * c : c;\n"
        "                            a_ij = min(0.0f, cp - dxi - sDy[j - 1u]);\n"
        "                        }\n"
        "                        float cur = a_ij - ui0 - sV[j];\n"
        "                        float mv = sMinv[j];\n"
        "                        if (cur < mv) { mv = cur; sMinv[j] = mv; sWay[j] = ushort(j0); }\n"
        "                        ldel = mv; lj1 = j;\n"
        "                    }\n"
        "                    rval[lid] = ldel; ridx[lid] = ushort(lj1);\n"
        "                    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        if (lid < s) {\n"
        "                            if (rval[lid + s] < rval[lid] ||\n"
        "                                (rval[lid + s] == rval[lid] && ridx[lid + s] < ridx[lid])) {\n"
        "                                rval[lid] = rval[lid + s]; ridx[lid] = ridx[lid + s];\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    float delta = rval[0]; uint j1 = ridx[0];\n"
        "                    for (uint k = lid; k <= K; k += 256u) {\n"
        "                        if (sUsed[k] != 0u) { sU[sPcol[k]] += delta; sV[k] -= delta; }\n"
        "                        else sMinv[k] -= delta;\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    j0 = j1;\n"
        "                    uint p_next = sPcol[j0];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (p_next == 0u) break;\n"
        "                }\n"
        "                if (lid == 0u) {\n"
        "                    while (j0 != 0u) { uint j1 = sWay[j0]; sPcol[j0] = sPcol[j1]; j0 = j1; }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (lid < mb) sUsed[lid] = 0u;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float ls = 0.0f;\n"
        "            uint j = 1u + lid;\n"
        "            if (j <= K) {\n"
        "                uint i = sPcol[j];\n"
        "                if (i != 0u && i <= ma) {\n"
        "                    uint ii = i - 1u;\n"
        "                    bool matched_y = false;\n"
        "                    if (j <= mb) {\n"
        "                        uint jj = j - 1u;\n"
        "                        float c = max(fabs(sX[ii].x - sY[jj].x), fabs(sX[ii].y - sY[jj].y));\n"
        "                        float cp = is_w2 ? c * c : c;\n"
        "                        if (cp < sDx[ii] + sDy[jj]) { ls += cp; sUsed[jj] = 1u; matched_y = true; }\n"
        "                    }\n"
        "                    if (!matched_y) ls += sDx[ii];\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid < mb && sUsed[lid] == 0u) ls += sDy[lid];\n"
        "            rval[lid] = ls;\n"
        "            for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid < s) rval[lid] += rval[lid + s];\n"
        "            }\n"
        "            ans = sc * (is_w2 ? sqrt(rval[0]) : rval[0]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        if (!isfinite(ans)) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, TDA_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (P.write_matrix != 0u) {\n"
        "            out_buf[ulong(ab.x) * ulong(P.batch) + ab.y] = ans;\n"
        "            out_buf[ulong(ab.y) * ulong(P.batch) + ab.x] = ans;\n"
        "            if (ab.y == ab.x + 1u) out_buf[ulong(ab.x) * ulong(P.batch) + ab.x] = 0.0f;\n"
        "            if (ab.x == 0u && ab.y == P.batch - 1u) out_buf[ulong(ab.y) * ulong(P.batch) + ab.y] = 0.0f;\n"
        "        } else out_buf[p] = ans;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tda_dist_summary(\n"
        "    device const float *out_buf [[buffer(0)]],\n"
        "    device TdaStat *stat [[buffer(1)]],\n"
        "    device uint *sum_out [[buffer(2)]],\n"
        "    constant TdaDistP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    float ls = 0.0f, lpk = 0.0f; TdaSsq lsq = {0.0f, 0.0f};\n"
        "    if (fl == 0u) {\n"
        "        if (P.write_matrix != 0u) {\n"
        "            uint tot = P.batch * P.batch;\n"
        "            for (uint i = lid; i < tot; i += 256u) {\n"
        "                float v = out_buf[i];\n"
        "                ls += v; lpk = max(lpk, v); lsq = ssq_add(lsq, v);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint i = lid; i < P.p_count; i += 256u) {\n"
        "                float v = out_buf[P.p_start + i];\n"
        "                ls += v; lpk = max(lpk, v); lsq = ssq_add(lsq, v);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float ts[256], tp[256]; threadgroup TdaSsq tq[256];\n"
        "    ts[lid] = ls; tp[lid] = lpk; tq[lid] = lsq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            ts[lid] += ts[lid + s]; tp[lid] = max(tp[lid], tp[lid + s]);\n"
        "            tq[lid] = ssq_merge(tq[lid], tq[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        stat->total = ts[0]; stat->aux = tp[0]; stat->ssq = tq[0]; stat->peak = tp[0];\n"
        "        atomic_store_explicit(&stat->counts[0], P.p_count, memory_order_relaxed);\n"
        "        if (P.has_sum != 0u) {\n"
        "            write_summary(sum_out, fl, ts[0], tp[0], tp[0], P.p_count, 0u, 0u, 0u, 0u, 0u, 0u);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Pipeline Cache, Per-Slot MTLSharedEvent Scratch Pool & HETERO Tracker
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_FILL_U32,
    K_SCAN_BLOCKS,
    K_SCAN_ADD,
    K_RADIX_HIST,
    K_RADIX_SCATTER,
    K_H0_PRIM_SG32,
    K_H0_PRIM_TG256,
    K_H0_BORUVKA_TG256,
    K_H0_SUMMARY,
    K_RIPS_VAL_SCALE,
    K_RIPS_DEG_SG32,
    K_RIPS_CHECK_E,
    K_RIPS_FILL_SG32,
    K_RIPS_SCATTER_EDGES,
    K_RIPS_TRI_DEG_SG32,
    K_RIPS_CHECK_F,
    K_RIPS_TRI_EMIT_SG32,
    K_RIPS_SCATTER_TRIS,
    K_RIPS_FINALIZE,
    K_PH_VAL_ALL,
    K_PH_PREP_DIM,
    K_PH_CO_FILL,
    K_PH_APPARENT,
    K_PH_SET_IND,
    K_PH_WAVE_REDUCE,
    K_PH_WAVE_FINALIZE,
    K_PH_WAVE_RESET,
    K_PH_TAIL_EXACT,
    K_PH_EMIT_PAIRS,
    K_PH_H0_PREP,
    K_PH_H0_APP,
    K_PH_H0_JUMP,
    K_PH_H0_FILTER,
    K_PH_H0_BOR_IND,
    K_PH_H0_BOR_RESET,
    K_PH_H0_BOR_MIN,
    K_PH_H0_BOR_HOOK,
    K_PH_H0_BOR_APPLY,
    K_PH_H0_BOR_COMPACT,
    K_PH_H0_FINISH,
    K_PH_FINALIZE,
    K_CUB_VALIDATE,
    K_CUB_RWS,
    K_CUB_TRACE_H0,
    K_CUB_TRACE_DUAL,
    K_CUB_UF_SOLVE,
    K_CUB_3D_H1_SOLVE,
    K_CUB_FINALIZE,
    K_VEC_VALIDATE,
    K_VEC_PI_MMA_SG32,
    K_VEC_PL_BETTI,
    K_VEC_SUMMARY,
    K_DIST_VALIDATE,
    K_DIST_BN64_SG32,
    K_DIST_BN256_TG,
    K_DIST_WASS64_SG32,
    K_DIST_WASS256_TG,
    K_DIST_SUMMARY,
    K_COUNT
};

static const char *const k_tda_names[K_COUNT] = {
    "tda_zero_u32",         "tda_fill_u32",         "tda_scan_blocks",
    "tda_scan_add",         "tda_radix_hist",       "tda_radix_scatter",
    "tda_h0_prim_sg32",     "tda_h0_prim_tg256",    "tda_h0_boruvka_tg256",
    "tda_h0_summary",       "tda_rips_val_scale",   "tda_rips_deg_sg32",
    "tda_rips_check_e",     "tda_rips_fill_sg32",   "tda_rips_scatter_edges",
    "tda_rips_tri_deg_sg32","tda_rips_check_f",     "tda_rips_tri_emit_sg32",
    "tda_rips_scatter_tris","tda_rips_finalize",    "tda_ph_val_all",
    "tda_ph_prep_dim",      "tda_ph_co_fill",       "tda_ph_apparent",
    "tda_ph_set_ind",       "tda_ph_wave_reduce",
    "tda_ph_wave_finalize", "tda_ph_wave_reset",    "tda_ph_tail_exact",
    "tda_ph_emit_pairs",    "tda_ph_h0_prep",       "tda_ph_h0_app",
    "tda_ph_h0_jump",       "tda_ph_h0_filter",     "tda_ph_h0_bor_ind",
    "tda_ph_h0_bor_reset",  "tda_ph_h0_bor_min",    "tda_ph_h0_bor_hook",
    "tda_ph_h0_bor_apply",  "tda_ph_h0_bor_compact","tda_ph_h0_finish",
    "tda_ph_finalize",
    "tda_cub_validate",     "tda_cub_rws",          "tda_cub_trace_h0",
    "tda_cub_trace_dual",   "tda_cub_uf_solve",     "tda_cub_3d_h1_solve",
    "tda_cub_finalize",     "tda_vec_validate",     "tda_vec_pi_mma_sg32",
    "tda_vec_pl_betti",     "tda_vec_summary",      "tda_dist_validate",
    "tda_dist_bn64_sg32",   "tda_dist_bn256_tg",    "tda_dist_wass64_sg32",
    "tda_dist_wass256_tg",  "tda_dist_summary",
};

typedef struct tda_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct tda_gpu_cache *next;
} tda_gpu_cache;

static pthread_mutex_t g_tda_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static tda_gpu_cache *g_tda_cache_head = NULL;

static void clear_tda_cache(tda_gpu_cache *c)
{
    if (c == NULL) return;
    c->lib = nil;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
}

static tda_gpu_cache *get_tda_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_tda_cache_lock);
    for (tda_gpu_cache *p = g_tda_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_tda_cache_lock);
            return p;
        }
    }
    NSString *src = [[tda_metal_source_part1()
        stringByAppendingString:tda_metal_source_part2()]
        stringByAppendingString:tda_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile tda Metal library");
        pthread_mutex_unlock(&g_tda_cache_lock);
        return NULL;
    }
    tda_gpu_cache *node = (tda_gpu_cache *)calloc(1u, sizeof(tda_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating tda GPU cache");
        pthread_mutex_unlock(&g_tda_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_tda_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing tda Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build tda compute pipeline");
            ok = 0;
            break;
        }
    }
    if (!ok) {
        clear_tda_cache(node);
        free(node);
        pthread_mutex_unlock(&g_tda_cache_lock);
        return NULL;
    }
    node->next = g_tda_cache_head;
    g_tda_cache_head = node;
    pthread_mutex_unlock(&g_tda_cache_lock);
    return node;
}

static inline int pso_fits(const tda_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const tda_gpu_cache *c, int k, uint32_t tg)
{
    return pso_fits(c, k, tg) && c->pso[k].threadExecutionWidth == 32u;
}

enum {
    SC_0 = 0, SC_1, SC_2, SC_3, SC_4, SC_5, SC_6, SC_7,
    SC_8, SC_9, SC_10, SC_11, SC_12, SC_13, SC_14, SC_15, SC_DUMMY,
    SC_PRIV_COUNT
};

enum { SH_STAT = 0, SH_AUX0, SH_COUNT };

typedef struct tda_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} tda_need;

@interface BmTdaScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmTdaScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmTdaScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmTdaScratch *> *_free;
}
- (BmTdaScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmTdaScratch *)sc;
@end

@implementation BmTdaScratchPool
- (instancetype)init
{
    if ((self = [super init]) != nil) {
        pthread_mutex_init(&_lock, NULL);
        _free = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmTdaScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmTdaScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmTdaScratch *cand = _free[i];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            picked = cand;
            [_free removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (picked != nil) return picked;
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (ev == nil) return nil;
    BmTdaScratch *sc = [[BmTdaScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmTdaScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < TDA_POOL_KEEP) {
        [_free addObject:sc];
    } else {
        for (NSUInteger i = 0u; i < _free.count; i++) {
            if (_free[i].doneEvent.signaledValue >= _free[i].doneSig) {
                _free[i] = sc;
                break;
            }
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

static int sc_prepare(BmTdaScratch *sc, id<MTLDevice> dev, const tda_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > TDA_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > TDA_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        size_t sz = req > 64u ? req : 64u;
        if (sc->_priv[i] == nil || sc->_priv[i].length < sz) {
            sc->_priv[i] =
                [dev newBufferWithLength:sz
                                 options:MTLResourceStorageModePrivate];
            if (sc->_priv[i] == nil) return 0;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        size_t sz = req > 64u ? req : 64u;
        if (sc->_sh[i] == nil || sc->_sh[i].length < sz) {
            sc->_sh[i] =
                [dev newBufferWithLength:sz
                                 options:MTLResourceStorageModeShared];
            if (sc->_sh[i] == nil) return 0;
        }
    }
    return 1;
}

enum { TOP_H0 = 0, TOP_VEC = 1, TOP_DIST = 2, TOP_COUNT = 3 };
#define TDA_HETERO_SLOTS 8u

typedef struct tda_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} tda_hetero_track;

struct bm_gpu_tda {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    tda_gpu_cache *cache;
    BmTdaScratchPool *pool;
    bm_tda_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    tda_hetero_track tracks[TOP_COUNT][TDA_HETERO_SLOTS];
    uint32_t next_evict[TOP_COUNT];
};

static pthread_mutex_t g_tda_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static tda_gpu_cache *lazy_cache_build(bm_gpu_tda *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    tda_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_tda_build_lock);
    if (c->cache == NULL) {
        tda_gpu_cache *built = get_tda_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    tda_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_tda_build_lock);
    return out;
}

static tda_gpu_cache *lazy_cache_get(const bm_gpu_tda *ctx_in)
{
    return lazy_cache_build((bm_gpu_tda *)ctx_in, NULL, 0u);
}

static inline uint64_t tda_shape_key(uint32_t op, uint64_t a, uint64_t b,
                                     uint64_t c, uint64_t d)
{
    uint64_t h = ((uint64_t)op + 1ull) * 0x9E3779B97F4A7C15ull;
    h ^= a * 0xBF58476D1CE4E5B9ull;
    h ^= (b + 0x94D049BB133111EBull + (h << 6) + (h >> 2));
    h ^= (c + 0x517CC1B727220A95ull + (h << 6) + (h >> 2));
    h ^= (d + 0xD6E8FEB86659FD93ull + (h << 6) + (h >> 2));
    h ^= h >> 31;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static tda_hetero_track *hetero_find_locked(bm_gpu_tda *ctx, uint32_t op,
                                            uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < TDA_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % TDA_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    tda_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_tda *ctx, uint32_t op, uint64_t key,
                                 double init_frac, int *is_probe_out)
{
    *is_probe_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    tda_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    uint32_t c = tr->calls++;
    double f = tr->frac;
    if (c == 0u) {
        // Call 0 warms clocks/caches without skewing EMA rates
        *is_probe_out = 0;
        f = init_frac;
    } else if (c <= TDA_HETERO_CAL_CALLS) {
        *is_probe_out = 1;
        f = (c == 1u) ? init_frac : tr->frac;
    } else if ((c & (TDA_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (f <= 0.0) f = TDA_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (c == TDA_HETERO_ALONE_TICK) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_tda *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    tda_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = tr->gpu_rate <= 0.0
                               ? r
                               : (1.0 - TDA_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     TDA_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (c_items > 0u && g_items == 0u) {
        if (tr->cpu_alone_ns <= 0.0 || wall_ns < tr->cpu_alone_ns * 0.9) {
            tr->cpu_alone_ns = wall_ns;
        } else {
            tr->cpu_alone_ns = 0.5 * tr->cpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)c_items / wall_ns;
            tr->cpu_rate = tr->cpu_rate <= 0.0
                               ? r
                               : (1.0 - TDA_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     TDA_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    double oh = (double)TDA_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * TDA_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * TDA_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - TDA_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           TDA_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * TDA_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * TDA_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - TDA_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           TDA_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < TDA_HETERO_MIN_FRAC) nf = 0.0;
        else if (nf > TDA_HETERO_MAX_FRAC) nf = 1.0;
        if (tr->gpu_alone_ns > 0.0 && wall_ns > tr->gpu_alone_ns * 1.03) {
            nf = 1.0;
        }
        if (fabs(nf - tr->frac) >= TDA_HETERO_HYSTERESIS || tr->frac <= 0.0 ||
            tr->frac >= 1.0) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static uint32_t choose_aligned_split(uint32_t total, double frac, uint64_t step)
{
    if (total <= 1u || step == 0ull || step >= (uint64_t)total) return 0u;
    if (frac <= 0.0 || frac >= 1.0) return 0u;
    uint64_t max_k = ((uint64_t)total - 1ull) / step;
    if (max_k == 0ull) return 0u;
    double raw = (frac * (double)total) / (double)step;
    uint64_t k = (uint64_t)(raw + 0.5);
    if (k < 1ull) k = 1ull;
    if (k > max_k) k = max_k;
    return (uint32_t)(k * step);
}

bm_status bm_gpu_tda_create(void *device, void *queue, bm_tda_mode mode,
                            bm_gpu_tda **out, char *message,
                            size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_tda_mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_msg(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
        }
        if (q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device mismatch");
            return BM_ERR_ARG;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "failed to create Metal queue");
                return BM_ERR_METAL;
            }
        }
        BmTdaScratchPool *pool = [[BmTdaScratchPool alloc] init];
        if (pool == nil) {
            set_msg(message, message_size, "failed to create scratch pool");
            return BM_ERR_MEMORY;
        }
        bm_gpu_tda *ctx = (bm_gpu_tda *)calloc(1u, sizeof(bm_gpu_tda));
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory allocating context");
            return BM_ERR_MEMORY;
        }
        ctx->dev = dev;
        ctx->queue = q;
        ctx->pool = pool;
        ctx->mode = mode;
        ctx->split_override = 0.0f;
        pthread_mutex_init(&ctx->cal_lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_TDA_CPU && mode != BM_TDA_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_tda_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_tda_free(bm_gpu_tda *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->cal_lock);
        ctx->pool = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_tda_set_split(bm_gpu_tda *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static inline int any_private_bufs(const bm_tda_buf *bufs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (bufs[i].buf != NULL &&
            is_private_buf((__bridge id<MTLBuffer>)bufs[i].buf)) {
            return 1;
        }
    }
    return 0;
}

static inline void *shared_ptr(bm_tda_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint8_t *)mb.contents + b.off;
}

static bm_status wait_cb_sc(id<MTLCommandBuffer> cb, BmTdaScratch *sc,
                            int want_gpu_ts, double *gpu_ns_out)
{
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sc.doneSig) {
        if (bm_cpu_now_ns() - t0 > TDA_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    if (want_gpu_ts) {
        [cb waitUntilCompleted];
        if (gpu_ns_out != NULL) {
            CFTimeInterval s = cb.GPUStartTime, e = cb.GPUEndTime;
            *gpu_ns_out = (e > s) ? (e - s) * 1e9 : 0.0;
        }
    } else if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// Low-Level Encoding Helpers (Zero, Fill, 3-Level Scan, 8-Bit Radix Sort)
// ---------------------------------------------------------------------------

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc,
                         const tda_gpu_cache *c, id<MTLBuffer> buf, size_t off,
                         uint32_t count)
{
    if (count == 0u) return;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&count length:sizeof(count) atIndex:1];
    uint32_t n4 = div_up(count, 4u);
    uint32_t tg = n4 < TDA_TG ? n4 : TDA_TG;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n4, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void enc_fill_u32(id<MTLComputeCommandEncoder> enc,
                         const tda_gpu_cache *c, id<MTLBuffer> buf, size_t off,
                         uint32_t count, uint32_t val)
{
    if (count == 0u) return;
    uint32_t nv[2] = {count, val};
    [enc setComputePipelineState:c->pso[K_FILL_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:nv length:sizeof(nv) atIndex:1];
    uint32_t n4 = div_up(count, 4u);
    uint32_t tg = n4 < TDA_TG ? n4 : TDA_TG;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n4, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

// 3-level exclusive scan supporting up to 512^3 = 134,217,728 elements.
// Uses tmp0 (b1*4B), tmp1 (b1*4B), tmp2 (b2*4B), tmp3 (b2*4B), dummy (64B).
static void enc_scan_u32(id<MTLComputeCommandEncoder> enc,
                         const tda_gpu_cache *c, id<MTLBuffer> in_b,
                         id<MTLBuffer> out_b, id<MTLBuffer> tmp0,
                         id<MTLBuffer> tmp1, id<MTLBuffer> tmp2,
                         id<MTLBuffer> tmp3, id<MTLBuffer> dummy, uint32_t n)
{
    if (n == 0u) return;
    uint32_t b1 = div_up(n, TDA_SCAN_ELEMS);
    [enc setComputePipelineState:c->pso[K_SCAN_BLOCKS]];
    [enc setBuffer:in_b offset:0 atIndex:0];
    [enc setBuffer:out_b offset:0 atIndex:1];
    [enc setBuffer:tmp0 offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(b1, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    if (b1 == 1u) return;

    uint32_t b2 = div_up(b1, TDA_SCAN_ELEMS);
    [enc setComputePipelineState:c->pso[K_SCAN_BLOCKS]];
    [enc setBuffer:tmp0 offset:0 atIndex:0];
    [enc setBuffer:tmp1 offset:0 atIndex:1];
    [enc setBuffer:tmp2 offset:0 atIndex:2];
    [enc setBytes:&b1 length:sizeof(b1) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(b2, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    if (b2 > 1u) {
        [enc setComputePipelineState:c->pso[K_SCAN_BLOCKS]];
        [enc setBuffer:tmp2 offset:0 atIndex:0];
        [enc setBuffer:tmp3 offset:0 atIndex:1];
        [enc setBuffer:dummy offset:0 atIndex:2];
        [enc setBytes:&b2 length:sizeof(b2) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_SCAN_ADD]];
        [enc setBuffer:tmp1 offset:0 atIndex:0];
        [enc setBuffer:tmp3 offset:0 atIndex:1];
        [enc setBytes:&b1 length:sizeof(b1) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(b2, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_SCAN_ADD]];
    [enc setBuffer:out_b offset:0 atIndex:0];
    [enc setBuffer:tmp1 offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(b1, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
}

// 8-bit LSB radix pass reading count from stat->counts[count_slot].
// Returns whether output ended in idx_b (1) or idx_a (0).
static int enc_radix_sort(id<MTLComputeCommandEncoder> enc,
                          const tda_gpu_cache *c, id<MTLBuffer> keys,
                          id<MTLBuffer> idx_a, id<MTLBuffer> idx_b,
                          id<MTLBuffer> hist, id<MTLBuffer> hist_off,
                          id<MTLBuffer> s_t0, id<MTLBuffer> s_t1,
                          id<MTLBuffer> s_t2, id<MTLBuffer> s_t3,
                          id<MTLBuffer> dummy, id<MTLBuffer> stat_b,
                          uint32_t count_slot, uint32_t kstride,
                          uint32_t max_items, const uint32_t *word_seq,
                          const uint32_t *shift_seq, uint32_t n_passes)
{
    uint32_t n_blks = div_up(max_items > 0u ? max_items : 1u, 256u);
    if (n_blks > TDA_RADIX_BLKS) n_blks = TDA_RADIX_BLKS;
    if (n_blks == 0u) n_blks = 1u;
    uint32_t hlen = 256u * n_blks;
    int cur = 0;
    for (uint32_t p = 0u; p < n_passes; p++) {
        id<MTLBuffer> src = (cur == 0) ? idx_a : idx_b;
        id<MTLBuffer> dst = (cur == 0) ? idx_b : idx_a;
        uint32_t rp[4] = {count_slot, n_blks, word_seq[p], shift_seq[p]};

        [enc setComputePipelineState:c->pso[K_RADIX_HIST]];
        [enc setBuffer:keys offset:0 atIndex:0];
        [enc setBuffer:src offset:0 atIndex:1];
        [enc setBuffer:hist offset:0 atIndex:2];
        [enc setBuffer:stat_b offset:0 atIndex:3];
        [enc setBytes:rp length:sizeof(rp) atIndex:4];
        [enc setBytes:&kstride length:sizeof(kstride) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        enc_scan_u32(enc, c, hist, hist_off, s_t0, s_t1, s_t2, s_t3, dummy,
                     hlen);

        [enc setComputePipelineState:c->pso[K_RADIX_SCATTER]];
        [enc setBuffer:keys offset:0 atIndex:0];
        [enc setBuffer:src offset:0 atIndex:1];
        [enc setBuffer:dst offset:0 atIndex:2];
        [enc setBuffer:hist_off offset:0 atIndex:3];
        [enc setBuffer:stat_b offset:0 atIndex:4];
        [enc setBytes:rp length:sizeof(rp) atIndex:5];
        [enc setBytes:&kstride length:sizeof(kstride) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
        cur ^= 1;
    }
    return cur;
}

// ---------------------------------------------------------------------------
// Composable Single-CB _encode Implementations (Ops 1-3)
// ---------------------------------------------------------------------------

// 1. Batched H0 Persistence _encode
static bm_status encode_h0_internal(
    bm_gpu_tda *ctx, id<MTLCommandBuffer> cb, bm_tda_buf points,
    bm_tda_buf edge_uv, bm_tda_buf edge_w, bm_tda_buf death_out,
    bm_tda_buf beta0_out, bm_tda_buf total_pers_out, bm_tda_buf edges_out,
    bm_tda_buf summary, const bm_tda_h0_params *params, uint32_t b_start,
    uint32_t b_count, int want_summary, BmTdaScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_tda_h0_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> pt_b = (__bridge id<MTLBuffer>)points.buf;
    id<MTLBuffer> uv_b = (__bridge id<MTLBuffer>)edge_uv.buf;
    id<MTLBuffer> ew_b = (__bridge id<MTLBuffer>)edge_w.buf;
    id<MTLBuffer> do_b = (__bridge id<MTLBuffer>)death_out.buf;
    id<MTLBuffer> b0_b = (__bridge id<MTLBuffer>)beta0_out.buf;
    id<MTLBuffer> tp_b = (__bridge id<MTLBuffer>)total_pers_out.buf;
    id<MTLBuffer> eo_b = (__bridge id<MTLBuffer>)edges_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t B = params->batch, N = params->n_points, nm1 = N - 1u;
    const size_t d_len = B * nm1 * 4u, b0_len = B * 4u, eo_len = B * nm1 * 8u;
    if (!check_range(do_b, death_out.off, d_len) ||
        !check_range(b0_b, beta0_out.off, b0_len)) {
        return BM_ERR_ARG;
    }
    if (tp_b != nil && !check_range(tp_b, total_pers_out.off, b0_len)) {
        return BM_ERR_ARG;
    }
    if (eo_b != nil && !check_range(eo_b, edges_out.off, eo_len)) {
        return BM_ERR_ARG;
    }
    if (sm_b != nil && !check_range(sm_b, summary.off, TDA_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    size_t pt_len = 0u, uv_len = 0u, ew_len = 0u;
    if (params->input_kind == BM_TDA_H0_POINTS) {
        pt_len = B * N * params->dim * 4u;
        if (!check_range(pt_b, points.off, pt_len)) return BM_ERR_ARG;
    } else {
        uv_len = B * params->n_edges * 8u;
        ew_len = B * params->n_edges * 4u;
        if (!check_range(uv_b, edge_uv.off, uv_len) ||
            !check_range(ew_b, edge_w.off, ew_len)) {
            return BM_ERR_ARG;
        }
    }

    tda_mtl_range outs[5] = {
        {do_b, death_out.off, d_len},
        {b0_b, beta0_out.off, b0_len},
        {tp_b, total_pers_out.off, tp_b != nil ? b0_len : 0u},
        {eo_b, edges_out.off, eo_b != nil ? eo_len : 0u},
        {sm_b, summary.off, sm_b != nil ? TDA_SUM_BYTES : 0u},
    };
    tda_mtl_range ins[3] = {
        {pt_b, points.off, pt_len},
        {uv_b, edge_uv.off, uv_len},
        {ew_b, edge_w.off, ew_len},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    const tda_gpu_cache *c = lazy_cache_get(ctx);
    const int use_sg32 = (params->input_kind == BM_TDA_H0_POINTS && N <= 512u);
    const uint32_t sg_tg = (N <= 256u) ? 128u : 256u;
    if (!pso_fits(c, K_ZERO_U32, TDA_TG) || !pso_fits(c, K_H0_SUMMARY, TDA_TG)) {
        return BM_ERR_METAL;
    }
    if (use_sg32) {
        if (!pso_fits_sg32(c, K_H0_PRIM_SG32, sg_tg)) return BM_ERR_METAL;
    } else if (params->input_kind == BM_TDA_H0_POINTS) {
        if (!pso_fits(c, K_H0_PRIM_TG256, TDA_TG)) return BM_ERR_METAL;
    } else {
        if (!pso_fits(c, K_H0_BORUVKA_TG256, TDA_TG)) return BM_ERR_METAL;
    }

    tda_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TdaStatHost);
    need.priv[SC_DUMMY] = 64u;
    if (!use_sg32 && params->input_kind == BM_TDA_H0_POINTS) {
        need.priv[SC_0] = (size_t)b_count * N * 4u;
        need.priv[SC_1] = (size_t)b_count * N * 4u;
    } else if (params->input_kind == BM_TDA_H0_EDGES) {
        need.priv[SC_0] = (size_t)b_count * 5u * N * 4u;
    }

    BmTdaScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    TdaH0P hp = {params->batch,
                 params->n_points,
                 params->dim,
                 params->n_edges,
                 params->use_max_radius,
                 params->max_radius,
                 b_start,
                 b_count,
                 tp_b != nil ? 1u : 0u,
                 eo_b != nil ? 1u : 0u,
                 sm_b != nil ? 1u : 0u,
                 0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                 (uint32_t)(sizeof(TdaStatHost) / 4u));

    if (b_count > 0u) {
        if (use_sg32) {
            [enc setComputePipelineState:c->pso[K_H0_PRIM_SG32]];
            [enc setBuffer:pt_b offset:points.off atIndex:0];
            [enc setBuffer:do_b offset:death_out.off atIndex:1];
            [enc setBuffer:b0_b offset:beta0_out.off atIndex:2];
            [enc setBuffer:(tp_b != nil ? tp_b : sc->_priv[SC_DUMMY])
                    offset:(tp_b != nil ? total_pers_out.off : 0u)
                   atIndex:3];
            [enc setBuffer:(eo_b != nil ? eo_b : sc->_priv[SC_DUMMY])
                    offset:(eo_b != nil ? edges_out.off : 0u)
                   atIndex:4];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
            [enc setBytes:&hp length:sizeof(hp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(sg_tg, 1u, 1u)];
        } else if (params->input_kind == BM_TDA_H0_POINTS) {
            [enc setComputePipelineState:c->pso[K_H0_PRIM_TG256]];
            [enc setBuffer:pt_b offset:points.off atIndex:0];
            [enc setBuffer:do_b offset:death_out.off atIndex:1];
            [enc setBuffer:b0_b offset:beta0_out.off atIndex:2];
            [enc setBuffer:(tp_b != nil ? tp_b : sc->_priv[SC_DUMMY])
                    offset:(tp_b != nil ? total_pers_out.off : 0u)
                   atIndex:3];
            [enc setBuffer:(eo_b != nil ? eo_b : sc->_priv[SC_DUMMY])
                    offset:(eo_b != nil ? edges_out.off : 0u)
                   atIndex:4];
            [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:5];
            [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:6];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
            [enc setBytes:&hp length:sizeof(hp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->pso[K_H0_BORUVKA_TG256]];
            [enc setBuffer:uv_b offset:edge_uv.off atIndex:0];
            [enc setBuffer:ew_b offset:edge_w.off atIndex:1];
            [enc setBuffer:do_b offset:death_out.off atIndex:2];
            [enc setBuffer:b0_b offset:beta0_out.off atIndex:3];
            [enc setBuffer:(tp_b != nil ? tp_b : sc->_priv[SC_DUMMY])
                    offset:(tp_b != nil ? total_pers_out.off : 0u)
                   atIndex:4];
            [enc setBuffer:(eo_b != nil ? eo_b : sc->_priv[SC_DUMMY])
                    offset:(eo_b != nil ? edges_out.off : 0u)
                   atIndex:5];
            [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:6];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
            [enc setBytes:&hp length:sizeof(hp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
        }
    }

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_H0_SUMMARY]];
        [enc setBuffer:do_b offset:death_out.off atIndex:0];
        [enc setBuffer:b0_b offset:beta0_out.off atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u)
               atIndex:3];
        [enc setBytes:&hp length:sizeof(hp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_tda_h0_persistence_f32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf points, bm_tda_buf edge_uv,
    bm_tda_buf edge_w, bm_tda_buf death_out, bm_tda_buf beta0_out,
    bm_tda_buf total_pers_out, bm_tda_buf edges_out, bm_tda_buf summary,
    const bm_tda_h0_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_h0_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, points, edge_uv, edge_w,
            death_out, beta0_out, total_pers_out, edges_out, summary, params,
            0u, params->batch, 0, NULL);
    }
}

// 2. Single-CB Vietoris-Rips Clique Complex Builder _encode
static bm_status encode_rips_internal(
    bm_gpu_tda *ctx, id<MTLCommandBuffer> cb, bm_tda_buf points,
    bm_tda_buf counts_out, bm_tda_buf edge_bdy_out, bm_tda_buf edge_diam_out,
    bm_tda_buf edge_macaulay_out, bm_tda_buf tri_bdy_out,
    bm_tda_buf tri_diam_out, bm_tda_buf tri_verts_out,
    bm_tda_buf tri_macaulay_out, bm_tda_buf summary,
    const bm_tda_rips_params *params, BmTdaScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_tda_rips_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> pt_b = (__bridge id<MTLBuffer>)points.buf;
    id<MTLBuffer> ct_b = (__bridge id<MTLBuffer>)counts_out.buf;
    id<MTLBuffer> eb_b = (__bridge id<MTLBuffer>)edge_bdy_out.buf;
    id<MTLBuffer> ed_b = (__bridge id<MTLBuffer>)edge_diam_out.buf;
    id<MTLBuffer> em_b = (__bridge id<MTLBuffer>)edge_macaulay_out.buf;
    id<MTLBuffer> tb_b = (__bridge id<MTLBuffer>)tri_bdy_out.buf;
    id<MTLBuffer> td_b = (__bridge id<MTLBuffer>)tri_diam_out.buf;
    id<MTLBuffer> tv_b = (__bridge id<MTLBuffer>)tri_verts_out.buf;
    id<MTLBuffer> tm_b = (__bridge id<MTLBuffer>)tri_macaulay_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t N = params->n_points, D = params->dim;
    const size_t me = params->max_edges, mt = params->max_tris;
    if (!check_range(pt_b, points.off, (size_t)N * D * 4u) ||
        !check_range(ct_b, counts_out.off, 12u) ||
        !check_range(eb_b, edge_bdy_out.off, me * 8u) ||
        !check_range(ed_b, edge_diam_out.off, me * 4u)) {
        return BM_ERR_ARG;
    }
    if (em_b != nil && !check_range(em_b, edge_macaulay_out.off, me * 8u)) {
        return BM_ERR_ARG;
    }
    if (mt > 0u) {
        if (!check_range(tb_b, tri_bdy_out.off, mt * 12u)) return BM_ERR_ARG;
        if (td_b != nil && !check_range(td_b, tri_diam_out.off, mt * 4u)) {
            return BM_ERR_ARG;
        }
        if (tv_b != nil && !check_range(tv_b, tri_verts_out.off, mt * 12u)) {
            return BM_ERR_ARG;
        }
        if (tm_b != nil && !check_range(tm_b, tri_macaulay_out.off, mt * 8u)) {
            return BM_ERR_ARG;
        }
    } else if (tb_b != nil || td_b != nil || tv_b != nil || tm_b != nil) {
        return BM_ERR_ARG;
    }
    if (sm_b != nil && !check_range(sm_b, summary.off, TDA_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    tda_mtl_range outs[9] = {
        {ct_b, counts_out.off, 12u},
        {eb_b, edge_bdy_out.off, me * 8u},
        {ed_b, edge_diam_out.off, me * 4u},
        {em_b, edge_macaulay_out.off, em_b != nil ? me * 8u : 0u},
        {tb_b, tri_bdy_out.off, mt > 0u ? mt * 12u : 0u},
        {td_b, tri_diam_out.off, td_b != nil ? mt * 4u : 0u},
        {tv_b, tri_verts_out.off, tv_b != nil ? mt * 12u : 0u},
        {tm_b, tri_macaulay_out.off, tm_b != nil ? mt * 8u : 0u},
        {sm_b, summary.off, sm_b != nil ? TDA_SUM_BYTES : 0u},
    };
    tda_mtl_range ins[1] = {{pt_b, points.off, (size_t)N * D * 4u}};
    if (check_mtl_overlaps(outs, 9u, ins, 1u)) return BM_ERR_ARG;

    const tda_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TDA_TG) ||
        !pso_fits(c, K_SCAN_BLOCKS, TDA_TG) ||
        !pso_fits(c, K_SCAN_ADD, TDA_TG) ||
        !pso_fits(c, K_RADIX_HIST, TDA_TG) ||
        !pso_fits(c, K_RADIX_SCATTER, TDA_TG) ||
        !pso_fits(c, K_RIPS_VAL_SCALE, TDA_TG) ||
        !pso_fits_sg32(c, K_RIPS_DEG_SG32, TDA_TG) ||
        !pso_fits(c, K_RIPS_CHECK_E, 1u) ||
        !pso_fits_sg32(c, K_RIPS_FILL_SG32, TDA_TG) ||
        !pso_fits(c, K_RIPS_SCATTER_EDGES, TDA_TG) ||
        !pso_fits_sg32(c, K_RIPS_TRI_DEG_SG32, TDA_TG) ||
        !pso_fits(c, K_RIPS_CHECK_F, 1u) ||
        !pso_fits_sg32(c, K_RIPS_TRI_EMIT_SG32, TDA_TG) ||
        !pso_fits(c, K_RIPS_SCATTER_TRIS, TDA_TG) ||
        !pso_fits(c, K_RIPS_FINALIZE, TDA_TG)) {
        return BM_ERR_METAL;
    }

    const size_t max_scan_n = me > (size_t)N ? me : (size_t)N;
    const size_t hlen = (size_t)256u * TDA_RADIX_BLKS;
    const size_t scan_b1 =
        div_up((uint32_t)(max_scan_n > hlen ? max_scan_n : hlen),
               TDA_SCAN_ELEMS);
    const size_t max_idx = me > mt ? me : mt;

    tda_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TdaStatHost);
    need.priv[SC_0] = (size_t)(N + 1u) * 4u;             // deg / row_off
    need.priv[SC_1] = (size_t)(N + 1u) * 4u;             // row_off
    need.priv[SC_2] = me * 4u;                           // csr_col
    need.priv[SC_3] = me * 4u;                           // csr_src
    need.priv[SC_4] = me * 4u;                           // csr_dist
    need.priv[SC_5] = me * 4u;                           // orig_to_sorted
    need.priv[SC_6] = (me * 8u > mt * 12u ? me * 8u : mt * 12u); // radix keys
    need.priv[SC_7] = max_idx * 4u;                      // idx_a
    need.priv[SC_8] = max_idx * 4u;                      // idx_b
    need.priv[SC_9] = hlen * 4u;                         // radix hist
    need.priv[SC_10] = hlen * 4u;                        // radix hist_off
    need.priv[SC_11] = (scan_b1 > (me + 1u) ? scan_b1 : (me + 1u)) * 4u; // tmp0 / tri_deg
    need.priv[SC_12] = (scan_b1 > (me + 1u) ? scan_b1 : (me + 1u)) * 4u; // tmp1 / tri_off
    need.priv[SC_13] = 2048u * 4u;                       // scan tmp2
    need.priv[SC_15] = 2048u * 4u;                       // scan tmp3
    need.priv[SC_14] = mt > 0u ? mt * 32u : 64u;         // TriRaw
    need.priv[SC_DUMMY] = 64u;

    BmTdaScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    TdaRipsP rp = {N,
                   D,
                   params->max_radius,
                   params->max_edges,
                   params->max_tris,
                   em_b != nil ? 1u : 0u,
                   td_b != nil ? 1u : 0u,
                   tv_b != nil ? 1u : 0u,
                   tm_b != nil ? 1u : 0u,
                   sm_b != nil ? 1u : 0u,
                   0u,
                   0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                 (uint32_t)(sizeof(TdaStatHost) / 4u));

    [enc setComputePipelineState:c->pso[K_RIPS_VAL_SCALE]];
    [enc setBuffer:pt_b offset:points.off atIndex:0];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_RIPS_DEG_SG32]];
    [enc setBuffer:pt_b offset:points.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 8u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    enc_scan_u32(enc, c, sc->_priv[SC_0], sc->_priv[SC_1], sc->_priv[SC_11],
                 sc->_priv[SC_12], sc->_priv[SC_13], sc->_priv[SC_15],
                 sc->_priv[SC_DUMMY], N);

    [enc setComputePipelineState:c->pso[K_RIPS_CHECK_E]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_RIPS_FILL_SG32]];
    [enc setBuffer:pt_b offset:points.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:6];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
    [enc setBytes:&rp length:sizeof(rp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 8u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    // Radix sort edges by {((j<<16)|i), diam_ord} (skip high bytes of i/j when N <= 256!)
    uint32_t e_words[8], e_shifts[8], e_np = 0u;
    e_words[e_np] = 0u; e_shifts[e_np++] = 0u;
    if (N > 256u) { e_words[e_np] = 0u; e_shifts[e_np++] = 8u; }
    e_words[e_np] = 0u; e_shifts[e_np++] = 16u;
    if (N > 256u) { e_words[e_np] = 0u; e_shifts[e_np++] = 24u; }
    for (uint32_t sh = 0u; sh < 32u; sh += 8u) {
        e_words[e_np] = 1u; e_shifts[e_np++] = sh;
    }
    int e_out_sel = enc_radix_sort(
        enc, c, sc->_priv[SC_6], sc->_priv[SC_7], sc->_priv[SC_8],
        sc->_priv[SC_9], sc->_priv[SC_10], sc->_priv[SC_11], sc->_priv[SC_12],
        sc->_priv[SC_13], sc->_priv[SC_15], sc->_priv[SC_DUMMY],
        sc->_sh[SH_STAT], 1u, 2u, params->max_edges, e_words, e_shifts, e_np);

    [enc setComputePipelineState:c->pso[K_RIPS_SCATTER_EDGES]];
    [enc setBuffer:(e_out_sel ? sc->_priv[SC_8] : sc->_priv[SC_7])
            offset:0
           atIndex:0];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:4];
    [enc setBuffer:eb_b offset:edge_bdy_out.off atIndex:5];
    [enc setBuffer:ed_b offset:edge_diam_out.off atIndex:6];
    [enc setBuffer:(em_b != nil ? em_b : sc->_priv[SC_DUMMY])
            offset:(em_b != nil ? edge_macaulay_out.off : 0u)
           atIndex:7];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:8];
    [enc setBytes:&rp length:sizeof(rp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(params->max_edges, TDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    if (params->max_tris > 0u) {
        // Use SC_11 for tri_deg, SC_12 for tri_off (scan tmp borrows SC_9/SC_10!)
        enc_zero_u32(enc, c, sc->_priv[SC_11], 0u, params->max_edges);

        [enc setComputePipelineState:c->pso[K_RIPS_TRI_DEG_SG32]];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(params->max_edges, 8u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        enc_scan_u32(enc, c, sc->_priv[SC_11], sc->_priv[SC_12], sc->_priv[SC_9],
                     sc->_priv[SC_10], sc->_priv[SC_13], sc->_priv[SC_15],
                     sc->_priv[SC_DUMMY], params->max_edges);

        [enc setComputePipelineState:c->pso[K_RIPS_CHECK_F]];
        [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_RIPS_TRI_EMIT_SG32]];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_14] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:7];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:8];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(params->max_edges, 8u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        // Exact radix sort on {mac_lo, mac_hi, diam_ord} (skip zero high mac bytes!)
        uint64_t max_mac = bm_tda_macaulay_tri(N - 3u < N ? N - 3u : 0u,
                                               N - 2u, N - 1u);
        uint32_t t_words[10], t_shifts[10], t_np = 0u;
        for (uint32_t sh = 0u; sh < 32u; sh += 8u) {
            if (sh == 0u || (max_mac >> sh) != 0ull) {
                t_words[t_np] = 0u; t_shifts[t_np++] = sh;
            }
        }
        for (uint32_t sh = 0u; sh < 16u; sh += 8u) {
            if ((max_mac >> (32u + sh)) != 0ull) {
                t_words[t_np] = 1u; t_shifts[t_np++] = sh;
            }
        }
        for (uint32_t sh = 0u; sh < 32u; sh += 8u) {
            t_words[t_np] = 2u; t_shifts[t_np++] = sh;
        }
        int t_out_sel = enc_radix_sort(
            enc, c, sc->_priv[SC_6], sc->_priv[SC_7], sc->_priv[SC_8],
            sc->_priv[SC_9], sc->_priv[SC_10], sc->_priv[SC_11],
            sc->_priv[SC_12], sc->_priv[SC_13], sc->_priv[SC_15],
            sc->_priv[SC_DUMMY], sc->_sh[SH_STAT], 2u, 3u, params->max_tris,
            t_words, t_shifts, t_np);

        [enc setComputePipelineState:c->pso[K_RIPS_SCATTER_TRIS]];
        [enc setBuffer:(t_out_sel ? sc->_priv[SC_8] : sc->_priv[SC_7])
                offset:0
               atIndex:0];
        [enc setBuffer:sc->_priv[SC_14] offset:0 atIndex:1];
        [enc setBuffer:tb_b offset:tri_bdy_out.off atIndex:2];
        [enc setBuffer:(td_b != nil ? td_b : sc->_priv[SC_DUMMY])
                offset:(td_b != nil ? tri_diam_out.off : 0u)
               atIndex:3];
        [enc setBuffer:(tv_b != nil ? tv_b : sc->_priv[SC_DUMMY])
                offset:(tv_b != nil ? tri_verts_out.off : 0u)
               atIndex:4];
        [enc setBuffer:(tm_b != nil ? tm_b : sc->_priv[SC_DUMMY])
                offset:(tm_b != nil ? tri_macaulay_out.off : 0u)
               atIndex:5];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(params->max_tris, TDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_RIPS_FINALIZE]];
    [enc setBuffer:ed_b offset:edge_diam_out.off atIndex:0];
    [enc setBuffer:ct_b offset:counts_out.off atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
            offset:(sm_b != nil ? summary.off : 0u)
           atIndex:3];
    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_tda_rips_build_f32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf points, bm_tda_buf counts_out,
    bm_tda_buf edge_bdy_out, bm_tda_buf edge_diam_out,
    bm_tda_buf edge_macaulay_out, bm_tda_buf tri_bdy_out,
    bm_tda_buf tri_diam_out, bm_tda_buf tri_verts_out,
    bm_tda_buf tri_macaulay_out, bm_tda_buf summary,
    const bm_tda_rips_params *params)
{
    @autoreleasepool {
        return encode_rips_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, points, counts_out,
            edge_bdy_out, edge_diam_out, edge_macaulay_out, tri_bdy_out,
            tri_diam_out, tri_verts_out, tri_macaulay_out, summary, params,
            NULL);
    }
}

// 3. Ripser-Style Bottom-Up Cohomology (d_k^perp) F2 Persistent Homology Reduction
static void enc_ph_reduce_dim(
    id<MTLComputeCommandEncoder> enc, const tda_gpu_cache *c, BmTdaScratch *sc,
    id<MTLBuffer> bdy_b, size_t bdy_off, id<MTLBuffer> clr_in,
    id<MTLBuffer> clr_out, id<MTLBuffer> pairs_out, size_t pairs_off,
    uint32_t n_rows, uint32_t n_cols, uint32_t k_bdy, uint32_t dim_idx,
    uint32_t has_out, uint32_t max_pairs, uint32_t arena_cap)
{
    if (n_cols == 0u) return;
    uint32_t dp[8] = {n_rows, n_cols, k_bdy, clr_in != nil ? 1u : 0u,
                      clr_out != nil ? 1u : 0u, arena_cap, 0u, 0u};

    // Reset per-dimension cohomology scratch (columns u in [0, n_rows), rows v in [0, n_cols))
    enc_fill_u32(enc, c, sc->_priv[SC_1], 0u, n_rows, UINT32_MAX); // min_cof[u]
    enc_fill_u32(enc, c, sc->_priv[SC_2], 0u, n_cols, UINT32_MAX); // piv_of_row[v]
    enc_fill_u32(enc, c, sc->_priv[SC_3], 0u, n_cols, UINT32_MAX); // pair_of_col[f]
    enc_fill_u32(enc, c, sc->_priv[SC_4], 0u, n_cols, UINT32_MAX); // claim_col[v]
    enc_zero_u32(enc, c, sc->_priv[SC_6], 0u, n_rows);             // deg_u / col_len[u]
    enc_zero_u32(enc, c, sc->_priv[SC_9], 0u, 8u);                 // ctrl

    [enc setComputePipelineState:c->pso[K_PH_PREP_DIM]];
    [enc setBuffer:bdy_b offset:bdy_off atIndex:0];
    [enc setBuffer:(clr_in != nil ? clr_in : sc->_priv[SC_DUMMY]) offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:dp length:sizeof(dp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_cols, TDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    // Prefix scan deg_u (SC_6) -> col_off (SC_7)
    enc_scan_u32(enc, c, sc->_priv[SC_6], sc->_priv[SC_7], sc->_priv[SC_13],
                 sc->_priv[SC_14], sc->_priv[SC_15], sc->_priv[SC_5],
                 sc->_priv[SC_DUMMY], n_rows);

    uint32_t ph0 = 0u, ph1 = 1u;
    [enc setComputePipelineState:c->pso[K_PH_CO_FILL]];
    [enc setBuffer:bdy_b offset:bdy_off atIndex:0];
    [enc setBuffer:(clr_in != nil ? clr_in : sc->_priv[SC_DUMMY]) offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:6];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
    [enc setBytes:dp length:sizeof(dp) atIndex:8];
    [enc setBytes:&ph0 length:sizeof(ph0) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_rows, TDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    [enc setBytes:&ph1 length:sizeof(ph1) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_cols, TDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_PH_APPARENT]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
    [enc setBuffer:(clr_in != nil ? clr_in : sc->_priv[SC_DUMMY]) offset:0 atIndex:2];
    [enc setBuffer:(clr_out != nil ? clr_out : sc->_priv[SC_DUMMY]) offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:6];
    [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:7];
    [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:8];
    [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:9];
    [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:10];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:11];
    [enc setBytes:dp length:sizeof(dp) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_rows, TDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    // 12 Zhang-Xiao-Wang swap-enabled parallel wavefront passes with dynamic indirect dispatch
    // (0 threadgroups dispatched once active queue drains!)
    for (uint32_t w = 0u; w < 12u; w++) {
        id<MTLBuffer> src_act = ((w & 1u) == 0u) ? sc->_priv[SC_5] : sc->_priv[SC_12];
        id<MTLBuffer> dst_act = ((w & 1u) == 0u) ? sc->_priv[SC_12] : sc->_priv[SC_5];
        uint32_t io[2] = {((w & 1u) == 0u) ? 0u : 2u, ((w & 1u) == 0u) ? 2u : 0u};

        [enc setComputePipelineState:c->pso[K_PH_SET_IND]];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBytes:io length:sizeof(io) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_PH_WAVE_REDUCE]];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:0];
        [enc setBuffer:src_act offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:6];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
        [enc setBytes:dp length:sizeof(dp) atIndex:8];
        [enc setBytes:io length:sizeof(io) atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_9]
                               indirectBufferOffset:32u
                              threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_PH_WAVE_FINALIZE]];
        [enc setBuffer:src_act offset:0 atIndex:0];
        [enc setBuffer:dst_act offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:7];
        [enc setBuffer:(clr_out != nil ? clr_out : sc->_priv[SC_DUMMY]) offset:0 atIndex:8];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:9];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:10];
        [enc setBytes:dp length:sizeof(dp) atIndex:11];
        [enc setBytes:io length:sizeof(io) atIndex:12];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_9]
                               indirectBufferOffset:32u
                              threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_PH_WAVE_RESET]];
        [enc setBuffer:src_act offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:5];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
        [enc setBytes:io length:sizeof(io) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_9]
                               indirectBufferOffset:32u
                              threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    }

    // Exact tail fallback (instant 1-us exit when ctrl[0] == 0)
    [enc setComputePipelineState:c->pso[K_PH_TAIL_EXACT]];
    [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:4];
    [enc setBuffer:(clr_out != nil ? clr_out : sc->_priv[SC_DUMMY]) offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:6];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
    [enc setBytes:dp length:sizeof(dp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    // Parallel pair emission via mark -> prefix scan -> scatter (reuses SC_6/SC_7)
    uint32_t meta[4] = {n_cols, dim_idx, has_out, max_pairs};
    [enc setComputePipelineState:c->pso[K_PH_EMIT_PAIRS]];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:1];
    [enc setBuffer:(has_out ? pairs_out : sc->_priv[SC_DUMMY])
            offset:(has_out ? pairs_off : 0u)
           atIndex:2];
    [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:3];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
    [enc setBytes:meta length:sizeof(meta) atIndex:5];
    [enc setBytes:&ph0 length:sizeof(ph0) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_cols, TDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    if (has_out != 0u) {
        enc_scan_u32(enc, c, sc->_priv[SC_6], sc->_priv[SC_7], sc->_priv[SC_13],
                     sc->_priv[SC_14], sc->_priv[SC_15], sc->_priv[SC_0],
                     sc->_priv[SC_DUMMY], n_cols);

        [enc setComputePipelineState:c->pso[K_PH_EMIT_PAIRS]];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:1];
        [enc setBuffer:pairs_out offset:pairs_off atIndex:2];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBytes:meta length:sizeof(meta) atIndex:5];
        [enc setBytes:&ph1 length:sizeof(ph1) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n_cols, TDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    }
}

static bm_status encode_ph_internal(
    bm_gpu_tda *ctx, id<MTLCommandBuffer> cb, bm_tda_buf edge_bdy,
    bm_tda_buf tri_bdy, bm_tda_buf tet_bdy, bm_tda_buf betti_out,
    bm_tda_buf pair_counts_out, bm_tda_buf h0_pairs_out,
    bm_tda_buf h1_pairs_out, bm_tda_buf h2_pairs_out, bm_tda_buf summary,
    const bm_tda_ph_params *params, BmTdaScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_tda_ph_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> eb_b = (__bridge id<MTLBuffer>)edge_bdy.buf;
    id<MTLBuffer> tb_b = (__bridge id<MTLBuffer>)tri_bdy.buf;
    id<MTLBuffer> qb_b = (__bridge id<MTLBuffer>)tet_bdy.buf;
    id<MTLBuffer> bt_b = (__bridge id<MTLBuffer>)betti_out.buf;
    id<MTLBuffer> pc_b = (__bridge id<MTLBuffer>)pair_counts_out.buf;
    id<MTLBuffer> h0_b = (__bridge id<MTLBuffer>)h0_pairs_out.buf;
    id<MTLBuffer> h1_b = (__bridge id<MTLBuffer>)h1_pairs_out.buf;
    id<MTLBuffer> h2_b = (__bridge id<MTLBuffer>)h2_pairs_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t V = params->n_verts, E = params->n_edges;
    const uint32_t F = params->n_tris, T = params->n_tets;
    if (!check_range(bt_b, betti_out.off, 12u) ||
        !check_range(pc_b, pair_counts_out.off, 12u)) {
        return BM_ERR_ARG;
    }
    if (E > 0u && !check_range(eb_b, edge_bdy.off, (size_t)E * 8u)) return BM_ERR_ARG;
    if (F > 0u && !check_range(tb_b, tri_bdy.off, (size_t)F * 12u)) return BM_ERR_ARG;
    if (T > 0u && !check_range(qb_b, tet_bdy.off, (size_t)T * 16u)) return BM_ERR_ARG;
    if (h0_b != nil) {
        if (params->max_h0_pairs == 0u ||
            !check_range(h0_b, h0_pairs_out.off, (size_t)params->max_h0_pairs * 8u))
            return BM_ERR_ARG;
    }
    if (h1_b != nil) {
        if (params->max_h1_pairs == 0u ||
            !check_range(h1_b, h1_pairs_out.off, (size_t)params->max_h1_pairs * 8u))
            return BM_ERR_ARG;
    }
    if (h2_b != nil) {
        if (params->max_h2_pairs == 0u ||
            !check_range(h2_b, h2_pairs_out.off, (size_t)params->max_h2_pairs * 8u))
            return BM_ERR_ARG;
    }
    if (sm_b != nil && !check_range(sm_b, summary.off, TDA_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    tda_mtl_range outs[6] = {
        {bt_b, betti_out.off, 12u},
        {pc_b, pair_counts_out.off, 12u},
        {h0_b, h0_pairs_out.off, h0_b != nil ? (size_t)params->max_h0_pairs * 8u : 0u},
        {h1_b, h1_pairs_out.off, h1_b != nil ? (size_t)params->max_h1_pairs * 8u : 0u},
        {h2_b, h2_pairs_out.off, h2_b != nil ? (size_t)params->max_h2_pairs * 8u : 0u},
        {sm_b, summary.off, sm_b != nil ? TDA_SUM_BYTES : 0u},
    };
    tda_mtl_range ins[3] = {
        {eb_b, edge_bdy.off, (size_t)E * 8u},
        {tb_b, tri_bdy.off, (size_t)F * 12u},
        {qb_b, tet_bdy.off, (size_t)T * 16u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

    const tda_gpu_cache *c = lazy_cache_get(ctx);
    for (int k = K_PH_VAL_ALL; k <= K_PH_FINALIZE; k++) {
        if (!pso_fits(c, k, TDA_TG)) return BM_ERR_METAL;
    }
    if (!pso_fits(c, K_ZERO_U32, TDA_TG) || !pso_fits(c, K_FILL_U32, TDA_TG) ||
        !pso_fits(c, K_SCAN_BLOCKS, TDA_TG) || !pso_fits(c, K_SCAN_ADD, TDA_TG)) {
        return BM_ERR_METAL;
    }

    uint32_t max_all = V > E ? V : E;
    if (F > max_all) max_all = F;
    if (T > max_all) max_all = T;
    if (max_all == 0u) max_all = 1u;
    size_t arena_u32 = (size_t)(F + T) * 32u + 65536u;
    if (arena_u32 > (64u * 1024u * 1024u)) arena_u32 = 64u * 1024u * 1024u;
    uint32_t ph_sb1 = div_up(max_all, TDA_SCAN_ELEMS);

    tda_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TdaStatHost);
    need.priv[SC_0] = (size_t)max_all * 4u > 8192u ? (size_t)max_all * 4u : 8192u;
    need.priv[SC_1] = (size_t)max_all * 4u;      // min_cof
    need.priv[SC_2] = (size_t)max_all * 4u;      // piv_of_row / par
    need.priv[SC_3] = (size_t)max_all * 4u;      // pair_of_col
    need.priv[SC_4] = (size_t)max_all * 4u;      // claim_col
    need.priv[SC_5] = (size_t)max_all * 4u > 8192u ? (size_t)max_all * 4u : 8192u;
    need.priv[SC_6] = (size_t)max_all * 4u;      // deg_u / col_len / emit flags
    need.priv[SC_7] = (size_t)max_all * 4u;      // col_off / emit offs
    need.priv[SC_8] = arena_u32 * 4u;            // arena
    need.priv[SC_9] = 64u;                       // ctrl
    need.priv[SC_10] = (size_t)(F > 0u ? F : 1u) * 4u; // clr_tri
    need.priv[SC_11] = (size_t)(E > 0u ? E : 1u) * 4u; // clr_edge
    need.priv[SC_12] = (size_t)max_all * 4u;     // act_b / csr_cur / cross_e
    need.priv[SC_13] = (size_t)ph_sb1 * 4u;      // scan tmp0
    need.priv[SC_14] = (size_t)ph_sb1 * 4u;      // scan tmp1
    need.priv[SC_15] = 2048u * 4u;               // scan tmp2
    need.priv[SC_DUMMY] = 64u;

    BmTdaScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    TdaPhP pp = {V, E, F, T,
                 params->max_h0_pairs, params->max_h1_pairs, params->max_h2_pairs,
                 h0_b != nil ? 1u : 0u, h1_b != nil ? 1u : 0u, h2_b != nil ? 1u : 0u,
                 sm_b != nil ? 1u : 0u, (uint32_t)arena_u32};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                 (uint32_t)(sizeof(TdaStatHost) / 4u));
    if (F > 0u) enc_zero_u32(enc, c, sc->_priv[SC_10], 0u, F);
    if (E > 0u) enc_zero_u32(enc, c, sc->_priv[SC_11], 0u, E);

    uint32_t val_n = E > F ? E : F;
    if (T > val_n) val_n = T;
    if (val_n > 0u) {
        [enc setComputePipelineState:c->pso[K_PH_VAL_ALL]];
        [enc setBuffer:(eb_b != nil ? eb_b : sc->_priv[SC_DUMMY])
                offset:(eb_b != nil ? edge_bdy.off : 0u)
               atIndex:0];
        [enc setBuffer:(tb_b != nil ? tb_b : sc->_priv[SC_DUMMY])
                offset:(tb_b != nil ? tri_bdy.off : 0u)
               atIndex:1];
        [enc setBuffer:(qb_b != nil ? qb_b : sc->_priv[SC_DUMMY])
                offset:(qb_b != nil ? tet_bdy.off : 0u)
               atIndex:2];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
        [enc setBytes:&pp length:sizeof(pp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(val_n, TDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    }

    // 1. Reduce d_1 (H0) FIRST -> marks all V - beta0 death edges in clr_edge (SC_11) for d^1 clearing!
    if (E > 0u) {
        enc_fill_u32(enc, c, sc->_priv[SC_1], 0u, V, UINT32_MAX); // min_cof_v
        enc_fill_u32(enc, c, sc->_priv[SC_3], 0u, E, UINT32_MAX); // pair_of_e
        enc_zero_u32(enc, c, sc->_priv[SC_9], 0u, 8u);            // rem_cnt

        uint32_t ev[2] = {E, V};
        uint32_t ev_max = E > V ? E : V;
        [enc setComputePipelineState:c->pso[K_PH_H0_PREP]];
        [enc setBuffer:eb_b offset:edge_bdy.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBytes:ev length:sizeof(ev) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(ev_max, TDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        uint32_t has_clr_e = F > 0u ? 1u : 0u;
        uint32_t ec[2] = {E, has_clr_e};
        [enc setComputePipelineState:c->pso[K_PH_H0_APP]];
        [enc setBuffer:eb_b offset:edge_bdy.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:6];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
        [enc setBytes:ec length:sizeof(ec) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(E, TDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        uint32_t j_passes = 2u;
        uint64_t j_reach = 25ull; // 5^2 per 2 passes
        while (j_reach < (uint64_t)V && j_passes < 12u) {
            j_reach *= 25ull;
            j_passes += 2u;
        }
        [enc setComputePipelineState:c->pso[K_PH_H0_JUMP]];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:&V length:sizeof(V) atIndex:3];
        for (uint32_t jp = 0u; jp < j_passes; jp++) {
            id<MTLBuffer> p_in = ((jp & 1u) == 0u) ? sc->_priv[SC_2] : sc->_priv[SC_6];
            id<MTLBuffer> p_out = ((jp & 1u) == 0u) ? sc->_priv[SC_6] : sc->_priv[SC_2];
            [enc setBuffer:p_in offset:0 atIndex:0];
            [enc setBuffer:p_out offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(V, TDA_TG), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
        }

        [enc setComputePipelineState:c->pso[K_PH_H0_FILTER]];
        [enc setBuffer:eb_b offset:edge_bdy.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(E, TDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        // 12 parallel Directed Elder-Rule Boruvka passes (even -> ends in SC_12 / ctrl[2])
        for (uint32_t bp = 0u; bp < 12u; bp++) {
            id<MTLBuffer> src_ce = ((bp & 1u) == 0u) ? sc->_priv[SC_12] : sc->_priv[SC_5];
            id<MTLBuffer> dst_ce = ((bp & 1u) == 0u) ? sc->_priv[SC_5] : sc->_priv[SC_12];
            uint32_t in_i = ((bp & 1u) == 0u) ? 2u : 3u;
            uint32_t out_i = ((bp & 1u) == 0u) ? 3u : 2u;
            uint32_t bmeta[3] = {in_i, out_i, V};
            uint32_t hmeta[2] = {in_i, has_clr_e};
            uint32_t cio[2] = {in_i, out_i};

            [enc setComputePipelineState:c->pso[K_PH_H0_BOR_IND]];
            [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:0];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
            [enc setBytes:bmeta length:sizeof(bmeta) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_PH_H0_BOR_RESET]];
            [enc setBuffer:eb_b offset:edge_bdy.off atIndex:0];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:1];
            [enc setBuffer:src_ce offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:4];
            [enc setBytes:&in_i length:sizeof(in_i) atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_9]
                                   indirectBufferOffset:32u
                                  threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_PH_H0_BOR_MIN]];
            [enc setBuffer:eb_b offset:edge_bdy.off atIndex:0];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:1];
            [enc setBuffer:src_ce offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:4];
            [enc setBytes:&in_i length:sizeof(in_i) atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_9]
                                   indirectBufferOffset:32u
                                  threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_PH_H0_BOR_HOOK]];
            [enc setBuffer:eb_b offset:edge_bdy.off atIndex:0];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:1];
            [enc setBuffer:src_ce offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:5];
            [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:6];
            [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:7];
            [enc setBytes:hmeta length:sizeof(hmeta) atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_9]
                                   indirectBufferOffset:32u
                                  threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_PH_H0_BOR_APPLY]];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:1];
            [enc setBytes:&V length:sizeof(V) atIndex:2];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_9]
                                   indirectBufferOffset:44u
                                  threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_PH_H0_BOR_COMPACT]];
            [enc setBuffer:eb_b offset:edge_bdy.off atIndex:0];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:1];
            [enc setBuffer:src_ce offset:0 atIndex:2];
            [enc setBuffer:dst_ce offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:4];
            [enc setBytes:cio length:sizeof(cio) atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_9]
                                   indirectBufferOffset:32u
                                  threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
        }

        [enc setComputePipelineState:c->pso[K_PH_H0_FINISH]];
        [enc setBuffer:eb_b offset:edge_bdy.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:5];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
        [enc setBytes:&has_clr_e length:sizeof(has_clr_e) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        uint32_t h0_meta[4] = {E, 0u, pp.has_h0, pp.max_h0};
        uint32_t ph0 = 0u, ph1 = 1u;
        [enc setComputePipelineState:c->pso[K_PH_EMIT_PAIRS]];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:1];
        [enc setBuffer:(h0_b != nil ? h0_b : sc->_priv[SC_DUMMY])
                offset:(h0_b != nil ? h0_pairs_out.off : 0u)
               atIndex:2];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBytes:h0_meta length:sizeof(h0_meta) atIndex:5];
        [enc setBytes:&ph0 length:sizeof(ph0) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(E, TDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        if (pp.has_h0 != 0u) {
            enc_scan_u32(enc, c, sc->_priv[SC_6], sc->_priv[SC_7],
                         sc->_priv[SC_13], sc->_priv[SC_14], sc->_priv[SC_15],
                         sc->_priv[SC_0], sc->_priv[SC_DUMMY], E);

            [enc setComputePipelineState:c->pso[K_PH_EMIT_PAIRS]];
            [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:1];
            [enc setBuffer:h0_b offset:h0_pairs_out.off atIndex:2];
            [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:3];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
            [enc setBytes:h0_meta length:sizeof(h0_meta) atIndex:5];
            [enc setBytes:&ph1 length:sizeof(ph1) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(E, TDA_TG), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
        }
    }

    // 2. Reduce d^1 = d_2^perp (H1) using clr_edge (SC_11) -> fills clr_tri (SC_10) for d^2 clearing!
    if (F > 0u) {
        enc_ph_reduce_dim(enc, c, sc, tb_b, tri_bdy.off, sc->_priv[SC_11],
                          T > 0u ? sc->_priv[SC_10] : nil, h1_b,
                          h1_pairs_out.off, E, F, 3u, 1u, pp.has_h1, pp.max_h1,
                          pp.arena_cap);
    }

    // 3. Reduce d^2 = d_3^perp (H2) using clr_tri (SC_10)!
    if (T > 0u) {
        enc_ph_reduce_dim(enc, c, sc, qb_b, tet_bdy.off, sc->_priv[SC_10], nil,
                          h2_b, h2_pairs_out.off, F, T, 4u, 2u, pp.has_h2,
                          pp.max_h2, pp.arena_cap);
    }

    [enc setComputePipelineState:c->pso[K_PH_FINALIZE]];
    [enc setBuffer:bt_b offset:betti_out.off atIndex:0];
    [enc setBuffer:pc_b offset:pair_counts_out.off atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
            offset:(sm_b != nil ? summary.off : 0u)
           atIndex:3];
    [enc setBytes:&pp length:sizeof(pp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_tda_ph_reduce_u32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf edge_bdy, bm_tda_buf tri_bdy,
    bm_tda_buf tet_bdy, bm_tda_buf betti_out, bm_tda_buf pair_counts_out,
    bm_tda_buf h0_pairs_out, bm_tda_buf h1_pairs_out, bm_tda_buf h2_pairs_out,
    bm_tda_buf summary, const bm_tda_ph_params *params)
{
    @autoreleasepool {
        return encode_ph_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, edge_bdy, tri_bdy, tet_bdy,
            betti_out, pair_counts_out, h0_pairs_out, h1_pairs_out,
            h2_pairs_out, summary, params, NULL);
    }
}

// ---------------------------------------------------------------------------
// Composable Single-CB _encode Implementations (Ops 4-6)
// ---------------------------------------------------------------------------

// 4. Single-CB 2D/3D Cubical Lower-Star Discrete Morse Persistence _encode
static bm_status encode_cubical_internal(
    bm_gpu_tda *ctx, id<MTLCommandBuffer> cb, bm_tda_buf field,
    bm_tda_buf crit_counts_out, bm_tda_buf pair_counts_out,
    bm_tda_buf h0_pairs_out, bm_tda_buf h1_pairs_out, bm_tda_buf h2_pairs_out,
    bm_tda_buf summary, const bm_tda_cubical_params *params,
    BmTdaScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_tda_cubical_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> f_b = (__bridge id<MTLBuffer>)field.buf;
    id<MTLBuffer> cc_b = (__bridge id<MTLBuffer>)crit_counts_out.buf;
    id<MTLBuffer> pc_b = (__bridge id<MTLBuffer>)pair_counts_out.buf;
    id<MTLBuffer> h0_b = (__bridge id<MTLBuffer>)h0_pairs_out.buf;
    id<MTLBuffer> h1_b = (__bridge id<MTLBuffer>)h1_pairs_out.buf;
    id<MTLBuffer> h2_b = (__bridge id<MTLBuffer>)h2_pairs_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const size_t nvox = (size_t)nx * ny * nz;
    if (!check_range(f_b, field.off, nvox * 4u) ||
        !check_range(cc_b, crit_counts_out.off, 16u) ||
        !check_range(pc_b, pair_counts_out.off, 12u)) {
        return BM_ERR_ARG;
    }
    if (h0_b != nil) {
        if (params->max_h0_pairs == 0u ||
            !check_range(h0_b, h0_pairs_out.off, (size_t)params->max_h0_pairs * 8u))
            return BM_ERR_ARG;
    }
    if (h1_b != nil) {
        if (params->max_h1_pairs == 0u ||
            !check_range(h1_b, h1_pairs_out.off, (size_t)params->max_h1_pairs * 8u))
            return BM_ERR_ARG;
    }
    if (h2_b != nil) {
        if (nz == 1u || params->max_h2_pairs == 0u ||
            !check_range(h2_b, h2_pairs_out.off, (size_t)params->max_h2_pairs * 8u))
            return BM_ERR_ARG;
    }
    if (sm_b != nil && !check_range(sm_b, summary.off, TDA_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    tda_mtl_range outs[6] = {
        {cc_b, crit_counts_out.off, 16u},
        {pc_b, pair_counts_out.off, 12u},
        {h0_b, h0_pairs_out.off, h0_b != nil ? (size_t)params->max_h0_pairs * 8u : 0u},
        {h1_b, h1_pairs_out.off, h1_b != nil ? (size_t)params->max_h1_pairs * 8u : 0u},
        {h2_b, h2_pairs_out.off, h2_b != nil ? (size_t)params->max_h2_pairs * 8u : 0u},
        {sm_b, summary.off, sm_b != nil ? TDA_SUM_BYTES : 0u},
    };
    tda_mtl_range ins[1] = {{f_b, field.off, nvox * 4u}};
    if (check_mtl_overlaps(outs, 6u, ins, 1u)) return BM_ERR_ARG;

    const tda_gpu_cache *c = lazy_cache_get(ctx);
    for (int k = K_CUB_VALIDATE; k <= K_CUB_FINALIZE; k++) {
        if (!pso_fits(c, k, TDA_TG)) return BM_ERR_METAL;
    }
    if (!pso_fits(c, K_ZERO_U32, TDA_TG) || !pso_fits(c, K_FILL_U32, TDA_TG)) {
        return BM_ERR_METAL;
    }

    const int want_2d_h1 = (nz == 1u && h1_b != nil);
    const int want_3d_h2 = (nz >= 2u && h2_b != nil);
    const int want_3d_h1 = (nz >= 2u && h1_b != nil);
    const int want_dual = want_2d_h1 || want_3d_h2;
    const size_t d_cells =
        nz == 1u ? (size_t)(nx - 1u) * (ny - 1u)
                 : (size_t)(nx - 1u) * (ny - 1u) * (nz - 1u);

    uint32_t crit_cap = nvox <= 262144u ? (uint32_t)(nvox * 2u) : 2097152u;
    if (crit_cap < 1024u) crit_cap = 1024u;
    const uint32_t h1_arena_cap = want_3d_h1 ? (4u * 1024u * 1024u) : 16u;
    const uint32_t h1_heap_cap = want_3d_h1 ? (256u * 1024u) : 16u;

    tda_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TdaStatHost);
    need.priv[SC_0] = nvox;                             // steep_dir (uchar)
    need.priv[SC_1] = want_dual ? d_cells : 64u;        // dual_dir (uchar)
    need.priv[SC_2] = want_3d_h1 ? (nvox * 3u * 4u) : 64u; // pair_1to2
    need.priv[SC_3] = (size_t)crit_cap * 16u;           // crit0
    need.priv[SC_4] = (size_t)crit_cap * 16u;           // crit1
    need.priv[SC_5] = (size_t)crit_cap * 16u;           // crit2
    need.priv[SC_6] = (size_t)crit_cap * 16u;           // crit3
    need.priv[SC_7] = (want_3d_h1 ? nvox * 3u : nvox) * 4u; // vid_to_c0 / e_to_c1
    need.priv[SC_8] = (size_t)crit_cap * 8u;            // edge_ends / dual_ends
    need.priv[SC_9] = (size_t)crit_cap * 4u;            // ord_idx / ord1
    need.priv[SC_10] = (size_t)(crit_cap + 1u) * 4u;    // par / ord2
    need.priv[SC_11] = (size_t)crit_cap * 8u;           // bars_tmp
    need.priv[SC_12] = want_3d_h1 ? (size_t)crit_cap * 12u : 64u; // piv_off_len
    need.priv[SC_13] = (size_t)h1_arena_cap * 4u;       // 3D H1 arena
    need.priv[SC_14] = (size_t)h1_heap_cap * 12u;       // 3D H1 heap
    need.priv[SC_DUMMY] = 64u;

    BmTdaScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    TdaCubP cp = {nx, ny, nz,
                  params->max_h0_pairs, params->max_h1_pairs, params->max_h2_pairs,
                  h0_b != nil ? 1u : 0u, h1_b != nil ? 1u : 0u, h2_b != nil ? 1u : 0u,
                  params->min_persistence, sm_b != nil ? 1u : 0u, crit_cap};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                 (uint32_t)(sizeof(TdaStatHost) / 4u));
    if (want_3d_h1) {
        enc_fill_u32(enc, c, sc->_priv[SC_2], 0u, (uint32_t)(nvox * 3u), UINT32_MAX);
    }

    [enc setComputePipelineState:c->pso[K_CUB_VALIDATE]];
    [enc setBuffer:f_b offset:field.off atIndex:0];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(div_up((uint32_t)nvox, 4u), TDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_CUB_RWS]];
    [enc setBuffer:f_b offset:field.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:6];
    [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:7];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:8];
    [enc setBytes:&cp length:sizeof(cp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, 8u), div_up(ny, 8u),
                                          div_up(nz, 4u))
        threadsPerThreadgroup:MTLSizeMake(8u, 8u, 4u)];

    // 1. Exact H0 Morse Persistence (always compute exact count; emit if h0_b != nil)
    uint32_t ph0 = 0u, ph1 = 1u;
    [enc setComputePipelineState:c->pso[K_CUB_TRACE_H0]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:&cp length:sizeof(cp) atIndex:6];
    [enc setBytes:&ph0 length:sizeof(ph0) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(crit_cap, TDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    [enc setBytes:&ph1 length:sizeof(ph1) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(crit_cap, TDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    uint32_t m_h0[4] = {0u, 1u, 0u, 0u};
    [enc setComputePipelineState:c->pso[K_CUB_UF_SOLVE]];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_10] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:5];
    [enc setBuffer:(h0_b != nil ? h0_b : sc->_priv[SC_DUMMY])
            offset:(h0_b != nil ? h0_pairs_out.off : 0u)
           atIndex:6];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
    [enc setBytes:&cp length:sizeof(cp) atIndex:8];
    [enc setBytes:m_h0 length:sizeof(m_h0) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    // 2. Exact 2D H1 or 3D H2 via Alexander Duality
    if (want_dual) {
        id<MTLBuffer> c_top = want_2d_h1 ? sc->_priv[SC_5] : sc->_priv[SC_6];
        id<MTLBuffer> c_sep = want_2d_h1 ? sc->_priv[SC_4] : sc->_priv[SC_5];
        id<MTLBuffer> out_p = want_2d_h1 ? h1_b : h2_b;
        size_t out_off = want_2d_h1 ? h1_pairs_out.off : h2_pairs_out.off;
        uint32_t m_dual[4] = {want_2d_h1 ? 2u : 3u, want_2d_h1 ? 1u : 2u,
                              want_2d_h1 ? 1u : 2u, 1u};

        [enc setComputePipelineState:c->pso[K_CUB_TRACE_DUAL]];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:0];
        [enc setBuffer:c_top offset:0 atIndex:1];
        [enc setBuffer:c_sep offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
        [enc setBytes:&ph0 length:sizeof(ph0) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(crit_cap, TDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        [enc setBytes:&ph1 length:sizeof(ph1) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(crit_cap, TDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_CUB_UF_SOLVE]];
        [enc setBuffer:c_top offset:0 atIndex:0];
        [enc setBuffer:c_sep offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_10] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:5];
        [enc setBuffer:out_p offset:out_off atIndex:6];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
        [enc setBytes:&cp length:sizeof(cp) atIndex:8];
        [enc setBytes:m_dual length:sizeof(m_dual) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    }

    // 3. Exact 3D H1 via Morse d_2 Heap Trace + F2 Reduction
    if (want_3d_h1) {
        enc_fill_u32(enc, c, sc->_priv[SC_7], 0u, (uint32_t)(nvox * 3u), UINT32_MAX);
        uint32_t caps[2] = {h1_arena_cap, h1_heap_cap};
        [enc setComputePipelineState:c->pso[K_CUB_3D_H1_SOLVE]];
        [enc setBuffer:f_b offset:field.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_10] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:7];
        [enc setBuffer:sc->_priv[SC_13] offset:0 atIndex:8];
        [enc setBuffer:sc->_priv[SC_14] offset:0 atIndex:9];
        [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:10];
        [enc setBuffer:h1_b offset:h1_pairs_out.off atIndex:11];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:12];
        [enc setBytes:&cp length:sizeof(cp) atIndex:13];
        [enc setBytes:caps length:sizeof(caps) atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_CUB_FINALIZE]];
    [enc setBuffer:cc_b offset:crit_counts_out.off atIndex:0];
    [enc setBuffer:pc_b offset:pair_counts_out.off atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
            offset:(sm_b != nil ? summary.off : 0u)
           atIndex:3];
    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_tda_cubical_ph_f32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf field, bm_tda_buf crit_counts_out,
    bm_tda_buf pair_counts_out, bm_tda_buf h0_pairs_out,
    bm_tda_buf h1_pairs_out, bm_tda_buf h2_pairs_out, bm_tda_buf summary,
    const bm_tda_cubical_params *params)
{
    @autoreleasepool {
        return encode_cubical_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, field, crit_counts_out,
            pair_counts_out, h0_pairs_out, h1_pairs_out, h2_pairs_out, summary,
            params, NULL);
    }
}

// 5. Batched Persistence Vectorization _encode
static bm_status encode_vec_internal(
    bm_gpu_tda *ctx, id<MTLCommandBuffer> cb, bm_tda_buf diagrams,
    bm_tda_buf bar_counts, bm_tda_buf pi_out, bm_tda_buf pl_out,
    bm_tda_buf betti_out, bm_tda_buf summary, const bm_tda_vec_params *params,
    uint32_t b_start, uint32_t b_count, int want_summary,
    BmTdaScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_tda_vec_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> dg_b = (__bridge id<MTLBuffer>)diagrams.buf;
    id<MTLBuffer> bc_b = (__bridge id<MTLBuffer>)bar_counts.buf;
    id<MTLBuffer> pi_b = (__bridge id<MTLBuffer>)pi_out.buf;
    id<MTLBuffer> pl_b = (__bridge id<MTLBuffer>)pl_out.buf;
    id<MTLBuffer> bt_b = (__bridge id<MTLBuffer>)betti_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    if (dg_b == nil || (pi_b == nil && pl_b == nil && bt_b == nil)) {
        return BM_ERR_ARG;
    }
    if (pi_b != nil && (params->pi_h == 0u || params->pi_w == 0u)) {
        return BM_ERR_RANGE;
    }
    if (pl_b != nil && (params->pl_layers == 0u || params->grid_n == 0u)) {
        return BM_ERR_RANGE;
    }
    if (bt_b != nil && params->grid_n == 0u) return BM_ERR_RANGE;

    const size_t B = params->batch;
    const size_t dg_len = B * params->max_bars * 8u;
    const size_t bc_len = bc_b != nil ? B * 4u : 0u;
    const size_t pi_len = pi_b != nil ? B * params->pi_h * params->pi_w * 4u : 0u;
    const size_t pl_len = pl_b != nil ? B * params->pl_layers * params->grid_n * 4u : 0u;
    const size_t bt_len = bt_b != nil ? B * params->grid_n * 4u : 0u;
    if (!check_range(dg_b, diagrams.off, dg_len)) return BM_ERR_ARG;
    if (bc_b != nil && !check_range(bc_b, bar_counts.off, bc_len)) return BM_ERR_ARG;
    if (pi_b != nil && !check_range(pi_b, pi_out.off, pi_len)) return BM_ERR_ARG;
    if (pl_b != nil && !check_range(pl_b, pl_out.off, pl_len)) return BM_ERR_ARG;
    if (bt_b != nil && !check_range(bt_b, betti_out.off, bt_len)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(sm_b, summary.off, TDA_SUM_BYTES)) return BM_ERR_ARG;

    tda_mtl_range outs[4] = {
        {pi_b, pi_out.off, pi_len},
        {pl_b, pl_out.off, pl_len},
        {bt_b, betti_out.off, bt_len},
        {sm_b, summary.off, sm_b != nil ? TDA_SUM_BYTES : 0u},
    };
    tda_mtl_range ins[2] = {
        {dg_b, diagrams.off, dg_len},
        {bc_b, bar_counts.off, bc_len},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    const tda_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TDA_TG) ||
        !pso_fits(c, K_VEC_VALIDATE, 128u) ||
        !pso_fits_sg32(c, K_VEC_PI_MMA_SG32, 128u) ||
        !pso_fits(c, K_VEC_PL_BETTI, TDA_TG) ||
        !pso_fits(c, K_VEC_SUMMARY, TDA_TG)) {
        return BM_ERR_METAL;
    }

    tda_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TdaStatHost);
    need.priv[SC_0] = (size_t)(b_count > 0u ? b_count : 1u) * 4u; // w_scales
    need.priv[SC_DUMMY] = 64u;

    BmTdaScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    TdaVecP vp = {params->batch,
                  params->max_bars,
                  b_start,
                  b_count,
                  params->pi_h,
                  params->pi_w,
                  params->pi_b_min,
                  params->pi_b_max,
                  params->pi_p_min,
                  params->pi_p_max,
                  params->pi_sigma,
                  params->pi_weight_scale,
                  (uint32_t)params->pi_weight,
                  params->pl_layers,
                  params->grid_n,
                  params->grid_min,
                  params->grid_max,
                  bc_b != nil ? 1u : 0u,
                  pi_b != nil ? 1u : 0u,
                  pl_b != nil ? 1u : 0u,
                  bt_b != nil ? 1u : 0u,
                  sm_b != nil ? 1u : 0u,
                  0u,
                  0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                 (uint32_t)(sizeof(TdaStatHost) / 4u));

    if (b_count > 0u) {
        [enc setComputePipelineState:c->pso[K_VEC_VALIDATE]];
        [enc setBuffer:dg_b offset:diagrams.off atIndex:0];
        [enc setBuffer:(bc_b != nil ? bc_b : sc->_priv[SC_DUMMY])
                offset:(bc_b != nil ? bar_counts.off : 0u)
               atIndex:1];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:2];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
        [enc setBytes:&vp length:sizeof(vp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        if (pi_b != nil) {
            [enc setComputePipelineState:c->pso[K_VEC_PI_MMA_SG32]];
            [enc setBuffer:dg_b offset:diagrams.off atIndex:0];
            [enc setBuffer:(bc_b != nil ? bc_b : sc->_priv[SC_DUMMY])
                    offset:(bc_b != nil ? bar_counts.off : 0u)
                   atIndex:1];
            [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:2];
            [enc setBuffer:pi_b offset:pi_out.off atIndex:3];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
            [enc setBytes:&vp length:sizeof(vp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(params->pi_w, 32u),
                                                  div_up(params->pi_h, 32u),
                                                  b_count)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }

        if (pl_b != nil || bt_b != nil) {
            [enc setComputePipelineState:c->pso[K_VEC_PL_BETTI]];
            [enc setBuffer:dg_b offset:diagrams.off atIndex:0];
            [enc setBuffer:(bc_b != nil ? bc_b : sc->_priv[SC_DUMMY])
                    offset:(bc_b != nil ? bar_counts.off : 0u)
                   atIndex:1];
            [enc setBuffer:(pl_b != nil ? pl_b : sc->_priv[SC_DUMMY])
                    offset:(pl_b != nil ? pl_out.off : 0u)
                   atIndex:2];
            [enc setBuffer:(bt_b != nil ? bt_b : sc->_priv[SC_DUMMY])
                    offset:(bt_b != nil ? betti_out.off : 0u)
                   atIndex:3];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
            [enc setBytes:&vp length:sizeof(vp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
        }
    }

    if (want_summary || sm_b != nil) {
        id<MTLBuffer> sum_arr = pi_b != nil ? pi_b : (pl_b != nil ? pl_b : sc->_priv[SC_DUMMY]);
        size_t sum_off = pi_b != nil ? pi_out.off : (pl_b != nil ? pl_out.off : 0u);
        uint32_t per_b = pi_b != nil ? (params->pi_h * params->pi_w)
                                     : (pl_b != nil ? (params->pl_layers * params->grid_n) : 0u);
        uint32_t rng[2] = {b_start * per_b, b_count * per_b};
        [enc setComputePipelineState:c->pso[K_VEC_SUMMARY]];
        [enc setBuffer:sum_arr offset:sum_off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&vp length:sizeof(vp) atIndex:3];
        [enc setBytes:rng length:sizeof(rng) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_tda_vectorize_f32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf diagrams, bm_tda_buf bar_counts,
    bm_tda_buf pi_out, bm_tda_buf pl_out, bm_tda_buf betti_out,
    bm_tda_buf summary, const bm_tda_vec_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_vec_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, diagrams, bar_counts,
            pi_out, pl_out, betti_out, summary, params, 0u, params->batch, 0,
            NULL);
    }
}

// 6. Batched Exact Bottleneck & p-Wasserstein Diagram Distance Matrix _encode
static bm_status encode_dist_internal(
    bm_gpu_tda *ctx, id<MTLCommandBuffer> cb, bm_tda_buf diagrams,
    bm_tda_buf bar_counts, bm_tda_buf out_target, bm_tda_buf summary,
    const bm_tda_dist_params *params, uint32_t p_start, uint32_t p_count,
    int write_matrix, int want_summary, BmTdaScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_tda_dist_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> dg_b = (__bridge id<MTLBuffer>)diagrams.buf;
    id<MTLBuffer> bc_b = (__bridge id<MTLBuffer>)bar_counts.buf;
    id<MTLBuffer> do_b = (__bridge id<MTLBuffer>)out_target.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t B = params->batch, M = params->max_bars;
    const uint64_t P64 = ((uint64_t)B * (B - 1u)) >> 1;
    if (P64 > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
    const size_t dg_len = (size_t)B * M * 8u;
    const size_t bc_len = bc_b != nil ? (size_t)B * 4u : 0u;
    const size_t out_len = write_matrix ? ((size_t)B * B * 4u)
                                        : ((size_t)P64 * 4u);
    if (!check_range(dg_b, diagrams.off, dg_len) ||
        !check_range(do_b, out_target.off, out_len)) {
        return BM_ERR_ARG;
    }
    if (bc_b != nil && !check_range(bc_b, bar_counts.off, bc_len)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(sm_b, summary.off, TDA_SUM_BYTES)) return BM_ERR_ARG;

    tda_mtl_range outs[2] = {
        {do_b, out_target.off, out_len},
        {sm_b, summary.off, sm_b != nil ? TDA_SUM_BYTES : 0u},
    };
    tda_mtl_range ins[2] = {
        {dg_b, diagrams.off, dg_len},
        {bc_b, bar_counts.off, bc_len},
    };
    if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    const tda_gpu_cache *c = lazy_cache_get(ctx);
    const int is_bn = (params->metric == BM_TDA_DIST_BOTTLENECK);
    const int fast64 = (M <= 64u);
    if (!pso_fits(c, K_ZERO_U32, TDA_TG) ||
        !pso_fits(c, K_DIST_VALIDATE, TDA_TG) ||
        !pso_fits(c, K_DIST_SUMMARY, TDA_TG)) {
        return BM_ERR_METAL;
    }
    if (is_bn) {
        if (fast64 && !pso_fits_sg32(c, K_DIST_BN64_SG32, 128u)) return BM_ERR_METAL;
        if (!fast64 && !pso_fits(c, K_DIST_BN256_TG, TDA_TG)) return BM_ERR_METAL;
    } else {
        if (fast64 && !pso_fits_sg32(c, K_DIST_WASS64_SG32, 128u)) return BM_ERR_METAL;
        if (!fast64 && !pso_fits(c, K_DIST_WASS256_TG, TDA_TG)) return BM_ERR_METAL;
    }

    tda_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TdaStatHost);
    need.priv[SC_DUMMY] = 64u;

    BmTdaScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    TdaDistP dp = {B,
                   M,
                   (uint32_t)params->metric,
                   p_start,
                   p_count,
                   bc_b != nil ? 1u : 0u,
                   write_matrix ? 1u : 0u,
                   sm_b != nil ? 1u : 0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                 (uint32_t)(sizeof(TdaStatHost) / 4u));

    [enc setComputePipelineState:c->pso[K_DIST_VALIDATE]];
    [enc setBuffer:dg_b offset:diagrams.off atIndex:0];
    [enc setBuffer:(bc_b != nil ? bc_b : sc->_priv[SC_DUMMY])
            offset:(bc_b != nil ? bar_counts.off : 0u)
           atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(B, TDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];

    if (B == 1u && write_matrix) {
        enc_zero_u32(enc, c, do_b, out_target.off, 1u);
    } else if (p_count > 0u) {
        int kid = is_bn ? (fast64 ? K_DIST_BN64_SG32 : K_DIST_BN256_TG)
                        : (fast64 ? K_DIST_WASS64_SG32 : K_DIST_WASS256_TG);
        [enc setComputePipelineState:c->pso[kid]];
        [enc setBuffer:dg_b offset:diagrams.off atIndex:0];
        [enc setBuffer:(bc_b != nil ? bc_b : sc->_priv[SC_DUMMY])
                offset:(bc_b != nil ? bar_counts.off : 0u)
               atIndex:1];
        [enc setBuffer:do_b offset:out_target.off atIndex:2];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        if (fast64) {
            [enc dispatchThreadgroups:MTLSizeMake(div_up(p_count, 4u), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(p_count, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
        }
    }

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_DIST_SUMMARY]];
        [enc setBuffer:do_b offset:out_target.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TDA_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_tda_diagram_dist_f32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf diagrams, bm_tda_buf bar_counts,
    bm_tda_buf dist_out, bm_tda_buf summary, const bm_tda_dist_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        uint64_t P64 = ((uint64_t)params->batch * (params->batch - 1u)) >> 1;
        if (P64 > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
        return encode_dist_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, diagrams, bar_counts,
            dist_out, summary, params, 0u, (uint32_t)P64, 1, 0, NULL);
    }
}

// ---------------------------------------------------------------------------
// Synchronous Operations & Whole-Machine BM_TDA_HETERO
// ---------------------------------------------------------------------------

// 1. Synchronous Batched H0 Persistence
bm_status bm_gpu_tda_h0_persistence_f32(
    bm_gpu_tda *ctx, bm_tda_buf points, bm_tda_buf edge_uv, bm_tda_buf edge_w,
    bm_tda_buf death_out, bm_tda_buf beta0_out, bm_tda_buf total_pers_out,
    bm_tda_buf edges_out, const bm_tda_h0_params *params, bm_tda_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tda_h0_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_tda_buf active[7] = {points,    edge_uv,        edge_w,   death_out,
                                beta0_out, total_pers_out, edges_out};
        int has_priv = any_private_bufs(active, 7u);
        if ((ctx->mode == BM_TDA_CPU || ctx->mode == BM_TDA_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }
        const size_t B = params->batch, N = params->n_points, nm1 = N - 1u;
        if (!check_range((__bridge id<MTLBuffer>)death_out.buf, death_out.off, B * nm1 * 4u) ||
            !check_range((__bridge id<MTLBuffer>)beta0_out.buf, beta0_out.off, B * 4u)) {
            return BM_ERR_ARG;
        }
        if (total_pers_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)total_pers_out.buf, total_pers_out.off, B * 4u)) {
            return BM_ERR_ARG;
        }
        if (edges_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)edges_out.buf, edges_out.off, B * nm1 * 8u)) {
            return BM_ERR_ARG;
        }
        if (params->input_kind == BM_TDA_H0_POINTS) {
            if (!check_range((__bridge id<MTLBuffer>)points.buf, points.off, B * N * params->dim * 4u))
                return BM_ERR_ARG;
        } else {
            if (!check_range((__bridge id<MTLBuffer>)edge_uv.buf, edge_uv.off, B * params->n_edges * 8u) ||
                !check_range((__bridge id<MTLBuffer>)edge_w.buf, edge_w.off, B * params->n_edges * 4u))
                return BM_ERR_ARG;
        }

        bm_tda_mode eff = ctx->mode;
        if (eff == BM_TDA_AUTO) {
            if (has_priv) eff = BM_TDA_GPU;
            else if (B >= 32u && N >= 128u) eff = BM_TDA_HETERO;
            else if (B * N >= 4096u) eff = BM_TDA_GPU;
            else eff = BM_TDA_CPU;
        }

        if (eff == BM_TDA_CPU) {
            return bm_cpu_tda_h0_persistence_f32(
                (const float *)shared_ptr(points),
                (const uint32_t *)shared_ptr(edge_uv),
                (const float *)shared_ptr(edge_w),
                (float *)shared_ptr(death_out),
                (uint32_t *)shared_ptr(beta0_out),
                (float *)shared_ptr(total_pers_out),
                (uint32_t *)shared_ptr(edges_out), params, info);
        }

        uint64_t key = tda_shape_key(TOP_H0, params->batch, params->n_points,
                                     params->input_kind == BM_TDA_H0_POINTS
                                         ? params->dim
                                         : params->n_edges,
                                     (uint64_t)params->input_kind);

        if (eff == BM_TDA_HETERO) {
            // 128B cache-line-disjoint step across ALL active output buffers
            uint64_t step = cacheline_step_u64((uint64_t)nm1 * 4ull);
            step = lcm_u64(step, cacheline_step_u64(4ull)); // beta0_out (and total_pers_out)
            if (edges_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)nm1 * 8ull));
            }
            int is_probe = 0;
            double frac = hetero_choose_frac(ctx, TOP_H0, key, 0.85, &is_probe);
            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_tda_h0_persistence_f32(
                    (const float *)shared_ptr(points),
                    (const uint32_t *)shared_ptr(edge_uv),
                    (const float *)shared_ptr(edge_w),
                    (float *)shared_ptr(death_out),
                    (uint32_t *)shared_ptr(beta0_out),
                    (float *)shared_ptr(total_pers_out),
                    (uint32_t *)shared_ptr(edges_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, TOP_H0, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.85);
                }
                return st;
            }
            uint32_t split = choose_aligned_split(params->batch, frac, step);
            if (split > 0u && split < params->batch) {
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmTdaScratch *sc = nil;
                bm_tda_buf no_sum = {NULL, 0u};
                st = encode_h0_internal(ctx, cb, points, edge_uv, edge_w,
                                        death_out, beta0_out, total_pers_out,
                                        edges_out, no_sum, params, 0u, split,
                                        info != NULL, &sc);
                if (st != BM_OK) return st;
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                double csp = 0.0, cssq = 0.0, cpk = 0.0;
                uint32_t cbars = 0u, cb0 = 0u;
                bm_status cst = bm_tda_cpu_h0_range(
                    (const float *)shared_ptr(points),
                    (const uint32_t *)shared_ptr(edge_uv),
                    (const float *)shared_ptr(edge_w),
                    (float *)shared_ptr(death_out),
                    (uint32_t *)shared_ptr(beta0_out),
                    (float *)shared_ptr(total_pers_out),
                    (uint32_t *)shared_ptr(edges_out), params, split,
                    params->batch, &csp, &cssq, &cpk, &cbars, &cb0);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                int want_ts = (info != NULL || is_probe != 0);
                bm_status wst = wait_cb_sc(cb, sc, want_ts, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                TdaStatHost stat = *(const TdaStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, TOP_H0, key, split, params->batch - split,
                                  gpu_ns + 40000.0, (double)(tc1 - tc0),
                                  (double)(tw1 - tw0), 0.85);
                }

                if (info != NULL) {
                    double g_ssq = (double)stat.ssq.sc * (double)stat.ssq.sc *
                                   (double)stat.ssq.ss;
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = params->batch - split;
                    info->counts[0] = stat.counts[0] + cbars;
                    info->counts[1] = stat.counts[1] + cb0;
                    info->pair_counts[0] = info->counts[0];
                    info->total_value = (double)stat.total + csp;
                    info->output_peak = (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->aux_value = info->output_peak;
                    info->output_rms =
                        sqrt((g_ssq + cssq) / (double)(B * nm1));
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        // Pure GPU path
        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTdaScratch *sc = nil;
        bm_tda_buf no_sum = {NULL, 0u};
        st = encode_h0_internal(ctx, cb, points, edge_uv, edge_w, death_out,
                                beta0_out, total_pers_out, edges_out, no_sum,
                                params, 0u, params->batch, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TdaStatHost stat = *(const TdaStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_TDA_HETERO) {
            hetero_record(ctx, TOP_H0, key, params->batch, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.78);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->batch;
            info->counts[0] = stat.counts[0];
            info->counts[1] = stat.counts[1];
            info->pair_counts[0] = stat.pair_counts[0];
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_rms =
                (double)stat.ssq.sc * sqrt((double)stat.ssq.ss / (double)(B * nm1));
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 2. Synchronous Vietoris-Rips Clique Complex Builder
bm_status bm_gpu_tda_rips_build_f32(
    bm_gpu_tda *ctx, bm_tda_buf points, bm_tda_buf counts_out,
    bm_tda_buf edge_bdy_out, bm_tda_buf edge_diam_out,
    bm_tda_buf edge_macaulay_out, bm_tda_buf tri_bdy_out,
    bm_tda_buf tri_diam_out, bm_tda_buf tri_verts_out,
    bm_tda_buf tri_macaulay_out, const bm_tda_rips_params *params,
    bm_tda_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tda_rips_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_tda_buf active[9] = {points,        counts_out,       edge_bdy_out,
                                edge_diam_out, edge_macaulay_out, tri_bdy_out,
                                tri_diam_out,  tri_verts_out,    tri_macaulay_out};
        int has_priv = any_private_bufs(active, 9u);
        if ((ctx->mode == BM_TDA_CPU || ctx->mode == BM_TDA_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }

        bm_tda_mode eff = ctx->mode;
        if (eff == BM_TDA_AUTO) {
            if (has_priv) eff = BM_TDA_GPU;
            else if (params->n_points >= 256u) eff = BM_TDA_GPU;
            else eff = BM_TDA_CPU;
        }
        if (eff == BM_TDA_CPU) {
            if (!check_range((__bridge id<MTLBuffer>)points.buf, points.off,
                             (size_t)params->n_points * params->dim * 4u) ||
                !check_range((__bridge id<MTLBuffer>)counts_out.buf, counts_out.off, 12u) ||
                !check_range((__bridge id<MTLBuffer>)edge_bdy_out.buf, edge_bdy_out.off,
                             (size_t)params->max_edges * 8u) ||
                !check_range((__bridge id<MTLBuffer>)edge_diam_out.buf, edge_diam_out.off,
                             (size_t)params->max_edges * 4u)) {
                return BM_ERR_ARG;
            }
            if (edge_macaulay_out.buf != NULL &&
                !check_range((__bridge id<MTLBuffer>)edge_macaulay_out.buf,
                             edge_macaulay_out.off,
                             (size_t)params->max_edges * 8u)) {
                return BM_ERR_ARG;
            }
            if (params->max_tris > 0u) {
                if (!check_range((__bridge id<MTLBuffer>)tri_bdy_out.buf,
                                 tri_bdy_out.off,
                                 (size_t)params->max_tris * 12u)) {
                    return BM_ERR_ARG;
                }
                if (tri_diam_out.buf != NULL &&
                    !check_range((__bridge id<MTLBuffer>)tri_diam_out.buf,
                                 tri_diam_out.off,
                                 (size_t)params->max_tris * 4u)) {
                    return BM_ERR_ARG;
                }
                if (tri_verts_out.buf != NULL &&
                    !check_range((__bridge id<MTLBuffer>)tri_verts_out.buf,
                                 tri_verts_out.off,
                                 (size_t)params->max_tris * 12u)) {
                    return BM_ERR_ARG;
                }
                if (tri_macaulay_out.buf != NULL &&
                    !check_range((__bridge id<MTLBuffer>)tri_macaulay_out.buf,
                                 tri_macaulay_out.off,
                                 (size_t)params->max_tris * 8u)) {
                    return BM_ERR_ARG;
                }
            } else if (tri_bdy_out.buf != NULL || tri_diam_out.buf != NULL ||
                       tri_verts_out.buf != NULL ||
                       tri_macaulay_out.buf != NULL) {
                return BM_ERR_ARG;
            }
            return bm_cpu_tda_rips_build_f32(
                (const float *)shared_ptr(points),
                (uint32_t *)shared_ptr(counts_out),
                (uint32_t *)shared_ptr(edge_bdy_out),
                (float *)shared_ptr(edge_diam_out),
                (uint64_t *)shared_ptr(edge_macaulay_out),
                (uint32_t *)shared_ptr(tri_bdy_out),
                (float *)shared_ptr(tri_diam_out),
                (uint32_t *)shared_ptr(tri_verts_out),
                (uint64_t *)shared_ptr(tri_macaulay_out), params, info);
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTdaScratch *sc = nil;
        bm_tda_buf no_sum = {NULL, 0u};
        st = encode_rips_internal(ctx, cb, points, counts_out, edge_bdy_out,
                                  edge_diam_out, edge_macaulay_out, tri_bdy_out,
                                  tri_diam_out, tri_verts_out, tri_macaulay_out,
                                  no_sum, params, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TdaStatHost stat = *(const TdaStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_points;
            info->counts[0] = stat.counts[0];
            info->counts[1] = stat.counts[1];
            info->counts[2] = stat.counts[2];
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_rms =
                stat.counts[1] > 0u
                    ? ((double)stat.ssq.sc *
                       sqrt((double)stat.ssq.ss / (double)stat.counts[1]))
                    : 0.0;
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 3. Synchronous Ripser-Style F2 Persistent Homology Reduction
bm_status bm_gpu_tda_ph_reduce_u32(
    bm_gpu_tda *ctx, bm_tda_buf edge_bdy, bm_tda_buf tri_bdy,
    bm_tda_buf tet_bdy, bm_tda_buf betti_out, bm_tda_buf pair_counts_out,
    bm_tda_buf h0_pairs_out, bm_tda_buf h1_pairs_out, bm_tda_buf h2_pairs_out,
    const bm_tda_ph_params *params, bm_tda_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tda_ph_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_tda_buf active[8] = {edge_bdy,        tri_bdy,      tet_bdy,
                                betti_out,       pair_counts_out,
                                h0_pairs_out,    h1_pairs_out, h2_pairs_out};
        int has_priv = any_private_bufs(active, 8u);
        if ((ctx->mode == BM_TDA_CPU || ctx->mode == BM_TDA_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }

        bm_tda_mode eff = ctx->mode;
        if (eff == BM_TDA_AUTO) {
            if (has_priv) eff = BM_TDA_GPU;
            else if ((uint64_t)params->n_edges + params->n_tris + params->n_tets >= 16384ull)
                eff = BM_TDA_GPU;
            else eff = BM_TDA_CPU;
        }
        if (eff == BM_TDA_CPU) {
            if (!check_range((__bridge id<MTLBuffer>)betti_out.buf, betti_out.off, 12u) ||
                !check_range((__bridge id<MTLBuffer>)pair_counts_out.buf, pair_counts_out.off, 12u))
                return BM_ERR_ARG;
            if (params->n_edges > 0u &&
                !check_range((__bridge id<MTLBuffer>)edge_bdy.buf, edge_bdy.off,
                             (size_t)params->n_edges * 8u)) return BM_ERR_ARG;
            if (params->n_tris > 0u &&
                !check_range((__bridge id<MTLBuffer>)tri_bdy.buf, tri_bdy.off,
                             (size_t)params->n_tris * 12u)) return BM_ERR_ARG;
            if (params->n_tets > 0u &&
                !check_range((__bridge id<MTLBuffer>)tet_bdy.buf, tet_bdy.off,
                             (size_t)params->n_tets * 16u)) return BM_ERR_ARG;
            if (h0_pairs_out.buf != NULL &&
                (params->max_h0_pairs == 0u ||
                 !check_range((__bridge id<MTLBuffer>)h0_pairs_out.buf,
                              h0_pairs_out.off,
                              (size_t)params->max_h0_pairs * 8u))) {
                return BM_ERR_ARG;
            }
            if (h1_pairs_out.buf != NULL &&
                (params->max_h1_pairs == 0u ||
                 !check_range((__bridge id<MTLBuffer>)h1_pairs_out.buf,
                              h1_pairs_out.off,
                              (size_t)params->max_h1_pairs * 8u))) {
                return BM_ERR_ARG;
            }
            if (h2_pairs_out.buf != NULL &&
                (params->max_h2_pairs == 0u ||
                 !check_range((__bridge id<MTLBuffer>)h2_pairs_out.buf,
                              h2_pairs_out.off,
                              (size_t)params->max_h2_pairs * 8u))) {
                return BM_ERR_ARG;
            }
            return bm_cpu_tda_ph_reduce_u32(
                (const uint32_t *)shared_ptr(edge_bdy),
                (const uint32_t *)shared_ptr(tri_bdy),
                (const uint32_t *)shared_ptr(tet_bdy),
                (uint32_t *)shared_ptr(betti_out),
                (uint32_t *)shared_ptr(pair_counts_out),
                (uint32_t *)shared_ptr(h0_pairs_out),
                (uint32_t *)shared_ptr(h1_pairs_out),
                (uint32_t *)shared_ptr(h2_pairs_out), params, info);
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTdaScratch *sc = nil;
        bm_tda_buf no_sum = {NULL, 0u};
        st = encode_ph_internal(ctx, cb, edge_bdy, tri_bdy, tet_bdy, betti_out,
                                pair_counts_out, h0_pairs_out, h1_pairs_out,
                                h2_pairs_out, no_sum, params, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TdaStatHost stat = *(const TdaStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        if ((stat.status_flags & TDA_ST_ARENA_OVF) != 0u) {
            if (!has_priv) {
                return bm_cpu_tda_ph_reduce_u32(
                    (const uint32_t *)shared_ptr(edge_bdy),
                    (const uint32_t *)shared_ptr(tri_bdy),
                    (const uint32_t *)shared_ptr(tet_bdy),
                    (uint32_t *)shared_ptr(betti_out),
                    (uint32_t *)shared_ptr(pair_counts_out),
                    (uint32_t *)shared_ptr(h0_pairs_out),
                    (uint32_t *)shared_ptr(h1_pairs_out),
                    (uint32_t *)shared_ptr(h2_pairs_out), params, info);
            }
            return BM_ERR_MEMORY;
        }
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_verts + params->n_edges +
                              params->n_tris + params->n_tets;
            for (int i = 0; i < 4; i++) info->counts[i] = stat.counts[i];
            for (int i = 0; i < 3; i++) info->pair_counts[i] = stat.pair_counts[i];
            info->apparent_pairs = stat.apparent_pairs;
            info->cleared_cols = stat.cleared_cols;
            info->aux_value = (double)stat.aux;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 4. Synchronous 2D/3D Cubical Lower-Star Discrete Morse Persistence
bm_status bm_gpu_tda_cubical_ph_f32(
    bm_gpu_tda *ctx, bm_tda_buf field, bm_tda_buf crit_counts_out,
    bm_tda_buf pair_counts_out, bm_tda_buf h0_pairs_out,
    bm_tda_buf h1_pairs_out, bm_tda_buf h2_pairs_out,
    const bm_tda_cubical_params *params, bm_tda_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tda_cubical_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_tda_buf active[6] = {field,        crit_counts_out, pair_counts_out,
                                h0_pairs_out, h1_pairs_out,    h2_pairs_out};
        int has_priv = any_private_bufs(active, 6u);
        if ((ctx->mode == BM_TDA_CPU || ctx->mode == BM_TDA_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }
        const size_t nvox = (size_t)params->nx * params->ny * params->nz;

        bm_tda_mode eff = ctx->mode;
        if (eff == BM_TDA_AUTO) {
            if (has_priv) eff = BM_TDA_GPU;
            else if (nvox >= 16384u) eff = BM_TDA_GPU;
            else eff = BM_TDA_CPU;
        }
        if (eff == BM_TDA_CPU) {
            if (!check_range((__bridge id<MTLBuffer>)field.buf, field.off, nvox * 4u) ||
                !check_range((__bridge id<MTLBuffer>)crit_counts_out.buf, crit_counts_out.off, 16u) ||
                !check_range((__bridge id<MTLBuffer>)pair_counts_out.buf, pair_counts_out.off, 12u)) {
                return BM_ERR_ARG;
            }
            if (h0_pairs_out.buf != NULL &&
                (params->max_h0_pairs == 0u ||
                 !check_range((__bridge id<MTLBuffer>)h0_pairs_out.buf,
                              h0_pairs_out.off,
                              (size_t)params->max_h0_pairs * 8u))) {
                return BM_ERR_ARG;
            }
            if (h1_pairs_out.buf != NULL &&
                (params->max_h1_pairs == 0u ||
                 !check_range((__bridge id<MTLBuffer>)h1_pairs_out.buf,
                              h1_pairs_out.off,
                              (size_t)params->max_h1_pairs * 8u))) {
                return BM_ERR_ARG;
            }
            if (h2_pairs_out.buf != NULL &&
                (params->nz == 1u || params->max_h2_pairs == 0u ||
                 !check_range((__bridge id<MTLBuffer>)h2_pairs_out.buf,
                              h2_pairs_out.off,
                              (size_t)params->max_h2_pairs * 8u))) {
                return BM_ERR_ARG;
            }
            return bm_cpu_tda_cubical_ph_f32(
                (const float *)shared_ptr(field),
                (uint32_t *)shared_ptr(crit_counts_out),
                (uint32_t *)shared_ptr(pair_counts_out),
                (float *)shared_ptr(h0_pairs_out),
                (float *)shared_ptr(h1_pairs_out),
                (float *)shared_ptr(h2_pairs_out), params, info);
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTdaScratch *sc = nil;
        bm_tda_buf no_sum = {NULL, 0u};
        st = encode_cubical_internal(ctx, cb, field, crit_counts_out,
                                     pair_counts_out, h0_pairs_out,
                                     h1_pairs_out, h2_pairs_out, no_sum,
                                     params, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TdaStatHost stat = *(const TdaStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        if ((stat.status_flags & TDA_ST_ARENA_OVF) != 0u) {
            if (!has_priv) {
                return bm_cpu_tda_cubical_ph_f32(
                    (const float *)shared_ptr(field),
                    (uint32_t *)shared_ptr(crit_counts_out),
                    (uint32_t *)shared_ptr(pair_counts_out),
                    (float *)shared_ptr(h0_pairs_out),
                    (float *)shared_ptr(h1_pairs_out),
                    (float *)shared_ptr(h2_pairs_out), params, info);
            }
            return BM_ERR_MEMORY;
        }
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)nvox;
            for (int i = 0; i < 4; i++) info->counts[i] = stat.counts[i];
            for (int i = 0; i < 3; i++) info->pair_counts[i] = stat.pair_counts[i];
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_rms =
                stat.pair_counts[0] > 0u
                    ? ((double)stat.ssq.sc *
                       sqrt((double)stat.ssq.ss / (double)stat.pair_counts[0]))
                    : 0.0;
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 5. Synchronous Batched Persistence Vectorization (with BM_TDA_HETERO)
bm_status bm_gpu_tda_vectorize_f32(
    bm_gpu_tda *ctx, bm_tda_buf diagrams, bm_tda_buf bar_counts,
    bm_tda_buf pi_out, bm_tda_buf pl_out, bm_tda_buf betti_out,
    const bm_tda_vec_params *params, bm_tda_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tda_vec_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_tda_buf active[5] = {diagrams, bar_counts, pi_out, pl_out, betti_out};
        int has_priv = any_private_bufs(active, 5u);
        if ((ctx->mode == BM_TDA_CPU || ctx->mode == BM_TDA_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }
        if (diagrams.buf == NULL ||
            (pi_out.buf == NULL && pl_out.buf == NULL && betti_out.buf == NULL)) {
            return BM_ERR_ARG;
        }
        if (pi_out.buf != NULL && (params->pi_h == 0u || params->pi_w == 0u)) {
            return BM_ERR_RANGE;
        }
        if (pl_out.buf != NULL && (params->pl_layers == 0u || params->grid_n == 0u)) {
            return BM_ERR_RANGE;
        }
        if (betti_out.buf != NULL && params->grid_n == 0u) return BM_ERR_RANGE;

        const size_t B = params->batch;
        if (!check_range((__bridge id<MTLBuffer>)diagrams.buf, diagrams.off,
                         B * params->max_bars * 8u)) return BM_ERR_ARG;
        if (bar_counts.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)bar_counts.buf, bar_counts.off, B * 4u))
            return BM_ERR_ARG;
        if (pi_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)pi_out.buf, pi_out.off,
                         B * params->pi_h * params->pi_w * 4u)) return BM_ERR_ARG;
        if (pl_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)pl_out.buf, pl_out.off,
                         B * params->pl_layers * params->grid_n * 4u)) return BM_ERR_ARG;
        if (betti_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)betti_out.buf, betti_out.off,
                         B * params->grid_n * 4u)) return BM_ERR_ARG;

        bm_tda_mode eff = ctx->mode;
        if (eff == BM_TDA_AUTO) {
            if (has_priv) eff = BM_TDA_GPU;
            else if (B >= 64u) eff = BM_TDA_HETERO;
            else if (B * params->max_bars >= 4096u) eff = BM_TDA_GPU;
            else eff = BM_TDA_CPU;
        }
        if (eff == BM_TDA_CPU) {
            return bm_cpu_tda_vectorize_f32(
                (const float *)shared_ptr(diagrams),
                (const uint32_t *)shared_ptr(bar_counts),
                (float *)shared_ptr(pi_out), (float *)shared_ptr(pl_out),
                (uint32_t *)shared_ptr(betti_out), params, info);
        }

        uint64_t key = tda_shape_key(
            TOP_VEC, B, params->max_bars,
            ((uint64_t)params->pi_h << 16) | params->pi_w,
            ((uint64_t)params->pl_layers << 16) | params->grid_n |
                ((pi_out.buf != NULL ? 1ull : 0ull) << 40) |
                ((pl_out.buf != NULL ? 1ull : 0ull) << 41) |
                ((betti_out.buf != NULL ? 1ull : 0ull) << 42));

        const size_t ne =
            pi_out.buf != NULL
                ? (B * params->pi_h * params->pi_w)
                : (pl_out.buf != NULL ? (B * params->pl_layers * params->grid_n)
                                      : (B * params->grid_n));

        if (eff == BM_TDA_HETERO) {
            uint64_t step = 1ull;
            if (pi_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)params->pi_h * params->pi_w * 4ull));
            }
            if (pl_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)params->pl_layers * params->grid_n * 4ull));
            }
            if (betti_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)params->grid_n * 4ull));
            }
            int is_probe = 0;
            double frac = hetero_choose_frac(ctx, TOP_VEC, key, 0.90, &is_probe);
            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_tda_vectorize_f32(
                    (const float *)shared_ptr(diagrams),
                    (const uint32_t *)shared_ptr(bar_counts),
                    (float *)shared_ptr(pi_out), (float *)shared_ptr(pl_out),
                    (uint32_t *)shared_ptr(betti_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, TOP_VEC, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.90);
                }
                return st;
            }
            uint32_t split = choose_aligned_split(params->batch, frac, step);
            if (split > 0u && split < params->batch) {
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmTdaScratch *sc = nil;
                bm_tda_buf no_sum = {NULL, 0u};
                st = encode_vec_internal(ctx, cb, diagrams, bar_counts, pi_out,
                                         pl_out, betti_out, no_sum, params, 0u,
                                         split, info != NULL, &sc);
                if (st != BM_OK) return st;
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                double cs = 0.0, cssq = 0.0, cpk = 0.0;
                bm_status cst = bm_tda_cpu_vec_range(
                    (const float *)shared_ptr(diagrams),
                    (const uint32_t *)shared_ptr(bar_counts),
                    (float *)shared_ptr(pi_out), (float *)shared_ptr(pl_out),
                    (uint32_t *)shared_ptr(betti_out), params, split,
                    params->batch, &cs, &cssq, &cpk);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                int want_ts = (info != NULL || is_probe != 0);
                bm_status wst = wait_cb_sc(cb, sc, want_ts, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                TdaStatHost stat = *(const TdaStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, TOP_VEC, key, split, params->batch - split,
                                  gpu_ns + 40000.0, (double)(tc1 - tc0),
                                  (double)(tw1 - tw0), 0.90);
                }

                if (info != NULL) {
                    double g_ssq = (double)stat.ssq.sc * (double)stat.ssq.sc *
                                   (double)stat.ssq.ss;
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = params->batch - split;
                    info->counts[0] = params->batch;
                    info->total_value = (double)stat.total + cs;
                    info->output_peak = (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->aux_value = info->output_peak;
                    info->output_rms = ne > 0u ? sqrt((g_ssq + cssq) / (double)ne) : 0.0;
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTdaScratch *sc = nil;
        bm_tda_buf no_sum = {NULL, 0u};
        st = encode_vec_internal(ctx, cb, diagrams, bar_counts, pi_out, pl_out,
                                 betti_out, no_sum, params, 0u, params->batch,
                                 info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TdaStatHost stat = *(const TdaStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_TDA_HETERO) {
            hetero_record(ctx, TOP_VEC, key, params->batch, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.90);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->batch;
            info->counts[0] = params->batch;
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_rms =
                ne > 0u ? ((double)stat.ssq.sc * sqrt((double)stat.ssq.ss / (double)ne))
                        : 0.0;
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 6. Synchronous Batched Exact Bottleneck & p-Wasserstein Distance Matrix
bm_status bm_gpu_tda_diagram_dist_f32(
    bm_gpu_tda *ctx, bm_tda_buf diagrams, bm_tda_buf bar_counts,
    bm_tda_buf dist_out, const bm_tda_dist_params *params, bm_tda_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tda_dist_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_tda_buf active[3] = {diagrams, bar_counts, dist_out};
        int has_priv = any_private_bufs(active, 3u);
        if ((ctx->mode == BM_TDA_CPU || ctx->mode == BM_TDA_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t B = params->batch, M = params->max_bars;
        const uint64_t P64 = ((uint64_t)B * (B - 1u)) >> 1;
        if (P64 > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
        const uint32_t P = (uint32_t)P64;

        if (!check_range((__bridge id<MTLBuffer>)diagrams.buf, diagrams.off, (size_t)B * M * 8u) ||
            !check_range((__bridge id<MTLBuffer>)dist_out.buf, dist_out.off, (size_t)B * B * 4u)) {
            return BM_ERR_ARG;
        }
        if (bar_counts.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)bar_counts.buf, bar_counts.off, (size_t)B * 4u)) {
            return BM_ERR_ARG;
        }

        bm_tda_mode eff = ctx->mode;
        if (eff == BM_TDA_AUTO) {
            if (has_priv) eff = BM_TDA_GPU;
            else if (P >= 256u) eff = BM_TDA_HETERO;
            else if (P >= 64u) eff = BM_TDA_GPU;
            else eff = BM_TDA_CPU;
        }
        if (eff == BM_TDA_CPU) {
            return bm_cpu_tda_diagram_dist_f32(
                (const float *)shared_ptr(diagrams),
                (const uint32_t *)shared_ptr(bar_counts),
                (float *)shared_ptr(dist_out), params, info);
        }

        uint64_t key = tda_shape_key(TOP_DIST, B, M, (uint64_t)params->metric, 0ull);

        if (eff == BM_TDA_HETERO && P >= 64u) {
            tda_mtl_range outs[1] = {{(__bridge id<MTLBuffer>)dist_out.buf,
                                      dist_out.off, (size_t)B * B * 4u}};
            tda_mtl_range ins[2] = {
                {(__bridge id<MTLBuffer>)diagrams.buf, diagrams.off, (size_t)B * M * 8u},
                {(__bridge id<MTLBuffer>)bar_counts.buf, bar_counts.off,
                 bar_counts.buf != NULL ? (size_t)B * 4u : 0u},
            };
            if (check_mtl_overlaps(outs, 1u, ins, 2u)) return BM_ERR_ARG;

            // Validate inputs cleanly before concurrent pair split (NONFINITE > RANGE)
            st = bm_tda_validate_diagrams_cpu(
                (const float *)shared_ptr(diagrams),
                (const uint32_t *)shared_ptr(bar_counts), B, M);
            if (st != BM_OK) return st;

            int is_probe = 0;
            double frac = hetero_choose_frac(ctx, TOP_DIST, key, 0.72, &is_probe);
            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_tda_diagram_dist_f32(
                    (const float *)shared_ptr(diagrams),
                    (const uint32_t *)shared_ptr(bar_counts),
                    (float *)shared_ptr(dist_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, TOP_DIST, key, 0u, P, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }

            // 128B cache-line-disjoint split in flat upper-triangular pair_d (32 floats = 128B)
            uint32_t split = choose_aligned_split(P, frac, 32ull);
            if (split > 0u && split < P) {
                BmTdaScratch *pair_sc = [ctx->pool borrowForDevice:ctx->dev];
                if (pair_sc == nil) return BM_ERR_METAL;
                tda_need pneed;
                memset(&pneed, 0, sizeof pneed);
                pneed.sh[SH_AUX0] = (size_t)P * 4u;
                if (!sc_prepare(pair_sc, ctx->dev, &pneed)) {
                    [ctx->pool recycle:pair_sc];
                    return BM_ERR_METAL;
                }
                bm_tda_buf pair_buf = {(__bridge void *)pair_sc->_sh[SH_AUX0], 0u};

                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    [ctx->pool recycle:pair_sc];
                    return BM_ERR_METAL;
                }
                BmTdaScratch *sc = nil;
                bm_tda_buf no_sum = {NULL, 0u};
                st = encode_dist_internal(ctx, cb, diagrams, bar_counts,
                                          pair_buf, no_sum, params, 0u, split,
                                          0, info != NULL, &sc);
                if (st != BM_OK) {
                    [ctx->pool recycle:pair_sc];
                    return st;
                }
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                double cs = 0.0, cssq = 0.0, cpk = 0.0;
                bm_status cst = bm_tda_cpu_dist_pairs_range(
                    (const float *)shared_ptr(diagrams),
                    (const uint32_t *)shared_ptr(bar_counts),
                    (float *)pair_sc->_sh[SH_AUX0].contents, params, split, P,
                    &cs, &cssq, &cpk);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                int want_ts = (info != NULL || is_probe != 0);
                bm_status wst = wait_cb_sc(cb, sc, want_ts, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                TdaStatHost stat = *(const TdaStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (wst != BM_OK) {
                    [ctx->pool recycle:pair_sc];
                    return wst;
                }
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst == BM_OK) {
                    bm_tda_scatter_sym_matrix(
                        (const float *)pair_sc->_sh[SH_AUX0].contents, B,
                        (float *)shared_ptr(dist_out));
                }
                [ctx->pool recycle:pair_sc];
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, TOP_DIST, key, split, P - split,
                                  gpu_ns + 40000.0, (double)(tc1 - tc0),
                                  (double)(tw1 - tw0), 0.72);
                }

                if (info != NULL) {
                    double g_ssq = (double)stat.ssq.sc * (double)stat.ssq.sc *
                                   (double)stat.ssq.ss;
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = P - split;
                    info->counts[0] = P;
                    info->total_value = 2.0 * ((double)stat.total + cs);
                    info->output_peak = (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->aux_value = info->output_peak;
                    info->output_rms =
                        sqrt((2.0 * (g_ssq + cssq)) / (double)((uint64_t)B * B));
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        // Pure GPU single-CB path
        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTdaScratch *sc = nil;
        bm_tda_buf no_sum = {NULL, 0u};
        st = encode_dist_internal(ctx, cb, diagrams, bar_counts, dist_out,
                                  no_sum, params, 0u, P, 1, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TdaStatHost stat = *(const TdaStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_TDA_HETERO) {
            hetero_record(ctx, TOP_DIST, key, P, 0u, (double)(tw1 - tw0), 0.0,
                          (double)(tw1 - tw0), 0.72);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = B == 1u ? 1u : P;
            info->counts[0] = P;
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_rms =
                (double)stat.ssq.sc * sqrt((double)stat.ssq.ss / (double)((uint64_t)B * B));
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}
