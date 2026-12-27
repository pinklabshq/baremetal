// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/gnn.h>
#include <baremetal/timing.h>

// Hidden CPU range workers from src/cpu_gnn.c for BM_GNN_HETERO.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_gnn_spmm_rows(const bm_gnn_graph *g, const float *x, const float *w,
                     float *y, const bm_gnn_spmm_params *p, uint32_t r0,
                     uint32_t r1);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_gnn_scatter_rows(const bm_gnn_graph *g, const float *src, float *out,
                        uint32_t *arg, const bm_gnn_scatter_params *p,
                        uint32_t r0, uint32_t r1);
__attribute__((visibility("hidden"))) size_t
bm_cpu_gnn_sage_scratch_bytes(const bm_gnn_sage_params *p, uint32_t rows);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_gnn_sage_rows(const bm_gnn_graph *g, const float *x, const float *w,
                     const float *wn, const float *ws, const float *bias,
                     float *y, const bm_gnn_sage_params *p, uint32_t r0,
                     uint32_t r1, void *scratch, size_t scratch_bytes);
__attribute__((visibility("hidden"))) bm_status bm_cpu_gnn_gatv2_fwd_rows(
    const bm_gnn_graph *g, const float *q, const float *k, const float *v,
    const float *a, float *out, float *lse, float *alpha,
    const bm_gnn_gat_params *p, uint32_t r0, uint32_t r1);
__attribute__((visibility("hidden"))) size_t
bm_cpu_gnn_gatv2_bwd_scratch_bytes(uint32_t n_dst,
                                   const bm_gnn_gat_params *p);
__attribute__((visibility("hidden"))) bm_status bm_cpu_gnn_gatv2_bwd_part(
    const bm_gnn_graph *g, const float *q, const float *k, const float *v,
    const float *a, const float *out, const float *lse, const float *dout,
    float *dq, float *dk, float *dv, double *da_sum,
    const bm_gnn_gat_params *p, uint32_t r0, uint32_t r1, uint32_t s0,
    uint32_t s1, void *scratch, size_t scratch_bytes);
__attribute__((visibility("hidden"))) bm_status bm_cpu_gnn_edge_softmax_rows(
    const bm_gnn_graph *g, const float *logits, float *alpha, float *lse,
    const bm_gnn_softmax_params *p, uint32_t r0, uint32_t r1);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_gnn_sddmm_edges(const bm_gnn_graph *g, const float *q, const float *k,
                       float *out, const bm_gnn_sddmm_params *p, uint32_t e0,
                       uint32_t e1);

#define GNN_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define GNN_HETERO_CAL_CALLS 4u
#define GNN_HETERO_RATE_WEIGHT 0.5
#define GNN_HETERO_SNAP_RATIO 1.15
#define GNN_HETERO_OH_CAP_NS 80000ull
#define GNN_HETERO_HYSTERESIS 0.02
#define GNN_HETERO_PLAN_MARGIN 0.97
#define GNN_HETERO_MIN_FRAC 0.05
#define GNN_HETERO_MAX_FRAC 0.97
#define GNN_AUTO_GPU_MIN_WORK (1ull << 18)
// SpMM's AUTO cut is on element-work (degree sum x feature width), not on the
// graph size: the CPU engine wins every shape below 50M elements by 2-7x and
// the GPU only pays for its dispatch above 60M. Four shapes clear a lower bar
// on their own: a graph whose widest row alone is 4M elements (the CPU
// serialises on it), one with 16 or more edges in some row (irregular gather
// costs the CPU its row locality, which is most of its margin), a million
// rows, and 64k+ rows of four features or fewer across a low-degree graph,
// where the CPU has no wide row to vectorise but the GPU still has plenty of
// independent rows. Every term is placed so the CPU is only picked where it
// leads the GPU by 1.5x or more, so a loaded CPU (its pool wake costs 100-300
// us against 5 us idle) cannot turn the pick into a loss.
#define GNN_AUTO_SPMM_MIN_WORK (60ull << 20)
#define GNN_AUTO_SPMM_SKEW_WORK (50ull << 20)
#define GNN_AUTO_SPMM_SKEW_DEG 16u
#define GNN_AUTO_SPMM_HUB_WORK (4ull << 20)
#define GNN_AUTO_SPMM_ROW_MIN_WORK (2ull << 20)
#define GNN_AUTO_SPMM_MIN_ROWS 1000000u
#define GNN_AUTO_SPMM_NARROW_FEAT 4u
#define GNN_AUTO_SPMM_NARROW_ROWS 65536u
#define GNN_AUTO_SPMM_NARROW_DEG 8u
#define GNN_SPLIT_SEARCH 4096u
#define GNN_BWD_TGS 160u
#define GNN_SD_CHUNK 32u
#define GNN_SG_TG 256u
#define GNN_GEMM_TG 128u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_gnn_mode m)
{
    return m >= BM_GNN_AUTO && m <= BM_GNN_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int mul_ov_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

// Kernels index float buffers with 32-bit element offsets.
static inline int elems_fit(size_t bytes)
{
    return bytes / 4u <= (size_t)UINT32_MAX;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline int check_tg_fit(id<MTLComputePipelineState> pso, uint32_t tg)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= tg;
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

// Rows per 128-byte cache line boundary for a row of stride_bytes.
static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t g = gcd_u64(stride_bytes & 127ull, 128ull);
    return g > 0ull ? (128ull / g) : 128ull;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return a > b ? a : b;
    return (a / gcd_u64(a, b)) * b;
}

static inline uint64_t shape_key_gnn(uint32_t a, uint32_t b, uint32_t c,
                                     uint32_t d)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0xD6E8FEB86659FD93ull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static uint64_t f64_to_u64_nearest(double v)
{
    if (!isfinite(v) || v <= 0.0) return 0ull;
    return (uint64_t)(v + 0.5);
}

static inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

// ---------------------------------------------------------------------------
// Host / MSL layout-matched parameter structs
// ---------------------------------------------------------------------------

typedef struct gnn_row_p {
    uint32_t row0, nrows, seg0, nseg;
    uint32_t hub0, nhub, fv, op;
    uint32_t post, gather, has_w, gcn_edge;
    uint32_t has_arg, hub_on, hub_deg, y_row0;
    uint32_t y_ld, arg_ld, pad0, pad1;
} gnn_row_p;

typedef struct gnn_gemm_p {
    uint32_t M, N, K1, K2;
    uint32_t lda1, lda2, ldc, act;
    uint32_t has_b, has_a2, pad0, pad1;
} gnn_gemm_p;

typedef struct gnn_epi_p {
    uint32_t rows, n, ld_res, act;
    uint32_t has_b, has_res, ln;
    float eps;
} gnn_epi_p;

typedef struct gnn_gat_p {
    uint32_t row0, nrows, seg0, nseg;
    uint32_t hub0, nhub, H, D;
    uint32_t HD, LPH, has_lse, has_alpha;
    uint32_t hub_on, hub_deg, ptot, src0;
    uint32_t nsrc, n_dst;
    float slope;
    uint32_t pad0;
} gnn_gat_p;

typedef struct gnn_sm_p {
    uint32_t row0, nrows, H, has_lse;
    uint32_t seg0, nseg, hub0, nhub;
    uint32_t hub_on, hub_deg, pad0, pad1;
} gnn_sm_p;

typedef struct gnn_sd_p {
    uint32_t e0, ne, H, D;
    uint32_t HD, LPH, n_dst, chunk;
    float scale;
    uint32_t pad0, pad1, pad2;
} gnn_sd_p;

typedef struct gnn_sum_p {
    uint32_t rows, edges, pad0, pad1;
} gnn_sum_p;

// ---------------------------------------------------------------------------
// Metal source
// ---------------------------------------------------------------------------

static NSString *gnn_metal_source_part1(void)
{
    return @
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "#define GNN_MAX_ABS 1.0e15f\n"
        "#define GNN_ARG_NONE 0xFFFFFFFFu\n"
        "\n"
        "struct RowP {\n"
        "    uint row0; uint nrows; uint seg0; uint nseg;\n"
        "    uint hub0; uint nhub; uint fv; uint op;\n"
        "    uint post; uint gather; uint has_w; uint gcn_edge;\n"
        "    uint has_arg; uint hub_on; uint hub_deg; uint y_row0;\n"
        "    uint y_ld; uint arg_ld; uint pad0; uint pad1;\n"
        "};\n"
        "struct GemmP {\n"
        "    uint M; uint N; uint K1; uint K2;\n"
        "    uint lda1; uint lda2; uint ldc; uint act;\n"
        "    uint has_b; uint has_a2; uint pad0; uint pad1;\n"
        "};\n"
        "struct EpiP {\n"
        "    uint rows; uint n; uint ld_res; uint act;\n"
        "    uint has_b; uint has_res; uint ln; float eps;\n"
        "};\n"
        "struct GatP {\n"
        "    uint row0; uint nrows; uint seg0; uint nseg;\n"
        "    uint hub0; uint nhub; uint H; uint D;\n"
        "    uint HD; uint LPH; uint has_lse; uint has_alpha;\n"
        "    uint hub_on; uint hub_deg; uint ptot; uint src0;\n"
        "    uint nsrc; uint n_dst; float slope; uint pad0;\n"
        "};\n"
        "struct SmP {\n"
        "    uint row0; uint nrows; uint H; uint has_lse;\n"
        "    uint seg0; uint nseg; uint hub0; uint nhub;\n"
        "    uint hub_on; uint hub_deg; uint pad0; uint pad1;\n"
        "};\n"
        "struct SdP {\n"
        "    uint e0; uint ne; uint H; uint D;\n"
        "    uint HD; uint LPH; uint n_dst; uint chunk;\n"
        "    float scale; uint pad0; uint pad1; uint pad2;\n"
        "};\n"
        "struct SumP { uint rows; uint edges; uint pad0; uint pad1; };\n"
        "\n"
        "static inline uint chk1(float v) {\n"
        "    return isfinite(v) ? (fabs(v) > GNN_MAX_ABS ? 2u : 0u) : 1u;\n"
        "}\n"
        "static inline uint chk4(float4 v) {\n"
        "    if (!all(isfinite(v))) return 1u;\n"
        "    return any(fabs(v) > GNN_MAX_ABS) ? 2u : 0u;\n"
        "}\n"
        "static inline uint chkv(float v) { return chk1(v); }\n"
        "static inline uint chkv(float4 v) { return chk4(v); }\n"
        "static inline uint nbad(float v) { return isfinite(v) ? 0u : 1u; }\n"
        "static inline uint nbad(float4 v) {\n"
        "    bool4 f = isfinite(v);\n"
        "    return (f.x ? 0u : 1u) + (f.y ? 0u : 1u) + (f.z ? 0u : 1u) + (f.w ? 0u : 1u);\n"
        "}\n"
        "\n"
        "static inline void record_err(device atomic_uint *err, uint code) {\n"
        "    if (code == 0u) return;\n"
        "    uint cur = atomic_load_explicit(err, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        uint nxt = (cur == 1u || code == 1u) ? 1u : 2u;\n"
        "        if (nxt == cur) return;\n"
        "        if (atomic_compare_exchange_weak_explicit(err, &cur, nxt,\n"
        "                memory_order_relaxed, memory_order_relaxed)) return;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Every thread of the simdgroup calls this once, after all branches rejoin.\n"
        "static inline void gnn_report(device atomic_uint *err, uint fl, uint nb) {\n"
        "    uint f = simd_or(fl);\n"
        "    uint n = simd_sum(nb);\n"
        "    if (simd_is_first()) {\n"
        "        if (n != 0u) {\n"
        "            atomic_fetch_add_explicit(&err[1], n, memory_order_relaxed);\n"
        "            f |= 1u;\n"
        "        }\n"
        "        if (f != 0u) record_err(err, (f & 1u) != 0u ? 1u : 2u);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float gnn_act(float x, uint act) {\n"
        "    if (act == 1u) return max(x, 0.0f);\n"
        "    if (act == 2u) {\n"
        "        float y = 0.7978845608028654f * (x + 0.044715f * x * x * x);\n"
        "        float t = 1.0f - 2.0f / (exp(2.0f * y) + 1.0f);\n"
        "        return 0.5f * x * (1.0f + t);\n"
        "    }\n"
        "    if (act == 3u) return x / (1.0f + exp(-x));\n"
        "    return x;\n"
        "}\n"
        "\n"
        "kernel void gnn_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                         constant uint &count [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void gnn_finalize(device const uint *err [[buffer(0)]],\n"
        "                         device float *sum [[buffer(1)]],\n"
        "                         constant SumP &P [[buffer(2)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    uint ec = err[0];\n"
        "    sum[0] = float(P.rows);\n"
        "    sum[1] = float(P.edges);\n"
        "    sum[2] = float(err[1]);\n"
        "    sum[3] = ec == 1u ? 1.0f : (ec == 2u ? 2.0f : 0.0f);\n"
        "}\n"
        "\n"
        "// ---- Row reduction: SpMM gathers X[col[e]], scatter reads src[e] ----\n"
        "// One thread per (feature vector, item). Items [0, nrows) are rows; items\n"
        "// [nrows, nrows + nseg) are hub segments that write partials for the merge.\n"
        "#define ROWRED_ARGS(T, U)                                                    \\\n"
        "    device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]], \\\n"
        "    device const T *x [[buffer(2)]], device const float *w [[buffer(3)]],     \\\n"
        "    device const float *dinv [[buffer(4)]], device T *y [[buffer(5)]],        \\\n"
        "    device U *arg [[buffer(6)]], device const uint4 *segs [[buffer(7)]],      \\\n"
        "    device T *part [[buffer(8)]], device U *part_arg [[buffer(9)]],           \\\n"
        "    device atomic_uint *err [[buffer(10)]], constant RowP &P [[buffer(11)]],  \\\n"
        "    uint2 gid [[thread_position_in_grid]]\n"
        "\n"
        "template <typename T, typename U>\n"
        "kernel void gnn_rowred(ROWRED_ARGS(T, U)) {\n"
        "    const uint c = gid.x, wi = gid.y;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    bool active = c < P.fv && wi < P.nrows + P.nseg;\n"
        "    uint row = 0u, e0 = 0u, e1 = 0u;\n"
        "    bool seg = false;\n"
        "    if (active) {\n"
        "        if (wi < P.nrows) {\n"
        "            row = P.row0 + wi;\n"
        "            e0 = rp[row];\n"
        "            e1 = rp[row + 1u];\n"
        "            if (P.hub_on != 0u && e1 - e0 > P.hub_deg) active = false;\n"
        "        } else {\n"
        "            uint4 sd = segs[P.seg0 + (wi - P.nrows)];\n"
        "            row = sd.x; e0 = sd.y; e1 = sd.z;\n"
        "            seg = true;\n"
        "        }\n"
        "    }\n"
        "    if (active) {\n"
        "        const bool is_sum = P.op == 0u;\n"
        "        const bool is_max = P.op == 1u;\n"
        "        T acc = T(is_sum ? 0.0f : (is_max ? -INFINITY : INFINITY));\n"
        "        U idx = U(GNN_ARG_NONE);\n"
        "        for (uint e = e0; e < e1; e++) {\n"
        "            const uint src = P.gather != 0u ? ci[e] : e;\n"
        "            float cf = 1.0f;\n"
        "            if (P.has_w != 0u) {\n"
        "                cf = w[e];\n"
        "                fl |= chk1(cf);\n"
        "            }\n"
        "            if (P.gcn_edge != 0u) cf *= dinv[ci[e]];\n"
        "            T v = x[src * P.fv + c];\n"
        "            fl |= chkv(v);\n"
        "            if (is_sum) {\n"
        "                acc = fma(v, T(cf), acc);\n"
        "            } else {\n"
        "                v *= cf;\n"
        "                auto better = is_max ? (v > acc) : (v < acc);\n"
        "                acc = select(acc, v, better);\n"
        "                idx = select(idx, U(e), better);\n"
        "            }\n"
        "        }\n"
        "        if (!seg) {\n"
        "            T r;\n"
        "            if (is_sum) {\n"
        "                const uint deg = e1 - e0;\n"
        "                float sc = 1.0f;\n"
        "                if (P.post == 1u) sc = deg > 0u ? 1.0f / float(deg) : 0.0f;\n"
        "                if (P.post == 2u) sc = dinv[row];\n"
        "                r = acc * sc;\n"
        "            } else {\n"
        "                r = e1 > e0 ? acc : T(0.0f);\n"
        "            }\n"
        "            nb += nbad(r);\n"
        "            y[(row - P.y_row0) * P.y_ld + c] = r;\n"
        "            if (P.has_arg != 0u) arg[row * P.arg_ld + c] = idx;\n"
        "        } else {\n"
        "            const uint sl = wi - P.nrows;\n"
        "            part[sl * P.fv + c] = acc;\n"
        "            if (P.has_arg != 0u) part_arg[sl * P.fv + c] = idx;\n"
        "        }\n"
        "    }\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n"
        "template [[host_name(\"gnn_rowred_v4\")]] kernel void\n"
        "gnn_rowred<float4, uint4>(ROWRED_ARGS(float4, uint4));\n"
        "template [[host_name(\"gnn_rowred_s\")]] kernel void\n"
        "gnn_rowred<float, uint>(ROWRED_ARGS(float, uint));\n"
        "\n"
        "#define ROWMERGE_ARGS(T, U)                                                   \\\n"
        "    device const uint *rp [[buffer(0)]], device const float *dinv [[buffer(1)]], \\\n"
        "    device const uint4 *hubs [[buffer(2)]], device const T *part [[buffer(3)]], \\\n"
        "    device const U *part_arg [[buffer(4)]], device T *y [[buffer(5)]],         \\\n"
        "    device U *arg [[buffer(6)]], device atomic_uint *err [[buffer(7)]],        \\\n"
        "    constant RowP &P [[buffer(8)]], uint2 gid [[thread_position_in_grid]]\n"
        "\n"
        "template <typename T, typename U>\n"
        "kernel void gnn_rowmerge(ROWMERGE_ARGS(T, U)) {\n"
        "    const uint c = gid.x, hi = gid.y;\n"
        "    uint nb = 0u;\n"
        "    if (c < P.fv && hi < P.nhub) {\n"
        "        const uint4 hd = hubs[P.hub0 + hi];\n"
        "        const uint row = hd.x;\n"
        "        const bool is_sum = P.op == 0u;\n"
        "        const bool is_max = P.op == 1u;\n"
        "        T acc = T(is_sum ? 0.0f : (is_max ? -INFINITY : INFINITY));\n"
        "        U idx = U(GNN_ARG_NONE);\n"
        "        for (uint s = hd.y; s < hd.y + hd.z; s++) {\n"
        "            const uint sl = s - P.seg0;\n"
        "            T v = part[sl * P.fv + c];\n"
        "            if (is_sum) {\n"
        "                acc += v;\n"
        "            } else {\n"
        "                auto better = is_max ? (v > acc) : (v < acc);\n"
        "                acc = select(acc, v, better);\n"
        "                if (P.has_arg != 0u) idx = select(idx, part_arg[sl * P.fv + c], better);\n"
        "            }\n"
        "        }\n"
        "        T r = acc;\n"
        "        if (is_sum) {\n"
        "            const uint deg = rp[row + 1u] - rp[row];\n"
        "            float sc = 1.0f;\n"
        "            if (P.post == 1u) sc = deg > 0u ? 1.0f / float(deg) : 0.0f;\n"
        "            if (P.post == 2u) sc = dinv[row];\n"
        "            r = acc * sc;\n"
        "        }\n"
        "        nb += nbad(r);\n"
        "        y[(row - P.y_row0) * P.y_ld + c] = r;\n"
        "        if (P.has_arg != 0u) arg[row * P.arg_ld + c] = idx;\n"
        "    }\n"
        "    gnn_report(err, 0u, nb);\n"
        "}\n"
        "\n"
        "template [[host_name(\"gnn_rowmerge_v4\")]] kernel void\n"
        "gnn_rowmerge<float4, uint4>(ROWMERGE_ARGS(float4, uint4));\n"
        "template [[host_name(\"gnn_rowmerge_s\")]] kernel void\n"
        "gnn_rowmerge<float, uint>(ROWMERGE_ARGS(float, uint));\n"
        "\n"
        "// ---- Dense transform: C = A1 W1^T (+ A2 W2^T) + bias, then act ----\n"
        "// 32x32 output tile per threadgroup of four simdgroups, 16x16 per simdgroup.\n"
        "kernel void gnn_gemm(device const float *A1 [[buffer(0)]],\n"
        "                     device const float *W1 [[buffer(1)]],\n"
        "                     device const float *A2 [[buffer(2)]],\n"
        "                     device const float *W2 [[buffer(3)]],\n"
        "                     device const float *bias [[buffer(4)]],\n"
        "                     device float *C [[buffer(5)]],\n"
        "                     device atomic_uint *err [[buffer(6)]],\n"
        "                     constant GemmP &P [[buffer(7)]],\n"
        "                     uint2 tgp [[threadgroup_position_in_grid]],\n"
        "                     uint tid [[thread_index_in_threadgroup]],\n"
        "                     uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float As[32 * 32];\n"
        "    threadgroup float Bs[32 * 32];\n"
        "    const uint m0 = tgp.y * 32u, n0 = tgp.x * 32u;\n"
        "    const uint sr = (sg >> 1) * 16u, sc = (sg & 1u) * 16u;\n"
        "    simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);\n"
        "    simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);\n"
        "    simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);\n"
        "    simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    const uint nph = P.has_a2 != 0u ? 2u : 1u;\n"
        "    for (uint ph = 0u; ph < nph; ph++) {\n"
        "        device const float *A = ph == 0u ? A1 : A2;\n"
        "        device const float *W = ph == 0u ? W1 : W2;\n"
        "        const uint K = ph == 0u ? P.K1 : P.K2;\n"
        "        const uint lda = ph == 0u ? P.lda1 : P.lda2;\n"
        "        for (uint k0 = 0u; k0 < K; k0 += 32u) {\n"
        "            for (uint t = 0u; t < 8u; t++) {\n"
        "                const uint idx = tid + t * 128u;\n"
        "                const uint r = idx >> 5, kk = idx & 31u;\n"
        "                const uint gk = k0 + kk;\n"
        "                const uint gr = m0 + r;\n"
        "                float av = 0.0f;\n"
        "                if (gr < P.M && gk < K) {\n"
        "                    av = A[gr * lda + gk];\n"
        "                    fl |= chk1(av);\n"
        "                }\n"
        "                As[r * 32u + kk] = av;\n"
        "                const uint gn = n0 + r;\n"
        "                float wv = 0.0f;\n"
        "                if (gn < P.N && gk < K) {\n"
        "                    wv = W[gn * K + gk];\n"
        "                    fl |= chk1(wv);\n"
        "                }\n"
        "                Bs[r * 32u + kk] = wv;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
        "                simdgroup_float8x8 a0, a1, b0, b1;\n"
        "                simdgroup_load(a0, As + sr * 32u + kk, 32);\n"
        "                simdgroup_load(a1, As + (sr + 8u) * 32u + kk, 32);\n"
        "                simdgroup_load(b0, Bs + sc * 32u + kk, 32, ulong2(0, 0), true);\n"
        "                simdgroup_load(b1, Bs + (sc + 8u) * 32u + kk, 32, ulong2(0, 0), true);\n"
        "                simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "                simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "                simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "                simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_store(c00, As + sr * 32u + sc, 32);\n"
        "    simdgroup_store(c01, As + sr * 32u + sc + 8u, 32);\n"
        "    simdgroup_store(c10, As + (sr + 8u) * 32u + sc, 32);\n"
        "    simdgroup_store(c11, As + (sr + 8u) * 32u + sc + 8u, 32);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint t = 0u; t < 8u; t++) {\n"
        "        const uint idx = tid + t * 128u;\n"
        "        const uint r = idx >> 5, cc = idx & 31u;\n"
        "        const uint gr = m0 + r, gn = n0 + cc;\n"
        "        if (gr < P.M && gn < P.N) {\n"
        "            float pre = As[r * 32u + cc];\n"
        "            if (P.has_b != 0u) {\n"
        "                const float b = bias[gn];\n"
        "                fl |= chk1(b);\n"
        "                pre += b;\n"
        "            }\n"
        "            const float v = isfinite(pre) ? gnn_act(pre, P.act) : pre;\n"
        "            nb += nbad(v);\n"
        "            C[gr * P.ldc + gn] = v;\n"
        "        }\n"
        "    }\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n"
        "// ---- Row epilogue: bias, residual, LayerNorm, activation (one simdgroup per row) ----\n"
        "kernel void gnn_epilogue(device float *Y [[buffer(0)]],\n"
        "                         device const float *res [[buffer(1)]],\n"
        "                         device const float *bias [[buffer(2)]],\n"
        "                         device const float *gamma [[buffer(3)]],\n"
        "                         device const float *beta [[buffer(4)]],\n"
        "                         device atomic_uint *err [[buffer(5)]],\n"
        "                         constant EpiP &P [[buffer(6)]],\n"
        "                         uint tgp [[threadgroup_position_in_grid]],\n"
        "                         uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                         uint nsg [[simdgroups_per_threadgroup]],\n"
        "                         uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint r = tgp * nsg + sg;\n"
        "    if (r >= P.rows) return;\n"
        "    device float *y = Y + r * P.n;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    float sum = 0.0f;\n"
        "    for (uint f = sgl; f < P.n; f += 32u) {\n"
        "        float v = y[f];\n"
        "        if (P.has_b != 0u) {\n"
        "            const float b = bias[f];\n"
        "            fl |= chk1(b);\n"
        "            v += b;\n"
        "        }\n"
        "        if (P.has_res != 0u) {\n"
        "            const float rv = res[r * P.ld_res + f];\n"
        "            fl |= chk1(rv);\n"
        "            v += rv;\n"
        "        }\n"
        "        y[f] = v;\n"
        "        sum += v;\n"
        "    }\n"
        "    if (P.ln != 0u) {\n"
        "        const float mu = simd_sum(sum) / float(P.n);\n"
        "        float mx = 0.0f;\n"
        "        for (uint f = sgl; f < P.n; f += 32u) {\n"
        "            mx = max(mx, fabs(y[f] - mu));\n"
        "        }\n"
        "        mx = simd_max(mx);\n"
        "        float inv;\n"
        "        if (mx > 1e10f && isfinite(mx)) {\n"
        "            float svar = 0.0f;\n"
        "            for (uint f = sgl; f < P.n; f += 32u) {\n"
        "                const float d = (y[f] - mu) / mx;\n"
        "                svar += d * d;\n"
        "            }\n"
        "            svar = simd_sum(svar) / float(P.n);\n"
        "            const float inv_mx = 1.0f / mx;\n"
        "            inv = inv_mx / sqrt(svar + P.eps * inv_mx * inv_mx);\n"
        "        } else {\n"
        "            float var = 0.0f;\n"
        "            for (uint f = sgl; f < P.n; f += 32u) {\n"
        "                const float d = y[f] - mu;\n"
        "                var += d * d;\n"
        "            }\n"
        "            var = simd_sum(var) / float(P.n);\n"
        "            inv = 1.0f / sqrt(var + P.eps);\n"
        "        }\n"
        "        if (!isfinite(mu) || !isfinite(inv)) nb += 1u;\n"
        "        for (uint f = sgl; f < P.n; f += 32u) {\n"
        "            const float g = gamma[f], bt = beta[f];\n"
        "            fl |= chk1(g) | chk1(bt);\n"
        "            const float pre = (y[f] - mu) * inv * g + bt;\n"
        "            const float v = isfinite(pre) ? gnn_act(pre, P.act) : pre;\n"
        "            nb += nbad(v);\n"
        "            y[f] = v;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint f = sgl; f < P.n; f += 32u) {\n"
        "            const float pre = y[f];\n"
        "            const float v = isfinite(pre) ? gnn_act(pre, P.act) : pre;\n"
        "            nb += nbad(v);\n"
        "            y[f] = v;\n"
        "        }\n"
        "    }\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n";
}

static NSString *gnn_metal_source_part2(void)
{
    return @
        "// ---- GATv2 forward ----\n"
        "// Fast path: one simdgroup per item holds every head; thread t covers EPL\n"
        "// contiguous features of head t / LPH, so a K or V row is one coalesced read.\n"
        "#define GATF_FAST_ARGS                                                         \\\n"
        "    device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],  \\\n"
        "    device const float4 *q [[buffer(2)]], device const float4 *k [[buffer(3)]], \\\n"
        "    device const float4 *v [[buffer(4)]], device const float4 *a [[buffer(5)]], \\\n"
        "    device float4 *out [[buffer(6)]], device float *lse [[buffer(7)]],          \\\n"
        "    device float *alpha [[buffer(8)]], device const uint4 *segs [[buffer(9)]],  \\\n"
        "    device float *part_ms [[buffer(10)]], device float4 *part_acc [[buffer(11)]], \\\n"
        "    device atomic_uint *err [[buffer(12)]], constant GatP &P [[buffer(13)]],     \\\n"
        "    uint tgp [[threadgroup_position_in_grid]],                                  \\\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],                                 \\\n"
        "    uint nsg [[simdgroups_per_threadgroup]],                                    \\\n"
        "    uint sgl [[thread_index_in_simdgroup]]\n"
        "\n"
        "template <uint EPL>\n"
        "kernel void gnn_gatf_fast(GATF_FAST_ARGS) {\n"
        "    constexpr uint V = EPL / 4u;\n"
        "    const uint item = tgp * nsg + sg;\n"
        "    if (item >= P.nrows + P.nseg) return;\n"
        "    uint row, e0, e1;\n"
        "    bool seg = false;\n"
        "    if (item < P.nrows) {\n"
        "        row = P.row0 + item;\n"
        "        e0 = rp[row];\n"
        "        e1 = rp[row + 1u];\n"
        "        if (P.hub_on != 0u && e1 - e0 > P.hub_deg) return;\n"
        "    } else {\n"
        "        const uint4 sd = segs[P.seg0 + item - P.nrows];\n"
        "        row = sd.x; e0 = sd.y; e1 = sd.z;\n"
        "        seg = true;\n"
        "    }\n"
        "    const uint LPH = P.LPH;\n"
        "    const uint h = sgl / LPH;\n"
        "    const bool lead = (sgl & (LPH - 1u)) == 0u;\n"
        "    const uint hv = P.HD / 4u;\n"
        "    const uint b4 = sgl * V;\n"
        "    const float sl = P.slope;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    float4 qv[V], av[V], acc[V];\n"
        "    for (uint t = 0u; t < V; t++) {\n"
        "        qv[t] = q[row * hv + b4 + t];\n"
        "        av[t] = a[b4 + t];\n"
        "        acc[t] = float4(0.0f);\n"
        "        fl |= chk4(qv[t]) | chk4(av[t]);\n"
        "    }\n"
        "    float m = -INFINITY, s = 0.0f;\n"
        "    uint e = e0;\n"
        "    for (; e + 1u < e1; e += 2u) {\n"
        "        const uint j0 = ci[e], j1 = ci[e + 1u];\n"
        "        float4 v0[V], v1[V];\n"
        "        float l0 = 0.0f, l1 = 0.0f;\n"
        "        for (uint t = 0u; t < V; t++) {\n"
        "            const float4 k0 = k[j0 * hv + b4 + t];\n"
        "            const float4 k1 = k[j1 * hv + b4 + t];\n"
        "            v0[t] = v[j0 * hv + b4 + t];\n"
        "            v1[t] = v[j1 * hv + b4 + t];\n"
        "            fl |= chk4(k0) | chk4(k1) | chk4(v0[t]) | chk4(v1[t]);\n"
        "            float4 z0 = qv[t] + k0, z1 = qv[t] + k1;\n"
        "            z0 = max(z0, z0 * sl);\n"
        "            z1 = max(z1, z1 * sl);\n"
        "            l0 += dot(av[t], z0);\n"
        "            l1 += dot(av[t], z1);\n"
        "        }\n"
        "        for (uint off = LPH >> 1; off > 0u; off >>= 1) {\n"
        "            l0 += simd_shuffle_xor(l0, (ushort)off);\n"
        "            l1 += simd_shuffle_xor(l1, (ushort)off);\n"
        "        }\n"
        "        if (P.has_alpha != 0u && lead) {\n"
        "            alpha[e * P.H + h] = l0;\n"
        "            alpha[(e + 1u) * P.H + h] = l1;\n"
        "        }\n"
        "        const float mn = max(m, max(l0, l1));\n"
        "        const float scl = exp(m - mn), p0 = exp(l0 - mn), p1 = exp(l1 - mn);\n"
        "        s = s * scl + p0 + p1;\n"
        "        for (uint t = 0u; t < V; t++) acc[t] = acc[t] * scl + p0 * v0[t] + p1 * v1[t];\n"
        "        m = mn;\n"
        "    }\n"
        "    if (e < e1) {\n"
        "        const uint j0 = ci[e];\n"
        "        float4 v0[V];\n"
        "        float l0 = 0.0f;\n"
        "        for (uint t = 0u; t < V; t++) {\n"
        "            const float4 k0 = k[j0 * hv + b4 + t];\n"
        "            v0[t] = v[j0 * hv + b4 + t];\n"
        "            fl |= chk4(k0) | chk4(v0[t]);\n"
        "            float4 z0 = qv[t] + k0;\n"
        "            z0 = max(z0, z0 * sl);\n"
        "            l0 += dot(av[t], z0);\n"
        "        }\n"
        "        for (uint off = LPH >> 1; off > 0u; off >>= 1) {\n"
        "            l0 += simd_shuffle_xor(l0, (ushort)off);\n"
        "        }\n"
        "        if (P.has_alpha != 0u && lead) alpha[e * P.H + h] = l0;\n"
        "        const float mn = max(m, l0);\n"
        "        const float scl = exp(m - mn), p0 = exp(l0 - mn);\n"
        "        s = s * scl + p0;\n"
        "        for (uint t = 0u; t < V; t++) acc[t] = acc[t] * scl + p0 * v0[t];\n"
        "        m = mn;\n"
        "    }\n"
        "    if (!seg) {\n"
        "        const bool has = e1 > e0;\n"
        "        const float inv = has ? 1.0f / s : 0.0f;\n"
        "        for (uint t = 0u; t < V; t++) {\n"
        "            const float4 r = acc[t] * inv;\n"
        "            nb += nbad(r);\n"
        "            out[row * hv + b4 + t] = r;\n"
        "        }\n"
        "        const float L = has ? m + log(s) : -INFINITY;\n"
        "        if (P.has_lse != 0u && lead) lse[row * P.H + h] = L;\n"
        "        if (P.has_alpha != 0u && has) {\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "            const uint n = (e1 - e0) * P.H;\n"
        "            for (uint i0 = 0u; i0 < n; i0 += 32u) {\n"
        "                const uint idx = i0 + sgl;\n"
        "                const uint hh = idx % P.H;\n"
        "                const float Lh = simd_shuffle(L, (ushort)(hh * LPH));\n"
        "                if (idx < n) {\n"
        "                    const uint ai = e0 * P.H + idx;\n"
        "                    alpha[ai] = exp(alpha[ai] - Lh);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        const uint slot = item - P.nrows;\n"
        "        if (lead) {\n"
        "            part_ms[(slot * P.H + h) * 2u] = m;\n"
        "            part_ms[(slot * P.H + h) * 2u + 1u] = s;\n"
        "        }\n"
        "        for (uint t = 0u; t < V; t++) part_acc[slot * hv + b4 + t] = acc[t];\n"
        "    }\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n"
        "template [[host_name(\"gnn_gatf_fast4\")]] kernel void gnn_gatf_fast<4u>(GATF_FAST_ARGS);\n"
        "template [[host_name(\"gnn_gatf_fast8\")]] kernel void gnn_gatf_fast<8u>(GATF_FAST_ARGS);\n"
        "template [[host_name(\"gnn_gatf_fast16\")]] kernel void gnn_gatf_fast<16u>(GATF_FAST_ARGS);\n"
        "\n"
        "// General path: one simdgroup per (item, head), its threads stride the head's features.\n"
        "#define GATF_GEN_ARGS                                                          \\\n"
        "    device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],  \\\n"
        "    device const float *q [[buffer(2)]], device const float *k [[buffer(3)]],  \\\n"
        "    device const float *v [[buffer(4)]], device const float *a [[buffer(5)]],  \\\n"
        "    device float *out [[buffer(6)]], device float *lse [[buffer(7)]],          \\\n"
        "    device float *alpha [[buffer(8)]], device const uint4 *segs [[buffer(9)]], \\\n"
        "    device float *part_ms [[buffer(10)]], device float *part_acc [[buffer(11)]], \\\n"
        "    device atomic_uint *err [[buffer(12)]], constant GatP &P [[buffer(13)]],    \\\n"
        "    uint tgp [[threadgroup_position_in_grid]],                                 \\\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],                                \\\n"
        "    uint nsg [[simdgroups_per_threadgroup]],                                   \\\n"
        "    uint sgl [[thread_index_in_simdgroup]]\n"
        "\n"
        "template <uint NPL>\n"
        "kernel void gnn_gatf_gen(GATF_GEN_ARGS) {\n"
        "    const uint gsg = tgp * nsg + sg;\n"
        "    const uint item = gsg / P.H, hd = gsg % P.H;\n"
        "    if (item >= P.nrows + P.nseg) return;\n"
        "    uint row, e0, e1;\n"
        "    bool seg = false;\n"
        "    if (item < P.nrows) {\n"
        "        row = P.row0 + item;\n"
        "        e0 = rp[row];\n"
        "        e1 = rp[row + 1u];\n"
        "        if (P.hub_on != 0u && e1 - e0 > P.hub_deg) return;\n"
        "    } else {\n"
        "        const uint4 sd = segs[P.seg0 + item - P.nrows];\n"
        "        row = sd.x; e0 = sd.y; e1 = sd.z;\n"
        "        seg = true;\n"
        "    }\n"
        "    const uint D = P.D, HD = P.HD, ho = hd * D;\n"
        "    const float sl = P.slope;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    float qv[NPL], av[NPL], acc[NPL];\n"
        "    for (uint t = 0u; t < NPL; t++) {\n"
        "        const uint d = sgl + 32u * t;\n"
        "        const bool ok = d < D;\n"
        "        qv[t] = ok ? q[row * HD + ho + d] : 0.0f;\n"
        "        av[t] = ok ? a[ho + d] : 0.0f;\n"
        "        acc[t] = 0.0f;\n"
        "        fl |= chk1(qv[t]) | chk1(av[t]);\n"
        "    }\n"
        "    float m = -INFINITY, s = 0.0f;\n"
        "    for (uint e = e0; e < e1; e++) {\n"
        "        const uint j = ci[e];\n"
        "        float vv[NPL];\n"
        "        float l = 0.0f;\n"
        "        for (uint t = 0u; t < NPL; t++) {\n"
        "            const uint d = sgl + 32u * t;\n"
        "            float kk = 0.0f;\n"
        "            vv[t] = 0.0f;\n"
        "            if (d < D) {\n"
        "                kk = k[j * HD + ho + d];\n"
        "                vv[t] = v[j * HD + ho + d];\n"
        "                fl |= chk1(kk) | chk1(vv[t]);\n"
        "            }\n"
        "            const float z = qv[t] + kk;\n"
        "            l += av[t] * max(z, z * sl);\n"
        "        }\n"
        "        l = simd_sum(l);\n"
        "        if (P.has_alpha != 0u && sgl == 0u) alpha[e * P.H + hd] = l;\n"
        "        const float mn = max(m, l);\n"
        "        const float scl = exp(m - mn), p = exp(l - mn);\n"
        "        s = s * scl + p;\n"
        "        for (uint t = 0u; t < NPL; t++) acc[t] = acc[t] * scl + p * vv[t];\n"
        "        m = mn;\n"
        "    }\n"
        "    if (!seg) {\n"
        "        const bool has = e1 > e0;\n"
        "        const float inv = has ? 1.0f / s : 0.0f;\n"
        "        for (uint t = 0u; t < NPL; t++) {\n"
        "            const uint d = sgl + 32u * t;\n"
        "            if (d < D) {\n"
        "                const float r = acc[t] * inv;\n"
        "                nb += nbad(r);\n"
        "                out[row * HD + ho + d] = r;\n"
        "            }\n"
        "        }\n"
        "        const float L = has ? m + log(s) : -INFINITY;\n"
        "        if (P.has_lse != 0u && sgl == 0u) lse[row * P.H + hd] = L;\n"
        "        if (P.has_alpha != 0u && has) {\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "            for (uint e = e0 + sgl; e < e1; e += 32u) {\n"
        "                alpha[e * P.H + hd] = exp(alpha[e * P.H + hd] - L);\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        const uint slot = item - P.nrows;\n"
        "        if (sgl == 0u) {\n"
        "            part_ms[(slot * P.H + hd) * 2u] = m;\n"
        "            part_ms[(slot * P.H + hd) * 2u + 1u] = s;\n"
        "        }\n"
        "        for (uint t = 0u; t < NPL; t++) {\n"
        "            const uint d = sgl + 32u * t;\n"
        "            if (d < D) part_acc[slot * HD + ho + d] = acc[t];\n"
        "        }\n"
        "    }\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n"
        "template [[host_name(\"gnn_gatf_gen1\")]] kernel void gnn_gatf_gen<1u>(GATF_GEN_ARGS);\n"
        "template [[host_name(\"gnn_gatf_gen2\")]] kernel void gnn_gatf_gen<2u>(GATF_GEN_ARGS);\n"
        "template [[host_name(\"gnn_gatf_gen4\")]] kernel void gnn_gatf_gen<4u>(GATF_GEN_ARGS);\n"
        "template [[host_name(\"gnn_gatf_gen8\")]] kernel void gnn_gatf_gen<8u>(GATF_GEN_ARGS);\n"
        "\n"
        "// Hub rows: combine segment partials (m, s, acc) in segment order.\n"
        "kernel void gnn_gatf_merge(device const uint *rp [[buffer(0)]],\n"
        "                           device const uint4 *hubs [[buffer(1)]],\n"
        "                           device const float *part_ms [[buffer(2)]],\n"
        "                           device const float *part_acc [[buffer(3)]],\n"
        "                           device float *out [[buffer(4)]],\n"
        "                           device float *lse [[buffer(5)]],\n"
        "                           device float *alpha [[buffer(6)]],\n"
        "                           device atomic_uint *err [[buffer(7)]],\n"
        "                           constant GatP &P [[buffer(8)]],\n"
        "                           uint tgp [[threadgroup_position_in_grid]],\n"
        "                           uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                           uint nsg [[simdgroups_per_threadgroup]],\n"
        "                           uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint gsg = tgp * nsg + sg;\n"
        "    const uint hi = gsg / P.H, hd = gsg % P.H;\n"
        "    if (hi >= P.nhub) return;\n"
        "    const uint4 hb = hubs[P.hub0 + hi];\n"
        "    const uint row = hb.x, D = P.D, HD = P.HD, ho = hd * D;\n"
        "    uint nb = 0u;\n"
        "    float M = -INFINITY;\n"
        "    for (uint t = 0u; t < hb.z; t++) {\n"
        "        M = max(M, part_ms[((hb.y + t - P.seg0) * P.H + hd) * 2u]);\n"
        "    }\n"
        "    float S = 0.0f;\n"
        "    for (uint t = 0u; t < hb.z; t++) {\n"
        "        const uint pi = ((hb.y + t - P.seg0) * P.H + hd) * 2u;\n"
        "        S += part_ms[pi + 1u] * exp(part_ms[pi] - M);\n"
        "    }\n"
        "    const float inv = 1.0f / S;\n"
        "    for (uint d = sgl; d < D; d += 32u) {\n"
        "        float acc = 0.0f;\n"
        "        for (uint t = 0u; t < hb.z; t++) {\n"
        "            const uint sl = hb.y + t - P.seg0;\n"
        "            acc += part_acc[sl * HD + ho + d] * exp(part_ms[(sl * P.H + hd) * 2u] - M);\n"
        "        }\n"
        "        const float r = acc * inv;\n"
        "        nb += nbad(r);\n"
        "        out[row * HD + ho + d] = r;\n"
        "    }\n"
        "    const float L = M + log(S);\n"
        "    if (P.has_lse != 0u && sgl == 0u) lse[row * P.H + hd] = L;\n"
        "    if (P.has_alpha != 0u) {\n"
        "        const uint e0 = rp[row], e1 = rp[row + 1u];\n"
        "        for (uint e = e0 + sgl; e < e1; e += 32u) {\n"
        "            alpha[e * P.H + hd] = exp(alpha[e * P.H + hd] - L);\n"
        "        }\n"
        "    }\n"
        "    gnn_report(err, 0u, nb);\n"
        "}\n"
        "\n";
}

static NSString *gnn_metal_source_part3(void)
{
    return @
        "// ---- GATv2 backward ----\n"
        "// delta[i, h] = <dout[i, h, :], out[i, h, :]>, one simdgroup per row.\n"
        "kernel void gnn_gat_delta(device const uint *rp [[buffer(0)]],\n"
        "                          device const float *out [[buffer(1)]],\n"
        "                          device const float *dout [[buffer(2)]],\n"
        "                          device const float *lse [[buffer(3)]],\n"
        "                          device float *delta [[buffer(4)]],\n"
        "                          device atomic_uint *err [[buffer(5)]],\n"
        "                          constant GatP &P [[buffer(6)]],\n"
        "                          uint tgp [[threadgroup_position_in_grid]],\n"
        "                          uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                          uint nsg [[simdgroups_per_threadgroup]],\n"
        "                          uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint row = tgp * nsg + sg;\n"
        "    if (row >= P.n_dst) return;\n"
        "    const uint D = P.D, HD = P.HD;\n"
        "    const bool has = rp[row + 1u] > rp[row];\n"
        "    uint fl = 0u;\n"
        "    for (uint hd = 0u; hd < P.H; hd++) {\n"
        "        float part = 0.0f;\n"
        "        for (uint d = sgl; d < D; d += 32u) {\n"
        "            const float o = out[row * HD + hd * D + d];\n"
        "            const float g = dout[row * HD + hd * D + d];\n"
        "            fl |= chk1(o) | chk1(g);\n"
        "            part += o * g;\n"
        "        }\n"
        "        part = simd_sum(part);\n"
        "        if (sgl == 0u) {\n"
        "            delta[row * P.H + hd] = part;\n"
        "            if (has) fl |= chk1(lse[row * P.H + hd]);\n"
        "        }\n"
        "    }\n"
        "    gnn_report(err, fl, 0u);\n"
        "}\n"
        "\n"
        "// Pass 1 over destination items (rows, then hub segments): dQ per item and a\n"
        "// per-simdgroup da partial. A fixed grid strides the items, so the partial\n"
        "// sums and their order do not depend on scheduling.\n"
        "#define GATB1_FAST_ARGS                                                        \\\n"
        "    device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],  \\\n"
        "    device const float4 *q [[buffer(2)]], device const float4 *k [[buffer(3)]], \\\n"
        "    device const float4 *v [[buffer(4)]], device const float4 *a [[buffer(5)]], \\\n"
        "    device const float *lse [[buffer(6)]], device const float *delta [[buffer(7)]], \\\n"
        "    device const float4 *dout [[buffer(8)]], device float4 *dq [[buffer(9)]],    \\\n"
        "    device const uint4 *segs [[buffer(10)]], device float4 *dq_part [[buffer(11)]], \\\n"
        "    device float4 *da_part [[buffer(12)]], device atomic_uint *err [[buffer(13)]], \\\n"
        "    constant GatP &P [[buffer(14)]], uint2 tgp [[threadgroup_position_in_grid]], \\\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],                                 \\\n"
        "    uint nsg [[simdgroups_per_threadgroup]],                                    \\\n"
        "    uint sgl [[thread_index_in_simdgroup]]\n"
        "\n"
        "template <uint EPL>\n"
        "kernel void gnn_gatb1_fast(GATB1_FAST_ARGS) {\n"
        "    constexpr uint V = EPL / 4u;\n"
        "    const uint gsg = tgp.x * nsg + sg;\n"
        "    const uint LPH = P.LPH;\n"
        "    const uint h = sgl / LPH;\n"
        "    const uint hv = P.HD / 4u;\n"
        "    const uint b4 = sgl * V;\n"
        "    const float sl = P.slope;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    float4 av[V], da[V];\n"
        "    for (uint t = 0u; t < V; t++) {\n"
        "        av[t] = a[b4 + t];\n"
        "        fl |= chk4(av[t]);\n"
        "        da[t] = float4(0.0f);\n"
        "    }\n"
        "    const uint nit = P.nrows + P.nseg;\n"
        "    for (uint it = gsg; it < nit; it += P.ptot) {\n"
        "        uint row, e0, e1;\n"
        "        bool seg = false;\n"
        "        if (it < P.nrows) {\n"
        "            row = P.row0 + it;\n"
        "            e0 = rp[row];\n"
        "            e1 = rp[row + 1u];\n"
        "            if (P.hub_on != 0u && e1 - e0 > P.hub_deg) continue;\n"
        "        } else {\n"
        "            const uint4 sd = segs[P.seg0 + it - P.nrows];\n"
        "            row = sd.x; e0 = sd.y; e1 = sd.z;\n"
        "            seg = true;\n"
        "        }\n"
        "        float4 qv[V], gv[V], dqa[V];\n"
        "        for (uint t = 0u; t < V; t++) {\n"
        "            qv[t] = q[row * hv + b4 + t];\n"
        "            gv[t] = dout[row * hv + b4 + t];\n"
        "            fl |= chk4(qv[t]) | chk4(gv[t]);\n"
        "            dqa[t] = float4(0.0f);\n"
        "        }\n"
        "        const float L = e1 > e0 ? lse[row * P.H + h] : 0.0f;\n"
        "        const float dl = delta[row * P.H + h];\n"
        "        for (uint e = e0; e < e1; e++) {\n"
        "            const uint j = ci[e];\n"
        "            float4 z[V];\n"
        "            float sp = 0.0f, dp = 0.0f;\n"
        "            for (uint t = 0u; t < V; t++) {\n"
        "                const float4 kk = k[j * hv + b4 + t];\n"
        "                const float4 vv = v[j * hv + b4 + t];\n"
        "                fl |= chk4(kk) | chk4(vv);\n"
        "                z[t] = qv[t] + kk;\n"
        "                sp += dot(av[t], max(z[t], z[t] * sl));\n"
        "                dp += dot(gv[t], vv);\n"
        "            }\n"
        "            for (uint off = LPH >> 1; off > 0u; off >>= 1) {\n"
        "                sp += simd_shuffle_xor(sp, (ushort)off);\n"
        "                dp += simd_shuffle_xor(dp, (ushort)off);\n"
        "            }\n"
        "            const float p = exp(sp - L);\n"
        "            const float ds = p * (dp - dl);\n"
        "            for (uint t = 0u; t < V; t++) {\n"
        "                const float4 u = max(z[t], z[t] * sl);\n"
        "                const float4 dlr = select(float4(sl), float4(1.0f), z[t] > 0.0f);\n"
        "                dqa[t] += ds * av[t] * dlr;\n"
        "                da[t] += ds * u;\n"
        "            }\n"
        "        }\n"
        "        if (!seg) {\n"
        "            for (uint t = 0u; t < V; t++) {\n"
        "                nb += nbad(dqa[t]);\n"
        "                dq[row * hv + b4 + t] = dqa[t];\n"
        "            }\n"
        "        } else {\n"
        "            const uint slot = it - P.nrows;\n"
        "            for (uint t = 0u; t < V; t++) dq_part[slot * hv + b4 + t] = dqa[t];\n"
        "        }\n"
        "    }\n"
        "    for (uint t = 0u; t < V; t++) da_part[gsg * hv + b4 + t] = da[t];\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n"
        "template [[host_name(\"gnn_gatb1_fast4\")]] kernel void gnn_gatb1_fast<4u>(GATB1_FAST_ARGS);\n"
        "template [[host_name(\"gnn_gatb1_fast8\")]] kernel void gnn_gatb1_fast<8u>(GATB1_FAST_ARGS);\n"
        "template [[host_name(\"gnn_gatb1_fast16\")]] kernel void gnn_gatb1_fast<16u>(GATB1_FAST_ARGS);\n"
        "\n"
        "#define GATB1_GEN_ARGS                                                         \\\n"
        "    device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],  \\\n"
        "    device const float *q [[buffer(2)]], device const float *k [[buffer(3)]],  \\\n"
        "    device const float *v [[buffer(4)]], device const float *a [[buffer(5)]],  \\\n"
        "    device const float *lse [[buffer(6)]], device const float *delta [[buffer(7)]], \\\n"
        "    device const float *dout [[buffer(8)]], device float *dq [[buffer(9)]],     \\\n"
        "    device const uint4 *segs [[buffer(10)]], device float *dq_part [[buffer(11)]], \\\n"
        "    device float *da_part [[buffer(12)]], device atomic_uint *err [[buffer(13)]], \\\n"
        "    constant GatP &P [[buffer(14)]], uint2 tgp [[threadgroup_position_in_grid]], \\\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],                                 \\\n"
        "    uint nsg [[simdgroups_per_threadgroup]],                                    \\\n"
        "    uint sgl [[thread_index_in_simdgroup]]\n"
        "\n"
        "template <uint NPL>\n"
        "kernel void gnn_gatb1_gen(GATB1_GEN_ARGS) {\n"
        "    const uint gsg = tgp.x * nsg + sg;\n"
        "    const uint hd = tgp.y;\n"
        "    const uint D = P.D, HD = P.HD, ho = hd * D;\n"
        "    const float sl = P.slope;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    float av[NPL], da[NPL];\n"
        "    for (uint t = 0u; t < NPL; t++) {\n"
        "        const uint d = sgl + 32u * t;\n"
        "        av[t] = d < D ? a[ho + d] : 0.0f;\n"
        "        fl |= chk1(av[t]);\n"
        "        da[t] = 0.0f;\n"
        "    }\n"
        "    const uint nit = P.nrows + P.nseg;\n"
        "    for (uint it = gsg; it < nit; it += P.ptot) {\n"
        "        uint row, e0, e1;\n"
        "        bool seg = false;\n"
        "        if (it < P.nrows) {\n"
        "            row = P.row0 + it;\n"
        "            e0 = rp[row];\n"
        "            e1 = rp[row + 1u];\n"
        "            if (P.hub_on != 0u && e1 - e0 > P.hub_deg) continue;\n"
        "        } else {\n"
        "            const uint4 sd = segs[P.seg0 + it - P.nrows];\n"
        "            row = sd.x; e0 = sd.y; e1 = sd.z;\n"
        "            seg = true;\n"
        "        }\n"
        "        float qv[NPL], gv[NPL], dqa[NPL];\n"
        "        for (uint t = 0u; t < NPL; t++) {\n"
        "            const uint d = sgl + 32u * t;\n"
        "            const bool ok = d < D;\n"
        "            qv[t] = ok ? q[row * HD + ho + d] : 0.0f;\n"
        "            gv[t] = ok ? dout[row * HD + ho + d] : 0.0f;\n"
        "            fl |= chk1(qv[t]) | chk1(gv[t]);\n"
        "            dqa[t] = 0.0f;\n"
        "        }\n"
        "        const float L = e1 > e0 ? lse[row * P.H + hd] : 0.0f;\n"
        "        const float dl = delta[row * P.H + hd];\n"
        "        for (uint e = e0; e < e1; e++) {\n"
        "            const uint j = ci[e];\n"
        "            float z[NPL];\n"
        "            float sp = 0.0f, dp = 0.0f;\n"
        "            for (uint t = 0u; t < NPL; t++) {\n"
        "                const uint d = sgl + 32u * t;\n"
        "                float kk = 0.0f, vv = 0.0f;\n"
        "                if (d < D) {\n"
        "                    kk = k[j * HD + ho + d];\n"
        "                    vv = v[j * HD + ho + d];\n"
        "                    fl |= chk1(kk) | chk1(vv);\n"
        "                }\n"
        "                z[t] = qv[t] + kk;\n"
        "                sp += av[t] * max(z[t], z[t] * sl);\n"
        "                dp += gv[t] * vv;\n"
        "            }\n"
        "            sp = simd_sum(sp);\n"
        "            dp = simd_sum(dp);\n"
        "            const float p = exp(sp - L);\n"
        "            const float ds = p * (dp - dl);\n"
        "            for (uint t = 0u; t < NPL; t++) {\n"
        "                const float u = max(z[t], z[t] * sl);\n"
        "                const float dlr = z[t] > 0.0f ? 1.0f : sl;\n"
        "                dqa[t] += ds * av[t] * dlr;\n"
        "                da[t] += ds * u;\n"
        "            }\n"
        "        }\n"
        "        for (uint t = 0u; t < NPL; t++) {\n"
        "            const uint d = sgl + 32u * t;\n"
        "            if (d >= D) continue;\n"
        "            if (!seg) {\n"
        "                nb += nbad(dqa[t]);\n"
        "                dq[row * HD + ho + d] = dqa[t];\n"
        "            } else {\n"
        "                dq_part[(it - P.nrows) * HD + ho + d] = dqa[t];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint t = 0u; t < NPL; t++) {\n"
        "        const uint d = sgl + 32u * t;\n"
        "        if (d < D) da_part[gsg * HD + ho + d] = da[t];\n"
        "    }\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n"
        "template [[host_name(\"gnn_gatb1_gen1\")]] kernel void gnn_gatb1_gen<1u>(GATB1_GEN_ARGS);\n"
        "template [[host_name(\"gnn_gatb1_gen2\")]] kernel void gnn_gatb1_gen<2u>(GATB1_GEN_ARGS);\n"
        "template [[host_name(\"gnn_gatb1_gen4\")]] kernel void gnn_gatb1_gen<4u>(GATB1_GEN_ARGS);\n"
        "template [[host_name(\"gnn_gatb1_gen8\")]] kernel void gnn_gatb1_gen<8u>(GATB1_GEN_ARGS);\n"
        "\n"
        "// Hub rows: dq = sum of the segment partials in segment order.\n"
        "kernel void gnn_gatb1_merge(device const uint4 *hubs [[buffer(0)]],\n"
        "                            device const float *dq_part [[buffer(1)]],\n"
        "                            device float *dq [[buffer(2)]],\n"
        "                            device atomic_uint *err [[buffer(3)]],\n"
        "                            constant GatP &P [[buffer(4)]],\n"
        "                            uint2 gid [[thread_position_in_grid]]) {\n"
        "    const uint x = gid.x, hi = gid.y;\n"
        "    uint nb = 0u;\n"
        "    if (x < P.HD && hi < P.nhub) {\n"
        "        const uint4 hb = hubs[P.hub0 + hi];\n"
        "        float acc = 0.0f;\n"
        "        for (uint t = 0u; t < hb.z; t++) acc += dq_part[(hb.y + t - P.seg0) * P.HD + x];\n"
        "        nb += nbad(acc);\n"
        "        dq[hb.x * P.HD + x] = acc;\n"
        "    }\n"
        "    gnn_report(err, 0u, nb);\n"
        "}\n"
        "\n"
        "// da[x] = sum over the fixed grid's partials, in grid order.\n"
        "kernel void gnn_gat_da_reduce(device const float *da_part [[buffer(0)]],\n"
        "                              device float *da [[buffer(1)]],\n"
        "                              device atomic_uint *err [[buffer(2)]],\n"
        "                              constant GatP &P [[buffer(3)]],\n"
        "                              uint x [[thread_position_in_grid]]) {\n"
        "    uint nb = 0u;\n"
        "    if (x < P.HD) {\n"
        "        float acc = 0.0f;\n"
        "        for (uint p = 0u; p < P.ptot; p++) acc += da_part[p * P.HD + x];\n"
        "        nb += nbad(acc);\n"
        "        da[x] = acc;\n"
        "    }\n"
        "    gnn_report(err, 0u, nb);\n"
        "}\n"
        "\n"
        "// Pass 2 over sources through the transposed CSR: dK and dV.\n"
        "#define GATB2_FAST_ARGS                                                        \\\n"
        "    device const uint *trp [[buffer(0)]], device const uint *tci [[buffer(1)]], \\\n"
        "    device const float4 *q [[buffer(2)]], device const float4 *k [[buffer(3)]], \\\n"
        "    device const float4 *v [[buffer(4)]], device const float4 *a [[buffer(5)]], \\\n"
        "    device const float *lse [[buffer(6)]], device const float *delta [[buffer(7)]], \\\n"
        "    device const float4 *dout [[buffer(8)]], device float4 *dk [[buffer(9)]],    \\\n"
        "    device float4 *dv [[buffer(10)]], device atomic_uint *err [[buffer(11)]],     \\\n"
        "    constant GatP &P [[buffer(12)]], uint tgp [[threadgroup_position_in_grid]],   \\\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],                                  \\\n"
        "    uint nsg [[simdgroups_per_threadgroup]],                                     \\\n"
        "    uint sgl [[thread_index_in_simdgroup]]\n"
        "\n"
        "template <uint EPL>\n"
        "kernel void gnn_gatb2_fast(GATB2_FAST_ARGS) {\n"
        "    constexpr uint V = EPL / 4u;\n"
        "    const uint gsg = tgp * nsg + sg;\n"
        "    if (gsg >= P.nsrc) return;\n"
        "    const uint j = P.src0 + gsg;\n"
        "    const uint LPH = P.LPH;\n"
        "    const uint h = sgl / LPH;\n"
        "    const uint hv = P.HD / 4u;\n"
        "    const uint b4 = sgl * V;\n"
        "    const float sl = P.slope;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    float4 kv[V], vv[V], av[V], dka[V], dva[V];\n"
        "    for (uint t = 0u; t < V; t++) {\n"
        "        kv[t] = k[j * hv + b4 + t];\n"
        "        vv[t] = v[j * hv + b4 + t];\n"
        "        av[t] = a[b4 + t];\n"
        "        fl |= chk4(kv[t]) | chk4(vv[t]) | chk4(av[t]);\n"
        "        dka[t] = float4(0.0f);\n"
        "        dva[t] = float4(0.0f);\n"
        "    }\n"
        "    const uint t0 = trp[j], t1 = trp[j + 1u];\n"
        "    for (uint te = t0; te < t1; te++) {\n"
        "        const uint i = tci[te];\n"
        "        float4 z[V], gv[V];\n"
        "        float sp = 0.0f, dp = 0.0f;\n"
        "        for (uint t = 0u; t < V; t++) {\n"
        "            const float4 qv = q[i * hv + b4 + t];\n"
        "            gv[t] = dout[i * hv + b4 + t];\n"
        "            fl |= chk4(qv) | chk4(gv[t]);\n"
        "            z[t] = qv + kv[t];\n"
        "            sp += dot(av[t], max(z[t], z[t] * sl));\n"
        "            dp += dot(gv[t], vv[t]);\n"
        "        }\n"
        "        for (uint off = LPH >> 1; off > 0u; off >>= 1) {\n"
        "            sp += simd_shuffle_xor(sp, (ushort)off);\n"
        "            dp += simd_shuffle_xor(dp, (ushort)off);\n"
        "        }\n"
        "        const float p = exp(sp - lse[i * P.H + h]);\n"
        "        const float ds = p * (dp - delta[i * P.H + h]);\n"
        "        for (uint t = 0u; t < V; t++) {\n"
        "            const float4 dlr = select(float4(sl), float4(1.0f), z[t] > 0.0f);\n"
        "            dva[t] += p * gv[t];\n"
        "            dka[t] += ds * av[t] * dlr;\n"
        "        }\n"
        "    }\n"
        "    for (uint t = 0u; t < V; t++) {\n"
        "        nb += nbad(dka[t]) + nbad(dva[t]);\n"
        "        dk[j * hv + b4 + t] = dka[t];\n"
        "        dv[j * hv + b4 + t] = dva[t];\n"
        "    }\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n"
        "template [[host_name(\"gnn_gatb2_fast4\")]] kernel void gnn_gatb2_fast<4u>(GATB2_FAST_ARGS);\n"
        "template [[host_name(\"gnn_gatb2_fast8\")]] kernel void gnn_gatb2_fast<8u>(GATB2_FAST_ARGS);\n"
        "template [[host_name(\"gnn_gatb2_fast16\")]] kernel void gnn_gatb2_fast<16u>(GATB2_FAST_ARGS);\n"
        "\n"
        "#define GATB2_GEN_ARGS                                                         \\\n"
        "    device const uint *trp [[buffer(0)]], device const uint *tci [[buffer(1)]], \\\n"
        "    device const float *q [[buffer(2)]], device const float *k [[buffer(3)]],  \\\n"
        "    device const float *v [[buffer(4)]], device const float *a [[buffer(5)]],  \\\n"
        "    device const float *lse [[buffer(6)]], device const float *delta [[buffer(7)]], \\\n"
        "    device const float *dout [[buffer(8)]], device float *dk [[buffer(9)]],     \\\n"
        "    device float *dv [[buffer(10)]], device atomic_uint *err [[buffer(11)]],     \\\n"
        "    constant GatP &P [[buffer(12)]], uint tgp [[threadgroup_position_in_grid]],  \\\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],                                 \\\n"
        "    uint nsg [[simdgroups_per_threadgroup]],                                    \\\n"
        "    uint sgl [[thread_index_in_simdgroup]]\n"
        "\n"
        "template <uint NPL>\n"
        "kernel void gnn_gatb2_gen(GATB2_GEN_ARGS) {\n"
        "    const uint gsg = tgp * nsg + sg;\n"
        "    const uint item = gsg / P.H, hd = gsg % P.H;\n"
        "    if (item >= P.nsrc) return;\n"
        "    const uint j = P.src0 + item;\n"
        "    const uint D = P.D, HD = P.HD, ho = hd * D;\n"
        "    const float sl = P.slope;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    float kv[NPL], vv[NPL], av[NPL], dka[NPL], dva[NPL];\n"
        "    for (uint t = 0u; t < NPL; t++) {\n"
        "        const uint d = sgl + 32u * t;\n"
        "        const bool ok = d < D;\n"
        "        kv[t] = ok ? k[j * HD + ho + d] : 0.0f;\n"
        "        vv[t] = ok ? v[j * HD + ho + d] : 0.0f;\n"
        "        av[t] = ok ? a[ho + d] : 0.0f;\n"
        "        fl |= chk1(kv[t]) | chk1(vv[t]) | chk1(av[t]);\n"
        "        dka[t] = 0.0f;\n"
        "        dva[t] = 0.0f;\n"
        "    }\n"
        "    const uint t0 = trp[j], t1 = trp[j + 1u];\n"
        "    for (uint te = t0; te < t1; te++) {\n"
        "        const uint i = tci[te];\n"
        "        float z[NPL], gv[NPL];\n"
        "        float sp = 0.0f, dp = 0.0f;\n"
        "        for (uint t = 0u; t < NPL; t++) {\n"
        "            const uint d = sgl + 32u * t;\n"
        "            float qv = 0.0f;\n"
        "            gv[t] = 0.0f;\n"
        "            if (d < D) {\n"
        "                qv = q[i * HD + ho + d];\n"
        "                gv[t] = dout[i * HD + ho + d];\n"
        "                fl |= chk1(qv) | chk1(gv[t]);\n"
        "            }\n"
        "            z[t] = qv + kv[t];\n"
        "            sp += av[t] * max(z[t], z[t] * sl);\n"
        "            dp += gv[t] * vv[t];\n"
        "        }\n"
        "        sp = simd_sum(sp);\n"
        "        dp = simd_sum(dp);\n"
        "        const float p = exp(sp - lse[i * P.H + hd]);\n"
        "        const float ds = p * (dp - delta[i * P.H + hd]);\n"
        "        for (uint t = 0u; t < NPL; t++) {\n"
        "            const float dlr = z[t] > 0.0f ? 1.0f : sl;\n"
        "            dva[t] += p * gv[t];\n"
        "            dka[t] += ds * av[t] * dlr;\n"
        "        }\n"
        "    }\n"
        "    for (uint t = 0u; t < NPL; t++) {\n"
        "        const uint d = sgl + 32u * t;\n"
        "        if (d < D) {\n"
        "            nb += nbad(dka[t]) + nbad(dva[t]);\n"
        "            dk[j * HD + ho + d] = dka[t];\n"
        "            dv[j * HD + ho + d] = dva[t];\n"
        "        }\n"
        "    }\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n"
        "template [[host_name(\"gnn_gatb2_gen1\")]] kernel void gnn_gatb2_gen<1u>(GATB2_GEN_ARGS);\n"
        "template [[host_name(\"gnn_gatb2_gen2\")]] kernel void gnn_gatb2_gen<2u>(GATB2_GEN_ARGS);\n"
        "template [[host_name(\"gnn_gatb2_gen4\")]] kernel void gnn_gatb2_gen<4u>(GATB2_GEN_ARGS);\n"
        "template [[host_name(\"gnn_gatb2_gen8\")]] kernel void gnn_gatb2_gen<8u>(GATB2_GEN_ARGS);\n"
        "\n"
        "// ---- Edge softmax ----\n"
        "static inline void sm_merge(thread float &m, thread float &s, float mo, float so) {\n"
        "    const float mn = max(m, mo);\n"
        "    const float a1 = m == -INFINITY ? 0.0f : s * exp(m - mn);\n"
        "    const float a2 = mo == -INFINITY ? 0.0f : so * exp(mo - mn);\n"
        "    s = a1 + a2;\n"
        "    m = mn;\n"
        "}\n"
        "\n"
        "// Online max and Kahan-compensated sum of exp(x - m): a thread may walk tens\n"
        "// of thousands of entries of a hub row, so plain float accumulation drifts.\n"
        "static inline void sm_acc(thread float &m, thread float &s, thread float &c, float xv) {\n"
        "    float v = 1.0f;\n"
        "    if (xv > m) {\n"
        "        const float sc = exp(m - xv);\n"
        "        s *= sc;\n"
        "        c *= sc;\n"
        "        m = xv;\n"
        "    } else {\n"
        "        v = exp(xv - m);\n"
        "    }\n"
        "    const float yk = v - c;\n"
        "    const float tk = s + yk;\n"
        "    c = (tk - s) - yk;\n"
        "    s = tk;\n"
        "}\n"
        "\n"
        "// Items are the non-hub rows of the range, then the hub segments. A segment\n"
        "// stores its (max, sum) per head in part and writes nothing else.\n"
        "static inline bool sm_item(device const uint *rp, device const uint4 *segs,\n"
        "                           constant SmP &P, uint item, thread uint &row,\n"
        "                           thread uint &e0, thread uint &e1) {\n"
        "    if (item < P.nrows) {\n"
        "        row = P.row0 + item;\n"
        "        e0 = rp[row];\n"
        "        e1 = rp[row + 1u];\n"
        "        return true;\n"
        "    }\n"
        "    const uint4 sd = segs[P.seg0 + item - P.nrows];\n"
        "    row = sd.x; e0 = sd.y; e1 = sd.z;\n"
        "    return true;\n"
        "}\n"
        "\n"
        "#define SM_ARGS                                                                \\\n"
        "    device const uint *rp [[buffer(0)]], device const float *x [[buffer(1)]],  \\\n"
        "    device float *y [[buffer(2)]], device float *lse [[buffer(3)]],             \\\n"
        "    device atomic_uint *err [[buffer(4)]], constant SmP &P [[buffer(5)]],       \\\n"
        "    device const uint4 *segs [[buffer(6)]], device float2 *part [[buffer(7)]],  \\\n"
        "    uint tgp [[threadgroup_position_in_grid]],                                  \\\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],                                 \\\n"
        "    uint nsg [[simdgroups_per_threadgroup]],                                    \\\n"
        "    uint sgl [[thread_index_in_simdgroup]]\n"
        "\n"
        "// H divides 32: the 32 threads walk the row's [deg, H] block flat, so thread t\n"
        "// always sees head t % H; threads of one head merge by xor shuffles at offsets >= H.\n"
        "kernel void gnn_sm_fast(SM_ARGS) {\n"
        "    const uint gsg = tgp * nsg + sg;\n"
        "    if (gsg >= P.nrows + P.nseg) return;\n"
        "    uint row, e0, e1;\n"
        "    sm_item(rp, segs, P, gsg, row, e0, e1);\n"
        "    const bool seg = gsg >= P.nrows;\n"
        "    if (!seg && P.hub_on != 0u && e1 - e0 > P.hub_deg) return;\n"
        "    const uint H = P.H;\n"
        "    const uint base = e0 * H, n = (e1 - e0) * H;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    float m = -INFINITY, s = 0.0f, c = 0.0f;\n"
        "    for (uint idx = sgl; idx < n; idx += 32u) {\n"
        "        const float xv = x[base + idx];\n"
        "        fl |= chk1(xv);\n"
        "        sm_acc(m, s, c, xv);\n"
        "    }\n"
        "    s -= c;\n"
        "    for (uint off = 16u; off >= H && off > 0u; off >>= 1) {\n"
        "        const float mo = simd_shuffle_xor(m, (ushort)off);\n"
        "        const float so = simd_shuffle_xor(s, (ushort)off);\n"
        "        sm_merge(m, s, mo, so);\n"
        "    }\n"
        "    if (seg) {\n"
        "        if (sgl < H) part[(gsg - P.nrows) * H + sgl] = float2(m, s);\n"
        "        gnn_report(err, fl, 0u);\n"
        "        return;\n"
        "    }\n"
        "    const float inv = s > 0.0f ? 1.0f / s : 0.0f;\n"
        "    for (uint idx = sgl; idx < n; idx += 32u) {\n"
        "        const float r = exp(x[base + idx] - m) * inv;\n"
        "        nb += nbad(r);\n"
        "        y[base + idx] = r;\n"
        "    }\n"
        "    if (P.has_lse != 0u && sgl < H) lse[row * H + sgl] = n > 0u ? m + log(s) : -INFINITY;\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n"
        "kernel void gnn_sm_gen(SM_ARGS) {\n"
        "    const uint gsg = tgp * nsg + sg;\n"
        "    const uint item = gsg / P.H, hd = gsg % P.H;\n"
        "    if (item >= P.nrows + P.nseg) return;\n"
        "    uint row, e0, e1;\n"
        "    sm_item(rp, segs, P, item, row, e0, e1);\n"
        "    const bool seg = item >= P.nrows;\n"
        "    if (!seg && P.hub_on != 0u && e1 - e0 > P.hub_deg) return;\n"
        "    const uint H = P.H;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    float m = -INFINITY, s = 0.0f, c = 0.0f;\n"
        "    for (uint e = e0 + sgl; e < e1; e += 32u) {\n"
        "        const float xv = x[e * H + hd];\n"
        "        fl |= chk1(xv);\n"
        "        sm_acc(m, s, c, xv);\n"
        "    }\n"
        "    s -= c;\n"
        "    for (uint off = 16u; off > 0u; off >>= 1) {\n"
        "        const float mo = simd_shuffle_xor(m, (ushort)off);\n"
        "        const float so = simd_shuffle_xor(s, (ushort)off);\n"
        "        sm_merge(m, s, mo, so);\n"
        "    }\n"
        "    if (seg) {\n"
        "        if (sgl == 0u) part[(item - P.nrows) * H + hd] = float2(m, s);\n"
        "        gnn_report(err, fl, 0u);\n"
        "        return;\n"
        "    }\n"
        "    const float inv = s > 0.0f ? 1.0f / s : 0.0f;\n"
        "    for (uint e = e0 + sgl; e < e1; e += 32u) {\n"
        "        const float r = exp(x[e * H + hd] - m) * inv;\n"
        "        nb += nbad(r);\n"
        "        y[e * H + hd] = r;\n"
        "    }\n"
        "    if (P.has_lse != 0u && sgl == 0u) lse[row * H + hd] = e1 > e0 ? m + log(s) : -INFINITY;\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n"
        "// Hub rows: one simdgroup per (hub, head) merges the segment partials in a\n"
        "// fixed tree, then leaves (max, 1 / sum) in every segment slot it read.\n"
        "kernel void gnn_sm_hmerge(device const uint4 *hubs [[buffer(0)]],\n"
        "                          device float2 *part [[buffer(1)]],\n"
        "                          device float *lse [[buffer(2)]],\n"
        "                          constant SmP &P [[buffer(3)]],\n"
        "                          uint tgp [[threadgroup_position_in_grid]],\n"
        "                          uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                          uint nsg [[simdgroups_per_threadgroup]],\n"
        "                          uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint gsg = tgp * nsg + sg;\n"
        "    const uint hi = gsg / P.H, hd = gsg % P.H;\n"
        "    if (hi >= P.nhub) return;\n"
        "    const uint4 hb = hubs[P.hub0 + hi];\n"
        "    const uint H = P.H, s0 = hb.y - P.seg0;\n"
        "    float m = -INFINITY, s = 0.0f;\n"
        "    for (uint t = sgl; t < hb.z; t += 32u) {\n"
        "        const float2 ps = part[(s0 + t) * H + hd];\n"
        "        sm_merge(m, s, ps.x, ps.y);\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1) {\n"
        "        const float mo = simd_shuffle_xor(m, (ushort)off);\n"
        "        const float so = simd_shuffle_xor(s, (ushort)off);\n"
        "        sm_merge(m, s, mo, so);\n"
        "    }\n"
        "    const float inv = s > 0.0f ? 1.0f / s : 0.0f;\n"
        "    for (uint t = sgl; t < hb.z; t += 32u) part[(s0 + t) * H + hd] = float2(m, inv);\n"
        "    if (P.has_lse != 0u && sgl == 0u) lse[hb.x * H + hd] = m + log(s);\n"
        "}\n"
        "\n"
        "// One simdgroup per hub segment writes its [len, H] block of alpha.\n"
        "kernel void gnn_sm_hwrite(device const uint4 *segs [[buffer(0)]],\n"
        "                          device const float2 *part [[buffer(1)]],\n"
        "                          device const float *x [[buffer(2)]],\n"
        "                          device float *y [[buffer(3)]],\n"
        "                          device atomic_uint *err [[buffer(4)]],\n"
        "                          constant SmP &P [[buffer(5)]],\n"
        "                          uint tgp [[threadgroup_position_in_grid]],\n"
        "                          uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                          uint nsg [[simdgroups_per_threadgroup]],\n"
        "                          uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint si = tgp * nsg + sg;\n"
        "    if (si >= P.nseg) return;\n"
        "    const uint4 sd = segs[P.seg0 + si];\n"
        "    const uint H = P.H, base = sd.y * H, n = (sd.z - sd.y) * H;\n"
        "    uint nb = 0u;\n"
        "    for (uint idx = sgl; idx < n; idx += 32u) {\n"
        "        const float2 st = part[si * H + idx % H];\n"
        "        const float r = exp(x[base + idx] - st.x) * st.y;\n"
        "        nb += nbad(r);\n"
        "        y[base + idx] = r;\n"
        "    }\n"
        "    gnn_report(err, 0u, nb);\n"
        "}\n"
        "\n"
        "// ---- SDDMM over edge chunks ----\n"
        "static inline uint sd_row_of(device const uint *rp, uint n_dst, uint e) {\n"
        "    uint lo = 0u, hi = n_dst;\n"
        "    while (lo + 1u < hi) {\n"
        "        const uint mid = lo + (hi - lo) / 2u;\n"
        "        if (rp[mid] <= e) lo = mid; else hi = mid;\n"
        "    }\n"
        "    return lo;\n"
        "}\n"
        "\n"
        "#define SD_FAST_ARGS                                                           \\\n"
        "    device const uint *rp [[buffer(0)]], device const uint *ci [[buffer(1)]],  \\\n"
        "    device const float4 *q [[buffer(2)]], device const float4 *k [[buffer(3)]], \\\n"
        "    device float *out [[buffer(4)]], device atomic_uint *err [[buffer(5)]],     \\\n"
        "    constant SdP &P [[buffer(6)]], uint tgp [[threadgroup_position_in_grid]],   \\\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],                                 \\\n"
        "    uint nsg [[simdgroups_per_threadgroup]],                                    \\\n"
        "    uint sgl [[thread_index_in_simdgroup]]\n"
        "\n"
        "template <uint EPL>\n"
        "kernel void gnn_sd_fast(SD_FAST_ARGS) {\n"
        "    constexpr uint V = EPL / 4u;\n"
        "    const uint gsg = tgp * nsg + sg;\n"
        "    if (gsg * P.chunk >= P.ne) return;\n"
        "    const uint eb = P.e0 + gsg * P.chunk;\n"
        "    const uint ee = min(eb + P.chunk, P.e0 + P.ne);\n"
        "    const uint LPH = P.LPH;\n"
        "    const uint h = sgl / LPH;\n"
        "    const bool lead = (sgl & (LPH - 1u)) == 0u;\n"
        "    const uint hv = P.HD / 4u;\n"
        "    const uint b4 = sgl * V;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    uint row = sd_row_of(rp, P.n_dst, eb);\n"
        "    float4 qv[V];\n"
        "    for (uint t = 0u; t < V; t++) {\n"
        "        qv[t] = q[row * hv + b4 + t];\n"
        "        fl |= chk4(qv[t]);\n"
        "    }\n"
        "    for (uint e = eb; e < ee; e++) {\n"
        "        if (rp[row + 1u] <= e) {\n"
        "            do { row++; } while (rp[row + 1u] <= e);\n"
        "            for (uint t = 0u; t < V; t++) {\n"
        "                qv[t] = q[row * hv + b4 + t];\n"
        "                fl |= chk4(qv[t]);\n"
        "            }\n"
        "        }\n"
        "        const uint j = ci[e];\n"
        "        float d = 0.0f;\n"
        "        for (uint t = 0u; t < V; t++) {\n"
        "            const float4 kk = k[j * hv + b4 + t];\n"
        "            fl |= chk4(kk);\n"
        "            d += dot(qv[t], kk);\n"
        "        }\n"
        "        for (uint off = LPH >> 1; off > 0u; off >>= 1) d += simd_shuffle_xor(d, (ushort)off);\n"
        "        if (lead) {\n"
        "            const float r = d * P.scale;\n"
        "            nb += nbad(r);\n"
        "            out[e * P.H + h] = r;\n"
        "        }\n"
        "    }\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n"
        "\n"
        "template [[host_name(\"gnn_sd_fast4\")]] kernel void gnn_sd_fast<4u>(SD_FAST_ARGS);\n"
        "template [[host_name(\"gnn_sd_fast8\")]] kernel void gnn_sd_fast<8u>(SD_FAST_ARGS);\n"
        "template [[host_name(\"gnn_sd_fast16\")]] kernel void gnn_sd_fast<16u>(SD_FAST_ARGS);\n"
        "\n"
        "kernel void gnn_sd_gen(device const uint *rp [[buffer(0)]],\n"
        "                       device const uint *ci [[buffer(1)]],\n"
        "                       device const float *q [[buffer(2)]],\n"
        "                       device const float *k [[buffer(3)]],\n"
        "                       device float *out [[buffer(4)]],\n"
        "                       device atomic_uint *err [[buffer(5)]],\n"
        "                       constant SdP &P [[buffer(6)]],\n"
        "                       uint tgp [[threadgroup_position_in_grid]],\n"
        "                       uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                       uint nsg [[simdgroups_per_threadgroup]],\n"
        "                       uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint gsg = tgp * nsg + sg;\n"
        "    if (gsg * P.chunk >= P.ne) return;\n"
        "    const uint eb = P.e0 + gsg * P.chunk;\n"
        "    const uint ee = min(eb + P.chunk, P.e0 + P.ne);\n"
        "    const uint D = P.D, HD = P.HD;\n"
        "    uint fl = 0u, nb = 0u;\n"
        "    uint row = sd_row_of(rp, P.n_dst, eb);\n"
        "    for (uint e = eb; e < ee; e++) {\n"
        "        while (rp[row + 1u] <= e) row++;\n"
        "        const uint j = ci[e];\n"
        "        for (uint hd = 0u; hd < P.H; hd++) {\n"
        "            float part = 0.0f;\n"
        "            for (uint d = sgl; d < D; d += 32u) {\n"
        "                const float qv = q[row * HD + hd * D + d];\n"
        "                const float kk = k[j * HD + hd * D + d];\n"
        "                fl |= chk1(qv) | chk1(kk);\n"
        "                part += qv * kk;\n"
        "            }\n"
        "            part = simd_sum(part);\n"
        "            if (sgl == 0u) {\n"
        "                const float r = part * P.scale;\n"
        "                nb += nbad(r);\n"
        "                out[e * P.H + hd] = r;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    gnn_report(err, fl, nb);\n"
        "}\n";
}

static NSString *gnn_metal_source(void)
{
    return [NSString stringWithFormat:@"%@%@%@", gnn_metal_source_part1(),
                                      gnn_metal_source_part2(),
                                      gnn_metal_source_part3()];
}

// ---------------------------------------------------------------------------
// Per-device shader and pipeline cache
// ---------------------------------------------------------------------------

enum {
    P_ZERO, P_FIN, P_RR_V4, P_RR_S, P_RM_V4, P_RM_S, P_GEMM, P_EPI,
    P_GF_F4, P_GF_F8, P_GF_F16, P_GF_G1, P_GF_G2, P_GF_G4, P_GF_G8, P_GF_M,
    P_GDELTA, P_GB1_F4, P_GB1_F8, P_GB1_F16, P_GB1_G1, P_GB1_G2, P_GB1_G4,
    P_GB1_G8, P_GB1_M, P_GDA, P_GB2_F4, P_GB2_F8, P_GB2_F16, P_GB2_G1,
    P_GB2_G2, P_GB2_G4, P_GB2_G8, P_SM_F, P_SM_G, P_SM_HM, P_SM_HW, P_SD_F4,
    P_SD_F8, P_SD_F16, P_SD_G, P_COUNT
};

static const char *const g_gnn_pso_names[P_COUNT] = {
    "gnn_zero_u32",    "gnn_finalize",     "gnn_rowred_v4",
    "gnn_rowred_s",    "gnn_rowmerge_v4",  "gnn_rowmerge_s",
    "gnn_gemm",        "gnn_epilogue",     "gnn_gatf_fast4",
    "gnn_gatf_fast8",  "gnn_gatf_fast16",  "gnn_gatf_gen1",
    "gnn_gatf_gen2",   "gnn_gatf_gen4",    "gnn_gatf_gen8",
    "gnn_gatf_merge",  "gnn_gat_delta",    "gnn_gatb1_fast4",
    "gnn_gatb1_fast8", "gnn_gatb1_fast16", "gnn_gatb1_gen1",
    "gnn_gatb1_gen2",  "gnn_gatb1_gen4",   "gnn_gatb1_gen8",
    "gnn_gatb1_merge", "gnn_gat_da_reduce", "gnn_gatb2_fast4",
    "gnn_gatb2_fast8", "gnn_gatb2_fast16", "gnn_gatb2_gen1",
    "gnn_gatb2_gen2",  "gnn_gatb2_gen4",   "gnn_gatb2_gen8",
    "gnn_sm_fast",     "gnn_sm_gen",       "gnn_sm_hmerge",
    "gnn_sm_hwrite",   "gnn_sd_fast4",     "gnn_sd_fast8",
    "gnn_sd_fast16",   "gnn_sd_gen"};

typedef struct gnn_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> pso[P_COUNT];
    struct gnn_gpu_cache *next;
} gnn_gpu_cache;

static pthread_mutex_t g_gnn_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static gnn_gpu_cache *g_gnn_cache_head = NULL;

static void clear_gnn_cache(gnn_gpu_cache *n)
{
    n->dev = nil;
    n->lib = nil;
    n->ro_dummy = nil;
    for (int i = 0; i < P_COUNT; i++) n->pso[i] = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            const char *name, char *msg,
                                            size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    if (fn == nil) {
        if (msg != NULL && msz > 0u && msg[0] == '\0') {
            snprintf(msg, msz, "missing Metal kernel %s", name);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msz > 0u && msg[0] == '\0') {
        snprintf(msg, msz, "PSO build failed for %s: %s", name,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static gnn_gpu_cache *get_gnn_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_gnn_cache_lock);
    for (gnn_gpu_cache *c = g_gnn_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_gnn_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:gnn_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_gnn_cache_lock);
        return NULL;
    }
    gnn_gpu_cache *n = (gnn_gpu_cache *)calloc(1u, sizeof(gnn_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating gnn GPU cache");
        pthread_mutex_unlock(&g_gnn_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) memset(n->ro_dummy.contents, 0, 256u);
    int ok = n->ro_dummy != nil;
    for (int i = 0; i < P_COUNT && ok; i++) {
        n->pso[i] = make_pso(dev, lib, g_gnn_pso_names[i], msg, msz);
        ok = n->pso[i] != nil;
    }
    if (!ok) {
        clear_gnn_cache(n);
        free(n);
        pthread_mutex_unlock(&g_gnn_cache_lock);
        return NULL;
    }
    n->next = g_gnn_cache_head;
    g_gnn_cache_head = n;
    pthread_mutex_unlock(&g_gnn_cache_lock);
    return n;
}

// Threadgroup width for kernels that give each simdgroup one work item.
static uint32_t sg_tg_width(id<MTLComputePipelineState> pso)
{
    uint32_t mx = pso != nil ? (uint32_t)pso.maxTotalThreadsPerThreadgroup : 0u;
    uint32_t w = mx < GNN_SG_TG ? mx : GNN_SG_TG;
    w &= ~31u;
    return w < 32u ? 32u : w;
}

static int sg_fits(gnn_gpu_cache *c, int idx)
{
    return check_tg_fit(c->pso[idx], sg_tg_width(c->pso[idx]));
}

// ---------------------------------------------------------------------------
// Validated CSR graph
// ---------------------------------------------------------------------------

struct bm_gnn_graph {
    uint32_t n_dst, n_src, n_edges, flags;
    uint32_t max_degree, isolated, n_hubs, n_segs;
    int is_private, has_t;
    id<MTLDevice> dev;
    id<MTLBuffer> rp, ci, trp, tci, dinv, hubs, segs;
    const uint32_t *h_rp, *h_ci, *h_trp, *h_tci;
    uint32_t *own;
    uint32_t *h_hubs; // n_hubs x {row, first segment, segment count, 0}
};

__attribute__((visibility("hidden"))) int
bm_gnn_graph_host(const bm_gnn_graph *g, uint32_t *n_dst, uint32_t *n_src,
                  uint32_t *n_edges, const uint32_t **row_ptr,
                  const uint32_t **col_idx, const uint32_t **t_row_ptr,
                  const uint32_t **t_col_idx)
{
    if (g == NULL || g->is_private || g->h_rp == NULL) return 0;
    *n_dst = g->n_dst;
    *n_src = g->n_src;
    *n_edges = g->n_edges;
    *row_ptr = g->h_rp;
    *col_idx = g->h_ci;
    *t_row_ptr = g->has_t ? g->h_trp : NULL;
    *t_col_idx = g->has_t ? g->h_tci : NULL;
    return 1;
}

static void graph_release(bm_gnn_graph *g)
{
    if (g == NULL) return;
    g->dev = nil;
    g->rp = nil;
    g->ci = nil;
    g->trp = nil;
    g->tci = nil;
    g->dinv = nil;
    g->hubs = nil;
    g->segs = nil;
    free(g->own);
    free(g->h_hubs);
    free(g);
}

void bm_gnn_graph_free(bm_gnn_graph *graph)
{
    if (graph == NULL) return;
    @autoreleasepool {
        graph_release(graph);
    }
}

bm_status bm_gnn_graph_stats_get(const bm_gnn_graph *g,
                                 bm_gnn_graph_stats *out)
{
    if (g == NULL || out == NULL) return BM_ERR_ARG;
    memset(out, 0, sizeof *out);
    out->n_dst = g->n_dst;
    out->n_src = g->n_src;
    out->n_edges = g->n_edges;
    out->max_degree = g->max_degree;
    out->isolated = g->isolated;
    out->hub_rows = g->n_hubs;
    out->hub_segments = g->n_segs;
    out->has_transpose = g->has_t ? 1u : 0u;
    out->is_private = g->is_private ? 1u : 0u;
    return BM_OK;
}

static id<MTLBuffer> upload(id<MTLDevice> dev, id<MTLCommandBuffer> cb,
                            const void *src, size_t bytes, int priv)
{
    const size_t len = bytes < 16u ? 16u : bytes;
    id<MTLBuffer> sh = [dev newBufferWithLength:len
                                        options:MTLResourceStorageModeShared];
    if (sh == nil) return nil;
    memset(sh.contents, 0, len);
    if (bytes > 0u) memcpy(sh.contents, src, bytes);
    if (!priv) return sh;
    id<MTLBuffer> pb = [dev newBufferWithLength:len
                                        options:MTLResourceStorageModePrivate];
    if (pb == nil) return nil;
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    if (bl == nil) return nil;
    [bl copyFromBuffer:sh sourceOffset:0u toBuffer:pb destinationOffset:0u
                  size:len];
    [bl endEncoding];
    return pb;
}

bm_status bm_gnn_graph_create(void *device, uint32_t n_dst, uint32_t n_src,
                              uint32_t n_edges, const uint32_t *row_ptr,
                              const uint32_t *col_idx, uint32_t flags,
                              bm_gnn_graph **out, char *message,
                              size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL) {
        set_msg(message, message_size, "out is NULL");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if ((flags & ~(BM_GNN_GRAPH_TRANSPOSE | BM_GNN_GRAPH_PRIVATE)) != 0u ||
        ((flags & BM_GNN_GRAPH_PRIVATE) != 0u && device == NULL)) {
        set_msg(message, message_size, "invalid graph flags");
        return BM_ERR_ARG;
    }
    if (n_dst == 0u || n_src == 0u || n_dst > BM_GNN_MAX_NODES ||
        n_src > BM_GNN_MAX_NODES || n_edges > BM_GNN_MAX_EDGES) {
        set_msg(message, message_size, "graph dimensions out of range");
        return BM_ERR_RANGE;
    }
    if (row_ptr == NULL || (col_idx == NULL && n_edges > 0u)) {
        set_msg(message, message_size, "NULL CSR array");
        return BM_ERR_ARG;
    }
    if (row_ptr[0] != 0u || row_ptr[n_dst] != n_edges) {
        set_msg(message, message_size, "row_ptr must start at 0 and end at E");
        return BM_ERR_ARG;
    }
    uint32_t max_deg = 0u, isolated = 0u, n_hubs = 0u, n_segs = 0u;
    for (uint32_t i = 0u; i < n_dst; i++) {
        if (row_ptr[i + 1u] < row_ptr[i]) {
            set_msg(message, message_size, "row_ptr decreases");
            return BM_ERR_ARG;
        }
        const uint32_t d = row_ptr[i + 1u] - row_ptr[i];
        if (d > max_deg) max_deg = d;
        if (d == 0u) isolated++;
        if (d > BM_GNN_HUB_DEGREE) {
            n_hubs++;
            n_segs += div_up(d, BM_GNN_HUB_DEGREE);
        }
    }
    for (uint32_t e = 0u; e < n_edges; e++) {
        if (col_idx[e] >= n_src) {
            set_msg(message, message_size, "col_idx out of range");
            return BM_ERR_RANGE;
        }
    }
    const int want_t = (flags & BM_GNN_GRAPH_TRANSPOSE) != 0u;
    const int priv = (flags & BM_GNN_GRAPH_PRIVATE) != 0u;
    bm_gnn_graph *g = (bm_gnn_graph *)calloc(1u, sizeof(bm_gnn_graph));
    if (g == NULL) {
        set_msg(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    g->n_dst = n_dst;
    g->n_src = n_src;
    g->n_edges = n_edges;
    g->flags = flags;
    g->max_degree = max_deg;
    g->isolated = isolated;
    g->n_hubs = n_hubs;
    g->n_segs = n_segs;
    g->is_private = priv;
    g->has_t = want_t;

    // Host build: transpose, hub lists, and GCN degree factors.
    const size_t rp_n = (size_t)n_dst + 1u, trp_n = (size_t)n_src + 1u;
    const size_t own_n = rp_n + n_edges + (want_t ? trp_n + n_edges : 0u);
    g->own = (uint32_t *)malloc(own_n * sizeof(uint32_t) + 16u);
    g->h_hubs = (uint32_t *)malloc((size_t)n_hubs * 16u + 16u);
    uint32_t *segs4 = (uint32_t *)malloc((size_t)n_segs * 16u + 16u);
    float *dinv = (float *)malloc((size_t)n_dst * sizeof(float) + 16u);
    if (g->own == NULL || g->h_hubs == NULL || segs4 == NULL || dinv == NULL) {
        free(segs4);
        free(dinv);
        graph_release(g);
        set_msg(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    uint32_t *o_rp = g->own, *o_ci = o_rp + rp_n;
    uint32_t *o_trp = want_t ? o_ci + n_edges : NULL;
    uint32_t *o_tci = want_t ? o_trp + trp_n : NULL;
    memcpy(o_rp, row_ptr, rp_n * sizeof(uint32_t));
    if (n_edges > 0u) memcpy(o_ci, col_idx, (size_t)n_edges * sizeof(uint32_t));
    if (want_t) {
        memset(o_trp, 0, trp_n * sizeof(uint32_t));
        for (uint32_t e = 0u; e < n_edges; e++) o_trp[col_idx[e] + 1u]++;
        for (uint32_t j = 0u; j < n_src; j++) o_trp[j + 1u] += o_trp[j];
        uint32_t *fill = (uint32_t *)malloc((size_t)n_src * sizeof(uint32_t) + 16u);
        if (fill == NULL) {
            free(segs4);
            free(dinv);
            graph_release(g);
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        memcpy(fill, o_trp, (size_t)n_src * sizeof(uint32_t));
        for (uint32_t i = 0u; i < n_dst; i++) {
            for (uint32_t e = row_ptr[i]; e < row_ptr[i + 1u]; e++) {
                o_tci[fill[col_idx[e]]++] = i;
            }
        }
        free(fill);
    }
    uint32_t hi = 0u, si = 0u;
    for (uint32_t i = 0u; i < n_dst; i++) {
        const uint32_t d = row_ptr[i + 1u] - row_ptr[i];
        dinv[i] = d > 0u ? 1.0f / sqrtf((float)d) : 0.0f;
        if (d <= BM_GNN_HUB_DEGREE) continue;
        const uint32_t ns = div_up(d, BM_GNN_HUB_DEGREE);
        g->h_hubs[hi * 4u + 0u] = i;
        g->h_hubs[hi * 4u + 1u] = si;
        g->h_hubs[hi * 4u + 2u] = ns;
        g->h_hubs[hi * 4u + 3u] = 0u;
        for (uint32_t s = 0u; s < ns; s++) {
            segs4[si * 4u + 0u] = i;
            segs4[si * 4u + 1u] =
                row_ptr[i] + (uint32_t)(((uint64_t)d * s) / ns);
            segs4[si * 4u + 2u] =
                row_ptr[i] + (uint32_t)(((uint64_t)d * (s + 1u)) / ns);
            segs4[si * 4u + 3u] = 0u;
            si++;
        }
        hi++;
    }
    bm_status st = BM_OK;
    if (device == NULL) {
        g->h_rp = o_rp;
        g->h_ci = o_ci;
        g->h_trp = o_trp;
        g->h_tci = o_tci;
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
            id<MTLCommandQueue> q = priv ? [dev newCommandQueue] : nil;
            id<MTLCommandBuffer> cb = priv ? [q commandBuffer] : nil;
            if (priv && cb == nil) {
                st = BM_ERR_METAL;
            } else {
                g->dev = dev;
                g->rp = upload(dev, cb, o_rp, rp_n * 4u, priv);
                g->ci = upload(dev, cb, o_ci, (size_t)n_edges * 4u, priv);
                g->dinv = upload(dev, cb, dinv, (size_t)n_dst * 4u, priv);
                g->hubs = upload(dev, cb, g->h_hubs, (size_t)n_hubs * 16u, priv);
                g->segs = upload(dev, cb, segs4, (size_t)n_segs * 16u, priv);
                if (want_t) {
                    g->trp = upload(dev, cb, o_trp, trp_n * 4u, priv);
                    g->tci = upload(dev, cb, o_tci, (size_t)n_edges * 4u, priv);
                }
                if (g->rp == nil || g->ci == nil || g->dinv == nil ||
                    g->hubs == nil || g->segs == nil ||
                    (want_t && (g->trp == nil || g->tci == nil))) {
                    st = BM_ERR_MEMORY;
                } else if (priv) {
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_METAL;
                    }
                } else {
                    g->h_rp = (const uint32_t *)g->rp.contents;
                    g->h_ci = (const uint32_t *)g->ci.contents;
                    g->h_trp = want_t ? (const uint32_t *)g->trp.contents : NULL;
                    g->h_tci = want_t ? (const uint32_t *)g->tci.contents : NULL;
                }
            }
        }
        free(g->own);
        g->own = NULL;
    }
    free(segs4);
    free(dinv);
    if (st != BM_OK) {
        @autoreleasepool {
            graph_release(g);
        }
        set_msg(message, message_size, "failed to create graph buffers");
        return st;
    }
    *out = g;
    return BM_OK;
}

// Hub rows inside [r0, r1) and the segments they own.
static void hub_range(const bm_gnn_graph *g, uint32_t r0, uint32_t r1,
                      uint32_t *h0, uint32_t *h1, uint32_t *s0, uint32_t *s1)
{
    uint32_t lo = 0u, hi = g->n_hubs;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if (g->h_hubs[mid * 4u] < r0) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    *h0 = lo;
    hi = g->n_hubs;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if (g->h_hubs[mid * 4u] < r1) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    *h1 = lo;
    if (*h1 > *h0) {
        *s0 = g->h_hubs[*h0 * 4u + 1u];
        *s1 = g->h_hubs[(*h1 - 1u) * 4u + 1u] + g->h_hubs[(*h1 - 1u) * 4u + 2u];
    } else {
        *s0 = 0u;
        *s1 = 0u;
    }
}

static uint32_t range_edges(const bm_gnn_graph *g, uint32_t r0, uint32_t r1)
{
    if (g->h_rp != NULL) return g->h_rp[r1] - g->h_rp[r0];
    return (r0 == 0u && r1 == g->n_dst) ? g->n_edges : 0u;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent scratch pool (no completion handlers)
// ---------------------------------------------------------------------------

enum {
    SC_ERR = 0,   // uint32 error code + non-finite output count
    SC_PART = 1,  // hub-segment partials / GAT partial accumulators / dQ parts
    SC_PARTB = 2, // hub arg partials / GAT (m, s) partials / da parts
    SC_AGG = 3,   // SAGE and layer aggregation, GAT delta, layer K
    SC_T1 = 4,    // layer Q
    SC_T2 = 5,    // layer ping
    SC_T3 = 6,    // layer pong
    SC_SINK = 7,  // private writable sink for absent optional outputs
    SC_PRIV_COUNT = 8
};

enum { SC_SH_STAT = 0, SC_SH_COUNT = 1 };

@interface BmGnnScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmGnnScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmGnnScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] = nil;
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

static int ensure_sh(BmGnnScratch *sc, id<MTLDevice> dev, int slot,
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

static int sc_prepare(BmGnnScratch *sc, id<MTLDevice> dev, const size_t *need)
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need[i] > 0u && !ensure_priv(sc, dev, i, need[i])) return 0;
    }
    return 1;
}

static int sc_ready(BmGnnScratch *sc, const size_t *need)
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need[i] == 0u) continue;
        const size_t n = need[i] > 64u ? need[i] : 64u;
        if (sc->_priv[i] == nil || sc->_priv[i].length < n) return 0;
    }
    return 1;
}

@interface BmGnnScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmGnnScratch *> *_slots;
}
- (BmGnnScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmGnnScratch *)sc;
@end

@implementation BmGnnScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmGnnScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmGnnScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmGnnScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmGnnScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmGnnScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine lifecycle and the shape-keyed adaptive split
// ---------------------------------------------------------------------------

enum {
    OP_SPMM = 0,
    OP_SAGE = 1,
    OP_GATF = 2,
    OP_GATB = 3,
    OP_SM = 4,
    OP_SD = 5,
    OP_SC = 6,
    OP_COUNT = 7
};

typedef struct gnn_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double wall_split;
    double wall_gpu;
    uint32_t gpu_only;
    uint32_t pad0;
} gnn_hetero_state;

struct bm_gpu_gnn {
    bm_gnn_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    gnn_gpu_cache *cache;
    BmGnnScratch *sync_scratch;
    BmGnnScratchPool *encode_pool;
    void *host_scratch;
    size_t host_scratch_cap;
    double da64[BM_GNN_MAX_HEADS * BM_GNN_MAX_HEAD_DIM];
    float user_split_frac;
    gnn_hetero_state hetero[OP_COUNT];
    pthread_mutex_t lock;
};

static int ensure_host(bm_gpu_gnn *ctx, size_t bytes)
{
    if (bytes <= ctx->host_scratch_cap) return 1;
    void *p = realloc(ctx->host_scratch, bytes);
    if (p == NULL) return 0;
    ctx->host_scratch = p;
    ctx->host_scratch_cap = bytes;
    return 1;
}

static bm_status wait_event_spin(bm_gpu_gnn *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + GNN_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_gnn *eng,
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

static bm_status summary_err_to_status(float err_code)
{
    if (err_code == 1.0f) return BM_ERR_NONFINITE;
    if (err_code == 2.0f) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * GNN_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = GNN_HETERO_RATE_WEIGHT * cur +
                (1.0 - GNN_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > GNN_HETERO_OH_CAP_NS) ns = GNN_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

// Plain average: a minimum-biased one would favor the plan with the noisier
// call time, and the split's CPU share is the noisy one.
static void update_wall(double *slot, uint64_t ns)
{
    *slot = *slot <= 0.0 ? (double)ns : 0.25 * (double)ns + 0.75 * (*slot);
}

// The split only pays when the CPU share does not cost the GPU more memory
// bandwidth than it saves. In every window of 64 calls the first 4 run the
// split (the first of them refreshes the rates), the next 2 run the GPU
// alone, and the rest use whichever plan has the lower call time.
static int hetero_gpu_alone(const bm_gpu_gnn *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const gnn_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key || tr->calls < GNN_HETERO_CAL_CALLS) return 0;
    const uint32_t ph = tr->calls & 63u;
    if (ph < GNN_HETERO_CAL_CALLS) return 0;
    if (ph < GNN_HETERO_CAL_CALLS + 2u) return 1;
    return tr->gpu_only != 0u;
}

static void hetero_pick_plan(gnn_hetero_state *tr)
{
    if (tr->wall_split <= 0.0 || tr->wall_gpu <= 0.0) return;
    if (tr->gpu_only != 0u) {
        if (tr->wall_split < GNN_HETERO_PLAN_MARGIN * tr->wall_gpu) tr->gpu_only = 0u;
    } else if (tr->wall_gpu < GNN_HETERO_PLAN_MARGIN * tr->wall_split) {
        tr->gpu_only = 1u;
    }
}

static void hetero_record_gpu(bm_gpu_gnn *eng, int op, uint64_t key,
                              uint64_t wall_ns)
{
    gnn_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    update_wall(&tr->wall_gpu, wall_ns);
    hetero_pick_plan(tr);
    tr->calls++;
    tr->recal = (tr->calls & 63u) == 0u ? 1u : 0u;
}

static int want_hetero_cal_wait(bm_gpu_gnn *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    gnn_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < GNN_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_gnn *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    gnn_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) {
                tr->gpu_frac = GNN_HETERO_MIN_FRAC;
                return GNN_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < GNN_HETERO_MIN_FRAC) f = GNN_HETERO_MIN_FRAC;
        if (f > GNN_HETERO_MAX_FRAC) f = GNN_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= GNN_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)GNN_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_gnn *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts, uint64_t wall_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    gnn_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    if (tr->calls > 0u) {
        update_wall(&tr->wall_split, wall_ns);
        hetero_pick_plan(tr);
    }
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

// Edge-weighted row split: the first row whose cost (edges plus rows) before
// it reaches frac of the total, moved to a multiple of row_align whose
// row_ptr is a multiple of edge_align. 0 means no aligned split exists.
static uint32_t cut_cost(const uint32_t *rp, uint32_t n, double target)
{
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if ((double)rp[mid] + (double)mid < target) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static uint32_t split_rows(const uint32_t *rp, uint32_t n, double frac,
                           uint64_t row_align, uint64_t edge_align)
{
    if (row_align == 0ull) row_align = 1ull;
    if (edge_align == 0ull) edge_align = 1ull;
    if ((uint64_t)n < 2ull * row_align) return 0u;
    const uint64_t max_g = (((uint64_t)n - 1ull) / row_align) * row_align;
    const double total = (double)rp[n] + (double)n;
    uint64_t g0 = cut_cost(rp, n, frac * total);
    g0 = ((g0 + row_align / 2ull) / row_align) * row_align;
    if (g0 < row_align) g0 = row_align;
    if (g0 > max_g) g0 = max_g;
    for (uint32_t d = 0u; d <= GNN_SPLIT_SEARCH; d++) {
        const uint64_t step = (uint64_t)d * row_align;
        int any = 0;
        if (g0 + step <= max_g) {
            any = 1;
            if (rp[g0 + step] % edge_align == 0ull) return (uint32_t)(g0 + step);
        }
        if (d > 0u && g0 >= row_align + step) {
            any = 1;
            if (rp[g0 - step] % edge_align == 0ull) return (uint32_t)(g0 - step);
        }
        if (!any) break;
    }
    return 0u;
}

static uint32_t compute_aligned_gpu_count(uint32_t total, uint64_t align,
                                          double frac)
{
    if (align == 0ull) align = 1ull;
    if ((uint64_t)total < 2ull * align) return 0u;
    const uint64_t max_gpu = (((uint64_t)total - 1ull) / align) * align;
    uint64_t g = f64_to_u64_nearest((double)total * frac);
    g = ((g + align / 2ull) / align) * align;
    if (g < align) g = align;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_gnn_mode resolve_mode(bm_gpu_gnn *eng, int any_priv, uint64_t work)
{
    if (eng->mode == BM_GNN_CPU) return BM_GNN_CPU;
    if (eng->mode == BM_GNN_GPU) return BM_GNN_GPU;
    if (eng->mode == BM_GNN_HETERO) return BM_GNN_HETERO;
    // BM_GNN_AUTO: private buffers run on the GPU at every shape.
    if (any_priv) return BM_GNN_GPU;
    if (work < GNN_AUTO_GPU_MIN_WORK) return BM_GNN_CPU;
    return BM_GNN_GPU;
}

bm_status bm_gpu_gnn_create(void *device, void *queue, bm_gnn_mode mode,
                            bm_gpu_gnn **out, char *message,
                            size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_gnn_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "queue.device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create MTLCommandQueue");
            return BM_ERR_METAL;
        }
        gnn_gpu_cache *cache = get_gnn_gpu_cache(dev, message, message_size);
        if (cache == NULL) return BM_ERR_METAL;
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmGnnScratch *sync_sc = [[BmGnnScratch alloc] init];
        BmGnnScratchPool *pool = [[BmGnnScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_gnn *eng = (bm_gpu_gnn *)calloc(1u, sizeof(bm_gpu_gnn));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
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

void bm_gpu_gnn_free(bm_gpu_gnn *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        free(ctx->host_scratch);
        ctx->host_scratch = NULL;
        ctx->host_scratch_cap = 0u;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_gnn_set_split(bm_gpu_gnn *ctx, float gpu_frac)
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
// Encoding helpers. Every op checks pipeline limits and scratch sizes before
// it opens its one compute encoder; the encoder's dispatches run in order.
// ---------------------------------------------------------------------------

static int base_fits(gnn_gpu_cache *c)
{
    return check_tg_fit(c->pso[P_ZERO], 2u) && check_tg_fit(c->pso[P_FIN], 1u);
}

static void need_base(size_t *need)
{
    memset(need, 0, SC_PRIV_COUNT * sizeof(size_t));
    need[SC_ERR] = 16u;
    need[SC_PART] = 64u;
    need[SC_PARTB] = 64u;
    need[SC_SINK] = 64u;
}

static inline void need_max(size_t *need, int slot, size_t bytes)
{
    if (bytes > need[slot]) need[slot] = bytes;
}

static void enc_zero(id<MTLComputeCommandEncoder> enc, gnn_gpu_cache *c,
                     id<MTLBuffer> buf)
{
    const uint32_t count = 2u;
    [enc setComputePipelineState:c->pso[P_ZERO]];
    [enc setBuffer:buf offset:0u atIndex:0u];
    [enc setBytes:&count length:sizeof count atIndex:1u];
    [enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(count, 1u, 1u)];
}

static void enc_fin(id<MTLComputeCommandEncoder> enc, gnn_gpu_cache *c,
                    id<MTLBuffer> err, id<MTLBuffer> sum, size_t so,
                    uint32_t rows, uint32_t edges)
{
    gnn_sum_p sp = {rows, edges, 0u, 0u};
    [enc setComputePipelineState:c->pso[P_FIN]];
    [enc setBuffer:err offset:0u atIndex:0u];
    [enc setBuffer:sum offset:so atIndex:1u];
    [enc setBytes:&sp length:sizeof sp atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void enc_sg_dispatch(id<MTLComputeCommandEncoder> enc,
                            id<MTLComputePipelineState> pso, uint32_t items,
                            uint32_t ygrid)
{
    const uint32_t w = sg_tg_width(pso);
    const uint32_t tgs = div_up(items, w / 32u);
    [enc dispatchThreadgroups:MTLSizeMake(tgs, ygrid, 1u)
        threadsPerThreadgroup:MTLSizeMake(w, 1u, 1u)];
}

// ---- Row reduction (SpMM, SAGE aggregation, scatter) ----

typedef struct rr_spec {
    uint32_t r0, r1, F;
    uint32_t op, post, gather, has_w, gcn_edge, has_arg;
    uint32_t vec, y_row0, y_ld;
} rr_spec;

static void rr_from_agg(rr_spec *s, bm_gnn_agg agg)
{
    s->op = agg == BM_GNN_AGG_MAX ? 1u : 0u;
    s->post = agg == BM_GNN_AGG_MEAN ? 1u : (agg == BM_GNN_AGG_GCN_SYM ? 2u : 0u);
    s->gcn_edge = agg == BM_GNN_AGG_GCN_SYM ? 1u : 0u;
}

static gnn_row_p rr_params(const bm_gnn_graph *g, const rr_spec *s)
{
    gnn_row_p p;
    memset(&p, 0, sizeof p);
    uint32_t h0, h1, s0, s1;
    hub_range(g, s->r0, s->r1, &h0, &h1, &s0, &s1);
    const uint32_t vw = s->vec ? 4u : 1u;
    p.row0 = s->r0;
    p.nrows = s->r1 - s->r0;
    p.seg0 = s0;
    p.nseg = s1 - s0;
    p.hub0 = h0;
    p.nhub = h1 - h0;
    p.fv = s->F / vw;
    p.op = s->op;
    p.post = s->post;
    p.gather = s->gather;
    p.has_w = s->has_w;
    p.gcn_edge = s->gcn_edge;
    p.has_arg = s->has_arg;
    p.hub_on = g->n_hubs > 0u ? 1u : 0u;
    p.hub_deg = BM_GNN_HUB_DEGREE;
    p.y_row0 = s->y_row0;
    p.y_ld = s->y_ld / vw;
    p.arg_ld = p.fv;
    return p;
}

static size_t rr_part_bytes(const bm_gnn_graph *g, uint32_t r0, uint32_t r1,
                            uint32_t F)
{
    uint32_t h0, h1, s0, s1;
    hub_range(g, r0, r1, &h0, &h1, &s0, &s1);
    return (size_t)(s1 - s0) * F * 4u;
}

static void rr_geom(id<MTLComputePipelineState> pso, uint32_t fv,
                    uint32_t *tx, uint32_t *ty)
{
    uint32_t cap = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    if (cap > GNN_SG_TG) cap = GNN_SG_TG;
    if (cap == 0u) cap = 1u;
    *tx = fv < cap ? fv : cap;
    if (*tx == 0u) *tx = 1u;
    *ty = cap / *tx;
    if (*ty == 0u) *ty = 1u;
}

static int rr_fits(gnn_gpu_cache *c, uint32_t vec, uint32_t F)
{
    const uint32_t fv = vec ? F / 4u : F;
    id<MTLComputePipelineState> m = c->pso[vec ? P_RR_V4 : P_RR_S];
    id<MTLComputePipelineState> mg = c->pso[vec ? P_RM_V4 : P_RM_S];
    uint32_t tx, ty;
    if (m == nil || mg == nil) return 0;
    rr_geom(m, fv, &tx, &ty);
    if (!check_tg_fit(m, tx * ty)) return 0;
    rr_geom(mg, fv, &tx, &ty);
    return check_tg_fit(mg, tx * ty);
}

static void enc_rr(id<MTLComputeCommandEncoder> enc, gnn_gpu_cache *c,
                   const bm_gnn_graph *g, BmGnnScratch *sc, const rr_spec *s,
                   id<MTLBuffer> x, size_t xo, id<MTLBuffer> w, size_t wo,
                   id<MTLBuffer> y, size_t yo, id<MTLBuffer> arg, size_t ao)
{
    const gnn_row_p p = rr_params(g, s);
    id<MTLBuffer> err = sc->_priv[SC_ERR];
    id<MTLBuffer> sink = sc->_priv[SC_SINK];
    id<MTLBuffer> argb = arg != nil ? arg : sink;
    const size_t argo = arg != nil ? ao : 0u;
    id<MTLBuffer> partb = s->has_arg ? sc->_priv[SC_PARTB] : sink;
    uint32_t tx, ty;
    if (p.nrows + p.nseg > 0u) {
        id<MTLComputePipelineState> pso = c->pso[s->vec ? P_RR_V4 : P_RR_S];
        rr_geom(pso, p.fv, &tx, &ty);
        [enc setComputePipelineState:pso];
        [enc setBuffer:g->rp offset:0u atIndex:0u];
        [enc setBuffer:g->ci offset:0u atIndex:1u];
        [enc setBuffer:x offset:xo atIndex:2u];
        [enc setBuffer:(w != nil ? w : c->ro_dummy)
                offset:(w != nil ? wo : 0u)
               atIndex:3u];
        [enc setBuffer:g->dinv offset:0u atIndex:4u];
        [enc setBuffer:y offset:yo atIndex:5u];
        [enc setBuffer:argb offset:argo atIndex:6u];
        [enc setBuffer:g->segs offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[SC_PART] offset:0u atIndex:8u];
        [enc setBuffer:partb offset:0u atIndex:9u];
        [enc setBuffer:err offset:0u atIndex:10u];
        [enc setBytes:&p length:sizeof p atIndex:11u];
        [enc dispatchThreads:MTLSizeMake(p.fv, p.nrows + p.nseg, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];
    }
    if (p.nhub > 0u) {
        id<MTLComputePipelineState> pso = c->pso[s->vec ? P_RM_V4 : P_RM_S];
        rr_geom(pso, p.fv, &tx, &ty);
        [enc setComputePipelineState:pso];
        [enc setBuffer:g->rp offset:0u atIndex:0u];
        [enc setBuffer:g->dinv offset:0u atIndex:1u];
        [enc setBuffer:g->hubs offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SC_PART] offset:0u atIndex:3u];
        [enc setBuffer:partb offset:0u atIndex:4u];
        [enc setBuffer:y offset:yo atIndex:5u];
        [enc setBuffer:argb offset:argo atIndex:6u];
        [enc setBuffer:err offset:0u atIndex:7u];
        [enc setBytes:&p length:sizeof p atIndex:8u];
        [enc dispatchThreads:MTLSizeMake(p.fv, p.nhub, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];
    }
}

// ---- Dense transform and row epilogue ----

static void enc_gemm(id<MTLComputeCommandEncoder> enc, gnn_gpu_cache *c,
                     id<MTLBuffer> err, id<MTLBuffer> A1, size_t a1o,
                     id<MTLBuffer> W1, size_t w1o, id<MTLBuffer> A2,
                     size_t a2o, id<MTLBuffer> W2, size_t w2o,
                     id<MTLBuffer> bias, size_t bo, id<MTLBuffer> C, size_t co,
                     uint32_t M, uint32_t N, uint32_t K, uint32_t act)
{
    if (M == 0u) return;
    gnn_gemm_p gp = {M, N, K, K, K, K, N, act, bias != nil ? 1u : 0u,
                     A2 != nil ? 1u : 0u, 0u, 0u};
    [enc setComputePipelineState:c->pso[P_GEMM]];
    [enc setBuffer:A1 offset:a1o atIndex:0u];
    [enc setBuffer:W1 offset:w1o atIndex:1u];
    [enc setBuffer:(A2 != nil ? A2 : c->ro_dummy)
            offset:(A2 != nil ? a2o : 0u)
           atIndex:2u];
    [enc setBuffer:(W2 != nil ? W2 : c->ro_dummy)
            offset:(W2 != nil ? w2o : 0u)
           atIndex:3u];
    [enc setBuffer:(bias != nil ? bias : c->ro_dummy)
            offset:(bias != nil ? bo : 0u)
           atIndex:4u];
    [enc setBuffer:C offset:co atIndex:5u];
    [enc setBuffer:err offset:0u atIndex:6u];
    [enc setBytes:&gp length:sizeof gp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 32u), div_up(M, 32u), 1u)
        threadsPerThreadgroup:MTLSizeMake(GNN_GEMM_TG, 1u, 1u)];
}

static void enc_epi(id<MTLComputeCommandEncoder> enc, gnn_gpu_cache *c,
                    id<MTLBuffer> err, id<MTLBuffer> Y, size_t yo,
                    uint32_t rows, uint32_t n, id<MTLBuffer> res, size_t ro,
                    id<MTLBuffer> bias, size_t bo, id<MTLBuffer> gamma,
                    size_t go, id<MTLBuffer> beta, size_t beo, uint32_t act,
                    float eps)
{
    if (rows == 0u) return;
    gnn_epi_p ep = {rows, n, n, act, bias != nil ? 1u : 0u,
                    res != nil ? 1u : 0u, gamma != nil ? 1u : 0u, eps};
    [enc setComputePipelineState:c->pso[P_EPI]];
    [enc setBuffer:Y offset:yo atIndex:0u];
    [enc setBuffer:(res != nil ? res : c->ro_dummy)
            offset:(res != nil ? ro : 0u)
           atIndex:1u];
    [enc setBuffer:(bias != nil ? bias : c->ro_dummy)
            offset:(bias != nil ? bo : 0u)
           atIndex:2u];
    [enc setBuffer:(gamma != nil ? gamma : c->ro_dummy)
            offset:(gamma != nil ? go : 0u)
           atIndex:3u];
    [enc setBuffer:(beta != nil ? beta : c->ro_dummy)
            offset:(beta != nil ? beo : 0u)
           atIndex:4u];
    [enc setBuffer:err offset:0u atIndex:5u];
    [enc setBytes:&ep length:sizeof ep atIndex:6u];
    enc_sg_dispatch(enc, c->pso[P_EPI], rows, 1u);
}

// ---- GATv2 ----

// Float4 fast path: H divides 32, H*D in {128, 256, 512}, 16-byte offsets.
static uint32_t gat_fast_epl(uint32_t H, uint32_t D, const size_t *offs,
                             int n)
{
    if (!(H == 1u || H == 2u || H == 4u || H == 8u || H == 16u)) return 0u;
    const uint32_t HD = H * D;
    if (HD != 128u && HD != 256u && HD != 512u) return 0u;
    for (int i = 0; i < n; i++) {
        if (offs[i] % 16u != 0u) return 0u;
    }
    return HD / 32u;
}

static uint32_t gat_npl(uint32_t D)
{
    const uint32_t n = div_up(D, 32u);
    return n <= 1u ? 1u : (n <= 2u ? 2u : (n <= 4u ? 4u : 8u));
}

static int pso_variant(int base_fast, int base_gen, uint32_t epl, uint32_t npl)
{
    if (epl != 0u) return base_fast + (epl == 4u ? 0 : (epl == 8u ? 1 : 2));
    return base_gen + (npl == 1u ? 0 : (npl == 2u ? 1 : (npl == 4u ? 2 : 3)));
}

static gnn_gat_p gat_params(const bm_gnn_graph *g, uint32_t H, uint32_t D,
                            float slope, uint32_t r0, uint32_t r1)
{
    gnn_gat_p p;
    memset(&p, 0, sizeof p);
    uint32_t h0, h1, s0, s1;
    hub_range(g, r0, r1, &h0, &h1, &s0, &s1);
    p.row0 = r0;
    p.nrows = r1 - r0;
    p.seg0 = s0;
    p.nseg = s1 - s0;
    p.hub0 = h0;
    p.nhub = h1 - h0;
    p.H = H;
    p.D = D;
    p.HD = H * D;
    p.LPH = 32u / (H <= 32u ? H : 32u);
    p.hub_on = g->n_hubs > 0u ? 1u : 0u;
    p.hub_deg = BM_GNN_HUB_DEGREE;
    p.n_dst = g->n_dst;
    p.slope = slope;
    return p;
}

static void gatf_needs(const bm_gnn_graph *g, uint32_t H, uint32_t D,
                       uint32_t r0, uint32_t r1, size_t *need)
{
    uint32_t h0, h1, s0, s1;
    hub_range(g, r0, r1, &h0, &h1, &s0, &s1);
    need_max(need, SC_PART, (size_t)(s1 - s0) * H * D * 4u);
    need_max(need, SC_PARTB, (size_t)(s1 - s0) * H * 2u * 4u);
}

static void enc_gatf(id<MTLComputeCommandEncoder> enc, gnn_gpu_cache *c,
                     const bm_gnn_graph *g, BmGnnScratch *sc, uint32_t H,
                     uint32_t D, float slope, uint32_t r0, uint32_t r1,
                     uint32_t epl, id<MTLBuffer> q, size_t qo, id<MTLBuffer> k,
                     size_t ko, id<MTLBuffer> v, size_t vo, id<MTLBuffer> a,
                     size_t ao, id<MTLBuffer> out, size_t oo,
                     id<MTLBuffer> lse, size_t lo, id<MTLBuffer> alpha,
                     size_t alo)
{
    gnn_gat_p p = gat_params(g, H, D, slope, r0, r1);
    p.has_lse = lse != nil ? 1u : 0u;
    p.has_alpha = alpha != nil ? 1u : 0u;
    id<MTLBuffer> sink = sc->_priv[SC_SINK];
    id<MTLBuffer> err = sc->_priv[SC_ERR];
    const uint32_t items = p.nrows + p.nseg;
    if (items > 0u) {
        const int idx = pso_variant(P_GF_F4, P_GF_G1, epl, gat_npl(D));
        id<MTLComputePipelineState> pso = c->pso[idx];
        [enc setComputePipelineState:pso];
        [enc setBuffer:g->rp offset:0u atIndex:0u];
        [enc setBuffer:g->ci offset:0u atIndex:1u];
        [enc setBuffer:q offset:qo atIndex:2u];
        [enc setBuffer:k offset:ko atIndex:3u];
        [enc setBuffer:v offset:vo atIndex:4u];
        [enc setBuffer:a offset:ao atIndex:5u];
        [enc setBuffer:out offset:oo atIndex:6u];
        [enc setBuffer:(lse != nil ? lse : sink) offset:(lse != nil ? lo : 0u) atIndex:7u];
        [enc setBuffer:(alpha != nil ? alpha : sink)
                offset:(alpha != nil ? alo : 0u)
               atIndex:8u];
        [enc setBuffer:g->segs offset:0u atIndex:9u];
        [enc setBuffer:sc->_priv[SC_PARTB] offset:0u atIndex:10u];
        [enc setBuffer:sc->_priv[SC_PART] offset:0u atIndex:11u];
        [enc setBuffer:err offset:0u atIndex:12u];
        [enc setBytes:&p length:sizeof p atIndex:13u];
        enc_sg_dispatch(enc, pso, epl != 0u ? items : items * H, 1u);
    }
    if (p.nhub > 0u) {
        id<MTLComputePipelineState> pso = c->pso[P_GF_M];
        [enc setComputePipelineState:pso];
        [enc setBuffer:g->rp offset:0u atIndex:0u];
        [enc setBuffer:g->hubs offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SC_PARTB] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SC_PART] offset:0u atIndex:3u];
        [enc setBuffer:out offset:oo atIndex:4u];
        [enc setBuffer:(lse != nil ? lse : sink) offset:(lse != nil ? lo : 0u) atIndex:5u];
        [enc setBuffer:(alpha != nil ? alpha : sink)
                offset:(alpha != nil ? alo : 0u)
               atIndex:6u];
        [enc setBuffer:err offset:0u atIndex:7u];
        [enc setBytes:&p length:sizeof p atIndex:8u];
        enc_sg_dispatch(enc, pso, p.nhub * H, 1u);
    }
}

static int gatf_fits(gnn_gpu_cache *c, uint32_t epl, uint32_t D)
{
    return sg_fits(c, pso_variant(P_GF_F4, P_GF_G1, epl, gat_npl(D))) &&
           sg_fits(c, P_GF_M);
}

// Fixed pass-1 grid: at most GNN_BWD_TGS threadgroups stride the items.
static uint32_t gatb_tgs(gnn_gpu_cache *c, uint32_t epl, uint32_t D,
                         uint32_t items, uint32_t *ptot)
{
    const int idx = pso_variant(P_GB1_F4, P_GB1_G1, epl, gat_npl(D));
    const uint32_t nsg = sg_tg_width(c->pso[idx]) / 32u;
    uint32_t tgs = div_up(items, nsg);
    if (tgs > GNN_BWD_TGS) tgs = GNN_BWD_TGS;
    *ptot = tgs * nsg;
    return tgs;
}

static void gatb_needs(gnn_gpu_cache *c, const bm_gnn_graph *g, uint32_t H,
                       uint32_t D, uint32_t epl, uint32_t r0, uint32_t r1,
                       size_t *need)
{
    uint32_t h0, h1, s0, s1, ptot = 0u;
    hub_range(g, r0, r1, &h0, &h1, &s0, &s1);
    gatb_tgs(c, epl, D, (r1 - r0) + (s1 - s0), &ptot);
    need_max(need, SC_AGG, (size_t)g->n_dst * H * 4u);
    need_max(need, SC_PART, (size_t)(s1 - s0) * H * D * 4u);
    need_max(need, SC_PARTB, (size_t)ptot * H * D * 4u);
}

static int gatb_fits(gnn_gpu_cache *c, uint32_t epl, uint32_t D)
{
    const uint32_t npl = gat_npl(D);
    const uint32_t HDmax = BM_GNN_MAX_HEADS * BM_GNN_MAX_HEAD_DIM;
    uint32_t tx, ty;
    rr_geom(c->pso[P_GB1_M], HDmax, &tx, &ty);
    return sg_fits(c, P_GDELTA) &&
           sg_fits(c, pso_variant(P_GB1_F4, P_GB1_G1, epl, npl)) &&
           sg_fits(c, pso_variant(P_GB2_F4, P_GB2_G1, epl, npl)) &&
           check_tg_fit(c->pso[P_GB1_M], tx * ty) &&
           check_tg_fit(c->pso[P_GDA], GNN_SG_TG);
}

static void enc_gatb(id<MTLComputeCommandEncoder> enc, gnn_gpu_cache *c,
                     const bm_gnn_graph *g, BmGnnScratch *sc, uint32_t H,
                     uint32_t D, float slope, uint32_t r0, uint32_t r1,
                     uint32_t s0, uint32_t s1, uint32_t epl, id<MTLBuffer> q,
                     size_t qo, id<MTLBuffer> k, size_t ko, id<MTLBuffer> v,
                     size_t vo, id<MTLBuffer> a, size_t ao, id<MTLBuffer> out,
                     size_t oo, id<MTLBuffer> lse, size_t lo,
                     id<MTLBuffer> dout, size_t gdo, id<MTLBuffer> dq,
                     size_t dqo, id<MTLBuffer> dk, size_t dko,
                     id<MTLBuffer> dv, size_t dvo, id<MTLBuffer> da,
                     size_t dao)
{
    gnn_gat_p p = gat_params(g, H, D, slope, r0, r1);
    const uint32_t npl = gat_npl(D);
    id<MTLBuffer> err = sc->_priv[SC_ERR];
    id<MTLBuffer> delta = sc->_priv[SC_AGG];
    // delta over every destination row; pass 2 reads any of them.
    [enc setComputePipelineState:c->pso[P_GDELTA]];
    [enc setBuffer:g->rp offset:0u atIndex:0u];
    [enc setBuffer:out offset:oo atIndex:1u];
    [enc setBuffer:dout offset:gdo atIndex:2u];
    [enc setBuffer:lse offset:lo atIndex:3u];
    [enc setBuffer:delta offset:0u atIndex:4u];
    [enc setBuffer:err offset:0u atIndex:5u];
    [enc setBytes:&p length:sizeof p atIndex:6u];
    enc_sg_dispatch(enc, c->pso[P_GDELTA], g->n_dst, 1u);

    const uint32_t items = p.nrows + p.nseg;
    uint32_t ptot = 0u;
    const uint32_t tgs = items > 0u ? gatb_tgs(c, epl, D, items, &ptot) : 0u;
    p.ptot = ptot;
    if (tgs > 0u) {
        const int idx = pso_variant(P_GB1_F4, P_GB1_G1, epl, npl);
        id<MTLComputePipelineState> pso = c->pso[idx];
        [enc setComputePipelineState:pso];
        [enc setBuffer:g->rp offset:0u atIndex:0u];
        [enc setBuffer:g->ci offset:0u atIndex:1u];
        [enc setBuffer:q offset:qo atIndex:2u];
        [enc setBuffer:k offset:ko atIndex:3u];
        [enc setBuffer:v offset:vo atIndex:4u];
        [enc setBuffer:a offset:ao atIndex:5u];
        [enc setBuffer:lse offset:lo atIndex:6u];
        [enc setBuffer:delta offset:0u atIndex:7u];
        [enc setBuffer:dout offset:gdo atIndex:8u];
        [enc setBuffer:dq offset:dqo atIndex:9u];
        [enc setBuffer:g->segs offset:0u atIndex:10u];
        [enc setBuffer:sc->_priv[SC_PART] offset:0u atIndex:11u];
        [enc setBuffer:sc->_priv[SC_PARTB] offset:0u atIndex:12u];
        [enc setBuffer:err offset:0u atIndex:13u];
        [enc setBytes:&p length:sizeof p atIndex:14u];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, epl != 0u ? 1u : H, 1u)
            threadsPerThreadgroup:MTLSizeMake(sg_tg_width(pso), 1u, 1u)];
    }
    if (p.nhub > 0u) {
        uint32_t tx, ty;
        rr_geom(c->pso[P_GB1_M], p.HD, &tx, &ty);
        [enc setComputePipelineState:c->pso[P_GB1_M]];
        [enc setBuffer:g->hubs offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SC_PART] offset:0u atIndex:1u];
        [enc setBuffer:dq offset:dqo atIndex:2u];
        [enc setBuffer:err offset:0u atIndex:3u];
        [enc setBytes:&p length:sizeof p atIndex:4u];
        [enc dispatchThreads:MTLSizeMake(p.HD, p.nhub, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];
    }
    [enc setComputePipelineState:c->pso[P_GDA]];
    [enc setBuffer:sc->_priv[SC_PARTB] offset:0u atIndex:0u];
    [enc setBuffer:da offset:dao atIndex:1u];
    [enc setBuffer:err offset:0u atIndex:2u];
    [enc setBytes:&p length:sizeof p atIndex:3u];
    [enc dispatchThreads:MTLSizeMake(p.HD, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(p.HD < GNN_SG_TG ? p.HD : GNN_SG_TG,
                                          1u, 1u)];
    if (s1 > s0) {
        p.src0 = s0;
        p.nsrc = s1 - s0;
        const int idx = pso_variant(P_GB2_F4, P_GB2_G1, epl, npl);
        id<MTLComputePipelineState> pso = c->pso[idx];
        [enc setComputePipelineState:pso];
        [enc setBuffer:g->trp offset:0u atIndex:0u];
        [enc setBuffer:g->tci offset:0u atIndex:1u];
        [enc setBuffer:q offset:qo atIndex:2u];
        [enc setBuffer:k offset:ko atIndex:3u];
        [enc setBuffer:v offset:vo atIndex:4u];
        [enc setBuffer:a offset:ao atIndex:5u];
        [enc setBuffer:lse offset:lo atIndex:6u];
        [enc setBuffer:delta offset:0u atIndex:7u];
        [enc setBuffer:dout offset:gdo atIndex:8u];
        [enc setBuffer:dk offset:dko atIndex:9u];
        [enc setBuffer:dv offset:dvo atIndex:10u];
        [enc setBuffer:err offset:0u atIndex:11u];
        [enc setBytes:&p length:sizeof p atIndex:12u];
        enc_sg_dispatch(enc, pso, epl != 0u ? p.nsrc : p.nsrc * H, 1u);
    }
}

// ---- Edge softmax and SDDMM ----

static int sm_fast(uint32_t H)
{
    return H == 1u || H == 2u || H == 4u || H == 8u || H == 16u;
}

static void sm_needs(const bm_gnn_graph *g, uint32_t H, uint32_t r0,
                     uint32_t r1, size_t *need)
{
    uint32_t h0, h1, s0, s1;
    hub_range(g, r0, r1, &h0, &h1, &s0, &s1);
    need_max(need, SC_PARTB, (size_t)(s1 - s0) * H * 2u * 4u);
}

// Non-hub rows finish in pass 1; a hub row's segments leave partials there,
// gnn_sm_hmerge combines them, and gnn_sm_hwrite normalizes each segment.
static void enc_sm(id<MTLComputeCommandEncoder> enc, gnn_gpu_cache *c,
                   const bm_gnn_graph *g, BmGnnScratch *sc, uint32_t H,
                   uint32_t r0, uint32_t r1, id<MTLBuffer> x, size_t xo,
                   id<MTLBuffer> y, size_t yo, id<MTLBuffer> lse, size_t lo)
{
    if (r1 <= r0) return;
    uint32_t h0, h1, s0, s1;
    hub_range(g, r0, r1, &h0, &h1, &s0, &s1);
    gnn_sm_p p;
    memset(&p, 0, sizeof p);
    p.row0 = r0;
    p.nrows = r1 - r0;
    p.H = H;
    p.has_lse = lse != nil ? 1u : 0u;
    p.seg0 = s0;
    p.nseg = s1 - s0;
    p.hub0 = h0;
    p.nhub = h1 - h0;
    p.hub_on = g->n_hubs > 0u ? 1u : 0u;
    p.hub_deg = BM_GNN_HUB_DEGREE;
    id<MTLBuffer> lb = lse != nil ? lse : sc->_priv[SC_SINK];
    const size_t lbo = lse != nil ? lo : 0u;
    id<MTLBuffer> part = sc->_priv[SC_PARTB];
    id<MTLComputePipelineState> pso = c->pso[sm_fast(H) ? P_SM_F : P_SM_G];
    const uint32_t items = p.nrows + p.nseg;
    [enc setComputePipelineState:pso];
    [enc setBuffer:g->rp offset:0u atIndex:0u];
    [enc setBuffer:x offset:xo atIndex:1u];
    [enc setBuffer:y offset:yo atIndex:2u];
    [enc setBuffer:lb offset:lbo atIndex:3u];
    [enc setBuffer:sc->_priv[SC_ERR] offset:0u atIndex:4u];
    [enc setBytes:&p length:sizeof p atIndex:5u];
    [enc setBuffer:g->segs offset:0u atIndex:6u];
    [enc setBuffer:part offset:0u atIndex:7u];
    enc_sg_dispatch(enc, pso, sm_fast(H) ? items : items * H, 1u);
    if (p.nhub == 0u) return;
    pso = c->pso[P_SM_HM];
    [enc setComputePipelineState:pso];
    [enc setBuffer:g->hubs offset:0u atIndex:0u];
    [enc setBuffer:part offset:0u atIndex:1u];
    [enc setBuffer:lb offset:lbo atIndex:2u];
    [enc setBytes:&p length:sizeof p atIndex:3u];
    enc_sg_dispatch(enc, pso, p.nhub * H, 1u);
    pso = c->pso[P_SM_HW];
    [enc setComputePipelineState:pso];
    [enc setBuffer:g->segs offset:0u atIndex:0u];
    [enc setBuffer:part offset:0u atIndex:1u];
    [enc setBuffer:x offset:xo atIndex:2u];
    [enc setBuffer:y offset:yo atIndex:3u];
    [enc setBuffer:sc->_priv[SC_ERR] offset:0u atIndex:4u];
    [enc setBytes:&p length:sizeof p atIndex:5u];
    enc_sg_dispatch(enc, pso, p.nseg, 1u);
}

static void enc_sd(id<MTLComputeCommandEncoder> enc, gnn_gpu_cache *c,
                   const bm_gnn_graph *g, BmGnnScratch *sc, uint32_t H,
                   uint32_t D, float scale, uint32_t e0, uint32_t e1,
                   uint32_t epl, id<MTLBuffer> q, size_t qo, id<MTLBuffer> k,
                   size_t ko, id<MTLBuffer> out, size_t oo)
{
    if (e1 <= e0) return;
    gnn_sd_p p;
    memset(&p, 0, sizeof p);
    p.e0 = e0;
    p.ne = e1 - e0;
    p.H = H;
    p.D = D;
    p.HD = H * D;
    p.LPH = 32u / (H <= 32u ? H : 32u);
    p.n_dst = g->n_dst;
    p.chunk = GNN_SD_CHUNK;
    p.scale = scale;
    const int idx = epl == 0u ? P_SD_G
                              : (epl == 4u ? P_SD_F4 : (epl == 8u ? P_SD_F8 : P_SD_F16));
    id<MTLComputePipelineState> pso = c->pso[idx];
    [enc setComputePipelineState:pso];
    [enc setBuffer:g->rp offset:0u atIndex:0u];
    [enc setBuffer:g->ci offset:0u atIndex:1u];
    [enc setBuffer:q offset:qo atIndex:2u];
    [enc setBuffer:k offset:ko atIndex:3u];
    [enc setBuffer:out offset:oo atIndex:4u];
    [enc setBuffer:sc->_priv[SC_ERR] offset:0u atIndex:5u];
    [enc setBytes:&p length:sizeof p atIndex:6u];
    enc_sg_dispatch(enc, pso, div_up(p.ne, p.chunk), 1u);
}

static int sd_pso(uint32_t epl)
{
    return epl == 0u ? P_SD_G
                     : (epl == 4u ? P_SD_F4 : (epl == 8u ? P_SD_F8 : P_SD_F16));
}

// ---------------------------------------------------------------------------
// Op cores: one compute encoder each on the given command buffer, over a
// destination row range (an edge range for SDDMM).
// ---------------------------------------------------------------------------

static void spmm_needs(const bm_gnn_graph *g, uint32_t F, int has_arg,
                       uint32_t r0, uint32_t r1, size_t *need)
{
    need_base(need);
    const size_t pb = rr_part_bytes(g, r0, r1, F);
    need_max(need, SC_PART, pb);
    if (has_arg) need_max(need, SC_PARTB, pb);
}

static bm_status rr_core(bm_gpu_gnn *ctx, id<MTLCommandBuffer> cb,
                         BmGnnScratch *sc, const bm_gnn_graph *g,
                         const rr_spec *s, id<MTLBuffer> x, size_t xo,
                         id<MTLBuffer> w, size_t wo, id<MTLBuffer> y,
                         size_t yo, id<MTLBuffer> arg, size_t ao,
                         id<MTLBuffer> sum, size_t so)
{
    gnn_gpu_cache *c = ctx->cache;
    size_t need[SC_PRIV_COUNT];
    spmm_needs(g, s->F, (int)s->has_arg, s->r0, s->r1, need);
    if (!base_fits(c) || !rr_fits(c, s->vec, s->F)) return BM_ERR_UNSUPPORTED;
    if (!sc_ready(sc, need)) return BM_ERR_MEMORY;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ERR]);
    enc_rr(enc, c, g, sc, s, x, xo, w, wo, y, yo, arg, ao);
    if (sum != nil) {
        enc_fin(enc, c, sc->_priv[SC_ERR], sum, so, s->r1 - s->r0,
                range_edges(g, s->r0, s->r1));
    }
    [enc endEncoding];
    return BM_OK;
}

static rr_spec spmm_spec(const bm_gnn_spmm_params *p, int has_w, size_t xo,
                         size_t yo, uint32_t r0, uint32_t r1)
{
    rr_spec s;
    memset(&s, 0, sizeof s);
    s.r0 = r0;
    s.r1 = r1;
    s.F = p->feat;
    rr_from_agg(&s, p->agg);
    s.gather = 1u;
    s.has_w = has_w ? 1u : 0u;
    s.vec = (p->feat % 4u == 0u && xo % 16u == 0u && yo % 16u == 0u) ? 1u : 0u;
    s.y_ld = p->feat;
    return s;
}

static rr_spec scatter_spec(const bm_gnn_scatter_params *p, int has_arg,
                            size_t so_, size_t oo, size_t ao, uint32_t r0,
                            uint32_t r1)
{
    rr_spec s;
    memset(&s, 0, sizeof s);
    s.r0 = r0;
    s.r1 = r1;
    s.F = p->feat;
    s.op = p->reduce == BM_GNN_REDUCE_MAX ? 1u
                                          : (p->reduce == BM_GNN_REDUCE_MIN ? 2u : 0u);
    s.post = p->reduce == BM_GNN_REDUCE_MEAN ? 1u : 0u;
    s.gather = 0u;
    s.has_arg = has_arg ? 1u : 0u;
    s.vec = (p->feat % 4u == 0u && so_ % 16u == 0u && oo % 16u == 0u &&
             (!has_arg || ao % 16u == 0u))
                ? 1u
                : 0u;
    s.y_ld = p->feat;
    return s;
}

static void sage_needs(const bm_gnn_graph *g, const bm_gnn_sage_params *p,
                       uint32_t r0, uint32_t r1, size_t *need)
{
    need_base(need);
    need_max(need, SC_AGG, (size_t)(r1 - r0) * p->f_in * 4u);
    need_max(need, SC_PART, rr_part_bytes(g, r0, r1, p->f_in));
}

static bm_status sage_core(bm_gpu_gnn *ctx, id<MTLCommandBuffer> cb,
                           BmGnnScratch *sc, const bm_gnn_graph *g,
                           id<MTLBuffer> x, size_t xo, id<MTLBuffer> w,
                           size_t wo, id<MTLBuffer> wn, size_t wno,
                           id<MTLBuffer> ws, size_t wso, id<MTLBuffer> b,
                           size_t bo, id<MTLBuffer> y, size_t yo,
                           id<MTLBuffer> sum, size_t so,
                           const bm_gnn_sage_params *p, uint32_t r0,
                           uint32_t r1)
{
    gnn_gpu_cache *c = ctx->cache;
    size_t need[SC_PRIV_COUNT];
    sage_needs(g, p, r0, r1, need);
    rr_spec s;
    memset(&s, 0, sizeof s);
    s.r0 = r0;
    s.r1 = r1;
    s.F = p->f_in;
    rr_from_agg(&s, p->agg);
    s.gather = 1u;
    s.has_w = w != nil ? 1u : 0u;
    s.vec = (p->f_in % 4u == 0u && xo % 16u == 0u) ? 1u : 0u;
    s.y_row0 = r0;
    s.y_ld = p->f_in;
    if (!base_fits(c) || !rr_fits(c, s.vec, s.F) ||
        !check_tg_fit(c->pso[P_GEMM], GNN_GEMM_TG)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!sc_ready(sc, need)) return BM_ERR_MEMORY;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> err = sc->_priv[SC_ERR];
    enc_zero(enc, c, err);
    enc_rr(enc, c, g, sc, &s, x, xo, w, wo, sc->_priv[SC_AGG], 0u, nil, 0u);
    enc_gemm(enc, c, err, sc->_priv[SC_AGG], 0u, wn, wno, x,
             xo + (size_t)r0 * p->f_in * 4u, ws, wso, b, bo, y,
             yo + (size_t)r0 * p->f_out * 4u, r1 - r0, p->f_out, p->f_in,
             (uint32_t)p->act);
    if (sum != nil) enc_fin(enc, c, err, sum, so, r1 - r0, range_edges(g, r0, r1));
    [enc endEncoding];
    return BM_OK;
}

static bm_status gatf_core(bm_gpu_gnn *ctx, id<MTLCommandBuffer> cb,
                           BmGnnScratch *sc, const bm_gnn_graph *g,
                           id<MTLBuffer> q, size_t qo, id<MTLBuffer> k,
                           size_t ko, id<MTLBuffer> v, size_t vo,
                           id<MTLBuffer> a, size_t ao, id<MTLBuffer> out,
                           size_t oo, id<MTLBuffer> lse, size_t lo,
                           id<MTLBuffer> alpha, size_t alo, id<MTLBuffer> sum,
                           size_t so, const bm_gnn_gat_params *p, uint32_t r0,
                           uint32_t r1)
{
    gnn_gpu_cache *c = ctx->cache;
    const size_t offs[5] = {qo, ko, vo, ao, oo};
    const uint32_t epl = gat_fast_epl(p->heads, p->head_dim, offs, 5);
    size_t need[SC_PRIV_COUNT];
    need_base(need);
    gatf_needs(g, p->heads, p->head_dim, r0, r1, need);
    if (!base_fits(c) || !gatf_fits(c, epl, p->head_dim)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!sc_ready(sc, need)) return BM_ERR_MEMORY;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ERR]);
    enc_gatf(enc, c, g, sc, p->heads, p->head_dim, p->neg_slope, r0, r1, epl,
             q, qo, k, ko, v, vo, a, ao, out, oo, lse, lo, alpha, alo);
    if (sum != nil) {
        enc_fin(enc, c, sc->_priv[SC_ERR], sum, so, r1 - r0,
                range_edges(g, r0, r1));
    }
    [enc endEncoding];
    return BM_OK;
}

static uint32_t gatb_epl(const bm_gnn_gat_params *p, size_t qo, size_t ko,
                         size_t vo, size_t ao, size_t gdo, size_t dqo,
                         size_t dko, size_t dvo)
{
    const size_t offs[8] = {qo, ko, vo, ao, gdo, dqo, dko, dvo};
    return gat_fast_epl(p->heads, p->head_dim, offs, 8);
}

static bm_status gatb_core(bm_gpu_gnn *ctx, id<MTLCommandBuffer> cb,
                           BmGnnScratch *sc, const bm_gnn_graph *g,
                           id<MTLBuffer> q, size_t qo, id<MTLBuffer> k,
                           size_t ko, id<MTLBuffer> v, size_t vo,
                           id<MTLBuffer> a, size_t ao, id<MTLBuffer> out,
                           size_t oo, id<MTLBuffer> lse, size_t lo,
                           id<MTLBuffer> dout, size_t gdo, id<MTLBuffer> dq,
                           size_t dqo, id<MTLBuffer> dk, size_t dko,
                           id<MTLBuffer> dv, size_t dvo, id<MTLBuffer> da,
                           size_t dao, id<MTLBuffer> sum, size_t so,
                           const bm_gnn_gat_params *p, uint32_t r0,
                           uint32_t r1, uint32_t s0, uint32_t s1)
{
    gnn_gpu_cache *c = ctx->cache;
    const uint32_t epl = gatb_epl(p, qo, ko, vo, ao, gdo, dqo, dko, dvo);
    size_t need[SC_PRIV_COUNT];
    need_base(need);
    gatb_needs(c, g, p->heads, p->head_dim, epl, r0, r1, need);
    if (!base_fits(c) || !gatb_fits(c, epl, p->head_dim)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!sc_ready(sc, need)) return BM_ERR_MEMORY;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ERR]);
    enc_gatb(enc, c, g, sc, p->heads, p->head_dim, p->neg_slope, r0, r1, s0,
             s1, epl, q, qo, k, ko, v, vo, a, ao, out, oo, lse, lo, dout, gdo,
             dq, dqo, dk, dko, dv, dvo, da, dao);
    if (sum != nil) {
        enc_fin(enc, c, sc->_priv[SC_ERR], sum, so, r1 - r0,
                range_edges(g, r0, r1));
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status sm_core(bm_gpu_gnn *ctx, id<MTLCommandBuffer> cb,
                         BmGnnScratch *sc, const bm_gnn_graph *g,
                         id<MTLBuffer> x, size_t xo, id<MTLBuffer> y,
                         size_t yo, id<MTLBuffer> lse, size_t lo,
                         id<MTLBuffer> sum, size_t so,
                         const bm_gnn_softmax_params *p, uint32_t r0,
                         uint32_t r1)
{
    gnn_gpu_cache *c = ctx->cache;
    size_t need[SC_PRIV_COUNT];
    need_base(need);
    sm_needs(g, p->heads, r0, r1, need);
    if (!base_fits(c) || !sg_fits(c, sm_fast(p->heads) ? P_SM_F : P_SM_G) ||
        !sg_fits(c, P_SM_HM) || !sg_fits(c, P_SM_HW)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!sc_ready(sc, need)) return BM_ERR_MEMORY;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ERR]);
    enc_sm(enc, c, g, sc, p->heads, r0, r1, x, xo, y, yo, lse, lo);
    if (sum != nil) {
        enc_fin(enc, c, sc->_priv[SC_ERR], sum, so, r1 - r0,
                range_edges(g, r0, r1));
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status sd_core(bm_gpu_gnn *ctx, id<MTLCommandBuffer> cb,
                         BmGnnScratch *sc, const bm_gnn_graph *g,
                         id<MTLBuffer> q, size_t qo, id<MTLBuffer> k,
                         size_t ko, id<MTLBuffer> out, size_t oo,
                         id<MTLBuffer> sum, size_t so,
                         const bm_gnn_sddmm_params *p, uint32_t e0,
                         uint32_t e1)
{
    gnn_gpu_cache *c = ctx->cache;
    const size_t offs[2] = {qo, ko};
    const uint32_t epl = gat_fast_epl(p->heads, p->head_dim, offs, 2);
    size_t need[SC_PRIV_COUNT];
    need_base(need);
    if (!base_fits(c) || !sg_fits(c, sd_pso(epl))) return BM_ERR_UNSUPPORTED;
    if (!sc_ready(sc, need)) return BM_ERR_MEMORY;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ERR]);
    enc_sd(enc, c, g, sc, p->heads, p->head_dim, p->scale, e0, e1, epl, q, qo,
           k, ko, out, oo);
    if (sum != nil) enc_fin(enc, c, sc->_priv[SC_ERR], sum, so, g->n_dst, e1 - e0);
    [enc endEncoding];
    return BM_OK;
}

// ---- Multi-layer pipeline ----

typedef struct layer_off {
    size_t w1, w2, av, b, gamma, beta; // float offsets into the packed weights
} layer_off;

static void layer_offsets(const bm_gnn_layer_params *p, layer_off *lo)
{
    size_t o = 0u;
    for (uint32_t l = 0u; l < p->n_layers; l++) {
        const bm_gnn_layer_desc *d = &p->layer[l];
        const size_t fi = d->f_in, fo = d->f_out;
        memset(&lo[l], 0, sizeof lo[l]);
        lo[l].w1 = o;
        if (d->kind == BM_GNN_LAYER_GCN) {
            lo[l].b = o + fo * fi;
            o += fo * fi + fo;
        } else if (d->kind == BM_GNN_LAYER_SAGE) {
            lo[l].w2 = o + fo * fi;
            lo[l].b = o + 2u * fo * fi;
            o += 2u * fo * fi + fo;
        } else {
            lo[l].w2 = o + fo * fi;
            lo[l].av = o + 2u * fo * fi;
            lo[l].b = lo[l].av + fo;
            o += 2u * fo * fi + 2u * fo;
        }
        if (d->layer_norm) {
            lo[l].gamma = o;
            lo[l].beta = o + fo;
            o += 2u * fo;
        }
    }
}

static uint32_t layer_fmax(const bm_gnn_layer_params *p)
{
    uint32_t f = p->layer[0].f_in;
    for (uint32_t l = 0u; l < p->n_layers; l++) {
        if (p->layer[l].f_out > f) f = p->layer[l].f_out;
    }
    return f;
}

static void layer_needs(const bm_gnn_graph *g, const bm_gnn_layer_params *p,
                        size_t *need)
{
    need_base(need);
    const size_t N = g->n_dst, fm = layer_fmax(p);
    need_max(need, SC_AGG, N * fm * 4u);
    need_max(need, SC_T1, N * fm * 4u);
    if (p->n_layers > 1u) {
        need_max(need, SC_T2, N * fm * 4u);
        need_max(need, SC_T3, N * fm * 4u);
    }
    need_max(need, SC_PART, (size_t)g->n_segs * fm * 4u);
    need_max(need, SC_PARTB, (size_t)g->n_segs * BM_GNN_MAX_HEADS * 2u * 4u);
}

static bm_status layer_core(bm_gpu_gnn *ctx, id<MTLCommandBuffer> cb,
                            BmGnnScratch *sc, const bm_gnn_graph *g,
                            id<MTLBuffer> x, size_t xo, id<MTLBuffer> w,
                            size_t wo, id<MTLBuffer> y, size_t yo,
                            id<MTLBuffer> sum, size_t so,
                            const bm_gnn_layer_params *p)
{
    gnn_gpu_cache *c = ctx->cache;
    const uint32_t N = g->n_dst;
    layer_off lo[BM_GNN_MAX_LAYERS];
    layer_offsets(p, lo);
    size_t need[SC_PRIV_COUNT];
    layer_needs(g, p, need);
    int ok = base_fits(c) && rr_fits(c, 1u, 4u) && rr_fits(c, 0u, 1u) &&
             check_tg_fit(c->pso[P_GEMM], GNN_GEMM_TG) && sg_fits(c, P_EPI);
    for (uint32_t l = 0u; ok && l < p->n_layers; l++) {
        const bm_gnn_layer_desc *d = &p->layer[l];
        if (d->kind != BM_GNN_LAYER_GATV2) continue;
        const uint32_t D = d->f_out / d->heads;
        const size_t aoff = wo + lo[l].av * 4u;
        const size_t ooff = (l + 1u == p->n_layers) ? yo : 0u;
        const size_t offs[3] = {aoff, ooff, 0u};
        ok = gatf_fits(c, gat_fast_epl(d->heads, D, offs, 3), D);
    }
    if (!ok) return BM_ERR_UNSUPPORTED;
    if (!sc_ready(sc, need)) return BM_ERR_MEMORY;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> err = sc->_priv[SC_ERR];
    id<MTLBuffer> agg = sc->_priv[SC_AGG];
    id<MTLBuffer> qbuf = sc->_priv[SC_T1];
    enc_zero(enc, c, err);
    id<MTLBuffer> cur = x;
    size_t co = xo;
    for (uint32_t l = 0u; l < p->n_layers; l++) {
        const bm_gnn_layer_desc *d = &p->layer[l];
        const uint32_t fi = d->f_in, fo = d->f_out;
        const int last = (l + 1u == p->n_layers);
        id<MTLBuffer> dst = last ? y : sc->_priv[(l & 1u) ? SC_T3 : SC_T2];
        const size_t dso = last ? yo : 0u;
        const int post = d->residual || d->layer_norm;
        id<MTLBuffer> res = d->residual ? cur : nil;
        id<MTLBuffer> gam = d->layer_norm ? w : nil;
        id<MTLBuffer> bet = d->layer_norm ? w : nil;
        const size_t go = wo + lo[l].gamma * 4u, beo = wo + lo[l].beta * 4u;
        if (d->kind == BM_GNN_LAYER_GCN || d->kind == BM_GNN_LAYER_SAGE) {
            rr_spec s;
            memset(&s, 0, sizeof s);
            s.r0 = 0u;
            s.r1 = N;
            s.F = fi;
            rr_from_agg(&s, d->kind == BM_GNN_LAYER_GCN ? BM_GNN_AGG_GCN_SYM : d->agg);
            s.gather = 1u;
            s.vec = (fi % 4u == 0u && co % 16u == 0u) ? 1u : 0u;
            s.y_ld = fi;
            enc_rr(enc, c, g, sc, &s, cur, co, nil, 0u, agg, 0u, nil, 0u);
            const int sage = d->kind == BM_GNN_LAYER_SAGE;
            enc_gemm(enc, c, err, agg, 0u, w, wo + lo[l].w1 * 4u,
                     sage ? cur : nil, co, sage ? w : nil, wo + lo[l].w2 * 4u,
                     w, wo + lo[l].b * 4u, dst, dso, N, fo, fi,
                     post ? 0u : (uint32_t)d->act);
            if (post) {
                enc_epi(enc, c, err, dst, dso, N, fo, res, co, nil, 0u, gam, go,
                        bet, beo, (uint32_t)d->act, p->ln_eps);
            }
        } else {
            const uint32_t D = fo / d->heads;
            enc_gemm(enc, c, err, cur, co, w, wo + lo[l].w1 * 4u, nil, 0u, nil,
                     0u, nil, 0u, agg, 0u, N, fo, fi, 0u);
            enc_gemm(enc, c, err, cur, co, w, wo + lo[l].w2 * 4u, nil, 0u, nil,
                     0u, nil, 0u, qbuf, 0u, N, fo, fi, 0u);
            const size_t aoff = wo + lo[l].av * 4u;
            const size_t offs[3] = {aoff, dso, 0u};
            const uint32_t epl = gat_fast_epl(d->heads, D, offs, 3);
            enc_gatf(enc, c, g, sc, d->heads, D, d->neg_slope, 0u, N, epl, qbuf,
                     0u, agg, 0u, agg, 0u, w, aoff, dst, dso, nil, 0u, nil, 0u);
            enc_epi(enc, c, err, dst, dso, N, fo, res, co, w, wo + lo[l].b * 4u,
                    gam, go, bet, beo, (uint32_t)d->act, p->ln_eps);
        }
        cur = dst;
        co = dso;
    }
    if (sum != nil) enc_fin(enc, c, err, sum, so, N, g->n_edges);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Argument validation shared by the synchronous and encode entry points
// ---------------------------------------------------------------------------

static bm_status check_overlaps(id<MTLBuffer> const *outs, const size_t *oo,
                                const size_t *ol, int n_out,
                                id<MTLBuffer> const *ins, const size_t *io,
                                const size_t *il, int n_in)
{
    for (int i = 0; i < n_out; i++) {
        for (int j = i + 1; j < n_out; j++) {
            if (bufs_overlap(outs[i], oo[i], ol[i], outs[j], oo[j], ol[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < n_in; k++) {
            if (bufs_overlap(outs[i], oo[i], ol[i], ins[k], io[k], il[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

static inline int opt_range(id<MTLBuffer> b, size_t off, size_t need)
{
    return b == nil || check_range(b, off, need, 4u);
}

static bm_status graph_on_ctx(bm_gpu_gnn *ctx, const bm_gnn_graph *g)
{
    return (g->dev != nil && g->dev == ctx->dev) ? BM_OK : BM_ERR_ARG;
}

#define SUMB ((size_t)BM_GNN_SUMMARY_FLOATS * sizeof(float))

static bm_status spmm_validate(const bm_gnn_graph *g, id<MTLBuffer> x,
                               size_t xo, id<MTLBuffer> w, size_t wo,
                               id<MTLBuffer> y, size_t yo, id<MTLBuffer> sum,
                               size_t so, const bm_gnn_spmm_params *p)
{
    if (p->agg == BM_GNN_AGG_GCN_SYM && g->n_src != g->n_dst) return BM_ERR_ARG;
    size_t xb, yb;
    const size_t wb = (size_t)g->n_edges * 4u;
    if (mul_ov_sz((size_t)g->n_src * p->feat, 4u, &xb) ||
        mul_ov_sz((size_t)g->n_dst * p->feat, 4u, &yb) || !elems_fit(xb) ||
        !elems_fit(yb)) {
        return BM_ERR_RANGE;
    }
    if (!check_range(x, xo, xb, 4u) || !check_range(y, yo, yb, 4u) ||
        !opt_range(w, wo, wb) || !opt_range(sum, so, SUMB)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> outs[2] = {y, sum};
    size_t oo[2] = {yo, so}, ol[2] = {yb, sum != nil ? SUMB : 0u};
    id<MTLBuffer> ins[2] = {x, w};
    size_t io[2] = {xo, wo}, il[2] = {xb, w != nil ? wb : 0u};
    return check_overlaps(outs, oo, ol, 2, ins, io, il, 2);
}

static bm_status scatter_validate(const bm_gnn_graph *g, id<MTLBuffer> src,
                                  size_t sro, id<MTLBuffer> out, size_t oo_,
                                  id<MTLBuffer> arg, size_t ao,
                                  id<MTLBuffer> sum, size_t so,
                                  const bm_gnn_scatter_params *p)
{
    if (arg != nil && (p->reduce == BM_GNN_REDUCE_SUM ||
                       p->reduce == BM_GNN_REDUCE_MEAN)) {
        return BM_ERR_ARG;
    }
    size_t sb, ob;
    if (mul_ov_sz((size_t)g->n_edges * p->feat, 4u, &sb) ||
        mul_ov_sz((size_t)g->n_dst * p->feat, 4u, &ob) || !elems_fit(sb) ||
        !elems_fit(ob)) {
        return BM_ERR_RANGE;
    }
    if (!check_range(src, sro, sb, 4u) || !check_range(out, oo_, ob, 4u) ||
        !opt_range(arg, ao, ob) || !opt_range(sum, so, SUMB)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> outs[3] = {out, arg, sum};
    size_t oo[3] = {oo_, ao, so};
    size_t ol[3] = {ob, arg != nil ? ob : 0u, sum != nil ? SUMB : 0u};
    id<MTLBuffer> ins[1] = {src};
    size_t io[1] = {sro}, il[1] = {sb};
    return check_overlaps(outs, oo, ol, 3, ins, io, il, 1);
}

static bm_status sage_validate(const bm_gnn_graph *g, id<MTLBuffer> x,
                               size_t xo, id<MTLBuffer> w, size_t wo,
                               id<MTLBuffer> wn, size_t wno, id<MTLBuffer> ws,
                               size_t wso, id<MTLBuffer> b, size_t bo,
                               id<MTLBuffer> y, size_t yo, id<MTLBuffer> sum,
                               size_t so, const bm_gnn_sage_params *p)
{
    if (g->n_dst > g->n_src) return BM_ERR_ARG;
    if (p->agg == BM_GNN_AGG_GCN_SYM && g->n_src != g->n_dst) return BM_ERR_ARG;
    size_t xb, yb;
    const size_t wb = (size_t)p->f_out * p->f_in * 4u;
    const size_t bb = (size_t)p->f_out * 4u, eb = (size_t)g->n_edges * 4u;
    if (mul_ov_sz((size_t)g->n_src * p->f_in, 4u, &xb) ||
        mul_ov_sz((size_t)g->n_dst * p->f_out, 4u, &yb) || !elems_fit(xb) ||
        !elems_fit(yb)) {
        return BM_ERR_RANGE;
    }
    if (!check_range(x, xo, xb, 4u) || !check_range(wn, wno, wb, 4u) ||
        !check_range(ws, wso, wb, 4u) || !check_range(y, yo, yb, 4u) ||
        !opt_range(w, wo, eb) || !opt_range(b, bo, bb) ||
        !opt_range(sum, so, SUMB)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> outs[2] = {y, sum};
    size_t oo[2] = {yo, so}, ol[2] = {yb, sum != nil ? SUMB : 0u};
    id<MTLBuffer> ins[5] = {x, w, wn, ws, b};
    size_t io[5] = {xo, wo, wno, wso, bo};
    size_t il[5] = {xb, w != nil ? eb : 0u, wb, wb, b != nil ? bb : 0u};
    return check_overlaps(outs, oo, ol, 2, ins, io, il, 5);
}

static bm_status gat_sizes(const bm_gnn_graph *g, const bm_gnn_gat_params *p,
                           size_t *qb, size_t *kb, size_t *lb, size_t *alb)
{
    const size_t HD = (size_t)p->heads * p->head_dim;
    if (mul_ov_sz((size_t)g->n_dst * HD, 4u, qb) ||
        mul_ov_sz((size_t)g->n_src * HD, 4u, kb) ||
        mul_ov_sz((size_t)g->n_dst * p->heads, 4u, lb) ||
        mul_ov_sz((size_t)g->n_edges * p->heads, 4u, alb) || !elems_fit(*qb) ||
        !elems_fit(*kb) || !elems_fit(*alb)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status gatf_validate(const bm_gnn_graph *g, id<MTLBuffer> q,
                               size_t qo, id<MTLBuffer> k, size_t ko,
                               id<MTLBuffer> v, size_t vo, id<MTLBuffer> a,
                               size_t ao, id<MTLBuffer> out, size_t oo_,
                               id<MTLBuffer> lse, size_t lo,
                               id<MTLBuffer> alpha, size_t alo,
                               id<MTLBuffer> sum, size_t so,
                               const bm_gnn_gat_params *p)
{
    size_t qb, kb, lb, alb;
    if (gat_sizes(g, p, &qb, &kb, &lb, &alb) != BM_OK) return BM_ERR_RANGE;
    const size_t ab = (size_t)p->heads * p->head_dim * 4u;
    if (!check_range(q, qo, qb, 4u) || !check_range(k, ko, kb, 4u) ||
        !check_range(v, vo, kb, 4u) || !check_range(a, ao, ab, 4u) ||
        !check_range(out, oo_, qb, 4u) || !opt_range(lse, lo, lb) ||
        !opt_range(alpha, alo, alb) || !opt_range(sum, so, SUMB)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> outs[4] = {out, lse, alpha, sum};
    size_t oo[4] = {oo_, lo, alo, so};
    size_t ol[4] = {qb, lse != nil ? lb : 0u, alpha != nil ? alb : 0u,
                    sum != nil ? SUMB : 0u};
    id<MTLBuffer> ins[4] = {q, k, v, a};
    size_t io[4] = {qo, ko, vo, ao}, il[4] = {qb, kb, kb, ab};
    return check_overlaps(outs, oo, ol, 4, ins, io, il, 4);
}

static bm_status gatb_validate(
    const bm_gnn_graph *g, id<MTLBuffer> q, size_t qo, id<MTLBuffer> k,
    size_t ko, id<MTLBuffer> v, size_t vo, id<MTLBuffer> a, size_t ao,
    id<MTLBuffer> out, size_t oo_, id<MTLBuffer> lse, size_t lo,
    id<MTLBuffer> dout, size_t gdo, id<MTLBuffer> dq, size_t dqo,
    id<MTLBuffer> dk, size_t dko, id<MTLBuffer> dv, size_t dvo,
    id<MTLBuffer> da, size_t dao, id<MTLBuffer> sum, size_t so,
    const bm_gnn_gat_params *p)
{
    if (!g->has_t) return BM_ERR_ARG;
    size_t qb, kb, lb, alb;
    if (gat_sizes(g, p, &qb, &kb, &lb, &alb) != BM_OK) return BM_ERR_RANGE;
    const size_t ab = (size_t)p->heads * p->head_dim * 4u;
    if (!check_range(q, qo, qb, 4u) || !check_range(k, ko, kb, 4u) ||
        !check_range(v, vo, kb, 4u) || !check_range(a, ao, ab, 4u) ||
        !check_range(out, oo_, qb, 4u) || !check_range(lse, lo, lb, 4u) ||
        !check_range(dout, gdo, qb, 4u) || !check_range(dq, dqo, qb, 4u) ||
        !check_range(dk, dko, kb, 4u) || !check_range(dv, dvo, kb, 4u) ||
        !check_range(da, dao, ab, 4u) || !opt_range(sum, so, SUMB)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> outs[5] = {dq, dk, dv, da, sum};
    size_t oo[5] = {dqo, dko, dvo, dao, so};
    size_t ol[5] = {qb, kb, kb, ab, sum != nil ? SUMB : 0u};
    id<MTLBuffer> ins[7] = {q, k, v, a, out, lse, dout};
    size_t io[7] = {qo, ko, vo, ao, oo_, lo, gdo};
    size_t il[7] = {qb, kb, kb, ab, qb, lb, qb};
    return check_overlaps(outs, oo, ol, 5, ins, io, il, 7);
}

static bm_status sm_validate(const bm_gnn_graph *g, id<MTLBuffer> x,
                             size_t xo, id<MTLBuffer> y, size_t yo,
                             id<MTLBuffer> lse, size_t lo, id<MTLBuffer> sum,
                             size_t so, const bm_gnn_softmax_params *p)
{
    size_t xb, lb;
    if (mul_ov_sz((size_t)g->n_edges * p->heads, 4u, &xb) ||
        mul_ov_sz((size_t)g->n_dst * p->heads, 4u, &lb) || !elems_fit(xb)) {
        return BM_ERR_RANGE;
    }
    if (!check_range(x, xo, xb, 4u) || !check_range(y, yo, xb, 4u) ||
        !opt_range(lse, lo, lb) || !opt_range(sum, so, SUMB)) {
        return BM_ERR_ARG;
    }
    const int in_place = (x == y && xo == yo);
    id<MTLBuffer> outs[3] = {y, lse, sum};
    size_t oo[3] = {yo, lo, so};
    size_t ol[3] = {in_place ? 0u : xb, lse != nil ? lb : 0u,
                    sum != nil ? SUMB : 0u};
    id<MTLBuffer> ins[1] = {x};
    size_t io[1] = {xo}, il[1] = {xb};
    bm_status st = check_overlaps(outs, oo, ol, 3, ins, io, il, 1);
    if (st == BM_OK && in_place) {
        if (bufs_overlap(lse, lo, ol[1], x, xo, xb) ||
            bufs_overlap(sum, so, ol[2], x, xo, xb)) {
            return BM_ERR_ARG;
        }
    }
    return st;
}

static bm_status sd_validate(const bm_gnn_graph *g, id<MTLBuffer> q,
                             size_t qo, id<MTLBuffer> k, size_t ko,
                             id<MTLBuffer> out, size_t oo_, id<MTLBuffer> sum,
                             size_t so, const bm_gnn_sddmm_params *p)
{
    const size_t HD = (size_t)p->heads * p->head_dim;
    size_t qb, kb, ob;
    if (mul_ov_sz((size_t)g->n_dst * HD, 4u, &qb) ||
        mul_ov_sz((size_t)g->n_src * HD, 4u, &kb) ||
        mul_ov_sz((size_t)g->n_edges * p->heads, 4u, &ob) || !elems_fit(qb) ||
        !elems_fit(kb) || !elems_fit(ob)) {
        return BM_ERR_RANGE;
    }
    if (!check_range(q, qo, qb, 4u) || !check_range(k, ko, kb, 4u) ||
        !check_range(out, oo_, ob, 4u) || !opt_range(sum, so, SUMB)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> outs[2] = {out, sum};
    size_t oo[2] = {oo_, so}, ol[2] = {ob, sum != nil ? SUMB : 0u};
    id<MTLBuffer> ins[2] = {q, k};
    size_t io[2] = {qo, ko}, il[2] = {qb, kb};
    return check_overlaps(outs, oo, ol, 2, ins, io, il, 2);
}

static bm_status layer_validate(const bm_gnn_graph *g, id<MTLBuffer> x,
                                size_t xo, id<MTLBuffer> w, size_t wo,
                                id<MTLBuffer> y, size_t yo, id<MTLBuffer> sum,
                                size_t so, const bm_gnn_layer_params *p)
{
    if (g->n_dst != g->n_src) return BM_ERR_ARG;
    const size_t N = g->n_dst;
    size_t xb, yb, ab, wb;
    if (mul_ov_sz(N * p->layer[0].f_in, 4u, &xb) ||
        mul_ov_sz(N * p->layer[p->n_layers - 1u].f_out, 4u, &yb) ||
        mul_ov_sz(N * layer_fmax(p), 4u, &ab) ||
        mul_ov_sz(bm_gnn_layer_weight_count(p), 4u, &wb) || !elems_fit(ab)) {
        return BM_ERR_RANGE;
    }
    if (!check_range(x, xo, xb, 4u) || !check_range(w, wo, wb, 4u) ||
        !check_range(y, yo, yb, 4u) || !opt_range(sum, so, SUMB)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> outs[2] = {y, sum};
    size_t oo[2] = {yo, so}, ol[2] = {yb, sum != nil ? SUMB : 0u};
    id<MTLBuffer> ins[2] = {x, w};
    size_t io[2] = {xo, wo}, il[2] = {xb, wb};
    return check_overlaps(outs, oo, ol, 2, ins, io, il, 2);
}

// ---------------------------------------------------------------------------
// Synchronous driver: one command buffer for the GPU share, the CPU share on
// the calling thread meanwhile, then one merged status.
// ---------------------------------------------------------------------------

typedef uint32_t (^gnn_split_fn)(double frac);
typedef double (^gnn_cost_fn)(uint32_t a, uint32_t b);
typedef bm_status (^gnn_need_fn)(uint32_t split, size_t *need);
typedef bm_status (^gnn_enc_fn)(id<MTLCommandBuffer> cb, BmGnnScratch *sc,
                                uint32_t split);
typedef bm_status (^gnn_cpu_fn)(uint32_t split);
typedef bm_status (^gnn_post_fn)(uint32_t split);

typedef struct gnn_run {
    int op;
    uint64_t key;
    uint32_t total;
    double init_frac;
    bm_gnn_mode eff;
    int timing;
} gnn_run;

// split_fn returns the GPU end: 0 runs the CPU alone, total the GPU alone.
static bm_status gnn_drive(bm_gpu_gnn *ctx, const gnn_run *r,
                           NS_NOESCAPE gnn_split_fn split_fn,
                           NS_NOESCAPE gnn_cost_fn cost,
                           NS_NOESCAPE gnn_need_fn need_fn,
                           NS_NOESCAPE gnn_enc_fn enc_fn,
                           NS_NOESCAPE gnn_cpu_fn cpu_fn,
                           NS_NOESCAPE gnn_post_fn post_fn,
                           uint32_t *split_out, double *gpu_ns_out)
{
    *split_out = r->total;
    *gpu_ns_out = 0.0;
    // Nothing to compute (SDDMM with no edges): no output byte exists, and
    // the CPU share must not run for a private graph.
    if (r->total == 0u) return BM_OK;
    pthread_mutex_lock(&ctx->lock);
    BmGnnScratch *sc = ctx->sync_scratch;
    if (!ensure_sh(sc, ctx->dev, SC_SH_STAT, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    uint32_t split = r->total;
    int cal_wait = 0, gpu_alone = 0;
    if (r->eff == BM_GNN_HETERO) {
        cal_wait = want_hetero_cal_wait(ctx, r->op, r->key);
        const double frac = hetero_choose_frac(ctx, r->op, r->key,
                                               cost(0u, r->total), r->init_frac);
        if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
            split = 0u;
        } else if (hetero_gpu_alone(ctx, r->op, r->key)) {
            split = r->total;
            gpu_alone = 1;
        } else {
            split = split_fn(frac);
            if (split == 0u) split = r->total;
        }
    }
    if (split == 0u) {
        if (r->eff == BM_GNN_HETERO && ctx->user_split_frac == 0.0f) {
            gnn_hetero_state *tr = &ctx->hetero[r->op];
            if (tr->key == r->key) {
                tr->calls++;
                tr->recal =
                    (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
            }
        }
        *split_out = 0u;
        pthread_mutex_unlock(&ctx->lock);
        return cpu_fn(0u);
    }
    size_t need[SC_PRIV_COUNT];
    bm_status st = need_fn(split, need);
    if (st == BM_OK && !sc_prepare(sc, ctx->dev, need)) st = BM_ERR_MEMORY;
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = enc_fn(cb, sc, split);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    const float *stat = (const float *)sc->_sh[SC_SH_STAT].contents;
    if (split < r->total) {
        const int need_wait = (cal_wait || r->timing);
        uint64_t sig = 0ull;
        if (!need_wait) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t t_wall0 = bm_cpu_now_ns();
        [cb commit];
        const uint64_t t_c0 = bm_cpu_now_ns();
        bm_status cst = cpu_fn(split);
        const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
        double gpu_ns = 0.0;
        bm_status gst = BM_OK;
        if (need_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else if (cb.GPUEndTime > cb.GPUStartTime &&
                       cb.GPUStartTime > 0.0) {
                gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
            }
        } else {
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_GPU;
            }
        }
        const uint64_t wall = bm_cpu_now_ns() - t_wall0;
        if (gst == BM_OK) gst = summary_err_to_status(stat[3]);
        if (gst == BM_OK && cst == BM_OK && post_fn != nil) cst = post_fn(split);
        const bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            const int used_wait_ts = (sig == 0ull);
            const uint64_t lns =
                (used_wait_ts && gpu_ns > 0.0)
                    ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns, cpu_ns)
                    : 0ull;
            hetero_record(ctx, r->op, r->key, cost(0u, split),
                          cost(split, r->total), (uint64_t)gpu_ns, cpu_ns, lns,
                          used_wait_ts, wall);
        }
        *split_out = split;
        *gpu_ns_out = gpu_ns;
        pthread_mutex_unlock(&ctx->lock);
        return fst;
    }
    double gpu_ns = 0.0;
    const uint64_t t_g0 = bm_cpu_now_ns();
    st = commit_and_wait_locked(ctx, cb, r->timing ? &gpu_ns : NULL);
    if (st == BM_OK) st = summary_err_to_status(stat[3]);
    if (st == BM_OK && gpu_alone) {
        hetero_record_gpu(ctx, r->op, r->key, bm_cpu_now_ns() - t_g0);
    }
    *gpu_ns_out = gpu_ns;
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

static void info_cpu(bm_gnn_info *info, const bm_gnn_graph *g)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->cpu_rows = g->n_dst;
    info->cpu_edges = g->n_edges;
}

static void info_rows(bm_gnn_info *info, const bm_gnn_graph *g,
                      uint32_t split, double gpu_ns)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    if (split == 0u) {
        info_cpu(info, g);
        return;
    }
    uint32_t h0, h1, s0, s1;
    hub_range(g, 0u, split, &h0, &h1, &s0, &s1);
    info->gpu_rows = split;
    info->cpu_rows = g->n_dst - split;
    info->gpu_edges = range_edges(g, 0u, split);
    info->cpu_edges = (uint64_t)g->n_edges - info->gpu_edges;
    info->hub_rows = h1 - h0;
    info->hub_segments = s1 - s0;
    info->gpu_ns = gpu_ns;
}

static inline double row_cost(const bm_gnn_graph *g, uint32_t a, uint32_t b)
{
    return (double)(g->h_rp[b] - g->h_rp[a]) + (double)(b - a);
}

static inline const float *fptr(id<MTLBuffer> b)
{
    return b != nil ? (const float *)b.contents : NULL;
}

static inline float *fptr_w(id<MTLBuffer> b)
{
    return b != nil ? (float *)b.contents : NULL;
}

static int any_private(id<MTLBuffer> const *bufs, int n)
{
    for (int i = 0; i < n; i++) {
        if (is_private_buf(bufs[i])) return 1;
    }
    return 0;
}

// Mode gate shared by every synchronous call: private data never reaches
// the CPU, and a GPU share needs the graph on ctx's device.
static bm_status pick_mode(bm_gpu_gnn *ctx, const bm_gnn_graph *g,
                           id<MTLBuffer> const *bufs, int n, uint64_t work,
                           bm_gnn_mode *eff)
{
    const int priv = g->is_private || any_private(bufs, n);
    if ((ctx->mode == BM_GNN_CPU || ctx->mode == BM_GNN_HETERO) && priv) {
        return BM_ERR_ARG;
    }
    *eff = resolve_mode(ctx, priv, work);
    if (*eff != BM_GNN_CPU && graph_on_ctx(ctx, g) != BM_OK) return BM_ERR_ARG;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Synchronous API
// ---------------------------------------------------------------------------

bm_status bm_gpu_gnn_spmm_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *g,
                              void *x_ptr, void *w_ptr, void *y_ptr,
                              const bm_gnn_spmm_params *p, bm_gnn_info *info)
{
    if (ctx == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_spmm_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_ptr;
        st = spmm_validate(g, x, 0u, w, 0u, y, 0u, nil, 0u, p);
        if (st != BM_OK) return st;
        id<MTLBuffer> bufs[3] = {x, w, y};
        bm_gnn_mode eff;
        const uint64_t ework = ((uint64_t)g->n_edges + g->n_dst) * p->feat;
        const uint64_t hwork = (uint64_t)g->max_degree * p->feat;
        const int gpu_pays =
            ework >= GNN_AUTO_SPMM_MIN_WORK ||
            hwork >= GNN_AUTO_SPMM_HUB_WORK ||
            (ework >= GNN_AUTO_SPMM_SKEW_WORK &&
             g->max_degree >= GNN_AUTO_SPMM_SKEW_DEG) ||
            (g->n_dst >= GNN_AUTO_SPMM_MIN_ROWS &&
             ework >= GNN_AUTO_SPMM_ROW_MIN_WORK) ||
            (p->feat <= GNN_AUTO_SPMM_NARROW_FEAT &&
             g->n_dst >= GNN_AUTO_SPMM_NARROW_ROWS &&
             g->max_degree <= GNN_AUTO_SPMM_NARROW_DEG);
        st = pick_mode(ctx, g, bufs, 3,
                       gpu_pays ? GNN_AUTO_GPU_MIN_WORK : 0ull, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_GNN_CPU) {
            st = bm_cpu_gnn_spmm_f32(g, fptr(x), fptr(w), fptr_w(y), p);
            if (st == BM_OK) info_cpu(info, g);
            return st;
        }
        const uint32_t n = g->n_dst;
        const uint64_t align = cacheline_step_u64((uint64_t)p->feat * 4u);
        gnn_run r = {OP_SPMM,
                     shape_key_gnn(n, g->n_edges, p->feat, (uint32_t)p->agg),
                     n, 0.7, eff, info != NULL};
        uint32_t split = n;
        double gpu_ns = 0.0;
        st = gnn_drive(
            ctx, &r,
            ^uint32_t(double f) { return split_rows(g->h_rp, n, f, align, 1u); },
            ^double(uint32_t a, uint32_t b) { return row_cost(g, a, b); },
            ^bm_status(uint32_t sp, size_t *need) {
                spmm_needs(g, p->feat, 0, 0u, sp, need);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmGnnScratch *sc, uint32_t sp) {
                rr_spec s = spmm_spec(p, w != nil, 0u, 0u, 0u, sp);
                return rr_core(ctx, cb, sc, g, &s, x, 0u, w, 0u, y, 0u, nil, 0u,
                               sc->_sh[SC_SH_STAT], 0u);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_gnn_spmm_rows(g, fptr(x), fptr(w), fptr_w(y), p,
                                            sp, n);
            },
            nil, &split, &gpu_ns);
        if (st == BM_OK) info_rows(info, g, split, gpu_ns);
        return st;
    }
}

bm_status bm_gpu_gnn_scatter_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *g,
                                 void *src_ptr, void *out_ptr, void *arg_ptr,
                                 const bm_gnn_scatter_params *p,
                                 bm_gnn_info *info)
{
    if (ctx == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_scatter_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_ptr;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_ptr;
        id<MTLBuffer> arg = (__bridge id<MTLBuffer>)arg_ptr;
        st = scatter_validate(g, src, 0u, out, 0u, arg, 0u, nil, 0u, p);
        if (st != BM_OK) return st;
        id<MTLBuffer> bufs[3] = {src, out, arg};
        bm_gnn_mode eff;
        st = pick_mode(ctx, g, bufs, 3,
                       ((uint64_t)g->n_edges + g->n_dst) * p->feat, &eff);
        if (st != BM_OK) return st;
        uint32_t *argp = arg != nil ? (uint32_t *)arg.contents : NULL;
        if (eff == BM_GNN_CPU) {
            st = bm_cpu_gnn_scatter_f32(g, fptr(src), fptr_w(out), argp, p);
            if (st == BM_OK) info_cpu(info, g);
            return st;
        }
        const uint32_t n = g->n_dst;
        const uint64_t align = cacheline_step_u64((uint64_t)p->feat * 4u);
        const int has_arg = arg != nil;
        gnn_run r = {OP_SC,
                     shape_key_gnn(n, g->n_edges, p->feat,
                                   (uint32_t)p->reduce | (has_arg ? 16u : 0u)),
                     n, 0.7, eff, info != NULL};
        uint32_t split = n;
        double gpu_ns = 0.0;
        st = gnn_drive(
            ctx, &r,
            ^uint32_t(double f) { return split_rows(g->h_rp, n, f, align, 1u); },
            ^double(uint32_t a, uint32_t b) { return row_cost(g, a, b); },
            ^bm_status(uint32_t sp, size_t *need) {
                spmm_needs(g, p->feat, has_arg, 0u, sp, need);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmGnnScratch *sc, uint32_t sp) {
                rr_spec s = scatter_spec(p, has_arg, 0u, 0u, 0u, 0u, sp);
                return rr_core(ctx, cb, sc, g, &s, src, 0u, nil, 0u, out, 0u,
                               arg, 0u, sc->_sh[SC_SH_STAT], 0u);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_gnn_scatter_rows(g, fptr(src), fptr_w(out), argp,
                                               p, sp, n);
            },
            nil, &split, &gpu_ns);
        if (st == BM_OK) info_rows(info, g, split, gpu_ns);
        return st;
    }
}

bm_status bm_gpu_gnn_sage_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *g,
                              void *x_ptr, void *w_ptr, void *wn_ptr,
                              void *ws_ptr, void *b_ptr, void *y_ptr,
                              const bm_gnn_sage_params *p, bm_gnn_info *info)
{
    if (ctx == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_sage_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> wn = (__bridge id<MTLBuffer>)wn_ptr;
        id<MTLBuffer> ws = (__bridge id<MTLBuffer>)ws_ptr;
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)b_ptr;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_ptr;
        st = sage_validate(g, x, 0u, w, 0u, wn, 0u, ws, 0u, b, 0u, y, 0u, nil,
                           0u, p);
        if (st != BM_OK) return st;
        id<MTLBuffer> bufs[6] = {x, w, wn, ws, b, y};
        bm_gnn_mode eff;
        const uint64_t work = ((uint64_t)g->n_edges + g->n_dst) * p->f_in +
                              (uint64_t)g->n_dst * p->f_in * p->f_out;
        st = pick_mode(ctx, g, bufs, 6, work, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_GNN_CPU) {
            st = bm_cpu_gnn_sage_f32(g, fptr(x), fptr(w), fptr(wn), fptr(ws),
                                     fptr(b), fptr_w(y), p);
            if (st == BM_OK) info_cpu(info, g);
            return st;
        }
        const uint32_t n = g->n_dst;
        const uint64_t align = cacheline_step_u64((uint64_t)p->f_out * 4u);
        const double dense = 2.0 * (double)p->f_out;
        gnn_run r = {OP_SAGE,
                     shape_key_gnn(n, g->n_edges, p->f_in | (p->f_out << 16),
                                   (uint32_t)p->agg | ((uint32_t)p->act << 4)),
                     n, 0.8, eff, info != NULL};
        uint32_t split = n;
        double gpu_ns = 0.0;
        st = gnn_drive(
            ctx, &r,
            ^uint32_t(double f) { return split_rows(g->h_rp, n, f, align, 1u); },
            ^double(uint32_t a, uint32_t bb) {
                return row_cost(g, a, bb) + dense * (double)(bb - a);
            },
            ^bm_status(uint32_t sp, size_t *need) {
                sage_needs(g, p, 0u, sp, need);
                if (sp < n && !ensure_host(ctx, bm_cpu_gnn_sage_scratch_bytes(p, n - sp))) {
                    return BM_ERR_MEMORY;
                }
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmGnnScratch *sc, uint32_t sp) {
                return sage_core(ctx, cb, sc, g, x, 0u, w, 0u, wn, 0u, ws, 0u, b,
                                 0u, y, 0u, sc->_sh[SC_SH_STAT], 0u, p, 0u, sp);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_gnn_sage_rows(
                    g, fptr(x), fptr(w), fptr(wn), fptr(ws), fptr(b), fptr_w(y),
                    p, sp, n, sp > 0u ? ctx->host_scratch : NULL,
                    sp > 0u ? ctx->host_scratch_cap : 0u);
            },
            nil, &split, &gpu_ns);
        if (st == BM_OK) info_rows(info, g, split, gpu_ns);
        return st;
    }
}

bm_status bm_gpu_gnn_gatv2_fwd_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *g,
                                   void *q_ptr, void *k_ptr, void *v_ptr,
                                   void *a_ptr, void *out_ptr, void *lse_ptr,
                                   void *alpha_ptr,
                                   const bm_gnn_gat_params *p,
                                   bm_gnn_info *info)
{
    if (ctx == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_gat_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> k = (__bridge id<MTLBuffer>)k_ptr;
        id<MTLBuffer> v = (__bridge id<MTLBuffer>)v_ptr;
        id<MTLBuffer> a = (__bridge id<MTLBuffer>)a_ptr;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_ptr;
        id<MTLBuffer> lse = (__bridge id<MTLBuffer>)lse_ptr;
        id<MTLBuffer> alpha = (__bridge id<MTLBuffer>)alpha_ptr;
        st = gatf_validate(g, q, 0u, k, 0u, v, 0u, a, 0u, out, 0u, lse, 0u,
                           alpha, 0u, nil, 0u, p);
        if (st != BM_OK) return st;
        id<MTLBuffer> bufs[7] = {q, k, v, a, out, lse, alpha};
        bm_gnn_mode eff;
        const uint32_t H = p->heads, HD = p->heads * p->head_dim;
        st = pick_mode(ctx, g, bufs, 7, ((uint64_t)g->n_edges + g->n_dst) * HD,
                       &eff);
        if (st != BM_OK) return st;
        if (eff == BM_GNN_CPU) {
            st = bm_cpu_gnn_gatv2_fwd_f32(g, fptr(q), fptr(k), fptr(v), fptr(a),
                                          fptr_w(out), fptr_w(lse),
                                          fptr_w(alpha), p);
            if (st == BM_OK) info_cpu(info, g);
            return st;
        }
        const uint32_t n = g->n_dst;
        uint64_t ralign = cacheline_step_u64((uint64_t)HD * 4u);
        if (lse != nil) ralign = lcm_u64(ralign, cacheline_step_u64((uint64_t)H * 4u));
        const uint64_t ealign =
            alpha != nil ? cacheline_step_u64((uint64_t)H * 4u) : 1u;
        gnn_run r = {OP_GATF,
                     shape_key_gnn(n, g->n_edges, H | (p->head_dim << 8),
                                   (lse != nil ? 1u : 0u) | (alpha != nil ? 2u : 0u)),
                     n, 0.8, eff, info != NULL};
        uint32_t split = n;
        double gpu_ns = 0.0;
        st = gnn_drive(
            ctx, &r,
            ^uint32_t(double f) {
                return split_rows(g->h_rp, n, f, ralign, ealign);
            },
            ^double(uint32_t aa, uint32_t bb) { return row_cost(g, aa, bb); },
            ^bm_status(uint32_t sp, size_t *need) {
                need_base(need);
                gatf_needs(g, H, p->head_dim, 0u, sp, need);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmGnnScratch *sc, uint32_t sp) {
                return gatf_core(ctx, cb, sc, g, q, 0u, k, 0u, v, 0u, a, 0u, out,
                                 0u, lse, 0u, alpha, 0u, sc->_sh[SC_SH_STAT], 0u,
                                 p, 0u, sp);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_gnn_gatv2_fwd_rows(g, fptr(q), fptr(k), fptr(v),
                                                 fptr(a), fptr_w(out),
                                                 fptr_w(lse), fptr_w(alpha), p,
                                                 sp, n);
            },
            nil, &split, &gpu_ns);
        if (st == BM_OK) info_rows(info, g, split, gpu_ns);
        return st;
    }
}

bm_status bm_gpu_gnn_gatv2_bwd_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *g,
                                   void *q_ptr, void *k_ptr, void *v_ptr,
                                   void *a_ptr, void *out_ptr, void *lse_ptr,
                                   void *dout_ptr, void *dq_ptr, void *dk_ptr,
                                   void *dv_ptr, void *da_ptr,
                                   const bm_gnn_gat_params *p,
                                   bm_gnn_info *info)
{
    if (ctx == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_gat_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> k = (__bridge id<MTLBuffer>)k_ptr;
        id<MTLBuffer> v = (__bridge id<MTLBuffer>)v_ptr;
        id<MTLBuffer> a = (__bridge id<MTLBuffer>)a_ptr;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_ptr;
        id<MTLBuffer> lse = (__bridge id<MTLBuffer>)lse_ptr;
        id<MTLBuffer> dout = (__bridge id<MTLBuffer>)dout_ptr;
        id<MTLBuffer> dq = (__bridge id<MTLBuffer>)dq_ptr;
        id<MTLBuffer> dk = (__bridge id<MTLBuffer>)dk_ptr;
        id<MTLBuffer> dv = (__bridge id<MTLBuffer>)dv_ptr;
        id<MTLBuffer> da = (__bridge id<MTLBuffer>)da_ptr;
        st = gatb_validate(g, q, 0u, k, 0u, v, 0u, a, 0u, out, 0u, lse, 0u,
                           dout, 0u, dq, 0u, dk, 0u, dv, 0u, da, 0u, nil, 0u, p);
        if (st != BM_OK) return st;
        id<MTLBuffer> bufs[11] = {q, k, v, a, out, lse, dout, dq, dk, dv, da};
        bm_gnn_mode eff;
        const uint32_t H = p->heads, HD = p->heads * p->head_dim;
        st = pick_mode(ctx, g, bufs, 11,
                       ((uint64_t)g->n_edges * 2u + g->n_dst) * HD, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_GNN_CPU) {
            st = bm_cpu_gnn_gatv2_bwd_f32(g, fptr(q), fptr(k), fptr(v), fptr(a),
                                          fptr(out), fptr(lse), fptr(dout),
                                          fptr_w(dq), fptr_w(dk), fptr_w(dv),
                                          fptr_w(da), p);
            if (st == BM_OK) info_cpu(info, g);
            return st;
        }
        const uint32_t n = g->n_dst, ns = g->n_src;
        const uint64_t align = cacheline_step_u64((uint64_t)HD * 4u);
        __block uint32_t g1 = n, g2 = ns;
        gnn_run r = {OP_GATB,
                     shape_key_gnn(n, g->n_edges, H | (p->head_dim << 8), ns),
                     2u, 0.8, eff, info != NULL};
        uint32_t split = 2u;
        double gpu_ns = 0.0;
        // split 1 means both passes are shared out (g1 rows, g2 sources).
        st = gnn_drive(
            ctx, &r,
            ^uint32_t(double f) {
                uint32_t a1 = split_rows(g->h_rp, n, f, align, 1u);
                uint32_t a2 = split_rows(g->h_trp, ns, f, align, 1u);
                g1 = a1 != 0u ? a1 : n;
                g2 = a2 != 0u ? a2 : ns;
                return (g1 == n && g2 == ns) ? 2u : 1u;
            },
            ^double(uint32_t aa, uint32_t bb) {
                const double rows = (double)g->h_rp[n] + n;
                const double srcs = (double)g->h_trp[ns] + ns;
                if (aa == 0u && bb == 2u) return rows + srcs;
                const double gpu = row_cost(g, 0u, g1) +
                                   (double)g->h_trp[g2] + (double)g2;
                return aa == 0u ? gpu : rows + srcs - gpu;
            },
            ^bm_status(uint32_t sp, size_t *need) {
                const uint32_t epl = gatb_epl(p, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
                need_base(need);
                gatb_needs(ctx->cache, g, H, p->head_dim, epl, 0u,
                           sp == 1u ? g1 : n, need);
                if (sp == 1u &&
                    !ensure_host(ctx, bm_cpu_gnn_gatv2_bwd_scratch_bytes(n, p))) {
                    return BM_ERR_MEMORY;
                }
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmGnnScratch *sc, uint32_t sp) {
                const uint32_t r1 = sp == 1u ? g1 : n, s1 = sp == 1u ? g2 : ns;
                return gatb_core(ctx, cb, sc, g, q, 0u, k, 0u, v, 0u, a, 0u, out,
                                 0u, lse, 0u, dout, 0u, dq, 0u, dk, 0u, dv, 0u,
                                 da, 0u, sc->_sh[SC_SH_STAT], 0u, p, 0u, r1, 0u,
                                 s1);
            },
            ^bm_status(uint32_t sp) {
                if (sp == 0u) {
                    return bm_cpu_gnn_gatv2_bwd_f32(
                        g, fptr(q), fptr(k), fptr(v), fptr(a), fptr(out),
                        fptr(lse), fptr(dout), fptr_w(dq), fptr_w(dk),
                        fptr_w(dv), fptr_w(da), p);
                }
                return bm_cpu_gnn_gatv2_bwd_part(
                    g, fptr(q), fptr(k), fptr(v), fptr(a), fptr(out), fptr(lse),
                    fptr(dout), fptr_w(dq), fptr_w(dk), fptr_w(dv), ctx->da64,
                    p, g1, n, g2, ns, ctx->host_scratch, ctx->host_scratch_cap);
            },
            ^bm_status(uint32_t sp) {
                (void)sp;
                float *dap = fptr_w(da);
                bm_status pst = BM_OK;
                for (uint32_t d = 0u; d < HD; d++) {
                    dap[d] = (float)((double)dap[d] + ctx->da64[d]);
                    if (!isfinite(dap[d])) pst = BM_ERR_NONFINITE;
                }
                return pst;
            },
            &split, &gpu_ns);
        if (st == BM_OK && info != NULL) {
            if (split == 0u) {
                info_cpu(info, g);
            } else {
                info_rows(info, g, split == 1u ? g1 : n, gpu_ns);
            }
        }
        return st;
    }
}

bm_status bm_gpu_gnn_edge_softmax_f32(bm_gpu_gnn *ctx,
                                      const bm_gnn_graph *g,
                                      void *logits_ptr, void *alpha_ptr,
                                      void *lse_ptr,
                                      const bm_gnn_softmax_params *p,
                                      bm_gnn_info *info)
{
    if (ctx == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_softmax_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)logits_ptr;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)alpha_ptr;
        id<MTLBuffer> lse = (__bridge id<MTLBuffer>)lse_ptr;
        st = sm_validate(g, x, 0u, y, 0u, lse, 0u, nil, 0u, p);
        if (st != BM_OK) return st;
        id<MTLBuffer> bufs[3] = {x, y, lse};
        bm_gnn_mode eff;
        const uint32_t H = p->heads;
        st = pick_mode(ctx, g, bufs, 3, ((uint64_t)g->n_edges + g->n_dst) * H,
                       &eff);
        if (st != BM_OK) return st;
        if (eff == BM_GNN_CPU) {
            st = bm_cpu_gnn_edge_softmax_f32(g, fptr(x), fptr_w(y), fptr_w(lse),
                                             p);
            if (st == BM_OK) info_cpu(info, g);
            return st;
        }
        const uint32_t n = g->n_dst;
        const uint64_t ealign = cacheline_step_u64((uint64_t)H * 4u);
        const uint64_t ralign = lse != nil ? ealign : 1u;
        gnn_run r = {OP_SM,
                     shape_key_gnn(n, g->n_edges, H, lse != nil ? 1u : 0u), n,
                     0.75, eff, info != NULL};
        uint32_t split = n;
        double gpu_ns = 0.0;
        st = gnn_drive(
            ctx, &r,
            ^uint32_t(double f) {
                return split_rows(g->h_rp, n, f, ralign, ealign);
            },
            ^double(uint32_t a, uint32_t b) { return row_cost(g, a, b); },
            ^bm_status(uint32_t sp, size_t *need) {
                need_base(need);
                sm_needs(g, H, 0u, sp, need);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmGnnScratch *sc, uint32_t sp) {
                return sm_core(ctx, cb, sc, g, x, 0u, y, 0u, lse, 0u,
                               sc->_sh[SC_SH_STAT], 0u, p, 0u, sp);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_gnn_edge_softmax_rows(g, fptr(x), fptr_w(y),
                                                    fptr_w(lse), p, sp, n);
            },
            nil, &split, &gpu_ns);
        if (st == BM_OK) info_rows(info, g, split, gpu_ns);
        return st;
    }
}

bm_status bm_gpu_gnn_sddmm_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *g,
                               void *q_ptr, void *k_ptr, void *out_ptr,
                               const bm_gnn_sddmm_params *p, bm_gnn_info *info)
{
    if (ctx == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_sddmm_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> k = (__bridge id<MTLBuffer>)k_ptr;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_ptr;
        st = sd_validate(g, q, 0u, k, 0u, out, 0u, nil, 0u, p);
        if (st != BM_OK) return st;
        id<MTLBuffer> bufs[3] = {q, k, out};
        bm_gnn_mode eff;
        const uint32_t H = p->heads, HD = p->heads * p->head_dim;
        st = pick_mode(ctx, g, bufs, 3, (uint64_t)g->n_edges * HD, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_GNN_CPU) {
            st = bm_cpu_gnn_sddmm_f32(g, fptr(q), fptr(k), fptr_w(out), p);
            if (st == BM_OK) info_cpu(info, g);
            return st;
        }
        const uint32_t E = g->n_edges;
        const uint64_t align = cacheline_step_u64((uint64_t)H * 4u);
        gnn_run r = {OP_SD, shape_key_gnn(g->n_dst, E, H, p->head_dim), E, 0.75,
                     eff, info != NULL};
        uint32_t split = E;
        double gpu_ns = 0.0;
        st = gnn_drive(
            ctx, &r,
            ^uint32_t(double f) { return compute_aligned_gpu_count(E, align, f); },
            ^double(uint32_t a, uint32_t b) { return (double)(b - a); },
            ^bm_status(uint32_t sp, size_t *need) {
                (void)sp;
                need_base(need);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmGnnScratch *sc, uint32_t sp) {
                return sd_core(ctx, cb, sc, g, q, 0u, k, 0u, out, 0u,
                               sc->_sh[SC_SH_STAT], 0u, p, 0u, sp);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_gnn_sddmm_edges(g, fptr(q), fptr(k), fptr_w(out),
                                              p, sp, E);
            },
            nil, &split, &gpu_ns);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            if (split == 0u) {
                info_cpu(info, g);
            } else {
                uint32_t rows = g->n_dst;
                if (split < E && g->h_rp != NULL) {
                    uint32_t lo = 0u, hi = g->n_dst;
                    while (lo < hi) {
                        uint32_t mid = lo + (hi - lo) / 2u;
                        if (g->h_rp[mid + 1u] <= split) {
                            lo = mid + 1u;
                        } else {
                            hi = mid;
                        }
                    }
                    rows = lo;
                }
                info->gpu_rows = rows;
                info->cpu_rows = g->n_dst - rows;
                info->gpu_edges = split;
                info->cpu_edges = (uint64_t)E - split;
                info->gpu_ns = gpu_ns;
            }
        }
        return st;
    }
}

bm_status bm_gpu_gnn_layer_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *g,
                               void *x_ptr, void *w_ptr, void *y_ptr,
                               const bm_gnn_layer_params *p, bm_gnn_info *info)
{
    if (ctx == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_layer_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_ptr;
        st = layer_validate(g, x, 0u, w, 0u, y, 0u, nil, 0u, p);
        if (st != BM_OK) return st;
        id<MTLBuffer> bufs[3] = {x, w, y};
        bm_gnn_mode eff;
        const uint64_t work = ((uint64_t)g->n_edges + g->n_dst) * layer_fmax(p) *
                              p->n_layers;
        st = pick_mode(ctx, g, bufs, 3, work, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_GNN_CPU) {
            st = bm_cpu_gnn_layer_f32(g, fptr(x), fptr(w), fptr_w(y), p);
            if (st == BM_OK) info_cpu(info, g);
            return st;
        }
        // The stack runs as one GPU command buffer in every GPU mode: each
        // layer reads all of the previous one, so a row split would need a
        // CPU-GPU exchange per layer.
        gnn_run r = {OP_SPMM, 0u, g->n_dst, 1.0, BM_GNN_GPU, info != NULL};
        uint32_t split = g->n_dst;
        double gpu_ns = 0.0;
        st = gnn_drive(
            ctx, &r, ^uint32_t(double f) {
                (void)f;
                return g->n_dst;
            },
            ^double(uint32_t a, uint32_t b) {
                return (double)(b - a);
            },
            ^bm_status(uint32_t sp, size_t *need) {
                (void)sp;
                layer_needs(g, p, need);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmGnnScratch *sc, uint32_t sp) {
                (void)sp;
                return layer_core(ctx, cb, sc, g, x, 0u, w, 0u, y, 0u,
                                  sc->_sh[SC_SH_STAT], 0u, p);
            },
            ^bm_status(uint32_t sp) {
                (void)sp;
                return bm_cpu_gnn_layer_f32(g, fptr(x), fptr(w), fptr_w(y), p);
            },
            nil, &split, &gpu_ns);
        if (st == BM_OK) info_rows(info, g, g->n_dst, gpu_ns);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Encode API: validate, take a pool slot, size its scratch, encode, then
// signal the slot's event so the pool reuses it only after the GPU is done.
// ---------------------------------------------------------------------------

typedef bm_status (^gnn_slot_enc_fn)(BmGnnScratch *sc);

static bm_status encode_with_slot(bm_gpu_gnn *ctx, id<MTLCommandBuffer> cb,
                                  const size_t *need,
                                  NS_NOESCAPE gnn_slot_enc_fn fn)
{
    BmGnnScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    bm_status st = sc_prepare(sc, ctx->dev, need) ? BM_OK : BM_ERR_MEMORY;
    if (st == BM_OK) st = fn(sc);
    if (st == BM_OK) {
        sc.doneSig += 1u;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_gnn_spmm_f32_encode(bm_gpu_gnn *ctx, void *cb_ptr,
                                     const bm_gnn_graph *g, void *x_ptr,
                                     size_t x_off, void *w_ptr, size_t w_off,
                                     void *y_ptr, size_t y_off, void *sum_ptr,
                                     size_t sum_off,
                                     const bm_gnn_spmm_params *p)
{
    if (ctx == NULL || cb_ptr == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_spmm_params_check(p);
    if (st != BM_OK) return st;
    if (graph_on_ctx(ctx, g) != BM_OK) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_ptr;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)sum_ptr;
        st = spmm_validate(g, x, x_off, w, w_off, y, y_off, sum, sum_off, p);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        spmm_needs(g, p->feat, 0, 0u, g->n_dst, need);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmGnnScratch *sc) {
            rr_spec s = spmm_spec(p, w != nil, x_off, y_off, 0u, g->n_dst);
            return rr_core(ctx, cb, sc, g, &s, x, x_off, w, w_off, y, y_off, nil,
                           0u, sum, sum_off);
        });
    }
}

bm_status bm_gpu_gnn_scatter_f32_encode(
    bm_gpu_gnn *ctx, void *cb_ptr, const bm_gnn_graph *g, void *src_ptr,
    size_t src_off, void *out_ptr, size_t out_off, void *arg_ptr,
    size_t arg_off, void *sum_ptr, size_t sum_off,
    const bm_gnn_scatter_params *p)
{
    if (ctx == NULL || cb_ptr == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_scatter_params_check(p);
    if (st != BM_OK) return st;
    if (graph_on_ctx(ctx, g) != BM_OK) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_ptr;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_ptr;
        id<MTLBuffer> arg = (__bridge id<MTLBuffer>)arg_ptr;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)sum_ptr;
        st = scatter_validate(g, src, src_off, out, out_off, arg, arg_off, sum,
                              sum_off, p);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        spmm_needs(g, p->feat, arg != nil, 0u, g->n_dst, need);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmGnnScratch *sc) {
            rr_spec s = scatter_spec(p, arg != nil, src_off, out_off, arg_off,
                                     0u, g->n_dst);
            return rr_core(ctx, cb, sc, g, &s, src, src_off, nil, 0u, out,
                           out_off, arg, arg_off, sum, sum_off);
        });
    }
}

bm_status bm_gpu_gnn_sage_f32_encode(
    bm_gpu_gnn *ctx, void *cb_ptr, const bm_gnn_graph *g, void *x_ptr,
    size_t x_off, void *w_ptr, size_t w_off, void *wn_ptr, size_t wn_off,
    void *ws_ptr, size_t ws_off, void *b_ptr, size_t b_off, void *y_ptr,
    size_t y_off, void *sum_ptr, size_t sum_off, const bm_gnn_sage_params *p)
{
    if (ctx == NULL || cb_ptr == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_sage_params_check(p);
    if (st != BM_OK) return st;
    if (graph_on_ctx(ctx, g) != BM_OK) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> wn = (__bridge id<MTLBuffer>)wn_ptr;
        id<MTLBuffer> ws = (__bridge id<MTLBuffer>)ws_ptr;
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)b_ptr;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_ptr;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)sum_ptr;
        st = sage_validate(g, x, x_off, w, w_off, wn, wn_off, ws, ws_off, b,
                           b_off, y, y_off, sum, sum_off, p);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        sage_needs(g, p, 0u, g->n_dst, need);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmGnnScratch *sc) {
            return sage_core(ctx, cb, sc, g, x, x_off, w, w_off, wn, wn_off, ws,
                             ws_off, b, b_off, y, y_off, sum, sum_off, p, 0u,
                             g->n_dst);
        });
    }
}

bm_status bm_gpu_gnn_gatv2_fwd_f32_encode(
    bm_gpu_gnn *ctx, void *cb_ptr, const bm_gnn_graph *g, void *q_ptr,
    size_t q_off, void *k_ptr, size_t k_off, void *v_ptr, size_t v_off,
    void *a_ptr, size_t a_off, void *out_ptr, size_t out_off, void *lse_ptr,
    size_t lse_off, void *alpha_ptr, size_t alpha_off, void *sum_ptr,
    size_t sum_off, const bm_gnn_gat_params *p)
{
    if (ctx == NULL || cb_ptr == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_gat_params_check(p);
    if (st != BM_OK) return st;
    if (graph_on_ctx(ctx, g) != BM_OK) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> k = (__bridge id<MTLBuffer>)k_ptr;
        id<MTLBuffer> v = (__bridge id<MTLBuffer>)v_ptr;
        id<MTLBuffer> a = (__bridge id<MTLBuffer>)a_ptr;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_ptr;
        id<MTLBuffer> lse = (__bridge id<MTLBuffer>)lse_ptr;
        id<MTLBuffer> alpha = (__bridge id<MTLBuffer>)alpha_ptr;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)sum_ptr;
        st = gatf_validate(g, q, q_off, k, k_off, v, v_off, a, a_off, out,
                           out_off, lse, lse_off, alpha, alpha_off, sum,
                           sum_off, p);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        need_base(need);
        gatf_needs(g, p->heads, p->head_dim, 0u, g->n_dst, need);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmGnnScratch *sc) {
            return gatf_core(ctx, cb, sc, g, q, q_off, k, k_off, v, v_off, a,
                             a_off, out, out_off, lse, lse_off, alpha,
                             alpha_off, sum, sum_off, p, 0u, g->n_dst);
        });
    }
}

bm_status bm_gpu_gnn_gatv2_bwd_f32_encode(
    bm_gpu_gnn *ctx, void *cb_ptr, const bm_gnn_graph *g, void *q_ptr,
    size_t q_off, void *k_ptr, size_t k_off, void *v_ptr, size_t v_off,
    void *a_ptr, size_t a_off, void *out_ptr, size_t out_off, void *lse_ptr,
    size_t lse_off, void *dout_ptr, size_t dout_off, void *dq_ptr,
    size_t dq_off, void *dk_ptr, size_t dk_off, void *dv_ptr, size_t dv_off,
    void *da_ptr, size_t da_off, void *sum_ptr, size_t sum_off,
    const bm_gnn_gat_params *p)
{
    if (ctx == NULL || cb_ptr == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_gat_params_check(p);
    if (st != BM_OK) return st;
    if (graph_on_ctx(ctx, g) != BM_OK) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> k = (__bridge id<MTLBuffer>)k_ptr;
        id<MTLBuffer> v = (__bridge id<MTLBuffer>)v_ptr;
        id<MTLBuffer> a = (__bridge id<MTLBuffer>)a_ptr;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_ptr;
        id<MTLBuffer> lse = (__bridge id<MTLBuffer>)lse_ptr;
        id<MTLBuffer> dout = (__bridge id<MTLBuffer>)dout_ptr;
        id<MTLBuffer> dq = (__bridge id<MTLBuffer>)dq_ptr;
        id<MTLBuffer> dk = (__bridge id<MTLBuffer>)dk_ptr;
        id<MTLBuffer> dv = (__bridge id<MTLBuffer>)dv_ptr;
        id<MTLBuffer> da = (__bridge id<MTLBuffer>)da_ptr;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)sum_ptr;
        st = gatb_validate(g, q, q_off, k, k_off, v, v_off, a, a_off, out,
                           out_off, lse, lse_off, dout, dout_off, dq, dq_off,
                           dk, dk_off, dv, dv_off, da, da_off, sum, sum_off, p);
        if (st != BM_OK) return st;
        const uint32_t epl = gatb_epl(p, q_off, k_off, v_off, a_off, dout_off,
                                      dq_off, dk_off, dv_off);
        size_t need[SC_PRIV_COUNT];
        need_base(need);
        gatb_needs(ctx->cache, g, p->heads, p->head_dim, epl, 0u, g->n_dst,
                   need);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmGnnScratch *sc) {
            return gatb_core(ctx, cb, sc, g, q, q_off, k, k_off, v, v_off, a,
                             a_off, out, out_off, lse, lse_off, dout, dout_off,
                             dq, dq_off, dk, dk_off, dv, dv_off, da, da_off,
                             sum, sum_off, p, 0u, g->n_dst, 0u, g->n_src);
        });
    }
}

bm_status bm_gpu_gnn_edge_softmax_f32_encode(
    bm_gpu_gnn *ctx, void *cb_ptr, const bm_gnn_graph *g, void *logits_ptr,
    size_t logits_off, void *alpha_ptr, size_t alpha_off, void *lse_ptr,
    size_t lse_off, void *sum_ptr, size_t sum_off,
    const bm_gnn_softmax_params *p)
{
    if (ctx == NULL || cb_ptr == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_softmax_params_check(p);
    if (st != BM_OK) return st;
    if (graph_on_ctx(ctx, g) != BM_OK) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)logits_ptr;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)alpha_ptr;
        id<MTLBuffer> lse = (__bridge id<MTLBuffer>)lse_ptr;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)sum_ptr;
        st = sm_validate(g, x, logits_off, y, alpha_off, lse, lse_off, sum,
                         sum_off, p);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        need_base(need);
        sm_needs(g, p->heads, 0u, g->n_dst, need);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmGnnScratch *sc) {
            return sm_core(ctx, cb, sc, g, x, logits_off, y, alpha_off, lse,
                           lse_off, sum, sum_off, p, 0u, g->n_dst);
        });
    }
}

bm_status bm_gpu_gnn_sddmm_f32_encode(bm_gpu_gnn *ctx, void *cb_ptr,
                                      const bm_gnn_graph *g, void *q_ptr,
                                      size_t q_off, void *k_ptr, size_t k_off,
                                      void *out_ptr, size_t out_off,
                                      void *sum_ptr, size_t sum_off,
                                      const bm_gnn_sddmm_params *p)
{
    if (ctx == NULL || cb_ptr == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_sddmm_params_check(p);
    if (st != BM_OK) return st;
    if (graph_on_ctx(ctx, g) != BM_OK) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> k = (__bridge id<MTLBuffer>)k_ptr;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_ptr;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)sum_ptr;
        st = sd_validate(g, q, q_off, k, k_off, out, out_off, sum, sum_off, p);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        need_base(need);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmGnnScratch *sc) {
            return sd_core(ctx, cb, sc, g, q, q_off, k, k_off, out, out_off, sum,
                           sum_off, p, 0u, g->n_edges);
        });
    }
}

bm_status bm_gpu_gnn_layer_f32_encode(bm_gpu_gnn *ctx, void *cb_ptr,
                                      const bm_gnn_graph *g, void *x_ptr,
                                      size_t x_off, void *w_ptr, size_t w_off,
                                      void *y_ptr, size_t y_off, void *sum_ptr,
                                      size_t sum_off,
                                      const bm_gnn_layer_params *p)
{
    if (ctx == NULL || cb_ptr == NULL || g == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnn_layer_params_check(p);
    if (st != BM_OK) return st;
    if (graph_on_ctx(ctx, g) != BM_OK) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_ptr;
        id<MTLBuffer> sum = (__bridge id<MTLBuffer>)sum_ptr;
        st = layer_validate(g, x, x_off, w, w_off, y, y_off, sum, sum_off, p);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        layer_needs(g, p, need);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmGnnScratch *sc) {
            return layer_core(ctx, cb, sc, g, x, x_off, w, w_off, y, y_off, sum,
                              sum_off, p);
        });
    }
}
