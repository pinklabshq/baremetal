// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/timing.h>
#include <baremetal/voronoi.h>

// Library-internal pieces of src/cpu_voronoi.c.
#define VOR_HIDDEN __attribute__((visibility("hidden")))
VOR_HIDDEN uint32_t bm_voronoi_sites_flags(uint32_t n, const float *s,
                                           const float *L);
VOR_HIDDEN uint32_t bm_voronoi_weights_flags(uint32_t n, const float *w,
                                             const float *L);
VOR_HIDDEN uint32_t bm_voronoi_mass_flags(uint32_t n, const float *m,
                                          const float *L);
VOR_HIDDEN void bm_voronoi_grid_dims(uint32_t n, const float *L, uint32_t *g,
                                     float *inv);
VOR_HIDDEN void bm_voronoi_ring_table(int8_t *out);
VOR_HIDDEN uint32_t bm_voronoi_cpu_cells_range(
    uint32_t n, const float *sites, const float *weights,
    const bm_voronoi_cells_out *out, const bm_voronoi_params *p, uint32_t i0,
    uint32_t i1, double *totals);
VOR_HIDDEN uint32_t bm_voronoi_cpu_edt_part(const uint8_t *mask, float *dist,
                                            uint32_t *index,
                                            const bm_voronoi_edt_params *p,
                                            int phase, uint32_t lo,
                                            uint32_t hi);

#define VOR_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define VOR_HETERO_SPLIT_CALLS 4u
#define VOR_HETERO_GPU_CALLS 8u
#define VOR_HETERO_CPU_CALLS 4u
#define VOR_HETERO_WINDOW_CALLS 64u
#define VOR_HETERO_RECENT 4u
#define VOR_HETERO_RATE_WEIGHT 0.5
#define VOR_HETERO_SNAP_RATIO 1.15
#define VOR_HETERO_OH_CAP_NS 80000ull
#define VOR_HETERO_HYSTERESIS 0.02
#define VOR_HETERO_PLAN_MARGIN 0.97
#define VOR_HETERO_CPU_PROBE 1.25
#define VOR_HETERO_CPU_GUESS 8.0
#define VOR_HETERO_CPU_AGE 0.95
#define VOR_HETERO_MIN_FRAC 0.05
#define VOR_HETERO_MAX_FRAC 0.97
#define VOR_SOLO_PROBE_AT 3u
#define VOR_SOLO_PROBE_CALLS 3u
#define VOR_AUTO_GPU_MIN_SITES 4096u
#define VOR_AUTO_GPU_MIN_VOXELS (1u << 18)
#define VOR_TG 256u
#define VOR_CELL_TG 64u
#define VOR_GRID_CAP (1u << 20)
#define VOR_BIG_SLOTS 1024u
#define VOR_BIG_SLOT_BYTES 12288u
#define VOR_SUM_BYTES ((size_t)BM_VORONOI_SUMMARY_WORDS * sizeof(uint32_t))
#define VOR_RAW_WORDS 64u
#define VOR_POOL_KEEP 8u
#define VOR_K BM_VORONOI_SDOT_NBR
#define VOR_ACC_WORDS 8u
#define VOR_CTL_WORDS 32u
#define VOR_ARG_SLOTS 8u
#define VOR_SCAN_BLOCK 1024u
#define VOR_SCAN_MAX_BLOCKS 4096u
#define VOR_REC_BYTES 32u
#define VOR_MASS_MIN_REL 1.0e-6
#define VOR_MASS_SUM_TOL 1.0e-4f

enum { F_NF = 1u, F_RG = 2u };
enum {
    A_FIN = 0,
    A_FOUT = 1,
    A_PSI = 2,
    A_OVF = 3,
    A_EMPTY = 4,
    A_FEAT = 5,
    A_TFL = 6
};
enum {
    W_CEN = 1u,
    W_AREA = 2u,
    W_MOM = 4u,
    W_TOPO = 8u,
    W_NBR = 16u,
    W_NAREA = 32u,
    W_NHESS = 64u,
    W_STATS = 128u,
    W_WEIGHTS = 256u,
    W_CLOC = 512u,
    W_SDOT = 1024u
};
enum {
    C_STAT = 8,
    C_IT = 4,
    C_CGT = 5,
    C_CONV = 6,
    C_L1 = 9,
    C_RR = 20,
    C_WORST = 21,
    C_SP = 22,
    C_VS = 23
};
enum {
    S_NEWTON_N = 0,
    S_NEWTON_1 = 1,
    S_CG_N = 2,
    S_CG_1 = 3,
    S_TRIAL_N = 4,
    S_TRIAL_1 = 5,
    S_TRIAL_CELLS = 6,
    S_TRIAL_BIG = 7
};

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_voronoi_mode m)
{
    return m >= BM_VORONOI_AUTO && m <= BM_VORONOI_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need)
{
    if (buf == nil || (off % 4u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline uint64_t shape_key(uint32_t a, uint32_t b, uint32_t c,
                                 uint32_t d, uint32_t e, uint32_t f)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0xD6E8FEB86659FD93ull;
    h = (h ^ (h >> 29)) * 0xFF51AFD7ED558CCDull;
    h ^= (uint64_t)e * 0xC4CEB9FE1A85EC53ull;
    h ^= (uint64_t)f * 0x2545F4914F6CDD1Dull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static uint64_t f64_to_u64_nearest(double v)
{
    if (!isfinite(v) || v <= 0.0) return 0ull;
    return (uint64_t)(v + 0.5);
}

static inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

static float bits_f32(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline bm_status flag_status(uint32_t f)
{
    if (f & F_NF) return BM_ERR_NONFINITE;
    if (f & F_RG) return BM_ERR_RANGE;
    return BM_OK;
}

// Input flags decide the status when any is set; otherwise computed ones.
static inline bm_status flags_status(uint32_t fin_, uint32_t fout)
{
    return fin_ != 0u ? flag_status(fin_) : flag_status(fout);
}

static inline bm_status code_status(uint32_t code)
{
    if (code == 1u) return BM_ERR_NONFINITE;
    if (code == 2u) return BM_ERR_RANGE;
    return BM_OK;
}

static float weight_bound(const float *L)
{
    return (float)((double)L[0] * L[0] + (double)L[1] * L[1] +
                   (double)L[2] * L[2]);
}

// ---------------------------------------------------------------------------
// Metal source (runtime compiled, MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *vor_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define V_NF 1u\n"
        "#define V_RG 2u\n"
        "#define V_NONE 0xFFFFFFFFu\n"
        "#define V_MERGE_REL (1.0f / 131072.0f)\n"
        "#define V_CUT_REL (1.0f / 1048576.0f)\n"
        "#define V_CUT_STEP 16.0f\n"
        "#define V_CUT_RETRIES 3u\n"
        "#define V_STOP_MARGIN 1.0002f\n"
        "#define V_BOX_SLACK (1.0f / 262144.0f)\n"
        "#define V_K 64u\n"
        "#define V_TG 256u\n"
        "#define V_MAX_RING 4096u\n"
        "#define V_INF as_type<float>(0x7f800000u)\n"
        "\n"
        "// acc words\n"
        "#define A_FIN 0u\n"
        "#define A_FOUT 1u\n"
        "#define A_PSI 2u\n"
        "#define A_OVF 3u\n"
        "#define A_EMPTY 4u\n"
        "#define A_FEAT 5u\n"
        "#define A_TFL 6u\n"
        "#define A_WORDS 8u\n"
        "\n"
        "// outputs and inputs present\n"
        "#define W_CEN 1u\n"
        "#define W_AREA 2u\n"
        "#define W_MOM 4u\n"
        "#define W_TOPO 8u\n"
        "#define W_NBR 16u\n"
        "#define W_NAREA 32u\n"
        "#define W_NHESS 64u\n"
        "#define W_STATS 128u\n"
        "#define W_WEIGHTS 256u\n"
        "#define W_CLOC 512u\n"
        "#define W_SDOT 1024u\n"
        "\n"
        "// SDOT control words\n"
        "#define C_ACTIVE 0u\n"
        "#define C_CG 1u\n"
        "#define C_TRIAL 2u\n"
        "#define C_CUR 3u\n"
        "#define C_IT 4u\n"
        "#define C_CGT 5u\n"
        "#define C_CONV 6u\n"
        "#define C_ACC 7u\n"
        "#define C_STAT 8u\n"
        "#define C_L1 9u\n"
        "#define C_L2 10u\n"
        "#define C_EPS0 11u\n"
        "#define C_BN 12u\n"
        "#define C_RZ 13u\n"
        "#define C_NUN 14u\n"
        "#define C_ALPHA 15u\n"
        "#define C_BETA 16u\n"
        "#define C_STEP 17u\n"
        "#define C_PEND 18u\n"
        "#define C_MEAN 19u\n"
        "#define C_RR 20u\n"
        "#define C_WORST 21u\n"
        "#define C_SP 22u\n"
        "#define C_VS 23u\n"
        "#define C_WORDS 32u\n"
        "\n"
        "// SDOT dispatch slots (3 words each)\n"
        "#define S_NEWTON_N 0u\n"
        "#define S_NEWTON_1 1u\n"
        "#define S_CG_N 2u\n"
        "#define S_CG_1 3u\n"
        "#define S_TRIAL_N 4u\n"
        "#define S_TRIAL_1 5u\n"
        "#define S_TRIAL_CELLS 6u\n"
        "#define S_TRIAL_BIG 7u\n"
        "#define S_COUNT 8u\n"
        "\n"
        "struct VorP {\n"
        "    float L[3];\n"
        "    float inv[3];\n"
        "    float h[3];\n"
        "    uint g[3];\n"
        "    uint ncell;\n"
        "    uint n;\n"
        "    uint periodic;\n"
        "    uint max_nbr;\n"
        "    uint split;\n"
        "    uint want;\n"
        "    uint slots;\n"
        "    uint fword;\n"
        "    float wbound;\n"
        "    uint ntg;\n"
        "    uint nbig;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "\n"
        "struct EdtP {\n"
        "    uint nx, ny, nz;\n"
        "    uint lo, hi;\n"
        "    int e;\n"
        "    uint w[6];\n"
        "};\n"
        "\n"
        "inline uint fkey(float f)\n"
        "{\n"
        "    const uint b = as_type<uint>(f);\n"
        "    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);\n"
        "}\n"
        "\n"
        "inline float fkey_dec(uint k)\n"
        "{\n"
        "    const uint b = (k & 0x80000000u) != 0u ? (k & 0x7FFFFFFFu) : ~k;\n"
        "    return as_type<float>(b);\n"
        "}\n"
        "\n"
        "inline float2 ts_add(float2 a, float b)\n"
        "{\n"
        "    const float s = a.x + b;\n"
        "    const float bb = s - a.x;\n"
        "    const float err = (a.x - (s - bb)) + (b - bb);\n"
        "    return float2(s, a.y + err);\n"
        "}\n"
        "\n"
        "inline float2 ts_merge(float2 a, float2 b)\n"
        "{\n"
        "    float2 r = ts_add(a, b.x);\n"
        "    r.y += b.y;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Utility kernels\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "kernel void vor_zero(device uint *p [[buffer(0)]],\n"
        "                     constant uint &n [[buffer(1)]],\n"
        "                     uint gid [[thread_position_in_grid]],\n"
        "                     uint gs [[threads_per_grid]])\n"
        "{\n"
        "    for (uint i = gid; i < n; i += gs) p[i] = 0u;\n"
        "}\n"
        "\n"
        "kernel void vor_copy(device const uint *s [[buffer(0)]],\n"
        "                     device uint *d [[buffer(1)]],\n"
        "                     constant uint &n [[buffer(2)]],\n"
        "                     uint gid [[thread_position_in_grid]],\n"
        "                     uint gs [[threads_per_grid]])\n"
        "{\n"
        "    for (uint i = gid; i < n; i += gs) d[i] = s[i];\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Input checks and the grid: count, scan, scatter, per-cell index order\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "inline uint cell_of(float x, float inv, uint g)\n"
        "{\n"
        "    const float f = x * inv;\n"
        "    if (!(f > 0.0f)) return 0u;\n"
        "    if (!(f < float(g))) return g - 1u;\n"
        "    const uint c = uint(f);\n"
        "    return c < g ? c : g - 1u;\n"
        "}\n"
        "\n"
        "kernel void vor_sites_scan(device const float *s [[buffer(0)]],\n"
        "                           constant VorP &p [[buffer(1)]],\n"
        "                           device atomic_uint *acc [[buffer(2)]],\n"
        "                           device uint *cid [[buffer(3)]],\n"
        "                           device atomic_uint *cnt [[buffer(4)]],\n"
        "                           constant uint &fw [[buffer(5)]],\n"
        "                           uint gid [[thread_position_in_grid]],\n"
        "                           uint gs [[threads_per_grid]])\n"
        "{\n"
        "    uint fl = 0u;\n"
        "    for (uint i = gid; i < p.n; i += gs) {\n"
        "        const float x = s[3u * i], y = s[3u * i + 1u], z = s[3u * i + 2u];\n"
        "        if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {\n"
        "            fl |= V_NF;\n"
        "        } else if (x < 0.0f || x > p.L[0] || y < 0.0f || y > p.L[1] ||\n"
        "                   z < 0.0f || z > p.L[2]) {\n"
        "            fl |= V_RG;\n"
        "        }\n"
        "        const uint c = (cell_of(z, p.inv[2], p.g[2]) * p.g[1] +\n"
        "                        cell_of(y, p.inv[1], p.g[1])) * p.g[0] +\n"
        "                       cell_of(x, p.inv[0], p.g[0]);\n"
        "        cid[i] = c;\n"
        "        atomic_fetch_add_explicit(&cnt[c], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&acc[fw], fl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void vor_weights_scan(device const float *w [[buffer(0)]],\n"
        "                             constant VorP &p [[buffer(1)]],\n"
        "                             device atomic_uint *acc [[buffer(2)]],\n"
        "                             uint gid [[thread_position_in_grid]],\n"
        "                             uint gs [[threads_per_grid]])\n"
        "{\n"
        "    uint fl = 0u;\n"
        "    uint key = 0u;\n"
        "    for (uint i = gid; i < p.n; i += gs) {\n"
        "        const float v = w[i];\n"
        "        if (!isfinite(v)) {\n"
        "            fl |= V_NF;\n"
        "        } else {\n"
        "            if (fabs(v) > p.wbound) fl |= V_RG;\n"
        "            key = max(key, fkey(v));\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&acc[A_FIN], fl, memory_order_relaxed);\n"
        "    if (key != 0u) atomic_fetch_max_explicit(&acc[A_PSI], key, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Exclusive scan of m counts in blocks of 1024 (256 threads x 4).\n"
        "kernel void vor_scan_a(device const uint *cnt [[buffer(0)]],\n"
        "                       device uint *start [[buffer(1)]],\n"
        "                       device uint *bsum [[buffer(2)]],\n"
        "                       constant uint &m [[buffer(3)]],\n"
        "                       uint tid [[thread_position_in_threadgroup]],\n"
        "                       uint bid [[threadgroup_position_in_grid]],\n"
        "                       uint sid [[simdgroup_index_in_threadgroup]],\n"
        "                       uint li [[thread_index_in_simdgroup]])\n"
        "{\n"
        "    threadgroup uint ws[8];\n"
        "    const uint base = bid * 1024u + tid * 4u;\n"
        "    uint v[4];\n"
        "    uint t = 0u;\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        const uint c = base + k < m ? cnt[base + k] : 0u;\n"
        "        v[k] = t;\n"
        "        t += c;\n"
        "    }\n"
        "    const uint pre = simd_prefix_exclusive_sum(t);\n"
        "    if (li == 31u) ws[sid] = pre + t;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint off = 0u;\n"
        "    for (uint w = 0u; w < sid; w++) off += ws[w];\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        if (base + k < m) start[base + k] = v[k] + pre + off;\n"
        "    }\n"
        "    if (tid == 255u) bsum[bid] = off + pre + t;\n"
        "}\n"
        "\n"
        "// Exclusive scan of up to 4096 block sums in place (1024 threads x 4).\n"
        "kernel void vor_scan_b(device uint *bsum [[buffer(0)]],\n"
        "                       constant uint &nb [[buffer(1)]],\n"
        "                       uint tid [[thread_position_in_threadgroup]],\n"
        "                       uint sid [[simdgroup_index_in_threadgroup]],\n"
        "                       uint li [[thread_index_in_simdgroup]])\n"
        "{\n"
        "    threadgroup uint ws[32];\n"
        "    const uint base = tid * 4u;\n"
        "    uint v[4];\n"
        "    uint t = 0u;\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        const uint c = base + k < nb ? bsum[base + k] : 0u;\n"
        "        v[k] = t;\n"
        "        t += c;\n"
        "    }\n"
        "    const uint pre = simd_prefix_exclusive_sum(t);\n"
        "    if (li == 31u) ws[sid] = pre + t;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint off = 0u;\n"
        "    for (uint w = 0u; w < sid; w++) off += ws[w];\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        if (base + k < nb) bsum[base + k] = v[k] + pre + off;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void vor_scan_c(device uint *start [[buffer(0)]],\n"
        "                       device const uint *bsum [[buffer(1)]],\n"
        "                       constant uint2 &mn [[buffer(2)]],\n"
        "                       uint gid [[thread_position_in_grid]],\n"
        "                       uint gs [[threads_per_grid]])\n"
        "{\n"
        "    for (uint c = gid; c <= mn.x; c += gs) {\n"
        "        if (c == mn.x) {\n"
        "            start[c] = mn.y;\n"
        "        } else {\n"
        "            start[c] += bsum[c >> 10];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void vor_scatter(device const uint *cid [[buffer(0)]],\n"
        "                        device const uint *start [[buffer(1)]],\n"
        "                        device atomic_uint *cnt [[buffer(2)]],\n"
        "                        device uint *order [[buffer(3)]],\n"
        "                        constant VorP &p [[buffer(4)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gs [[threads_per_grid]])\n"
        "{\n"
        "    for (uint i = gid; i < p.n; i += gs) {\n"
        "        const uint c = cid[i];\n"
        "        const uint k = start[c] + atomic_fetch_sub_explicit(&cnt[c], 1u,\n"
        "                                                            memory_order_relaxed) - 1u;\n"
        "        order[k] = i;\n"
        "    }\n"
        "}\n"
        "\n"
        "inline void heap_sift(device uint *a, uint root, uint end)\n"
        "{\n"
        "    while (2u * root + 1u < end) {\n"
        "        uint ch = 2u * root + 1u;\n"
        "        if (ch + 1u < end && a[ch] < a[ch + 1u]) ch++;\n"
        "        if (a[root] < a[ch]) {\n"
        "            const uint t = a[root];\n"
        "            a[root] = a[ch];\n"
        "            a[ch] = t;\n"
        "            root = ch;\n"
        "        } else {\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Sorts each grid cell's sites by index (the CPU's stable counting order)\n"
        "// and gathers their positions and weights in grid order.\n"
        "kernel void vor_sort(device const uint *start [[buffer(0)]],\n"
        "                     device uint *order [[buffer(1)]],\n"
        "                     device const float *sites [[buffer(2)]],\n"
        "                     device const float *wts [[buffer(3)]],\n"
        "                     device float4 *pos [[buffer(4)]],\n"
        "                     constant VorP &p [[buffer(5)]],\n"
        "                     uint gid [[thread_position_in_grid]],\n"
        "                     uint gs [[threads_per_grid]])\n"
        "{\n"
        "    for (uint c = gid; c < p.ncell; c += gs) {\n"
        "        const uint s0 = start[c], s1 = start[c + 1u];\n"
        "        const uint m = s1 - s0;\n"
        "        device uint *a = order + s0;\n"
        "        if (m <= 24u) {\n"
        "            for (uint k = 1u; k < m; k++) {\n"
        "                const uint e = a[k];\n"
        "                uint j = k;\n"
        "                while (j > 0u && a[j - 1u] > e) {\n"
        "                    a[j] = a[j - 1u];\n"
        "                    j--;\n"
        "                }\n"
        "                a[j] = e;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint st = m / 2u; st-- > 0u;) heap_sift(a, st, m);\n"
        "            for (uint end = m - 1u; end > 0u; end--) {\n"
        "                const uint t = a[0];\n"
        "                a[0] = a[end];\n"
        "                a[end] = t;\n"
        "                heap_sift(a, 0u, end);\n"
        "            }\n"
        "        }\n"
        "        for (uint k = s0; k < s1; k++) {\n"
        "            const uint i = order[k];\n"
        "            const float w = (p.want & W_WEIGHTS) != 0u ? wts[i] : 0.0f;\n"
        "            pos[k] = float4(sites[3u * i], sites[3u * i + 1u], sites[3u * i + 2u], w);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// The cell clipper, shared by the private (fast) and device (big) tiers\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "template <uint P, uint T>\n"
        "struct CellL {\n"
        "    uint np, nt;\n"
        "    float r2;\n"
        "    float4 pn[P];\n"
        "    uint pid[P];\n"
        "    float farea[P];\n"
        "    uint mask[P * (P / 32u)];\n"
        "    uchar4 tr[T];\n"
        "    float vx[T], vy[T], vz[T];\n"
        "    ushort fbeg[P + 1u];\n"
        "    uchar fseq[3u * T];\n"
        "    uchar out[T], su[T], sw[T], st[T], parent[T], live[T];\n"
        "    uchar nxt[P], remap[P];\n"
        "};\n"
        "\n"
        "struct CellD {\n"
        "    uint np, nt;\n"
        "    float r2;\n"
        "    device float4 *pn;\n"
        "    device uint *pid;\n"
        "    device float *farea;\n"
        "    device uint *mask;\n"
        "    device uchar4 *tr;\n"
        "    device float *vx, *vy, *vz;\n"
        "    device ushort *fbeg;\n"
        "    device uchar *fseq;\n"
        "    device uchar *out, *su, *sw, *st, *parent, *live;\n"
        "    device uchar *nxt, *remap;\n"
        "};\n"
        "\n"
        "enum { CLIP_NONE = 0, CLIP_CUT = 1, CLIP_EMPTY = 2, CLIP_FAIL = 3 };\n"
        "\n"
        "inline float3 plane_vertex_raw(float4 A, float4 B, float4 C)\n"
        "{\n"
        "    const float bcx = B.y * C.z - B.z * C.y;\n"
        "    const float bcy = B.z * C.x - B.x * C.z;\n"
        "    const float bcz = B.x * C.y - B.y * C.x;\n"
        "    const float cax = C.y * A.z - C.z * A.y;\n"
        "    const float cay = C.z * A.x - C.x * A.z;\n"
        "    const float caz = C.x * A.y - C.y * A.x;\n"
        "    const float abx = A.y * B.z - A.z * B.y;\n"
        "    const float aby = A.z * B.x - A.x * B.z;\n"
        "    const float abz = A.x * B.y - A.y * B.x;\n"
        "    const float det = A.x * bcx + A.y * bcy + A.z * bcz;\n"
        "    return float3((A.w * bcx + B.w * cax + C.w * abx) / det,\n"
        "                  (A.w * bcy + B.w * cay + C.w * aby) / det,\n"
        "                  (A.w * bcz + B.w * caz + C.w * abz) / det);\n"
        "}\n"
        "\n"
        "inline float3 plane_vertex(float4 A, float4 B, float4 C)\n"
        "{\n"
        "    const float bcx = B.y * C.z - B.z * C.y;\n"
        "    const float bcy = B.z * C.x - B.x * C.z;\n"
        "    const float bcz = B.x * C.y - B.y * C.x;\n"
        "    const float det = A.x * bcx + A.y * bcy + A.z * bcz;\n"
        "    const float adet = fabs(det);\n"
        "    if (adet >= 1.0e-18f && adet <= 1.0e18f) {\n"
        "        const float cax = C.y * A.z - C.z * A.y;\n"
        "        const float cay = C.z * A.x - C.x * A.z;\n"
        "        const float caz = C.x * A.y - C.y * A.x;\n"
        "        const float abx = A.y * B.z - A.z * B.y;\n"
        "        const float aby = A.z * B.x - A.x * B.z;\n"
        "        const float abz = A.x * B.y - A.y * B.x;\n"
        "        const float3 v = float3((A.w * bcx + B.w * cax + C.w * abx) / det,\n"
        "                                (A.w * bcy + B.w * cay + C.w * aby) / det,\n"
        "                                (A.w * bcz + B.w * caz + C.w * abz) / det);\n"
        "        if (isfinite(v.x) && isfinite(v.y) && isfinite(v.z)) return v;\n"
        "    }\n"
        "    const float sa = max(fabs(A.x), max(fabs(A.y), fabs(A.z)));\n"
        "    const float sb = max(fabs(B.x), max(fabs(B.y), fabs(B.z)));\n"
        "    const float sc = max(fabs(C.x), max(fabs(C.y), fabs(C.z)));\n"
        "    if (sa > 0.0f && sb > 0.0f && sc > 0.0f) {\n"
        "        return plane_vertex_raw(A / sa, B / sb, C / sc);\n"
        "    }\n"
        "    return float3(NAN);\n"
        "}\n"
        "\n"
        "inline float norm3_safe(float x, float y, float z)\n"
        "{\n"
        "    const float s2 = x * x + y * y + z * z;\n"
        "    if (s2 >= 1.0e-30f && s2 <= 1.0e30f) return sqrt(s2);\n"
        "    const float m = max(fabs(x), max(fabs(y), fabs(z)));\n"
        "    if (!(m > 0.0f)) return 0.0f;\n"
        "    const float rx = x / m, ry = y / m, rz = z / m;\n"
        "    return m * sqrt(rx * rx + ry * ry + rz * rz);\n"
        "}\n"
        "\n"
        "template <uint P, uint T, class C>\n"
        "void cell_r2(thread C &c)\n"
        "{\n"
        "    float m = 0.0f;\n"
        "    for (uint t = 0u; t < c.nt; t++) {\n"
        "        const float r = c.vx[t] * c.vx[t] + c.vy[t] * c.vy[t] + c.vz[t] * c.vz[t];\n"
        "        if (!isfinite(r)) {\n"
        "            m = V_INF;\n"
        "            break;\n"
        "        }\n"
        "        m = r > m ? r : m;\n"
        "    }\n"
        "    c.r2 = m;\n"
        "}\n"
        "\n"
        "template <uint P, uint T, class C>\n"
        "void cell_init(thread C &c, float3 ps, constant VorP &p)\n"
        "{\n"
        "    float lo[3], hi[3];\n"
        "    const float q[3] = {ps.x, ps.y, ps.z};\n"
        "    for (uint a = 0u; a < 3u; a++) {\n"
        "        lo[a] = p.periodic != 0u ? 0.5f * p.L[a] : q[a];\n"
        "        hi[a] = p.periodic != 0u ? 0.5f * p.L[a] : p.L[a] - q[a];\n"
        "    }\n"
        "    c.np = 6u;\n"
        "    for (uint k = 0u; k < 6u; k++) {\n"
        "        const uint a = k >> 1;\n"
        "        float4 pl = float4(0.0f);\n"
        "        pl[a] = (k & 1u) != 0u ? 1.0f : -1.0f;\n"
        "        pl.w = (k & 1u) != 0u ? hi[a] : lo[a];\n"
        "        c.pn[k] = pl;\n"
        "        c.pid[k] = V_NONE;\n"
        "    }\n"
        "    c.nt = 8u;\n"
        "    for (uint t = 0u; t < 8u; t++) {\n"
        "        const uint sx = t & 1u, sy = (t >> 1) & 1u, sz = (t >> 2) & 1u;\n"
        "        const uchar X = uchar(sx), Y = uchar(2u + sy), Z = uchar(4u + sz);\n"
        "        const bool even_neg = ((3u - (sx + sy + sz)) & 1u) == 0u;\n"
        "        c.tr[t] = uchar4(X, even_neg ? Y : Z, even_neg ? Z : Y, 0u);\n"
        "        c.vx[t] = sx != 0u ? hi[0] : -lo[0];\n"
        "        c.vy[t] = sy != 0u ? hi[1] : -lo[1];\n"
        "        c.vz[t] = sz != 0u ? hi[2] : -lo[2];\n"
        "    }\n"
        "    cell_r2<P, T>(c);\n"
        "}\n"
        "\n"
        "template <uint P, uint T, class C>\n"
        "bool cell_compact(thread C &c)\n"
        "{\n"
        "    for (uint k = 0u; k < c.np; k++) c.remap[k] = 0xFFu;\n"
        "    for (uint t = 0u; t < c.nt; t++) {\n"
        "        for (uint k = 0u; k < 3u; k++) c.remap[c.tr[t][k]] = 0u;\n"
        "    }\n"
        "    uint m = 0u;\n"
        "    for (uint k = 0u; k < c.np; k++) {\n"
        "        if (c.remap[k] == 0xFFu) continue;\n"
        "        c.remap[k] = uchar(m);\n"
        "        if (m != k) {\n"
        "            c.pn[m] = c.pn[k];\n"
        "            c.pid[m] = c.pid[k];\n"
        "        }\n"
        "        m++;\n"
        "    }\n"
        "    if (m == c.np) return false;\n"
        "    for (uint t = 0u; t < c.nt; t++) {\n"
        "        const uchar4 e = c.tr[t];\n"
        "        c.tr[t] = uchar4(c.remap[e.x], c.remap[e.y], c.remap[e.z], 0u);\n"
        "    }\n"
        "    c.np = m;\n"
        "    return true;\n"
        "}\n"
        "\n"
        "template <uint P, uint T, class C>\n"
        "uint clip_boundary(thread C &c, thread uint &start)\n"
        "{\n"
        "    const uint W = P / 32u;\n"
        "    const uint nt = c.nt;\n"
        "    for (uint t = 0u; t < nt; t++) {\n"
        "        if (c.out[t] == 0u) continue;\n"
        "        for (uint e = 0u; e < 3u; e++) {\n"
        "            const uint a = c.tr[t][e];\n"
        "            for (uint w = 0u; w < W; w++) c.mask[a * W + w] = 0u;\n"
        "            c.nxt[a] = 0xFFu;\n"
        "        }\n"
        "    }\n"
        "    for (uint t = 0u; t < nt; t++) {\n"
        "        if (c.out[t] == 0u) continue;\n"
        "        for (uint e = 0u; e < 3u; e++) {\n"
        "            const uint a = c.tr[t][e], b = c.tr[t][(e + 1u) % 3u];\n"
        "            c.mask[a * W + (b >> 5)] |= 1u << (b & 31u);\n"
        "        }\n"
        "    }\n"
        "    uint nb = 0u;\n"
        "    uint s = 0xFFu;\n"
        "    for (uint t = 0u; t < nt; t++) {\n"
        "        if (c.out[t] == 0u) continue;\n"
        "        for (uint e = 0u; e < 3u; e++) {\n"
        "            const uint a = c.tr[t][e], b = c.tr[t][(e + 1u) % 3u];\n"
        "            if ((c.mask[b * W + (a >> 5)] & (1u << (a & 31u))) != 0u) continue;\n"
        "            c.nxt[a] = uchar(b);\n"
        "            s = a;\n"
        "            nb++;\n"
        "        }\n"
        "    }\n"
        "    if (nb < 3u) return 0u;\n"
        "    uint x = s;\n"
        "    uint len = 0u;\n"
        "    do {\n"
        "        const uint y = c.nxt[x];\n"
        "        if (y == 0xFFu || len >= nb) return 0u;\n"
        "        len++;\n"
        "        x = y;\n"
        "    } while (x != s);\n"
        "    if (len != nb) return 0u;\n"
        "    start = s;\n"
        "    return nb;\n"
        "}\n"
        "\n"
        "template <uint P, class C>\n"
        "inline bool edge_cut(thread C &c, uint a, uint b)\n"
        "{\n"
        "    return ((c.mask[a * (P / 32u) + (b >> 5)] >> (b & 31u)) & 1u) != 0u;\n"
        "}\n"
        "\n"
        "// Cuts each kept triangle whose three neighbours are all cut. The kept\n"
        "// vertices of a convex cell are connected, so while others are kept such a\n"
        "// vertex is an artefact of rounding. Returns the number cut, 0 when there\n"
        "// are none or when cutting them would leave nothing kept.\n"
        "template <uint P, uint T, class C>\n"
        "uint clip_islands(thread C &c, uint nrem)\n"
        "{\n"
        "    const uint W = P / 32u;\n"
        "    const uint nt = c.nt;\n"
        "    for (uint i = 0u; i < c.np * W; i++) c.mask[i] = 0u;\n"
        "    for (uint t = 0u; t < nt; t++) {\n"
        "        if (c.out[t] == 0u) continue;\n"
        "        for (uint e = 0u; e < 3u; e++) {\n"
        "            const uint a = c.tr[t][e], b = c.tr[t][(e + 1u) % 3u];\n"
        "            c.mask[a * W + (b >> 5)] |= 1u << (b & 31u);\n"
        "        }\n"
        "    }\n"
        "    uint n = 0u;\n"
        "    for (uint t = 0u; t < nt; t++) {\n"
        "        const uint a = c.tr[t][0], b = c.tr[t][1], e = c.tr[t][2];\n"
        "        if (c.out[t] == 0u && edge_cut<P>(c, b, a) && edge_cut<P>(c, e, b) &&\n"
        "            edge_cut<P>(c, a, e))\n"
        "            n++;\n"
        "    }\n"
        "    if (n == 0u || nrem + n >= nt) return 0u;\n"
        "    for (uint t = 0u; t < nt; t++) {\n"
        "        const uint a = c.tr[t][0], b = c.tr[t][1], e = c.tr[t][2];\n"
        "        if (c.out[t] == 0u && edge_cut<P>(c, b, a) && edge_cut<P>(c, e, b) &&\n"
        "            edge_cut<P>(c, a, e))\n"
        "            c.out[t] = 1u;\n"
        "    }\n"
        "    return n;\n"
        "}\n"
        "\n"
        "template <uint P, uint T, class C>\n"
        "int cell_clip(thread C &c, float4 pl, uint id)\n"
        "{\n"
        "    const uint nt = c.nt;\n"
        "    float tol = V_CUT_REL * sqrt((pl.x * pl.x + pl.y * pl.y + pl.z * pl.z) * c.r2);\n"
        "    uint nrem = 0u, nb = 0u, start = 0xFFu;\n"
        "    for (uint tries = 0u;; tries++) {\n"
        "        const float lim = pl.w + tol;\n"
        "        nrem = 0u;\n"
        "        for (uint t = 0u; t < nt; t++) {\n"
        "            const float s = pl.x * c.vx[t] + pl.y * c.vy[t] + pl.z * c.vz[t];\n"
        "            const uchar o = s > lim ? 1u : 0u;\n"
        "            c.out[t] = o;\n"
        "            nrem += o;\n"
        "        }\n"
        "        if (nrem == 0u) return CLIP_NONE;\n"
        "        if (nrem == nt) {\n"
        "            c.nt = 0u;\n"
        "            return CLIP_EMPTY;\n"
        "        }\n"
        "        if (c.np == P && !cell_compact<P, T>(c)) return CLIP_FAIL;\n"
        "        nb = clip_boundary<P, T>(c, start);\n"
        "        if (nb == 0u) {\n"
        "            const uint isl = clip_islands<P, T>(c, nrem);\n"
        "            if (isl != 0u) {\n"
        "                nrem += isl;\n"
        "                nb = clip_boundary<P, T>(c, start);\n"
        "            }\n"
        "        }\n"
        "        if (nb != 0u) break;\n"
        "        if (tries == V_CUT_RETRIES) return CLIP_FAIL;\n"
        "        tol *= V_CUT_STEP;\n"
        "    }\n"
        "    if (nt - nrem + nb > T) return CLIP_FAIL;\n"
        "    const uint k = c.np++;\n"
        "    c.pn[k] = pl;\n"
        "    c.pid[k] = id;\n"
        "    uint m = 0u;\n"
        "    for (uint t = 0u; t < nt; t++) {\n"
        "        if (c.out[t] != 0u) continue;\n"
        "        if (m != t) {\n"
        "            c.tr[m] = c.tr[t];\n"
        "            c.vx[m] = c.vx[t];\n"
        "            c.vy[m] = c.vy[t];\n"
        "            c.vz[m] = c.vz[t];\n"
        "        }\n"
        "        m++;\n"
        "    }\n"
        "    uint x = start;\n"
        "    do {\n"
        "        const uint y = c.nxt[x];\n"
        "        c.tr[m] = uchar4(uchar(x), uchar(y), uchar(k), 0u);\n"
        "        const float3 v = plane_vertex(c.pn[x], c.pn[y], c.pn[k]);\n"
        "        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z)) return CLIP_FAIL;\n"
        "        c.vx[m] = v.x;\n"
        "        c.vy[m] = v.y;\n"
        "        c.vz[m] = v.z;\n"
        "        m++;\n"
        "        x = y;\n"
        "    } while (x != start);\n"
        "    c.nt = m;\n"
        "    cell_r2<P, T>(c);\n"
        "    return CLIP_CUT;\n"
        "}\n"
        "\n"
        "inline bool stop_at(float d, float r2, float dpsi)\n"
        "{\n"
        "    const float R = sqrt(r2) * V_STOP_MARGIN;\n"
        "    if (!(d >= R)) return false;\n"
        "    return d * (d - 2.0f * R) + dpsi >= 0.0f;\n"
        "}\n"
        "\n"
        "inline bool ring_bound(const thread uint *c, float3 ps, uint r, constant VorP &p,\n"
        "                       thread float &dmin)\n"
        "{\n"
        "    float m = V_INF;\n"
        "    bool any = false;\n"
        "    const float q[3] = {ps.x, ps.y, ps.z};\n"
        "    for (uint a = 0u; a < 3u; a++) {\n"
        "        const int lo = int(c[a]) - int(r) + 1;\n"
        "        const int hi = int(c[a]) + int(r);\n"
        "        const float slack = V_BOX_SLACK * p.h[a];\n"
        "        if (p.periodic != 0u || lo > 0) {\n"
        "            const float d = q[a] - float(lo) * p.h[a] - slack;\n"
        "            m = d < m ? d : m;\n"
        "            any = true;\n"
        "        }\n"
        "        if (p.periodic != 0u || hi < int(p.g[a])) {\n"
        "            const float d = float(hi) * p.h[a] - q[a] - slack;\n"
        "            m = d < m ? d : m;\n"
        "            any = true;\n"
        "        }\n"
        "    }\n"
        "    dmin = m > 0.0f ? m : 0.0f;\n"
        "    return any;\n"
        "}\n"
        "\n"
        "inline int floor_div(int a, int b)\n"
        "{\n"
        "    const int q = a / b;\n"
        "    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;\n"
        "}\n"
        "\n"
        "struct GridRef {\n"
        "    device const uint *start;\n"
        "    device const uint *order;\n"
        "    device const float4 *pos;\n"
        "};\n"
        "\n"
        "template <uint P, uint T, class C>\n"
        "int visit_cell(thread C &c, uint i, float3 ps, float wi, float dpsi,\n"
        "               const thread uint *cc, int ox, int oy, int oz,\n"
        "               constant VorP &p, GridRef G)\n"
        "{\n"
        "    const int o[3] = {ox, oy, oz};\n"
        "    const float q3[3] = {ps.x, ps.y, ps.z};\n"
        "    uint q[3];\n"
        "    float sh[3];\n"
        "    float dist2 = 0.0f;\n"
        "    for (uint a = 0u; a < 3u; a++) {\n"
        "        const int cc_a = int(cc[a]) + o[a];\n"
        "        int s = 0;\n"
        "        if (p.periodic != 0u) {\n"
        "            s = floor_div(cc_a, int(p.g[a]));\n"
        "        } else if (cc_a < 0 || cc_a >= int(p.g[a])) {\n"
        "            return CLIP_NONE;\n"
        "        }\n"
        "        q[a] = uint(cc_a - s * int(p.g[a]));\n"
        "        sh[a] = float(s) * p.L[a];\n"
        "        const float slack = V_BOX_SLACK * p.h[a];\n"
        "        const float lo = float(q[a]) * p.h[a] + sh[a] - slack;\n"
        "        const float hi = float(q[a] + 1u) * p.h[a] + sh[a] + slack;\n"
        "        const float d = q3[a] < lo ? lo - q3[a] : (q3[a] > hi ? q3[a] - hi : 0.0f);\n"
        "        dist2 += d * d;\n"
        "    }\n"
        "    if ((ox != 0 || oy != 0 || oz != 0) && stop_at(sqrt(dist2), c.r2, dpsi)) {\n"
        "        return CLIP_NONE;\n"
        "    }\n"
        "    const uint cid = (q[2] * p.g[1] + q[1]) * p.g[0] + q[0];\n"
        "    const uint k1 = G.start[cid + 1u];\n"
        "    for (uint k = G.start[cid]; k < k1; k++) {\n"
        "        const uint j = G.order[k];\n"
        "        if (j == i) continue;\n"
        "        const float4 s = G.pos[k];\n"
        "        const float nx = (s.x - ps.x) + sh[0];\n"
        "        const float ny = (s.y - ps.y) + sh[1];\n"
        "        const float nz = (s.z - ps.z) + sh[2];\n"
        "        const float nn = nx * nx + ny * ny + nz * nz;\n"
        "        if (nn == 0.0f) {\n"
        "            const float dw = wi - s.w;\n"
        "            if (dw < 0.0f || (dw == 0.0f && j < i)) return CLIP_EMPTY;\n"
        "            continue;\n"
        "        }\n"
        "        const float d = 0.5f * (nn + (wi - s.w));\n"
        "        if (d > 0.0f && d * d >= nn * c.r2) continue;\n"
        "        const int r = cell_clip<P, T>(c, float4(nx, ny, nz, d), j);\n"
        "        if (r == CLIP_EMPTY || r == CLIP_FAIL) return r;\n"
        "    }\n"
        "    return CLIP_NONE;\n"
        "}\n"
        "\n"
        "template <uint P, uint T, class C>\n"
        "int cell_build(thread C &c, uint i, float3 ps, float wi, float psi_max,\n"
        "               constant VorP &p, GridRef G, constant char4 *ring)\n"
        "{\n"
        "    cell_init<P, T>(c, ps, p);\n"
        "    const uint cc[3] = {cell_of(ps.x, p.inv[0], p.g[0]), cell_of(ps.y, p.inv[1], p.g[1]),\n"
        "                        cell_of(ps.z, p.inv[2], p.g[2])};\n"
        "    const float dpsi = wi - psi_max;\n"
        "    for (uint r = 1u;; r++) {\n"
        "        if (r > 1u) {\n"
        "            if (!isfinite(c.r2) || r > V_MAX_RING) return CLIP_FAIL;\n"
        "            float dmin;\n"
        "            if (!ring_bound(cc, ps, r, p, dmin)) break;\n"
        "            if (stop_at(dmin, c.r2, dpsi)) break;\n"
        "        }\n"
        "        const int R = int(r);\n"
        "        const uint cells = r == 1u ? 27u : (r == 2u ? 98u\n"
        "                         : uint((2 * R + 1) * (2 * R + 1) * (2 * R + 1) -\n"
        "                                (2 * R - 1) * (2 * R - 1) * (2 * R - 1)));\n"
        "        const uint k0 = r == 1u ? 0u : 27u;\n"
        "        for (uint e = 0u; e < cells; e++) {\n"
        "            int ox, oy, oz;\n"
        "            if (r <= 2u) {\n"
        "                const char4 o = ring[k0 + e];\n"
        "                ox = o.x;\n"
        "                oy = o.y;\n"
        "                oz = o.z;\n"
        "            } else {\n"
        "                const uint side = uint(2 * R + 1);\n"
        "                const uint face = side * side;\n"
        "                if (e < face) {\n"
        "                    oz = -R;\n"
        "                    oy = int(e / side) - R;\n"
        "                    ox = int(e % side) - R;\n"
        "                } else if (e >= cells - face) {\n"
        "                    const uint f = e - (cells - face);\n"
        "                    oz = R;\n"
        "                    oy = int(f / side) - R;\n"
        "                    ox = int(f % side) - R;\n"
        "                } else {\n"
        "                    const uint f = e - face;\n"
        "                    const uint per = 4u * uint(2 * R);\n"
        "                    oz = int(f / per) - R + 1;\n"
        "                    const uint g = f % per;\n"
        "                    const uint side2 = uint(2 * R);\n"
        "                    if (g < side2) {\n"
        "                        oy = -R;\n"
        "                        ox = int(g) - R;\n"
        "                    } else if (g < 2u * side2) {\n"
        "                        ox = R;\n"
        "                        oy = int(g - side2) - R;\n"
        "                    } else if (g < 3u * side2) {\n"
        "                        oy = R;\n"
        "                        ox = R - int(g - 2u * side2);\n"
        "                    } else {\n"
        "                        ox = -R;\n"
        "                        oy = R - int(g - 3u * side2);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            const int st = visit_cell<P, T>(c, i, ps, wi, dpsi, cc, ox, oy, oz, p, G);\n"
        "            if (st == CLIP_EMPTY) {\n"
        "                c.nt = 0u;\n"
        "                return CLIP_EMPTY;\n"
        "            }\n"
        "            if (st == CLIP_FAIL) return CLIP_FAIL;\n"
        "        }\n"
        "    }\n"
        "    return c.nt > 0u ? CLIP_CUT : CLIP_EMPTY;\n"
        "}\n"
        "\n"
        "struct Res {\n"
        "    float vol, cx, cy, cz, area, mom;\n"
        "    uint nv, ne, nf, nn;\n"
        "    uint euler_bad;\n"
        "};\n"
        "\n"
        "template <uint P, uint T, class C>\n"
        "uchar uf_find(thread C &c, uchar a)\n"
        "{\n"
        "    while (c.parent[a] != a) {\n"
        "        c.parent[a] = c.parent[c.parent[a]];\n"
        "        a = c.parent[a];\n"
        "    }\n"
        "    return a;\n"
        "}\n"
        "\n"
        "// Faces, integrals, counts and (want_table) the neighbour table of a cell.\n"
        "template <uint P, uint T, class C>\n"
        "uint cell_finish(thread C &c, thread Res &res, device uint *nb, device float *na,\n"
        "                 device float *nh, uint mx, bool want_table)\n"
        "{\n"
        "    res.vol = res.cx = res.cy = res.cz = res.area = res.mom = 0.0f;\n"
        "    res.nv = res.ne = res.nf = res.nn = 0u;\n"
        "    res.euler_bad = 0u;\n"
        "    const uint nt = c.nt, np = c.np;\n"
        "    if (nt == 0u) return 0u;\n"
        "    for (uint f = 0u; f <= np; f++) c.fbeg[f] = 0u;\n"
        "    for (uint t = 0u; t < nt; t++) {\n"
        "        for (uint k = 0u; k < 3u; k++) c.fbeg[c.tr[t][k] + 1u]++;\n"
        "    }\n"
        "    for (uint f = 0u; f < np; f++) c.fbeg[f + 1u] = ushort(c.fbeg[f + 1u] + c.fbeg[f]);\n"
        "    const float tol2 = c.r2 * (V_MERGE_REL * V_MERGE_REL);\n"
        "    for (uint t = 0u; t < nt; t++) c.parent[t] = uchar(t);\n"
        "    bool merged = false;\n"
        "    for (uint f = 0u; f < np; f++) {\n"
        "        const uint s0 = c.fbeg[f], m = c.fbeg[f + 1u] - s0;\n"
        "        if (m == 0u) continue;\n"
        "        if (m < 3u) return V_RG;\n"
        "        uint q = 0u;\n"
        "        for (uint t = 0u; t < nt; t++) {\n"
        "            const uchar4 e = c.tr[t];\n"
        "            for (uint k = 0u; k < 3u; k++) {\n"
        "                if (e[k] != f) continue;\n"
        "                c.su[q] = e[(k + 1u) % 3u];\n"
        "                c.sw[q] = e[(k + 2u) % 3u];\n"
        "                c.st[q] = uchar(t);\n"
        "                q++;\n"
        "            }\n"
        "        }\n"
        "        uint cur = 0u;\n"
        "        for (uint kk = 0u; kk < m; kk++) {\n"
        "            c.fseq[s0 + kk] = c.st[cur];\n"
        "            uint nx = 0xFFu;\n"
        "            const uchar want = c.sw[cur];\n"
        "            for (uint j = 0u; j < m; j++) {\n"
        "                if (c.su[j] == want) {\n"
        "                    nx = j;\n"
        "                    break;\n"
        "                }\n"
        "            }\n"
        "            if (nx == 0xFFu) return V_RG;\n"
        "            cur = nx;\n"
        "        }\n"
        "        if (cur != 0u) return V_RG;\n"
        "        for (uint kk = 0u; kk < m; kk++) {\n"
        "            const uchar a = c.fseq[s0 + kk], b = c.fseq[s0 + (kk + 1u) % m];\n"
        "            const float dx = c.vx[a] - c.vx[b], dy = c.vy[a] - c.vy[b],\n"
        "                        dz = c.vz[a] - c.vz[b];\n"
        "            if (dx * dx + dy * dy + dz * dz <= tol2) {\n"
        "                const uchar ra = uf_find<P, T>(c, a), rb = uf_find<P, T>(c, b);\n"
        "                if (ra != rb) c.parent[ra > rb ? ra : rb] = ra < rb ? ra : rb;\n"
        "                merged = true;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint nf = 0u, trans_sum = 0u, nn = 0u;\n"
        "    for (uint t = 0u; t < nt; t++) c.live[t] = 0u;\n"
        "    float vol6 = 0.0f, cx = 0.0f, cy = 0.0f, cz = 0.0f, mom = 0.0f, area = 0.0f;\n"
        "    for (uint f = 0u; f < np; f++) {\n"
        "        c.farea[f] = -1.0f;\n"
        "        const uint s0 = c.fbeg[f], m = c.fbeg[f + 1u] - s0;\n"
        "        if (m == 0u) continue;\n"
        "        const uchar t0 = c.fseq[s0];\n"
        "        const float ax = c.vx[t0], ay = c.vy[t0], az = c.vz[t0];\n"
        "        float sx = 0.0f, sy = 0.0f, sz = 0.0f;\n"
        "        for (uint k = 1u; k + 1u < m; k++) {\n"
        "            const uchar tb = c.fseq[s0 + k], tc = c.fseq[s0 + k + 1u];\n"
        "            const float bx = c.vx[tb], by = c.vy[tb], bz = c.vz[tb];\n"
        "            const float qx = c.vx[tc], qy = c.vy[tc], qz = c.vz[tc];\n"
        "            const float ux = bx - ax, uy = by - ay, uz = bz - az;\n"
        "            const float vx = qx - ax, vy = qy - ay, vz = qz - az;\n"
        "            sx += uy * vz - uz * vy;\n"
        "            sy += uz * vx - ux * vz;\n"
        "            sz += ux * vy - uy * vx;\n"
        "            const float v6 = ax * (by * qz - bz * qy) + ay * (bz * qx - bx * qz) +\n"
        "                             az * (bx * qy - by * qx);\n"
        "            vol6 += v6;\n"
        "            cx += v6 * (ax + bx + qx);\n"
        "            cy += v6 * (ay + by + qy);\n"
        "            cz += v6 * (az + bz + qz);\n"
        "            mom += v6 * (ax * ax + ay * ay + az * az + bx * bx + by * by +\n"
        "                         bz * bz + qx * qx + qy * qy + qz * qz + ax * bx +\n"
        "                         ay * by + az * bz + bx * qx + by * qy + bz * qz +\n"
        "                         qx * ax + qy * ay + qz * az);\n"
        "        }\n"
        "        const float fa = 0.5f * norm3_safe(sx, sy, sz);\n"
        "        area += fa;\n"
        "        uint trans = m;\n"
        "        if (merged) {\n"
        "            trans = 0u;\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                const uchar ra = uf_find<P, T>(c, c.fseq[s0 + k]);\n"
        "                const uchar rb = uf_find<P, T>(c, c.fseq[s0 + (k + 1u) % m]);\n"
        "                trans += ra != rb ? 1u : 0u;\n"
        "            }\n"
        "        }\n"
        "        if (trans < 3u) continue;\n"
        "        nf++;\n"
        "        trans_sum += trans;\n"
        "        for (uint k = 0u; k < m; k++) c.live[uf_find<P, T>(c, c.fseq[s0 + k])] = 1u;\n"
        "        if (c.pid[f] == V_NONE) continue;\n"
        "        c.farea[f] = fa;\n"
        "        nn++;\n"
        "    }\n"
        "    if (!isfinite(vol6)) return V_NF;\n"
        "    // A sliver whose float volume is zero or negative is an empty cell.\n"
        "    if (!(vol6 / 6.0f > 0.0f)) {\n"
        "        res.nv = res.ne = res.nf = res.nn = 0u;\n"
        "        res.area = res.mom = 0.0f;\n"
        "        return 0u;\n"
        "    }\n"
        "    if (want_table) {\n"
        "        if (nn > mx) return V_RG;\n"
        "        // Rows ascending by neighbour, ties in face order.\n"
        "        uint prev_id = 0u, prev_f = 0u;\n"
        "        bool first = true;\n"
        "        for (uint s = 0u; s < nn; s++) {\n"
        "            uint bf = 0xFFFFFFFFu, bid = 0u;\n"
        "            for (uint f = 0u; f < np; f++) {\n"
        "                if (!(c.farea[f] >= 0.0f)) continue;\n"
        "                const uint id = c.pid[f];\n"
        "                const bool after = first || id > prev_id || (id == prev_id && f > prev_f);\n"
        "                if (!after) continue;\n"
        "                if (bf == 0xFFFFFFFFu || id < bid) {\n"
        "                    bf = f;\n"
        "                    bid = id;\n"
        "                }\n"
        "            }\n"
        "            first = false;\n"
        "            prev_id = bid;\n"
        "            prev_f = bf;\n"
        "            const float4 pl = c.pn[bf];\n"
        "            const float len = norm3_safe(pl.x, pl.y, pl.z);\n"
        "            if (nb) nb[s] = bid;\n"
        "            if (na) na[s] = c.farea[bf];\n"
        "            if (nh) nh[s] = c.farea[bf] / (2.0f * len);\n"
        "        }\n"
        "    }\n"
        "    uint nv = 0u;\n"
        "    for (uint t = 0u; t < nt; t++) nv += c.live[t];\n"
        "    res.vol = vol6 / 6.0f;\n"
        "    if (vol6 > 0.0f) {\n"
        "        res.cx = cx / (4.0f * vol6);\n"
        "        res.cy = cy / (4.0f * vol6);\n"
        "        res.cz = cz / (4.0f * vol6);\n"
        "    }\n"
        "    res.mom = mom / 60.0f;\n"
        "    res.area = area;\n"
        "    res.nv = nv;\n"
        "    res.ne = trans_sum / 2u;\n"
        "    res.nf = nf;\n"
        "    res.nn = nn;\n"
        "    res.euler_bad = ((trans_sum & 1u) != 0u || int(nv) - int(res.ne) + int(nf) != 2) ? 1u : 0u;\n"
        "    return 0u;\n"
        "}\n"
        "\n"
        "struct CellOut {\n"
        "    device float *vol;\n"
        "    device float *cen;\n"
        "    device float *area;\n"
        "    device float *mom;\n"
        "    device uint *topo;\n"
        "    device uint *nbr;\n"
        "    device float *narea;\n"
        "    device float *nhess;\n"
        "    device float4 *stats;\n"
        "    device float *cloc;\n"
        "};\n"
        "\n"
        "inline uint store_cell(constant VorP &p, CellOut O, uint i, float3 ps,\n"
        "                       thread const Res &r, bool nonempty, uint fl,\n"
        "                       device atomic_uint *acc, uint tb)\n"
        "{\n"
        "    const float cl[3] = {r.cx, r.cy, r.cz};\n"
        "    const float q[3] = {ps.x, ps.y, ps.z};\n"
        "    if (!isfinite(r.vol) || !isfinite(r.cx) || !isfinite(r.cy) ||\n"
        "        !isfinite(r.cz) || !isfinite(r.area) || !isfinite(r.mom)) {\n"
        "        fl |= V_NF;\n"
        "    }\n"
        "    O.vol[tb + i] = r.vol;\n"
        "    if ((p.want & W_CLOC) != 0u) {\n"
        "        for (uint a = 0u; a < 3u; a++) O.cloc[3u * i + a] = cl[a];\n"
        "    }\n"
        "    if ((p.want & W_CEN) != 0u) {\n"
        "        for (uint a = 0u; a < 3u; a++) {\n"
        "            float v = q[a] + cl[a];\n"
        "            if (p.periodic != 0u) {\n"
        "                v -= p.L[a] * floor(v / p.L[a]);\n"
        "                if (!(v < p.L[a])) v = 0.0f;\n"
        "            }\n"
        "            O.cen[3u * i + a] = v;\n"
        "        }\n"
        "    }\n"
        "    if ((p.want & W_AREA) != 0u) O.area[i] = r.area;\n"
        "    if ((p.want & W_MOM) != 0u) O.mom[i] = r.mom;\n"
        "    if ((p.want & W_TOPO) != 0u) {\n"
        "        O.topo[4u * i] = r.nv;\n"
        "        O.topo[4u * i + 1u] = r.ne;\n"
        "        O.topo[4u * i + 2u] = r.nf;\n"
        "        O.topo[4u * i + 3u] = r.nn;\n"
        "    }\n"
        "    if ((p.want & W_STATS) != 0u) {\n"
        "        const uint code = r.nf | ((nonempty && r.euler_bad != 0u) ? 0x10000u : 0u);\n"
        "        O.stats[i] = float4(r.vol, r.area, r.mom, as_type<float>(code));\n"
        "    }\n"
        "    if (r.vol == 0.0f && (p.want & W_SDOT) == 0u) {\n"
        "        atomic_fetch_add_explicit(&acc[A_EMPTY], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    return fl;\n"
        "}\n"
        "\n"
        "template <uint P, uint T, class C>\n"
        "void cell_run(thread C &c, uint i, constant VorP &p, GridRef G,\n"
        "              device const float *sites, device const float *wts,\n"
        "              constant char4 *ring, device atomic_uint *acc, CellOut O,\n"
        "              uint tb, bool big, device uint *ovf)\n"
        "{\n"
        "    const float3 ps = float3(sites[3u * i], sites[3u * i + 1u], sites[3u * i + 2u]);\n"
        "    const bool hw = (p.want & W_WEIGHTS) != 0u;\n"
        "    const float wi = hw ? wts[i] : 0.0f;\n"
        "    const float psi_max = hw ? fkey_dec(atomic_load_explicit(&acc[A_PSI], memory_order_relaxed)) : 0.0f;\n"
        "    const int st = cell_build<P, T>(c, i, ps, wi, psi_max, p, G, ring);\n"
        "    if (st == CLIP_FAIL && !big) {\n"
        "        const uint q = atomic_fetch_add_explicit(&acc[A_OVF], 1u, memory_order_relaxed);\n"
        "        ovf[q] = i;\n"
        "        return;\n"
        "    }\n"
        "    const uint mx = (p.want & W_SDOT) != 0u ? V_K : p.max_nbr;\n"
        "    device uint *nb = nullptr;\n"
        "    device float *na = nullptr;\n"
        "    device float *nh = nullptr;\n"
        "    const size_t row = (size_t(tb) + i) * mx;\n"
        "    if ((p.want & W_NBR) != 0u) {\n"
        "        nb = O.nbr + row;\n"
        "        for (uint e = 0u; e < mx; e++) nb[e] = V_NONE;\n"
        "    }\n"
        "    if ((p.want & W_NAREA) != 0u) {\n"
        "        na = O.narea + row;\n"
        "        for (uint e = 0u; e < mx; e++) na[e] = 0.0f;\n"
        "    }\n"
        "    if ((p.want & W_NHESS) != 0u) {\n"
        "        nh = O.nhess + row;\n"
        "        for (uint e = 0u; e < mx; e++) nh[e] = 0.0f;\n"
        "    }\n"
        "    Res r;\n"
        "    uint fl = 0u;\n"
        "    if (st == CLIP_FAIL) {\n"
        "        fl = V_RG;\n"
        "        r.vol = r.cx = r.cy = r.cz = r.area = r.mom = 0.0f;\n"
        "        r.nv = r.ne = r.nf = r.nn = 0u;\n"
        "        r.euler_bad = 0u;\n"
        "    } else {\n"
        "        const bool want = mx > 0u && (nb || na || nh);\n"
        "        fl = cell_finish<P, T>(c, r, nb, na, nh, mx, want);\n"
        "    }\n"
        "    fl = store_cell(p, O, i, ps, r, c.nt > 0u, fl, acc, tb);\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&acc[p.fword], fl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "#define VC_FAST_P 64u\n"
        "#define VC_FAST_T 96u\n"
        "#define VC_BIG_P 128u\n"
        "#define VC_BIG_T 252u\n"
        "\n"
        "#define CELL_ARGS                                                              \\\n"
        "    device const float *sites [[buffer(0)]],                                   \\\n"
        "    device const float *wts [[buffer(1)]],                                     \\\n"
        "    device const uint *gstart [[buffer(2)]],                                   \\\n"
        "    device const uint *gorder [[buffer(3)]],                                   \\\n"
        "    device const float4 *gpos [[buffer(4)]],                                   \\\n"
        "    constant VorP &p [[buffer(5)]],                                            \\\n"
        "    constant char4 *ring [[buffer(6)]],                                        \\\n"
        "    device atomic_uint *acc [[buffer(7)]],                                     \\\n"
        "    device uint *ovf [[buffer(8)]],                                            \\\n"
        "    device float *o_vol [[buffer(9)]],                                         \\\n"
        "    device float *o_cen [[buffer(10)]],                                        \\\n"
        "    device float *o_area [[buffer(11)]],                                       \\\n"
        "    device float *o_mom [[buffer(12)]],                                        \\\n"
        "    device uint *o_topo [[buffer(13)]],                                        \\\n"
        "    device uint *o_nbr [[buffer(14)]],                                         \\\n"
        "    device float *o_narea [[buffer(15)]],                                      \\\n"
        "    device float *o_nhess [[buffer(16)]],                                      \\\n"
        "    device float4 *o_stats [[buffer(17)]],                                     \\\n"
        "    device float *o_cloc [[buffer(18)]],                                       \\\n"
        "    device const uint *ctl [[buffer(19)]]\n"
        "\n"
        "inline CellOut cell_out(device float *o_vol, device float *o_cen,\n"
        "                        device float *o_area, device float *o_mom,\n"
        "                        device uint *o_topo, device uint *o_nbr,\n"
        "                        device float *o_narea, device float *o_nhess,\n"
        "                        device float4 *o_stats, device float *o_cloc)\n"
        "{\n"
        "    CellOut O;\n"
        "    O.vol = o_vol;\n"
        "    O.cen = o_cen;\n"
        "    O.area = o_area;\n"
        "    O.mom = o_mom;\n"
        "    O.topo = o_topo;\n"
        "    O.nbr = o_nbr;\n"
        "    O.narea = o_narea;\n"
        "    O.nhess = o_nhess;\n"
        "    O.stats = o_stats;\n"
        "    O.cloc = o_cloc;\n"
        "    return O;\n"
        "}\n"
        "\n"
        "// Table base of the SDOT cells pass: the buffer half not holding the\n"
        "// current weights' cells.\n"
        "inline uint sdot_base(constant VorP &p, device const uint *ctl)\n"
        "{\n"
        "    return (p.want & W_SDOT) != 0u ? (ctl[C_CUR] ^ 1u) * p.n : 0u;\n"
        "}\n"
        "\n"
        "kernel void vor_cells_fast(CELL_ARGS, uint k [[thread_position_in_grid]])\n"
        "{\n"
        "    if (k >= p.n) return;\n"
        "    if (atomic_load_explicit(&acc[A_FIN], memory_order_relaxed) != 0u) return;\n"
        "    const uint i = gorder[k];\n"
        "    if (i >= p.split) return;\n"
        "    GridRef G = {gstart, gorder, gpos};\n"
        "    CellL<VC_FAST_P, VC_FAST_T> c;\n"
        "    const CellOut O = cell_out(o_vol, o_cen, o_area, o_mom, o_topo, o_nbr,\n"
        "                               o_narea, o_nhess, o_stats, o_cloc);\n"
        "    cell_run<VC_FAST_P, VC_FAST_T>(c, i, p, G, sites, wts, ring, acc, O,\n"
        "                                   sdot_base(p, ctl), false, ovf);\n"
        "}\n"
        "\n"
        "#define BIG_SLOT_BYTES 12288u\n"
        "\n"
        "kernel void vor_cells_big(CELL_ARGS,\n"
        "                          device uchar *scratch [[buffer(20)]],\n"
        "                          uint t [[thread_position_in_grid]])\n"
        "{\n"
        "    if (t >= p.slots) return;\n"
        "    if (atomic_load_explicit(&acc[A_FIN], memory_order_relaxed) != 0u) return;\n"
        "    const uint count = atomic_load_explicit(&acc[A_OVF], memory_order_relaxed);\n"
        "    if (t >= count) return;\n"
        "    device uchar *b = scratch + size_t(t) * BIG_SLOT_BYTES;\n"
        "    const uint P = VC_BIG_P, T = VC_BIG_T;\n"
        "    CellD c;\n"
        "    c.pn = (device float4 *)b;\n"
        "    b += P * 16u;\n"
        "    c.pid = (device uint *)b;\n"
        "    b += P * 4u;\n"
        "    c.farea = (device float *)b;\n"
        "    b += P * 4u;\n"
        "    c.mask = (device uint *)b;\n"
        "    b += P * (P / 32u) * 4u;\n"
        "    c.tr = (device uchar4 *)b;\n"
        "    b += T * 4u;\n"
        "    c.vx = (device float *)b;\n"
        "    b += T * 4u;\n"
        "    c.vy = (device float *)b;\n"
        "    b += T * 4u;\n"
        "    c.vz = (device float *)b;\n"
        "    b += T * 4u;\n"
        "    c.fbeg = (device ushort *)b;\n"
        "    b += (P + 2u) * 2u;\n"
        "    c.fseq = b;\n"
        "    b += 3u * T;\n"
        "    c.out = b;\n"
        "    b += T;\n"
        "    c.su = b;\n"
        "    b += T;\n"
        "    c.sw = b;\n"
        "    b += T;\n"
        "    c.st = b;\n"
        "    b += T;\n"
        "    c.parent = b;\n"
        "    b += T;\n"
        "    c.live = b;\n"
        "    b += T;\n"
        "    c.nxt = b;\n"
        "    b += P;\n"
        "    c.remap = b;\n"
        "    GridRef G = {gstart, gorder, gpos};\n"
        "    const CellOut O = cell_out(o_vol, o_cen, o_area, o_mom, o_topo, o_nbr,\n"
        "                               o_narea, o_nhess, o_stats, o_cloc);\n"
        "    const uint tb = sdot_base(p, ctl);\n"
        "    for (uint q = t; q < count; q += p.slots) {\n"
        "        cell_run<VC_BIG_P, VC_BIG_T>(c, ovf[q], p, G, sites, wts, ring, acc, O,\n"
        "                                     tb, true, ovf);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Deterministic reductions (two-sum per threadgroup, fixed tree)\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "// Cell totals: per group [V hi, lo, A hi, lo, M hi, lo, min V, max V,\n"
        "// sum nF, max nF, Euler failures, 0].\n"
        "kernel void vor_stats_part(device const float4 *st [[buffer(0)]],\n"
        "                           device float *part [[buffer(1)]],\n"
        "                           constant uint &m [[buffer(2)]],\n"
        "                           uint tid [[thread_position_in_threadgroup]],\n"
        "                           uint bid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    threadgroup float2 sv[V_TG], sa[V_TG], sm[V_TG];\n"
        "    threadgroup float mn[V_TG], mxv[V_TG];\n"
        "    threadgroup uint snf[V_TG], mnf[V_TG], seb[V_TG];\n"
        "    const uint i = bid * V_TG + tid;\n"
        "    if (i < m) {\n"
        "        const float4 v = st[i];\n"
        "        const uint code = as_type<uint>(v.w);\n"
        "        sv[tid] = float2(v.x, 0.0f);\n"
        "        sa[tid] = float2(v.y, 0.0f);\n"
        "        sm[tid] = float2(v.z, 0.0f);\n"
        "        mn[tid] = v.x;\n"
        "        mxv[tid] = v.x;\n"
        "        snf[tid] = code & 0xFFFFu;\n"
        "        mnf[tid] = code & 0xFFFFu;\n"
        "        seb[tid] = (code >> 16) & 1u;\n"
        "    } else {\n"
        "        sv[tid] = sa[tid] = sm[tid] = float2(0.0f);\n"
        "        mn[tid] = V_INF;\n"
        "        mxv[tid] = -V_INF;\n"
        "        snf[tid] = mnf[tid] = seb[tid] = 0u;\n"
        "    }\n"
        "    for (uint s = V_TG / 2u; s > 0u; s >>= 1) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < s) {\n"
        "            sv[tid] = ts_merge(sv[tid], sv[tid + s]);\n"
        "            sa[tid] = ts_merge(sa[tid], sa[tid + s]);\n"
        "            sm[tid] = ts_merge(sm[tid], sm[tid + s]);\n"
        "            mn[tid] = min(mn[tid], mn[tid + s]);\n"
        "            mxv[tid] = max(mxv[tid], mxv[tid + s]);\n"
        "            snf[tid] += snf[tid + s];\n"
        "            mnf[tid] = max(mnf[tid], mnf[tid + s]);\n"
        "            seb[tid] += seb[tid + s];\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        device float *o = part + 12u * bid;\n"
        "        o[0] = sv[0].x;\n"
        "        o[1] = sv[0].y;\n"
        "        o[2] = sa[0].x;\n"
        "        o[3] = sa[0].y;\n"
        "        o[4] = sm[0].x;\n"
        "        o[5] = sm[0].y;\n"
        "        o[6] = mn[0];\n"
        "        o[7] = mxv[0];\n"
        "        o[8] = as_type<float>(snf[0]);\n"
        "        o[9] = as_type<float>(mnf[0]);\n"
        "        o[10] = as_type<float>(seb[0]);\n"
        "        o[11] = 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Sum of x[0..m) per group as (hi, lo).\n"
        "kernel void vor_sum_part(device const float *x [[buffer(0)]],\n"
        "                         device float2 *part [[buffer(1)]],\n"
        "                         constant uint &m [[buffer(2)]],\n"
        "                         uint tid [[thread_position_in_threadgroup]],\n"
        "                         uint bid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    threadgroup float2 s[V_TG];\n"
        "    const uint i = bid * V_TG + tid;\n"
        "    s[tid] = float2(i < m ? x[i] : 0.0f, 0.0f);\n"
        "    for (uint h = V_TG / 2u; h > 0u; h >>= 1) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < h) s[tid] = ts_merge(s[tid], s[tid + h]);\n"
        "    }\n"
        "    if (tid == 0u) part[bid] = s[0];\n"
        "}\n"
        "\n"
        "// Folds ng (hi, lo) partials into dst[slot] with one threadgroup.\n"
        "kernel void vor_sum_final(device const float2 *part [[buffer(0)]],\n"
        "                          device float2 *dst [[buffer(1)]],\n"
        "                          constant uint2 &q [[buffer(2)]],\n"
        "                          uint tid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float2 s[V_TG];\n"
        "    float2 a = float2(0.0f);\n"
        "    for (uint g = tid; g < q.x; g += V_TG) a = ts_merge(a, part[g]);\n"
        "    s[tid] = a;\n"
        "    for (uint h = V_TG / 2u; h > 0u; h >>= 1) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < h) s[tid] = ts_merge(s[tid], s[tid + h]);\n"
        "    }\n"
        "    if (tid == 0u) dst[q.y] = s[0];\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Lloyd step and the summary\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "kernel void vor_cvt_step(device float *s [[buffer(0)]],\n"
        "                         device const float *cl [[buffer(1)]],\n"
        "                         constant VorP &p [[buffer(2)]],\n"
        "                         constant float &omega [[buffer(3)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint gs [[threads_per_grid]])\n"
        "{\n"
        "    for (uint q = gid; q < 3u * p.n; q += gs) {\n"
        "        const uint a = q % 3u;\n"
        "        const float L = p.L[a];\n"
        "        float v = s[q] + omega * cl[q];\n"
        "        if (p.periodic != 0u) {\n"
        "            v -= L * floor(v / L);\n"
        "            if (!(v < L) || v < 0.0f) v = 0.0f;\n"
        "        } else {\n"
        "            v = v < 0.0f ? 0.0f : (v > L ? L : v);\n"
        "        }\n"
        "        s[q] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Energy history entries (hi, lo) to float.\n"
        "kernel void vor_energy_out(device const float2 *eh [[buffer(0)]],\n"
        "                           device float *e [[buffer(1)]],\n"
        "                           constant uint &m [[buffer(2)]],\n"
        "                           uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid < m) e[gid] = eh[gid].x + eh[gid].y;\n"
        "}\n"
        "\n"
        "// summary (optional): [0] items, [1] 0, [2] status code, [3] iterations,\n"
        "// [4] residual bits, [5] events, [6] cg iterations, [7] 0. raw (optional)\n"
        "// gets the summary, the acc words and the SDOT control words.\n"
        "kernel void vor_finalize(device const uint *acc [[buffer(0)]],\n"
        "                         device uint *sum [[buffer(1)]],\n"
        "                         constant uint4 &q [[buffer(2)]],\n"
        "                         device const uint *ctl [[buffer(3)]],\n"
        "                         device uint *raw [[buffer(4)]])\n"
        "{\n"
        "    const uint fin = acc[A_FIN], fout = acc[A_FOUT];\n"
        "    const uint f = fin != 0u ? fin : fout;\n"
        "    uint code = 0u;\n"
        "    if ((f & V_NF) != 0u) {\n"
        "        code = 1u;\n"
        "    } else if ((f & V_RG) != 0u) {\n"
        "        code = 2u;\n"
        "    }\n"
        "    uint s[8] = {q.x, 0u, code, 0u, 0u, 0u, 0u, 0u};\n"
        "    if (q.z == 1u) {\n"
        "        s[5] = acc[A_EMPTY];\n"
        "    } else if (q.z == 2u) {\n"
        "        s[3] = q.w;\n"
        "    } else if (q.z == 3u) {\n"
        "        if (fin == 0u) s[2] = ctl[C_STAT];\n"
        "        s[3] = ctl[C_IT];\n"
        "        s[4] = ctl[C_RR];\n"
        "        s[5] = ctl[C_CONV];\n"
        "        s[6] = ctl[C_CGT];\n"
        "    }\n"
        "    if ((q.y & 1u) != 0u) {\n"
        "        for (uint k = 0u; k < 8u; k++) sum[k] = s[k];\n"
        "    }\n"
        "    if ((q.y & 2u) != 0u) {\n"
        "        for (uint k = 0u; k < 8u; k++) raw[k] = s[k];\n"
        "        for (uint k = 0u; k < A_WORDS; k++) raw[8u + k] = acc[k];\n"
        "        if (q.z == 3u) {\n"
        "            for (uint k = 0u; k < C_WORDS; k++) raw[16u + k] = ctl[k];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Records: three (hi, lo) sums and two minima, folded in a fixed order\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "struct Rec {\n"
        "    float2 a, b, c;\n"
        "    float m0, m1;\n"
        "};\n"
        "\n"
        "inline Rec rec_zero()\n"
        "{\n"
        "    Rec r;\n"
        "    r.a = r.b = r.c = float2(0.0f);\n"
        "    r.m0 = r.m1 = V_INF;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "inline Rec rec_merge(Rec x, Rec y)\n"
        "{\n"
        "    x.a = ts_merge(x.a, y.a);\n"
        "    x.b = ts_merge(x.b, y.b);\n"
        "    x.c = ts_merge(x.c, y.c);\n"
        "    x.m0 = min(x.m0, y.m0);\n"
        "    x.m1 = min(x.m1, y.m1);\n"
        "    return x;\n"
        "}\n"
        "\n"
        "inline Rec rec_reduce(threadgroup Rec *sh, Rec v, uint tid)\n"
        "{\n"
        "    sh[tid] = v;\n"
        "    for (uint h = V_TG / 2u; h > 0u; h >>= 1) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < h) sh[tid] = rec_merge(sh[tid], sh[tid + h]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return sh[0];\n"
        "}\n"
        "\n"
        "inline Rec rec_fold(device const Rec *part, uint ng, threadgroup Rec *sh, uint tid)\n"
        "{\n"
        "    Rec a = rec_zero();\n"
        "    for (uint g = tid; g < ng; g += V_TG) a = rec_merge(a, part[g]);\n"
        "    return rec_reduce(sh, a, tid);\n"
        "}\n"
        "\n"
        "kernel void vor_mass_part(device const float *m [[buffer(0)]],\n"
        "                          device Rec *part [[buffer(1)]],\n"
        "                          constant float4 &q [[buffer(2)]],\n"
        "                          device atomic_uint *acc [[buffer(3)]],\n"
        "                          uint i [[thread_position_in_grid]],\n"
        "                          uint tid [[thread_position_in_threadgroup]],\n"
        "                          uint bid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    threadgroup Rec sh[V_TG];\n"
        "    Rec r = rec_zero();\n"
        "    const uint n = as_type<uint>(q.x);\n"
        "    if (i < n) {\n"
        "        const float v = m[i];\n"
        "        uint fl = 0u;\n"
        "        if (!isfinite(v)) {\n"
        "            fl = V_NF;\n"
        "        } else {\n"
        "            if (!(v >= q.y)) fl = V_RG;\n"
        "            r.a = float2(v, 0.0f);\n"
        "        }\n"
        "        if (fl != 0u) atomic_fetch_or_explicit(&acc[A_FIN], fl, memory_order_relaxed);\n"
        "    }\n"
        "    const Rec red = rec_reduce(sh, r, tid);\n"
        "    if (tid == 0u) part[bid] = red;\n"
        "}\n"
        "\n"
        "kernel void vor_mass_fold(device const Rec *part [[buffer(0)]],\n"
        "                          constant float4 &q [[buffer(1)]],\n"
        "                          device atomic_uint *acc [[buffer(2)]],\n"
        "                          uint tid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup Rec sh[V_TG];\n"
        "    const Rec r = rec_fold(part, as_type<uint>(q.x), sh, tid);\n"
        "    if (tid != 0u) return;\n"
        "    const float s = r.a.x + r.a.y;\n"
        "    if (fabs(s - q.y) > q.z * q.y) atomic_fetch_or_explicit(&acc[A_FIN], V_RG, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void vor_rec_fold(device const Rec *part [[buffer(0)]],\n"
        "                         device Rec *dst [[buffer(1)]],\n"
        "                         constant uint2 &q [[buffer(2)]],\n"
        "                         uint tid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup Rec sh[V_TG];\n"
        "    const Rec r = rec_fold(part, q.x, sh, tid);\n"
        "    if (tid == 0u) dst[q.y] = r;\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Semi-discrete optimal transport: damped Newton with Jacobi PCG, every\n"
        "// step gated on the device through indirect dispatch counts\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "struct SdP {\n"
        "    uint n;\n"
        "    uint ntg;\n"
        "    float tol;\n"
        "    float cg_tol;\n"
        "    uint ncells_tg;\n"
        "    uint nbig_tg;\n"
        "    uint step;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "inline float cf(device const uint *ctl, uint k) { return as_type<float>(ctl[k]); }\n"
        "inline void cset(device uint *ctl, uint k, float v) { ctl[k] = as_type<uint>(v); }\n"
        "\n"
        "inline void sd_args(device const uint *ctl, device uint *args, constant SdP &q)\n"
        "{\n"
        "    const bool act = ctl[C_ACTIVE] != 0u, cg = ctl[C_CG] != 0u, tr = ctl[C_TRIAL] != 0u;\n"
        "    const uint v[S_COUNT] = {act ? q.ntg : 0u, act ? 1u : 0u, cg ? q.ntg : 0u,\n"
        "                             cg ? 1u : 0u, tr ? q.ntg : 0u, tr ? 1u : 0u,\n"
        "                             tr ? q.ncells_tg : 0u, tr ? q.nbig_tg : 0u};\n"
        "    for (uint s = 0u; s < S_COUNT; s++) {\n"
        "        args[3u * s] = v[s];\n"
        "        args[3u * s + 1u] = 1u;\n"
        "        args[3u * s + 2u] = 1u;\n"
        "    }\n"
        "}\n"
        "\n"
        "#define SD_ARGS                                                                \\\n"
        "    device const float *mass [[buffer(0)]],                                    \\\n"
        "    device float *psi [[buffer(1)]],                                           \\\n"
        "    device float *dl [[buffer(2)]],                                            \\\n"
        "    device float *rv [[buffer(3)]],                                            \\\n"
        "    device float *zv [[buffer(4)]],                                            \\\n"
        "    device float *pv [[buffer(5)]],                                            \\\n"
        "    device float *qv [[buffer(6)]],                                            \\\n"
        "    device float *dg [[buffer(7)]],                                            \\\n"
        "    device const float *vv [[buffer(8)]],                                      \\\n"
        "    device const uint *nbt [[buffer(9)]],                                      \\\n"
        "    device const float *hst [[buffer(10)]],                                    \\\n"
        "    device uint *ctl [[buffer(11)]],                                           \\\n"
        "    device uint *args [[buffer(12)]],                                          \\\n"
        "    device Rec *part [[buffer(13)]],                                           \\\n"
        "    constant SdP &q [[buffer(14)]],                                            \\\n"
        "    device atomic_uint *acc [[buffer(15)]],                                    \\\n"
        "    device float *wio [[buffer(16)]],                                          \\\n"
        "    device float *vout [[buffer(17)]],                                         \\\n"
        "    uint i [[thread_position_in_grid]],                                        \\\n"
        "    uint tid [[thread_position_in_threadgroup]],                               \\\n"
        "    uint bid [[threadgroup_position_in_grid]]\n"
        "\n"
        "#define SD_UNUSED                                                              \\\n"
        "    (void)mass; (void)psi; (void)dl; (void)rv; (void)zv; (void)pv; (void)qv;  \\\n"
        "    (void)dg; (void)vv; (void)nbt; (void)hst; (void)ctl; (void)args;           \\\n"
        "    (void)part; (void)q; (void)acc; (void)wio; (void)vout; (void)i; (void)tid; \\\n"
        "    (void)bid\n"
        "\n"
        "#define SD_PART(r)                                                             \\\n"
        "    threadgroup Rec sh_[V_TG];                                                 \\\n"
        "    const Rec red_ = rec_reduce(sh_, (r), tid);                                \\\n"
        "    if (tid == 0u) part[bid] = red_\n"
        "\n"
        "#define SD_FOLD(r)                                                             \\\n"
        "    threadgroup Rec sh_[V_TG];                                                 \\\n"
        "    const Rec r = rec_fold(part, q.ntg, sh_, tid)\n"
        "\n"
        "// op 0: mean of the starting weights.\n"
        "kernel void sd_k0(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    Rec r = rec_zero();\n"
        "    if (i < q.n) r.a = float2(wio[i], 0.0f);\n"
        "    SD_PART(r);\n"
        "}\n"
        "\n"
        "kernel void sd_k1(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    SD_FOLD(r);\n"
        "    if (tid != 0u) return;\n"
        "    for (uint k = 0u; k < C_WORDS; k++) ctl[k] = 0u;\n"
        "    ctl[C_CUR] = 1u;\n"
        "    cset(ctl, C_MEAN, (r.a.x + r.a.y) / float(q.n));\n"
        "    atomic_store_explicit(&acc[A_PSI], 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&acc[A_OVF], 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&acc[A_TFL], 0u, memory_order_relaxed);\n"
        "    sd_args(ctl, args, q);\n"
        "}\n"
        "\n"
        "kernel void sd_k2(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    if (i >= q.n) return;\n"
        "    psi[i] = wio[i] - cf(ctl, C_MEAN);\n"
        "    dl[i] = 0.0f;\n"
        "}\n"
        "\n"
        "// Weights of the next cells pass: psi (mode 0) or psi + step dl (mode 1),\n"
        "// in site order and in grid order, and the largest of them.\n"
        "kernel void sd_setw(device const float *psi [[buffer(0)]],\n"
        "                    device const float *dl [[buffer(1)]],\n"
        "                    device float *wf [[buffer(2)]],\n"
        "                    device float4 *pos [[buffer(3)]],\n"
        "                    device const uint *order [[buffer(4)]],\n"
        "                    device const uint *ctl [[buffer(5)]],\n"
        "                    device atomic_uint *acc [[buffer(6)]],\n"
        "                    constant uint2 &q [[buffer(7)]],\n"
        "                    uint k [[thread_position_in_grid]])\n"
        "{\n"
        "    if (k >= q.x) return;\n"
        "    const uint i = order[k];\n"
        "    float w = psi[i];\n"
        "    if (q.y != 0u) w = psi[i] + cf(ctl, C_STEP) * dl[i];\n"
        "    wf[i] = w;\n"
        "    pos[k].w = w;\n"
        "    if (isfinite(w)) atomic_fetch_max_explicit(&acc[A_PSI], fkey(w), memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// After the first cells pass (half 0): residuals, the smallest volume.\n"
        "kernel void sd_k3(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    Rec r = rec_zero();\n"
        "    if (i < q.n) {\n"
        "        const float v = vv[i], m = mass[i];\n"
        "        const float e = v - m;\n"
        "        r.a = float2(fabs(e), 0.0f);\n"
        "        r.b = float2(e * e, 0.0f);\n"
        "        r.c = float2(m * m, 0.0f);\n"
        "        r.m0 = v;\n"
        "        r.m1 = m;\n"
        "    }\n"
        "    SD_PART(r);\n"
        "}\n"
        "\n"
        "kernel void sd_k4(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    SD_FOLD(r);\n"
        "    if (tid != 0u) return;\n"
        "    const uint fin = atomic_load_explicit(&acc[A_FIN], memory_order_relaxed);\n"
        "    const uint fo = atomic_load_explicit(&acc[A_FOUT], memory_order_relaxed);\n"
        "    uint st = 0u;\n"
        "    if ((fo & V_NF) != 0u) {\n"
        "        st = 1u;\n"
        "    } else if ((fo & V_RG) != 0u || !(r.m0 > 0.0f)) {\n"
        "        st = 2u;\n"
        "    }\n"
        "    ctl[C_STAT] = st;\n"
        "    cset(ctl, C_EPS0, 0.5f * min(r.m0, r.m1));\n"
        "    cset(ctl, C_L1, r.a.x + r.a.y);\n"
        "    cset(ctl, C_L2, r.b.x + r.b.y);\n"
        "    cset(ctl, C_NUN, sqrt(r.c.x + r.c.y));\n"
        "    ctl[C_CUR] = 0u;\n"
        "    ctl[C_ACTIVE] = (fin == 0u && st == 0u) ? 1u : 0u;\n"
        "    sd_args(ctl, args, q);\n"
        "}\n"
        "\n"
        "// Newton step head: convergence test.\n"
        "kernel void sd_k5(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    if (i != 0u) return;\n"
        "    if (q.tol > 0.0f && sqrt(cf(ctl, C_L2)) <= q.tol * cf(ctl, C_NUN)) {\n"
        "        ctl[C_CONV] = 1u;\n"
        "        ctl[C_ACTIVE] = 0u;\n"
        "    }\n"
        "    ctl[C_ACC] = 0u;\n"
        "    sd_args(ctl, args, q);\n"
        "}\n"
        "\n"
        "// Applies the accepted step, then r = nu - V, the Jacobi diagonal.\n"
        "kernel void sd_k6(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    Rec r = rec_zero();\n"
        "    if (i < q.n) {\n"
        "        psi[i] = psi[i] + cf(ctl, C_PEND) * dl[i];\n"
        "        dl[i] = 0.0f;\n"
        "        const size_t base = (size_t(ctl[C_CUR]) * q.n + i) * V_K;\n"
        "        float s = 0.0f;\n"
        "        for (uint e = 0u; e < V_K && nbt[base + e] != V_NONE; e++) s += hst[base + e];\n"
        "        dg[i] = s > 0.0f ? s : 1.0f;\n"
        "        const float res = mass[i] - vv[size_t(ctl[C_CUR]) * q.n + i];\n"
        "        rv[i] = res;\n"
        "        r.a = float2(res, 0.0f);\n"
        "    }\n"
        "    SD_PART(r);\n"
        "}\n"
        "\n"
        "kernel void sd_k7(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    SD_FOLD(r);\n"
        "    if (tid != 0u) return;\n"
        "    cset(ctl, C_MEAN, (r.a.x + r.a.y) / float(q.n));\n"
        "    cset(ctl, C_PEND, 0.0f);\n"
        "}\n"
        "\n"
        "kernel void sd_k8(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    Rec r = rec_zero();\n"
        "    if (i < q.n) {\n"
        "        const float res = rv[i] - cf(ctl, C_MEAN);\n"
        "        rv[i] = res;\n"
        "        const float z = res / dg[i];\n"
        "        zv[i] = z;\n"
        "        pv[i] = z;\n"
        "        r.a = float2(res * res, 0.0f);\n"
        "        r.b = float2(res * z, 0.0f);\n"
        "    }\n"
        "    SD_PART(r);\n"
        "}\n"
        "\n"
        "kernel void sd_k9(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    SD_FOLD(r);\n"
        "    if (tid != 0u) return;\n"
        "    const float bn = sqrt(r.a.x + r.a.y);\n"
        "    const float rz = r.b.x + r.b.y;\n"
        "    cset(ctl, C_BN, bn);\n"
        "    cset(ctl, C_RZ, rz);\n"
        "    ctl[C_CG] = (ctl[C_ACTIVE] != 0u && bn > 0.0f && rz > 0.0f) ? 1u : 0u;\n"
        "    sd_args(ctl, args, q);\n"
        "}\n"
        "\n"
        "// CG: q = H p and p . q.\n"
        "kernel void sd_c0(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    Rec r = rec_zero();\n"
        "    if (i < q.n) {\n"
        "        const size_t base = (size_t(ctl[C_CUR]) * q.n + i) * V_K;\n"
        "        const float pi = pv[i];\n"
        "        float s = 0.0f;\n"
        "        for (uint e = 0u; e < V_K; e++) {\n"
        "            const uint j = nbt[base + e];\n"
        "            if (j == V_NONE) break;\n"
        "            s += hst[base + e] * (pi - pv[j]);\n"
        "        }\n"
        "        qv[i] = s;\n"
        "        r.a = float2(pi * s, 0.0f);\n"
        "    }\n"
        "    SD_PART(r);\n"
        "}\n"
        "\n"
        "kernel void sd_c1(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    SD_FOLD(r);\n"
        "    if (tid != 0u) return;\n"
        "    const float pq = r.a.x + r.a.y;\n"
        "    const float al = cf(ctl, C_RZ) / pq;\n"
        "    if (!(pq > 0.0f) || !isfinite(al)) {\n"
        "        ctl[C_CG] = 0u;\n"
        "    } else {\n"
        "        cset(ctl, C_ALPHA, al);\n"
        "    }\n"
        "    sd_args(ctl, args, q);\n"
        "}\n"
        "\n"
        "kernel void sd_c2(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    Rec r = rec_zero();\n"
        "    if (i < q.n) {\n"
        "        const float al = cf(ctl, C_ALPHA);\n"
        "        dl[i] = dl[i] + al * pv[i];\n"
        "        const float res = rv[i] - al * qv[i];\n"
        "        rv[i] = res;\n"
        "        const float z = res / dg[i];\n"
        "        zv[i] = z;\n"
        "        r.a = float2(res * res, 0.0f);\n"
        "        r.b = float2(res * z, 0.0f);\n"
        "    }\n"
        "    SD_PART(r);\n"
        "}\n"
        "\n"
        "kernel void sd_c3(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    SD_FOLD(r);\n"
        "    if (tid != 0u) return;\n"
        "    ctl[C_CGT] = ctl[C_CGT] + 1u;\n"
        "    if (sqrt(r.a.x + r.a.y) <= q.cg_tol * cf(ctl, C_BN)) {\n"
        "        ctl[C_CG] = 0u;\n"
        "    } else {\n"
        "        const float rz2 = r.b.x + r.b.y;\n"
        "        const float be = rz2 / cf(ctl, C_RZ);\n"
        "        if (!(rz2 > 0.0f) || !isfinite(be)) {\n"
        "            ctl[C_CG] = 0u;\n"
        "        } else {\n"
        "            cset(ctl, C_BETA, be);\n"
        "            cset(ctl, C_RZ, rz2);\n"
        "        }\n"
        "    }\n"
        "    sd_args(ctl, args, q);\n"
        "}\n"
        "\n"
        "kernel void sd_c4(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    if (i < q.n) pv[i] = zv[i] + cf(ctl, C_BETA) * pv[i];\n"
        "}\n"
        "\n"
        "// Zero mean of the Newton direction.\n"
        "kernel void sd_k10(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    Rec r = rec_zero();\n"
        "    if (i < q.n) r.a = float2(dl[i], 0.0f);\n"
        "    SD_PART(r);\n"
        "}\n"
        "\n"
        "kernel void sd_k11(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    SD_FOLD(r);\n"
        "    if (tid == 0u) cset(ctl, C_MEAN, (r.a.x + r.a.y) / float(q.n));\n"
        "}\n"
        "\n"
        "kernel void sd_k12(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    if (i < q.n) dl[i] = dl[i] - cf(ctl, C_MEAN);\n"
        "}\n"
        "\n"
        "// Trial q.step: step length 2^-step unless a step was accepted.\n"
        "kernel void sd_t0(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    if (i != 0u) return;\n"
        "    ctl[C_TRIAL] = (ctl[C_ACTIVE] != 0u && ctl[C_ACC] == 0u) ? 1u : 0u;\n"
        "    cset(ctl, C_STEP, ldexp(1.0f, -int(q.step)));\n"
        "    atomic_store_explicit(&acc[A_PSI], 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&acc[A_OVF], 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&acc[A_TFL], 0u, memory_order_relaxed);\n"
        "    sd_args(ctl, args, q);\n"
        "}\n"
        "\n"
        "kernel void sd_t1(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    Rec r = rec_zero();\n"
        "    if (i < q.n) {\n"
        "        const float v = vv[size_t(ctl[C_CUR] ^ 1u) * q.n + i];\n"
        "        const float e = v - mass[i];\n"
        "        r.a = float2(fabs(e), 0.0f);\n"
        "        r.b = float2(e * e, 0.0f);\n"
        "        r.m0 = v;\n"
        "    }\n"
        "    SD_PART(r);\n"
        "}\n"
        "\n"
        "kernel void sd_t2(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    SD_FOLD(r);\n"
        "    if (tid != 0u) return;\n"
        "    const uint fl = atomic_load_explicit(&acc[A_TFL], memory_order_relaxed);\n"
        "    if ((fl & V_NF) != 0u) {\n"
        "        ctl[C_STAT] = 1u;\n"
        "        ctl[C_ACTIVE] = 0u;\n"
        "        ctl[C_TRIAL] = 0u;\n"
        "    } else if (fl == 0u) {\n"
        "        const float t1 = r.a.x + r.a.y, step = cf(ctl, C_STEP);\n"
        "        if (r.m0 >= cf(ctl, C_EPS0) && t1 <= (1.0f - 0.5f * step) * cf(ctl, C_L1)) {\n"
        "            cset(ctl, C_PEND, step);\n"
        "            cset(ctl, C_L1, t1);\n"
        "            cset(ctl, C_L2, r.b.x + r.b.y);\n"
        "            ctl[C_CUR] = ctl[C_CUR] ^ 1u;\n"
        "            ctl[C_ACC] = 1u;\n"
        "            ctl[C_TRIAL] = 0u;\n"
        "        }\n"
        "    }\n"
        "    sd_args(ctl, args, q);\n"
        "}\n"
        "\n"
        "// Newton step tail.\n"
        "kernel void sd_k13(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    if (i != 0u) return;\n"
        "    ctl[C_IT] = ctl[C_IT] + 1u;\n"
        "    if (ctl[C_ACC] == 0u) ctl[C_ACTIVE] = 0u;\n"
        "    ctl[C_TRIAL] = 0u;\n"
        "    ctl[C_CG] = 0u;\n"
        "    sd_args(ctl, args, q);\n"
        "}\n"
        "\n"
        "// Final weights: pending step, zero mean, outputs and their sums.\n"
        "kernel void sd_f0(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    Rec r = rec_zero();\n"
        "    if (i < q.n) {\n"
        "        const float v = psi[i] + cf(ctl, C_PEND) * dl[i];\n"
        "        psi[i] = v;\n"
        "        r.a = float2(v, 0.0f);\n"
        "    }\n"
        "    SD_PART(r);\n"
        "}\n"
        "\n"
        "kernel void sd_f1(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    SD_FOLD(r);\n"
        "    if (tid != 0u) return;\n"
        "    cset(ctl, C_MEAN, (r.a.x + r.a.y) / float(q.n));\n"
        "    cset(ctl, C_PEND, 0.0f);\n"
        "}\n"
        "\n"
        "kernel void sd_f2(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    Rec r = rec_zero();\n"
        "    if (i < q.n) {\n"
        "        const float w = psi[i] - cf(ctl, C_MEAN);\n"
        "        wio[i] = w;\n"
        "        const float v = vv[size_t(ctl[C_CUR]) * q.n + i];\n"
        "        if (q.pad != 0u) vout[i] = v;\n"
        "        r.a = float2(w, 0.0f);\n"
        "        r.b = float2(v, 0.0f);\n"
        "        r.m0 = -(fabs(v - mass[i]) / mass[i]);\n"
        "    }\n"
        "    SD_PART(r);\n"
        "}\n"
        "\n"
        "kernel void sd_f3(SD_ARGS)\n"
        "{\n"
        "    SD_UNUSED;\n"
        "    SD_FOLD(r);\n"
        "    if (tid != 0u) return;\n"
        "    const float l2 = cf(ctl, C_L2), nun = cf(ctl, C_NUN);\n"
        "    if (q.tol > 0.0f && ctl[C_CONV] == 0u && sqrt(l2) <= q.tol * nun) ctl[C_CONV] = 1u;\n"
        "    cset(ctl, C_RR, nun > 0.0f ? sqrt(l2) / nun : 0.0f);\n"
        "    cset(ctl, C_SP, r.a.x + r.a.y);\n"
        "    cset(ctl, C_VS, r.b.x + r.b.y);\n"
        "    cset(ctl, C_WORST, -r.m0);\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Exact distance transform: rows along x, then lower envelopes of parabolas\n"
        "// along y and along z. The envelope stack of a column lives in the dist\n"
        "// plane of that column (rows 0..m-1), which the column's own write-back\n"
        "// overwrites only behind the stack top.\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "inline ulong edt_w(constant EdtP &e, uint a)\n"
        "{\n"
        "    return ulong(e.w[2u * a]) | (ulong(e.w[2u * a + 1u]) << 32);\n"
        "}\n"
        "\n"
        "inline float edt_f32(ulong d2, int e)\n"
        "{\n"
        "    if (d2 == 0ul) return 0.0f;\n"
        "    const int b = 63 - int(clz(d2));\n"
        "    ulong mant;\n"
        "    int top = b;\n"
        "    if (b <= 23) {\n"
        "        mant = d2 << uint(23 - b);\n"
        "    } else {\n"
        "        const uint sh = uint(b - 23);\n"
        "        mant = d2 >> sh;\n"
        "        const ulong rem = d2 & ((1ul << sh) - 1ul);\n"
        "        const ulong hb = 1ul << (sh - 1u);\n"
        "        if (rem > hb || (rem == hb && (mant & 1ul) != 0ul)) mant++;\n"
        "        if (mant == (1ul << 24)) {\n"
        "            mant >>= 1;\n"
        "            top++;\n"
        "        }\n"
        "    }\n"
        "    const int be = top - e + 127;\n"
        "    if (be >= 255) return V_INF;\n"
        "    if (be <= 0) return 0.0f;\n"
        "    return as_type<float>((uint(be) << 23) | uint(mant & 0x7FFFFFul));\n"
        "}\n"
        "\n"
        "// Smallest y with F(y, u) < F(y, i) (as the CPU computes it), capped at n.\n"
        "inline uint edt_sep(ulong fi, ulong fu, ulong W, uint i, uint u, uint n)\n"
        "{\n"
        "    const long num = long(fu) - long(fi) + long(W) * (long(u) * long(u) - long(i) * long(i));\n"
        "    const long den = 2l * long(W) * long(u - i);\n"
        "    if (num >= 0l && num >= long(n - 1u) * den) return n;\n"
        "    const long an = num < 0l ? -num : num;\n"
        "    long q0 = long(floor(float(an) / float(den)));\n"
        "    if (q0 < 0l) q0 = 0l;\n"
        "    while (q0 > 0l && q0 * den > an) q0--;\n"
        "    while ((q0 + 1l) * den <= an) q0++;\n"
        "    if (num < 0l) q0 = -q0;\n"
        "    const long q = q0 + 1l;\n"
        "    return q >= long(n) ? n : uint(q);\n"
        "}\n"
        "\n"
        "kernel void vor_edt_x(device const uchar *mask [[buffer(0)]],\n"
        "                      device uint *index [[buffer(1)]],\n"
        "                      constant EdtP &e [[buffer(2)]],\n"
        "                      device atomic_uint *acc [[buffer(3)]],\n"
        "                      uint gid [[thread_position_in_grid]],\n"
        "                      uint gs [[threads_per_grid]])\n"
        "{\n"
        "    const uint rows = (e.hi - e.lo) * e.ny;\n"
        "    uint feat = 0u;\n"
        "    for (uint r = gid; r < rows; r += gs) {\n"
        "        const size_t base = (size_t(e.lo) * e.ny + r) * e.nx;\n"
        "        int last = -1;\n"
        "        for (uint x = 0u; x < e.nx; x++) {\n"
        "            if (mask[base + x] != 0u) {\n"
        "                last = int(x);\n"
        "                feat++;\n"
        "            }\n"
        "            index[base + x] = last < 0 ? V_NONE : uint(last);\n"
        "        }\n"
        "        int next = -1;\n"
        "        for (uint xi = e.nx; xi-- > 0u;) {\n"
        "            if (mask[base + xi] != 0u) next = int(xi);\n"
        "            const uint lv = index[base + xi];\n"
        "            int best = lv == V_NONE ? -1 : int(lv);\n"
        "            if (next >= 0 && (best < 0 || next - int(xi) < int(xi) - best)) best = next;\n"
        "            index[base + xi] = best < 0 ? 0x8000u : uint(ushort(short(best - int(xi))));\n"
        "        }\n"
        "    }\n"
        "    if (feat != 0u) atomic_fetch_add_explicit(&acc[A_FEAT], feat, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "inline ulong edt_fy(device const uint *index, size_t at, ulong Wx)\n"
        "{\n"
        "    const long dx = long(short(ushort(index[at] & 0xFFFFu)));\n"
        "    return ulong(dx * dx) * Wx;\n"
        "}\n"
        "\n"
        "kernel void vor_edt_y(device uint *index [[buffer(0)]],\n"
        "                      device uint *tmp [[buffer(1)]],\n"
        "                      constant EdtP &e [[buffer(2)]],\n"
        "                      uint gid [[thread_position_in_grid]],\n"
        "                      uint gs [[threads_per_grid]])\n"
        "{\n"
        "    const ulong Wx = edt_w(e, 0u), Wy = edt_w(e, 1u);\n"
        "    const uint cols = (e.hi - e.lo) * e.nx;\n"
        "    const uint ny = e.ny;\n"
        "    const size_t st = e.nx;\n"
        "    for (uint c = gid; c < cols; c += gs) {\n"
        "        const uint z = e.lo + c / e.nx, x = c % e.nx;\n"
        "        const size_t base = size_t(z) * ny * e.nx + x;\n"
        "        int k = -1;\n"
        "        uint sk = 0u, tk = 0u;\n"
        "        ulong fk = 0ul;\n"
        "        for (uint q = 0u; q < ny; q++) {\n"
        "            const uint v = index[base + q * st] & 0xFFFFu;\n"
        "            if (v == 0x8000u) continue;\n"
        "            const long dx = long(short(ushort(v)));\n"
        "            const ulong fq = ulong(dx * dx) * Wx;\n"
        "            while (k >= 0) {\n"
        "                const ulong ds = tk > sk ? ulong(tk - sk) : ulong(sk - tk);\n"
        "                const ulong a = fk + Wy * ds * ds;\n"
        "                const ulong dq = tk > q ? ulong(tk - q) : ulong(q - tk);\n"
        "                const ulong b = fq + Wy * dq * dq;\n"
        "                if (a > b) {\n"
        "                    k--;\n"
        "                    if (k >= 0) {\n"
        "                        const uint ee = tmp[base + size_t(k) * st];\n"
        "                        sk = ee & 0xFFFFu;\n"
        "                        tk = ee >> 16;\n"
        "                        fk = edt_fy(index, base + sk * st, Wx);\n"
        "                    }\n"
        "                } else {\n"
        "                    break;\n"
        "                }\n"
        "            }\n"
        "            if (k < 0) {\n"
        "                k = 0;\n"
        "                sk = q;\n"
        "                tk = 0u;\n"
        "                fk = fq;\n"
        "                tmp[base] = q;\n"
        "            } else {\n"
        "                const uint w = edt_sep(fk, fq, Wy, sk, q, ny);\n"
        "                if (w < ny) {\n"
        "                    k++;\n"
        "                    sk = q;\n"
        "                    tk = w;\n"
        "                    fk = fq;\n"
        "                    tmp[base + size_t(k) * st] = q | (w << 16);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        for (uint y = ny; y-- > 0u;) {\n"
        "            uint outv = V_NONE;\n"
        "            if (k >= 0) {\n"
        "                while (tk > y) {\n"
        "                    k--;\n"
        "                    const uint ee = tmp[base + size_t(k) * st];\n"
        "                    sk = ee & 0xFFFFu;\n"
        "                    tk = ee >> 16;\n"
        "                }\n"
        "                outv = sk | ((index[base + sk * st] & 0xFFFFu) << 16);\n"
        "            }\n"
        "            tmp[base + y * st] = outv;\n"
        "        }\n"
        "        for (uint y = 0u; y < ny; y++) {\n"
        "            const uint tv = tmp[base + y * st];\n"
        "            index[base + y * st] =\n"
        "                tv == V_NONE ? 0x8000u\n"
        "                             : ((tv >> 16) | (uint(ushort(short(int(tv & 0xFFFFu) - int(y)))) << 16));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "inline ulong edt_fz(device const uint *index, size_t at, ulong Wx, ulong Wy)\n"
        "{\n"
        "    const uint v = index[at];\n"
        "    const long dx = long(short(ushort(v & 0xFFFFu)));\n"
        "    const long dy = long(short(ushort(v >> 16)));\n"
        "    return ulong(dx * dx) * Wx + ulong(dy * dy) * Wy;\n"
        "}\n"
        "\n"
        "kernel void vor_edt_z(device uint *index [[buffer(0)]],\n"
        "                      device uint *tmp [[buffer(1)]],\n"
        "                      constant EdtP &e [[buffer(2)]],\n"
        "                      uint gid [[thread_position_in_grid]],\n"
        "                      uint gs [[threads_per_grid]])\n"
        "{\n"
        "    const ulong Wx = edt_w(e, 0u), Wy = edt_w(e, 1u), Wz = edt_w(e, 2u);\n"
        "    const uint nx = e.nx, ny = e.ny, nz = e.nz;\n"
        "    const uint cols = (e.hi - e.lo) * nx;\n"
        "    const size_t st = size_t(nx) * ny;\n"
        "    for (uint c = gid; c < cols; c += gs) {\n"
        "        const uint y = e.lo + c / nx, x = c % nx;\n"
        "        const size_t base = size_t(y) * nx + x;\n"
        "        int k = -1;\n"
        "        uint sk = 0u, tk = 0u;\n"
        "        ulong fk = 0ul;\n"
        "        for (uint q = 0u; q < nz; q++) {\n"
        "            const uint v = index[base + q * st];\n"
        "            if ((v & 0xFFFFu) == 0x8000u) continue;\n"
        "            const ulong fq = edt_fz(index, base + q * st, Wx, Wy);\n"
        "            while (k >= 0) {\n"
        "                const ulong ds = tk > sk ? ulong(tk - sk) : ulong(sk - tk);\n"
        "                const ulong a = fk + Wz * ds * ds;\n"
        "                const ulong dq = tk > q ? ulong(tk - q) : ulong(q - tk);\n"
        "                const ulong b = fq + Wz * dq * dq;\n"
        "                if (a > b) {\n"
        "                    k--;\n"
        "                    if (k >= 0) {\n"
        "                        const uint ee = tmp[base + size_t(k) * st];\n"
        "                        sk = ee & 0xFFFFu;\n"
        "                        tk = ee >> 16;\n"
        "                        fk = edt_fz(index, base + sk * st, Wx, Wy);\n"
        "                    }\n"
        "                } else {\n"
        "                    break;\n"
        "                }\n"
        "            }\n"
        "            if (k < 0) {\n"
        "                k = 0;\n"
        "                sk = q;\n"
        "                tk = 0u;\n"
        "                fk = fq;\n"
        "                tmp[base] = q;\n"
        "            } else {\n"
        "                const uint w = edt_sep(fk, fq, Wz, sk, q, nz);\n"
        "                if (w < nz) {\n"
        "                    k++;\n"
        "                    sk = q;\n"
        "                    tk = w;\n"
        "                    fk = fq;\n"
        "                    tmp[base + size_t(k) * st] = q | (w << 16);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        for (uint z = nz; z-- > 0u;) {\n"
        "            uint outv = V_NONE;\n"
        "            if (k >= 0) {\n"
        "                while (tk > z) {\n"
        "                    k--;\n"
        "                    const uint ee = tmp[base + size_t(k) * st];\n"
        "                    sk = ee & 0xFFFFu;\n"
        "                    tk = ee >> 16;\n"
        "                }\n"
        "                const uint v = index[base + sk * st];\n"
        "                const int xs = int(x) + int(short(ushort(v & 0xFFFFu)));\n"
        "                const int ys = int(y) + int(short(ushort(v >> 16)));\n"
        "                outv = (sk * ny + uint(ys)) * nx + uint(xs);\n"
        "            }\n"
        "            tmp[base + z * st] = outv;\n"
        "        }\n"
        "        for (uint z = 0u; z < nz; z++) {\n"
        "            const size_t at = base + z * st;\n"
        "            const uint v = tmp[at];\n"
        "            if (v == V_NONE) {\n"
        "                tmp[at] = as_type<uint>(V_INF);\n"
        "                index[at] = V_NONE;\n"
        "                continue;\n"
        "            }\n"
        "            const uint zs = v / (nx * ny);\n"
        "            const uint rem = v - zs * nx * ny;\n"
        "            const uint ys = rem / nx, xs = rem - ys * nx;\n"
        "            const long dx = long(x) - long(xs), dy = long(y) - long(ys), dz = long(z) - long(zs);\n"
        "            const ulong d = ulong(dx * dx) * Wx + ulong(dy * dy) * Wy + ulong(dz * dz) * Wz;\n"
        "            tmp[at] = as_type<uint>(edt_f32(d, e.e));\n"
        "            index[at] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Largest finite distance (as -m0) and the sum of finite distances.\n"
        "kernel void vor_edt_part(device const float *dist [[buffer(0)]],\n"
        "                         device Rec *part [[buffer(1)]],\n"
        "                         constant uint &m [[buffer(2)]],\n"
        "                         uint i [[thread_position_in_grid]],\n"
        "                         uint tid [[thread_position_in_threadgroup]],\n"
        "                         uint bid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    threadgroup Rec sh[V_TG];\n"
        "    Rec r = rec_zero();\n"
        "    if (i < m) {\n"
        "        const float d = dist[i];\n"
        "        if (isfinite(d)) {\n"
        "            r.a = float2(d, 0.0f);\n"
        "            r.m0 = -d;\n"
        "        }\n"
        "    }\n"
        "    const Rec red = rec_reduce(sh, r, tid);\n"
        "    if (tid == 0u) part[bid] = red;\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-device library and pipelines, built on first use
// ---------------------------------------------------------------------------

enum {
    K_ZERO, K_COPY, K_SITES, K_WEIGHTS, K_SCAN_A, K_SCAN_B, K_SCAN_C,
    K_SCATTER, K_SORT, K_FAST, K_BIG, K_STATS, K_SUM_PART, K_SUM_FINAL,
    K_CVT_STEP, K_ENERGY, K_FINAL, K_REC_FOLD, K_MASS_PART, K_MASS_FOLD,
    K_SETW, K_SD_K0, K_SD_K1, K_SD_K2, K_SD_K3, K_SD_K4, K_SD_K5, K_SD_K6,
    K_SD_K7, K_SD_K8, K_SD_K9, K_SD_K10, K_SD_K11, K_SD_K12, K_SD_K13,
    K_SD_C0, K_SD_C1, K_SD_C2, K_SD_C3, K_SD_C4, K_SD_T0, K_SD_T1, K_SD_T2,
    K_SD_F0, K_SD_F1, K_SD_F2, K_SD_F3, K_EDT_X, K_EDT_Y, K_EDT_Z,
    K_EDT_PART,
    K_NUM
};

static const char *const g_vor_kernel_names[K_NUM] = {
    "vor_zero", "vor_copy", "vor_sites_scan", "vor_weights_scan",
    "vor_scan_a", "vor_scan_b", "vor_scan_c", "vor_scatter", "vor_sort",
    "vor_cells_fast", "vor_cells_big", "vor_stats_part", "vor_sum_part",
    "vor_sum_final", "vor_cvt_step", "vor_energy_out", "vor_finalize",
    "vor_rec_fold", "vor_mass_part", "vor_mass_fold", "sd_setw", "sd_k0",
    "sd_k1", "sd_k2", "sd_k3", "sd_k4", "sd_k5", "sd_k6", "sd_k7", "sd_k8",
    "sd_k9", "sd_k10", "sd_k11", "sd_k12", "sd_k13", "sd_c0", "sd_c1",
    "sd_c2", "sd_c3", "sd_c4", "sd_t0", "sd_t1", "sd_t2", "sd_f0", "sd_f1",
    "sd_f2", "sd_f3", "vor_edt_x", "vor_edt_y", "vor_edt_z", "vor_edt_part"};

typedef struct vor_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_NUM];
    struct vor_gpu_cache *next;
} vor_gpu_cache;

static pthread_mutex_t g_vor_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static vor_gpu_cache *g_vor_cache_head = NULL;

static vor_gpu_cache *get_vor_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_vor_cache_lock);
    for (vor_gpu_cache *c = g_vor_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_vor_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:vor_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_vor_cache_lock);
        return NULL;
    }
    vor_gpu_cache *n = (vor_gpu_cache *)calloc(1u, sizeof(vor_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating the Voronoi GPU cache");
        pthread_mutex_unlock(&g_vor_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->next = g_vor_cache_head;
    g_vor_cache_head = n;
    pthread_mutex_unlock(&g_vor_cache_lock);
    return n;
}

// The pipeline of kernel k, built on first use; nil when it cannot be.
static id<MTLComputePipelineState> vor_pso(vor_gpu_cache *c, int k)
{
    pthread_mutex_lock(&g_vor_cache_lock);
    id<MTLComputePipelineState> pso = c->pso[k];
    if (pso == nil) {
        id<MTLFunction> fn =
            [c->lib newFunctionWithName:@(g_vor_kernel_names[k])];
        if (fn != nil) {
            NSError *err = nil;
            pso = [c->dev newComputePipelineStateWithFunction:fn error:&err];
            c->pso[k] = pso;
        }
    }
    pthread_mutex_unlock(&g_vor_cache_lock);
    return pso;
}

// Every pipeline of the list exists and takes tg threads per group.
static int psos_fit(vor_gpu_cache *c, const int *ks, int nk, uint32_t tg)
{
    for (int i = 0; i < nk; i++) {
        id<MTLComputePipelineState> pso = vor_pso(c, ks[i]);
        if (pso == nil || pso.maxTotalThreadsPerThreadgroup < tg ||
            pso.threadExecutionWidth != 32u) {
            return 0;
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent scratch pool (no completion handlers)
// ---------------------------------------------------------------------------

enum {
    SC_ACC = 0,    // flags and counters
    SC_CTL = 1,    // SDOT control words
    SC_ARGS = 2,   // SDOT indirect dispatch counts
    SC_CID = 3,    // grid cell of each site
    SC_CNT = 4,    // sites per grid cell
    SC_START = 5,  // first slot of each grid cell
    SC_BSUM = 6,   // scan block sums
    SC_ORDER = 7,  // sites in grid order
    SC_POS = 8,    // positions and weights in grid order
    SC_OVF = 9,    // cells left to the big tier
    SC_BIG = 10,   // big tier cell storage
    SC_STATS = 11, // per-cell totals inputs
    SC_CLOC = 12,  // CVT: centroids relative to the sites
    SC_MOM = 13,   // CVT: second moments
    SC_SUMP = 14,  // (hi, lo) partial sums
    SC_SD = 15,    // SDOT vectors
    SC_VV = 16,    // SDOT volumes, two halves
    SC_TAB = 17,   // SDOT neighbour table, two halves
    SC_HES = 18,   // SDOT face weights, two halves
    SC_RECP = 19,  // record partials
    SC_PRIV_COUNT = 20
};

enum { SH_RAW = 0, SH_PART = 1, SH_AUX = 2, SH_COUNT = 3 };

typedef struct vor_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} vor_need;

@interface BmVorScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmVorScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_buf(id<MTLBuffer> __strong *slot, id<MTLDevice> dev,
                      size_t bytes, MTLResourceOptions opts)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (*slot == nil || (*slot).length < need) {
        *slot = nil;
        *slot = [dev newBufferWithLength:need options:opts];
    }
    return *slot != nil;
}

static int sc_prepare(BmVorScratch *sc, id<MTLDevice> dev,
                      const vor_need *need)
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need->priv[i] > 0u &&
            !ensure_buf(&sc->_priv[i], dev, need->priv[i],
                        MTLResourceStorageModePrivate)) {
            return 0;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        if (need->sh[i] > 0u &&
            !ensure_buf(&sc->_sh[i], dev, need->sh[i],
                        MTLResourceStorageModeShared)) {
            return 0;
        }
    }
    return 1;
}

// Slots stay in the pool while the GPU may still use them, so a command
// buffer that does not retain its references never sees one freed; idle
// slots beyond VOR_POOL_KEEP are dropped.
@interface BmVorScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmVorScratch *> *_slots;
}
- (BmVorScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmVorScratch *)sc;
@end

@implementation BmVorScratchPool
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
- (BmVorScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmVorScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmVorScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmVorScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmVorScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    [_slots addObject:sc];
    NSUInteger i = 0u;
    while (_slots.count > VOR_POOL_KEEP && i < _slots.count) {
        BmVorScratch *cand = _slots[i];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            [_slots removeObjectAtIndex:i];
        } else {
            i++;
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine lifecycle and the shape-keyed adaptive split
// ---------------------------------------------------------------------------

enum { OP_CELLS = 0, OP_POWER = 1, OP_EDT = 2, OP_COUNT = 3 };
enum { PLAN_SPLIT = 0, PLAN_GPU = 1, PLAN_CPU = 2, PLAN_COUNT = 3 };
enum { SV_CVT = 0, SV_SDOT = 1, SV_COUNT = 2 };

typedef struct vor_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double wall[PLAN_COUNT];
    double recent[PLAN_COUNT][VOR_HETERO_RECENT];
    uint32_t nrecent[PLAN_COUNT];
    double cpu_alone_ns;
    uint32_t plan;
    uint32_t ph;
} vor_hetero_state;

// Side choice for the calls HETERO runs whole on one side.
typedef struct vor_solo_state {
    uint64_t key;
    uint32_t ph;
    uint32_t plan;  // PLAN_GPU or PLAN_CPU
    uint32_t last;  // side of the previous call; PLAN_SPLIT before the first
    uint32_t probe; // side this window's probe runs on; PLAN_SPLIT for none
    double wall[PLAN_COUNT];
    double recent[PLAN_COUNT][VOR_HETERO_RECENT];
    uint32_t nrecent[PLAN_COUNT];
} vor_solo_state;

struct bm_gpu_voronoi {
    bm_voronoi_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    vor_gpu_cache *cache;
    BmVorScratch *sync_scratch;
    BmVorScratchPool *encode_pool;
    float user_split_frac;
    vor_hetero_state hetero[OP_COUNT];
    vor_solo_state solo[SV_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_voronoi *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + VOR_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_voronoi *eng,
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
    if (*slot <= 0.0 || cur > (*slot) * VOR_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = VOR_HETERO_RATE_WEIGHT * cur +
                (1.0 - VOR_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > VOR_HETERO_OH_CAP_NS) ns = VOR_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

// A plan's call time is the fastest of its last VOR_HETERO_RECENT timed
// calls (fresh drops the older ones).
static void plan_sample(vor_hetero_state *tr, uint32_t plan, uint64_t ns,
                        int fresh)
{
    if (fresh) tr->nrecent[plan] = 0u;
    tr->recent[plan][tr->nrecent[plan] % VOR_HETERO_RECENT] = (double)ns;
    tr->nrecent[plan]++;
    const uint32_t k = tr->nrecent[plan] < VOR_HETERO_RECENT
                           ? tr->nrecent[plan]
                           : VOR_HETERO_RECENT;
    double m = tr->recent[plan][0];
    for (uint32_t i = 1u; i < k; i++) {
        if (tr->recent[plan][i] < m) m = tr->recent[plan][i];
    }
    tr->wall[plan] = m;
}

// Every window of VOR_HETERO_WINDOW_CALLS calls on one shape: the first 4
// run the split (the first of them waits for GPU timestamps and refits the
// rates), the next 8 the GPU alone, the next 4 the CPU alone when its last
// time or its rate puts it within reach of the faster of the other two, and
// the rest the plan with the lowest call time.
static int hetero_cpu_worth_probing(const vor_hetero_state *tr, double work)
{
    if (tr->plan == PLAN_CPU) return 1;
    const double a = tr->wall[PLAN_SPLIT], b = tr->wall[PLAN_GPU];
    const double best = (b > 0.0 && (a <= 0.0 || b < a)) ? b : a;
    if (best <= 0.0) return 0;
    if (tr->cpu_alone_ns > 0.0 &&
        tr->cpu_alone_ns <= VOR_HETERO_CPU_PROBE * best) {
        return 1;
    }
    if (tr->cpu_rate <= 0.0) return 0;
    const double bound = tr->cpu_alone_ns > 0.0 ? VOR_HETERO_CPU_PROBE
                                                : VOR_HETERO_CPU_GUESS;
    return work / tr->cpu_rate <= bound * best;
}

static int hetero_plan_for_call(const bm_gpu_voronoi *eng, int op,
                                uint64_t key, double work)
{
    if (eng->user_split_frac > 0.0f) return PLAN_SPLIT;
    const vor_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return PLAN_SPLIT;
    const uint32_t ph = tr->ph;
    const uint32_t gpu_end = VOR_HETERO_SPLIT_CALLS + VOR_HETERO_GPU_CALLS;
    if (ph < VOR_HETERO_SPLIT_CALLS) return PLAN_SPLIT;
    if (ph < gpu_end) return PLAN_GPU;
    if (ph < gpu_end + VOR_HETERO_CPU_CALLS &&
        hetero_cpu_worth_probing(tr, work)) {
        return PLAN_CPU;
    }
    return (int)tr->plan;
}

static void hetero_pick_plan(vor_hetero_state *tr)
{
    uint32_t best = tr->plan;
    if (tr->wall[best] <= 0.0) {
        for (uint32_t k = 0u; k < PLAN_COUNT; k++) {
            if (tr->wall[k] > 0.0 &&
                (tr->wall[best] <= 0.0 || tr->wall[k] < tr->wall[best])) {
                best = k;
            }
        }
        if (tr->wall[best] <= 0.0) return;
    }
    for (uint32_t k = 0u; k < PLAN_COUNT; k++) {
        if (tr->wall[k] > 0.0 &&
            tr->wall[k] < VOR_HETERO_PLAN_MARGIN * tr->wall[best]) {
            best = k;
        }
    }
    tr->plan = best;
}

static void hetero_next_call(vor_hetero_state *tr)
{
    tr->calls++;
    tr->ph++;
    tr->recal = 0u;
    if (tr->ph < VOR_HETERO_WINDOW_CALLS) return;
    tr->ph = 0u;
    tr->recal = 1u;
    if (tr->plan != PLAN_CPU) {
        tr->wall[PLAN_CPU] = 0.0;
        tr->nrecent[PLAN_CPU] = 0u;
        tr->cpu_alone_ns *= VOR_HETERO_CPU_AGE;
    }
}

static void hetero_record_plan(bm_gpu_voronoi *eng, int op, uint64_t key,
                               int plan, uint64_t wall_ns)
{
    vor_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    // A probe's first half also pays for leaving the plan before it, so
    // only its second half is timed, and it starts the plan's record afresh.
    const uint32_t ph = tr->ph;
    const uint32_t start = VOR_HETERO_SPLIT_CALLS +
                           (plan == PLAN_CPU ? VOR_HETERO_GPU_CALLS : 0u);
    const uint32_t settle = (plan == PLAN_CPU ? VOR_HETERO_CPU_CALLS
                                              : VOR_HETERO_GPU_CALLS) / 2u;
    if (ph < start || ph >= start + settle) {
        plan_sample(tr, (uint32_t)plan, wall_ns, ph == start + settle);
        if (plan == PLAN_CPU) tr->cpu_alone_ns = tr->wall[PLAN_CPU];
        hetero_pick_plan(tr);
    }
    hetero_next_call(tr);
}

// The CVT and SDOT solves run whole on one side. Each window of
// VOR_HETERO_WINDOW_CALLS calls on one shape stays on the current side,
// except that from its call VOR_SOLO_PROBE_AT it runs VOR_SOLO_PROBE_CALLS
// calls on the other side when that side's last time is unknown or within
// VOR_HETERO_CPU_PROBE of the current side's, and switches when the probe
// wins by the plan margin. A call is timed only when the call before it ran
// on the same side, and a side's time is the fastest of its last few timed
// calls. The other side's time ages by VOR_HETERO_CPU_AGE a window, so a
// side that lost is tried again later. A fixed split keeps these calls on
// the GPU.
static void solo_sample(vor_solo_state *tr, uint32_t side, uint64_t ns,
                        int fresh)
{
    if (fresh) tr->nrecent[side] = 0u;
    tr->recent[side][tr->nrecent[side] % VOR_HETERO_RECENT] = (double)ns;
    tr->nrecent[side]++;
    const uint32_t k = tr->nrecent[side] < VOR_HETERO_RECENT
                           ? tr->nrecent[side]
                           : VOR_HETERO_RECENT;
    double m = tr->recent[side][0];
    for (uint32_t i = 1u; i < k; i++) {
        if (tr->recent[side][i] < m) m = tr->recent[side][i];
    }
    tr->wall[side] = m;
}

static uint32_t solo_other(uint32_t side)
{
    return side == PLAN_GPU ? PLAN_CPU : PLAN_GPU;
}

static int solo_plan_for_call(bm_gpu_voronoi *eng, int sv, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return PLAN_GPU;
    vor_solo_state *tr = &eng->solo[sv];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->plan = PLAN_GPU;
        tr->last = PLAN_SPLIT;
        tr->probe = PLAN_SPLIT;
    }
    const uint32_t ph = tr->ph;
    if (ph == VOR_SOLO_PROBE_AT) {
        const uint32_t o = solo_other(tr->plan);
        const double w = tr->wall[tr->plan];
        tr->probe = (w > 0.0 && (tr->wall[o] <= 0.0 ||
                                 tr->wall[o] <= VOR_HETERO_CPU_PROBE * w))
                        ? o
                        : PLAN_SPLIT;
    }
    if (tr->probe != PLAN_SPLIT && ph >= VOR_SOLO_PROBE_AT &&
        ph < VOR_SOLO_PROBE_AT + VOR_SOLO_PROBE_CALLS) {
        return (int)tr->probe;
    }
    return (int)tr->plan;
}

static void solo_record(bm_gpu_voronoi *eng, int sv, uint64_t key, int plan,
                        uint64_t wall_ns, int ok)
{
    if (eng->user_split_frac > 0.0f) return;
    vor_solo_state *tr = &eng->solo[sv];
    if (tr->key != key) return;
    const uint32_t side = (uint32_t)plan;
    if (ok && tr->last == side) {
        const int probing = side != tr->plan;
        solo_sample(tr, side, wall_ns,
                    probing && tr->ph == VOR_SOLO_PROBE_AT + 1u);
        if (probing && tr->wall[tr->plan] > 0.0 &&
            tr->wall[side] < VOR_HETERO_PLAN_MARGIN * tr->wall[tr->plan]) {
            tr->plan = side;
        }
    }
    tr->last = side;
    if (++tr->ph < VOR_HETERO_WINDOW_CALLS) return;
    tr->ph = 0u;
    tr->probe = PLAN_SPLIT;
    tr->wall[solo_other(tr->plan)] *= VOR_HETERO_CPU_AGE;
}

static int solo_begin(bm_gpu_voronoi *eng, bm_voronoi_mode eff, int sv,
                      uint64_t key)
{
    if (eff != BM_VORONOI_HETERO) {
        return eff == BM_VORONOI_CPU ? PLAN_CPU : PLAN_GPU;
    }
    pthread_mutex_lock(&eng->lock);
    const int plan = solo_plan_for_call(eng, sv, key);
    pthread_mutex_unlock(&eng->lock);
    return plan;
}

static void solo_end(bm_gpu_voronoi *eng, bm_voronoi_mode eff, int sv,
                     uint64_t key, int plan, uint64_t t0, bm_status st)
{
    if (eff != BM_VORONOI_HETERO) return;
    const uint64_t wall = bm_cpu_now_ns() - t0;
    pthread_mutex_lock(&eng->lock);
    solo_record(eng, sv, key, plan, wall, st == BM_OK);
    pthread_mutex_unlock(&eng->lock);
}

static int want_hetero_cal_wait(bm_gpu_voronoi *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    vor_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls == 0u || tr->recal != 0u) ? 1 : 0;
}

static double hetero_choose_frac(bm_gpu_voronoi *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    vor_hetero_state *tr = &eng->hetero[op];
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
                tr->gpu_frac = VOR_HETERO_MIN_FRAC;
                return VOR_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < VOR_HETERO_MIN_FRAC) f = VOR_HETERO_MIN_FRAC;
        if (f > VOR_HETERO_MAX_FRAC) f = VOR_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= VOR_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)VOR_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_voronoi *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts, int record_wall, uint64_t wall_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    vor_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    if (record_wall) {
        plan_sample(tr, PLAN_SPLIT, wall_ns, tr->ph <= 1u);
        hetero_pick_plan(tr);
    }
    hetero_next_call(tr);
}

static bm_voronoi_mode resolve_mode(bm_gpu_voronoi *eng, int any_priv,
                                    uint64_t work, uint64_t min_work)
{
    if (eng->mode == BM_VORONOI_CPU) return BM_VORONOI_CPU;
    if (eng->mode == BM_VORONOI_GPU) return BM_VORONOI_GPU;
    if (eng->mode == BM_VORONOI_HETERO) return BM_VORONOI_HETERO;
    if (any_priv) return BM_VORONOI_GPU;
    if (work < min_work) return BM_VORONOI_CPU;
    return BM_VORONOI_GPU;
}

bm_status bm_gpu_voronoi_create(void *device, void *queue,
                                bm_voronoi_mode mode, bm_gpu_voronoi **out,
                                char *message, size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid bm_gpu_voronoi_create arguments");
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
        vor_gpu_cache *cache = get_vor_gpu_cache(dev, message, message_size);
        if (cache == NULL) return BM_ERR_METAL;
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmVorScratch *sync_sc = [[BmVorScratch alloc] init];
        BmVorScratchPool *pool = [[BmVorScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_voronoi *eng =
            (bm_gpu_voronoi *)calloc(1u, sizeof(bm_gpu_voronoi));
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

void bm_gpu_voronoi_free(bm_gpu_voronoi *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_voronoi_set_split(bm_gpu_voronoi *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) {
        memset(ctx->hetero, 0, sizeof ctx->hetero);
        memset(ctx->solo, 0, sizeof ctx->solo);
    }
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Buffer slots, kernel parameters and encoding helpers
// ---------------------------------------------------------------------------

// A buffer slot: buffer, byte offset, and the bytes the op touches.
typedef struct mref {
    __unsafe_unretained id<MTLBuffer> b;
    size_t off, len;
} mref;

static inline mref mr(id<MTLBuffer> b, size_t off, size_t len)
{
    mref r = {b, off, len};
    return r;
}

static inline id<MTLBuffer> bb(void *p) { return (__bridge id<MTLBuffer>)p; }

static inline mref vref(bm_voronoi_buf v, size_t len)
{
    return mr(bb(v.buf), v.buf != NULL ? v.off : 0u, len);
}

static inline int ref_ok(mref r)
{
    return r.b == nil || check_range(r.b, r.off, r.len);
}

static inline int ref_req(mref r) { return check_range(r.b, r.off, r.len); }

static inline int ref_same(mref a, mref b)
{
    return a.b != nil && a.b == b.b && a.off == b.off && a.len == b.len;
}

// Every output pair is disjoint, and an output meets an input only as the
// exact in-place pair same[o] (an input index, or -1).
static bm_status check_alias(const mref *outs, const int *same, int no,
                             const mref *ins, int ni)
{
    for (int o = 0; o < no; o++) {
        for (int q = o + 1; q < no; q++) {
            if (bufs_overlap(outs[o].b, outs[o].off, outs[o].len, outs[q].b,
                             outs[q].off, outs[q].len)) {
                return BM_ERR_ARG;
            }
        }
        for (int i = 0; i < ni; i++) {
            if (!bufs_overlap(outs[o].b, outs[o].off, outs[o].len, ins[i].b,
                              ins[i].off, ins[i].len)) {
                continue;
            }
            if (same != NULL && same[o] == i && ref_same(outs[o], ins[i])) {
                continue;
            }
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

static inline void *ptr_at(mref r)
{
    return r.b != nil ? (void *)((uint8_t *)r.b.contents + r.off) : NULL;
}

static int wants_priv(const mref *refs, int n)
{
    int priv = 0;
    for (int i = 0; i < n; i++) priv |= is_private_buf(refs[i].b);
    return priv;
}

// Mode gate shared by every synchronous call: private data never reaches
// the CPU.
static bm_status pick_mode(bm_gpu_voronoi *ctx, const mref *refs, int n,
                           uint64_t work, uint64_t min_work,
                           bm_voronoi_mode *eff)
{
    const int priv = wants_priv(refs, n);
    if ((ctx->mode == BM_VORONOI_CPU || ctx->mode == BM_VORONOI_HETERO) &&
        priv) {
        return BM_ERR_ARG;
    }
    *eff = resolve_mode(ctx, priv, work, min_work);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Duplicate-heavy site sets
// ---------------------------------------------------------------------------

// Sites sampled by the AUTO route test, and the width of its hash table.
#define VOR_DUP_SAMPLE 1024u
#define VOR_DUP_SLOTS 2048u

// Distinct points among a strided sample of at most VOR_DUP_SAMPLE sites,
// keyed on the exact bits of the three coordinates, and the largest number of
// sampled entries that any one point holds. The multiplicity is what tells a
// pile of coincident sites apart from a structured set that happens to repeat
// a few points: on 65536 lattice sites 1536 of them wrap onto points already
// taken, which is 2.3% of the set but only two entries per repeated point, and
// the CPU is not the cheaper engine for that shape.
static void sites_dup_sample(uint32_t n, const float *s, uint32_t *distinct,
                             uint32_t *sampled, uint32_t *repeat)
{
    uint64_t tab[VOR_DUP_SLOTS];
    uint32_t cnt[VOR_DUP_SLOTS];
    memset(tab, 0, sizeof tab);
    memset(cnt, 0, sizeof cnt);
    const uint32_t stride = n > VOR_DUP_SAMPLE ? n / VOR_DUP_SAMPLE : 1u;
    uint32_t seen = 0u, uniq = 0u, most = 0u;
    for (uint32_t i = 0u; i < n; i += stride) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (uint32_t a = 0u; a < 3u; a++) {
            uint32_t bits;
            memcpy(&bits, &s[3u * i + a], sizeof bits);
            h = (h ^ (uint64_t)bits) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        if (h == 0u) h = 1u;
        uint32_t j = (uint32_t)h & (VOR_DUP_SLOTS - 1u);
        while (tab[j] != 0u && tab[j] != h) j = (j + 1u) & (VOR_DUP_SLOTS - 1u);
        if (tab[j] == 0u) {
            tab[j] = h;
            uniq++;
        }
        if (++cnt[j] > most) most = cnt[j];
        seen++;
    }
    *distinct = uniq;
    *sampled = seen;
    *repeat = most;
}

// Whether the site set is duplicate-heavy enough that the CPU is the cheaper
// engine for its cells. A site at the same point as another leaves one of the
// two cells whole, and the CPU cell builder short-circuits it (gather_cell in
// src/cpu_voronoi.c), while the GPU clips every cell against the whole
// neighbour set: cells3d at 4096 sites on one point takes 0.13 ms on the CPU
// and 8.60 ms on the GPU, at 65536 1.33 ms against 176.7 ms. A set confined
// to a slab is left to the GPU whatever its duplicate share, because the CPU
// cell builder scans the slab for each of its cells; only a set that has
// collapsed onto one point goes to the CPU from there.
static int sites_dup_heavy(uint32_t n, const float *s, const float *L)
{
    if (s == NULL || n < VOR_AUTO_GPU_MIN_SITES) return 0;
    uint32_t distinct = 0u, sampled = 0u, repeat = 0u;
    sites_dup_sample(n, s, &distinct, &sampled, &repeat);
    // Routes once one point holds at least one sampled entry in sixty-four.
    // That is where the measurement puts the crossing: with 2% of the sites on
    // a single point the GPU already costs more than the CPU (cells3d, 10
    // threads: 50.74 ms against 43.77 ms at 65536 sites, 13.01 against 10.64
    // at 16384), while at 1% the two are within 5% of each other and the GPU
    // keeps the row. The gate has margin on both sides of that: a 2% pile
    // lands twenty sampled entries on one point against a bar of sixteen, and
    // a set whose repeats are spread over many points (a lattice that wraps,
    // or sites in pairs) reaches two. A set with one distinct entry in sixteen
    // of its sample has collapsed onto a single point and skips the slab guard
    // below.
    if (sampled == 0u || (uint64_t)repeat * 64u < (uint64_t)sampled) return 0;
    if (distinct * 16u <= sampled) return 1;
    for (int a = 0; a < 3; a++) {
        float lo = INFINITY, hi = -INFINITY;
        for (uint32_t i = 0u; i < n; i++) {
            const float v = s[3u * i + (uint32_t)a];
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
        }
        if (4.0f * (hi - lo) < L[a]) return 0;
    }
    return 1;
}

static void info_zero(bm_voronoi_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
}

static bm_status info_finite_status(const bm_voronoi_info *info)
{
    if (!isfinite(info->residual) || !isfinite(info->gpu_ns)) {
        return BM_ERR_NONFINITE;
    }
    for (int i = 0; i < 8; i++) {
        if (isnan(info->totals[i])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

// Kernel parameters (the VorP of the Metal source).
typedef struct vor_gp {
    float L[3];
    float inv[3];
    float h[3];
    uint32_t g[3];
    uint32_t ncell;
    uint32_t n;
    uint32_t periodic;
    uint32_t max_nbr;
    uint32_t split;
    uint32_t want;
    uint32_t slots;
    uint32_t fword;
    float wbound;
    uint32_t ntg;
    uint32_t nbig;
    uint32_t pad;
} vor_gp;

typedef struct vor_sdp {
    uint32_t n;
    uint32_t ntg;
    float tol;
    float cg_tol;
    uint32_t ncells_tg;
    uint32_t nbig_tg;
    uint32_t step;
    uint32_t want_volume;
} vor_sdp;

typedef struct vor_edp {
    uint32_t nx, ny, nz;
    uint32_t lo, hi;
    int32_t e;
    uint32_t w[6];
} vor_edp;

static void gp_fill(vor_gp *g, uint32_t n, const float *L, uint32_t flags)
{
    memset(g, 0, sizeof *g);
    bm_voronoi_grid_dims(n, L, g->g, g->inv);
    for (int a = 0; a < 3; a++) {
        g->L[a] = L[a];
        g->h[a] = L[a] / (float)g->g[a];
    }
    g->ncell = g->g[0] * g->g[1] * g->g[2];
    g->n = n;
    g->periodic = (flags & BM_VORONOI_FLAG_PERIODIC) != 0u ? 1u : 0u;
    g->split = n;
    g->slots = VOR_BIG_SLOTS;
    g->fword = A_FOUT;
    g->wbound = weight_bound(L);
    g->ntg = div_up(n, VOR_TG);
    g->nbig = VOR_BIG_SLOTS / VOR_CELL_TG;
}

static void need_grid(vor_need *need, const vor_gp *g)
{
    memset(need, 0, sizeof *need);
    const size_t n = g->n;
    need->priv[SC_ACC] = 64u * 4u;
    need->priv[SC_CID] = n * 4u;
    need->priv[SC_CNT] = (size_t)g->ncell * 4u;
    need->priv[SC_START] = ((size_t)g->ncell + 1u) * 4u;
    need->priv[SC_BSUM] = (size_t)VOR_SCAN_MAX_BLOCKS * 4u;
    need->priv[SC_ORDER] = n * 4u;
    need->priv[SC_POS] = n * 16u;
    need->priv[SC_OVF] = n * 4u;
    need->priv[SC_BIG] = (size_t)VOR_BIG_SLOTS * VOR_BIG_SLOT_BYTES;
    need->sh[SH_RAW] = (size_t)VOR_RAW_WORDS * 4u;
}

static void enc_threads(id<MTLComputeCommandEncoder> enc,
                        id<MTLComputePipelineState> pso, uint64_t count)
{
    uint32_t w = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    if (w > VOR_TG) w = VOR_TG;
    w &= ~31u;
    if (w < 32u) w = 32u;
    uint64_t t = count < VOR_GRID_CAP ? count : VOR_GRID_CAP;
    if (t == 0u) t = 1u;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)t, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(w, 1u, 1u)];
}

static void enc_groups(id<MTLComputeCommandEncoder> enc, uint32_t groups,
                       uint32_t width)
{
    [enc dispatchThreadgroups:MTLSizeMake(groups > 0u ? groups : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(width, 1u, 1u)];
}

static void enc_zero(id<MTLComputeCommandEncoder> enc, vor_gpu_cache *c,
                     id<MTLBuffer> buf, size_t off, uint32_t words)
{
    if (words == 0u) return;
    id<MTLComputePipelineState> pso = vor_pso(c, K_ZERO);
    [enc setComputePipelineState:pso];
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBytes:&words length:sizeof words atIndex:1u];
    enc_threads(enc, pso, words);
}

static void enc_copy(id<MTLComputeCommandEncoder> enc, vor_gpu_cache *c,
                     mref src, mref dst, uint32_t words)
{
    id<MTLComputePipelineState> pso = vor_pso(c, K_COPY);
    [enc setComputePipelineState:pso];
    [enc setBuffer:src.b offset:src.off atIndex:0u];
    [enc setBuffer:dst.b offset:dst.off atIndex:1u];
    [enc setBytes:&words length:sizeof words atIndex:2u];
    enc_threads(enc, pso, words);
}

// The grid of sites (count, scan, scatter, per-cell index order) and the
// positions and weights in grid order; site flags go to acc word fw.
static void enc_grid_build(id<MTLComputeCommandEncoder> enc,
                           vor_gpu_cache *c, BmVorScratch *sc,
                           const vor_gp *gp, mref sites, mref wts,
                           uint32_t fw)
{
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    enc_zero(enc, c, sc->_priv[SC_CNT], 0u, gp->ncell);
    id<MTLComputePipelineState> pso = vor_pso(c, K_SITES);
    [enc setComputePipelineState:pso];
    [enc setBuffer:sites.b offset:sites.off atIndex:0u];
    [enc setBytes:gp length:sizeof *gp atIndex:1u];
    [enc setBuffer:acc offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[SC_CID] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[SC_CNT] offset:0u atIndex:4u];
    [enc setBytes:&fw length:sizeof fw atIndex:5u];
    enc_threads(enc, pso, gp->n);
    const uint32_t m = gp->ncell;
    const uint32_t nb = div_up(m, VOR_SCAN_BLOCK);
    [enc setComputePipelineState:vor_pso(c, K_SCAN_A)];
    [enc setBuffer:sc->_priv[SC_CNT] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[SC_START] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[SC_BSUM] offset:0u atIndex:2u];
    [enc setBytes:&m length:sizeof m atIndex:3u];
    enc_groups(enc, nb, 256u);
    [enc setComputePipelineState:vor_pso(c, K_SCAN_B)];
    [enc setBuffer:sc->_priv[SC_BSUM] offset:0u atIndex:0u];
    [enc setBytes:&nb length:sizeof nb atIndex:1u];
    enc_groups(enc, 1u, 1024u);
    const uint32_t mn[2] = {m, gp->n};
    pso = vor_pso(c, K_SCAN_C);
    [enc setComputePipelineState:pso];
    [enc setBuffer:sc->_priv[SC_START] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[SC_BSUM] offset:0u atIndex:1u];
    [enc setBytes:mn length:sizeof mn atIndex:2u];
    enc_threads(enc, pso, (uint64_t)m + 1u);
    pso = vor_pso(c, K_SCATTER);
    [enc setComputePipelineState:pso];
    [enc setBuffer:sc->_priv[SC_CID] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[SC_START] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[SC_CNT] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[SC_ORDER] offset:0u atIndex:3u];
    [enc setBytes:gp length:sizeof *gp atIndex:4u];
    enc_threads(enc, pso, gp->n);
    pso = vor_pso(c, K_SORT);
    [enc setComputePipelineState:pso];
    [enc setBuffer:sc->_priv[SC_START] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[SC_ORDER] offset:0u atIndex:1u];
    [enc setBuffer:sites.b offset:sites.off atIndex:2u];
    [enc setBuffer:(wts.b != nil ? wts.b : acc)
            offset:(wts.b != nil ? wts.off : 0u)
           atIndex:3u];
    [enc setBuffer:sc->_priv[SC_POS] offset:0u atIndex:4u];
    [enc setBytes:gp length:sizeof *gp atIndex:5u];
    enc_threads(enc, pso, m);
}

static void enc_weights_scan(id<MTLComputeCommandEncoder> enc,
                             vor_gpu_cache *c, BmVorScratch *sc,
                             const vor_gp *gp, mref wts)
{
    id<MTLComputePipelineState> pso = vor_pso(c, K_WEIGHTS);
    [enc setComputePipelineState:pso];
    [enc setBuffer:wts.b offset:wts.off atIndex:0u];
    [enc setBytes:gp length:sizeof *gp atIndex:1u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:2u];
    enc_threads(enc, pso, gp->n);
}

// Cell outputs in kernel binding order: volume, centroid, area, moment,
// topo, nbr, nbr_area, nbr_hess, stats, local centroid.
typedef struct vor_cbind {
    mref o[10];
} vor_cbind;

// Both tiers of the cells pass; args (SDOT trials) gates them indirectly.
static void enc_cells(id<MTLComputeCommandEncoder> enc, vor_gpu_cache *c,
                      BmVorScratch *sc, const vor_gp *gp, mref sites,
                      mref wts, const vor_cbind *ob, id<MTLBuffer> args)
{
    int8_t ring[125u * 4u];
    bm_voronoi_ring_table(ring);
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    if (args == nil) enc_zero(enc, c, acc, (size_t)A_OVF * 4u, 1u);
    for (int pass = 0; pass < 2; pass++) {
        [enc setComputePipelineState:vor_pso(c, pass != 0 ? K_BIG : K_FAST)];
        [enc setBuffer:sites.b offset:sites.off atIndex:0u];
        [enc setBuffer:(wts.b != nil ? wts.b : acc)
                offset:(wts.b != nil ? wts.off : 0u)
               atIndex:1u];
        [enc setBuffer:sc->_priv[SC_START] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SC_ORDER] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[SC_POS] offset:0u atIndex:4u];
        [enc setBytes:gp length:sizeof *gp atIndex:5u];
        [enc setBytes:ring length:sizeof ring atIndex:6u];
        [enc setBuffer:acc offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[SC_OVF] offset:0u atIndex:8u];
        for (int k = 0; k < 10; k++) {
            const mref r = ob->o[k];
            [enc setBuffer:(r.b != nil ? r.b : acc)
                    offset:(r.b != nil ? r.off : 0u)
                   atIndex:9u + (NSUInteger)k];
        }
        id<MTLBuffer> ctl = (gp->want & W_SDOT) != 0u ? sc->_priv[SC_CTL] : acc;
        [enc setBuffer:ctl offset:0u atIndex:19u];
        if (pass != 0) [enc setBuffer:sc->_priv[SC_BIG] offset:0u atIndex:20u];
        if (args != nil) {
            const NSUInteger slot = pass != 0 ? S_TRIAL_BIG : S_TRIAL_CELLS;
            [enc dispatchThreadgroupsWithIndirectBuffer:args
                                   indirectBufferOffset:slot * 12u
                                  threadsPerThreadgroup:MTLSizeMake(VOR_CELL_TG, 1u, 1u)];
        } else {
            enc_groups(enc, pass != 0 ? gp->nbig : div_up(gp->n, VOR_CELL_TG),
                       VOR_CELL_TG);
        }
    }
}

static void enc_stats(id<MTLComputeCommandEncoder> enc, vor_gpu_cache *c,
                      BmVorScratch *sc, uint32_t m)
{
    if (m == 0u) return;
    [enc setComputePipelineState:vor_pso(c, K_STATS)];
    [enc setBuffer:sc->_priv[SC_STATS] offset:0u atIndex:0u];
    [enc setBuffer:sc->_sh[SH_PART] offset:0u atIndex:1u];
    [enc setBytes:&m length:sizeof m atIndex:2u];
    enc_groups(enc, div_up(m, VOR_TG), VOR_TG);
}

// sum of x[0..m) into dst[slot] as (hi, lo), through the SC_SUMP partials.
static void enc_sum(id<MTLComputeCommandEncoder> enc, vor_gpu_cache *c,
                    BmVorScratch *sc, mref x, uint32_t m, id<MTLBuffer> dst,
                    uint32_t slot)
{
    const uint32_t ng = div_up(m, VOR_TG);
    [enc setComputePipelineState:vor_pso(c, K_SUM_PART)];
    [enc setBuffer:x.b offset:x.off atIndex:0u];
    [enc setBuffer:sc->_priv[SC_SUMP] offset:0u atIndex:1u];
    [enc setBytes:&m length:sizeof m atIndex:2u];
    enc_groups(enc, ng, VOR_TG);
    const uint32_t q[2] = {ng, slot};
    [enc setComputePipelineState:vor_pso(c, K_SUM_FINAL)];
    [enc setBuffer:sc->_priv[SC_SUMP] offset:0u atIndex:0u];
    [enc setBuffer:dst offset:0u atIndex:1u];
    [enc setBytes:q length:sizeof q atIndex:2u];
    enc_groups(enc, 1u, VOR_TG);
}

// mode: 0 plain, 1 cells (events = empty cells), 2 CVT, 3 SDOT.
static void enc_finalize(id<MTLComputeCommandEncoder> enc, vor_gpu_cache *c,
                         BmVorScratch *sc, mref sum, int raw, uint32_t items,
                         uint32_t mode, uint32_t iters)
{
    if (sum.b == nil && !raw) return;
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    const uint32_t q[4] = {items, (sum.b != nil ? 1u : 0u) | (raw ? 2u : 0u),
                           mode, iters};
    [enc setComputePipelineState:vor_pso(c, K_FINAL)];
    [enc setBuffer:acc offset:0u atIndex:0u];
    [enc setBuffer:(sum.b != nil ? sum.b : acc)
            offset:(sum.b != nil ? sum.off : 0u)
           atIndex:1u];
    [enc setBytes:q length:sizeof q atIndex:2u];
    [enc setBuffer:(mode == 3u ? sc->_priv[SC_CTL] : acc) offset:0u atIndex:3u];
    [enc setBuffer:(raw ? sc->_sh[SH_RAW] : acc) offset:0u atIndex:4u];
    enc_groups(enc, 1u, 1u);
}

static int base_fit(vor_gpu_cache *c)
{
    static const int k256[] = {K_ZERO, K_COPY, K_SITES, K_WEIGHTS, K_SCAN_A,
                               K_SCAN_C, K_SCATTER, K_SORT, K_STATS,
                               K_SUM_PART, K_SUM_FINAL, K_CVT_STEP, K_ENERGY,
                               K_REC_FOLD};
    static const int k1024[] = {K_SCAN_B};
    static const int kcell[] = {K_FAST, K_BIG};
    static const int k1[] = {K_FINAL};
    return psos_fit(c, k256, (int)(sizeof k256 / sizeof k256[0]), VOR_TG) &&
           psos_fit(c, k1024, 1, 1024u) && psos_fit(c, kcell, 2, VOR_CELL_TG) &&
           psos_fit(c, k1, 1, 1u);
}

static int sd_fit(vor_gpu_cache *c)
{
    static const int ks[] = {K_MASS_PART, K_MASS_FOLD, K_SETW, K_SD_K0,
                             K_SD_K1, K_SD_K2, K_SD_K3, K_SD_K4, K_SD_K5,
                             K_SD_K6, K_SD_K7, K_SD_K8, K_SD_K9, K_SD_K10,
                             K_SD_K11, K_SD_K12, K_SD_K13, K_SD_C0, K_SD_C1,
                             K_SD_C2, K_SD_C3, K_SD_C4, K_SD_T0, K_SD_T1,
                             K_SD_T2, K_SD_F0, K_SD_F1, K_SD_F2, K_SD_F3};
    return base_fit(c) && psos_fit(c, ks, (int)(sizeof ks / sizeof ks[0]), VOR_TG);
}

static int edt_fit(vor_gpu_cache *c)
{
    static const int ks[] = {K_EDT_X, K_EDT_Y, K_EDT_Z, K_EDT_PART};
    static const int k1[] = {K_FINAL};
    return psos_fit(c, ks, 4, VOR_TG) && psos_fit(c, k1, 1, 1u) &&
           psos_fit(c, (const int[]){K_ZERO}, 1, VOR_TG);
}

// ---------------------------------------------------------------------------
// 1-2. Cells
// ---------------------------------------------------------------------------

typedef struct cells_args {
    mref sites, wts;
    mref out[8];
} cells_args;

static const uint32_t g_cell_bytes[8] = {4u, 12u, 4u, 4u, 16u, 4u, 4u, 4u};

static uint32_t cells_want(const cells_args *a)
{
    static const uint32_t bits[8] = {0u, W_CEN, W_AREA, W_MOM, W_TOPO, W_NBR,
                                     W_NAREA, W_NHESS};
    uint32_t w = a->wts.b != nil ? W_WEIGHTS : 0u;
    for (int k = 1; k < 8; k++) {
        if (a->out[k].b != nil) w |= bits[k];
    }
    return w;
}

static void need_cells(vor_need *need, const vor_gp *gp, int stats)
{
    need_grid(need, gp);
    if (stats) {
        need->priv[SC_STATS] = (size_t)gp->n * 16u;
        need->sh[SH_PART] = (size_t)div_up(gp->n, VOR_TG) * 48u;
    }
}

// The GPU share: cells of sites [0, split), with the whole grid.
static bm_status cells_core(bm_gpu_voronoi *ctx, id<MTLCommandBuffer> cb,
                            BmVorScratch *sc, uint32_t n, uint32_t split,
                            const cells_args *a, const bm_voronoi_params *p,
                            int stats, mref sum, int raw)
{
    vor_gpu_cache *c = ctx->cache;
    vor_gp gp;
    gp_fill(&gp, n, p->length, p->flags);
    gp.split = split;
    gp.max_nbr = p->max_nbr;
    gp.want = cells_want(a) | (stats ? W_STATS : 0u);
    vor_cbind ob;
    memset(&ob, 0, sizeof ob);
    for (int k = 0; k < 8; k++) ob.o[k] = a->out[k];
    if (stats) ob.o[8] = mr(sc->_priv[SC_STATS], 0u, (size_t)n * 16u);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, VOR_ACC_WORDS);
    if (a->wts.b != nil) enc_weights_scan(enc, c, sc, &gp, a->wts);
    enc_grid_build(enc, c, sc, &gp, a->sites, a->wts, A_FIN);
    enc_cells(enc, c, sc, &gp, a->sites, a->wts, &ob, nil);
    if (stats) enc_stats(enc, c, sc, split);
    enc_finalize(enc, c, sc, sum, raw, n, 1u, 0u);
    [enc endEncoding];
    return BM_OK;
}

static bm_status cells_validate(uint32_t n, const cells_args *a,
                                const bm_voronoi_params *p, mref sum)
{
    if (!ref_req(a->sites) || !ref_req(a->out[0]) || !ref_ok(sum)) {
        return BM_ERR_ARG;
    }
    if (a->wts.b != nil && !ref_req(a->wts)) return BM_ERR_ARG;
    for (int k = 1; k < 8; k++) {
        if (!ref_ok(a->out[k])) return BM_ERR_ARG;
    }
    if (p->max_nbr == 0u &&
        (a->out[5].b != nil || a->out[6].b != nil || a->out[7].b != nil)) {
        return BM_ERR_ARG;
    }
    const mref ins[2] = {a->sites, a->wts};
    mref outs[9];
    for (int k = 0; k < 8; k++) outs[k] = a->out[k];
    outs[8] = sum;
    (void)n;
    return check_alias(outs, NULL, 9, ins, 2);
}

static cells_args cells_refs(uint32_t n, bm_voronoi_buf sites,
                             bm_voronoi_buf weights,
                             const bm_voronoi_gpu_cells_out *out,
                             uint32_t max_nbr)
{
    cells_args a;
    memset(&a, 0, sizeof a);
    a.sites = vref(sites, (size_t)n * 12u);
    if (weights.buf != NULL) a.wts = vref(weights, (size_t)n * 4u);
    const bm_voronoi_buf bs[8] = {out->volume, out->centroid, out->area,
                                  out->moment, out->topo, out->nbr,
                                  out->nbr_area, out->nbr_hess};
    for (int k = 0; k < 8; k++) {
        const size_t per = k >= 5 ? (size_t)max_nbr * 4u : g_cell_bytes[k];
        if (bs[k].buf != NULL) a.out[k] = vref(bs[k], (size_t)n * per);
    }
    return a;
}

// Host fold of the GPU cell totals records over sites [0, split).
static void cells_gpu_totals(const float *part, uint32_t split, double *t)
{
    t[0] = t[1] = t[2] = t[5] = t[6] = t[7] = 0.0;
    t[3] = INFINITY;
    t[4] = -INFINITY;
    const uint32_t ng = div_up(split, VOR_TG);
    for (uint32_t g = 0u; g < ng; g++) {
        const float *r = part + 12u * g;
        uint32_t snf, mnf, seb;
        memcpy(&snf, &r[8], 4u);
        memcpy(&mnf, &r[9], 4u);
        memcpy(&seb, &r[10], 4u);
        t[0] += (double)r[0] + (double)r[1];
        t[1] += (double)r[2] + (double)r[3];
        t[2] += (double)r[4] + (double)r[5];
        if ((double)r[6] < t[3]) t[3] = (double)r[6];
        if ((double)r[7] > t[4]) t[4] = (double)r[7];
        t[5] += (double)snf;
        if ((double)mnf > t[6]) t[6] = (double)mnf;
        t[7] += (double)seb;
    }
    if (split == 0u) t[3] = t[4] = 0.0;
}

// ---------------------------------------------------------------------------
// Synchronous drivers
// ---------------------------------------------------------------------------

typedef uint32_t (^vor_split_fn)(double frac);
typedef bm_status (^vor_need_fn)(uint32_t split, vor_need *need);
typedef bm_status (^vor_enc_fn)(id<MTLCommandBuffer> cb, BmVorScratch *sc,
                                uint32_t split);
typedef void (^vor_cpu_fn)(uint32_t split);
typedef bm_status (^vor_post_fn)(uint32_t split, BmVorScratch *sc,
                                 const uint32_t *raw);

typedef struct vor_run {
    int op;
    uint64_t key;
    uint32_t total;
    double init_frac;
    bm_voronoi_mode eff;
    int timing;
} vor_run;

// One command buffer for the GPU share of items [0, split), the CPU share
// [split, total) on the calling thread meanwhile, then post_fn merges both
// sides' flags into the status (lock held). split_fn returns the GPU item
// count (0: no aligned split, so the GPU runs alone); a chosen fraction
// <= 0 runs the CPU alone.
static bm_status vor_drive(bm_gpu_voronoi *ctx, const vor_run *r,
                           NS_NOESCAPE vor_split_fn split_fn,
                           NS_NOESCAPE vor_need_fn need_fn,
                           NS_NOESCAPE vor_enc_fn enc_fn,
                           NS_NOESCAPE vor_cpu_fn cpu_fn,
                           NS_NOESCAPE vor_post_fn post_fn,
                           uint32_t *split_out, double *gpu_ns_out)
{
    static const uint32_t zero_raw[VOR_RAW_WORDS] = {0};
    *split_out = r->total;
    *gpu_ns_out = 0.0;
    pthread_mutex_lock(&ctx->lock);
    BmVorScratch *sc = ctx->sync_scratch;
    uint32_t split = r->total;
    int cal_wait = 0, gpu_alone = 0, cpu_alone = 0;
    if (r->eff == BM_VORONOI_HETERO) {
        cal_wait = want_hetero_cal_wait(ctx, r->op, r->key);
        const double work = (double)r->total;
        const double frac =
            hetero_choose_frac(ctx, r->op, r->key, work, r->init_frac);
        const int plan = hetero_plan_for_call(ctx, r->op, r->key, work);
        if ((frac <= 0.0 || plan == PLAN_CPU) &&
            ctx->user_split_frac == 0.0f) {
            cpu_alone = 1;
        } else if (plan == PLAN_GPU) {
            gpu_alone = 1;
        } else {
            split = split_fn(frac);
            if (split == 0u) split = r->total;
        }
    }
    if (cpu_alone) {
        const int adaptive = ctx->user_split_frac == 0.0f;
        *split_out = 0u;
        pthread_mutex_unlock(&ctx->lock);
        const uint64_t t_c0 = bm_cpu_now_ns();
        cpu_fn(0u);
        const uint64_t wall = bm_cpu_now_ns() - t_c0;
        const bm_status cst = post_fn(0u, nil, zero_raw);
        if (adaptive) {
            pthread_mutex_lock(&ctx->lock);
            if (ctx->user_split_frac == 0.0f) {
                vor_hetero_state *tr = &ctx->hetero[r->op];
                if (cst != BM_OK) {
                    if (tr->key == r->key) hetero_next_call(tr);
                } else {
                    hetero_record_plan(ctx, r->op, r->key, PLAN_CPU, wall);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
        }
        return cst;
    }
    vor_need need;
    bm_status st = need_fn(split, &need);
    if (st == BM_OK && !sc_prepare(sc, ctx->dev, &need)) st = BM_ERR_MEMORY;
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
    const uint32_t *raw = (const uint32_t *)sc->_sh[SH_RAW].contents;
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
        cpu_fn(split);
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
        const bm_status fst = gst == BM_OK ? post_fn(split, sc, raw) : gst;
        if (fst == BM_OK) {
            const int used_wait_ts = (sig == 0ull);
            const uint64_t lns =
                (used_wait_ts && gpu_ns > 0.0)
                    ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns, cpu_ns)
                    : 0ull;
            if (r->eff == BM_VORONOI_HETERO) {
                hetero_record(ctx, r->op, r->key, (double)split,
                              (double)(r->total - split), (uint64_t)gpu_ns,
                              cpu_ns, lns, used_wait_ts,
                              !cal_wait || r->timing, wall);
            }
        } else if (r->eff == BM_VORONOI_HETERO &&
                   ctx->user_split_frac == 0.0f &&
                   ctx->hetero[r->op].key == r->key) {
            hetero_next_call(&ctx->hetero[r->op]);
        }
        *split_out = split;
        *gpu_ns_out = gpu_ns;
        pthread_mutex_unlock(&ctx->lock);
        return fst;
    }
    double gpu_ns = 0.0;
    const uint64_t t_g0 = bm_cpu_now_ns();
    st = commit_and_wait_locked(ctx, cb, r->timing ? &gpu_ns : NULL);
    if (st == BM_OK) st = post_fn(split, sc, raw);
    if (r->eff == BM_VORONOI_HETERO && ctx->user_split_frac == 0.0f) {
        if (st == BM_OK && gpu_alone) {
            hetero_record_plan(ctx, r->op, r->key, PLAN_GPU,
                               bm_cpu_now_ns() - t_g0);
        } else if (ctx->hetero[r->op].key == r->key) {
            hetero_next_call(&ctx->hetero[r->op]);
        }
    }
    *gpu_ns_out = gpu_ns;
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

// One command buffer on the GPU alone (lock held throughout); post_fn reads
// the scratch after the run.
static bm_status vor_gpu_only(bm_gpu_voronoi *ctx, const vor_need *need,
                              NS_NOESCAPE vor_enc_fn enc_fn, int timing,
                              NS_NOESCAPE vor_post_fn post_fn,
                              double *gpu_ns_out)
{
    *gpu_ns_out = 0.0;
    pthread_mutex_lock(&ctx->lock);
    BmVorScratch *sc = ctx->sync_scratch;
    bm_status st = sc_prepare(sc, ctx->dev, need) ? BM_OK : BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = nil;
    if (st == BM_OK) {
        cb = [ctx->queue commandBuffer];
        if (cb == nil) st = BM_ERR_METAL;
    }
    if (st == BM_OK) st = enc_fn(cb, sc, 0u);
    double gpu_ns = 0.0;
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, timing ? &gpu_ns : NULL);
    }
    if (st == BM_OK) {
        st = post_fn(0u, sc, (const uint32_t *)sc->_sh[SH_RAW].contents);
    }
    *gpu_ns_out = gpu_ns;
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

// GPU item count near total * frac at which every output's boundary byte
// (offset + count * bytes) starts a 128-byte line, or 0 when none exists.
static uint32_t aligned_split(uint32_t total, double frac, const mref *outs,
                              const uint32_t *bytes, int no)
{
    if (total < 2u) return 0u;
    int64_t target = (int64_t)f64_to_u64_nearest((double)total * frac);
    if (target < 1) target = 1;
    if (target > (int64_t)total - 1) target = (int64_t)total - 1;
    for (int64_t d = 0; d <= 4096; d++) {
        for (int sgn = 0; sgn < 2; sgn++) {
            const int64_t s = sgn != 0 ? target - d : target + d;
            if (s < 1 || s >= (int64_t)total || (sgn != 0 && d == 0)) continue;
            int ok = 1;
            for (int k = 0; k < no && ok; k++) {
                if (outs[k].b == nil) continue;
                ok = ((outs[k].off + (size_t)s * bytes[k]) & 127u) == 0u;
            }
            if (ok) return (uint32_t)s;
        }
    }
    return 0u;
}

static bm_status cells_sync(bm_gpu_voronoi *ctx, uint32_t n,
                            bm_voronoi_buf sites, bm_voronoi_buf weights,
                            const bm_voronoi_gpu_cells_out *out,
                            const bm_voronoi_params *p, bm_voronoi_info *info)
{
    if (ctx == NULL || out == NULL) return BM_ERR_ARG;
    bm_status st = bm_voronoi_params_check(p);
    if (st != BM_OK) return st;
    if (n < 1u || n > BM_VORONOI_MAX_SITES) return BM_ERR_RANGE;
    @autoreleasepool {
        const cells_args a = cells_refs(n, sites, weights, out, p->max_nbr);
        st = cells_validate(n, &a, p, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_zero(info);
        const mref refs[10] = {a.sites, a.wts, a.out[0], a.out[1], a.out[2],
                               a.out[3], a.out[4], a.out[5], a.out[6],
                               a.out[7]};
        bm_voronoi_mode eff;
        st = pick_mode(ctx, refs, 10, n, VOR_AUTO_GPU_MIN_SITES, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_VORONOI_GPU && ctx->mode == BM_VORONOI_AUTO &&
            !wants_priv(refs, 10) &&
            sites_dup_heavy(n, (const float *)ptr_at(a.sites), p->length)) {
            eff = BM_VORONOI_CPU;
        }
        if (eff == BM_VORONOI_CPU || eff == BM_VORONOI_HETERO) {
            uint32_t f = bm_voronoi_sites_flags(n, (const float *)ptr_at(a.sites),
                                                p->length);
            if (a.wts.b != nil && !(f & F_NF)) {
                f |= bm_voronoi_weights_flags(n, (const float *)ptr_at(a.wts),
                                              p->length);
            }
            if (f != 0u) return flag_status(f);
        }
        bm_voronoi_cells_out co;
        co.volume = (float *)ptr_at(a.out[0]);
        co.centroid = (float *)ptr_at(a.out[1]);
        co.area = (float *)ptr_at(a.out[2]);
        co.moment = (float *)ptr_at(a.out[3]);
        co.topo = (uint32_t *)ptr_at(a.out[4]);
        co.nbr = (uint32_t *)ptr_at(a.out[5]);
        co.nbr_area = (float *)ptr_at(a.out[6]);
        co.nbr_hess = (float *)ptr_at(a.out[7]);
        if (eff == BM_VORONOI_CPU) {
            const float *cs = (const float *)ptr_at(a.sites);
            if (a.wts.b == nil) {
                return bm_cpu_voronoi_cells3d_f32(n, cs, &co, p, info);
            }
            return bm_cpu_voronoi_power3d_f32(n, cs, (const float *)ptr_at(a.wts),
                                              &co, p, info);
        }
        vor_gpu_cache *c = ctx->cache;
        if (!base_fit(c)) return BM_ERR_METAL;
        const int stats = info != NULL;
        const int op = a.wts.b != nil ? OP_POWER : OP_CELLS;
        const vor_run r = {op,
                           shape_key(n, p->flags, p->max_nbr, cells_want(&a),
                                     (uint32_t)op, 0u),
                           n, 0.85, eff, info != NULL};
        __block uint32_t cflags = 0u;
        __block uint32_t empty = 0u;
        double ct_s[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double gt_s[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double *const ct = ct_s;
        double *const gt = gt_s;
        uint32_t split = n;
        double gpu_ns = 0.0;
        st = vor_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                uint32_t bytes[8];
                for (int k = 0; k < 8; k++) {
                    bytes[k] = k >= 5 ? p->max_nbr * 4u : g_cell_bytes[k];
                }
                return aligned_split(n, fr, a.out, bytes, 8);
            },
            ^bm_status(uint32_t sp, vor_need *need) {
                vor_gp gp;
                gp_fill(&gp, n, p->length, p->flags);
                (void)sp;
                need_cells(need, &gp, stats);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmVorScratch *sc, uint32_t sp) {
                return cells_core(ctx, cb, sc, n, sp, &a, p, stats,
                                  mr(nil, 0u, 0u), 1);
            },
            ^(uint32_t sp) {
                cflags = bm_voronoi_cpu_cells_range(
                    n, (const float *)ptr_at(a.sites),
                    (const float *)ptr_at(a.wts), &co, p, sp, n,
                    stats ? ct : NULL);
                if (stats) {
                    for (uint32_t i = sp; i < n; i++) empty += co.volume[i] == 0.0f;
                }
            },
            ^bm_status(uint32_t sp, BmVorScratch *sc, const uint32_t *raw) {
                if (cflags & 0x100u) return BM_ERR_MEMORY;
                if (stats && sp > 0u && sc != nil) {
                    cells_gpu_totals((const float *)sc->_sh[SH_PART].contents,
                                     sp, gt);
                }
                if (sp > 0u) empty += raw[8u + A_EMPTY];
                const uint32_t gi = sp > 0u ? raw[8u + A_FIN] : 0u;
                const uint32_t go = sp > 0u ? raw[8u + A_FOUT] : 0u;
                return flags_status(gi, go | cflags);
            },
            &split, &gpu_ns);
        if (info != NULL && st != BM_ERR_METAL && st != BM_ERR_GPU &&
            st != BM_ERR_MEMORY) {
            info->gpu_items = split;
            info->cpu_items = n - split;
            info->gpu_ns = gpu_ns;
            info->events = empty;
            const int has_g = split > 0u, has_c = split < n;
            for (int k = 0; k < 8; k++) {
                if (k == 3) {
                    info->totals[k] = has_g && has_c ? fmin(gt[k], ct[k])
                                                     : (has_g ? gt[k] : ct[k]);
                } else if (k == 4 || k == 6) {
                    info->totals[k] = has_g && has_c ? fmax(gt[k], ct[k])
                                                     : (has_g ? gt[k] : ct[k]);
                } else {
                    info->totals[k] = gt[k] + ct[k];
                }
            }
            if (st == BM_OK) st = info_finite_status(info);
        }
        return st;
    }
}

bm_status bm_gpu_voronoi_cells3d_f32(bm_gpu_voronoi *ctx, uint32_t n,
                                     bm_voronoi_buf sites,
                                     const bm_voronoi_gpu_cells_out *out,
                                     const bm_voronoi_params *params,
                                     bm_voronoi_info *info)
{
    const bm_voronoi_buf none = {NULL, 0u};
    return cells_sync(ctx, n, sites, none, out, params, info);
}

bm_status bm_gpu_voronoi_power3d_f32(bm_gpu_voronoi *ctx, uint32_t n,
                                     bm_voronoi_buf sites,
                                     bm_voronoi_buf weights,
                                     const bm_voronoi_gpu_cells_out *out,
                                     const bm_voronoi_params *params,
                                     bm_voronoi_info *info)
{
    if (weights.buf == NULL) return BM_ERR_ARG;
    return cells_sync(ctx, n, sites, weights, out, params, info);
}

// ---------------------------------------------------------------------------
// 3. Centroidal Voronoi tessellation (one command buffer)
// ---------------------------------------------------------------------------

typedef struct cvt_args {
    mref sites, sites_out, volume, energy;
} cvt_args;

static void need_cvt(vor_need *need, const vor_gp *gp, uint32_t iters)
{
    need_grid(need, gp);
    const size_t n = gp->n;
    need->priv[SC_CLOC] = n * 12u;
    need->priv[SC_MOM] = n * 4u;
    need->priv[SC_SUMP] = (size_t)div_up(gp->n, VOR_TG) * 8u;
    need->sh[SH_AUX] = ((size_t)iters + 2u) * 8u;
}

static bm_status cvt_core(bm_gpu_voronoi *ctx, id<MTLCommandBuffer> cb,
                          BmVorScratch *sc, uint32_t n, const cvt_args *a,
                          const bm_voronoi_cvt_params *p, int stats, mref sum,
                          int raw)
{
    vor_gpu_cache *c = ctx->cache;
    vor_gp gp;
    gp_fill(&gp, n, p->length, p->flags);
    gp.want = W_CLOC | W_MOM;
    vor_cbind ob;
    memset(&ob, 0, sizeof ob);
    ob.o[0] = a->volume;
    ob.o[3] = mr(sc->_priv[SC_MOM], 0u, (size_t)n * 4u);
    ob.o[9] = mr(sc->_priv[SC_CLOC], 0u, (size_t)n * 12u);
    const uint32_t K = p->n_iters;
    id<MTLBuffer> eh = sc->_sh[SH_AUX];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, VOR_ACC_WORDS);
    enc_copy(enc, c, a->sites, a->sites_out, 3u * n);
    const mref none = mr(nil, 0u, 0u);
    for (uint32_t k = 0u; k <= K; k++) {
        enc_grid_build(enc, c, sc, &gp, a->sites_out, none,
                       k == 0u ? A_FIN : A_FOUT);
        enc_cells(enc, c, sc, &gp, a->sites_out, none, &ob, nil);
        enc_sum(enc, c, sc, ob.o[3], n, eh, k);
        if (k == K) break;
        id<MTLComputePipelineState> pso = vor_pso(c, K_CVT_STEP);
        [enc setComputePipelineState:pso];
        [enc setBuffer:a->sites_out.b offset:a->sites_out.off atIndex:0u];
        [enc setBuffer:sc->_priv[SC_CLOC] offset:0u atIndex:1u];
        [enc setBytes:&gp length:sizeof gp atIndex:2u];
        [enc setBytes:&p->omega length:sizeof p->omega atIndex:3u];
        enc_threads(enc, pso, 3ull * n);
    }
    if (a->energy.b != nil) {
        const uint32_t m = K + 1u;
        id<MTLComputePipelineState> pso = vor_pso(c, K_ENERGY);
        [enc setComputePipelineState:pso];
        [enc setBuffer:eh offset:0u atIndex:0u];
        [enc setBuffer:a->energy.b offset:a->energy.off atIndex:1u];
        [enc setBytes:&m length:sizeof m atIndex:2u];
        enc_groups(enc, div_up(m, VOR_TG), VOR_TG);
    }
    if (stats) enc_sum(enc, c, sc, a->volume, n, eh, K + 1u);
    enc_finalize(enc, c, sc, sum, raw, n, 2u, K);
    [enc endEncoding];
    return BM_OK;
}

static bm_status cvt_validate(const cvt_args *a, mref sum)
{
    if (!ref_req(a->sites) || !ref_req(a->sites_out) || !ref_req(a->volume) ||
        !ref_ok(a->energy) || !ref_ok(sum)) {
        return BM_ERR_ARG;
    }
    const mref outs[4] = {a->sites_out, a->volume, a->energy, sum};
    return check_alias(outs, NULL, 4, &a->sites, 1);
}

static cvt_args cvt_refs(uint32_t n, bm_voronoi_buf sites,
                         bm_voronoi_buf sites_out, bm_voronoi_buf volume,
                         bm_voronoi_buf energy, uint32_t iters)
{
    cvt_args a;
    a.sites = vref(sites, (size_t)n * 12u);
    a.sites_out = vref(sites_out, (size_t)n * 12u);
    a.volume = vref(volume, (size_t)n * 4u);
    a.energy = vref(energy, ((size_t)iters + 1u) * 4u);
    return a;
}

static double pair_sum(const float *eh, uint32_t k)
{
    return (double)eh[2u * k] + (double)eh[2u * k + 1u];
}

bm_status bm_gpu_voronoi_cvt3d_f32(bm_gpu_voronoi *ctx, uint32_t n,
                                   bm_voronoi_buf sites,
                                   bm_voronoi_buf sites_out,
                                   bm_voronoi_buf volume,
                                   bm_voronoi_buf energy,
                                   const bm_voronoi_cvt_params *p,
                                   bm_voronoi_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_voronoi_cvt_params_check(p);
    if (st != BM_OK) return st;
    if (n < 1u || n > BM_VORONOI_MAX_SITES) return BM_ERR_RANGE;
    @autoreleasepool {
        const cvt_args a = cvt_refs(n, sites, sites_out, volume, energy, p->n_iters);
        st = cvt_validate(&a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_zero(info);
        const mref refs[4] = {a.sites, a.sites_out, a.volume, a.energy};
        bm_voronoi_mode eff;
        st = pick_mode(ctx, refs, 4, n, VOR_AUTO_GPU_MIN_SITES, &eff);
        if (st != BM_OK) return st;
        const uint64_t key = shape_key(n, p->n_iters, p->flags,
                                       a.energy.b != nil ? 1u : 0u, 3u, 0u);
        const int plan = solo_begin(ctx, eff, SV_CVT, key);
        const uint64_t t0 = bm_cpu_now_ns();
        if (plan == PLAN_CPU) {
            st = bm_cpu_voronoi_cvt3d_f32(n, (const float *)ptr_at(a.sites),
                                          (float *)ptr_at(a.sites_out),
                                          (float *)ptr_at(a.volume),
                                          (float *)ptr_at(a.energy), p, info);
            solo_end(ctx, eff, SV_CVT, key, PLAN_CPU, t0, st);
            return st;
        }
        vor_gpu_cache *c = ctx->cache;
        if (!base_fit(c)) return BM_ERR_METAL;
        const int stats = info != NULL;
        vor_gp gp;
        gp_fill(&gp, n, p->length, p->flags);
        vor_need need;
        need_cvt(&need, &gp, p->n_iters);
        const uint32_t K = p->n_iters;
        double t_s[4] = {0.0, 0.0, 0.0, 0.0};
        double *const t = t_s;
        double gpu_ns = 0.0;
        st = vor_gpu_only(
            ctx, &need,
            ^bm_status(id<MTLCommandBuffer> cb, BmVorScratch *sc, uint32_t sp) {
                (void)sp;
                return cvt_core(ctx, cb, sc, n, &a, p, stats, mr(nil, 0u, 0u), 1);
            },
            info != NULL,
            ^bm_status(uint32_t sp, BmVorScratch *sc, const uint32_t *raw) {
                (void)sp;
                if (stats) {
                    const float *eh = (const float *)sc->_sh[SH_AUX].contents;
                    double rise = -INFINITY;
                    for (uint32_t k = 1u; k <= K; k++) {
                        const double d = pair_sum(eh, k) - pair_sum(eh, k - 1u);
                        if (d > rise) rise = d;
                    }
                    t[0] = pair_sum(eh, K + 1u);
                    t[1] = pair_sum(eh, 0u);
                    t[2] = pair_sum(eh, K);
                    t[3] = rise;
                }
                return code_status(raw[2]);
            },
            &gpu_ns);
        if (info != NULL && st != BM_ERR_METAL && st != BM_ERR_GPU &&
            st != BM_ERR_MEMORY) {
            info->gpu_items = n;
            info->iterations = K;
            info->gpu_ns = gpu_ns;
            for (int k = 0; k < 4; k++) info->totals[k] = t[k];
            if (st == BM_OK) st = info_finite_status(info);
        }
        solo_end(ctx, eff, SV_CVT, key, PLAN_GPU, t0, st);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 4. Semi-discrete optimal transport (one command buffer, device-gated)
// ---------------------------------------------------------------------------

typedef struct sdot_args {
    mref sites, mass, weights, volume;
} sdot_args;

static void need_sdot(vor_need *need, const vor_gp *gp)
{
    need_grid(need, gp);
    const size_t n = gp->n;
    need->priv[SC_CTL] = (size_t)VOR_CTL_WORDS * 4u;
    need->priv[SC_ARGS] = (size_t)VOR_ARG_SLOTS * 12u;
    need->priv[SC_SD] = n * 8u * 4u;
    need->priv[SC_VV] = n * 2u * 4u;
    need->priv[SC_TAB] = n * 2u * VOR_K * 4u;
    need->priv[SC_HES] = n * 2u * VOR_K * 4u;
    need->priv[SC_RECP] = (size_t)div_up(gp->n, VOR_TG) * VOR_REC_BYTES;
}

static void bind_sd(id<MTLComputeCommandEncoder> enc, BmVorScratch *sc,
                    const sdot_args *a, uint32_t n, const vor_sdp *q)
{
    id<MTLBuffer> sd = sc->_priv[SC_SD];
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    [enc setBuffer:a->mass.b offset:a->mass.off atIndex:0u];
    for (uint32_t k = 0u; k < 7u; k++) {
        [enc setBuffer:sd offset:(size_t)k * n * 4u atIndex:1u + k];
    }
    [enc setBuffer:sc->_priv[SC_VV] offset:0u atIndex:8u];
    [enc setBuffer:sc->_priv[SC_TAB] offset:0u atIndex:9u];
    [enc setBuffer:sc->_priv[SC_HES] offset:0u atIndex:10u];
    [enc setBuffer:sc->_priv[SC_CTL] offset:0u atIndex:11u];
    [enc setBuffer:sc->_priv[SC_ARGS] offset:0u atIndex:12u];
    [enc setBuffer:sc->_priv[SC_RECP] offset:0u atIndex:13u];
    [enc setBytes:q length:sizeof *q atIndex:14u];
    [enc setBuffer:acc offset:0u atIndex:15u];
    [enc setBuffer:a->weights.b offset:a->weights.off atIndex:16u];
    [enc setBuffer:(a->volume.b != nil ? a->volume.b : acc)
            offset:(a->volume.b != nil ? a->volume.off : 0u)
           atIndex:17u];
}

static void sd_go(id<MTLComputeCommandEncoder> enc, vor_gpu_cache *c, int k,
                  uint32_t groups)
{
    [enc setComputePipelineState:vor_pso(c, k)];
    enc_groups(enc, groups, VOR_TG);
}

static void sd_ind(id<MTLComputeCommandEncoder> enc, vor_gpu_cache *c, int k,
                   id<MTLBuffer> args, uint32_t slot)
{
    [enc setComputePipelineState:vor_pso(c, k)];
    [enc dispatchThreadgroupsWithIndirectBuffer:args
                           indirectBufferOffset:(NSUInteger)slot * 12u
                          threadsPerThreadgroup:MTLSizeMake(VOR_TG, 1u, 1u)];
}

static void sd_setw(id<MTLComputeCommandEncoder> enc, vor_gpu_cache *c,
                    BmVorScratch *sc, uint32_t n, uint32_t mode)
{
    id<MTLBuffer> sd = sc->_priv[SC_SD];
    const uint32_t q[2] = {n, mode};
    [enc setComputePipelineState:vor_pso(c, K_SETW)];
    [enc setBuffer:sd offset:0u atIndex:0u];
    [enc setBuffer:sd offset:(size_t)n * 4u atIndex:1u];
    [enc setBuffer:sd offset:(size_t)n * 7u * 4u atIndex:2u];
    [enc setBuffer:sc->_priv[SC_POS] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[SC_ORDER] offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[SC_CTL] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:6u];
    [enc setBytes:q length:sizeof q atIndex:7u];
    if (mode == 0u) {
        enc_groups(enc, div_up(n, VOR_TG), VOR_TG);
    } else {
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                               indirectBufferOffset:(NSUInteger)S_TRIAL_N * 12u
                              threadsPerThreadgroup:MTLSizeMake(VOR_TG, 1u, 1u)];
    }
}

static bm_status sdot_core(bm_gpu_voronoi *ctx, id<MTLCommandBuffer> cb,
                           BmVorScratch *sc, uint32_t n, const sdot_args *a,
                           const bm_voronoi_sdot_params *p, mref sum, int raw)
{
    vor_gpu_cache *c = ctx->cache;
    vor_gp gp;
    gp_fill(&gp, n, p->length, p->flags);
    gp.want = W_SDOT | W_WEIGHTS | W_NBR | W_NHESS;
    const uint32_t ntg = div_up(n, VOR_TG);
    vor_sdp q = {n, ntg, p->tol, p->cg_tol, div_up(n, VOR_CELL_TG),
                 VOR_BIG_SLOTS / VOR_CELL_TG, 0u, a->volume.b != nil ? 1u : 0u};
    vor_cbind ob;
    memset(&ob, 0, sizeof ob);
    ob.o[0] = mr(sc->_priv[SC_VV], 0u, (size_t)n * 8u);
    ob.o[5] = mr(sc->_priv[SC_TAB], 0u, (size_t)n * 2u * VOR_K * 4u);
    ob.o[7] = mr(sc->_priv[SC_HES], 0u, (size_t)n * 2u * VOR_K * 4u);
    const mref wf = mr(sc->_priv[SC_SD], (size_t)n * 7u * 4u, (size_t)n * 4u);
    id<MTLBuffer> args = sc->_priv[SC_ARGS];
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    const double vol = (double)p->length[0] * p->length[1] * p->length[2];
    const mref none = mr(nil, 0u, 0u);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, acc, 0u, VOR_ACC_WORDS);
    enc_weights_scan(enc, c, sc, &gp, a->weights);
    enc_grid_build(enc, c, sc, &gp, a->sites, none, A_FIN);
    {
        uint32_t nb;
        memcpy(&nb, &n, 4u);
        float qm[4];
        memcpy(&qm[0], &nb, 4u);
        qm[1] = (float)(VOR_MASS_MIN_REL * vol / (double)n);
        qm[2] = 0.0f;
        qm[3] = 0.0f;
        [enc setComputePipelineState:vor_pso(c, K_MASS_PART)];
        [enc setBuffer:a->mass.b offset:a->mass.off atIndex:0u];
        [enc setBuffer:sc->_priv[SC_RECP] offset:0u atIndex:1u];
        [enc setBytes:qm length:sizeof qm atIndex:2u];
        [enc setBuffer:acc offset:0u atIndex:3u];
        enc_groups(enc, ntg, VOR_TG);
        float qf[4];
        memcpy(&qf[0], &ntg, 4u);
        qf[1] = (float)vol;
        qf[2] = VOR_MASS_SUM_TOL;
        qf[3] = 0.0f;
        [enc setComputePipelineState:vor_pso(c, K_MASS_FOLD)];
        [enc setBuffer:sc->_priv[SC_RECP] offset:0u atIndex:0u];
        [enc setBytes:qf length:sizeof qf atIndex:1u];
        [enc setBuffer:acc offset:0u atIndex:2u];
        enc_groups(enc, 1u, VOR_TG);
    }
    bind_sd(enc, sc, a, n, &q);
    sd_go(enc, c, K_SD_K0, ntg);
    sd_go(enc, c, K_SD_K1, 1u);
    sd_go(enc, c, K_SD_K2, ntg);
    sd_setw(enc, c, sc, n, 0u);
    gp.fword = A_FOUT;
    enc_cells(enc, c, sc, &gp, a->sites, wf, &ob, nil);
    bind_sd(enc, sc, a, n, &q);
    sd_go(enc, c, K_SD_K3, ntg);
    sd_go(enc, c, K_SD_K4, 1u);
    gp.fword = A_TFL;
    for (uint32_t it = 0u; it < p->max_newton; it++) {
        sd_ind(enc, c, K_SD_K5, args, S_NEWTON_1);
        sd_ind(enc, c, K_SD_K6, args, S_NEWTON_N);
        sd_ind(enc, c, K_SD_K7, args, S_NEWTON_1);
        sd_ind(enc, c, K_SD_K8, args, S_NEWTON_N);
        sd_ind(enc, c, K_SD_K9, args, S_NEWTON_1);
        for (uint32_t k = 0u; k < p->max_cg; k++) {
            sd_ind(enc, c, K_SD_C0, args, S_CG_N);
            sd_ind(enc, c, K_SD_C1, args, S_CG_1);
            sd_ind(enc, c, K_SD_C2, args, S_CG_N);
            sd_ind(enc, c, K_SD_C3, args, S_CG_1);
            sd_ind(enc, c, K_SD_C4, args, S_CG_N);
        }
        sd_ind(enc, c, K_SD_K10, args, S_NEWTON_N);
        sd_ind(enc, c, K_SD_K11, args, S_NEWTON_1);
        sd_ind(enc, c, K_SD_K12, args, S_NEWTON_N);
        for (uint32_t t = 0u; t < BM_VORONOI_SDOT_TRIALS; t++) {
            q.step = t;
            [enc setBytes:&q length:sizeof q atIndex:14u];
            sd_ind(enc, c, K_SD_T0, args, S_NEWTON_1);
            sd_setw(enc, c, sc, n, 1u);
            enc_cells(enc, c, sc, &gp, a->sites, wf, &ob, args);
            bind_sd(enc, sc, a, n, &q);
            sd_ind(enc, c, K_SD_T1, args, S_TRIAL_N);
            sd_ind(enc, c, K_SD_T2, args, S_TRIAL_1);
        }
        sd_ind(enc, c, K_SD_K13, args, S_NEWTON_1);
    }
    sd_go(enc, c, K_SD_F0, ntg);
    sd_go(enc, c, K_SD_F1, 1u);
    sd_go(enc, c, K_SD_F2, ntg);
    sd_go(enc, c, K_SD_F3, 1u);
    enc_finalize(enc, c, sc, sum, raw, n, 3u, 0u);
    [enc endEncoding];
    return BM_OK;
}

static bm_status sdot_validate(const sdot_args *a, mref sum)
{
    if (!ref_req(a->sites) || !ref_req(a->mass) || !ref_req(a->weights) ||
        !ref_ok(a->volume) || !ref_ok(sum)) {
        return BM_ERR_ARG;
    }
    const mref outs[3] = {a->weights, a->volume, sum};
    const int same[3] = {2, -1, -1};
    const mref ins[3] = {a->sites, a->mass, a->weights};
    return check_alias(outs, same, 3, ins, 3);
}

static sdot_args sdot_refs(uint32_t n, bm_voronoi_buf sites,
                           bm_voronoi_buf mass, bm_voronoi_buf weights,
                           bm_voronoi_buf volume)
{
    sdot_args a;
    a.sites = vref(sites, (size_t)n * 12u);
    a.mass = vref(mass, (size_t)n * 4u);
    a.weights = vref(weights, (size_t)n * 4u);
    a.volume = vref(volume, (size_t)n * 4u);
    return a;
}

bm_status bm_gpu_voronoi_sdot3d_f32(bm_gpu_voronoi *ctx, uint32_t n,
                                    bm_voronoi_buf sites, bm_voronoi_buf mass,
                                    bm_voronoi_buf weights,
                                    bm_voronoi_buf volume,
                                    const bm_voronoi_sdot_params *p,
                                    bm_voronoi_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_voronoi_sdot_params_check(p);
    if (st != BM_OK) return st;
    if (n < 1u || n > BM_VORONOI_MAX_SITES) return BM_ERR_RANGE;
    @autoreleasepool {
        const sdot_args a = sdot_refs(n, sites, mass, weights, volume);
        st = sdot_validate(&a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_zero(info);
        const mref refs[4] = {a.sites, a.mass, a.weights, a.volume};
        bm_voronoi_mode eff;
        st = pick_mode(ctx, refs, 4, n, VOR_AUTO_GPU_MIN_SITES, &eff);
        if (st != BM_OK) return st;
        const uint64_t key = shape_key(n, p->max_newton, p->max_cg, p->flags,
                                       4u, a.volume.b != nil ? 1u : 0u);
        const int plan = solo_begin(ctx, eff, SV_SDOT, key);
        const uint64_t t0 = bm_cpu_now_ns();
        if (plan == PLAN_CPU) {
            st = bm_cpu_voronoi_sdot3d_f32(n, (const float *)ptr_at(a.sites),
                                           (const float *)ptr_at(a.mass),
                                           (float *)ptr_at(a.weights),
                                           (float *)ptr_at(a.volume), p, info);
            solo_end(ctx, eff, SV_SDOT, key, PLAN_CPU, t0, st);
            return st;
        }
        vor_gpu_cache *c = ctx->cache;
        if (!sd_fit(c)) return BM_ERR_METAL;
        vor_gp gp;
        gp_fill(&gp, n, p->length, p->flags);
        vor_need need;
        need_sdot(&need, &gp);
        uint32_t w_s[VOR_RAW_WORDS];
        uint32_t *const w = w_s;
        memset(w_s, 0, sizeof w_s);
        double gpu_ns = 0.0;
        st = vor_gpu_only(
            ctx, &need,
            ^bm_status(id<MTLCommandBuffer> cb, BmVorScratch *sc, uint32_t sp) {
                (void)sp;
                return sdot_core(ctx, cb, sc, n, &a, p, mr(nil, 0u, 0u), 1);
            },
            info != NULL,
            ^bm_status(uint32_t sp, BmVorScratch *sc, const uint32_t *raw) {
                (void)sp;
                (void)sc;
                memcpy(w, raw, sizeof w_s);
                return code_status(raw[2]);
            },
            &gpu_ns);
        if (info != NULL && st != BM_ERR_METAL && st != BM_ERR_GPU &&
            st != BM_ERR_MEMORY) {
            info->gpu_items = n;
            info->iterations = w[3];
            info->residual = bits_f32(w[4]);
            info->events = w[5];
            info->cg_iters = w[6];
            info->gpu_ns = gpu_ns;
            info->totals[0] = (double)bits_f32(w[16u + C_VS]);
            info->totals[1] = (double)bits_f32(w[16u + C_WORST]);
            info->totals[2] = (double)bits_f32(w[16u + C_SP]);
            info->totals[3] = (double)bits_f32(w[16u + C_L1]);
            if (st == BM_OK) st = info_finite_status(info);
        }
        solo_end(ctx, eff, SV_SDOT, key, PLAN_GPU, t0, st);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 5. Exact distance transform
// ---------------------------------------------------------------------------

typedef struct edt_args {
    mref mask, dist, index;
} edt_args;

static int edp_fill(vor_edp *e, const bm_voronoi_edt_params *p)
{
    memset(e, 0, sizeof *e);
    uint64_t W[3];
    int32_t ex = 0;
    if (bm_voronoi_edt_metric(p, W, &ex) != BM_OK) return 0;
    e->nx = p->dims[0];
    e->ny = p->dims[1];
    e->nz = p->dims[2];
    e->e = ex;
    for (int a = 0; a < 3; a++) {
        e->w[2 * a] = (uint32_t)(W[a] & 0xFFFFFFFFu);
        e->w[2 * a + 1] = (uint32_t)(W[a] >> 32);
    }
    return 1;
}

static void need_edt(vor_need *need, size_t nv, int stats)
{
    memset(need, 0, sizeof *need);
    need->priv[SC_ACC] = 64u * 4u;
    need->sh[SH_RAW] = (size_t)VOR_RAW_WORDS * 4u;
    if (stats) {
        need->priv[SC_RECP] = (nv + VOR_TG - 1u) / VOR_TG * VOR_REC_BYTES;
        need->sh[SH_AUX] = VOR_REC_BYTES;
    }
}

// phase 0: rows and y columns of z planes [lo, hi); phase 1: z columns of
// y rows [lo, hi).
static void enc_edt_phase(id<MTLComputeCommandEncoder> enc, vor_gpu_cache *c,
                          BmVorScratch *sc, const edt_args *a,
                          const vor_edp *base, int phase, uint32_t lo,
                          uint32_t hi)
{
    if (hi <= lo) return;
    vor_edp e = *base;
    e.lo = lo;
    e.hi = hi;
    if (phase == 0) {
        id<MTLComputePipelineState> pso = vor_pso(c, K_EDT_X);
        [enc setComputePipelineState:pso];
        [enc setBuffer:a->mask.b offset:a->mask.off atIndex:0u];
        [enc setBuffer:a->index.b offset:a->index.off atIndex:1u];
        [enc setBytes:&e length:sizeof e atIndex:2u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:3u];
        enc_threads(enc, pso, (uint64_t)(hi - lo) * e.ny);
        pso = vor_pso(c, K_EDT_Y);
        [enc setComputePipelineState:pso];
        [enc setBuffer:a->index.b offset:a->index.off atIndex:0u];
        [enc setBuffer:a->dist.b offset:a->dist.off atIndex:1u];
        [enc setBytes:&e length:sizeof e atIndex:2u];
        enc_threads(enc, pso, (uint64_t)(hi - lo) * e.nx);
    } else {
        id<MTLComputePipelineState> pso = vor_pso(c, K_EDT_Z);
        [enc setComputePipelineState:pso];
        [enc setBuffer:a->index.b offset:a->index.off atIndex:0u];
        [enc setBuffer:a->dist.b offset:a->dist.off atIndex:1u];
        [enc setBytes:&e length:sizeof e atIndex:2u];
        enc_threads(enc, pso, (uint64_t)(hi - lo) * e.nx);
    }
}

// The GPU part of one command buffer: optional phase 0 over z planes
// [z0, z1), phase 1 over y rows [y0, y1), the totals and the summary.
static bm_status edt_core(bm_gpu_voronoi *ctx, id<MTLCommandBuffer> cb,
                          BmVorScratch *sc, const edt_args *a,
                          const bm_voronoi_edt_params *p, int zero_acc,
                          uint32_t z0, uint32_t z1, uint32_t y0, uint32_t y1,
                          int stats, mref sum, int raw)
{
    vor_gpu_cache *c = ctx->cache;
    vor_edp e;
    if (!edp_fill(&e, p)) return BM_ERR_ARG;
    const size_t nv = (size_t)e.nx * e.ny * e.nz;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (zero_acc) enc_zero(enc, c, sc->_priv[SC_ACC], 0u, VOR_ACC_WORDS);
    enc_edt_phase(enc, c, sc, a, &e, 0, z0, z1);
    enc_edt_phase(enc, c, sc, a, &e, 1, y0, y1);
    if (stats) {
        const uint32_t m = (uint32_t)nv;
        const uint32_t ng = div_up(m, VOR_TG);
        [enc setComputePipelineState:vor_pso(c, K_EDT_PART)];
        [enc setBuffer:a->dist.b offset:a->dist.off atIndex:0u];
        [enc setBuffer:sc->_priv[SC_RECP] offset:0u atIndex:1u];
        [enc setBytes:&m length:sizeof m atIndex:2u];
        enc_groups(enc, ng, VOR_TG);
        const uint32_t q[2] = {ng, 0u};
        [enc setComputePipelineState:vor_pso(c, K_REC_FOLD)];
        [enc setBuffer:sc->_priv[SC_RECP] offset:0u atIndex:0u];
        [enc setBuffer:sc->_sh[SH_AUX] offset:0u atIndex:1u];
        [enc setBytes:q length:sizeof q atIndex:2u];
        enc_groups(enc, 1u, VOR_TG);
    }
    enc_finalize(enc, c, sc, sum, raw, (uint32_t)nv, 0u, 0u);
    [enc endEncoding];
    return BM_OK;
}

static bm_status edt_validate(const edt_args *a, mref sum)
{
    if (!ref_req(a->mask) || !ref_req(a->dist) || !ref_req(a->index) ||
        !ref_ok(sum)) {
        return BM_ERR_ARG;
    }
    const mref outs[3] = {a->dist, a->index, sum};
    return check_alias(outs, NULL, 3, &a->mask, 1);
}

static edt_args edt_refs(bm_voronoi_buf mask, bm_voronoi_buf dist,
                         bm_voronoi_buf index, size_t nv)
{
    edt_args a;
    a.mask = vref(mask, nv);
    a.dist = vref(dist, nv * 4u);
    a.index = vref(index, nv * 4u);
    return a;
}

// Host totals over the whole transform (the HETERO path).
static void edt_host_totals(const uint8_t *mask, const float *dist, size_t nv,
                            double *t)
{
    double feat = 0.0, mx = 0.0, sum = 0.0;
    for (size_t v = 0u; v < nv; v++) {
        feat += mask[v] != 0u;
        if (isfinite(dist[v])) {
            mx = fmax(mx, (double)dist[v]);
            sum += (double)dist[v];
        }
    }
    t[0] = feat;
    t[1] = mx;
    t[2] = sum;
}

static int line_ok(size_t off, size_t bytes) { return ((off + bytes) & 127u) == 0u; }

// GPU share of planes or rows: a count near total * frac whose boundary
// starts a 128-byte line in every output, or 0 when none exists.
static uint32_t edt_split(uint32_t total, double frac, size_t unit_bytes,
                          const size_t *offs, int no)
{
    if (total < 2u) return 0u;
    int64_t target = (int64_t)f64_to_u64_nearest((double)total * frac);
    if (target < 1) target = 1;
    if (target > (int64_t)total - 1) target = (int64_t)total - 1;
    for (int64_t d = 0; d < (int64_t)total; d++) {
        for (int sgn = 0; sgn < 2; sgn++) {
            const int64_t s = sgn != 0 ? target - d : target + d;
            if (s < 1 || s >= (int64_t)total || (sgn != 0 && d == 0)) continue;
            int ok = 1;
            for (int k = 0; k < no && ok; k++) {
                ok = line_ok(offs[k], (size_t)s * unit_bytes);
            }
            if (ok) return (uint32_t)s;
        }
        if (d > 4096) break;
    }
    return 0u;
}

static bm_status edt_hetero(bm_gpu_voronoi *ctx, const edt_args *a,
                            const bm_voronoi_edt_params *p,
                            bm_voronoi_info *info)
{
    const uint32_t nx = p->dims[0], ny = p->dims[1], nz = p->dims[2];
    const size_t plane = (size_t)nx * ny, nv = plane * nz;
    const uint8_t *mask = (const uint8_t *)ptr_at(a->mask);
    float *dist = (float *)ptr_at(a->dist);
    uint32_t *index = (uint32_t *)ptr_at(a->index);
    const uint64_t key = shape_key(nx, ny, nz, 0u, 5u, 0u);
    const double work = 2.0 * (double)nv;
    pthread_mutex_lock(&ctx->lock);
    const int cal_wait = want_hetero_cal_wait(ctx, OP_EDT, key);
    const double frac = hetero_choose_frac(ctx, OP_EDT, key, work, 0.6);
    const int plan = hetero_plan_for_call(ctx, OP_EDT, key, work);
    const int adaptive = ctx->user_split_frac == 0.0f;
    if ((frac <= 0.0 || plan == PLAN_CPU) && adaptive) {
        pthread_mutex_unlock(&ctx->lock);
        const uint64_t t0 = bm_cpu_now_ns();
        uint32_t fail = bm_voronoi_cpu_edt_part(mask, dist, index, p, 0, 0u, nz);
        if (fail == 0u) fail = bm_voronoi_cpu_edt_part(mask, dist, index, p, 1, 0u, ny);
        const uint64_t wall = bm_cpu_now_ns() - t0;
        pthread_mutex_lock(&ctx->lock);
        if (ctx->user_split_frac == 0.0f) {
            vor_hetero_state *tr = &ctx->hetero[OP_EDT];
            if (fail != 0u) {
                if (tr->key == key) hetero_next_call(tr);
            } else {
                hetero_record_plan(ctx, OP_EDT, key, PLAN_CPU, wall);
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fail != 0u) return BM_ERR_MEMORY;
        if (info != NULL) {
            info->cpu_items = (uint32_t)nv;
            edt_host_totals(mask, dist, nv, info->totals);
        }
        return BM_OK;
    }
    uint32_t zs = nz, ys = ny;
    if (plan != PLAN_GPU) {
        const size_t oa[1] = {a->index.off};
        zs = edt_split(nz, frac, plane * 4u, oa, 1);
        if (zs == 0u) zs = nz;
        const size_t ob[2] = {a->index.off, a->dist.off};
        ys = 0u;
        if ((plane * 4u) % 128u == 0u && line_ok(a->index.off, 0u) &&
            line_ok(a->dist.off, 0u)) {
            ys = edt_split(ny, frac, (size_t)nx * 4u, ob, 2);
        }
        if (ys == 0u) ys = ny;
    }
    BmVorScratch *sc = ctx->sync_scratch;
    vor_need need;
    need_edt(&need, nv, 0);
    if (!sc_prepare(sc, ctx->dev, &need)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    const int timed = cal_wait || info != NULL;
    double gpu_ns = 0.0;
    uint64_t cpu_ns = 0u;
    bm_status st = BM_OK;
    const uint64_t t_wall0 = bm_cpu_now_ns();
    for (int phase = 0; phase < 2 && st == BM_OK; phase++) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            st = BM_ERR_METAL;
            break;
        }
        st = phase == 0 ? edt_core(ctx, cb, sc, a, p, 1, 0u, zs, 0u, 0u, 0,
                                   mr(nil, 0u, 0u), 0)
                        : edt_core(ctx, cb, sc, a, p, 0, 0u, 0u, 0u, ys, 0,
                                   mr(nil, 0u, 0u), 1);
        if (st != BM_OK) break;
        uint64_t sig = 0ull;
        if (!timed) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        [cb commit];
        const uint64_t t_c0 = bm_cpu_now_ns();
        const uint32_t fail =
            phase == 0 ? bm_voronoi_cpu_edt_part(mask, dist, index, p, 0, zs, nz)
                       : bm_voronoi_cpu_edt_part(mask, dist, index, p, 1, ys, ny);
        cpu_ns += bm_cpu_now_ns() - t_c0;
        if (timed) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                st = BM_ERR_GPU;
            } else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gpu_ns += (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
            }
        } else {
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
        }
        if (st == BM_OK && fail != 0u) st = BM_ERR_MEMORY;
    }
    const uint64_t wall = bm_cpu_now_ns() - t_wall0;
    const double gw = (double)zs * plane + (double)ys * nx * nz;
    if (adaptive) {
        if (st != BM_OK) {
            if (ctx->hetero[OP_EDT].key == key) hetero_next_call(&ctx->hetero[OP_EDT]);
        } else if (plan == PLAN_GPU) {
            hetero_record_plan(ctx, OP_EDT, key, PLAN_GPU, wall);
        } else {
            hetero_record(ctx, OP_EDT, key, gw, work - gw, (uint64_t)gpu_ns,
                          cpu_ns, timed ? 20000ull : 0ull, timed, !cal_wait,
                          wall);
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK && info != NULL) {
        info->gpu_items = (uint32_t)((size_t)zs * plane);
        info->cpu_items = (uint32_t)(nv - (size_t)zs * plane);
        info->gpu_ns = gpu_ns;
        edt_host_totals(mask, dist, nv, info->totals);
        st = info_finite_status(info);
    }
    return st;
}

bm_status bm_gpu_voronoi_edt3d_f32(bm_gpu_voronoi *ctx, bm_voronoi_buf mask,
                                   bm_voronoi_buf dist, bm_voronoi_buf index,
                                   const bm_voronoi_edt_params *p,
                                   bm_voronoi_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_voronoi_edt_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const size_t nv = (size_t)p->dims[0] * p->dims[1] * p->dims[2];
        const edt_args a = edt_refs(mask, dist, index, nv);
        st = edt_validate(&a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_zero(info);
        const mref refs[3] = {a.mask, a.dist, a.index};
        bm_voronoi_mode eff;
        st = pick_mode(ctx, refs, 3, nv, VOR_AUTO_GPU_MIN_VOXELS, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_VORONOI_CPU) {
            return bm_cpu_voronoi_edt3d_f32((const uint8_t *)ptr_at(a.mask),
                                            (float *)ptr_at(a.dist),
                                            (uint32_t *)ptr_at(a.index), p, info);
        }
        vor_gpu_cache *c = ctx->cache;
        if (!edt_fit(c)) return BM_ERR_METAL;
        if (eff == BM_VORONOI_HETERO) return edt_hetero(ctx, &a, p, info);
        const int stats = info != NULL;
        vor_need need;
        need_edt(&need, nv, stats);
        double t_s[3] = {0.0, 0.0, 0.0};
        double *const t = t_s;
        double gpu_ns = 0.0;
        st = vor_gpu_only(
            ctx, &need,
            ^bm_status(id<MTLCommandBuffer> cb, BmVorScratch *sc, uint32_t sp) {
                (void)sp;
                return edt_core(ctx, cb, sc, &a, p, 1, 0u, p->dims[2], 0u,
                                p->dims[1], stats, mr(nil, 0u, 0u), 1);
            },
            info != NULL,
            ^bm_status(uint32_t sp, BmVorScratch *sc, const uint32_t *raw) {
                (void)sp;
                if (stats) {
                    const float *r = (const float *)sc->_sh[SH_AUX].contents;
                    t[0] = (double)raw[8u + A_FEAT];
                    t[1] = isfinite(r[6]) ? -(double)r[6] : 0.0;
                    t[2] = (double)r[0] + (double)r[1];
                }
                return code_status(raw[2]);
            },
            &gpu_ns);
        if (info != NULL && st != BM_ERR_METAL && st != BM_ERR_GPU &&
            st != BM_ERR_MEMORY) {
            info->gpu_items = (uint32_t)nv;
            info->gpu_ns = gpu_ns;
            for (int k = 0; k < 3; k++) info->totals[k] = t[k];
            if (st == BM_OK) st = info_finite_status(info);
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// Encode API: validate, take a pool slot, size its scratch, encode, then
// signal the slot's event so the pool reuses it only after the GPU is done.
// ---------------------------------------------------------------------------

typedef bm_status (^vor_slot_enc_fn)(BmVorScratch *sc);

static bm_status encode_with_slot(bm_gpu_voronoi *ctx, id<MTLCommandBuffer> cb,
                                  const vor_need *need,
                                  NS_NOESCAPE vor_slot_enc_fn fn)
{
    BmVorScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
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

static bm_status cells_encode(bm_gpu_voronoi *ctx, void *cb_ptr, uint32_t n,
                              bm_voronoi_buf sites, bm_voronoi_buf weights,
                              const bm_voronoi_gpu_cells_out *out,
                              bm_voronoi_buf summary,
                              const bm_voronoi_params *p)
{
    if (ctx == NULL || cb_ptr == NULL || out == NULL) return BM_ERR_ARG;
    bm_status st = bm_voronoi_params_check(p);
    if (st != BM_OK) return st;
    if (n < 1u || n > BM_VORONOI_MAX_SITES) return BM_ERR_RANGE;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const cells_args a = cells_refs(n, sites, weights, out, p->max_nbr);
        const mref sum = vref(summary, VOR_SUM_BYTES);
        st = cells_validate(n, &a, p, sum);
        if (st != BM_OK) return st;
        if (!base_fit(ctx->cache)) return BM_ERR_METAL;
        vor_gp gp;
        gp_fill(&gp, n, p->length, p->flags);
        vor_need need;
        need_cells(&need, &gp, 0);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmVorScratch *sc) {
            return cells_core(ctx, cb, sc, n, n, &a, p, 0, sum, 0);
        });
    }
}

bm_status bm_gpu_voronoi_cells3d_f32_encode(
    bm_gpu_voronoi *ctx, void *cb, uint32_t n, bm_voronoi_buf sites,
    const bm_voronoi_gpu_cells_out *out, bm_voronoi_buf summary,
    const bm_voronoi_params *params)
{
    const bm_voronoi_buf none = {NULL, 0u};
    return cells_encode(ctx, cb, n, sites, none, out, summary, params);
}

bm_status bm_gpu_voronoi_power3d_f32_encode(
    bm_gpu_voronoi *ctx, void *cb, uint32_t n, bm_voronoi_buf sites,
    bm_voronoi_buf weights, const bm_voronoi_gpu_cells_out *out,
    bm_voronoi_buf summary, const bm_voronoi_params *params)
{
    if (weights.buf == NULL) return BM_ERR_ARG;
    return cells_encode(ctx, cb, n, sites, weights, out, summary, params);
}

bm_status bm_gpu_voronoi_cvt3d_f32_encode(
    bm_gpu_voronoi *ctx, void *cb_ptr, uint32_t n, bm_voronoi_buf sites,
    bm_voronoi_buf sites_out, bm_voronoi_buf volume, bm_voronoi_buf energy,
    bm_voronoi_buf summary, const bm_voronoi_cvt_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_voronoi_cvt_params_check(p);
    if (st != BM_OK) return st;
    if (n < 1u || n > BM_VORONOI_MAX_SITES) return BM_ERR_RANGE;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const cvt_args a = cvt_refs(n, sites, sites_out, volume, energy, p->n_iters);
        const mref sum = vref(summary, VOR_SUM_BYTES);
        st = cvt_validate(&a, sum);
        if (st != BM_OK) return st;
        if (!base_fit(ctx->cache)) return BM_ERR_METAL;
        vor_gp gp;
        gp_fill(&gp, n, p->length, p->flags);
        vor_need need;
        need_cvt(&need, &gp, p->n_iters);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmVorScratch *sc) {
            return cvt_core(ctx, cb, sc, n, &a, p, 0, sum, 0);
        });
    }
}

bm_status bm_gpu_voronoi_sdot3d_f32_encode(
    bm_gpu_voronoi *ctx, void *cb_ptr, uint32_t n, bm_voronoi_buf sites,
    bm_voronoi_buf mass, bm_voronoi_buf weights, bm_voronoi_buf volume,
    bm_voronoi_buf summary, const bm_voronoi_sdot_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_voronoi_sdot_params_check(p);
    if (st != BM_OK) return st;
    if (n < 1u || n > BM_VORONOI_MAX_SITES) return BM_ERR_RANGE;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const sdot_args a = sdot_refs(n, sites, mass, weights, volume);
        const mref sum = vref(summary, VOR_SUM_BYTES);
        st = sdot_validate(&a, sum);
        if (st != BM_OK) return st;
        if (!sd_fit(ctx->cache)) return BM_ERR_METAL;
        vor_gp gp;
        gp_fill(&gp, n, p->length, p->flags);
        vor_need need;
        need_sdot(&need, &gp);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmVorScratch *sc) {
            return sdot_core(ctx, cb, sc, n, &a, p, sum, 0);
        });
    }
}

bm_status bm_gpu_voronoi_edt3d_f32_encode(
    bm_gpu_voronoi *ctx, void *cb_ptr, bm_voronoi_buf mask,
    bm_voronoi_buf dist, bm_voronoi_buf index, bm_voronoi_buf summary,
    const bm_voronoi_edt_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_voronoi_edt_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t nv = (size_t)p->dims[0] * p->dims[1] * p->dims[2];
        const edt_args a = edt_refs(mask, dist, index, nv);
        const mref sum = vref(summary, VOR_SUM_BYTES);
        st = edt_validate(&a, sum);
        if (st != BM_OK) return st;
        if (!edt_fit(ctx->cache)) return BM_ERR_METAL;
        vor_need need;
        need_edt(&need, nv, 0);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmVorScratch *sc) {
            return edt_core(ctx, cb, sc, &a, p, 1, 0u, p->dims[2], 0u,
                            p->dims[1], 0, sum, 0);
        });
    }
}
