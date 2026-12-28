// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

#include <baremetal/graph.h>
#include <baremetal/timing.h>

// Hidden views and slice entry points defined in src/cpu_graph.c.
typedef struct bm_cpu_graph_view {
    uint32_t v;
    uint32_t e;
    uint32_t flags;
    int has_weights;
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const float *weights;
    const uint32_t *in_row_ptr;
    const uint32_t *in_col_idx;
    const uint32_t *out_deg;
    const float *inv_out_deg_f32;
    const double *inv_out_deg_f64;
    uint32_t n_dangling;
    float avg_weight;
    float max_weight;
} bm_cpu_graph_view;

typedef struct bm_cpu_graph_dag_view {
    uint32_t v;
    uint32_t m;
    const uint32_t *dag_rp;
    const uint32_t *dag_ci;
    const uint32_t *dag_src;
    const uint64_t *dag_work_prefix;
    uint64_t total_work;
} bm_cpu_graph_dag_view;

__attribute__((visibility("hidden"))) void
bm_cpu_graph_get_view(const bm_cpu_graph *g, bm_cpu_graph_view *out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_graph_get_dag_view(bm_cpu_graph *g, bm_cpu_graph_dag_view *out);

__attribute__((visibility("hidden"))) void bm_cpu_graph_bfs_pull_slice(
    const bm_cpu_graph *g, const uint64_t *front_bits, const uint64_t *vis_bits,
    int32_t *dist, int32_t *parent, int32_t next_depth, uint32_t v_start,
    uint32_t v_end, uint32_t threads, uint32_t *found_count_out,
    uint64_t *found_edges_out);

__attribute__((visibility("hidden"))) void bm_cpu_graph_pagerank_step_slice_f32(
    const bm_cpu_graph *g, const float *r_cur, const float *contrib_cur,
    float *r_next, float *contrib_next, uint32_t v_start, uint32_t v_end,
    float damping, float base_val, uint32_t threads, double *l1_out,
    double *dang_out);

__attribute__((visibility("hidden"))) void bm_cpu_graph_pagerank_lockstep_f32(
    const bm_cpu_graph *g, float *r0, float *r1, float *c0, float *c1,
    uint32_t v_start, uint32_t v_end, float damping, float init_base_val,
    uint32_t start_cur, uint32_t steps, uint32_t threads,
    int (*sync_fn)(void *sync_ctx, uint32_t step, double cpu_l1,
                   double cpu_dang, float *next_base_out),
    void *sync_ctx);

__attribute__((visibility("hidden"))) void bm_cpu_graph_triangles_slice(
    const bm_cpu_graph *g, uint32_t e_start, uint32_t e_end, uint32_t threads,
    uint64_t *count_out);

#define GRAPH_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define GRAPH_PR_SHORT_MAX 32u
#define GRAPH_PR_MED_MAX 512u
#define GRAPH_PR_LONG_CHUNK 1024u
#define GRAPH_TC_SHORT_MAX 32u
#define GRAPH_HETERO_RATE_WEIGHT 0.5
#define GRAPH_HETERO_SNAP_RATIO 1.35
#define GRAPH_HETERO_OVERHEAD_CAP_NS 2000000ull
#define GRAPH_HETERO_HYSTERESIS 0.02
#define GRAPH_HETERO_MIN_FRAC 0.20
#define GRAPH_HETERO_MAX_FRAC 0.92
#define GRAPH_DEFAULT_PR_BATCH_K 20u
#define GRAPH_DEFAULT_BFS_BATCH_K 32u
// AUTO mode keeps BFS on the NEON CPU below this many CSR edges: the GPU only
// amortises a dispatch once the frontier no longer fits the caches. Measured on
// M4 Pro with 16 out-edges per vertex, the CPU is 2.10x faster at 1.31M edges
// and 1.55x at 1.57M, the two are level at 2.10M, and the GPU is 1.61x faster
// at 3.15M, 2.44x at 4.19M and 11.7x at 33.6M. Above the cut the edge count
// alone is not enough: see the shape probe below.
#define GRAPH_AUTO_BFS_GPU_MIN 2097152u
// The GPU engine runs a fixed number of BFS levels per command buffer and scans
// the whole vertex range once per level, so its cost tracks levels * V while
// the NEON engine's tracks E. Above the edge cut AUTO therefore also asks how
// many levels the search will take: the arc-span sample below needs 256 rows,
// and the level probe walks at most this many arcs.
#define GRAPH_AUTO_SPAN_ROWS 256u
#define GRAPH_AUTO_SPAN_ARCS 8u
#define GRAPH_AUTO_PROBE_ARCS 4096u
#define GRAPH_AUTO_PROBE_LEVELS 64u
// Levels the GPU can afford per unit of E/V. From the same sweep: a
// 4-connected grid (E/V 4, 1024 levels at V=1M) is 12x slower on the GPU, a
// 16-layer graph (E/V 2, 16 levels) is 3.0x-17x faster there, and the random,
// BA and RMAT graphs (E/V 8-32, 4-7 levels) are 1.6x-12x faster there.
#define GRAPH_AUTO_LEVELS_PER_EV 16.0
// The GPU keeps a frontier vertex's whole row on one thread, so a graph with
// high out-degree hubs loses there: a star (max out-degree V-1) runs 158x
// slower on the GPU, a BA graph (max 2283-4621) 1.5x-2.6x slower, while every
// shape the GPU wins on here has max out-degree <= 56.
#define GRAPH_AUTO_BFS_MAX_DEG 512u
// Below this vertex count no measured row favours the GPU: its fixed per-call
// cost is 2-3 ms, which only the largest graphs amortise.
#define GRAPH_AUTO_BFS_GPU_MIN_V 1048576u
// Edge count at which the GPU's fixed cost is amortised at GRAPH_AUTO_BFS_GPU_MIN_V,
// as the product E*V (the crossover moves down as V grows because the CPU's
// per-arc cost does): 25165824 arcs at V=1048576. Measured either side of it at
// V=1M: 16777094 arcs 1.4x-2.2x faster on the CPU, 33553906 arcs 1.5x faster
// on the GPU.
#define GRAPH_AUTO_BFS_CROSS (25165824ull * 1048576ull)
// Narrow rows (max out-degree <= 16, the grid profile) with this many arcs are
// 9x faster on the GPU even below the crossover: a 1M-vertex grid with one long
// shortcut per vertex costs the CPU 3.4 ns per arc against the GPU's 0.37 ns.
#define GRAPH_AUTO_BFS_NARROW_DEG 16u
#define GRAPH_AUTO_BFS_NARROW_ARCS 4194304u
#define GRAPH_DEFAULT_SSSP_BATCH_K 64u
#define GRAPH_DEFAULT_CC_BATCH_K 16u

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

static inline int check_buf_range(id<MTLBuffer> buf, size_t off, size_t need,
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

static inline uint32_t align_tg_simd(id<MTLComputePipelineState> pso,
                                     uint32_t want)
{
    uint32_t tg = clamp_tg(pso, want);
    if (tg >= 32u) {
        tg &= ~31u;
    }
    return tg < 1u ? 1u : tg;
}

static uint64_t hash_u64(uint64_t h, uint64_t v)
{
    return (h * 1315423911ull) ^ v;
}

// Minimum element step so GPU [0, split) and CPU [split, total) land on
// strictly disjoint 128-byte Apple Silicon cache lines in MTLStorageModeShared.
static inline uint64_t cacheline_step_u64(uint64_t elem_bytes)
{
    uint64_t r = elem_bytes & 127ull;
    if (r == 0ull) {
        return 1ull;
    }
    uint64_t a = r, b = 128ull;
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return 128ull / a;
}

// ---------------------------------------------------------------------------
// Shared Host / Metal MSL Structs
// ---------------------------------------------------------------------------

typedef struct gpu_bfs_p {
    uint32_t v;
    uint32_t e;
    uint32_t nw;
    uint32_t source;
    uint32_t has_parent;
    uint32_t alpha;
    uint32_t beta;
    uint32_t slot;
    uint32_t v_start;
    uint32_t v_end;
    int32_t next_depth;
    uint32_t pad0;
} gpu_bfs_p;

// Indirect dispatch arguments sit at exact byte offsets inside BfsState:
//   off 0:  push_ind[3]     (12 B)
//   off 16: pull_ind[3]     (12 B)
//   off 32: l2b_ind[3]      (12 B)
//   off 48: b2l_ind[3]      (12 B)
//   off 64: clear_fb_ind[3] (12 B)
typedef struct gpu_bfs_state {
    uint32_t push_ind[4];
    uint32_t pull_ind[4];
    uint32_t l2b_ind[4];
    uint32_t b2l_ind[4];
    uint32_t clear_fb_ind[4];
    uint32_t cur_size;
    uint32_t prev_size;
    uint32_t next_size;
    uint32_t cur_edges;
    uint32_t next_edges;
    uint32_t edges_rem;
    int32_t depth;
    uint32_t mode; // 0 = push, 1 = pull
    uint32_t visited;
    uint32_t max_depth;
    uint32_t push_levels;
    uint32_t pull_levels;
    uint32_t done;
    uint32_t cur_slot; // 0 or 1 for ping-pong frontier buffers
    uint32_t pad[2];
} gpu_bfs_state;

typedef struct gpu_sssp_p {
    uint32_t v;
    uint32_t e;
    uint32_t nw;
    uint32_t source;
    uint32_t has_weights;
    uint32_t max_iters;
    uint32_t slot;
    uint32_t pad0;
} gpu_sssp_p;

// Indirect arguments in SsspState:
//   off 0:  relax_ind[3] (12 B)
//   off 16: clear_ind[3] (12 B)
typedef struct gpu_sssp_state {
    uint32_t relax_ind[4];
    uint32_t clear_ind[4];
    uint32_t cur_size;
    uint32_t next_size;
    uint32_t iters;
    uint32_t done;
    uint32_t pad[4];
} gpu_sssp_state;

typedef struct gpu_pr_long_chunk {
    uint32_t nz_start;
    uint32_t nz_end;
} gpu_pr_long_chunk;

typedef struct gpu_pr_long_row {
    uint32_t row;
    uint32_t c_start;
    uint32_t c_count;
} gpu_pr_long_row;

typedef struct gpu_pr_p {
    uint32_t v;
    uint32_t n_short;
    uint32_t n_med;
    uint32_t n_long;
    uint32_t n_chunks;
    uint32_t total_parts;
    uint32_t med_part_off;
    uint32_t long_part_off;
    uint32_t max_iters;
    uint32_t fixed_iters;
    uint32_t direct_all_short;
    uint32_t iter_slot; // 0 or 1
    float damping;
    float tol;
    float inv_v;
    float base_override;
    uint32_t n_dangling;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_pr_p;

typedef struct gpu_pr_state {
    float base_val;
    float l1_hi;
    float l1_lo;
    float dang_hi;
    float dang_lo;
    uint32_t iters;
    uint32_t converged;
    uint32_t final_slot;
} gpu_pr_state;

typedef struct gpu_cc_p {
    uint32_t v;
    uint32_t e;
    uint32_t is_dir;
    uint32_t sample_k;
} gpu_cc_p;

// Indirect arguments in CcState:
//   off 0:  hook_ind[3]
//   off 16: comp_ind[3]
typedef struct gpu_cc_state {
    uint32_t hook_ind[4];
    uint32_t comp_ind[4];
    uint32_t hook_changed;
    uint32_t comp_changed;
    uint32_t giant_comp;
    uint32_t skip_giant;
    uint32_t iters;
    uint32_t n_components;
    uint32_t pad[2];
} gpu_cc_state;

typedef struct gpu_tc_p {
    uint32_t n_short;
    uint32_t n_long;
    uint32_t total_parts;
    uint32_t long_part_off;
    uint32_t has_stage;
    uint32_t pad0;
} gpu_tc_p;

// ---------------------------------------------------------------------------
// Metal Shading Language Source (Compiled at Runtime under MTLMathModeSafe)
// ---------------------------------------------------------------------------

static const char graph_msl_part1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant int kDistInf = 0x7fffffff;\n"
    "constant int kNoParent = -1;\n"
    "\n"
    "struct BfsP {\n"
    "    uint v, e, nw, source, has_parent, alpha, beta, slot;\n"
    "    uint v_start, v_end;\n"
    "    int next_depth;\n"
    "    uint pad0;\n"
    "};\n"
    "struct BfsState {\n"
    "    uint push_ind[4];\n"
    "    uint pull_ind[4];\n"
    "    uint l2b_ind[4];\n"
    "    uint b2l_ind[4];\n"
    "    uint clear_fb_ind[4];\n"
    "    uint cur_size, prev_size;\n"
    "    atomic_uint next_size;\n"
    "    uint cur_edges;\n"
    "    atomic_uint next_edges;\n"
    "    uint edges_rem;\n"
    "    int depth;\n"
    "    uint mode, visited, max_depth, push_levels, pull_levels, done, cur_slot;\n"
    "    uint pad[2];\n"
    "};\n"
    "\n"
    "kernel void bfs_init(\n"
    "    device int *dist [[buffer(0)]],\n"
    "    device int *parent [[buffer(1)]],\n"
    "    device uint *vis_bits [[buffer(2)]],\n"
    "    device uint *f_bits0 [[buffer(3)]],\n"
    "    device uint *f_bits1 [[buffer(4)]],\n"
    "    device uint *f_list0 [[buffer(5)]],\n"
    "    device const uint *out_deg [[buffer(6)]],\n"
    "    device BfsState *st [[buffer(7)]],\n"
    "    constant BfsP &p [[buffer(8)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < p.v) {\n"
    "        dist[gid] = (gid == p.source) ? 0 : kDistInf;\n"
    "        if (p.has_parent != 0u) {\n"
    "            parent[gid] = (gid == p.source) ? int(p.source) : kNoParent;\n"
    "        }\n"
    "    }\n"
    "    if (gid < p.nw) {\n"
    "        uint sw = p.source >> 5u;\n"
    "        uint sb = 1u << (p.source & 31u);\n"
    "        vis_bits[gid] = (gid == sw) ? sb : 0u;\n"
    "        f_bits0[gid] = 0u;\n"
    "        f_bits1[gid] = 0u;\n"
    "    }\n"
    "    if (gid == 0u) {\n"
    "        f_list0[0] = p.source;\n"
    "        uint deg0 = out_deg[p.source];\n"
    "        st->cur_size = 1u;\n"
    "        st->prev_size = 0u;\n"
    "        atomic_store_explicit(&st->next_size, 0u, memory_order_relaxed);\n"
    "        st->cur_edges = deg0;\n"
    "        atomic_store_explicit(&st->next_edges, 0u, memory_order_relaxed);\n"
    "        st->edges_rem = p.e;\n"
    "        st->depth = 0;\n"
    "        st->mode = 0u;\n"
    "        st->visited = 1u;\n"
    "        st->max_depth = 0u;\n"
    "        st->push_levels = 0u;\n"
    "        st->pull_levels = 0u;\n"
    "        st->done = (deg0 == 0u) ? 1u : 0u;\n"
    "        st->cur_slot = 0u;\n"
    "        uint ptg = (deg0 == 0u) ? 0u : 1u;\n"
    "        st->push_ind[0] = ptg; st->push_ind[1] = 1u; st->push_ind[2] = 1u;\n"
    "        st->pull_ind[0] = 0u;  st->pull_ind[1] = 1u; st->pull_ind[2] = 1u;\n"
    "        st->l2b_ind[0] = 0u;   st->l2b_ind[1] = 1u;  st->l2b_ind[2] = 1u;\n"
    "        st->b2l_ind[0] = 0u;   st->b2l_ind[1] = 1u;  st->b2l_ind[2] = 1u;\n"
    "        st->clear_fb_ind[0] = 0u; st->clear_fb_ind[1] = 1u; st->clear_fb_ind[2] = 1u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bfs_push(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device const uint *out_deg [[buffer(2)]],\n"
    "    device atomic_int *dist [[buffer(3)]],\n"
    "    device int *parent [[buffer(4)]],\n"
    "    device atomic_uint *vis_bits [[buffer(5)]],\n"
    "    device const uint *f_cur [[buffer(6)]],\n"
    "    device uint *f_next [[buffer(7)]],\n"
    "    device BfsState *st [[buffer(8)]],\n"
    "    constant BfsP &p [[buffer(9)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
    "    uint fsz = st->cur_size;\n"
    "    int nd = st->depth + 1;\n"
    "    bool active = (gid < fsz);\n"
    "    uint u = active ? f_cur[gid] : 0u;\n"
    "    uint ks = active ? row_ptr[u] : 0u;\n"
    "    uint ke = active ? row_ptr[u + 1u] : 0u;\n"
    "    uint deg = ke - ks;\n"
    "    uint l_edges = 0u;\n"
    "    // Cooperative SIMDgroup pass for hub vertices (deg > 32)\n"
    "    simd_vote vote = simd_ballot(active && deg > 32u);\n"
    "    uint mask = uint(simd_vote::vote_t(vote));\n"
    "    while (mask != 0u) {\n"
    "        uint src_idx = ctz(mask);\n"
    "        mask &= mask - 1u;\n"
    "        uint hu = simd_shuffle(u, src_idx);\n"
    "        uint hks = simd_shuffle(ks, src_idx);\n"
    "        uint hke = simd_shuffle(ke, src_idx);\n"
    "        for (uint e = hks + sg_tid; e < hke; e += 32u) {\n"
    "            uint w = col_idx[e];\n"
    "            if (atomic_load_explicit(&dist[w], memory_order_relaxed) == kDistInf) {\n"
    "                int exp = kDistInf;\n"
    "                if (atomic_compare_exchange_weak_explicit(\n"
    "                        &dist[w], &exp, nd, memory_order_relaxed, memory_order_relaxed)) {\n"
    "                    if (p.has_parent != 0u) parent[w] = int(hu);\n"
    "                    atomic_fetch_or_explicit(&vis_bits[w >> 5u], 1u << (w & 31u),\n"
    "                                             memory_order_relaxed);\n"
    "                    uint pos = atomic_fetch_add_explicit(&st->next_size, 1u,\n"
    "                                                         memory_order_relaxed);\n"
    "                    f_next[pos] = w;\n"
    "                    l_edges += out_deg[w];\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    // Per-thread expansion for normal vertices (deg <= 32)\n"
    "    if (active && deg <= 32u) {\n"
    "        for (uint e = ks; e < ke; e++) {\n"
    "            uint w = col_idx[e];\n"
    "            if (atomic_load_explicit(&dist[w], memory_order_relaxed) == kDistInf) {\n"
    "                int exp = kDistInf;\n"
    "                if (atomic_compare_exchange_weak_explicit(\n"
    "                        &dist[w], &exp, nd, memory_order_relaxed, memory_order_relaxed)) {\n"
    "                    if (p.has_parent != 0u) parent[w] = int(u);\n"
    "                    atomic_fetch_or_explicit(&vis_bits[w >> 5u], 1u << (w & 31u),\n"
    "                                             memory_order_relaxed);\n"
    "                    uint pos = atomic_fetch_add_explicit(&st->next_size, 1u,\n"
    "                                                         memory_order_relaxed);\n"
    "                    f_next[pos] = w;\n"
    "                    l_edges += out_deg[w];\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    uint sg_edges = simd_sum(l_edges);\n"
    "    if (sg_tid == 0u && sg_edges > 0u) {\n"
    "        atomic_fetch_add_explicit(&st->next_edges, sg_edges, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bfs_pull(\n"
    "    device const uint *in_rp [[buffer(0)]],\n"
    "    device const uint *in_ci [[buffer(1)]],\n"
    "    device const uint *out_deg [[buffer(2)]],\n"
    "    device int *dist [[buffer(3)]],\n"
    "    device int *parent [[buffer(4)]],\n"
    "    device uint *vis_bits [[buffer(5)]],\n"
    "    device const uint *f_bits_cur [[buffer(6)]],\n"
    "    device uint *f_bits_next [[buffer(7)]],\n"
    "    device BfsState *st [[buffer(8)]],\n"
    "    constant BfsP &p [[buffer(9)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
    "    uint l_cnt = 0u;\n"
    "    uint l_edges = 0u;\n"
    "    if (gid < p.nw) {\n"
    "        uint vb = vis_bits[gid];\n"
    "        if (vb == 0xffffffffu) {\n"
    "            f_bits_next[gid] = 0u;\n"
    "        } else {\n"
    "            uint unvis = ~vb;\n"
    "            uint base = gid << 5u;\n"
    "            if (base + 32u > p.v) {\n"
    "                uint rem = p.v - base;\n"
    "                unvis &= (1u << rem) - 1u;\n"
    "            }\n"
    "            uint nb = 0u;\n"
    "            int nd = st->depth + 1;\n"
    "            while (unvis != 0u) {\n"
    "                uint bit = ctz(unvis);\n"
    "                unvis &= unvis - 1u;\n"
    "                uint u = base + bit;\n"
    "                uint ks = in_rp[u], ke = in_rp[u + 1u];\n"
    "                for (uint e = ks; e < ke; e++) {\n"
    "                    uint nbr = in_ci[e];\n"
    "                    if (((f_bits_cur[nbr >> 5u] >> (nbr & 31u)) & 1u) != 0u) {\n"
    "                        dist[u] = nd;\n"
    "                        if (p.has_parent != 0u) parent[u] = int(nbr);\n"
    "                        nb |= 1u << bit;\n"
    "                        l_cnt++;\n"
    "                        l_edges += out_deg[u];\n"
    "                        break;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            f_bits_next[gid] = nb;\n"
    "            vis_bits[gid] = vb | nb;\n"
    "        }\n"
    "    }\n"
    "    uint sg_cnt = simd_sum(l_cnt);\n"
    "    uint sg_edg = simd_sum(l_edges);\n"
    "    if (sg_tid == 0u) {\n"
    "        if (sg_cnt > 0u) atomic_fetch_add_explicit(&st->next_size, sg_cnt, memory_order_relaxed);\n"
    "        if (sg_edg > 0u) atomic_fetch_add_explicit(&st->next_edges, sg_edg, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bfs_step_finalize(\n"
    "    device BfsState *st [[buffer(0)]],\n"
    "    constant BfsP &p [[buffer(1)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u || st->done != 0u) return;\n"
    "    uint total = atomic_load_explicit(&st->next_size, memory_order_relaxed);\n"
    "    uint edges = atomic_load_explicit(&st->next_edges, memory_order_relaxed);\n"
    "    atomic_store_explicit(&st->next_size, 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&st->next_edges, 0u, memory_order_relaxed);\n"
    "    if (st->mode == 0u) {\n"
    "        st->push_levels++;\n"
    "    } else {\n"
    "        st->pull_levels++;\n"
    "    }\n"
    "    st->cur_slot ^= 1u;\n"
    "    st->push_ind[0] = 0u;\n"
    "    st->pull_ind[0] = 0u;\n"
    "    st->l2b_ind[0] = 0u;\n"
    "    st->b2l_ind[0] = 0u;\n"
    "    st->clear_fb_ind[0] = 0u;\n"
    "    if (total == 0u) {\n"
    "        st->done = 1u;\n"
    "        return;\n"
    "    }\n"
    "    st->depth++;\n"
    "    st->max_depth = uint(st->depth);\n"
    "    st->visited += total;\n"
    "    st->prev_size = st->cur_size;\n"
    "    st->cur_size = total;\n"
    "    st->cur_edges = edges;\n"
    "    st->edges_rem = (st->edges_rem > edges) ? (st->edges_rem - edges) : 0u;\n"
    "    if (st->mode == 0u) {\n"
    "        if (p.v >= 256u && edges > (st->edges_rem / p.alpha)) {\n"
    "            st->mode = 1u;\n"
    "            st->clear_fb_ind[0] = (p.nw + 255u) >> 8u;\n"
    "            st->l2b_ind[0] = (total + 255u) >> 8u;\n"
    "            st->pull_ind[0] = (p.nw + 255u) >> 8u;\n"
    "        } else {\n"
    "            st->push_ind[0] = (total + 255u) >> 8u;\n"
    "        }\n"
    "    } else {\n"
    "        if (total < st->prev_size && total < (p.v / p.beta)) {\n"
    "            st->mode = 0u;\n"
    "            st->b2l_ind[0] = (p.nw + 255u) >> 8u;\n"
    "            st->push_ind[0] = (total + 255u) >> 8u;\n"
    "        } else {\n"
    "            st->pull_ind[0] = (p.nw + 255u) >> 8u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bfs_clear_bits(\n"
    "    device uint *f_bits [[buffer(0)]],\n"
    "    constant BfsP &p [[buffer(1)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < p.nw) f_bits[gid] = 0u;\n"
    "}\n"
    "\n"
    "kernel void bfs_list_to_bits(\n"
    "    device const uint *f_list [[buffer(0)]],\n"
    "    device atomic_uint *f_bits [[buffer(1)]],\n"
    "    device const BfsState *st [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < st->cur_size) {\n"
    "        uint w = f_list[gid];\n"
    "        atomic_fetch_or_explicit(&f_bits[w >> 5u], 1u << (w & 31u),\n"
    "                                 memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bfs_bits_to_list(\n"
    "    device const uint *f_bits [[buffer(0)]],\n"
    "    device uint *f_list [[buffer(1)]],\n"
    "    device BfsState *st [[buffer(2)]],\n"
    "    constant BfsP &p [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= p.nw) return;\n"
    "    uint bits = f_bits[gid];\n"
    "    if (bits == 0u) return;\n"
    "    uint cnt = popcount(bits);\n"
    "    uint pos = atomic_fetch_add_explicit(&st->next_size, cnt, memory_order_relaxed);\n"
    "    uint base = gid << 5u;\n"
    "    while (bits != 0u) {\n"
    "        uint b = ctz(bits);\n"
    "        bits &= bits - 1u;\n"
    "        f_list[pos++] = base + b;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bfs_reset_next(\n"
    "    device BfsState *st [[buffer(0)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid == 0u) {\n"
    "        atomic_store_explicit(&st->next_size, 0u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Hetero Pull BFS kernel over disjoint vertex range [v_start, v_end)\n"
    "kernel void bfs_pull_range(\n"
    "    device const uint *in_rp [[buffer(0)]],\n"
    "    device const uint *in_ci [[buffer(1)]],\n"
    "    device const uint *out_deg [[buffer(2)]],\n"
    "    device const uint *front_bits [[buffer(3)]],\n"
    "    device const uint *vis_bits [[buffer(4)]],\n"
    "    device int *dist [[buffer(5)]],\n"
    "    device int *parent [[buffer(6)]],\n"
    "    device atomic_uint *out_stats [[buffer(7)]],\n"
    "    constant BfsP &p [[buffer(8)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
    "    uint u = p.v_start + gid;\n"
    "    uint found = 0u;\n"
    "    uint edges = 0u;\n"
    "    if (u < p.v_end) {\n"
    "        if (((vis_bits[u >> 5u] >> (u & 31u)) & 1u) == 0u) {\n"
    "            uint ks = in_rp[u], ke = in_rp[u + 1u];\n"
    "            for (uint e = ks; e < ke; e++) {\n"
    "                uint nbr = in_ci[e];\n"
    "                if (((front_bits[nbr >> 5u] >> (nbr & 31u)) & 1u) != 0u) {\n"
    "                    dist[u] = p.next_depth;\n"
    "                    if (p.has_parent != 0u) parent[u] = int(nbr);\n"
    "                    found = 1u;\n"
    "                    edges = out_deg[u];\n"
    "                    break;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    uint sf = simd_sum(found);\n"
    "    uint se = simd_sum(edges);\n"
    "    if (sg_tid == 0u) {\n"
    "        if (sf > 0u) atomic_fetch_add_explicit(&out_stats[0], sf, memory_order_relaxed);\n"
    "        if (se > 0u) atomic_fetch_add_explicit(&out_stats[1], se, memory_order_relaxed);\n"
    "    }\n"
    "}\n";

static const char graph_msl_part2[] =
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Kernels 2: Batched Frontier SSSP (IEEE-754 Bit-Preserving atomic_min)\n"
    "// -------------------------------------------------------------------\n"
    "\n"
    "struct SsspP {\n"
    "    uint v, e, nw, source, has_weights, max_iters, slot, pad0;\n"
    "};\n"
    "struct SsspState {\n"
    "    uint relax_ind[4];\n"
    "    uint clear_ind[4];\n"
    "    uint cur_size;\n"
    "    atomic_uint next_size;\n"
    "    uint iters;\n"
    "    uint done;\n"
    "    uint pad[4];\n"
    "};\n"
    "\n"
    "kernel void sssp_init(\n"
    "    device uint *dist_u [[buffer(0)]],\n"
    "    device uint *in_next [[buffer(1)]],\n"
    "    device uint *f_list0 [[buffer(2)]],\n"
    "    device const uint *out_deg [[buffer(3)]],\n"
    "    device SsspState *st [[buffer(4)]],\n"
    "    constant SsspP &p [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < p.v) {\n"
    "        dist_u[gid] = (gid == p.source) ? 0u : 0x7f800000u;\n"
    "    }\n"
    "    if (gid < p.nw) {\n"
    "        in_next[gid] = 0u;\n"
    "    }\n"
    "    if (gid == 0u) {\n"
    "        f_list0[0] = p.source;\n"
    "        uint deg0 = out_deg[p.source];\n"
    "        st->cur_size = 1u;\n"
    "        atomic_store_explicit(&st->next_size, 0u, memory_order_relaxed);\n"
    "        st->iters = 0u;\n"
    "        st->done = (deg0 == 0u) ? 1u : 0u;\n"
    "        st->relax_ind[0] = (deg0 == 0u) ? 0u : 1u;\n"
    "        st->relax_ind[1] = 1u; st->relax_ind[2] = 1u;\n"
    "        st->clear_ind[0] = 0u;\n"
    "        st->clear_ind[1] = 1u; st->clear_ind[2] = 1u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void sssp_relax(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device const float *weights [[buffer(2)]],\n"
    "    device atomic_uint *dist_u [[buffer(3)]],\n"
    "    device atomic_uint *in_next [[buffer(4)]],\n"
    "    device const uint *f_cur [[buffer(5)]],\n"
    "    device uint *f_next [[buffer(6)]],\n"
    "    device SsspState *st [[buffer(7)]],\n"
    "    constant SsspP &p [[buffer(8)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
    "    uint fsz = st->cur_size;\n"
    "    bool active = (gid < fsz);\n"
    "    uint u = active ? f_cur[gid] : 0u;\n"
    "    uint ks = active ? row_ptr[u] : 0u;\n"
    "    uint ke = active ? row_ptr[u + 1u] : 0u;\n"
    "    uint deg = ke - ks;\n"
    "    float du = active ? as_type<float>(atomic_load_explicit(&dist_u[u], memory_order_relaxed)) : 0.0f;\n"
    "\n"
    "    simd_vote vote = simd_ballot(active && deg > 32u);\n"
    "    uint mask = uint(simd_vote::vote_t(vote));\n"
    "    while (mask != 0u) {\n"
    "        uint si = ctz(mask);\n"
    "        mask &= mask - 1u;\n"
    "        uint hks = simd_shuffle(ks, si);\n"
    "        uint hke = simd_shuffle(ke, si);\n"
    "        float hdu = simd_shuffle(du, si);\n"
    "        for (uint e = hks + sg_tid; e < hke; e += 32u) {\n"
    "            uint w = col_idx[e];\n"
    "            float ew = (p.has_weights != 0u) ? weights[e] : 1.0f;\n"
    "            float nd = hdu + ew;\n"
    "            uint nb = (nd == 0.0f) ? 0u : as_type<uint>(nd);\n"
    "            uint cur = atomic_load_explicit(&dist_u[w], memory_order_relaxed);\n"
    "            if (nb < cur) {\n"
    "                uint old = atomic_fetch_min_explicit(&dist_u[w], nb, memory_order_relaxed);\n"
    "                if (nb < old) {\n"
    "                    uint bit = 1u << (w & 31u);\n"
    "                    uint prev = atomic_fetch_or_explicit(&in_next[w >> 5u], bit,\n"
    "                                                         memory_order_relaxed);\n"
    "                    if ((prev & bit) == 0u) {\n"
    "                        uint pos = atomic_fetch_add_explicit(&st->next_size, 1u,\n"
    "                                                             memory_order_relaxed);\n"
    "                        f_next[pos] = w;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    if (active && deg <= 32u) {\n"
    "        for (uint e = ks; e < ke; e++) {\n"
    "            uint w = col_idx[e];\n"
    "            float ew = (p.has_weights != 0u) ? weights[e] : 1.0f;\n"
    "            float nd = du + ew;\n"
    "            uint nb = (nd == 0.0f) ? 0u : as_type<uint>(nd);\n"
    "            uint cur = atomic_load_explicit(&dist_u[w], memory_order_relaxed);\n"
    "            if (nb < cur) {\n"
    "                uint old = atomic_fetch_min_explicit(&dist_u[w], nb, memory_order_relaxed);\n"
    "                if (nb < old) {\n"
    "                    uint bit = 1u << (w & 31u);\n"
    "                    uint prev = atomic_fetch_or_explicit(&in_next[w >> 5u], bit,\n"
    "                                                         memory_order_relaxed);\n"
    "                    if ((prev & bit) == 0u) {\n"
    "                        uint pos = atomic_fetch_add_explicit(&st->next_size, 1u,\n"
    "                                                             memory_order_relaxed);\n"
    "                        f_next[pos] = w;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void sssp_clear_in_next(\n"
    "    device const uint *f_next [[buffer(0)]],\n"
    "    device uint *in_next [[buffer(1)]],\n"
    "    device const SsspState *st [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < st->cur_size) {\n"
    "        uint w = f_next[gid];\n"
    "        in_next[w >> 5u] = 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void sssp_step_finalize(\n"
    "    device SsspState *st [[buffer(0)]],\n"
    "    constant SsspP &p [[buffer(1)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u || st->done != 0u) return;\n"
    "    uint total = atomic_load_explicit(&st->next_size, memory_order_relaxed);\n"
    "    atomic_store_explicit(&st->next_size, 0u, memory_order_relaxed);\n"
    "    st->iters++;\n"
    "    st->cur_size = total;\n"
    "    if (total == 0u || (p.max_iters > 0u && st->iters >= p.max_iters)) {\n"
    "        st->done = 1u;\n"
    "        st->relax_ind[0] = 0u;\n"
    "        st->clear_ind[0] = 0u;\n"
    "    } else {\n"
    "        uint tg = (total + 255u) >> 8u;\n"
    "        st->clear_ind[0] = tg;\n"
    "        st->relax_ind[0] = tg;\n"
    "    }\n"
    "}\n";

static const char graph_msl_part3[] =
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Kernels 3: Fused Multi-Iteration Degree-Adaptive Pull PageRank\n"
    "// -------------------------------------------------------------------\n"
    "\n"
    "struct PrLongChunk { uint nz_start, nz_end; };\n"
    "struct PrLongRow { uint row, c_start, c_count; };\n"
    "struct PrP {\n"
    "    uint v, n_short, n_med, n_long, n_chunks, total_parts;\n"
    "    uint med_part_off, long_part_off, max_iters, fixed_iters;\n"
    "    uint direct_all_short, iter_slot;\n"
    "    float damping, tol, inv_v, base_override;\n"
    "    uint n_dangling, pad0, pad1, pad2;\n"
    "};\n"
    "struct PrState {\n"
    "    float base_val, l1_hi, l1_lo, dang_hi, dang_lo;\n"
    "    uint iters, converged, final_slot;\n"
    "};\n"
    "\n"
    "static inline float2 two_sum(float a, float b) {\n"
    "    float s = a + b;\n"
    "    float v = s - a;\n"
    "    float e = (a - (s - v)) + (b - v);\n"
    "    return float2(s, e);\n"
    "}\n"
    "static inline float2 ds_add(float2 a, float2 b) {\n"
    "    float2 s = two_sum(a.x, b.x);\n"
    "    return two_sum(s.x, s.y + a.y + b.y);\n"
    "}\n"
    "static inline float2 ds_add_f(float2 a, float b) {\n"
    "    float2 s = two_sum(a.x, b);\n"
    "    return two_sum(s.x, s.y + a.y);\n"
    "}\n"
    "static inline float2 ds_simd_sum(float2 x) {\n"
    "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
    "        float2 o = float2(simd_shuffle_down(x.x, off),\n"
    "                          simd_shuffle_down(x.y, off));\n"
    "        x = ds_add(x, o);\n"
    "    }\n"
    "    return x;\n"
    "}\n"
    "static inline float2 ds_tg_sum(float2 x, threadgroup float2 *smem, uint lid, uint n_sg) {\n"
    "    uint sg_id = lid >> 5u;\n"
    "    uint sg_tid = lid & 31u;\n"
    "    x = ds_simd_sum(x);\n"
    "    if (sg_tid == 0u) smem[sg_id] = x;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 v = (sg_tid < n_sg) ? smem[sg_tid] : float2(0.0f);\n"
    "        v = ds_simd_sum(v);\n"
    "        if (sg_tid == 0u) smem[0] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float2 res = smem[0];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return res;\n"
    "}\n"
    "\n"
    "kernel void pr_init(\n"
    "    device const float *inv_od [[buffer(0)]],\n"
    "    device float *r0 [[buffer(1)]],\n"
    "    device float *c0 [[buffer(2)]],\n"
    "    device PrState *st [[buffer(3)]],\n"
    "    constant PrP &p [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < p.v) {\n"
    "        float iv = p.inv_v;\n"
    "        r0[gid] = iv;\n"
    "        c0[gid] = iv * inv_od[gid];\n"
    "    }\n"
    "    if (gid == 0u) {\n"
    "        float dang0 = float(p.n_dangling) * p.inv_v;\n"
    "        st->base_val = fma(1.0f - p.damping, p.inv_v, p.damping * dang0 * p.inv_v);\n"
    "        st->l1_hi = 0.0f; st->l1_lo = 0.0f;\n"
    "        st->dang_hi = dang0; st->dang_lo = 0.0f;\n"
    "        st->iters = 0u;\n"
    "        st->converged = 0u;\n"
    "        st->final_slot = 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void pr_pull_short(\n"
    "    device const uint *in_rp [[buffer(0)]],\n"
    "    device const uint *in_ci [[buffer(1)]],\n"
    "    device const uint *short_rows [[buffer(2)]],\n"
    "    device const float *inv_od [[buffer(3)]],\n"
    "    device const float *r_cur [[buffer(4)]],\n"
    "    device const float *c_cur [[buffer(5)]],\n"
    "    device float *r_next [[buffer(6)]],\n"
    "    device float *c_next [[buffer(7)]],\n"
    "    device float2 *p_l1 [[buffer(8)]],\n"
    "    device float2 *p_dang [[buffer(9)]],\n"
    "    device const PrState *st [[buffer(10)]],\n"
    "    constant PrP &p [[buffer(11)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint tgsz [[threads_per_threadgroup]]) {\n"
    "    if (st->converged != 0u) return;\n"
    "    uint idx = tgid * tgsz + lid;\n"
    "    float dl = 0.0f;\n"
    "    float dg = 0.0f;\n"
    "    if (idx < p.n_short) {\n"
    "        uint row = (p.direct_all_short != 0u) ? idx : short_rows[idx];\n"
    "        uint ks = in_rp[row], ke = in_rp[row + 1u];\n"
    "        float acc0 = 0.0f, acc1 = 0.0f;\n"
    "        uint k = ks;\n"
    "        for (; k + 4u <= ke; k += 4u) {\n"
    "            acc0 += c_cur[in_ci[k]] + c_cur[in_ci[k + 2u]];\n"
    "            acc1 += c_cur[in_ci[k + 1u]] + c_cur[in_ci[k + 3u]];\n"
    "        }\n"
    "        float acc = acc0 + acc1;\n"
    "        for (; k < ke; k++) acc += c_cur[in_ci[k]];\n"
    "        float bv = (p.pad0 != 0u) ? p.base_override : st->base_val;\n"
    "        float rv = fma(p.damping, acc, bv);\n"
    "        r_next[row] = rv;\n"
    "        float iod = inv_od[row];\n"
    "        c_next[row] = rv * iod;\n"
    "        dl = fabs(rv - r_cur[row]);\n"
    "        if (iod == 0.0f) dg = rv;\n"
    "    }\n"
    "    threadgroup float2 smem[32];\n"
    "    uint n_sg = (tgsz + 31u) >> 5u;\n"
    "    float2 tl = ds_tg_sum(float2(dl, 0.0f), smem, lid, n_sg);\n"
    "    float2 td = ds_tg_sum(float2(dg, 0.0f), smem, lid, n_sg);\n"
    "    if (lid == 0u) {\n"
    "        p_l1[tgid] = tl;\n"
    "        p_dang[tgid] = td;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void pr_pull_med(\n"
    "    device const uint *in_rp [[buffer(0)]],\n"
    "    device const uint *in_ci [[buffer(1)]],\n"
    "    device const uint *med_rows [[buffer(2)]],\n"
    "    device const float *inv_od [[buffer(3)]],\n"
    "    device const float *r_cur [[buffer(4)]],\n"
    "    device const float *c_cur [[buffer(5)]],\n"
    "    device float *r_next [[buffer(6)]],\n"
    "    device float *c_next [[buffer(7)]],\n"
    "    device float2 *p_l1 [[buffer(8)]],\n"
    "    device float2 *p_dang [[buffer(9)]],\n"
    "    device const PrState *st [[buffer(10)]],\n"
    "    constant PrP &p [[buffer(11)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint tgsz [[threads_per_threadgroup]]) {\n"
    "    if (st->converged != 0u) return;\n"
    "    // 8 threads per medium row\n"
    "    uint rows_per_tg = tgsz >> 3u;\n"
    "    uint sub_id = lid >> 3u;\n"
    "    uint sub_t = lid & 7u;\n"
    "    uint idx = tgid * rows_per_tg + sub_id;\n"
    "    float dl = 0.0f;\n"
    "    float dg = 0.0f;\n"
    "    float acc = 0.0f;\n"
    "    uint row = 0u;\n"
    "    if (idx < p.n_med) {\n"
    "        row = med_rows[idx];\n"
    "        uint ks = in_rp[row], ke = in_rp[row + 1u];\n"
    "        for (uint k = ks + sub_t; k < ke; k += 8u) {\n"
    "            acc += c_cur[in_ci[k]];\n"
    "        }\n"
    "    }\n"
    "    acc += simd_shuffle_down(acc, 4u);\n"
    "    acc += simd_shuffle_down(acc, 2u);\n"
    "    acc += simd_shuffle_down(acc, 1u);\n"
    "    if (idx < p.n_med && sub_t == 0u) {\n"
    "        float bv = (p.pad0 != 0u) ? p.base_override : st->base_val;\n"
    "        float rv = fma(p.damping, acc, bv);\n"
    "        r_next[row] = rv;\n"
    "        float iod = inv_od[row];\n"
    "        c_next[row] = rv * iod;\n"
    "        dl = fabs(rv - r_cur[row]);\n"
    "        if (iod == 0.0f) dg = rv;\n"
    "    }\n"
    "    threadgroup float2 smem[32];\n"
    "    uint n_sg = (tgsz + 31u) >> 5u;\n"
    "    float2 tl = ds_tg_sum(float2(dl, 0.0f), smem, lid, n_sg);\n"
    "    float2 td = ds_tg_sum(float2(dg, 0.0f), smem, lid, n_sg);\n"
    "    if (lid == 0u) {\n"
    "        p_l1[p.med_part_off + tgid] = tl;\n"
    "        p_dang[p.med_part_off + tgid] = td;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void pr_pull_long_chunk(\n"
    "    device const uint *in_ci [[buffer(0)]],\n"
    "    device const float *c_cur [[buffer(1)]],\n"
    "    device const PrLongChunk *chunks [[buffer(2)]],\n"
    "    device float2 *chunk_out [[buffer(3)]],\n"
    "    device const PrState *st [[buffer(4)]],\n"
    "    constant PrP &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint tgsz [[threads_per_threadgroup]]) {\n"
    "    if (st->converged != 0u || tgid >= p.n_chunks) return;\n"
    "    PrLongChunk ch = chunks[tgid];\n"
    "    float2 acc = float2(0.0f);\n"
    "    for (uint k = ch.nz_start + lid; k < ch.nz_end; k += tgsz) {\n"
    "        acc = ds_add_f(acc, c_cur[in_ci[k]]);\n"
    "    }\n"
    "    threadgroup float2 smem[32];\n"
    "    uint n_sg = (tgsz + 31u) >> 5u;\n"
    "    float2 tot = ds_tg_sum(acc, smem, lid, n_sg);\n"
    "    if (lid == 0u) chunk_out[tgid] = tot;\n"
    "}\n"
    "\n"
    "kernel void pr_pull_long_reduce(\n"
    "    device const PrLongRow *lrows [[buffer(0)]],\n"
    "    device const float2 *chunk_out [[buffer(1)]],\n"
    "    device const float *inv_od [[buffer(2)]],\n"
    "    device const float *r_cur [[buffer(3)]],\n"
    "    device float *r_next [[buffer(4)]],\n"
    "    device float *c_next [[buffer(5)]],\n"
    "    device float2 *p_l1 [[buffer(6)]],\n"
    "    device float2 *p_dang [[buffer(7)]],\n"
    "    device const PrState *st [[buffer(8)]],\n"
    "    constant PrP &p [[buffer(9)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint tgsz [[threads_per_threadgroup]]) {\n"
    "    if (st->converged != 0u || tgid >= p.n_long) return;\n"
    "    PrLongRow lr = lrows[tgid];\n"
    "    float2 acc = float2(0.0f);\n"
    "    for (uint i = lid; i < lr.c_count; i += tgsz) {\n"
    "        acc = ds_add(acc, chunk_out[lr.c_start + i]);\n"
    "    }\n"
    "    threadgroup float2 smem[32];\n"
    "    uint n_sg = (tgsz + 31u) >> 5u;\n"
    "    float2 tot = ds_tg_sum(acc, smem, lid, n_sg);\n"
    "    if (lid == 0u) {\n"
    "        float bv = (p.pad0 != 0u) ? p.base_override : st->base_val;\n"
    "        float rv = fma(p.damping, tot.x + tot.y, bv);\n"
    "        uint row = lr.row;\n"
    "        r_next[row] = rv;\n"
    "        float iod = inv_od[row];\n"
    "        c_next[row] = rv * iod;\n"
    "        p_l1[p.long_part_off + tgid] = float2(fabs(rv - r_cur[row]), 0.0f);\n"
    "        p_dang[p.long_part_off + tgid] = float2((iod == 0.0f) ? rv : 0.0f, 0.0f);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void pr_step_finalize(\n"
    "    device const float2 *p_l1 [[buffer(0)]],\n"
    "    device const float2 *p_dang [[buffer(1)]],\n"
    "    device PrState *st [[buffer(2)]],\n"
    "    constant PrP &p [[buffer(3)]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint tgsz [[threads_per_threadgroup]]) {\n"
    "    if (st->converged != 0u) return;\n"
    "    float2 sl = float2(0.0f), sd = float2(0.0f);\n"
    "    for (uint i = lid; i < p.total_parts; i += tgsz) {\n"
    "        sl = ds_add(sl, p_l1[i]);\n"
    "        sd = ds_add(sd, p_dang[i]);\n"
    "    }\n"
    "    threadgroup float2 smem[32];\n"
    "    uint n_sg = (tgsz + 31u) >> 5u;\n"
    "    float2 tl = ds_tg_sum(sl, smem, lid, n_sg);\n"
    "    float2 td = ds_tg_sum(sd, smem, lid, n_sg);\n"
    "    if (lid == 0u) {\n"
    "        st->l1_hi = tl.x; st->l1_lo = tl.y;\n"
    "        st->dang_hi = td.x; st->dang_lo = td.y;\n"
    "        float dang = td.x + td.y;\n"
    "        float l1 = tl.x + tl.y;\n"
    "        st->base_val = fma(1.0f - p.damping, p.inv_v, p.damping * dang * p.inv_v);\n"
    "        st->iters++;\n"
    "        st->final_slot = p.iter_slot;\n"
    "        if ((p.fixed_iters == 0u && l1 <= p.tol) || st->iters >= p.max_iters) {\n"
    "            st->converged = 1u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void pr_copy_out(\n"
    "    device const float *r0 [[buffer(0)]],\n"
    "    device const float *r1 [[buffer(1)]],\n"
    "    device float *out [[buffer(2)]],\n"
    "    device const PrState *st [[buffer(3)]],\n"
    "    constant PrP &p [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < p.v) {\n"
    "        out[gid] = (st->final_slot == 0u) ? r0[gid] : r1[gid];\n"
    "    }\n"
    "}\n";

static const char graph_msl_part4[] =
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Kernels 4: Lock-Free Afforest / Shiloach-Vishkin Connected Components\n"
    "// -------------------------------------------------------------------\n"
    "\n"
    "struct CcP { uint v, e, is_dir, sample_k; };\n"
    "struct CcState {\n"
    "    uint hook_ind[4];\n"
    "    uint comp_ind[4];\n"
    "    atomic_uint hook_changed;\n"
    "    atomic_uint comp_changed;\n"
    "    uint giant_comp, skip_giant, iters;\n"
    "    atomic_uint n_components;\n"
    "    uint pad[2];\n"
    "};\n"
    "\n"
    "static inline void cc_hook_pair(device atomic_uint *comp, uint u, uint v,\n"
    "                                device atomic_uint *changed) {\n"
    "    uint ru = atomic_load_explicit(&comp[u], memory_order_relaxed);\n"
    "    uint rv = atomic_load_explicit(&comp[v], memory_order_relaxed);\n"
    "    if (ru == rv) return;\n"
    "    uint hi = (ru > rv) ? ru : rv;\n"
    "    uint lo = (ru > rv) ? rv : ru;\n"
    "    uint old = atomic_fetch_min_explicit(&comp[hi], lo, memory_order_relaxed);\n"
    "    if (lo < old) {\n"
    "        atomic_store_explicit(changed, 1u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cc_init(\n"
    "    device uint *comp [[buffer(0)]],\n"
    "    device CcState *st [[buffer(1)]],\n"
    "    constant CcP &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < p.v) comp[gid] = gid;\n"
    "    if (gid == 0u) {\n"
    "        uint tg = (p.v + 255u) >> 8u;\n"
    "        st->hook_ind[0] = (p.e > 0u) ? tg : 0u;\n"
    "        st->hook_ind[1] = 1u; st->hook_ind[2] = 1u;\n"
    "        st->comp_ind[0] = 0u;\n"
    "        st->comp_ind[1] = 1u; st->comp_ind[2] = 1u;\n"
    "        atomic_store_explicit(&st->hook_changed, 1u, memory_order_relaxed);\n"
    "        atomic_store_explicit(&st->comp_changed, 0u, memory_order_relaxed);\n"
    "        st->giant_comp = 0xffffffffu;\n"
    "        st->skip_giant = 0u;\n"
    "        st->iters = 0u;\n"
    "        atomic_store_explicit(&st->n_components, 0u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cc_sample_hook(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device atomic_uint *comp [[buffer(2)]],\n"
    "    device CcState *st [[buffer(3)]],\n"
    "    constant CcP &p [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= p.v) return;\n"
    "    uint ks = row_ptr[gid], ke = row_ptr[gid + 1u];\n"
    "    if (ks + p.sample_k < ke) {\n"
    "        uint w = col_idx[ks + p.sample_k];\n"
    "        if (w != gid) cc_hook_pair(comp, gid, w, &st->hook_changed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cc_compress_jump(\n"
    "    device atomic_uint *comp [[buffer(0)]],\n"
    "    device CcState *st [[buffer(1)]],\n"
    "    constant CcP &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= p.v) return;\n"
    "    uint r = atomic_load_explicit(&comp[gid], memory_order_relaxed);\n"
    "    uint gp = atomic_load_explicit(&comp[r], memory_order_relaxed);\n"
    "    if (gp != r) {\n"
    "        for (uint s = 0u; s < 16u; s++) {\n"
    "            uint ggp = atomic_load_explicit(&comp[gp], memory_order_relaxed);\n"
    "            if (ggp == gp) break;\n"
    "            gp = ggp;\n"
    "        }\n"
    "        atomic_fetch_min_explicit(&comp[gid], gp, memory_order_relaxed);\n"
    "        atomic_store_explicit(&st->comp_changed, 1u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cc_sample_giant(\n"
    "    device const uint *comp [[buffer(0)]],\n"
    "    device CcState *st [[buffer(1)]],\n"
    "    constant CcP &p [[buffer(2)]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    // 256-thread single TG: sample 256 evenly-spaced vertices & find mode.\n"
    "    threadgroup uint samp[256];\n"
    "    uint step = max(1u, p.v >> 8u);\n"
    "    uint u = (lid * step) % p.v;\n"
    "    uint r = comp[u];\n"
    "    for (uint s = 0u; s < 16u; s++) {\n"
    "        uint nr = comp[r];\n"
    "        if (nr == r) break;\n"
    "        r = nr;\n"
    "    }\n"
    "    samp[lid] = r;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        if (p.is_dir != 0u || p.v < 1024u) {\n"
    "            st->skip_giant = 0u;\n"
    "            st->giant_comp = 0xffffffffu;\n"
    "        } else {\n"
    "            // Boyer-Moore majority vote + exact count verification\n"
    "            uint cand = samp[0], votes = 1u;\n"
    "            for (uint i = 1u; i < 256u; i++) {\n"
    "                if (samp[i] == cand) votes++;\n"
    "                else if (votes == 0u) { cand = samp[i]; votes = 1u; }\n"
    "                else votes--;\n"
    "            }\n"
    "            uint freq = 0u;\n"
    "            for (uint i = 0u; i < 256u; i++) {\n"
    "                if (samp[i] == cand) freq++;\n"
    "            }\n"
    "            if (freq >= 64u) {\n"
    "                st->giant_comp = cand;\n"
    "                st->skip_giant = 1u;\n"
    "            } else {\n"
    "                st->skip_giant = 0u;\n"
    "                st->giant_comp = 0xffffffffu;\n"
    "            }\n"
    "        }\n"
    "        uint tg = (p.v + 255u) >> 8u;\n"
    "        st->hook_ind[0] = (p.e > 0u) ? tg : 0u;\n"
    "        atomic_store_explicit(&st->hook_changed, 0u, memory_order_relaxed);\n"
    "        atomic_store_explicit(&st->comp_changed, (p.e > 0u) ? 1u : 0u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cc_hook_full(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device atomic_uint *comp [[buffer(2)]],\n"
    "    device CcState *st [[buffer(3)]],\n"
    "    constant CcP &p [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
    "    bool active = (gid < p.v);\n"
    "    uint skip_g = st->skip_giant;\n"
    "    uint giant = st->giant_comp;\n"
    "    if (active && skip_g != 0u &&\n"
    "        atomic_load_explicit(&comp[gid], memory_order_relaxed) == giant) {\n"
    "        active = false;\n"
    "    }\n"
    "    uint ks = active ? row_ptr[gid] : 0u;\n"
    "    uint ke = active ? row_ptr[gid + 1u] : 0u;\n"
    "    uint deg = ke - ks;\n"
    "    // Cooperative SIMDgroup pass for hub vertices (deg > 32)\n"
    "    simd_vote vote = simd_ballot(active && deg > 32u);\n"
    "    uint mask = uint(simd_vote::vote_t(vote));\n"
    "    while (mask != 0u) {\n"
    "        uint si = ctz(mask);\n"
    "        mask &= mask - 1u;\n"
    "        uint hu = simd_shuffle(gid, si);\n"
    "        uint hks = simd_shuffle(ks, si);\n"
    "        uint hke = simd_shuffle(ke, si);\n"
    "        for (uint e = hks + sg_tid; e < hke; e += 32u) {\n"
    "            uint w = col_idx[e];\n"
    "            if (w != hu) cc_hook_pair(comp, hu, w, &st->hook_changed);\n"
    "        }\n"
    "    }\n"
    "    if (active && deg <= 32u) {\n"
    "        for (uint e = ks; e < ke; e++) {\n"
    "            uint w = col_idx[e];\n"
    "            if (w != gid) cc_hook_pair(comp, gid, w, &st->hook_changed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cc_prep_compress(\n"
    "    device CcState *st [[buffer(0)]],\n"
    "    constant CcP &p [[buffer(1)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint hc = atomic_load_explicit(&st->hook_changed, memory_order_relaxed);\n"
    "    uint cc = atomic_load_explicit(&st->comp_changed, memory_order_relaxed);\n"
    "    uint tg = (p.v + 255u) >> 8u;\n"
    "    if (hc != 0u || cc != 0u) {\n"
    "        st->comp_ind[0] = tg;\n"
    "        atomic_store_explicit(&st->comp_changed, 0u, memory_order_relaxed);\n"
    "    } else {\n"
    "        st->comp_ind[0] = 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cc_prep_next_hook(\n"
    "    device CcState *st [[buffer(0)]],\n"
    "    constant CcP &p [[buffer(1)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint hc = atomic_load_explicit(&st->hook_changed, memory_order_relaxed);\n"
    "    uint cc = atomic_load_explicit(&st->comp_changed, memory_order_relaxed);\n"
    "    uint tg = (p.v + 255u) >> 8u;\n"
    "    if (hc != 0u || cc != 0u) {\n"
    "        st->iters++;\n"
    "        st->hook_ind[0] = tg;\n"
    "        atomic_store_explicit(&st->hook_changed, 0u, memory_order_relaxed);\n"
    "    } else {\n"
    "        st->hook_ind[0] = 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cc_count_roots(\n"
    "    device const uint *comp [[buffer(0)]],\n"
    "    device CcState *st [[buffer(1)]],\n"
    "    constant CcP &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
    "    uint is_root = (gid < p.v && comp[gid] == gid) ? 1u : 0u;\n"
    "    uint sr = simd_sum(is_root);\n"
    "    if (sg_tid == 0u && sr > 0u) {\n"
    "        atomic_fetch_add_explicit(&st->n_components, sr, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Kernels 5: Degree-Ordered DAG Triangle Counting (2-Bucket + 64-bit)\n"
    "// -------------------------------------------------------------------\n"
    "\n"
    "struct TcP {\n"
    "    uint n_short, n_long, total_parts, long_part_off, has_stage, pad0;\n"
    "};\n"
    "\n"
    "static inline bool bsearch_u32(device const uint *arr, uint lo, uint hi, uint key) {\n"
    "    while (lo < hi) {\n"
    "        uint mid = lo + ((hi - lo) >> 1u);\n"
    "        uint v = arr[mid];\n"
    "        if (v < key) lo = mid + 1u;\n"
    "        else if (v > key) hi = mid;\n"
    "        else return true;\n"
    "    }\n"
    "    return false;\n"
    "}\n"
    "\n"
    "static inline ulong simd_sum_u64(ulong val) {\n"
    "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
    "        uint lo = simd_shuffle_down(uint(val), off);\n"
    "        uint hi = simd_shuffle_down(uint(val >> 32ul), off);\n"
    "        val += ulong(lo) | (ulong(hi) << 32ul);\n"
    "    }\n"
    "    return val;\n"
    "}\n"
    "\n"
    "static inline ulong tg_sum_u64(ulong val, threadgroup ulong *smem, uint lid, uint n_sg) {\n"
    "    uint sg_id = lid >> 5u;\n"
    "    uint sg_tid = lid & 31u;\n"
    "    val = simd_sum_u64(val);\n"
    "    if (sg_tid == 0u) smem[sg_id] = val;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        ulong v = (sg_tid < n_sg) ? smem[sg_tid] : 0ul;\n"
    "        v = simd_sum_u64(v);\n"
    "        if (sg_tid == 0u) smem[0] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    ulong res = smem[0];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return res;\n"
    "}\n"
    "\n"
    "kernel void tc_short_edges(\n"
    "    device const uint *dag_rp [[buffer(0)]],\n"
    "    device const uint *dag_ci [[buffer(1)]],\n"
    "    device const uint *dag_src [[buffer(2)]],\n"
    "    device const uint *short_edges [[buffer(3)]],\n"
    "    device ulong *partials [[buffer(4)]],\n"
    "    constant TcP &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint tgsz [[threads_per_threadgroup]]) {\n"
    "    uint idx = tgid * tgsz + lid;\n"
    "    ulong cnt = 0ul;\n"
    "    if (idx < p.n_short) {\n"
    "        uint e = short_edges[idx];\n"
    "        uint a = dag_src[e];\n"
    "        uint as_ = e + 1u;\n"
    "        uint ae = dag_rp[a + 1u];\n"
    "        uint la = ae - as_;\n"
    "        uint b = dag_ci[e];\n"
    "        uint bs = dag_rp[b];\n"
    "        uint be = dag_rp[b + 1u];\n"
    "        uint lb = be - bs;\n"
    "        if (la > 0u && lb > 0u &&\n"
    "            dag_ci[ae - 1u] >= dag_ci[bs] && dag_ci[be - 1u] >= dag_ci[as_]) {\n"
    "            if (la <= lb) {\n"
    "                if (lb >= (la << 2u)) {\n"
    "                    uint lo = bs;\n"
    "                    for (uint i = as_; i < ae; i++) {\n"
    "                        uint key = dag_ci[i];\n"
    "                        uint hi = be;\n"
    "                        while (lo < hi) {\n"
    "                            uint mid = lo + ((hi - lo) >> 1u);\n"
    "                            if (dag_ci[mid] < key) lo = mid + 1u;\n"
    "                            else hi = mid;\n"
    "                        }\n"
    "                        if (lo < be && dag_ci[lo] == key) { cnt++; lo++; }\n"
    "                        if (lo >= be) break;\n"
    "                    }\n"
    "                } else {\n"
    "                    uint ia = as_, ib = bs;\n"
    "                    while (ia < ae && ib < be) {\n"
    "                        uint x = dag_ci[ia], y = dag_ci[ib];\n"
    "                        if (x == y) { cnt++; ia++; ib++; }\n"
    "                        else if (x < y) ia++;\n"
    "                        else ib++;\n"
    "                    }\n"
    "                }\n"
    "            } else {\n"
    "                if (la >= (lb << 2u)) {\n"
    "                    uint lo = as_;\n"
    "                    for (uint i = bs; i < be; i++) {\n"
    "                        uint key = dag_ci[i];\n"
    "                        uint hi = ae;\n"
    "                        while (lo < hi) {\n"
    "                            uint mid = lo + ((hi - lo) >> 1u);\n"
    "                            if (dag_ci[mid] < key) lo = mid + 1u;\n"
    "                            else hi = mid;\n"
    "                        }\n"
    "                        if (lo < ae && dag_ci[lo] == key) { cnt++; lo++; }\n"
    "                        if (lo >= ae) break;\n"
    "                    }\n"
    "                } else {\n"
    "                    uint ia = as_, ib = bs;\n"
    "                    while (ia < ae && ib < be) {\n"
    "                        uint x = dag_ci[ia], y = dag_ci[ib];\n"
    "                        if (x == y) { cnt++; ia++; ib++; }\n"
    "                        else if (x < y) ia++;\n"
    "                        else ib++;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup ulong smem[32];\n"
    "    uint n_sg = (tgsz + 31u) >> 5u;\n"
    "    ulong tot = tg_sum_u64(cnt, smem, lid, n_sg);\n"
    "    if (lid == 0u) partials[tgid] = tot;\n"
    "}\n"
    "\n"
    "kernel void tc_long_edges(\n"
    "    device const uint *dag_rp [[buffer(0)]],\n"
    "    device const uint *dag_ci [[buffer(1)]],\n"
    "    device const uint *dag_src [[buffer(2)]],\n"
    "    device const uint *long_edges [[buffer(3)]],\n"
    "    device ulong *partials [[buffer(4)]],\n"
    "    constant TcP &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint tgsz [[threads_per_threadgroup]]) {\n"
    "    // 1 SIMDgroup (32 threads) cooperatively intersects 1 DAG edge\n"
    "    uint n_sg = tgsz >> 5u;\n"
    "    uint sg_id = lid >> 5u;\n"
    "    uint sg_tid = lid & 31u;\n"
    "    uint idx = tgid * n_sg + sg_id;\n"
    "    ulong cnt = 0ul;\n"
    "    if (idx < p.n_long) {\n"
    "        uint e = long_edges[idx];\n"
    "        uint a = dag_src[e];\n"
    "        uint as_ = e + 1u;\n"
    "        uint ae = dag_rp[a + 1u];\n"
    "        uint la = ae - as_;\n"
    "        uint b = dag_ci[e];\n"
    "        uint bs = dag_rp[b];\n"
    "        uint be = dag_rp[b + 1u];\n"
    "        uint lb = be - bs;\n"
    "        if (la > 0u && lb > 0u &&\n"
    "            dag_ci[ae - 1u] >= dag_ci[bs] && dag_ci[be - 1u] >= dag_ci[as_]) {\n"
    "            uint ss = (la <= lb) ? as_ : bs;\n"
    "            uint se = (la <= lb) ? ae : be;\n"
    "            uint ls = (la <= lb) ? bs : as_;\n"
    "            uint le = (la <= lb) ? be : ae;\n"
    "            for (uint i = ss + sg_tid; i < se; i += 32u) {\n"
    "                if (bsearch_u32(dag_ci, ls, le, dag_ci[i])) cnt++;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup ulong smem[32];\n"
    "    ulong tot = tg_sum_u64(cnt, smem, lid, n_sg);\n"
    "    if (lid == 0u) partials[p.long_part_off + tgid] = tot;\n"
    "}\n"
    "\n"
    "kernel void tc_reduce_u64(\n"
    "    device const ulong *partials [[buffer(0)]],\n"
    "    device ulong *count_out [[buffer(1)]],\n"
    "    device ulong *stage_out [[buffer(2)]],\n"
    "    constant TcP &p [[buffer(3)]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint tgsz [[threads_per_threadgroup]]) {\n"
    "    ulong acc = 0ul;\n"
    "    for (uint i = lid; i < p.total_parts; i += tgsz) {\n"
    "        acc += partials[i];\n"
    "    }\n"
    "    threadgroup ulong smem[32];\n"
    "    uint n_sg = (tgsz + 31u) >> 5u;\n"
    "    ulong tot = tg_sum_u64(acc, smem, lid, n_sg);\n"
    "    if (lid == 0u) {\n"
    "        count_out[0] = tot;\n"
    "        if (p.has_stage != 0u) stage_out[0] = tot;\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Library & PSOs (with ARC partial-init cleanup)
// ---------------------------------------------------------------------------

typedef struct graph_gpu_cache {
    uint64_t registry_id;
    id<MTLLibrary> lib;
    // BFS
    id<MTLComputePipelineState> bfs_init;
    id<MTLComputePipelineState> bfs_push;
    id<MTLComputePipelineState> bfs_pull;
    id<MTLComputePipelineState> bfs_step_finalize;
    id<MTLComputePipelineState> bfs_clear_bits;
    id<MTLComputePipelineState> bfs_list_to_bits;
    id<MTLComputePipelineState> bfs_bits_to_list;
    id<MTLComputePipelineState> bfs_reset_next;
    id<MTLComputePipelineState> bfs_pull_range;
    // SSSP
    id<MTLComputePipelineState> sssp_init;
    id<MTLComputePipelineState> sssp_relax;
    id<MTLComputePipelineState> sssp_clear_in_next;
    id<MTLComputePipelineState> sssp_step_finalize;
    // PageRank
    id<MTLComputePipelineState> pr_init;
    id<MTLComputePipelineState> pr_pull_short;
    id<MTLComputePipelineState> pr_pull_med;
    id<MTLComputePipelineState> pr_pull_long_chunk;
    id<MTLComputePipelineState> pr_pull_long_reduce;
    id<MTLComputePipelineState> pr_step_finalize;
    id<MTLComputePipelineState> pr_copy_out;
    // CC
    id<MTLComputePipelineState> cc_init;
    id<MTLComputePipelineState> cc_sample_hook;
    id<MTLComputePipelineState> cc_compress_jump;
    id<MTLComputePipelineState> cc_sample_giant;
    id<MTLComputePipelineState> cc_hook_full;
    id<MTLComputePipelineState> cc_prep_compress;
    id<MTLComputePipelineState> cc_prep_next_hook;
    id<MTLComputePipelineState> cc_count_roots;
    // Triangles
    id<MTLComputePipelineState> tc_short_edges;
    id<MTLComputePipelineState> tc_long_edges;
    id<MTLComputePipelineState> tc_reduce_u64;

    struct graph_gpu_cache *next;
} graph_gpu_cache;

static pthread_mutex_t g_graph_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static graph_gpu_cache *g_graph_cache_head = NULL;

static void clear_graph_cache(graph_gpu_cache *c)
{
    c->lib = nil;
    c->bfs_init = nil;
    c->bfs_push = nil;
    c->bfs_pull = nil;
    c->bfs_step_finalize = nil;
    c->bfs_clear_bits = nil;
    c->bfs_list_to_bits = nil;
    c->bfs_bits_to_list = nil;
    c->bfs_reset_next = nil;
    c->bfs_pull_range = nil;
    c->sssp_init = nil;
    c->sssp_relax = nil;
    c->sssp_clear_in_next = nil;
    c->sssp_step_finalize = nil;
    c->pr_init = nil;
    c->pr_pull_short = nil;
    c->pr_pull_med = nil;
    c->pr_pull_long_chunk = nil;
    c->pr_pull_long_reduce = nil;
    c->pr_step_finalize = nil;
    c->pr_copy_out = nil;
    c->cc_init = nil;
    c->cc_sample_hook = nil;
    c->cc_compress_jump = nil;
    c->cc_sample_giant = nil;
    c->cc_hook_full = nil;
    c->cc_prep_compress = nil;
    c->cc_prep_next_hook = nil;
    c->cc_count_roots = nil;
    c->tc_short_edges = nil;
    c->tc_long_edges = nil;
    c->tc_reduce_u64 = nil;
}

static id<MTLComputePipelineState> make_graph_pso(id<MTLDevice> dev,
                                                  id<MTLLibrary> lib,
                                                  NSString *name, char *msg,
                                                  size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "missing Metal graph kernel function");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to build Metal graph pipeline");
    }
    return pso;
}

static graph_gpu_cache *get_graph_gpu_cache(id<MTLDevice> dev, char *msg,
                                            size_t msg_sz)
{
    const uint64_t reg_id = dev.registryID;
    pthread_mutex_lock(&g_graph_cache_lock);
    for (graph_gpu_cache *c = g_graph_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == reg_id) {
            pthread_mutex_unlock(&g_graph_cache_lock);
            return c;
        }
    }

    graph_gpu_cache *node = calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory caching Metal graph pipelines");
        pthread_mutex_unlock(&g_graph_cache_lock);
        return NULL;
    }
    node->registry_id = reg_id;

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;

    NSMutableString *src = [NSMutableString stringWithUTF8String:graph_msl_part1];
    [src appendString:[NSString stringWithUTF8String:graph_msl_part2]];
    [src appendString:[NSString stringWithUTF8String:graph_msl_part3]];
    [src appendString:[NSString stringWithUTF8String:graph_msl_part4]];

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "Metal graph library compilation failed");
        clear_graph_cache(node);
        free(node);
        pthread_mutex_unlock(&g_graph_cache_lock);
        return NULL;
    }
    node->lib = lib;

    node->bfs_init = make_graph_pso(dev, lib, @"bfs_init", msg, msg_sz);
    node->bfs_push = make_graph_pso(dev, lib, @"bfs_push", msg, msg_sz);
    node->bfs_pull = make_graph_pso(dev, lib, @"bfs_pull", msg, msg_sz);
    node->bfs_step_finalize =
        make_graph_pso(dev, lib, @"bfs_step_finalize", msg, msg_sz);
    node->bfs_clear_bits =
        make_graph_pso(dev, lib, @"bfs_clear_bits", msg, msg_sz);
    node->bfs_list_to_bits =
        make_graph_pso(dev, lib, @"bfs_list_to_bits", msg, msg_sz);
    node->bfs_bits_to_list =
        make_graph_pso(dev, lib, @"bfs_bits_to_list", msg, msg_sz);
    node->bfs_reset_next =
        make_graph_pso(dev, lib, @"bfs_reset_next", msg, msg_sz);
    node->bfs_pull_range =
        make_graph_pso(dev, lib, @"bfs_pull_range", msg, msg_sz);

    node->sssp_init = make_graph_pso(dev, lib, @"sssp_init", msg, msg_sz);
    node->sssp_relax = make_graph_pso(dev, lib, @"sssp_relax", msg, msg_sz);
    node->sssp_clear_in_next =
        make_graph_pso(dev, lib, @"sssp_clear_in_next", msg, msg_sz);
    node->sssp_step_finalize =
        make_graph_pso(dev, lib, @"sssp_step_finalize", msg, msg_sz);

    node->pr_init = make_graph_pso(dev, lib, @"pr_init", msg, msg_sz);
    node->pr_pull_short =
        make_graph_pso(dev, lib, @"pr_pull_short", msg, msg_sz);
    node->pr_pull_med = make_graph_pso(dev, lib, @"pr_pull_med", msg, msg_sz);
    node->pr_pull_long_chunk =
        make_graph_pso(dev, lib, @"pr_pull_long_chunk", msg, msg_sz);
    node->pr_pull_long_reduce =
        make_graph_pso(dev, lib, @"pr_pull_long_reduce", msg, msg_sz);
    node->pr_step_finalize =
        make_graph_pso(dev, lib, @"pr_step_finalize", msg, msg_sz);
    node->pr_copy_out = make_graph_pso(dev, lib, @"pr_copy_out", msg, msg_sz);

    node->cc_init = make_graph_pso(dev, lib, @"cc_init", msg, msg_sz);
    node->cc_sample_hook =
        make_graph_pso(dev, lib, @"cc_sample_hook", msg, msg_sz);
    node->cc_compress_jump =
        make_graph_pso(dev, lib, @"cc_compress_jump", msg, msg_sz);
    node->cc_sample_giant =
        make_graph_pso(dev, lib, @"cc_sample_giant", msg, msg_sz);
    node->cc_hook_full = make_graph_pso(dev, lib, @"cc_hook_full", msg, msg_sz);
    node->cc_prep_compress =
        make_graph_pso(dev, lib, @"cc_prep_compress", msg, msg_sz);
    node->cc_prep_next_hook =
        make_graph_pso(dev, lib, @"cc_prep_next_hook", msg, msg_sz);
    node->cc_count_roots =
        make_graph_pso(dev, lib, @"cc_count_roots", msg, msg_sz);

    node->tc_short_edges =
        make_graph_pso(dev, lib, @"tc_short_edges", msg, msg_sz);
    node->tc_long_edges =
        make_graph_pso(dev, lib, @"tc_long_edges", msg, msg_sz);
    node->tc_reduce_u64 =
        make_graph_pso(dev, lib, @"tc_reduce_u64", msg, msg_sz);

    int ok = (node->bfs_init != nil && node->bfs_push != nil &&
              node->bfs_pull != nil && node->bfs_step_finalize != nil &&
              node->bfs_clear_bits != nil && node->bfs_list_to_bits != nil &&
              node->bfs_bits_to_list != nil && node->bfs_reset_next != nil &&
              node->bfs_pull_range != nil && node->sssp_init != nil &&
              node->sssp_relax != nil && node->sssp_clear_in_next != nil &&
              node->sssp_step_finalize != nil && node->pr_init != nil &&
              node->pr_pull_short != nil && node->pr_pull_med != nil &&
              node->pr_pull_long_chunk != nil &&
              node->pr_pull_long_reduce != nil &&
              node->pr_step_finalize != nil && node->pr_copy_out != nil &&
              node->cc_init != nil && node->cc_sample_hook != nil &&
              node->cc_compress_jump != nil && node->cc_sample_giant != nil &&
              node->cc_hook_full != nil && node->cc_prep_compress != nil &&
              node->cc_prep_next_hook != nil && node->cc_count_roots != nil &&
              node->tc_short_edges != nil && node->tc_long_edges != nil &&
              node->tc_reduce_u64 != nil);

    if (!ok) {
        clear_graph_cache(node);
        free(node);
        pthread_mutex_unlock(&g_graph_cache_lock);
        return NULL;
    }

    node->next = g_graph_cache_head;
    g_graph_cache_head = node;
    pthread_mutex_unlock(&g_graph_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    GSC_PRIV_0 = 0, // f_list0 / r0 / tc_partials
    GSC_PRIV_1 = 1, // f_list1 / r1
    GSC_PRIV_2 = 2, // vis_bits / c0
    GSC_PRIV_3 = 3, // f_bits0 / c1
    GSC_PRIV_4 = 4, // f_bits1 / pr_l1_parts
    GSC_PRIV_5 = 5, // pr_dang_parts
    GSC_PRIV_6 = 6, // pr_chunk_out
    GSC_PRIV_COUNT = 7
};

@interface BmGraphScratch : NSObject {
  @public
    id<MTLBuffer> _priv[GSC_PRIV_COUNT];
    id<MTLBuffer> _state;     // shared state struct (BfsState/SsspState/PrState/CcState)
    id<MTLBuffer> _shared[4]; // shared buffers for HETERO (r0, r1, c0, c1 or bitsets)
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmGraphScratch
- (void)dealloc
{
    for (int i = 0; i < GSC_PRIV_COUNT; i++) {
        _priv[i] = nil;
    }
    _state = nil;
    for (int i = 0; i < 4; i++) {
        _shared[i] = nil;
    }
}
@end

static int ensure_g_priv(BmGraphScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_g_state(BmGraphScratch *sc, id<MTLDevice> dev, size_t bytes)
{
    const size_t need = bytes > 256u ? bytes : 256u;
    if (sc->_state == nil || sc->_state.length < need) {
        sc->_state = [dev newBufferWithLength:need
                                      options:MTLResourceStorageModeShared];
    }
    return sc->_state != nil;
}

static int ensure_g_shared(BmGraphScratch *sc, id<MTLDevice> dev, int slot,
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

@interface BmGraphScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmGraphScratch *> *_slots;
}
- (BmGraphScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmGraphScratch *)sc;
@end

@implementation BmGraphScratchPool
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

- (BmGraphScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmGraphScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmGraphScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmGraphScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmGraphScratch *)sc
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
// GPU Graph Handle, Private Blit Helper, & Adaptive Hetero State
// ---------------------------------------------------------------------------

enum {
    GRAPH_OP_BFS = 0,
    GRAPH_OP_SSSP = 1,
    GRAPH_OP_PAGERANK = 2,
    GRAPH_OP_CC = 3,
    GRAPH_OP_TRIANGLES = 4,
    GRAPH_OP_COUNT = 5
};

typedef struct graph_hetero_state {
    double gpu_frac;
    uint64_t shape_key;
    uint32_t calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} graph_hetero_state;

struct bm_gpu_graph {
    bm_graph_mode mode;
    bm_graph_desc desc;
    bm_cpu_graph *cpu;
    bm_cpu_graph_view view;

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    id<MTLSharedEvent> cpu_event;
    uint64_t cpu_signal;
    id<MTLBuffer> dummy_buf;
    graph_gpu_cache *cache;

    // Immutable private GPU CSR & transpose buffers
    id<MTLBuffer> row_ptr_buf;
    id<MTLBuffer> col_idx_buf;
    id<MTLBuffer> weights_buf;
    id<MTLBuffer> in_rp_buf;
    id<MTLBuffer> in_ci_buf;
    id<MTLBuffer> out_deg_buf;
    id<MTLBuffer> inv_od_buf;

    // Pre-bucketed incoming CSR for degree-adaptive PageRank (ascending by row)
    uint32_t pr_n_short;
    uint32_t pr_n_med;
    uint32_t pr_n_long;
    uint32_t pr_n_chunks;
    int pr_direct_all_short;
    uint32_t *pr_short_host;
    uint32_t *pr_med_host;
    gpu_pr_long_row *pr_long_host;
    id<MTLBuffer> pr_short_buf;
    id<MTLBuffer> pr_med_buf;
    id<MTLBuffer> pr_long_chunks_buf;
    id<MTLBuffer> pr_long_rows_buf;

    // Lazy private GPU degree-ordered DAG buffers for Triangle Counting
    pthread_mutex_t tc_lock;
    int tc_ready;
    uint32_t tc_dag_m;
    uint32_t tc_n_short;
    uint32_t tc_n_long;
    uint32_t *tc_short_host;
    uint32_t *tc_long_host;
    id<MTLBuffer> tc_dag_rp_buf;
    id<MTLBuffer> tc_dag_ci_buf;
    id<MTLBuffer> tc_dag_src_buf;
    id<MTLBuffer> tc_short_buf;
    id<MTLBuffer> tc_long_buf;

    BmGraphScratch *sync_scratch;
    BmGraphScratchPool *encode_pool;

    float user_split_frac;
    graph_hetero_state hetero[GRAPH_OP_COUNT];
    uint32_t hetero_cpu_threads;

    // Lazily probed AUTO shape verdict, cached as
    // (gpu_ok << 33) | (1 << 32) | source so a graph pays for the probe once.
    _Atomic uint64_t auto_bfs_shape;
    _Atomic uint64_t auto_cc_shape;

    pthread_mutex_t lock;
};

// Fraction of the vertex range that an arc covers on average: 256 rows spread
// over the range, up to 8 arcs each, mean |to - from| divided by V. Measured on
// M4 Pro: paths, rings, 4- and 8-connected grids, grids with a few long
// shortcuts and clique chains stay at 0.0000-0.0075, while Erdos-Renyi, BA and
// RMAT graphs sit at 0.33-0.40 and a star at 0.50.
static double graph_auto_arc_span(const bm_cpu_graph_view *view)
{
    if (view->v == 0u || view->e == 0u || view->row_ptr == NULL ||
        view->col_idx == NULL) {
        return 1.0;
    }
    uint64_t sum = 0u, n = 0u;
    for (uint32_t r = 0u; r < GRAPH_AUTO_SPAN_ROWS; r++) {
        uint32_t u = (uint32_t)((uint64_t)r * (uint64_t)view->v /
                                (uint64_t)GRAPH_AUTO_SPAN_ROWS);
        if (u >= view->v) {
            u = view->v - 1u;
        }
        const uint32_t s = view->row_ptr[u], t = view->row_ptr[u + 1u];
        const uint32_t deg = t - s;
        if (deg == 0u) {
            continue;
        }
        const uint32_t step = (deg > GRAPH_AUTO_SPAN_ARCS) ? (deg / GRAPH_AUTO_SPAN_ARCS) : 1u;
        for (uint32_t i = s; i < t; i += step) {
            const uint32_t c = view->col_idx[i];
            sum += (uint64_t)((c > u) ? (c - u) : (u - c));
            n++;
        }
    }
    if (n == 0u) {
        return 0.0;
    }
    return (double)sum / ((double)n * (double)view->v);
}

// Estimated number of BFS levels from `source`, from a bounded breadth-first
// walk that spends at most GRAPH_AUTO_PROBE_ARCS arcs: the count is exact when
// the walk finished inside its caps, extrapolated from the growth of the last
// two complete levels when the frontier was still exploding, and V (never
// worth the GPU) when the frontier crawls.
static double graph_auto_level_est(const bm_cpu_graph_view *view, uint32_t source)
{
    const uint32_t v = view->v;
    if (v == 0u || source >= v || view->row_ptr == NULL || view->col_idx == NULL) {
        return (double)v;
    }
    const size_t words = ((size_t)v + 63u) / 64u;
    uint64_t *vis = (uint64_t *)calloc(words + 1u, sizeof(uint64_t));
    uint32_t *cur = (uint32_t *)malloc(sizeof(uint32_t) * (GRAPH_AUTO_PROBE_ARCS + 2u));
    uint32_t *nxt = (uint32_t *)malloc(sizeof(uint32_t) * (GRAPH_AUTO_PROBE_ARCS + 2u));
    if (vis == NULL || cur == NULL || nxt == NULL) {
        free(vis);
        free(cur);
        free(nxt);
        return (double)v;
    }
    cur[0] = source;
    vis[source >> 6] |= 1ull << (source & 63u);
    uint32_t f = 1u, levels = 0u, work = 0u, total = 1u;
    uint32_t f_last = 0u, f_prev_complete = 0u, complete = 0u;
    int sat = 0, done = 0;
    while (f > 0u && levels < GRAPH_AUTO_PROBE_LEVELS && work < GRAPH_AUTO_PROBE_ARCS) {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < f; i++) {
            const uint32_t u = cur[i];
            const uint32_t s = view->row_ptr[u], t = view->row_ptr[u + 1u];
            for (uint32_t j = s; j < t; j++) {
                if (work >= GRAPH_AUTO_PROBE_ARCS) {
                    sat = 1;
                    break;
                }
                work++;
                const uint32_t c = view->col_idx[j];
                const uint64_t bit = 1ull << (c & 63u);
                if ((vis[c >> 6] & bit) != 0ull) {
                    continue;
                }
                vis[c >> 6] |= bit;
                nxt[n++] = c;
            }
            if (sat != 0) {
                break;
            }
        }
        if (n == 0u && sat == 0) {
            done = 1;
            levels++;
            break;
        }
        levels++;
        if (sat == 0) {
            f_prev_complete = f_last;
            f_last = n;
            complete++;
        }
        f = n;
        total += n;
        uint32_t *tmp = cur;
        cur = nxt;
        nxt = tmp;
        if (sat != 0) {
            break;
        }
    }
    free(vis);
    free(cur);
    free(nxt);

    double fl, growth;
    if (complete >= 2u) {
        fl = (double)f_last;
        growth = (double)f_last / (double)f_prev_complete;
    } else if (complete == 1u) {
        fl = (double)f_last;
        growth = (double)f_last; // the source itself is a frontier of one
    } else {
        fl = (double)GRAPH_AUTO_PROBE_ARCS; // first level hit the budget: hub
        growth = (double)GRAPH_AUTO_PROBE_ARCS;
    }
    if (done != 0) {
        return (double)levels;
    }
    if (levels >= GRAPH_AUTO_PROBE_LEVELS || growth < 2.0) {
        return (double)v;
    }
    const double rem = (double)((v > total) ? (v - total) : 0u) / fl;
    double est = (double)complete + 1.0 + log(rem > 1.0 ? rem : 1.0) / log(growth);
    if (est > (double)v) {
        est = (double)v;
    }
    return est;
}

// Highest out-degree in the graph: one sequential pass over the degree array
// the CPU plan already holds.
static uint32_t graph_auto_max_deg(const bm_cpu_graph_view *view)
{
    if (view->out_deg == NULL) {
        return 0u;
    }
    uint32_t md = 0u;
    for (uint32_t u = 0u; u < view->v; u++) {
        const uint32_t d = view->out_deg[u];
        if (d > md) {
            md = d;
        }
    }
    return md;
}

// AUTO BFS: the CPU below the edge cut, and above it the GPU only for graphs
// whose arcs jump across the vertex range, whose search finishes in few levels,
// whose out-degrees stay low, and whose size amortises the GPU's fixed cost.
static int graph_auto_bfs_wants_gpu(const bm_cpu_graph_view *view, uint32_t source)
{
    if (view->e < GRAPH_AUTO_BFS_GPU_MIN || view->v < GRAPH_AUTO_BFS_GPU_MIN_V) {
        return 0;
    }
    if (graph_auto_arc_span(view) * 16.0 <= 1.0) {
        return 0;
    }
    const uint32_t md = graph_auto_max_deg(view);
    if (md > GRAPH_AUTO_BFS_MAX_DEG) {
        return 0;
    }
    const double levels = graph_auto_level_est(view, source);
    const double budget =
        GRAPH_AUTO_LEVELS_PER_EV * ((double)view->e / (double)view->v);
    if (levels > budget) {
        return 0;
    }
    if ((uint64_t)view->e * (uint64_t)view->v >= GRAPH_AUTO_BFS_CROSS) {
        return 1;
    }
    return (md <= GRAPH_AUTO_BFS_NARROW_DEG &&
            view->e >= GRAPH_AUTO_BFS_NARROW_ARCS)
               ? 1
               : 0;
}

static int graph_auto_bfs_gpu_ok(bm_gpu_graph *g, uint32_t source)
{
    const uint64_t cached = atomic_load_explicit(&g->auto_bfs_shape, memory_order_relaxed);
    if ((cached & (1ull << 32)) != 0ull && (uint32_t)cached == source) {
        return (int)((cached >> 33) & 1ull);
    }
    const int ok = graph_auto_bfs_wants_gpu(&g->view, source);
    atomic_store_explicit(&g->auto_bfs_shape,
                          ((ok ? 1ull : 0ull) << 33) | (1ull << 32) | (uint64_t)source,
                          memory_order_relaxed);
    return ok;
}

static uint32_t detect_hetero_cpu_threads(void)
{
    uint32_t c = 0u;
    size_t sz = sizeof c;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &c, &sz, NULL, 0) != 0 ||
        c == 0u) {
        c = 4u;
    }
    return c > 10u ? 10u : c;
}

static id<MTLBuffer> upload_private_buf(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q, const void *src,
                                        size_t bytes)
{
    const size_t len = bytes > 16u ? bytes : 16u;
    id<MTLBuffer> stg = [dev newBufferWithLength:len
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> priv =
        [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
    if (stg == nil || priv == nil) {
        return nil;
    }
    if (bytes > 0u && src != NULL) {
        memcpy(stg.contents, src, bytes);
    } else {
        memset(stg.contents, 0, len);
    }
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (cb == nil || blit == nil) {
        return nil;
    }
    [blit copyFromBuffer:stg
            sourceOffset:0
                toBuffer:priv
       destinationOffset:0
                    size:len];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return nil;
    }
    return priv;
}

static uint32_t lower_bound_u32(const uint32_t *a, uint32_t n, uint32_t key)
{
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (a[mid] < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static uint32_t lower_bound_long_row(const gpu_pr_long_row *a, uint32_t n,
                                     uint32_t key)
{
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (a[mid].row < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static uint32_t lower_bound_u64(const uint64_t *a, uint32_t n, uint64_t key)
{
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (a[mid] < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static bm_status wait_event_spin(bm_gpu_graph *g, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + GRAPH_GPU_SPIN_TIMEOUT_NS;
    while (g->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_graph *g,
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
            const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++g->signal;
    [cb encodeSignalEvent:g->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(g, sig);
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
    if (*slot <= 0.0 || cur > (*slot) * GRAPH_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = GRAPH_HETERO_RATE_WEIGHT * cur +
                (1.0 - GRAPH_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > GRAPH_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    const double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / GRAPH_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = GRAPH_HETERO_RATE_WEIGHT * cur +
                (1.0 - GRAPH_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static double hetero_pick_frac_locked(bm_gpu_graph *g, int op, uint64_t key,
                                      double default_frac)
{
    graph_hetero_state *hs = &g->hetero[op];
    if (hs->shape_key != key) {
        hs->shape_key = key;
        hs->calls = 0u;
        hs->gpu_rate = 0.0;
        hs->cpu_rate = 0.0;
        hs->gpu_launch_ns = 0.0;
        hs->gpu_frac = default_frac;
    }
    if (g->user_split_frac > 0.0f) {
        return (double)g->user_split_frac;
    }
    return hs->gpu_frac;
}

static void hetero_record_locked(bm_gpu_graph *g, int op, double total_work,
                                 double gpu_work, double cpu_work,
                                 id<MTLCommandBuffer> cb, uint64_t t_submit_ns,
                                 uint64_t cpu_dur_ns)
{
    graph_hetero_state *hs = &g->hetero[op];
    hs->calls++;
    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
    const uint64_t gpu_start_ns = host_sec_ns(gs);
    const uint64_t gpu_end_ns = host_sec_ns(ge);
    const uint64_t gpu_dur_ns =
        (gpu_end_ns > gpu_start_ns && gs > 0.0) ? (gpu_end_ns - gpu_start_ns)
                                                : 0ull;
    if (gpu_dur_ns > 0ull) {
        update_rate(&hs->gpu_rate, gpu_work, gpu_dur_ns);
        if (gpu_start_ns > t_submit_ns) {
            update_latency(&hs->gpu_launch_ns, gpu_start_ns - t_submit_ns);
        }
    }
    if (cpu_dur_ns > 0ull) {
        update_rate(&hs->cpu_rate, cpu_work, cpu_dur_ns);
    }
    if (g->user_split_frac > 0.0f || hs->gpu_rate <= 0.0 ||
        hs->cpu_rate <= 0.0) {
        return;
    }
    const double oh = hs->gpu_launch_ns;
    const double t_cpu_all = total_work / hs->cpu_rate;
    const double t_gpu_all = total_work / hs->gpu_rate;
    double f = (t_cpu_all - oh) / (t_gpu_all + t_cpu_all);
    if (f < GRAPH_HETERO_MIN_FRAC) {
        f = GRAPH_HETERO_MIN_FRAC;
    }
    if (f > GRAPH_HETERO_MAX_FRAC) {
        f = GRAPH_HETERO_MAX_FRAC;
    }
    if (fabs(f - hs->gpu_frac) >= GRAPH_HETERO_HYSTERESIS) {
        hs->gpu_frac = f;
    }
}

// ---------------------------------------------------------------------------
// Public Lifecycle & Triangle Preparation
// ---------------------------------------------------------------------------

bm_status bm_gpu_graph_create(void *device, void *queue, bm_graph_mode mode,
                              const bm_graph_desc *desc,
                              const uint32_t *row_ptr, const uint32_t *col_idx,
                              const float *weights, bm_gpu_graph **out,
                              char *message, size_t message_size)
{
    if (out == NULL || mode < BM_GRAPH_AUTO || mode > BM_GRAPH_HETERO) {
        set_msg(message, message_size,
                "invalid argument to bm_gpu_graph_create");
        return BM_ERR_ARG;
    }
    bm_status st = bm_graph_structure_check(desc, row_ptr, col_idx, weights);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid CSR graph descriptor or data");
        return st;
    }
    *out = NULL;

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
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
        }
        if (q == nil) {
            set_msg(message, message_size, "failed to create Metal queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size,
                    "Metal queue does not belong to device");
            return BM_ERR_ARG;
        }

        graph_gpu_cache *cache =
            get_graph_gpu_cache(dev, message, message_size);
        if (cache == NULL) {
            return BM_ERR_METAL;
        }

        bm_cpu_graph *cpu = NULL;
        st = bm_cpu_graph_create(desc, row_ptr, col_idx, weights, 0u, &cpu);
        if (st != BM_OK) {
            set_msg(message, message_size, "failed to create paired CPU graph");
            return st;
        }

        bm_gpu_graph *g = calloc(1u, sizeof *g);
        if (g == NULL) {
            bm_cpu_graph_free(cpu);
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&g->lock, NULL);
        pthread_mutex_init(&g->tc_lock, NULL);
        g->mode = mode;
        g->desc = *desc;
        g->cpu = cpu;
        bm_cpu_graph_get_view(cpu, &g->view);
        g->dev = dev;
        g->queue = q;
        g->cache = cache;
        g->event = [dev newSharedEvent];
        g->cpu_event = [dev newSharedEvent];
        g->dummy_buf = [dev newBufferWithLength:64u
                                        options:MTLResourceStorageModePrivate];
        g->sync_scratch = [[BmGraphScratch alloc] init];
        g->encode_pool = [[BmGraphScratchPool alloc] init];
        g->hetero_cpu_threads = detect_hetero_cpu_threads();

        if (g->event == nil || g->cpu_event == nil || g->dummy_buf == nil ||
            g->sync_scratch == nil || g->encode_pool == nil) {
            bm_gpu_graph_free(g);
            set_msg(message, message_size,
                    "failed to allocate Metal graph state");
            return BM_ERR_METAL;
        }

        const uint32_t v = g->view.v;
        const uint32_t e = g->view.e;

        g->row_ptr_buf = upload_private_buf(dev, q, g->view.row_ptr,
                                            ((size_t)v + 1u) * sizeof(uint32_t));
        g->col_idx_buf = upload_private_buf(
            dev, q, e > 0u ? g->view.col_idx : NULL, (size_t)e * sizeof(uint32_t));
        g->out_deg_buf =
            upload_private_buf(dev, q, g->view.out_deg, (size_t)v * sizeof(uint32_t));
        g->inv_od_buf = upload_private_buf(dev, q, g->view.inv_out_deg_f32,
                                           (size_t)v * sizeof(float));
        if (g->view.has_weights) {
            g->weights_buf = upload_private_buf(
                dev, q, e > 0u ? g->view.weights : NULL, (size_t)e * sizeof(float));
        } else {
            g->weights_buf = g->dummy_buf;
        }
        if ((desc->flags & BM_GRAPH_DIRECTED) != 0u) {
            g->in_rp_buf = upload_private_buf(
                dev, q, g->view.in_row_ptr, ((size_t)v + 1u) * sizeof(uint32_t));
            g->in_ci_buf = upload_private_buf(
                dev, q, e > 0u ? g->view.in_col_idx : NULL,
                (size_t)e * sizeof(uint32_t));
        } else {
            g->in_rp_buf = g->row_ptr_buf;
            g->in_ci_buf = g->col_idx_buf;
        }

        // Build degree-adaptive incoming CSR buckets (strictly ascending by row)
        uint32_t n_short = 0u, n_med = 0u, n_long = 0u, n_chunks = 0u;
        const uint32_t *irp = g->view.in_row_ptr;
        for (uint32_t r = 0u; r < v; r++) {
            uint32_t deg = irp[r + 1u] - irp[r];
            if (deg <= GRAPH_PR_SHORT_MAX) {
                n_short++;
            } else if (deg <= GRAPH_PR_MED_MAX) {
                n_med++;
            } else {
                n_long++;
                n_chunks +=
                    (deg + GRAPH_PR_LONG_CHUNK - 1u) / GRAPH_PR_LONG_CHUNK;
            }
        }
        g->pr_n_short = n_short;
        g->pr_n_med = n_med;
        g->pr_n_long = n_long;
        g->pr_n_chunks = n_chunks;
        g->pr_direct_all_short = (n_med == 0u && n_long == 0u) ? 1 : 0;

        if (!g->pr_direct_all_short) {
            if (n_short > 0u) {
                g->pr_short_host = malloc((size_t)n_short * sizeof(uint32_t));
            }
            if (n_med > 0u) {
                g->pr_med_host = malloc((size_t)n_med * sizeof(uint32_t));
            }
            gpu_pr_long_chunk *ch_host = NULL;
            if (n_long > 0u) {
                g->pr_long_host =
                    malloc((size_t)n_long * sizeof(gpu_pr_long_row));
                ch_host = malloc((size_t)n_chunks * sizeof(gpu_pr_long_chunk));
            }
            if ((n_short > 0u && !g->pr_short_host) ||
                (n_med > 0u && !g->pr_med_host) ||
                (n_long > 0u && (!g->pr_long_host || !ch_host))) {
                free(ch_host);
                bm_gpu_graph_free(g);
                set_msg(message, message_size, "out of memory bucketing CSR");
                return BM_ERR_MEMORY;
            }
            uint32_t is = 0u, im = 0u, il = 0u, ic = 0u;
            for (uint32_t r = 0u; r < v; r++) {
                uint32_t ks = irp[r], ke = irp[r + 1u];
                uint32_t deg = ke - ks;
                if (deg <= GRAPH_PR_SHORT_MAX) {
                    g->pr_short_host[is++] = r;
                } else if (deg <= GRAPH_PR_MED_MAX) {
                    g->pr_med_host[im++] = r;
                } else {
                    uint32_t c0 = ic;
                    for (uint32_t p = ks; p < ke; p += GRAPH_PR_LONG_CHUNK) {
                        uint32_t pe = p + GRAPH_PR_LONG_CHUNK;
                        if (pe > ke) {
                            pe = ke;
                        }
                        ch_host[ic].nz_start = p;
                        ch_host[ic].nz_end = pe;
                        ic++;
                    }
                    g->pr_long_host[il].row = r;
                    g->pr_long_host[il].c_start = c0;
                    g->pr_long_host[il].c_count = ic - c0;
                    il++;
                }
            }
            g->pr_short_buf =
                (n_short > 0u)
                    ? upload_private_buf(dev, q, g->pr_short_host,
                                         (size_t)n_short * sizeof(uint32_t))
                    : g->dummy_buf;
            g->pr_med_buf =
                (n_med > 0u)
                    ? upload_private_buf(dev, q, g->pr_med_host,
                                         (size_t)n_med * sizeof(uint32_t))
                    : g->dummy_buf;
            g->pr_long_rows_buf =
                (n_long > 0u)
                    ? upload_private_buf(dev, q, g->pr_long_host,
                                         (size_t)n_long * sizeof(gpu_pr_long_row))
                    : g->dummy_buf;
            g->pr_long_chunks_buf =
                (n_chunks > 0u)
                    ? upload_private_buf(
                          dev, q, ch_host,
                          (size_t)n_chunks * sizeof(gpu_pr_long_chunk))
                    : g->dummy_buf;
            free(ch_host);
        } else {
            g->pr_short_buf = g->dummy_buf;
            g->pr_med_buf = g->dummy_buf;
            g->pr_long_rows_buf = g->dummy_buf;
            g->pr_long_chunks_buf = g->dummy_buf;
        }

        if (g->row_ptr_buf == nil || g->col_idx_buf == nil ||
            g->out_deg_buf == nil || g->inv_od_buf == nil ||
            g->weights_buf == nil || g->in_rp_buf == nil ||
            g->in_ci_buf == nil || g->pr_short_buf == nil ||
            g->pr_med_buf == nil || g->pr_long_rows_buf == nil ||
            g->pr_long_chunks_buf == nil) {
            bm_gpu_graph_free(g);
            set_msg(message, message_size, "failed to upload Metal graph CSR");
            return BM_ERR_METAL;
        }

        *out = g;
        return BM_OK;
    }
}

void bm_gpu_graph_free(bm_gpu_graph *g)
{
    if (g == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&g->lock);
        pthread_mutex_destroy(&g->tc_lock);
        bm_cpu_graph_free(g->cpu);
        free(g->pr_short_host);
        free(g->pr_med_host);
        free(g->pr_long_host);
        free(g->tc_short_host);
        free(g->tc_long_host);
        g->row_ptr_buf = nil;
        g->col_idx_buf = nil;
        g->weights_buf = nil;
        g->in_rp_buf = nil;
        g->in_ci_buf = nil;
        g->out_deg_buf = nil;
        g->inv_od_buf = nil;
        g->pr_short_buf = nil;
        g->pr_med_buf = nil;
        g->pr_long_chunks_buf = nil;
        g->pr_long_rows_buf = nil;
        g->tc_dag_rp_buf = nil;
        g->tc_dag_ci_buf = nil;
        g->tc_dag_src_buf = nil;
        g->tc_short_buf = nil;
        g->tc_long_buf = nil;
        g->sync_scratch = nil;
        g->encode_pool = nil;
        g->dummy_buf = nil;
        g->event = nil;
        g->cpu_event = nil;
        g->queue = nil;
        g->dev = nil;
        free(g);
    }
}

bm_status bm_gpu_graph_set_split(bm_gpu_graph *g, float gpu_frac)
{
    if (g == NULL || isnan(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&g->lock);
    g->user_split_frac = gpu_frac > 0.0f ? gpu_frac : 0.0f;
    if (gpu_frac > 0.0f) {
        for (int i = 0; i < GRAPH_OP_COUNT; i++) {
            g->hetero[i].gpu_frac = (double)gpu_frac;
        }
    }
    pthread_mutex_unlock(&g->lock);
    return BM_OK;
}

bm_status bm_gpu_graph_prepare_triangles(bm_gpu_graph *g)
{
    if (g == NULL) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&g->tc_lock);
    if (g->tc_ready) {
        pthread_mutex_unlock(&g->tc_lock);
        return BM_OK;
    }
    @autoreleasepool {
        bm_cpu_graph_dag_view dv;
        bm_status st = bm_cpu_graph_get_dag_view(g->cpu, &dv);
        if (st != BM_OK) {
            pthread_mutex_unlock(&g->tc_lock);
            return st;
        }
        g->tc_dag_m = dv.m;
        uint32_t n_short = 0u, n_long = 0u;
        for (uint32_t p = 0u; p < dv.m; p++) {
            uint32_t a = dv.dag_src[p];
            uint32_t la = dv.dag_rp[a + 1u] - (p + 1u);
            uint32_t b = dv.dag_ci[p];
            uint32_t lb = dv.dag_rp[b + 1u] - dv.dag_rp[b];
            uint32_t mn = la < lb ? la : lb;
            if (mn == 0u) {
                continue;
            }
            if (mn <= GRAPH_TC_SHORT_MAX) {
                n_short++;
            } else {
                n_long++;
            }
        }
        uint32_t *sh =
            n_short > 0u ? malloc((size_t)n_short * sizeof(uint32_t)) : NULL;
        uint32_t *lg =
            n_long > 0u ? malloc((size_t)n_long * sizeof(uint32_t)) : NULL;
        if ((n_short > 0u && !sh) || (n_long > 0u && !lg)) {
            free(sh);
            free(lg);
            pthread_mutex_unlock(&g->tc_lock);
            return BM_ERR_MEMORY;
        }
        uint32_t is = 0u, il = 0u;
        for (uint32_t p = 0u; p < dv.m; p++) {
            uint32_t a = dv.dag_src[p];
            uint32_t la = dv.dag_rp[a + 1u] - (p + 1u);
            uint32_t b = dv.dag_ci[p];
            uint32_t lb = dv.dag_rp[b + 1u] - dv.dag_rp[b];
            uint32_t mn = la < lb ? la : lb;
            if (mn == 0u) {
                continue;
            }
            if (mn <= GRAPH_TC_SHORT_MAX) {
                sh[is++] = p;
            } else {
                lg[il++] = p;
            }
        }

        id<MTLBuffer> rp_b = upload_private_buf(
            g->dev, g->queue, dv.dag_rp, ((size_t)dv.v + 1u) * sizeof(uint32_t));
        id<MTLBuffer> ci_b = upload_private_buf(
            g->dev, g->queue, dv.m > 0u ? dv.dag_ci : NULL,
            (size_t)dv.m * sizeof(uint32_t));
        id<MTLBuffer> src_b = upload_private_buf(
            g->dev, g->queue, dv.m > 0u ? dv.dag_src : NULL,
            (size_t)dv.m * sizeof(uint32_t));
        id<MTLBuffer> sh_b =
            n_short > 0u
                ? upload_private_buf(g->dev, g->queue, sh,
                                     (size_t)n_short * sizeof(uint32_t))
                : g->dummy_buf;
        id<MTLBuffer> lg_b =
            n_long > 0u
                ? upload_private_buf(g->dev, g->queue, lg,
                                     (size_t)n_long * sizeof(uint32_t))
                : g->dummy_buf;
        if (rp_b == nil || ci_b == nil || src_b == nil || sh_b == nil ||
            lg_b == nil) {
            free(sh);
            free(lg);
            pthread_mutex_unlock(&g->tc_lock);
            return BM_ERR_METAL;
        }
        g->tc_n_short = n_short;
        g->tc_n_long = n_long;
        g->tc_short_host = sh;
        g->tc_long_host = lg;
        g->tc_dag_rp_buf = rp_b;
        g->tc_dag_ci_buf = ci_b;
        g->tc_dag_src_buf = src_b;
        g->tc_short_buf = sh_b;
        g->tc_long_buf = lg_b;
        g->tc_ready = 1;
        pthread_mutex_unlock(&g->tc_lock);
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Internal Single-CB Metal Encoders
// ---------------------------------------------------------------------------

static bm_status encode_bfs_batch(bm_gpu_graph *g, id<MTLCommandBuffer> cb,
                                  BmGraphScratch *sc, uint32_t source,
                                  id<MTLBuffer> dist_b, size_t dist_off,
                                  id<MTLBuffer> par_b, size_t par_off,
                                  uint32_t alpha, uint32_t beta,
                                  uint32_t steps, int do_init,
                                  uint32_t base_slot)
{
    const graph_gpu_cache *ca = g->cache;
    const uint32_t v = g->view.v;
    const uint32_t nw = (v + 31u) >> 5;
    const size_t list_bytes = (size_t)v * sizeof(uint32_t);
    const size_t bits_bytes = (size_t)nw * sizeof(uint32_t);

    if (!ensure_g_priv(sc, g->dev, GSC_PRIV_0, list_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_1, list_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_2, bits_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_3, bits_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_4, bits_bytes) ||
        !ensure_g_state(sc, g->dev, sizeof(gpu_bfs_state))) {
        return BM_ERR_MEMORY;
    }

    id<MTLBuffer> fl[2] = {sc->_priv[GSC_PRIV_0], sc->_priv[GSC_PRIV_1]};
    id<MTLBuffer> vis = sc->_priv[GSC_PRIV_2];
    id<MTLBuffer> fb[2] = {sc->_priv[GSC_PRIV_3], sc->_priv[GSC_PRIV_4]};
    id<MTLBuffer> par_bind = (par_b != nil) ? par_b : g->dummy_buf;
    size_t par_bind_off = (par_b != nil) ? par_off : 0u;

    gpu_bfs_p pr = {
        .v = v,
        .e = g->view.e,
        .nw = nw,
        .source = source,
        .has_parent = (par_b != nil) ? 1u : 0u,
        .alpha = alpha,
        .beta = beta,
        .slot = base_slot,
        .v_start = 0u,
        .v_end = v,
        .next_depth = 0,
        .pad0 = 0u,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    if (do_init) {
        const uint32_t n_init = (v > nw) ? v : nw;
        const uint32_t tg_i = clamp_tg(ca->bfs_init, n_init < 256u ? n_init : 256u);
        [enc setComputePipelineState:ca->bfs_init];
        [enc setBuffer:dist_b offset:dist_off atIndex:0];
        [enc setBuffer:par_bind offset:par_bind_off atIndex:1];
        [enc setBuffer:vis offset:0 atIndex:2];
        [enc setBuffer:fb[0] offset:0 atIndex:3];
        [enc setBuffer:fb[1] offset:0 atIndex:4];
        [enc setBuffer:fl[0] offset:0 atIndex:5];
        [enc setBuffer:g->out_deg_buf offset:0 atIndex:6];
        [enc setBuffer:sc->_state offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof pr atIndex:8];
        [enc dispatchThreads:MTLSizeMake(n_init, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_i, 1, 1)];
    }

    const uint32_t tg_push = align_tg_simd(ca->bfs_push, 256u);
    const uint32_t tg_pull = align_tg_simd(ca->bfs_pull, 256u);
    const uint32_t tg_conv = clamp_tg(ca->bfs_clear_bits, 256u);

    for (uint32_t s = 0u; s < steps; s++) {
        uint32_t cur = (base_slot + s) & 1u;
        uint32_t nxt = cur ^ 1u;

        // 1. Optional clear & list->bits conversion (no-op if indirect == 0)
        [enc setComputePipelineState:ca->bfs_clear_bits];
        [enc setBuffer:fb[cur] offset:0 atIndex:0];
        [enc setBytes:&pr length:sizeof pr atIndex:1];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                               indirectBufferOffset:64
                              threadsPerThreadgroup:MTLSizeMake(tg_conv, 1, 1)];

        [enc setComputePipelineState:ca->bfs_list_to_bits];
        [enc setBuffer:fl[cur] offset:0 atIndex:0];
        [enc setBuffer:fb[cur] offset:0 atIndex:1];
        [enc setBuffer:sc->_state offset:0 atIndex:2];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                               indirectBufferOffset:32
                              threadsPerThreadgroup:MTLSizeMake(tg_conv, 1, 1)];

        // 2. Optional bits->list conversion + cursor reset (no-op if indirect == 0)
        [enc setComputePipelineState:ca->bfs_bits_to_list];
        [enc setBuffer:fb[cur] offset:0 atIndex:0];
        [enc setBuffer:fl[cur] offset:0 atIndex:1];
        [enc setBuffer:sc->_state offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof pr atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                               indirectBufferOffset:48
                              threadsPerThreadgroup:MTLSizeMake(tg_conv, 1, 1)];

        [enc setComputePipelineState:ca->bfs_reset_next];
        [enc setBuffer:sc->_state offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        // 3. Push (indirect offset 0)
        [enc setComputePipelineState:ca->bfs_push];
        [enc setBuffer:g->row_ptr_buf offset:0 atIndex:0];
        [enc setBuffer:g->col_idx_buf offset:0 atIndex:1];
        [enc setBuffer:g->out_deg_buf offset:0 atIndex:2];
        [enc setBuffer:dist_b offset:dist_off atIndex:3];
        [enc setBuffer:par_bind offset:par_bind_off atIndex:4];
        [enc setBuffer:vis offset:0 atIndex:5];
        [enc setBuffer:fl[cur] offset:0 atIndex:6];
        [enc setBuffer:fl[nxt] offset:0 atIndex:7];
        [enc setBuffer:sc->_state offset:0 atIndex:8];
        [enc setBytes:&pr length:sizeof pr atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(tg_push, 1, 1)];

        // 4. Pull (indirect offset 16)
        [enc setComputePipelineState:ca->bfs_pull];
        [enc setBuffer:g->in_rp_buf offset:0 atIndex:0];
        [enc setBuffer:g->in_ci_buf offset:0 atIndex:1];
        [enc setBuffer:g->out_deg_buf offset:0 atIndex:2];
        [enc setBuffer:dist_b offset:dist_off atIndex:3];
        [enc setBuffer:par_bind offset:par_bind_off atIndex:4];
        [enc setBuffer:vis offset:0 atIndex:5];
        [enc setBuffer:fb[cur] offset:0 atIndex:6];
        [enc setBuffer:fb[nxt] offset:0 atIndex:7];
        [enc setBuffer:sc->_state offset:0 atIndex:8];
        [enc setBytes:&pr length:sizeof pr atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                               indirectBufferOffset:16
                              threadsPerThreadgroup:MTLSizeMake(tg_pull, 1, 1)];

        // 5. Finalize level & compute next indirect counts
        [enc setComputePipelineState:ca->bfs_step_finalize];
        [enc setBuffer:sc->_state offset:0 atIndex:0];
        [enc setBytes:&pr length:sizeof pr atIndex:1];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sssp_batch(bm_gpu_graph *g, id<MTLCommandBuffer> cb,
                                   BmGraphScratch *sc, uint32_t source,
                                   id<MTLBuffer> dist_b, size_t dist_off,
                                   uint32_t max_iters, uint32_t steps,
                                   int do_init, uint32_t base_slot)
{
    const graph_gpu_cache *ca = g->cache;
    const uint32_t v = g->view.v;
    const uint32_t nw = (v + 31u) >> 5;
    const size_t list_bytes = (size_t)v * sizeof(uint32_t);
    const size_t bits_bytes = (size_t)nw * sizeof(uint32_t);

    if (!ensure_g_priv(sc, g->dev, GSC_PRIV_0, list_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_1, list_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_2, bits_bytes) ||
        !ensure_g_state(sc, g->dev, sizeof(gpu_sssp_state))) {
        return BM_ERR_MEMORY;
    }

    id<MTLBuffer> fl[2] = {sc->_priv[GSC_PRIV_0], sc->_priv[GSC_PRIV_1]};
    id<MTLBuffer> in_next = sc->_priv[GSC_PRIV_2];

    gpu_sssp_p pr = {
        .v = v,
        .e = g->view.e,
        .nw = nw,
        .source = source,
        .has_weights = (uint32_t)g->view.has_weights,
        .max_iters = max_iters,
        .slot = base_slot,
        .pad0 = 0u,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    if (do_init) {
        const uint32_t n_init = (v > nw) ? v : nw;
        const uint32_t tg_i =
            clamp_tg(ca->sssp_init, n_init < 256u ? n_init : 256u);
        [enc setComputePipelineState:ca->sssp_init];
        [enc setBuffer:dist_b offset:dist_off atIndex:0];
        [enc setBuffer:in_next offset:0 atIndex:1];
        [enc setBuffer:fl[0] offset:0 atIndex:2];
        [enc setBuffer:g->out_deg_buf offset:0 atIndex:3];
        [enc setBuffer:sc->_state offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof pr atIndex:5];
        [enc dispatchThreads:MTLSizeMake(n_init, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_i, 1, 1)];
    }

    const uint32_t tg_rel = align_tg_simd(ca->sssp_relax, 256u);
    const uint32_t tg_clr = clamp_tg(ca->sssp_clear_in_next, 256u);

    for (uint32_t s = 0u; s < steps; s++) {
        uint32_t cur = (base_slot + s) & 1u;
        uint32_t nxt = cur ^ 1u;

        // 1. Frontier relaxation (indirect offset 0)
        [enc setComputePipelineState:ca->sssp_relax];
        [enc setBuffer:g->row_ptr_buf offset:0 atIndex:0];
        [enc setBuffer:g->col_idx_buf offset:0 atIndex:1];
        [enc setBuffer:g->weights_buf offset:0 atIndex:2];
        [enc setBuffer:dist_b offset:dist_off atIndex:3];
        [enc setBuffer:in_next offset:0 atIndex:4];
        [enc setBuffer:fl[cur] offset:0 atIndex:5];
        [enc setBuffer:fl[nxt] offset:0 atIndex:6];
        [enc setBuffer:sc->_state offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof pr atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(tg_rel, 1, 1)];

        // 2. Finalize wave & set clear/next indirect counts
        [enc setComputePipelineState:ca->sssp_step_finalize];
        [enc setBuffer:sc->_state offset:0 atIndex:0];
        [enc setBytes:&pr length:sizeof pr atIndex:1];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        // 3. Clear only touched in_next bitset words (indirect offset 16)
        [enc setComputePipelineState:ca->sssp_clear_in_next];
        [enc setBuffer:fl[nxt] offset:0 atIndex:0];
        [enc setBuffer:in_next offset:0 atIndex:1];
        [enc setBuffer:sc->_state offset:0 atIndex:2];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                               indirectBufferOffset:16
                              threadsPerThreadgroup:MTLSizeMake(tg_clr, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_pr_pull_step(bm_gpu_graph *g,
                                     id<MTLComputeCommandEncoder> enc,
                                     id<MTLBuffer> r_cur, id<MTLBuffer> c_cur,
                                     id<MTLBuffer> r_next, id<MTLBuffer> c_next,
                                     id<MTLBuffer> p_l1, id<MTLBuffer> p_dang,
                                     id<MTLBuffer> chunk_out,
                                     id<MTLBuffer> state_buf,
                                     const gpu_pr_p *pr)
{
    const graph_gpu_cache *ca = g->cache;
    const uint32_t tg_s = align_tg_simd(ca->pr_pull_short, 256u);
    const uint32_t tg_m = align_tg_simd(ca->pr_pull_med, 256u);
    const uint32_t tg_lc = align_tg_simd(ca->pr_pull_long_chunk, 256u);
    const uint32_t tg_lr = align_tg_simd(ca->pr_pull_long_reduce, 256u);
    const uint32_t tg_f = align_tg_simd(ca->pr_step_finalize, 256u);

    if (pr->n_short > 0u) {
        const uint32_t ntg_s = (pr->n_short + tg_s - 1u) / tg_s;
        [enc setComputePipelineState:ca->pr_pull_short];
        [enc setBuffer:g->in_rp_buf offset:0 atIndex:0];
        [enc setBuffer:g->in_ci_buf offset:0 atIndex:1];
        [enc setBuffer:g->pr_short_buf offset:0 atIndex:2];
        [enc setBuffer:g->inv_od_buf offset:0 atIndex:3];
        [enc setBuffer:r_cur offset:0 atIndex:4];
        [enc setBuffer:c_cur offset:0 atIndex:5];
        [enc setBuffer:r_next offset:0 atIndex:6];
        [enc setBuffer:c_next offset:0 atIndex:7];
        [enc setBuffer:p_l1 offset:0 atIndex:8];
        [enc setBuffer:p_dang offset:0 atIndex:9];
        [enc setBuffer:state_buf offset:0 atIndex:10];
        [enc setBytes:pr length:sizeof *pr atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(ntg_s, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_s, 1, 1)];
    }

    if (pr->n_med > 0u) {
        const uint32_t rows_per_tg = tg_m >> 3;
        const uint32_t ntg_m = (pr->n_med + rows_per_tg - 1u) / rows_per_tg;
        [enc setComputePipelineState:ca->pr_pull_med];
        [enc setBuffer:g->in_rp_buf offset:0 atIndex:0];
        [enc setBuffer:g->in_ci_buf offset:0 atIndex:1];
        [enc setBuffer:g->pr_med_buf offset:0 atIndex:2];
        [enc setBuffer:g->inv_od_buf offset:0 atIndex:3];
        [enc setBuffer:r_cur offset:0 atIndex:4];
        [enc setBuffer:c_cur offset:0 atIndex:5];
        [enc setBuffer:r_next offset:0 atIndex:6];
        [enc setBuffer:c_next offset:0 atIndex:7];
        [enc setBuffer:p_l1 offset:0 atIndex:8];
        [enc setBuffer:p_dang offset:0 atIndex:9];
        [enc setBuffer:state_buf offset:0 atIndex:10];
        [enc setBytes:pr length:sizeof *pr atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(ntg_m, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_m, 1, 1)];
    }

    if (pr->n_long > 0u) {
        [enc setComputePipelineState:ca->pr_pull_long_chunk];
        [enc setBuffer:g->in_ci_buf offset:0 atIndex:0];
        [enc setBuffer:c_cur offset:0 atIndex:1];
        [enc setBuffer:g->pr_long_chunks_buf offset:0 atIndex:2];
        [enc setBuffer:chunk_out offset:0 atIndex:3];
        [enc setBuffer:state_buf offset:0 atIndex:4];
        [enc setBytes:pr length:sizeof *pr atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(pr->n_chunks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_lc, 1, 1)];

        [enc setComputePipelineState:ca->pr_pull_long_reduce];
        [enc setBuffer:g->pr_long_rows_buf offset:0 atIndex:0];
        [enc setBuffer:chunk_out offset:0 atIndex:1];
        [enc setBuffer:g->inv_od_buf offset:0 atIndex:2];
        [enc setBuffer:r_cur offset:0 atIndex:3];
        [enc setBuffer:r_next offset:0 atIndex:4];
        [enc setBuffer:c_next offset:0 atIndex:5];
        [enc setBuffer:p_l1 offset:0 atIndex:6];
        [enc setBuffer:p_dang offset:0 atIndex:7];
        [enc setBuffer:state_buf offset:0 atIndex:8];
        [enc setBytes:pr length:sizeof *pr atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(pr->n_long, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_lr, 1, 1)];
    }

    [enc setComputePipelineState:ca->pr_step_finalize];
    [enc setBuffer:p_l1 offset:0 atIndex:0];
    [enc setBuffer:p_dang offset:0 atIndex:1];
    [enc setBuffer:state_buf offset:0 atIndex:2];
    [enc setBytes:pr length:sizeof *pr atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_f, 1, 1)];
    return BM_OK;
}

static bm_status encode_pagerank_batch(
    bm_gpu_graph *g, id<MTLCommandBuffer> cb, BmGraphScratch *sc,
    id<MTLBuffer> ranks_b, size_t ranks_off, double damping, double tol,
    uint32_t max_iters, int fixed_iters, uint32_t steps, int do_init,
    int do_copy_out, uint32_t base_slot)
{
    const graph_gpu_cache *ca = g->cache;
    const uint32_t v = g->view.v;
    const uint32_t tg_s = align_tg_simd(ca->pr_pull_short, 256u);
    const uint32_t tg_m = align_tg_simd(ca->pr_pull_med, 256u);
    const uint32_t ntg_s =
        g->pr_n_short > 0u ? ((g->pr_n_short + tg_s - 1u) / tg_s) : 0u;
    const uint32_t rows_m = tg_m >> 3;
    const uint32_t ntg_m =
        g->pr_n_med > 0u ? ((g->pr_n_med + rows_m - 1u) / rows_m) : 0u;
    const uint32_t total_parts = ntg_s + ntg_m + g->pr_n_long;

    const size_t vec_bytes = (size_t)v * sizeof(float);
    const size_t part_bytes =
        (size_t)(total_parts > 0u ? total_parts : 1u) * 2u * sizeof(float);
    const size_t chunk_bytes =
        (size_t)(g->pr_n_chunks > 0u ? g->pr_n_chunks : 1u) * 2u * sizeof(float);

    if (!ensure_g_priv(sc, g->dev, GSC_PRIV_0, vec_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_1, vec_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_2, vec_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_3, vec_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_4, part_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_5, part_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_6, chunk_bytes) ||
        !ensure_g_state(sc, g->dev, sizeof(gpu_pr_state))) {
        return BM_ERR_MEMORY;
    }

    id<MTLBuffer> rbuf[2] = {sc->_priv[GSC_PRIV_0], sc->_priv[GSC_PRIV_1]};
    id<MTLBuffer> cbuf[2] = {sc->_priv[GSC_PRIV_2], sc->_priv[GSC_PRIV_3]};
    id<MTLBuffer> p_l1 = sc->_priv[GSC_PRIV_4];
    id<MTLBuffer> p_dang = sc->_priv[GSC_PRIV_5];
    id<MTLBuffer> ch_out = sc->_priv[GSC_PRIV_6];

    gpu_pr_p pr = {
        .v = v,
        .n_short = g->pr_n_short,
        .n_med = g->pr_n_med,
        .n_long = g->pr_n_long,
        .n_chunks = g->pr_n_chunks,
        .total_parts = total_parts,
        .med_part_off = ntg_s,
        .long_part_off = ntg_s + ntg_m,
        .max_iters = max_iters,
        .fixed_iters = (uint32_t)fixed_iters,
        .direct_all_short = (uint32_t)g->pr_direct_all_short,
        .iter_slot = 0u,
        .damping = (float)damping,
        .tol = (float)tol,
        .inv_v = (float)(1.0 / (double)v),
        .base_override = 0.0f,
        .n_dangling = g->view.n_dangling,
        .pad0 = 0u,
        .pad1 = 0u,
        .pad2 = 0u,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    if (do_init) {
        const uint32_t tg_i = clamp_tg(ca->pr_init, v < 256u ? v : 256u);
        [enc setComputePipelineState:ca->pr_init];
        [enc setBuffer:g->inv_od_buf offset:0 atIndex:0];
        [enc setBuffer:rbuf[0] offset:0 atIndex:1];
        [enc setBuffer:cbuf[0] offset:0 atIndex:2];
        [enc setBuffer:sc->_state offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreads:MTLSizeMake(v, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_i, 1, 1)];
    }

    for (uint32_t s = 0u; s < steps; s++) {
        uint32_t cur = (base_slot + s) & 1u;
        uint32_t nxt = cur ^ 1u;
        pr.iter_slot = nxt;
        encode_pr_pull_step(g, enc, rbuf[cur], cbuf[cur], rbuf[nxt], cbuf[nxt],
                            p_l1, p_dang, ch_out, sc->_state, &pr);
    }

    if (do_copy_out && ranks_b != nil) {
        const uint32_t tg_c = clamp_tg(ca->pr_copy_out, v < 256u ? v : 256u);
        [enc setComputePipelineState:ca->pr_copy_out];
        [enc setBuffer:rbuf[0] offset:0 atIndex:0];
        [enc setBuffer:rbuf[1] offset:0 atIndex:1];
        [enc setBuffer:ranks_b offset:ranks_off atIndex:2];
        [enc setBuffer:sc->_state offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreads:MTLSizeMake(v, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_c, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_cc_batch(bm_gpu_graph *g, id<MTLCommandBuffer> cb,
                                 BmGraphScratch *sc, id<MTLBuffer> comp_b,
                                 size_t comp_off, uint32_t steps, int do_init,
                                 int do_count_roots)
{
    const graph_gpu_cache *ca = g->cache;
    const uint32_t v = g->view.v;
    if (!ensure_g_state(sc, g->dev, sizeof(gpu_cc_state))) {
        return BM_ERR_MEMORY;
    }

    gpu_cc_p pr = {
        .v = v,
        .e = g->view.e,
        .is_dir = ((g->desc.flags & BM_GRAPH_DIRECTED) != 0u) ? 1u : 0u,
        .sample_k = 0u,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    const uint32_t tg_v = align_tg_simd(ca->cc_hook_full, 256u);
    const uint32_t tg_c = clamp_tg(ca->cc_compress_jump, 256u);

    if (do_init) {
        const uint32_t tg_i = clamp_tg(ca->cc_init, v < 256u ? v : 256u);
        [enc setComputePipelineState:ca->cc_init];
        [enc setBuffer:comp_b offset:comp_off atIndex:0];
        [enc setBuffer:sc->_state offset:0 atIndex:1];
        [enc setBytes:&pr length:sizeof pr atIndex:2];
        [enc dispatchThreads:MTLSizeMake(v, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_i, 1, 1)];

        if (g->view.e > 0u) {
            // 3 Afforest neighbor sampling passes + 16-hop pointer-doubling
            // compress (collapses 3D grids & scale-free giant components).
            for (uint32_t k = 0u; k < 3u; k++) {
                pr.sample_k = k;
                [enc setComputePipelineState:ca->cc_sample_hook];
                [enc setBuffer:g->row_ptr_buf offset:0 atIndex:0];
                [enc setBuffer:g->col_idx_buf offset:0 atIndex:1];
                [enc setBuffer:comp_b offset:comp_off atIndex:2];
                [enc setBuffer:sc->_state offset:0 atIndex:3];
                [enc setBytes:&pr length:sizeof pr atIndex:4];
                [enc dispatchThreads:MTLSizeMake(v, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_c, 1, 1)];

                for (uint32_t j = 0u; j < 2u; j++) {
                    [enc setComputePipelineState:ca->cc_compress_jump];
                    [enc setBuffer:comp_b offset:comp_off atIndex:0];
                    [enc setBuffer:sc->_state offset:0 atIndex:1];
                    [enc setBytes:&pr length:sizeof pr atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(v, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg_c, 1, 1)];
                }
            }
            const uint32_t tg_g = clamp_tg(ca->cc_sample_giant, 256u);
            [enc setComputePipelineState:ca->cc_sample_giant];
            [enc setBuffer:comp_b offset:comp_off atIndex:0];
            [enc setBuffer:sc->_state offset:0 atIndex:1];
            [enc setBytes:&pr length:sizeof pr atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_g, 1, 1)];
        }
    }

    if (g->view.e > 0u) {
        for (uint32_t s = 0u; s < steps; s++) {
            [enc setComputePipelineState:ca->cc_hook_full];
            [enc setBuffer:g->row_ptr_buf offset:0 atIndex:0];
            [enc setBuffer:g->col_idx_buf offset:0 atIndex:1];
            [enc setBuffer:comp_b offset:comp_off atIndex:2];
            [enc setBuffer:sc->_state offset:0 atIndex:3];
            [enc setBytes:&pr length:sizeof pr atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(tg_v, 1, 1)];

            for (uint32_t j = 0u; j < 2u; j++) {
                [enc setComputePipelineState:ca->cc_prep_compress];
                [enc setBuffer:sc->_state offset:0 atIndex:0];
                [enc setBytes:&pr length:sizeof pr atIndex:1];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                [enc setComputePipelineState:ca->cc_compress_jump];
                [enc setBuffer:comp_b offset:comp_off atIndex:0];
                [enc setBuffer:sc->_state offset:0 atIndex:1];
                [enc setBytes:&pr length:sizeof pr atIndex:2];
                [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                                       indirectBufferOffset:16
                                      threadsPerThreadgroup:MTLSizeMake(tg_c, 1, 1)];
            }

            [enc setComputePipelineState:ca->cc_prep_next_hook];
            [enc setBuffer:sc->_state offset:0 atIndex:0];
            [enc setBytes:&pr length:sizeof pr atIndex:1];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    }

    if (do_count_roots) {
        const uint32_t tg_r = align_tg_simd(ca->cc_count_roots, 256u);
        [enc setComputePipelineState:ca->cc_count_roots];
        [enc setBuffer:comp_b offset:comp_off atIndex:0];
        [enc setBuffer:sc->_state offset:0 atIndex:1];
        [enc setBytes:&pr length:sizeof pr atIndex:2];
        [enc dispatchThreads:MTLSizeMake(v, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_r, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_triangles_prefix(bm_gpu_graph *g,
                                         id<MTLCommandBuffer> cb,
                                         BmGraphScratch *sc, uint32_t n_short,
                                         uint32_t n_long, id<MTLBuffer> out_b,
                                         size_t out_off,
                                         id<MTLBuffer> stage_b)
{
    if (out_b == nil && stage_b != nil) {
        out_b = stage_b;
        out_off = 0u;
        stage_b = nil;
    }
    const graph_gpu_cache *ca = g->cache;
    const uint32_t tg_s = align_tg_simd(ca->tc_short_edges, 256u);
    const uint32_t tg_l = align_tg_simd(ca->tc_long_edges, 256u);
    const uint32_t tg_r = align_tg_simd(ca->tc_reduce_u64, 256u);
    const uint32_t ntg_s =
        n_short > 0u ? ((n_short + tg_s - 1u) / tg_s) : 0u;
    const uint32_t sg_per_tg = tg_l >> 5;
    const uint32_t ntg_l =
        n_long > 0u ? ((n_long + sg_per_tg - 1u) / sg_per_tg) : 0u;
    const uint32_t total_parts = ntg_s + ntg_l;

    const size_t part_bytes =
        (size_t)(total_parts > 0u ? total_parts : 1u) * sizeof(uint64_t);
    if (!ensure_g_priv(sc, g->dev, GSC_PRIV_0, part_bytes)) {
        return BM_ERR_MEMORY;
    }

    gpu_tc_p pr = {
        .n_short = n_short,
        .n_long = n_long,
        .total_parts = total_parts,
        .long_part_off = ntg_s,
        .has_stage = (stage_b != nil) ? 1u : 0u,
        .pad0 = 0u,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    if (n_short > 0u) {
        [enc setComputePipelineState:ca->tc_short_edges];
        [enc setBuffer:g->tc_dag_rp_buf offset:0 atIndex:0];
        [enc setBuffer:g->tc_dag_ci_buf offset:0 atIndex:1];
        [enc setBuffer:g->tc_dag_src_buf offset:0 atIndex:2];
        [enc setBuffer:g->tc_short_buf offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[GSC_PRIV_0] offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof pr atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ntg_s, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_s, 1, 1)];
    }

    if (n_long > 0u) {
        [enc setComputePipelineState:ca->tc_long_edges];
        [enc setBuffer:g->tc_dag_rp_buf offset:0 atIndex:0];
        [enc setBuffer:g->tc_dag_ci_buf offset:0 atIndex:1];
        [enc setBuffer:g->tc_dag_src_buf offset:0 atIndex:2];
        [enc setBuffer:g->tc_long_buf offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[GSC_PRIV_0] offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof pr atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ntg_l, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_l, 1, 1)];
    }

    [enc setComputePipelineState:ca->tc_reduce_u64];
    [enc setBuffer:sc->_priv[GSC_PRIV_0] offset:0 atIndex:0];
    [enc setBuffer:(out_b != nil ? out_b : g->dummy_buf)
            offset:(out_b != nil ? out_off : 0u)
           atIndex:1];
    [enc setBuffer:(stage_b != nil ? stage_b : g->dummy_buf)
            offset:0
           atIndex:2];
    [enc setBytes:&pr length:sizeof pr atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_r, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public API: Composable Zero-Wait Single-CB Encoders (Per-Slot MTLSharedEvent)
// ---------------------------------------------------------------------------

bm_status bm_gpu_graph_bfs_encode(bm_gpu_graph *g, void *cb_ptr,
                                  uint32_t source, void *dist_buf,
                                  size_t dist_off, void *parent_buf,
                                  size_t parent_off,
                                  const bm_graph_bfs_params *params)
{
    if (g == NULL || cb_ptr == NULL || source >= g->view.v) {
        return BM_ERR_ARG;
    }
    if (params != NULL) {
        bm_status st = bm_graph_bfs_params_check(params);
        if (st != BM_OK) {
            return st;
        }
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dist_buf;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)parent_buf;
        const size_t bytes = (size_t)g->view.v * sizeof(int32_t);
        if (cb.device != g->dev || db == nil || db.device != g->dev ||
            !check_buf_range(db, dist_off, bytes, sizeof(int32_t)) ||
            (pb != nil &&
             (pb.device != g->dev ||
              !check_buf_range(pb, parent_off, bytes, sizeof(int32_t)) ||
              bufs_overlap(db, dist_off, bytes, pb, parent_off, bytes)))) {
            return BM_ERR_ARG;
        }

        const uint32_t alpha = (params != NULL && params->alpha > 0u)
                                   ? params->alpha
                                   : 14u;
        const uint32_t beta =
            (params != NULL && params->beta > 0u) ? params->beta : 24u;
        uint32_t steps = (params != NULL && params->batch_k > 0u)
                             ? params->batch_k
                             : BM_GRAPH_MAX_BATCH_K;
        if (steps > g->view.v) {
            steps = g->view.v;
        }

        BmGraphScratch *sc = [g->encode_pool borrowForDevice:g->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        bm_status st = encode_bfs_batch(g, cb, sc, source, db, dist_off, pb,
                                        parent_off, alpha, beta, steps, 1, 0u);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [g->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_graph_sssp_encode(bm_gpu_graph *g, void *cb_ptr,
                                   uint32_t source, void *dist_buf,
                                   size_t dist_off,
                                   const bm_graph_sssp_params *params)
{
    if (g == NULL || cb_ptr == NULL || source >= g->view.v) {
        return BM_ERR_ARG;
    }
    if (params != NULL) {
        bm_status st = bm_graph_sssp_params_check(params);
        if (st != BM_OK) {
            return st;
        }
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dist_buf;
        const size_t bytes = (size_t)g->view.v * sizeof(float);
        if (cb.device != g->dev || db == nil || db.device != g->dev ||
            !check_buf_range(db, dist_off, bytes, sizeof(float))) {
            return BM_ERR_ARG;
        }
        const uint32_t max_iters =
            (params != NULL) ? params->max_iters : 0u;
        uint32_t steps = (params != NULL && params->batch_k > 0u)
                             ? params->batch_k
                             : BM_GRAPH_MAX_BATCH_K;
        if (max_iters > 0u && steps > max_iters) {
            steps = max_iters;
        }
        if (steps > g->view.v) {
            steps = g->view.v;
        }

        BmGraphScratch *sc = [g->encode_pool borrowForDevice:g->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        bm_status st = encode_sssp_batch(g, cb, sc, source, db, dist_off,
                                         max_iters, steps, 1, 0u);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [g->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_graph_pagerank_encode(bm_gpu_graph *g, void *cb_ptr,
                                       void *ranks_buf, size_t ranks_off,
                                       const bm_graph_pagerank_params *params)
{
    if (g == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    if (params != NULL) {
        bm_status st = bm_graph_pagerank_params_check(params);
        if (st != BM_OK) {
            return st;
        }
        if (params->dtype == BM_GRAPH_F64) {
            return BM_ERR_UNSUPPORTED;
        }
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)ranks_buf;
        const size_t bytes = (size_t)g->view.v * sizeof(float);
        if (cb.device != g->dev || rb == nil || rb.device != g->dev ||
            !check_buf_range(rb, ranks_off, bytes, sizeof(float))) {
            return BM_ERR_ARG;
        }
        const double damping =
            (params != NULL && params->damping > 0.0) ? params->damping : 0.85;
        const double tol =
            (params != NULL && params->tol > 0.0) ? params->tol : 1e-6;
        const uint32_t max_iters =
            (params != NULL && params->max_iters > 0u) ? params->max_iters
                                                       : 100u;
        const int fixed_iters =
            (params != NULL && (params->flags & BM_GRAPH_PR_FIXED_ITERS) != 0u)
                ? 1
                : 0;
        uint32_t steps = (params != NULL && params->batch_k > 0u)
                             ? params->batch_k
                             : max_iters;
        if (steps > BM_GRAPH_MAX_BATCH_K) {
            steps = BM_GRAPH_MAX_BATCH_K;
        }
        if (steps > max_iters) {
            steps = max_iters;
        }

        BmGraphScratch *sc = [g->encode_pool borrowForDevice:g->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        bm_status st =
            encode_pagerank_batch(g, cb, sc, rb, ranks_off, damping, tol,
                                  max_iters, fixed_iters, steps, 1, 1, 0u);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [g->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_graph_cc_encode(bm_gpu_graph *g, void *cb_ptr, void *comp_buf,
                                 size_t comp_off)
{
    if (g == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> comp_b = (__bridge id<MTLBuffer>)comp_buf;
        const size_t bytes = (size_t)g->view.v * sizeof(uint32_t);
        if (cb.device != g->dev || comp_b == nil || comp_b.device != g->dev ||
            !check_buf_range(comp_b, comp_off, bytes, sizeof(uint32_t))) {
            return BM_ERR_ARG;
        }
        BmGraphScratch *sc = [g->encode_pool borrowForDevice:g->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        bm_status st = encode_cc_batch(g, cb, sc, comp_b, comp_off,
                                       GRAPH_DEFAULT_CC_BATCH_K, 1, 0);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [g->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_graph_triangles_encode(bm_gpu_graph *g, void *cb_ptr,
                                        void *count_buf, size_t count_off)
{
    if (g == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_gpu_graph_prepare_triangles(g);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)count_buf;
        if (cb.device != g->dev || ob == nil || ob.device != g->dev ||
            !check_buf_range(ob, count_off, sizeof(uint64_t), sizeof(uint64_t))) {
            return BM_ERR_ARG;
        }
        BmGraphScratch *sc = [g->encode_pool borrowForDevice:g->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_triangles_prefix(g, cb, sc, g->tc_n_short, g->tc_n_long, ob,
                                     count_off, nil);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [g->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public API: Synchronous & Whole-Machine (GPU + 10-Core NEON CPU) Execution
// ---------------------------------------------------------------------------

static bm_status run_bfs_hetero_locked(bm_gpu_graph *g, uint32_t source,
                                       id<MTLBuffer> db, id<MTLBuffer> pb,
                                       uint32_t alpha, uint32_t beta,
                                       bm_graph_bfs_info *info)
{
    const uint32_t v = g->view.v;
    const uint32_t align_v = (uint32_t)cacheline_step_u64(sizeof(int32_t));
    if (v < 2u * align_v || g->view.e < 65536u) {
        // Small graph: execute directly on 10-core CPU (shared buffers verified)
        bm_graph_bfs_params lp = {.alpha = alpha, .beta = beta};
        return bm_cpu_graph_bfs(g->cpu, source, (int32_t *)db.contents,
                                pb != nil ? (int32_t *)pb.contents : NULL, &lp,
                                info);
    }

    const uint32_t nw64 = (v + 63u) >> 6;
    const size_t bits_bytes = (size_t)nw64 * sizeof(uint64_t);
    BmGraphScratch *sc = g->sync_scratch;
    if (!ensure_g_shared(sc, g->dev, 0, bits_bytes) ||
        !ensure_g_shared(sc, g->dev, 1, bits_bytes) ||
        !ensure_g_shared(sc, g->dev, 2, 64u)) {
        return BM_ERR_MEMORY;
    }

    int32_t *dist = (int32_t *)db.contents;
    int32_t *par = (pb != nil) ? (int32_t *)pb.contents : NULL;
    uint64_t *fb = (uint64_t *)sc->_shared[0].contents;
    uint64_t *vb = (uint64_t *)sc->_shared[1].contents;
    uint32_t *stats = (uint32_t *)sc->_shared[2].contents;
    uint32_t *fl = malloc((size_t)v * sizeof(uint32_t));
    uint32_t *nl = malloc((size_t)v * sizeof(uint32_t));
    if (!fl || !nl) {
        free(fl);
        free(nl);
        return BM_ERR_MEMORY;
    }

    for (uint32_t u = 0u; u < v; u++) {
        dist[u] = BM_GRAPH_DIST_INF;
    }
    if (par != NULL) {
        for (uint32_t u = 0u; u < v; u++) {
            par[u] = BM_GRAPH_NO_PARENT;
        }
    }
    memset(fb, 0, bits_bytes);
    memset(vb, 0, bits_bytes);

    dist[source] = 0;
    if (par != NULL) {
        par[source] = (int32_t)source;
    }
    vb[source >> 6] = 1ull << (source & 63u);
    fl[0] = source;

    uint32_t cur_size = 1u;
    uint64_t cur_edges = (uint64_t)g->view.out_deg[source];
    uint64_t edges_rem = (uint64_t)g->view.e;
    int32_t depth = 0;
    int mode = 0;
    uint32_t visited = 1u, push_lv = 0u, pull_lv = 0u;
    double gpu_ns = 0.0;
    bm_status status = BM_OK;

    const uint64_t key = hash_u64((uint64_t)v, (uint64_t)g->view.e);
    const uint32_t max_gpu = ((v - align_v) / align_v) * align_v;
    const uint32_t *rp = g->view.row_ptr;
    const uint32_t *ci = g->view.col_idx;
    const uint32_t *od = g->view.out_deg;

    while (cur_size > 0u && cur_edges > 0ull) {
        const int32_t nd = depth + 1;
        uint32_t found = 0u;
        uint64_t found_edges = 0ull;

        if (mode == 0) {
            // Fast zero-Metal CPU Push for sparse levels
            for (uint32_t i = 0u; i < cur_size; i++) {
                uint32_t u = fl[i];
                uint32_t ks = rp[u], ke = rp[u + 1u];
                for (uint32_t p = ks; p < ke; p++) {
                    uint32_t w = ci[p];
                    if (dist[w] == BM_GRAPH_DIST_INF) {
                        dist[w] = nd;
                        if (par != NULL) {
                            par[w] = (int32_t)u;
                        }
                        vb[w >> 6] |= 1ull << (w & 63u);
                        nl[found++] = w;
                        found_edges += (uint64_t)od[w];
                    }
                }
            }
            push_lv++;
            uint32_t *tmp = fl;
            fl = nl;
            nl = tmp;
            if (found == 0u) {
                break;
            }
            depth = nd;
            visited += found;
            cur_size = found;
            cur_edges = found_edges;
            edges_rem = (edges_rem > found_edges) ? (edges_rem - found_edges) : 0u;
            if (v >= 256u && found_edges > edges_rem / (uint64_t)alpha) {
                memset(fb, 0, bits_bytes);
                for (uint32_t i = 0u; i < found; i++) {
                    uint32_t w = fl[i];
                    fb[w >> 6] |= 1ull << (w & 63u);
                }
                mode = 1;
            }
        } else {
            // Whole-machine simultaneous GPU [0, split_v) + CPU [split_v, V) Pull
            const double frac =
                hetero_pick_frac_locked(g, GRAPH_OP_BFS, key, 0.65);
            uint32_t split_v = (uint32_t)llround((double)v * frac);
            split_v = (split_v / align_v) * align_v;
            if (split_v < align_v) {
                split_v = align_v;
            }
            if (split_v > max_gpu) {
                split_v = max_gpu;
            }

            stats[0] = 0u;
            stats[1] = 0u;
            id<MTLCommandBuffer> cb = [g->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                (cb != nil) ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                status = BM_ERR_METAL;
                break;
            }
            gpu_bfs_p pr = {
                .v = v,
                .e = g->view.e,
                .nw = (v + 31u) >> 5,
                .source = source,
                .has_parent = (pb != nil) ? 1u : 0u,
                .alpha = alpha,
                .beta = beta,
                .slot = 0u,
                .v_start = 0u,
                .v_end = split_v,
                .next_depth = nd,
                .pad0 = 0u,
            };
            const uint32_t tg = align_tg_simd(g->cache->bfs_pull_range, 256u);
            [enc setComputePipelineState:g->cache->bfs_pull_range];
            [enc setBuffer:g->in_rp_buf offset:0 atIndex:0];
            [enc setBuffer:g->in_ci_buf offset:0 atIndex:1];
            [enc setBuffer:g->out_deg_buf offset:0 atIndex:2];
            [enc setBuffer:sc->_shared[0] offset:0 atIndex:3];
            [enc setBuffer:sc->_shared[1] offset:0 atIndex:4];
            [enc setBuffer:db offset:0 atIndex:5];
            [enc setBuffer:(pb != nil ? pb : g->dummy_buf) offset:0 atIndex:6];
            [enc setBuffer:sc->_shared[2] offset:0 atIndex:7];
            [enc setBytes:&pr length:sizeof pr atIndex:8];
            [enc dispatchThreads:MTLSizeMake(split_v, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding];

            const int cal_wait =
                (info != NULL) ||
                (g->user_split_frac <= 0.0f &&
                 g->hetero[GRAPH_OP_BFS].calls < 4u);
            const uint64_t sig = ++g->signal;
            if (!cal_wait) {
                [cb encodeSignalEvent:g->event value:sig];
            }
            const uint64_t t_submit = host_uptime_ns();
            [cb commit];

            uint32_t cpu_found = 0u;
            uint64_t cpu_edges = 0ull;
            const uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_cpu_graph_bfs_pull_slice(g->cpu, fb, vb, dist, par, nd, split_v,
                                        v, g->hetero_cpu_threads, &cpu_found,
                                        &cpu_edges);
            const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

            bm_status gpu_st = BM_OK;
            if (cal_wait) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gpu_st = BM_ERR_GPU;
                } else {
                    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    if (ge > gs && gs > 0.0) {
                        gpu_ns += (ge - gs) * 1e9;
                    }
                }
            } else {
                gpu_st = wait_event_spin(g, sig);
                if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    gpu_st = BM_ERR_GPU;
                }
            }
            if (gpu_st != BM_OK) {
                status = gpu_st;
                break;
            }
            hetero_record_locked(g, GRAPH_OP_BFS, (double)v, (double)split_v,
                                 (double)(v - split_v), cb, t_submit, cpu_dur);

            found = stats[0] + cpu_found;
            found_edges = (uint64_t)stats[1] + cpu_edges;
            pull_lv++;
            if (found == 0u) {
                break;
            }

            // Refresh front_bits and vis_bits from newly stamped dist[u] == nd
            memset(fb, 0, bits_bytes);
            uint32_t list_n = 0u;
            const int go_push = (found < cur_size && found < (v / beta));
            for (uint32_t u = 0u; u < v; u++) {
                if (dist[u] == nd) {
                    uint64_t bit = 1ull << (u & 63u);
                    vb[u >> 6] |= bit;
                    if (go_push) {
                        fl[list_n++] = u;
                    } else {
                        fb[u >> 6] |= bit;
                    }
                }
            }
            depth = nd;
            visited += found;
            cur_size = found;
            cur_edges = found_edges;
            edges_rem = (edges_rem > found_edges) ? (edges_rem - found_edges) : 0u;
            if (go_push) {
                mode = 0;
            }
        }
    }

    free(fl);
    free(nl);
    if (status == BM_OK && info != NULL) {
        info->max_depth = (uint32_t)depth;
        info->visited = visited;
        info->push_levels = push_lv;
        info->pull_levels = pull_lv;
        info->gpu_ns = gpu_ns;
    }
    return status;
}

bm_status bm_gpu_graph_bfs(bm_gpu_graph *g, uint32_t source, void *dist_buf,
                           void *parent_buf, const bm_graph_bfs_params *params,
                           bm_graph_bfs_info *info)
{
    if (g == NULL || source >= g->view.v) {
        return BM_ERR_ARG;
    }
    if (params != NULL) {
        bm_status st = bm_graph_bfs_params_check(params);
        if (st != BM_OK) {
            return st;
        }
    }
    @autoreleasepool {
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dist_buf;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)parent_buf;
        const size_t bytes = (size_t)g->view.v * sizeof(int32_t);
        if (db == nil || db.device != g->dev ||
            !check_buf_range(db, 0u, bytes, sizeof(int32_t)) ||
            (pb != nil &&
             (pb.device != g->dev ||
              !check_buf_range(pb, 0u, bytes, sizeof(int32_t)) ||
              bufs_overlap(db, 0u, bytes, pb, 0u, bytes)))) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_buf_private(db) || is_buf_private(pb);
        if (any_priv &&
            (g->mode == BM_GRAPH_CPU || g->mode == BM_GRAPH_HETERO)) {
            return BM_ERR_ARG;
        }

        bm_graph_mode run = g->mode;
        if (run == BM_GRAPH_AUTO) {
            run = (any_priv || graph_auto_bfs_gpu_ok(g, source)) ? BM_GRAPH_GPU
                                                                : BM_GRAPH_CPU;
        }
        if (run == BM_GRAPH_CPU) {
            return bm_cpu_graph_bfs(g->cpu, source, (int32_t *)db.contents,
                                    pb != nil ? (int32_t *)pb.contents : NULL,
                                    params, info);
        }

        const uint32_t alpha = (params != NULL && params->alpha > 0u)
                                   ? params->alpha
                                   : 14u;
        const uint32_t beta =
            (params != NULL && params->beta > 0u) ? params->beta : 24u;

        pthread_mutex_lock(&g->lock);
        if (run == BM_GRAPH_HETERO) {
            bm_status st =
                run_bfs_hetero_locked(g, source, db, pb, alpha, beta, info);
            pthread_mutex_unlock(&g->lock);
            return st;
        }

        uint32_t batch_k = (params != NULL && params->batch_k > 0u)
                               ? params->batch_k
                               : GRAPH_DEFAULT_BFS_BATCH_K;
        if (batch_k > g->view.v) {
            batch_k = g->view.v;
        }
        double gpu_ns = 0.0;
        uint32_t base_slot = 0u;
        int do_init = 1;
        bm_status st = BM_OK;
        for (uint32_t safety = 0u; safety <= g->view.v; safety += batch_k) {
            id<MTLCommandBuffer> cb = [g->queue commandBuffer];
            if (cb == nil) {
                st = BM_ERR_METAL;
                break;
            }
            st = encode_bfs_batch(g, cb, g->sync_scratch, source, db, 0u, pb,
                                  0u, alpha, beta, batch_k, do_init, base_slot);
            if (st != BM_OK) {
                break;
            }
            st = commit_and_wait_locked(g, cb, 0, info != NULL ? &gpu_ns : NULL);
            if (st != BM_OK) {
                break;
            }
            do_init = 0;
            const gpu_bfs_state *bst =
                (const gpu_bfs_state *)g->sync_scratch->_state.contents;
            if (bst->done != 0u) {
                if (info != NULL) {
                    info->max_depth = bst->max_depth;
                    info->visited = bst->visited;
                    info->push_levels = bst->push_levels;
                    info->pull_levels = bst->pull_levels;
                    info->gpu_ns = gpu_ns;
                }
                break;
            }
            base_slot = bst->cur_slot;
        }
        pthread_mutex_unlock(&g->lock);
        return st;
    }
}

bm_status bm_gpu_graph_sssp(bm_gpu_graph *g, uint32_t source, void *dist_buf,
                            const bm_graph_sssp_params *params,
                            bm_graph_sssp_info *info)
{
    if (g == NULL || source >= g->view.v) {
        return BM_ERR_ARG;
    }
    if (params != NULL) {
        bm_status st = bm_graph_sssp_params_check(params);
        if (st != BM_OK) {
            return st;
        }
    }
    @autoreleasepool {
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)dist_buf;
        const size_t bytes = (size_t)g->view.v * sizeof(float);
        if (db == nil || db.device != g->dev ||
            !check_buf_range(db, 0u, bytes, sizeof(float))) {
            return BM_ERR_ARG;
        }
        const int priv = is_buf_private(db);
        if (priv && (g->mode == BM_GRAPH_CPU || g->mode == BM_GRAPH_HETERO)) {
            return BM_ERR_ARG;
        }

        bm_graph_mode run = g->mode;
        if (run == BM_GRAPH_AUTO) {
            if (priv) {
                run = BM_GRAPH_GPU;
            } else if (g->view.e < 65536u) {
                run = BM_GRAPH_CPU;
            } else {
                run = BM_GRAPH_GPU;
            }
        }
        if (run == BM_GRAPH_CPU) {
            return bm_cpu_graph_sssp(g->cpu, source, (float *)db.contents,
                                     params, info);
        }

        const uint32_t max_iters = (params != NULL) ? params->max_iters : 0u;
        uint32_t batch_k = (params != NULL && params->batch_k > 0u)
                               ? params->batch_k
                               : GRAPH_DEFAULT_SSSP_BATCH_K;
        if (max_iters > 0u && batch_k > max_iters) {
            batch_k = max_iters;
        }
        if (batch_k > g->view.v) {
            batch_k = g->view.v;
        }

        pthread_mutex_lock(&g->lock);
        id<MTLBuffer> work_db = db;
        if (!priv) {
            if (!ensure_g_priv(g->sync_scratch, g->dev, GSC_PRIV_3, bytes)) {
                pthread_mutex_unlock(&g->lock);
                return BM_ERR_MEMORY;
            }
            work_db = g->sync_scratch->_priv[GSC_PRIV_3];
        }
        const int cal_wait =
            (run == BM_GRAPH_HETERO && g->user_split_frac <= 0.0f &&
             g->hetero[GRAPH_OP_SSSP].calls < 4u);
        double gpu_ns = 0.0;
        uint32_t base_slot = 0u;
        int do_init = 1;
        bm_status st = BM_OK;
        uint32_t limit = (max_iters > 0u) ? max_iters : (g->view.v + 1u);

        for (uint32_t done_steps = 0u; done_steps < limit;
             done_steps += batch_k) {
            uint32_t steps = batch_k;
            if (steps > limit - done_steps) {
                steps = limit - done_steps;
            }
            id<MTLCommandBuffer> cb =
                [g->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                st = BM_ERR_METAL;
                break;
            }
            st = encode_sssp_batch(g, cb, g->sync_scratch, source, work_db, 0u,
                                   max_iters, steps, do_init, base_slot);
            if (st != BM_OK) {
                break;
            }
            if (!priv) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                if (blit == nil) {
                    st = BM_ERR_METAL;
                    break;
                }
                [blit copyFromBuffer:work_db
                        sourceOffset:0
                            toBuffer:db
                   destinationOffset:0
                                size:bytes];
                [blit endEncoding];
            }
            st = commit_and_wait_locked(g, cb, cal_wait,
                                        info != NULL ? &gpu_ns : NULL);
            if (st != BM_OK) {
                break;
            }
            do_init = 0;
            const gpu_sssp_state *sst =
                (const gpu_sssp_state *)g->sync_scratch->_state.contents;
            if (sst->done != 0u) {
                if (run == BM_GRAPH_HETERO) {
                    g->hetero[GRAPH_OP_SSSP].calls++;
                }
                if (info != NULL) {
                    uint32_t reached = 0u;
                    if (!priv) {
                        const float *dp = (const float *)db.contents;
                        for (uint32_t u = 0u; u < g->view.v; u++) {
                            if (isfinite(dp[u])) {
                                reached++;
                            }
                        }
                    }
                    info->iters = sst->iters;
                    info->reached = reached;
                    info->gpu_ns = gpu_ns;
                }
                break;
            }
            base_slot = sst->iters & 1u;
        }
        pthread_mutex_unlock(&g->lock);
        return st;
    }
}

typedef struct pr_lockstep_gpu_ctx {
    bm_gpu_graph *g;
    gpu_pr_state *pst;
    uint64_t gpu_base;
    uint64_t cpu_base;
    uint32_t steps;
    double damping;
    double tol;
    double inv_v;
    int fixed_iters;
    double l1_diff;
    double base_val;
    uint32_t iters_done;
    int converged;
    bm_status status;
} pr_lockstep_gpu_ctx;

static int pr_lockstep_sync_cb(void *arg, uint32_t step, double cpu_l1,
                               double cpu_dang, float *next_base_out)
{
    pr_lockstep_gpu_ctx *lc = (pr_lockstep_gpu_ctx *)arg;
    const uint64_t want_gpu = lc->gpu_base + (uint64_t)step + 1ull;
    bm_status st = wait_event_spin(lc->g, want_gpu);
    if (st != BM_OK) {
        lc->status = st;
        lc->g->cpu_event.signaledValue = lc->cpu_base + (uint64_t)lc->steps;
        return 0;
    }
    atomic_thread_fence(memory_order_acquire);

    const double gpu_l1 = (double)lc->pst->l1_hi + (double)lc->pst->l1_lo;
    const double gpu_dang = (double)lc->pst->dang_hi + (double)lc->pst->dang_lo;
    const double l1 = gpu_l1 + cpu_l1;
    const double dang = gpu_dang + cpu_dang;
    const double next_bv =
        (1.0 - lc->damping) * lc->inv_v + lc->damping * dang * lc->inv_v;

    lc->l1_diff = l1;
    lc->base_val = next_bv;
    lc->iters_done = step + 1u;
    *next_base_out = (float)next_bv;

    const int done_conv = (!lc->fixed_iters && l1 <= lc->tol) ? 1 : 0;
    if (done_conv) {
        lc->converged = 1;
        lc->pst->converged = 1u;
    }
    lc->pst->base_val = (float)next_bv;
    atomic_thread_fence(memory_order_release);

    if (step + 1u < lc->steps) {
        if (done_conv) {
            lc->g->cpu_event.signaledValue =
                lc->cpu_base + (uint64_t)lc->steps;
            return 0;
        }
        lc->g->cpu_event.signaledValue = lc->cpu_base + (uint64_t)step + 1ull;
        return 1;
    }
    return 0;
}

static bm_status run_pagerank_hetero_locked(bm_gpu_graph *g, id<MTLBuffer> rb,
                                            double damping, double tol,
                                            uint32_t max_iters, int fixed_iters,
                                            bm_graph_pagerank_info *info)
{
    const uint32_t v = g->view.v;
    const uint32_t align_v = (uint32_t)cacheline_step_u64(sizeof(float));
    if (v < 2u * align_v) {
        bm_graph_pagerank_params lp = {
            .damping = damping,
            .tol = tol,
            .max_iters = max_iters,
            .dtype = BM_GRAPH_F32,
            .batch_k = 0u,
            .flags = fixed_iters ? BM_GRAPH_PR_FIXED_ITERS : 0u,
        };
        return bm_cpu_graph_pagerank(g->cpu, rb.contents, &lp, info);
    }

    const size_t vec_bytes = (size_t)v * sizeof(float);
    const graph_gpu_cache *ca = g->cache;
    const uint32_t tg_s = align_tg_simd(ca->pr_pull_short, 256u);
    const uint32_t tg_m = align_tg_simd(ca->pr_pull_med, 256u);
    const uint32_t rows_m = tg_m >> 3;
    const uint32_t max_ntg_s =
        g->pr_n_short > 0u ? ((g->pr_n_short + tg_s - 1u) / tg_s) : 0u;
    const uint32_t max_ntg_m =
        g->pr_n_med > 0u ? ((g->pr_n_med + rows_m - 1u) / rows_m) : 0u;
    const uint32_t max_parts = max_ntg_s + max_ntg_m + g->pr_n_long;
    const size_t part_bytes =
        (size_t)(max_parts > 0u ? max_parts : 1u) * 2u * sizeof(float);
    const size_t chunk_bytes =
        (size_t)(g->pr_n_chunks > 0u ? g->pr_n_chunks : 1u) * 2u * sizeof(float);

    BmGraphScratch *sc = g->sync_scratch;
    if (!ensure_g_shared(sc, g->dev, 0, vec_bytes) ||
        !ensure_g_shared(sc, g->dev, 1, vec_bytes) ||
        !ensure_g_shared(sc, g->dev, 2, vec_bytes) ||
        !ensure_g_shared(sc, g->dev, 3, vec_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_4, part_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_5, part_bytes) ||
        !ensure_g_priv(sc, g->dev, GSC_PRIV_6, chunk_bytes) ||
        !ensure_g_state(sc, g->dev, sizeof(gpu_pr_state))) {
        return BM_ERR_MEMORY;
    }

    // Bind caller's shared rb directly into the final iteration's output slot
    // so steady-state runs finish with zero final memcpy!
    id<MTLBuffer> rbuf[2];
    if ((max_iters & 1u) == 0u) {
        rbuf[0] = rb;
        rbuf[1] = sc->_shared[1];
    } else {
        rbuf[0] = sc->_shared[0];
        rbuf[1] = rb;
    }
    id<MTLBuffer> cbuf[2] = {sc->_shared[2], sc->_shared[3]};
    float *r_ptr[2] = {(float *)rbuf[0].contents, (float *)rbuf[1].contents};
    float *c_ptr[2] = {(float *)cbuf[0].contents, (float *)cbuf[1].contents};

    const double inv_v = 1.0 / (double)v;
    double dang = (double)g->view.n_dangling * inv_v;
    double base_val = (1.0 - damping) * inv_v + damping * dang * inv_v;

    // Pick vertex+NNZ balanced split_v aligned to 128-byte cache lines (32 f32)
    const uint64_t key = hash_u64((uint64_t)v, (uint64_t)g->view.e);
    const double frac =
        hetero_pick_frac_locked(g, GRAPH_OP_PAGERANK, key, 0.72);
    const uint32_t max_gpu = ((v - align_v) / align_v) * align_v;
    const uint32_t *irp = g->view.in_row_ptr;
    const uint64_t total_w64 = (uint64_t)g->view.e + 4ull * (uint64_t)v;
    const uint64_t target_w64 = (uint64_t)llround((double)total_w64 * frac);
    uint32_t lo = 0u, hi = v;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint64_t wm = (uint64_t)irp[mid] + 4ull * (uint64_t)mid;
        if (wm < target_w64) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    uint32_t split_v = (lo / align_v) * align_v;
    if (split_v < align_v) {
        split_v = align_v;
    }
    if (split_v > max_gpu) {
        split_v = max_gpu;
    }

    // Prefix counts in each strictly-ascending incoming CSR bucket (< split_v)
    uint32_t n_short_gpu, n_med_gpu, n_long_gpu, n_chunks_gpu;
    if (g->pr_direct_all_short) {
        n_short_gpu = split_v;
        n_med_gpu = 0u;
        n_long_gpu = 0u;
        n_chunks_gpu = 0u;
    } else {
        n_short_gpu =
            lower_bound_u32(g->pr_short_host, g->pr_n_short, split_v);
        n_med_gpu = lower_bound_u32(g->pr_med_host, g->pr_n_med, split_v);
        n_long_gpu =
            lower_bound_long_row(g->pr_long_host, g->pr_n_long, split_v);
        n_chunks_gpu =
            (n_long_gpu > 0u)
                ? (g->pr_long_host[n_long_gpu - 1u].c_start +
                   g->pr_long_host[n_long_gpu - 1u].c_count)
                : 0u;
    }

    const uint32_t ntg_s =
        n_short_gpu > 0u ? ((n_short_gpu + tg_s - 1u) / tg_s) : 0u;
    const uint32_t ntg_m =
        n_med_gpu > 0u ? ((n_med_gpu + rows_m - 1u) / rows_m) : 0u;
    const uint32_t total_parts = ntg_s + ntg_m + n_long_gpu;

    gpu_pr_state *pst = (gpu_pr_state *)sc->_state.contents;
    memset(pst, 0, sizeof *pst);

    const double gpu_work = (double)irp[split_v] + 4.0 * (double)split_v;
    const double tot_work = (double)total_w64;
    const double cpu_work = tot_work - gpu_work;

    const int cal_wait =
        (g->user_split_frac <= 0.0f &&
         g->hetero[GRAPH_OP_PAGERANK].calls < 4u);

    uint32_t cur = 0u;
    uint32_t iters = 0u;
    double l1_diff = 0.0;
    int converged = 0;
    double gpu_ns = 0.0;
    bm_status status = BM_OK;

    if (cal_wait) {
        // Calibration calls 0..3: per-iteration waitUntilCompleted so
        // cb.GPUStartTime/cb.GPUEndTime measure clean GPU compute rate.
        const float init_f = (float)inv_v;
        const float *inv_od = g->view.inv_out_deg_f32;
        for (uint32_t u = 0u; u < v; u++) {
            r_ptr[0][u] = init_f;
            c_ptr[0][u] = init_f * inv_od[u];
        }
        id<MTLCommandBuffer> last_cb = nil;
        uint64_t last_submit = 0ull;
        uint64_t last_cpu_dur = 0ull;

        for (uint32_t it = 0u; it < max_iters; it++) {
            uint32_t nxt = cur ^ 1u;
            gpu_pr_p pr = {
                .v = v,
                .n_short = n_short_gpu,
                .n_med = n_med_gpu,
                .n_long = n_long_gpu,
                .n_chunks = n_chunks_gpu,
                .total_parts = total_parts,
                .med_part_off = ntg_s,
                .long_part_off = ntg_s + ntg_m,
                .max_iters = UINT32_MAX,
                .fixed_iters = 1u,
                .direct_all_short = (uint32_t)g->pr_direct_all_short,
                .iter_slot = nxt,
                .damping = (float)damping,
                .tol = (float)tol,
                .inv_v = (float)inv_v,
                .base_override = (float)base_val,
                .n_dangling = g->view.n_dangling,
                .pad0 = 1u,
                .pad1 = 0u,
                .pad2 = 0u,
            };

            id<MTLCommandBuffer> cb =
                [g->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc =
                (cb != nil) ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                status = BM_ERR_METAL;
                break;
            }
            encode_pr_pull_step(g, enc, rbuf[cur], cbuf[cur], rbuf[nxt],
                                cbuf[nxt], sc->_priv[GSC_PRIV_4],
                                sc->_priv[GSC_PRIV_5], sc->_priv[GSC_PRIV_6],
                                sc->_state, &pr);
            [enc endEncoding];

            const uint64_t t_submit = host_uptime_ns();
            [cb commit];

            double cpu_l1 = 0.0, cpu_dang = 0.0;
            const uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_cpu_graph_pagerank_step_slice_f32(
                g->cpu, r_ptr[cur], c_ptr[cur], r_ptr[nxt], c_ptr[nxt], split_v,
                v, (float)damping, (float)base_val, g->hetero_cpu_threads,
                &cpu_l1, &cpu_dang);
            const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                status = BM_ERR_GPU;
                break;
            }
            const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            if (ge > gs && gs > 0.0) {
                gpu_ns += (ge - gs) * 1e9;
            }
            last_cb = cb;
            last_submit = t_submit;
            last_cpu_dur = cpu_dur;

            double gpu_l1 = (double)pst->l1_hi + (double)pst->l1_lo;
            double gpu_dang = (double)pst->dang_hi + (double)pst->dang_lo;
            l1_diff = gpu_l1 + cpu_l1;
            dang = gpu_dang + cpu_dang;
            base_val = (1.0 - damping) * inv_v + damping * dang * inv_v;
            cur = nxt;
            iters++;

            if (!fixed_iters && l1_diff <= tol) {
                converged = 1;
                break;
            }
        }
        if (status == BM_OK && last_cb != nil && gpu_work > 0.0 &&
            cpu_work > 0.0) {
            hetero_record_locked(g, GRAPH_OP_PAGERANK, tot_work, gpu_work,
                                 cpu_work, last_cb, last_submit, last_cpu_dur);
        }
    } else {
        // Steady-state single-CB MTLSharedEvent lockstep:
        // GPU and 10-core CPU execute up to 32 iterations in ONE Command Buffer
        // and ONE thread-pool epoch with hardware ~3 us event handshakes!
        int did_init = 0;
        while (iters < max_iters && !converged && status == BM_OK) {
            uint32_t steps = max_iters - iters;
            if (steps > 32u) {
                steps = 32u;
            }
            id<MTLCommandBuffer> cb =
                [g->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                status = BM_ERR_METAL;
                break;
            }

            uint64_t init_sig = 0ull;
            if (!did_init) {
                gpu_pr_p pr_i = {
                    .v = v,
                    .damping = (float)damping,
                    .inv_v = (float)inv_v,
                    .n_dangling = g->view.n_dangling,
                };
                id<MTLComputeCommandEncoder> ienc = [cb computeCommandEncoder];
                if (ienc == nil) {
                    status = BM_ERR_METAL;
                    break;
                }
                const uint32_t tg_i = clamp_tg(ca->pr_init, v < 256u ? v : 256u);
                [ienc setComputePipelineState:ca->pr_init];
                [ienc setBuffer:g->inv_od_buf offset:0 atIndex:0];
                [ienc setBuffer:rbuf[0] offset:0 atIndex:1];
                [ienc setBuffer:cbuf[0] offset:0 atIndex:2];
                [ienc setBuffer:sc->_state offset:0 atIndex:3];
                [ienc setBytes:&pr_i length:sizeof pr_i atIndex:4];
                [ienc dispatchThreads:MTLSizeMake(v, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_i, 1, 1)];
                [ienc endEncoding];
                init_sig = ++g->signal;
                [cb encodeSignalEvent:g->event value:init_sig];
                did_init = 1;
            }

            const uint64_t gpu_base = g->signal;
            const uint64_t cpu_base = g->cpu_signal;
            g->signal += (uint64_t)steps;
            g->cpu_signal += (uint64_t)steps;

            for (uint32_t s = 0u; s < steps; s++) {
                if (s > 0u) {
                    [cb encodeWaitForEvent:g->cpu_event
                                     value:(cpu_base + (uint64_t)s)];
                }
                uint32_t sc_cur = (cur + s) & 1u;
                uint32_t sc_nxt = sc_cur ^ 1u;
                gpu_pr_p pr = {
                    .v = v,
                    .n_short = n_short_gpu,
                    .n_med = n_med_gpu,
                    .n_long = n_long_gpu,
                    .n_chunks = n_chunks_gpu,
                    .total_parts = total_parts,
                    .med_part_off = ntg_s,
                    .long_part_off = ntg_s + ntg_m,
                    .max_iters = UINT32_MAX,
                    .fixed_iters = 1u,
                    .direct_all_short = (uint32_t)g->pr_direct_all_short,
                    .iter_slot = sc_nxt,
                    .damping = (float)damping,
                    .tol = (float)tol,
                    .inv_v = (float)inv_v,
                    .base_override = 0.0f,
                    .n_dangling = g->view.n_dangling,
                    .pad0 = 0u, // read st->base_val updated by lockstep host
                    .pad1 = 0u,
                    .pad2 = 0u,
                };
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc == nil) {
                    status = BM_ERR_METAL;
                    break;
                }
                encode_pr_pull_step(g, enc, rbuf[sc_cur], cbuf[sc_cur],
                                    rbuf[sc_nxt], cbuf[sc_nxt],
                                    sc->_priv[GSC_PRIV_4],
                                    sc->_priv[GSC_PRIV_5],
                                    sc->_priv[GSC_PRIV_6], sc->_state, &pr);
                [enc endEncoding];
                [cb encodeSignalEvent:g->event
                                value:(gpu_base + (uint64_t)s + 1ull)];
            }
            if (status != BM_OK) {
                break;
            }

            if (init_sig == 0ull) {
                pst->base_val = (float)base_val;
                pst->converged = 0u;
                atomic_thread_fence(memory_order_release);
            }
            [cb commit];

            if (init_sig != 0ull) {
                status = wait_event_spin(g, init_sig);
                if (status != BM_OK) {
                    g->cpu_event.signaledValue = cpu_base + (uint64_t)steps;
                    break;
                }
                atomic_thread_fence(memory_order_acquire);
            }

            pr_lockstep_gpu_ctx lc = {
                .g = g,
                .pst = pst,
                .gpu_base = gpu_base,
                .cpu_base = cpu_base,
                .steps = steps,
                .damping = damping,
                .tol = tol,
                .inv_v = inv_v,
                .fixed_iters = fixed_iters,
                .l1_diff = l1_diff,
                .base_val = base_val,
                .iters_done = 0u,
                .converged = 0,
                .status = BM_OK,
            };

            bm_cpu_graph_pagerank_lockstep_f32(
                g->cpu, r_ptr[0], r_ptr[1], c_ptr[0], c_ptr[1], split_v, v,
                (float)damping, (float)base_val, cur, steps,
                g->hetero_cpu_threads, pr_lockstep_sync_cb, &lc);

            // Guarantee GPU finishes the command buffer even on early exit
            g->cpu_event.signaledValue = cpu_base + (uint64_t)steps;
            bm_status fin_st = wait_event_spin(g, gpu_base + (uint64_t)steps);
            if (fin_st == BM_OK && info != NULL) {
                [cb waitUntilCompleted];
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                if (ge > gs && gs > 0.0) {
                    gpu_ns += (ge - gs) * 1e9;
                }
            }

            if (lc.status != BM_OK) {
                status = lc.status;
                break;
            }
            if (fin_st != BM_OK) {
                status = fin_st;
                break;
            }
            if (cb.status == MTLCommandBufferStatusError) {
                status = BM_ERR_GPU;
                break;
            }

            cur = (cur + lc.iters_done) & 1u;
            iters += lc.iters_done;
            l1_diff = lc.l1_diff;
            base_val = lc.base_val;
            converged = lc.converged;
        }
    }

    if (status == BM_OK) {
        if (rbuf[cur] != rb) {
            memcpy(rb.contents, r_ptr[cur], vec_bytes);
        }
        if (info != NULL) {
            info->iters = iters;
            info->l1_diff = l1_diff;
            info->converged = converged;
            info->gpu_ns = gpu_ns;
        }
    }
    return status;
}

bm_status bm_gpu_graph_pagerank(bm_gpu_graph *g, void *ranks_buf,
                                const bm_graph_pagerank_params *params,
                                bm_graph_pagerank_info *info)
{
    if (g == NULL) {
        return BM_ERR_ARG;
    }
    if (params != NULL) {
        bm_status st = bm_graph_pagerank_params_check(params);
        if (st != BM_OK) {
            return st;
        }
    }
    const bm_graph_dtype dtype = (params != NULL) ? params->dtype : BM_GRAPH_F32;
    const size_t eb = (dtype == BM_GRAPH_F64) ? sizeof(double) : sizeof(float);

    @autoreleasepool {
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)ranks_buf;
        const size_t bytes = (size_t)g->view.v * eb;
        if (rb == nil || rb.device != g->dev ||
            !check_buf_range(rb, 0u, bytes, eb)) {
            return BM_ERR_ARG;
        }
        const int priv = is_buf_private(rb);
        if (priv && (g->mode == BM_GRAPH_CPU || g->mode == BM_GRAPH_HETERO)) {
            return BM_ERR_ARG;
        }
        if (dtype == BM_GRAPH_F64) {
            if (g->mode == BM_GRAPH_GPU || g->mode == BM_GRAPH_HETERO || priv) {
                return BM_ERR_UNSUPPORTED;
            }
            return bm_cpu_graph_pagerank(g->cpu, rb.contents, params, info);
        }

        bm_graph_mode run = g->mode;
        if (run == BM_GRAPH_AUTO) {
            if (priv) {
                run = BM_GRAPH_GPU;
            } else if (g->view.e < 131072u) {
                run = BM_GRAPH_CPU;
            } else {
                run = BM_GRAPH_GPU;
            }
        }
        if (run == BM_GRAPH_CPU) {
            return bm_cpu_graph_pagerank(g->cpu, rb.contents, params, info);
        }

        const double damping =
            (params != NULL && params->damping > 0.0) ? params->damping : 0.85;
        const double tol =
            (params != NULL && params->tol > 0.0) ? params->tol : 1e-6;
        const uint32_t max_iters =
            (params != NULL && params->max_iters > 0u) ? params->max_iters
                                                       : 100u;
        const int fixed_iters =
            (params != NULL && (params->flags & BM_GRAPH_PR_FIXED_ITERS) != 0u)
                ? 1
                : 0;

        pthread_mutex_lock(&g->lock);
        if (run == BM_GRAPH_HETERO) {
            bm_status st = run_pagerank_hetero_locked(
                g, rb, damping, tol, max_iters, fixed_iters, info);
            pthread_mutex_unlock(&g->lock);
            return st;
        }

        uint32_t batch_k = (params != NULL && params->batch_k > 0u)
                               ? params->batch_k
                               : GRAPH_DEFAULT_PR_BATCH_K;
        if (batch_k > max_iters) {
            batch_k = max_iters;
        }
        double gpu_ns = 0.0;
        uint32_t base_slot = 0u;
        int do_init = 1;
        bm_status st = BM_OK;
        for (uint32_t done = 0u; done < max_iters; done += batch_k) {
            uint32_t steps = batch_k;
            if (steps > max_iters - done) {
                steps = max_iters - done;
            }
            int is_last = (done + steps >= max_iters);
            id<MTLCommandBuffer> cb = [g->queue commandBuffer];
            if (cb == nil) {
                st = BM_ERR_METAL;
                break;
            }
            st = encode_pagerank_batch(g, cb, g->sync_scratch, rb, 0u, damping,
                                       tol, max_iters, fixed_iters, steps,
                                       do_init, is_last, base_slot);
            if (st != BM_OK) {
                break;
            }
            st = commit_and_wait_locked(g, cb, 0, info != NULL ? &gpu_ns : NULL);
            if (st != BM_OK) {
                break;
            }
            do_init = 0;
            const gpu_pr_state *pst =
                (const gpu_pr_state *)g->sync_scratch->_state.contents;
            if (pst->converged != 0u) {
                if (!is_last) {
                    // Copy converged rank buffer into caller ranks_buf
                    id<MTLCommandBuffer> cb2 = [g->queue commandBuffer];
                    if (cb2 == nil) {
                        st = BM_ERR_METAL;
                        break;
                    }
                    st = encode_pagerank_batch(g, cb2, g->sync_scratch, rb, 0u,
                                               damping, tol, max_iters,
                                               fixed_iters, 0u, 0, 1,
                                               base_slot);
                    if (st == BM_OK) {
                        st = commit_and_wait_locked(
                            g, cb2, 0, info != NULL ? &gpu_ns : NULL);
                    }
                }
                if (st == BM_OK && info != NULL) {
                    info->iters = pst->iters;
                    info->l1_diff = (double)pst->l1_hi + (double)pst->l1_lo;
                    info->converged = (!fixed_iters && info->l1_diff <= tol) ? 1 : 0;
                    info->gpu_ns = gpu_ns;
                }
                break;
            }
            base_slot = pst->iters & 1u;
            if (is_last && info != NULL) {
                info->iters = pst->iters;
                info->l1_diff = (double)pst->l1_hi + (double)pst->l1_lo;
                info->converged = (!fixed_iters && info->l1_diff <= tol) ? 1 : 0;
                info->gpu_ns = gpu_ns;
            }
        }
        pthread_mutex_unlock(&g->lock);
        return st;
    }
}

bm_status bm_gpu_graph_cc(bm_gpu_graph *g, void *comp_buf,
                          bm_graph_cc_info *info)
{
    if (g == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> comp_b = (__bridge id<MTLBuffer>)comp_buf;
        const size_t bytes = (size_t)g->view.v * sizeof(uint32_t);
        if (comp_b == nil || comp_b.device != g->dev ||
            !check_buf_range(comp_b, 0u, bytes, sizeof(uint32_t))) {
            return BM_ERR_ARG;
        }
        const int priv = is_buf_private(comp_b);
        if (priv && (g->mode == BM_GRAPH_CPU || g->mode == BM_GRAPH_HETERO)) {
            return BM_ERR_ARG;
        }

        bm_graph_mode run = g->mode;
        if (run == BM_GRAPH_AUTO) {
            if (priv) {
                run = BM_GRAPH_GPU;
            } else if (g->view.e < 65536u) {
                run = BM_GRAPH_CPU;
            } else {
                run = BM_GRAPH_GPU;
            }
        }
        if (run == BM_GRAPH_CPU) {
            return bm_cpu_graph_cc(g->cpu, (uint32_t *)comp_b.contents, info);
        }

        pthread_mutex_lock(&g->lock);
        id<MTLBuffer> work_cb = comp_b;
        if (!priv) {
            if (!ensure_g_priv(g->sync_scratch, g->dev, GSC_PRIV_0, bytes)) {
                pthread_mutex_unlock(&g->lock);
                return BM_ERR_MEMORY;
            }
            work_cb = g->sync_scratch->_priv[GSC_PRIV_0];
        }
        const int cal_wait =
            (run == BM_GRAPH_HETERO && g->user_split_frac <= 0.0f &&
             g->hetero[GRAPH_OP_CC].calls < 4u);
        double gpu_ns = 0.0;
        int do_init = 1;
        bm_status st = BM_OK;
        for (uint32_t pass = 0u; pass < 32u; pass++) {
            id<MTLCommandBuffer> cb =
                [g->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                st = BM_ERR_METAL;
                break;
            }
            st = encode_cc_batch(g, cb, g->sync_scratch, work_cb, 0u,
                                 GRAPH_DEFAULT_CC_BATCH_K, do_init, 0);
            if (st != BM_OK) {
                break;
            }
            if (!priv) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                if (blit == nil) {
                    st = BM_ERR_METAL;
                    break;
                }
                [blit copyFromBuffer:work_cb
                        sourceOffset:0
                            toBuffer:comp_b
                   destinationOffset:0
                                size:bytes];
                [blit endEncoding];
            }
            st = commit_and_wait_locked(g, cb, cal_wait,
                                        info != NULL ? &gpu_ns : NULL);
            if (st != BM_OK) {
                break;
            }
            do_init = 0;
            const gpu_cc_state *cst =
                (const gpu_cc_state *)g->sync_scratch->_state.contents;
            if (cst->hook_ind[0] == 0u) {
                if (run == BM_GRAPH_HETERO) {
                    g->hetero[GRAPH_OP_CC].calls++;
                }
                if (info != NULL) {
                    // Count exact roots on GPU (supports private comp_b too!)
                    id<MTLCommandBuffer> cb2 =
                        [g->queue commandBufferWithUnretainedReferences];
                    if (cb2 == nil) {
                        st = BM_ERR_METAL;
                        break;
                    }
                    st = encode_cc_batch(g, cb2, g->sync_scratch, work_cb, 0u,
                                         0u, 0, 1);
                    if (st == BM_OK) {
                        st = commit_and_wait_locked(g, cb2, 0, &gpu_ns);
                    }
                    if (st == BM_OK) {
                        info->n_components = cst->n_components;
                        info->iters = cst->iters + 3u;
                        info->gpu_ns = gpu_ns;
                    }
                }
                break;
            }
        }
        pthread_mutex_unlock(&g->lock);
        return st;
    }
}

bm_status bm_gpu_graph_triangles(bm_gpu_graph *g, void *count_buf,
                                 bm_graph_triangles_info *info)
{
    if (g == NULL || (count_buf == NULL && info == NULL)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)count_buf;
        if (ob != nil &&
            (ob.device != g->dev ||
             !check_buf_range(ob, 0u, sizeof(uint64_t), sizeof(uint64_t)))) {
            return BM_ERR_ARG;
        }
        const int priv = is_buf_private(ob);
        if (priv && (g->mode == BM_GRAPH_CPU || g->mode == BM_GRAPH_HETERO)) {
            return BM_ERR_ARG;
        }

        bm_graph_mode run = g->mode;
        if (run == BM_GRAPH_AUTO) {
            if (priv) {
                run = BM_GRAPH_GPU;
            } else if (g->view.e < 65536u) {
                run = BM_GRAPH_CPU;
            } else {
                run = BM_GRAPH_HETERO;
            }
        }
        if (run == BM_GRAPH_CPU) {
            uint64_t tot = 0ull;
            bm_status st = bm_cpu_graph_triangles(g->cpu, &tot, info);
            if (st == BM_OK && ob != nil) {
                *(uint64_t *)ob.contents = tot;
            }
            return st;
        }

        bm_status st = bm_gpu_graph_prepare_triangles(g);
        if (st != BM_OK) {
            return st;
        }
        bm_cpu_graph_dag_view dv;
        st = bm_cpu_graph_get_dag_view(g->cpu, &dv);
        if (st != BM_OK) {
            return st;
        }

        pthread_mutex_lock(&g->lock);
        BmGraphScratch *sc = g->sync_scratch;
        if (!ensure_g_state(sc, g->dev, 64u)) {
            pthread_mutex_unlock(&g->lock);
            return BM_ERR_MEMORY;
        }

        if (run == BM_GRAPH_GPU || dv.m < 2048u || dv.total_work < 4096ull) {
            id<MTLCommandBuffer> cb = [g->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&g->lock);
                return BM_ERR_METAL;
            }
            double gpu_ns = 0.0;
            id<MTLBuffer> stage = (info != NULL || ob == nil) ? sc->_state : nil;
            st = encode_triangles_prefix(g, cb, sc, g->tc_n_short, g->tc_n_long,
                                         ob, 0u, stage);
            if (st == BM_OK) {
                st = commit_and_wait_locked(g, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
            }
            if (st == BM_OK && info != NULL) {
                info->total_triangles = *(const uint64_t *)sc->_state.contents;
                info->gpu_ns = gpu_ns;
            }
            pthread_mutex_unlock(&g->lock);
            return st;
        }

        // Whole-machine BM_GRAPH_HETERO: work-balanced DAG edge split
        // GPU intersects edges [0, split_e), 10-core NEON CPU intersects
        // [split_e, M) simultaneously with zero shared writes!
        const uint64_t key = hash_u64((uint64_t)dv.m, dv.total_work);
        const double frac =
            hetero_pick_frac_locked(g, GRAPH_OP_TRIANGLES, key, 0.55);
        const uint64_t target_w =
            (uint64_t)llround((double)dv.total_work * frac);
        uint32_t split_e =
            lower_bound_u64(dv.dag_work_prefix, dv.m + 1u, target_w);
        const uint32_t align_e = 64u;
        split_e = (split_e / align_e) * align_e;
        if (split_e < align_e) {
            split_e = align_e;
        }
        const uint32_t max_gpu = ((dv.m - align_e) / align_e) * align_e;
        if (split_e > max_gpu) {
            split_e = max_gpu;
        }

        const uint32_t n_short_gpu =
            lower_bound_u32(g->tc_short_host, g->tc_n_short, split_e);
        const uint32_t n_long_gpu =
            lower_bound_u32(g->tc_long_host, g->tc_n_long, split_e);

        id<MTLCommandBuffer> cb = [g->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&g->lock);
            return BM_ERR_METAL;
        }
        st = encode_triangles_prefix(g, cb, sc, n_short_gpu, n_long_gpu, nil,
                                     0u, sc->_state);
        if (st != BM_OK) {
            pthread_mutex_unlock(&g->lock);
            return st;
        }

        const int cal_wait =
            (info != NULL) ||
            (g->user_split_frac <= 0.0f &&
             g->hetero[GRAPH_OP_TRIANGLES].calls < 4u);
        const uint64_t sig = ++g->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:g->event value:sig];
        }
        const uint64_t t_submit = host_uptime_ns();
        [cb commit];

        uint64_t cpu_tris = 0ull;
        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_cpu_graph_triangles_slice(g->cpu, split_e, dv.m,
                                     g->hetero_cpu_threads, &cpu_tris);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        double gpu_ns = 0.0;
        bm_status gpu_st = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                if (ge > gs && gs > 0.0) {
                    gpu_ns = (ge - gs) * 1e9;
                }
            }
        } else {
            gpu_st = wait_event_spin(g, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        if (gpu_st == BM_OK) {
            const uint64_t gpu_tris = *(const uint64_t *)sc->_state.contents;
            const uint64_t total_tris = gpu_tris + cpu_tris;
            if (ob != nil) {
                *(uint64_t *)ob.contents = total_tris;
            }
            if (info != NULL) {
                info->total_triangles = total_tris;
                info->gpu_ns = gpu_ns;
            }
            const double gw = (double)dv.dag_work_prefix[split_e];
            const double cw = (double)(dv.total_work - dv.dag_work_prefix[split_e]);
            hetero_record_locked(g, GRAPH_OP_TRIANGLES, (double)dv.total_work,
                                 gw, cw, cb, t_submit, cpu_dur);
        }
        pthread_mutex_unlock(&g->lock);
        return gpu_st;
    }
}
