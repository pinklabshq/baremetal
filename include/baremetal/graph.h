// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GRAPH_H
#define BAREMETAL_GRAPH_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine parallel graph analytics and shortest-path engine over CSR
// graphs across 10-core normal-mode ARM64 NEON CPU, Metal GPU
// (MTLMathModeSafe), and unified-memory heterogeneous execution:
//   - Direction-optimizing Beamer Push-Pull Breadth-First Search (BFS).
//   - Work-efficient non-negative float32 Single-Source Shortest Paths (SSSP)
//     via multi-core Delta-Stepping (CPU) and batched frontier relaxation (GPU).
//   - Fused multi-iteration PageRank with exact dangling-node mass conservation
//     and NNZ-balanced whole-machine GPU + CPU execution.
//   - Lock-free Afforest / Shiloach-Vishkin Connected Components normalized to
//     each component's canonical minimum vertex ID.
//   - Exact degree-ordered DAG Triangle Counting with NEON 4x4 merge-path
//     intersection, SIMDgroup GPU binary search, and work-balanced hetero split.

#define BM_GRAPH_DIST_INF 0x7fffffff
#define BM_GRAPH_NO_PARENT (-1)
#define BM_GRAPH_MAX_THREADS 16u
#define BM_GRAPH_MAX_BATCH_K 64u

// Execution placement for bm_gpu_graph.
typedef enum bm_graph_mode {
    BM_GRAPH_AUTO = 0,
    BM_GRAPH_GPU = 1,
    BM_GRAPH_CPU = 2,
    BM_GRAPH_HETERO = 3
} bm_graph_mode;

// Floating-point precision for PageRank rank vectors.
typedef enum bm_graph_dtype {
    BM_GRAPH_F32 = 0,
    BM_GRAPH_F64 = 1
} bm_graph_dtype;

// Graph topology flags for bm_graph_desc.flags.
enum {
    // Symmetric undirected CSR: every undirected edge {u, v} appears in both
    // u's and v's adjacency lists so incoming and outgoing adjacency coincide.
    BM_GRAPH_UNDIRECTED = 0u,
    // Directed CSR storing outgoing edges u -> v; incoming transpose CSR is
    // constructed automatically at graph creation for pull BFS and PageRank.
    BM_GRAPH_DIRECTED = 1u << 0,
    // Optional hint that the CSR is already free of self-loops and multi-edges.
    BM_GRAPH_SIMPLE = 1u << 1
};

// PageRank execution flags for bm_graph_pagerank_params.flags.
enum {
    // Run exactly max_iters power iterations without early L1 tolerance stop.
    BM_GRAPH_PR_FIXED_ITERS = 1u << 0
};

// Descriptor for a CSR graph with V = n_vertices (>= 1) vertices and
// E = n_edges (>= 0) directed CSR entries:
//   - row_ptr has V + 1 entries with row_ptr[0] == 0, non-decreasing, and
//     row_ptr[V] == E.
//   - col_idx has E entries in [0, V); may be NULL only when E == 0.
//   - weights (when has_weights != 0) has E finite non-negative float32 values;
//     must be NULL when has_weights == 0 (or ignored when E == 0).
typedef struct bm_graph_desc {
    uint32_t n_vertices;
    uint32_t n_edges;
    uint32_t flags;
    int has_weights;
} bm_graph_desc;

// Per-call BFS controls. Passing NULL selects defaults.
typedef struct bm_graph_bfs_params {
    // Beamer push-to-pull threshold alpha (0 selects 14).
    uint32_t alpha;
    // Beamer pull-to-push threshold beta (0 selects 24).
    uint32_t beta;
    // GPU single-command-buffer level batch depth (0 selects auto;
    // max BM_GRAPH_MAX_BATCH_K).
    uint32_t batch_k;
    // Reserved flags (must be 0).
    uint32_t flags;
} bm_graph_bfs_params;

// Post-BFS diagnostics returned when info != NULL.
typedef struct bm_graph_bfs_info {
    uint32_t max_depth;
    uint32_t visited;
    uint32_t push_levels;
    uint32_t pull_levels;
    double gpu_ns;
} bm_graph_bfs_info;

// Per-call SSSP controls. Passing NULL selects defaults.
typedef struct bm_graph_sssp_params {
    // CPU Delta-Stepping bucket width (<= 0.0f selects automatic width from
    // graph weights). Must be finite.
    float delta;
    // GPU single-command-buffer relaxation wave batch depth (0 selects auto;
    // max BM_GRAPH_MAX_BATCH_K).
    uint32_t batch_k;
    // Maximum relaxation waves (0 selects auto).
    uint32_t max_iters;
    // Reserved flags (must be 0).
    uint32_t flags;
} bm_graph_sssp_params;

// Post-SSSP diagnostics returned when info != NULL.
typedef struct bm_graph_sssp_info {
    uint32_t iters;
    uint32_t reached;
    double gpu_ns;
} bm_graph_sssp_info;

// Per-call PageRank controls. Passing NULL selects defaults: damping = 0.85,
// tol = 1e-6, max_iters = 100, dtype = BM_GRAPH_F32, batch_k = 0, flags = 0.
typedef struct bm_graph_pagerank_params {
    // Teleport damping factor in (0.0, 1.0); 0.0 selects 0.85.
    double damping;
    // L1 convergence tolerance ||r^{t+1} - r^t||_1 <= tol (>= 0.0); 0.0 selects
    // 1e-6.
    double tol;
    // Maximum power iterations (0 selects 100).
    uint32_t max_iters;
    // Rank element type: BM_GRAPH_F32 (CPU/GPU/HETERO) or BM_GRAPH_F64 (CPU).
    bm_graph_dtype dtype;
    // GPU single-command-buffer iteration batch depth (0 selects auto;
    // max BM_GRAPH_MAX_BATCH_K).
    uint32_t batch_k;
    // 0 or BM_GRAPH_PR_FIXED_ITERS.
    uint32_t flags;
} bm_graph_pagerank_params;

// Post-PageRank diagnostics returned when info != NULL.
typedef struct bm_graph_pagerank_info {
    uint32_t iters;
    double l1_diff;
    int converged;
    double gpu_ns;
} bm_graph_pagerank_info;

// Post-CC diagnostics returned when info != NULL.
typedef struct bm_graph_cc_info {
    uint32_t n_components;
    uint32_t iters;
    double gpu_ns;
} bm_graph_cc_info;

// Post-Triangle-Counting diagnostics returned when info != NULL.
typedef struct bm_graph_triangles_info {
    uint64_t total_triangles;
    double gpu_ns;
} bm_graph_triangles_info;

// Descriptor, CSR topology, and parameter validators.
bm_status bm_graph_desc_check(const bm_graph_desc *desc);
bm_status bm_graph_structure_check(const bm_graph_desc *desc,
                                   const uint32_t *row_ptr,
                                   const uint32_t *col_idx,
                                   const float *weights);
bm_status bm_graph_bfs_params_check(const bm_graph_bfs_params *params);
bm_status bm_graph_sssp_params_check(const bm_graph_sssp_params *params);
bm_status bm_graph_pagerank_params_check(const bm_graph_pagerank_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// ---------------------------------------------------------------------------

typedef struct bm_cpu_graph bm_cpu_graph;

// Builds a reusable CPU graph plan copying (row_ptr, col_idx, weights),
// precomputing out-degrees and (for directed graphs) the incoming transpose
// CSR. Caller arrays need not outlive creation. threads == 0 selects all
// performance cores; threads > BM_GRAPH_MAX_THREADS returns BM_ERR_RANGE.
// Leaves *out untouched on failure.
bm_status bm_cpu_graph_create(const bm_graph_desc *desc,
                              const uint32_t *row_ptr, const uint32_t *col_idx,
                              const float *weights, uint32_t threads,
                              bm_cpu_graph **out);

// Releases a CPU graph plan. NULL is a no-op.
void bm_cpu_graph_free(bm_cpu_graph *graph);

// Pre-builds the degree-ordered simple undirected DAG used by triangle
// counting. Safe to call multiple times or concurrently; also built lazily on
// first bm_cpu_graph_triangles call if omitted.
bm_status bm_cpu_graph_prepare_triangles(bm_cpu_graph *graph);

// Direction-optimizing Push-Pull BFS from source (< n_vertices). Writes exact
// unweighted distances to dist[0..V-1] (0 at source, BM_GRAPH_DIST_INF for
// unreachable) and, when parent != NULL, a valid shortest-path parent tree
// (parent[source] == (int32_t)source, BM_GRAPH_NO_PARENT for unreachable).
// dist and parent must not overlap. Thread-safe across concurrent callers.
bm_status bm_cpu_graph_bfs(bm_cpu_graph *graph, uint32_t source, int32_t *dist,
                           int32_t *parent, const bm_graph_bfs_params *params,
                           bm_graph_bfs_info *info);

// Multi-core Delta-Stepping SSSP from source (< n_vertices). Writes exact
// float32 shortest-path distances to dist[0..V-1] (0.0f at source, INFINITY
// for unreachable). Uses edge weights when graph has weights, or 1.0f per edge
// when unweighted. Thread-safe across concurrent callers.
bm_status bm_cpu_graph_sssp(bm_cpu_graph *graph, uint32_t source, float *dist,
                            const bm_graph_sssp_params *params,
                            bm_graph_sssp_info *info);

// Single-epoch spin-barrier fused PageRank over graph. Writes ranks[0..V-1]
// of params->dtype (default BM_GRAPH_F32) summing to 1.0 with exact dangling
// mass redistribution. Thread-safe across concurrent callers.
bm_status bm_cpu_graph_pagerank(bm_cpu_graph *graph, void *ranks,
                                const bm_graph_pagerank_params *params,
                                bm_graph_pagerank_info *info);

// Lock-free Afforest / Rem's Union-Find Connected Components. Writes canonical
// component labels comp[0..V-1] where comp[u] == min_{v in C(u)} v. Treats
// edges as undirected for weakly connected components on directed inputs.
// Thread-safe across concurrent callers.
bm_status bm_cpu_graph_cc(bm_cpu_graph *graph, uint32_t *comp,
                          bm_graph_cc_info *info);

// Exact undirected simple-graph Triangle Counting via degree-ordered DAG
// orientation and 10-core NEON 4x4 sorted-list intersection. Writes the exact
// 64-bit triangle count to *total_out (when non-NULL) and info->total_triangles
// (when non-NULL). Thread-safe across concurrent callers.
bm_status bm_cpu_graph_triangles(bm_cpu_graph *graph, uint64_t *total_out,
                                 bm_graph_triangles_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Graph Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_graph bm_gpu_graph;

// Creates a thread-safe Metal GPU / whole-machine graph plan. Either or both
// of device and queue may be NULL; passing both requires queue.device ==
// device. Compiles Metal shaders at runtime under MTLMathModeSafe, uploads
// immutable CSR/transpose structures and degree-adaptive PageRank buckets into
// private GPU memory, and builds the paired CPU plan when needed by mode.
bm_status bm_gpu_graph_create(void *device, void *queue, bm_graph_mode mode,
                              const bm_graph_desc *desc,
                              const uint32_t *row_ptr, const uint32_t *col_idx,
                              const float *weights, bm_gpu_graph **out,
                              char *message, size_t message_size);

// Releases all resources owned by graph. NULL is a no-op.
void bm_gpu_graph_free(bm_gpu_graph *graph);

// Overrides the GPU work fraction in (0, 1] for BM_GRAPH_HETERO splits, or
// restores automatic adaptive calibration when gpu_frac <= 0.
bm_status bm_gpu_graph_set_split(bm_gpu_graph *graph, float gpu_frac);

// Pre-builds the degree-ordered DAG and uploads private GPU triangle-counting
// buffers outside timed execution. Thread-safe and idempotent.
bm_status bm_gpu_graph_prepare_triangles(bm_gpu_graph *graph);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with element-aligned
// byte offsets (4-byte-aligned for int32/uint32/float32, 8-byte-aligned for
// uint64_t triangle count). Reject undersized, unaligned, wrong-device, or
// overlapping buffer ranges with BM_ERR_ARG, and reject BM_GRAPH_F64 PageRank
// with BM_ERR_UNSUPPORTED.
bm_status bm_gpu_graph_bfs_encode(bm_gpu_graph *graph, void *cb,
                                  uint32_t source, void *dist_buf,
                                  size_t dist_off, void *parent_buf,
                                  size_t parent_off,
                                  const bm_graph_bfs_params *params);

bm_status bm_gpu_graph_sssp_encode(bm_gpu_graph *graph, void *cb,
                                   uint32_t source, void *dist_buf,
                                   size_t dist_off,
                                   const bm_graph_sssp_params *params);

bm_status bm_gpu_graph_pagerank_encode(bm_gpu_graph *graph, void *cb,
                                       void *ranks_buf, size_t ranks_off,
                                       const bm_graph_pagerank_params *params);

bm_status bm_gpu_graph_cc_encode(bm_gpu_graph *graph, void *cb, void *comp_buf,
                                 size_t comp_off);

bm_status bm_gpu_graph_triangles_encode(bm_gpu_graph *graph, void *cb,
                                        void *count_buf, size_t count_off);

// Synchronous operations honoring graph's configured bm_graph_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_GRAPH_CPU and BM_GRAPH_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_GRAPH_GPU and BM_GRAPH_AUTO (routing
// to GPU, except BM_GRAPH_F64 PageRank which returns BM_ERR_UNSUPPORTED).
// Thread-safe across concurrent callers.
bm_status bm_gpu_graph_bfs(bm_gpu_graph *graph, uint32_t source, void *dist_buf,
                           void *parent_buf, const bm_graph_bfs_params *params,
                           bm_graph_bfs_info *info);

bm_status bm_gpu_graph_sssp(bm_gpu_graph *graph, uint32_t source,
                            void *dist_buf, const bm_graph_sssp_params *params,
                            bm_graph_sssp_info *info);

bm_status bm_gpu_graph_pagerank(bm_gpu_graph *graph, void *ranks_buf,
                                const bm_graph_pagerank_params *params,
                                bm_graph_pagerank_info *info);

bm_status bm_gpu_graph_cc(bm_gpu_graph *graph, void *comp_buf,
                          bm_graph_cc_info *info);

// count_buf (holding uint64_t at offset 0) may be NULL only when info != NULL.
bm_status bm_gpu_graph_triangles(bm_gpu_graph *graph, void *count_buf,
                                 bm_graph_triangles_info *info);

#ifdef __cplusplus
}
#endif

#endif
