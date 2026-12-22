// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_TDA_H
#define BAREMETAL_TDA_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Topological Data Analysis (TDA) and persistent
// homology engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_tda.c), 20-core runtime-compiled Metal GPU (src/gpu_tda.m,
// MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (BM_TDA_HETERO), with zero Apple compute framework dependencies:
//   1. Batched Exact H0 Persistence via parallel Prim / Boruvka / Union-Find
//      Minimum Spanning Forest over batches of point clouds in R^D (D in
//      [1, 64]) or explicit sparse weighted edge lists, using exact elder-rule
//      component merging and deterministic lexicographic tie-breaking.
//   2. Single-Command-Buffer Vietoris-Rips Filtered Clique Complex & Exact F2
//      Combinatorial Boundary Assembly (d_1, d_2) with Macaulay combinatorial
//      indices and filtration-sorted global simplex order.
//   3. Ripser-Style Apparent-Pairs & Clearing F2 Persistent Homology Reduction
//      (H0 / H1 / H2) with parallel apparent-pair detection, top-down twist
//      clearing, and chunk-parallel exact F2 column elimination.
//   4. Single-Command-Buffer 2D & 3D Cubical Complex Lower-Star Discrete Morse
//      Persistence via Robins-Wood-Sheppard (2011) exact local gradient
//      pairing (ProcessLowerStars), critical-cell counts, and exact Morse
//      gradient / Alexander-dual persistence extraction.
//   5. Whole-Machine Persistence Vectorization: separable Gaussian Persistence
//      Images (linear, ramp, and arctan weights), top-K Persistence Landscapes,
//      and Betti Curves across batches of persistence diagrams.
//   6. Batched Exact Bottleneck (d_inf) and p-Wasserstein (p in {1, 2})
//      Persistence Diagram Distance Matrices using exact IEEE-754 bit-space
//      binary search + bitmask Hopcroft-Karp (d_inf) and reduced Jonker-
//      Volgenant linear assignment (W_1, W_2) with diagonal projections.
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_TDA_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics (total, aux, peak)
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY (scratch arena overflow)
//       words[4..7]  (uint32_t): primary exact counts (e.g. {V, E, F, 0},
//                                {beta0, beta1, beta2, beta3}, {c0..c3})
//       words[8..10] (uint32_t): finite persistence pair counts {h0, h1, h2}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = ARENA_OVF)

#define BM_TDA_MAX_THREADS 16u
#define BM_TDA_MAX_DIM 64u
#define BM_TDA_RIPS_MAX_VERTS 65535u
#define BM_TDA_CUBICAL_MIN_AXIS 2u
#define BM_TDA_CUBICAL_MAX_AXIS 512u
#define BM_TDA_PI_MAX_GRID 256u
#define BM_TDA_PL_MAX_LAYERS 16u
#define BM_TDA_PL_MAX_GRID 1024u
#define BM_TDA_DIST_MAX_BARS 256u
#define BM_TDA_SUMMARY_WORDS 12u

// Execution placement for bm_gpu_tda.
typedef enum bm_tda_mode {
    BM_TDA_AUTO = 0,
    BM_TDA_GPU = 1,
    BM_TDA_CPU = 2,
    BM_TDA_HETERO = 3
} bm_tda_mode;

// Input representation for batched H0 persistence.
typedef enum bm_tda_h0_input {
    BM_TDA_H0_POINTS = 0,
    BM_TDA_H0_EDGES = 1
} bm_tda_h0_input;

// Weighting function for Persistence Images in birth-persistence coordinates.
typedef enum bm_tda_weight_kind {
    BM_TDA_WEIGHT_LINEAR = 0,
    BM_TDA_WEIGHT_RAMP = 1,
    BM_TDA_WEIGHT_ARCTAN = 2
} bm_tda_weight_kind;

// Persistence diagram distance metric (L_inf ground distance on R^2, diagonal
// projection distance (death - birth) / 2).
typedef enum bm_tda_dist_metric {
    BM_TDA_DIST_BOTTLENECK = 0,
    BM_TDA_DIST_WASSERSTEIN_1 = 1,
    BM_TDA_DIST_WASSERSTEIN_2 = 2
} bm_tda_dist_metric;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_tda_buf {
    void *buf;
    size_t off;
} bm_tda_buf;

// 1. Batched exact H0 persistence parameters.
typedef struct bm_tda_h0_params {
    uint32_t batch;          // B >= 1 point clouds or graphs
    uint32_t n_points;       // N >= 2 vertices per cloud/graph
    uint32_t dim;            // D in [1, BM_TDA_MAX_DIM] for POINTS mode
    uint32_t n_edges;        // M >= 1 undirected edges per graph for EDGES mode
    bm_tda_h0_input input_kind;
    uint32_t use_max_radius; // 0 = full MST, 1 = filter edges with w <= max_radius
    float max_radius;        // >= 0.0f finite
    uint32_t threads;        // 0 = auto, <= BM_TDA_MAX_THREADS
    uint32_t flags;          // must be 0
} bm_tda_h0_params;

// 2. Vietoris-Rips filtered clique complex (1- and 2-simplices) parameters.
typedef struct bm_tda_rips_params {
    uint32_t n_points;  // N in [2, BM_TDA_RIPS_MAX_VERTS]
    uint32_t dim;       // D in [1, BM_TDA_MAX_DIM]
    float max_radius;   // >= 0.0f finite filtration threshold
    uint32_t max_edges; // >= 1 output capacity; true E > max_edges -> BM_ERR_RANGE
    uint32_t max_tris;  // 0 = 1-skeleton only; true F > max_tris -> BM_ERR_RANGE
    uint32_t threads;   // 0 = auto, <= BM_TDA_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_tda_rips_params;

// 3. Ripser-style F2 persistent homology boundary reduction parameters.
typedef struct bm_tda_ph_params {
    uint32_t n_verts;      // V >= 1
    uint32_t n_edges;      // E >= 0
    uint32_t n_tris;       // F >= 0 (requires E >= 3 if F > 0)
    uint32_t n_tets;       // T >= 0 (requires F >= 4 if T > 0)
    uint32_t max_h0_pairs; // capacity of h0_pairs_out when non-NULL
    uint32_t max_h1_pairs; // capacity of h1_pairs_out when non-NULL
    uint32_t max_h2_pairs; // capacity of h2_pairs_out when non-NULL
    uint32_t threads;      // 0 = auto, <= BM_TDA_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_tda_ph_params;

// 4. 2D/3D lower-star cubical discrete Morse persistence parameters.
// For 2D fields set nz = 1 and nx, ny in [2, 512]; for 3D volumes set
// nx, ny, nz in [2, 512]. Bars with (death - birth) > 0 (when min_persistence
// == 0.0f) or (death - birth) >= min_persistence (when > 0.0f) are emitted.
typedef struct bm_tda_cubical_params {
    uint32_t nx;           // in [2, BM_TDA_CUBICAL_MAX_AXIS]
    uint32_t ny;           // in [2, BM_TDA_CUBICAL_MAX_AXIS]
    uint32_t nz;           // 1 (2D) or in [2, BM_TDA_CUBICAL_MAX_AXIS] (3D)
    uint32_t max_h0_pairs; // capacity of h0_pairs_out when non-NULL
    uint32_t max_h1_pairs; // capacity of h1_pairs_out when non-NULL
    uint32_t max_h2_pairs; // capacity of h2_pairs_out when non-NULL (3D only)
    float min_persistence; // >= 0.0f finite persistence threshold
    uint32_t threads;      // 0 = auto, <= BM_TDA_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_tda_cubical_params;

// 5. Batched persistence vectorization parameters (PI, PL, and Betti curves).
typedef struct bm_tda_vec_params {
    uint32_t batch;              // B >= 1 persistence diagrams
    uint32_t max_bars;           // M >= 1 bar slots per diagram
    uint32_t pi_h;               // PI persistence rows (0 or [1, 256])
    uint32_t pi_w;               // PI birth columns (0 or [1, 256])
    float pi_b_min;              // PI birth lower bound
    float pi_b_max;              // PI birth upper bound (> pi_b_min if PI active)
    float pi_p_min;              // PI persistence lower bound
    float pi_p_max;              // PI persistence upper bound (> pi_p_min if PI active)
    float pi_sigma;              // Gaussian kernel width > 0 if PI active
    bm_tda_weight_kind pi_weight;
    float pi_weight_scale;       // > 0 for RAMP / ARCTAN, >= 0 for LINEAR
    uint32_t pl_layers;          // K top landscape layers (0 or [1, 16])
    uint32_t grid_n;             // M_grid samples for PL / Betti (0 or [1, 1024])
    float grid_min;              // filtration grid start
    float grid_max;              // filtration grid end (> grid_min if grid_n >= 2)
    uint32_t threads;            // 0 = auto, <= BM_TDA_MAX_THREADS
    uint32_t flags;              // must be 0
} bm_tda_vec_params;

// 6. Batched exact persistence diagram distance matrix parameters.
typedef struct bm_tda_dist_params {
    uint32_t batch;             // B >= 1 persistence diagrams
    uint32_t max_bars;          // M in [1, BM_TDA_DIST_MAX_BARS]
    bm_tda_dist_metric metric;  // BOTTLENECK, WASSERSTEIN_1, or WASSERSTEIN_2
    uint32_t threads;           // 0 = auto, <= BM_TDA_MAX_THREADS
    uint32_t flags;             // must be 0
} bm_tda_dist_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep steady-state MTLSharedEvent spin waits without timestamp
// readback overhead. Exact uint32_t counts are always populated even when
// output count buffers use MTLStorageModePrivate.
typedef struct bm_tda_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t counts[4];
    uint32_t pair_counts[3];
    uint32_t apparent_pairs;
    uint32_t cleared_cols;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_tda_info;

// ---------------------------------------------------------------------------
// Combinatorial Helpers & Parameter Validators
// ---------------------------------------------------------------------------

// Exact Macaulay colexicographic combinatorial indices for ordered simplices:
//   edge (i < j):       C(j, 2) + i
//   triangle (i < j < k): C(k, 3) + C(j, 2) + i
uint64_t bm_tda_macaulay_edge(uint32_t i, uint32_t j);
uint64_t bm_tda_macaulay_tri(uint32_t i, uint32_t j, uint32_t k);

bm_tda_vec_params bm_tda_vec_params_default(uint32_t batch, uint32_t max_bars);

bm_status bm_tda_h0_params_check(const bm_tda_h0_params *p);
bm_status bm_tda_rips_params_check(const bm_tda_rips_params *p);
bm_status bm_tda_ph_params_check(const bm_tda_ph_params *p);
bm_status bm_tda_cubical_params_check(const bm_tda_cubical_params *p);
bm_status bm_tda_vec_params_check(const bm_tda_vec_params *p);
bm_status bm_tda_dist_params_check(const bm_tda_dist_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_tda_h0_persistence_f32(
    const float *points, const uint32_t *edge_uv, const float *edge_w,
    float *death_out, uint32_t *beta0_out, float *total_pers_out,
    uint32_t *edges_out, const bm_tda_h0_params *params, bm_tda_info *info);

bm_status bm_cpu_tda_rips_build_f32(
    const float *points, uint32_t *counts_out, uint32_t *edge_bdy_out,
    float *edge_diam_out, uint64_t *edge_macaulay_out, uint32_t *tri_bdy_out,
    float *tri_diam_out, uint32_t *tri_verts_out, uint64_t *tri_macaulay_out,
    const bm_tda_rips_params *params, bm_tda_info *info);

bm_status bm_cpu_tda_ph_reduce_u32(
    const uint32_t *edge_bdy, const uint32_t *tri_bdy, const uint32_t *tet_bdy,
    uint32_t *betti_out, uint32_t *pair_counts_out, uint32_t *h0_pairs_out,
    uint32_t *h1_pairs_out, uint32_t *h2_pairs_out,
    const bm_tda_ph_params *params, bm_tda_info *info);

bm_status bm_cpu_tda_cubical_ph_f32(
    const float *field, uint32_t *crit_counts_out, uint32_t *pair_counts_out,
    float *h0_pairs_out, float *h1_pairs_out, float *h2_pairs_out,
    const bm_tda_cubical_params *params, bm_tda_info *info);

bm_status bm_cpu_tda_vectorize_f32(
    const float *diagrams, const uint32_t *bar_counts, float *pi_out,
    float *pl_out, uint32_t *betti_out, const bm_tda_vec_params *params,
    bm_tda_info *info);

bm_status bm_cpu_tda_diagram_dist_f32(
    const float *diagrams, const uint32_t *bar_counts, float *dist_out,
    const bm_tda_dist_params *params, bm_tda_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) TDA Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_tda bm_gpu_tda;

bm_status bm_gpu_tda_create(void *device, void *queue, bm_tda_mode mode,
                            bm_gpu_tda **out, char *message,
                            size_t message_size);
void bm_gpu_tda_free(bm_gpu_tda *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_TDA_HETERO splits, or restores
// adaptive shape-keyed calibration when gpu_frac == 0.0f. Values outside
// [0.0f, 1.0f) return BM_ERR_RANGE; non-finite values return BM_ERR_NONFINITE.
bm_status bm_gpu_tda_set_split(bm_gpu_tda *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, bounds, full M x M and
// M x N overlaps, PSO threadgroup/simdgroup invariants, and pre-allocate ALL
// scratch buffers (enforcing UINT32_MAX per-buffer & 4 GiB total caps) BEFORE
// opening [cb computeCommandEncoder]. Recycle scratch via a per-slot
// MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - h0_persistence_f32_encode: death_out (B*(N-1)*4 B),
//                                beta0_out (B*4 B),
//                                total_pers_out (B*4 B, optional),
//                                edges_out (B*(N-1)*8 B, optional),
//                                summary (48 B, optional)
//   - rips_build_f32_encode:     counts_out (12 B),
//                                edge_bdy_out (max_edges*8 B),
//                                edge_diam_out (max_edges*4 B),
//                                edge_macaulay_out (max_edges*8 B, optional),
//                                tri_bdy_out (max_tris*12 B, if max_tris>0),
//                                tri_diam_out (max_tris*4 B, optional),
//                                tri_verts_out (max_tris*12 B, optional),
//                                tri_macaulay_out (max_tris*8 B, optional),
//                                summary (48 B, optional)
//   - ph_reduce_u32_encode:      betti_out (12 B),
//                                pair_counts_out (12 B),
//                                h0_pairs_out (max_h0_pairs*8 B, optional),
//                                h1_pairs_out (max_h1_pairs*8 B, optional),
//                                h2_pairs_out (max_h2_pairs*8 B, optional),
//                                summary (48 B, optional)
//   - cubical_ph_f32_encode:     crit_counts_out (16 B),
//                                pair_counts_out (12 B),
//                                h0_pairs_out (max_h0_pairs*8 B, optional),
//                                h1_pairs_out (max_h1_pairs*8 B, optional),
//                                h2_pairs_out (max_h2_pairs*8 B, optional),
//                                summary (48 B, optional)
//   - vectorize_f32_encode:      pi_out (B*pi_h*pi_w*4 B, optional),
//                                pl_out (B*pl_layers*grid_n*4 B, optional),
//                                betti_out (B*grid_n*4 B, optional),
//                                summary (48 B, optional)
//   - diagram_dist_f32_encode:   dist_out (B*B*4 B),
//                                summary (48 B, optional)

bm_status bm_gpu_tda_h0_persistence_f32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf points, bm_tda_buf edge_uv,
    bm_tda_buf edge_w, bm_tda_buf death_out, bm_tda_buf beta0_out,
    bm_tda_buf total_pers_out, bm_tda_buf edges_out, bm_tda_buf summary,
    const bm_tda_h0_params *params);

bm_status bm_gpu_tda_rips_build_f32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf points, bm_tda_buf counts_out,
    bm_tda_buf edge_bdy_out, bm_tda_buf edge_diam_out,
    bm_tda_buf edge_macaulay_out, bm_tda_buf tri_bdy_out,
    bm_tda_buf tri_diam_out, bm_tda_buf tri_verts_out,
    bm_tda_buf tri_macaulay_out, bm_tda_buf summary,
    const bm_tda_rips_params *params);

bm_status bm_gpu_tda_ph_reduce_u32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf edge_bdy, bm_tda_buf tri_bdy,
    bm_tda_buf tet_bdy, bm_tda_buf betti_out, bm_tda_buf pair_counts_out,
    bm_tda_buf h0_pairs_out, bm_tda_buf h1_pairs_out, bm_tda_buf h2_pairs_out,
    bm_tda_buf summary, const bm_tda_ph_params *params);

bm_status bm_gpu_tda_cubical_ph_f32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf field, bm_tda_buf crit_counts_out,
    bm_tda_buf pair_counts_out, bm_tda_buf h0_pairs_out,
    bm_tda_buf h1_pairs_out, bm_tda_buf h2_pairs_out, bm_tda_buf summary,
    const bm_tda_cubical_params *params);

bm_status bm_gpu_tda_vectorize_f32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf diagrams, bm_tda_buf bar_counts,
    bm_tda_buf pi_out, bm_tda_buf pl_out, bm_tda_buf betti_out,
    bm_tda_buf summary, const bm_tda_vec_params *params);

bm_status bm_gpu_tda_diagram_dist_f32_encode(
    bm_gpu_tda *ctx, void *cb, bm_tda_buf diagrams, bm_tda_buf bar_counts,
    bm_tda_buf dist_out, bm_tda_buf summary, const bm_tda_dist_params *params);

// Synchronous operations honoring ctx's configured bm_tda_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_TDA_CPU and BM_TDA_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_TDA_GPU and BM_TDA_AUTO (routing to
// GPU even for 1-item inputs). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_tda_h0_persistence_f32(
    bm_gpu_tda *ctx, bm_tda_buf points, bm_tda_buf edge_uv, bm_tda_buf edge_w,
    bm_tda_buf death_out, bm_tda_buf beta0_out, bm_tda_buf total_pers_out,
    bm_tda_buf edges_out, const bm_tda_h0_params *params, bm_tda_info *info);

bm_status bm_gpu_tda_rips_build_f32(
    bm_gpu_tda *ctx, bm_tda_buf points, bm_tda_buf counts_out,
    bm_tda_buf edge_bdy_out, bm_tda_buf edge_diam_out,
    bm_tda_buf edge_macaulay_out, bm_tda_buf tri_bdy_out,
    bm_tda_buf tri_diam_out, bm_tda_buf tri_verts_out,
    bm_tda_buf tri_macaulay_out, const bm_tda_rips_params *params,
    bm_tda_info *info);

bm_status bm_gpu_tda_ph_reduce_u32(
    bm_gpu_tda *ctx, bm_tda_buf edge_bdy, bm_tda_buf tri_bdy,
    bm_tda_buf tet_bdy, bm_tda_buf betti_out, bm_tda_buf pair_counts_out,
    bm_tda_buf h0_pairs_out, bm_tda_buf h1_pairs_out, bm_tda_buf h2_pairs_out,
    const bm_tda_ph_params *params, bm_tda_info *info);

bm_status bm_gpu_tda_cubical_ph_f32(
    bm_gpu_tda *ctx, bm_tda_buf field, bm_tda_buf crit_counts_out,
    bm_tda_buf pair_counts_out, bm_tda_buf h0_pairs_out,
    bm_tda_buf h1_pairs_out, bm_tda_buf h2_pairs_out,
    const bm_tda_cubical_params *params, bm_tda_info *info);

bm_status bm_gpu_tda_vectorize_f32(
    bm_gpu_tda *ctx, bm_tda_buf diagrams, bm_tda_buf bar_counts,
    bm_tda_buf pi_out, bm_tda_buf pl_out, bm_tda_buf betti_out,
    const bm_tda_vec_params *params, bm_tda_info *info);

bm_status bm_gpu_tda_diagram_dist_f32(
    bm_gpu_tda *ctx, bm_tda_buf diagrams, bm_tda_buf bar_counts,
    bm_tda_buf dist_out, const bm_tda_dist_params *params, bm_tda_info *info);

#ifdef __cplusplus
}
#endif

#endif
