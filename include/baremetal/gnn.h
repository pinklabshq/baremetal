// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GNN_H
#define BAREMETAL_GNN_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine sparse-dense graph neural network engine across the 10-core
// normal-mode NEON CPU (SME2 for the dense transforms), the runtime-compiled
// Metal GPU (MTLMathModeSafe), and concurrent unified-memory GPU + CPU
// execution, with no Apple compute framework underneath:
//   1. CSR message passing Y = A_norm X (SUM, MEAN, GCN_SYM, MAX, optional
//      edge weights) and the fused GraphSAGE layer
//      act(W_neigh AGG(X) + W_self X + b).
//   2. Fused multi-head GATv2 forward (online edge softmax, no [E, H, D]
//      tensor) and its analytical backward (dQ, dK, dV, da).
//   3. Segmented multi-head edge softmax over [E, H] logits and multi-head
//      SDDMM out[e, h] = scale * <Q[i, h, :], K[j, h, :]> on the edges only.
//   4. Deterministic segmented scatter-reduce (SUM, MEAN, MAX, MIN with
//      arg indices) and a multi-layer GCN / GraphSAGE / GATv2 pipeline.
//
// Graph convention: a CSR graph has n_dst destination rows and n_src source
// columns. Row i lists its in-edges e in [row_ptr[i], row_ptr[i + 1]); edge e
// carries a message from source j = col_idx[e] to destination i. deg(i) is
// the row length. Rows with deg(i) == 0 produce zeros (and lse = -inf).
//
// Feature tensors are dense row-major float32: X[n_src, F], Y[n_dst, F],
// Q[n_dst, H, D], K and V[n_src, H, D], per-edge tensors [E, H] or [E, F].
// Dense weights use the [f_out, f_in] row-major layout (y = x W^T).
//
// GCN_SYM scales edge e = (i <- j) by w_e / sqrt(deg(i) deg(j)) with
// unweighted row degrees, and needs n_src == n_dst; a factor with a zero
// degree is 0. MEAN divides the weighted sum by deg(i). MAX takes the largest
// weighted message per feature. GELU is the tanh form
// 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))).
//
// Every input value must be finite (BM_ERR_NONFINITE otherwise) and at most
// BM_GNN_MAX_ABS in magnitude (BM_ERR_RANGE otherwise); a result that
// overflows to a non-finite value returns BM_ERR_NONFINITE.

#define BM_GNN_MAX_THREADS 16u
#define BM_GNN_MAX_NODES (1u << 27)
#define BM_GNN_MAX_EDGES (1u << 30)
#define BM_GNN_MAX_FEAT 4096u
#define BM_GNN_MAX_DENSE_FEAT 1024u
#define BM_GNN_MAX_HEADS 16u
#define BM_GNN_MAX_HEAD_DIM 256u
#define BM_GNN_MAX_LAYERS 8u
#define BM_GNN_SUMMARY_FLOATS 4u
#define BM_GNN_MAX_ABS 1.0e15f
#define BM_GNN_ARG_NONE 0xFFFFFFFFu

// Rows longer than this many edges are split into segments of at most this
// many edges on the GPU, so a hub row never serializes on one simdgroup.
#define BM_GNN_HUB_DEGREE 256u

// bm_gnn_graph_create flags.
#define BM_GNN_GRAPH_TRANSPOSE (1u << 0) // build the transposed CSR
#define BM_GNN_GRAPH_PRIVATE (1u << 1)   // GPU-only private topology buffers

typedef enum bm_gnn_mode {
    BM_GNN_AUTO = 0,
    BM_GNN_GPU = 1,
    BM_GNN_CPU = 2,
    BM_GNN_HETERO = 3
} bm_gnn_mode;

typedef enum bm_gnn_agg {
    BM_GNN_AGG_SUM = 0,
    BM_GNN_AGG_MEAN = 1,
    BM_GNN_AGG_GCN_SYM = 2,
    BM_GNN_AGG_MAX = 3
} bm_gnn_agg;

typedef enum bm_gnn_reduce {
    BM_GNN_REDUCE_SUM = 0,
    BM_GNN_REDUCE_MEAN = 1,
    BM_GNN_REDUCE_MAX = 2,
    BM_GNN_REDUCE_MIN = 3
} bm_gnn_reduce;

typedef enum bm_gnn_act {
    BM_GNN_ACT_NONE = 0,
    BM_GNN_ACT_RELU = 1,
    BM_GNN_ACT_GELU = 2,
    BM_GNN_ACT_SILU = 3
} bm_gnn_act;

typedef enum bm_gnn_layer_kind {
    BM_GNN_LAYER_GCN = 0,
    BM_GNN_LAYER_SAGE = 1,
    BM_GNN_LAYER_GATV2 = 2
} bm_gnn_layer_kind;

// Y[n_dst, feat] = A_norm X with X[n_src, feat]. edge_w[E] is optional.
typedef struct bm_gnn_spmm_params {
    uint32_t feat;
    bm_gnn_agg agg;
    uint32_t threads; // CPU threads, 0 -> all performance cores
    uint32_t flags;   // must be 0
} bm_gnn_spmm_params;

// Y[n_dst, f_out] = act(W_neigh AGG(X) + W_self X[:n_dst] + bias) with
// X[n_src, f_in], W_neigh and W_self [f_out, f_in], optional bias[f_out].
// Needs n_dst <= n_src.
typedef struct bm_gnn_sage_params {
    uint32_t f_in;
    uint32_t f_out;
    bm_gnn_agg agg;
    bm_gnn_act act;
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_gnn_sage_params;

// GATv2 with e_ij^h = <a_h, LeakyReLU(Q[i,h,:] + K[j,h,:], neg_slope)>,
// alpha = softmax over the in-edges of i, out[i,h,:] = sum alpha V[j,h,:].
typedef struct bm_gnn_gat_params {
    uint32_t heads;
    uint32_t head_dim;
    float neg_slope; // finite, 0 <= neg_slope <= 1
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_gnn_gat_params;

// alpha[E, H] = per-row softmax of logits[E, H] for every head.
typedef struct bm_gnn_softmax_params {
    uint32_t heads;
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_gnn_softmax_params;

// out[e, h] = scale * <Q[i, h, :], K[j, h, :]> for every edge e = (i <- j).
typedef struct bm_gnn_sddmm_params {
    uint32_t heads;
    uint32_t head_dim;
    float scale; // finite, |scale| <= BM_GNN_MAX_ABS
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_gnn_sddmm_params;

// out[i, f] = reduce over e in row i of src[e, f] (src is [E, feat]). MAX and
// MIN may also write arg_out[i, f] = the edge index of the first selected
// element, BM_GNN_ARG_NONE for an empty row. SUM and MEAN take no arg_out.
typedef struct bm_gnn_scatter_params {
    uint32_t feat;
    bm_gnn_reduce reduce;
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_gnn_scatter_params;

// One layer of the multi-layer pipeline (square graphs, n_dst == n_src):
//   GCN:   h = (A_gcn X) W^T + b
//   SAGE:  h = W_neigh AGG(X) + W_self X + b
//   GATv2: q = X W_r^T, k = X W_l^T, h_i = sum_j alpha_ij k_j + b
// then h += X when residual, h = LayerNorm(h) * gamma + beta when
// layer_norm, and y = act(h). Packed weights per layer, in order:
//   GCN:   W[f_out, f_in], b[f_out]
//   SAGE:  W_neigh[f_out, f_in], W_self[f_out, f_in], b[f_out]
//   GATv2: W_l[f_out, f_in], W_r[f_out, f_in], a[f_out], b[f_out]
// followed by gamma[f_out], beta[f_out] when layer_norm is set.
// GATv2 splits f_out into heads of f_out / heads features.
typedef struct bm_gnn_layer_desc {
    bm_gnn_layer_kind kind;
    uint32_t f_in;
    uint32_t f_out;
    uint32_t heads;      // GATv2 only, else ignored
    bm_gnn_agg agg;      // SAGE only, else ignored
    bm_gnn_act act;
    uint32_t residual;   // 0 or 1 (needs f_in == f_out)
    uint32_t layer_norm; // 0 or 1
    float neg_slope;     // GATv2 only
} bm_gnn_layer_desc;

typedef struct bm_gnn_layer_params {
    uint32_t n_layers;
    bm_gnn_layer_desc layer[BM_GNN_MAX_LAYERS];
    float ln_eps; // > 0
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_gnn_layer_params;

typedef struct bm_gnn_graph_stats {
    uint32_t n_dst;
    uint32_t n_src;
    uint32_t n_edges;
    uint32_t max_degree;
    uint32_t isolated;
    uint32_t hub_rows;
    uint32_t hub_segments;
    uint32_t has_transpose;
    uint32_t is_private;
} bm_gnn_graph_stats;

// Optional diagnostics from the synchronous calls. Pass NULL in hot loops.
// SDDMM reports edges in the *_rows fields' place of rows.
typedef struct bm_gnn_info {
    uint32_t gpu_rows;
    uint32_t cpu_rows;
    uint64_t gpu_edges;
    uint64_t cpu_edges;
    uint32_t hub_rows;
    uint32_t hub_segments;
    double gpu_ns;
} bm_gnn_info;

// Pure validators.
bm_status bm_gnn_spmm_params_check(const bm_gnn_spmm_params *params);
bm_status bm_gnn_sage_params_check(const bm_gnn_sage_params *params);
bm_status bm_gnn_gat_params_check(const bm_gnn_gat_params *params);
bm_status bm_gnn_softmax_params_check(const bm_gnn_softmax_params *params);
bm_status bm_gnn_sddmm_params_check(const bm_gnn_sddmm_params *params);
bm_status bm_gnn_scatter_params_check(const bm_gnn_scatter_params *params);
bm_status bm_gnn_layer_params_check(const bm_gnn_layer_params *params);
// Packed weight floats for params, or 0 when params is invalid.
size_t bm_gnn_layer_weight_count(const bm_gnn_layer_params *params);

// ---------------------------------------------------------------------------
// Validated CSR graph
// ---------------------------------------------------------------------------

typedef struct bm_gnn_graph bm_gnn_graph;

// Copies and validates a CSR graph before any device buffer is created:
// BM_ERR_ARG for a NULL array, row_ptr[0] != 0, a decreasing row_ptr, or
// row_ptr[n_dst] != n_edges; BM_ERR_RANGE for n_dst or n_src outside
// [1, BM_GNN_MAX_NODES], n_edges past BM_GNN_MAX_EDGES, or a
// col_idx[e] >= n_src. col_idx may be NULL when n_edges == 0. device NULL
// gives a host-only graph for the CPU calls; a bridged id<MTLDevice> gives
// shared buffers usable by CPU, GPU, and HETERO, or private GPU-only buffers
// with BM_GNN_GRAPH_PRIVATE. BM_GNN_GRAPH_TRANSPOSE also builds the
// transposed CSR (in-edges of every source, rows ascending) that the GATv2
// backward needs. An immutable graph is safe to share across threads.
bm_status bm_gnn_graph_create(void *device, uint32_t n_dst, uint32_t n_src,
                              uint32_t n_edges, const uint32_t *row_ptr,
                              const uint32_t *col_idx, uint32_t flags,
                              bm_gnn_graph **out, char *message,
                              size_t message_size);

// Releases the graph. NULL is a no-op.
void bm_gnn_graph_free(bm_gnn_graph *graph);

bm_status bm_gnn_graph_stats_get(const bm_gnn_graph *graph,
                                 bm_gnn_graph_stats *out);

// ---------------------------------------------------------------------------
// CPU API (10 P-cores, normal-mode NEON; SME2 for dense transforms)
// Safe for concurrent callers sharing no output ranges. Private graphs are
// rejected with BM_ERR_ARG. Outputs may not overlap inputs or each other,
// except the exact in-place alpha == logits of the edge softmax.
// ---------------------------------------------------------------------------

bm_status bm_cpu_gnn_spmm_f32(const bm_gnn_graph *graph, const float *x,
                              const float *edge_w, float *y,
                              const bm_gnn_spmm_params *params);

bm_status bm_cpu_gnn_sage_f32(const bm_gnn_graph *graph, const float *x,
                              const float *edge_w, const float *w_neigh,
                              const float *w_self, const float *bias,
                              float *y, const bm_gnn_sage_params *params);

// lse_out[n_dst, H] and alpha_out[E, H] are optional.
bm_status bm_cpu_gnn_gatv2_fwd_f32(const bm_gnn_graph *graph, const float *q,
                                   const float *k, const float *v,
                                   const float *a, float *out, float *lse_out,
                                   float *alpha_out,
                                   const bm_gnn_gat_params *params);

// out and lse come from the forward. Needs a graph built with
// BM_GNN_GRAPH_TRANSPOSE. da[H, D] is overwritten.
bm_status bm_cpu_gnn_gatv2_bwd_f32(const bm_gnn_graph *graph, const float *q,
                                   const float *k, const float *v,
                                   const float *a, const float *out,
                                   const float *lse, const float *dout,
                                   float *dq, float *dk, float *dv, float *da,
                                   const bm_gnn_gat_params *params);

// lse_out[n_dst, H] is optional.
bm_status bm_cpu_gnn_edge_softmax_f32(const bm_gnn_graph *graph,
                                      const float *logits, float *alpha,
                                      float *lse_out,
                                      const bm_gnn_softmax_params *params);

bm_status bm_cpu_gnn_sddmm_f32(const bm_gnn_graph *graph, const float *q,
                               const float *k, float *out,
                               const bm_gnn_sddmm_params *params);

bm_status bm_cpu_gnn_scatter_f32(const bm_gnn_graph *graph, const float *src,
                                 float *out, uint32_t *arg_out,
                                 const bm_gnn_scatter_params *params);

bm_status bm_cpu_gnn_layer_f32(const bm_gnn_graph *graph, const float *x,
                               const float *weights, float *y,
                               const bm_gnn_layer_params *params);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine API
// (void * takes bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_gnn bm_gpu_gnn;

// Creates a thread-safe engine. device and queue may be NULL; both given
// requires queue.device == device. Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached library.
bm_status bm_gpu_gnn_create(void *device, void *queue, bm_gnn_mode mode,
                            bm_gpu_gnn **out, char *message,
                            size_t message_size);

void bm_gpu_gnn_free(bm_gpu_gnn *ctx);

// Fixes the BM_GNN_HETERO GPU share of the work in (0, 1), or restores the
// adaptive per-shape split when gpu_frac == 0. The adaptive mode also times
// the GPU alone and runs it instead of the split while it is faster.
bm_status bm_gpu_gnn_set_split(bm_gpu_gnn *ctx, float gpu_frac);

// Composable encoders onto the caller's command buffer. Buffers may be
// private or shared; offsets are 4-byte aligned; graph must be on ctx's
// device. Bounds, overlaps, and pipeline threadgroup limits are checked and
// all scratch is allocated before any encoder opens, and scratch recycles
// through a per-slot MTLSharedEvent pool with no completion handlers.
// summary_buf (optional, 16 bytes) receives
//   [0] destination rows, [1] edges, [2] non-finite outputs seen,
//   [3] 0 = BM_OK, 1 = BM_ERR_NONFINITE, 2 = BM_ERR_RANGE.
// Exact output bytes written (nothing past off + bytes is touched):
//   spmm:         y n_dst*F*4
//   sage:         y n_dst*f_out*4
//   gatv2_fwd:    out n_dst*H*D*4, lse n_dst*H*4, alpha E*H*4
//   gatv2_bwd:    dq n_dst*H*D*4, dk and dv n_src*H*D*4, da H*D*4
//   edge_softmax: alpha E*H*4, lse n_dst*H*4
//   sddmm:        out E*H*4
//   scatter:      out and arg n_dst*F*4
//   layer:        y n_dst*f_out(last)*4

bm_status bm_gpu_gnn_spmm_f32_encode(bm_gpu_gnn *ctx, void *cb,
                                     const bm_gnn_graph *graph, void *x_buf,
                                     size_t x_off, void *w_buf, size_t w_off,
                                     void *y_buf, size_t y_off,
                                     void *summary_buf, size_t summary_off,
                                     const bm_gnn_spmm_params *params);

bm_status bm_gpu_gnn_sage_f32_encode(
    bm_gpu_gnn *ctx, void *cb, const bm_gnn_graph *graph, void *x_buf,
    size_t x_off, void *w_buf, size_t w_off, void *wn_buf, size_t wn_off,
    void *ws_buf, size_t ws_off, void *b_buf, size_t b_off, void *y_buf,
    size_t y_off, void *summary_buf, size_t summary_off,
    const bm_gnn_sage_params *params);

bm_status bm_gpu_gnn_gatv2_fwd_f32_encode(
    bm_gpu_gnn *ctx, void *cb, const bm_gnn_graph *graph, void *q_buf,
    size_t q_off, void *k_buf, size_t k_off, void *v_buf, size_t v_off,
    void *a_buf, size_t a_off, void *out_buf, size_t out_off, void *lse_buf,
    size_t lse_off, void *alpha_buf, size_t alpha_off, void *summary_buf,
    size_t summary_off, const bm_gnn_gat_params *params);

bm_status bm_gpu_gnn_gatv2_bwd_f32_encode(
    bm_gpu_gnn *ctx, void *cb, const bm_gnn_graph *graph, void *q_buf,
    size_t q_off, void *k_buf, size_t k_off, void *v_buf, size_t v_off,
    void *a_buf, size_t a_off, void *out_buf, size_t out_off, void *lse_buf,
    size_t lse_off, void *dout_buf, size_t dout_off, void *dq_buf,
    size_t dq_off, void *dk_buf, size_t dk_off, void *dv_buf, size_t dv_off,
    void *da_buf, size_t da_off, void *summary_buf, size_t summary_off,
    const bm_gnn_gat_params *params);

bm_status bm_gpu_gnn_edge_softmax_f32_encode(
    bm_gpu_gnn *ctx, void *cb, const bm_gnn_graph *graph, void *logits_buf,
    size_t logits_off, void *alpha_buf, size_t alpha_off, void *lse_buf,
    size_t lse_off, void *summary_buf, size_t summary_off,
    const bm_gnn_softmax_params *params);

bm_status bm_gpu_gnn_sddmm_f32_encode(bm_gpu_gnn *ctx, void *cb,
                                      const bm_gnn_graph *graph, void *q_buf,
                                      size_t q_off, void *k_buf, size_t k_off,
                                      void *out_buf, size_t out_off,
                                      void *summary_buf, size_t summary_off,
                                      const bm_gnn_sddmm_params *params);

bm_status bm_gpu_gnn_scatter_f32_encode(
    bm_gpu_gnn *ctx, void *cb, const bm_gnn_graph *graph, void *src_buf,
    size_t src_off, void *out_buf, size_t out_off, void *arg_buf,
    size_t arg_off, void *summary_buf, size_t summary_off,
    const bm_gnn_scatter_params *params);

bm_status bm_gpu_gnn_layer_f32_encode(bm_gpu_gnn *ctx, void *cb,
                                      const bm_gnn_graph *graph, void *x_buf,
                                      size_t x_off, void *w_buf, size_t w_off,
                                      void *y_buf, size_t y_off,
                                      void *summary_buf, size_t summary_off,
                                      const bm_gnn_layer_params *params);

// Synchronous calls in ctx's mode. BM_GNN_CPU and BM_GNN_HETERO reject a
// private buffer or private graph in any active slot with BM_ERR_ARG;
// BM_GNN_GPU and BM_GNN_AUTO run private buffers on the GPU at every shape.
// BM_GNN_HETERO splits destination rows (edges for SDDMM) at an edge-weighted
// point aligned so GPU and CPU outputs share no 128-byte line.

bm_status bm_gpu_gnn_spmm_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *graph,
                              void *x_buf, void *w_buf, void *y_buf,
                              const bm_gnn_spmm_params *params,
                              bm_gnn_info *info);

bm_status bm_gpu_gnn_sage_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *graph,
                              void *x_buf, void *w_buf, void *wn_buf,
                              void *ws_buf, void *b_buf, void *y_buf,
                              const bm_gnn_sage_params *params,
                              bm_gnn_info *info);

bm_status bm_gpu_gnn_gatv2_fwd_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *graph,
                                   void *q_buf, void *k_buf, void *v_buf,
                                   void *a_buf, void *out_buf, void *lse_buf,
                                   void *alpha_buf,
                                   const bm_gnn_gat_params *params,
                                   bm_gnn_info *info);

bm_status bm_gpu_gnn_gatv2_bwd_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *graph,
                                   void *q_buf, void *k_buf, void *v_buf,
                                   void *a_buf, void *out_buf, void *lse_buf,
                                   void *dout_buf, void *dq_buf, void *dk_buf,
                                   void *dv_buf, void *da_buf,
                                   const bm_gnn_gat_params *params,
                                   bm_gnn_info *info);

bm_status bm_gpu_gnn_edge_softmax_f32(bm_gpu_gnn *ctx,
                                      const bm_gnn_graph *graph,
                                      void *logits_buf, void *alpha_buf,
                                      void *lse_buf,
                                      const bm_gnn_softmax_params *params,
                                      bm_gnn_info *info);

bm_status bm_gpu_gnn_sddmm_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *graph,
                               void *q_buf, void *k_buf, void *out_buf,
                               const bm_gnn_sddmm_params *params,
                               bm_gnn_info *info);

bm_status bm_gpu_gnn_scatter_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *graph,
                                 void *src_buf, void *out_buf, void *arg_buf,
                                 const bm_gnn_scatter_params *params,
                                 bm_gnn_info *info);

bm_status bm_gpu_gnn_layer_f32(bm_gpu_gnn *ctx, const bm_gnn_graph *graph,
                               void *x_buf, void *w_buf, void *y_buf,
                               const bm_gnn_layer_params *params,
                               bm_gnn_info *info);

#ifdef __cplusplus
}
#endif

#endif
