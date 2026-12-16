// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GBDT_H
#define BAREMETAL_GBDT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Histogram Gradient-Boosted Decision Tree (GBDT)
// training and batched tree-ensemble inference engine across 10-core normal-
// mode ARM64 NEON CPU, runtime-compiled Metal GPU (MTLMathModeSafe), and
// unified-memory concurrent GPU + CPU execution:
//   1. Exact columnar 8-bit quantile feature binning (up to 255 finite bins
//      plus reserved bin 255 for NaN / missing values) with row-major float32
//      X[N x F] -> coalesced feature-major uint8_t X_bin_col[F x N] (and
//      optional row-major uint8_t X_bin_row[N x F]) quantization.
//   2. Zero-global-atomic 256-bin (sum_g, sum_h, count) gradient/hessian
//      histogram construction (root contiguous fast path and indexed active
//      sample subsets) plus exact sibling histogram subtraction
//      (H_large = H_parent - H_small).
//   3. Exact XGBoost / LightGBM regularized best-split finder (L2 lambda,
//      L1 alpha soft-thresholding, min_child_weight, min_child_samples,
//      min_split_gain gamma, optimal missing-value default-left vs default-
//      right routing, deterministic tie-breaking) and order-preserving 2-way
//      sample partitioning.
//   4. End-to-end multi-tree histogram GBDT trainer for L2 squared-error
//      regression and binary logistic cross-entropy with learning rate eta,
//      colsample_bytree / feature masks, and sibling histogram subtraction.
//   5. High-throughput batched tree-ensemble inference over both general trees
//      and compact flat level-order trees with optional logistic sigmoid.

#define BM_GBDT_MAX_THREADS 16u
#define BM_GBDT_MAX_BINS 256u
#define BM_GBDT_MAX_FINITE_BINS 255u
#define BM_GBDT_MISSING_BIN 255u
#define BM_GBDT_EDGE_STRIDE 256u
#define BM_GBDT_MAX_DEPTH 12u

// Documented output element byte sizes for composable _encode APIs:
//   - quantize_f32_encode:    F * N bytes at x_bin_col_off (if non-NULL),
//                             N * F bytes at x_bin_row_off (if non-NULL)
//   - hist_f32_encode:        F * 256 * 16 bytes at hist_out_off
//   - hist_sub_f32_encode:    F * 256 * 16 bytes at hist_out_off
//   - find_splits_f32_encode: n_nodes * 32 bytes at splits_out_off
//   - partition_encode:       n_active * 4 bytes at out_idx_off,
//                             4 bytes at n_left_out_off
//   - predict_f32_encode:     n_samples * 4 bytes at pred_out_off
#define BM_GBDT_HIST_BIN_BYTES 16u
#define BM_GBDT_SPLIT_RESULT_BYTES 32u
#define BM_GBDT_PART_COUNT_BYTES 4u

// Execution placement for bm_gpu_gbdt.
typedef enum bm_gbdt_mode {
    BM_GBDT_AUTO = 0,
    BM_GBDT_GPU = 1,
    BM_GBDT_CPU = 2,
    BM_GBDT_HETERO = 3
} bm_gbdt_mode;

// Training objective function.
//   - BM_GBDT_OBJ_L2:       loss = 0.5 * (pred - y)^2,
//                           g = pred - y, h = 1.0
//   - BM_GBDT_OBJ_LOGISTIC: p = 1 / (1 + exp(-pred)),
//                           loss = -(y*log(p) + (1-y)*log(1-p)),
//                           g = p - y, h = p * (1 - p)
typedef enum bm_gbdt_objective {
    BM_GBDT_OBJ_L2 = 0,
    BM_GBDT_OBJ_LOGISTIC = 1
} bm_gbdt_objective;

// Per-call CPU threading / flags controls. Passing NULL selects defaults
// (threads = 0 = all performance cores, flags = 0). threads >
// BM_GBDT_MAX_THREADS returns BM_ERR_RANGE.
typedef struct bm_gbdt_params {
    uint32_t threads;
    uint32_t flags;
} bm_gbdt_params;

// Optional diagnostics populated by synchronous bm_gpu_gbdt_* calls when
// info != NULL. Pass NULL on hot GPU paths to keep steady-state shared-event
// spin waits without timestamp readbacks.
typedef struct bm_gbdt_info {
    double gpu_ns;
    uint64_t bytes_in;
    uint64_t bytes_out;
} bm_gbdt_info;

// ---------------------------------------------------------------------------
// 1. Exact Columnar 8-Bit Quantile Feature Binning
// ---------------------------------------------------------------------------
// edges has layout [n_features, BM_GBDT_EDGE_STRIDE] float32 (1024 B/feature).
// For feature f with nb = n_bins[f] in [1, 255], edges[f*256 + 0 .. nb-2]
// store strictly ascending upper-bound bin thresholds and entries [nb-1 .. 255]
// are padded with +INFINITY. Quantization maps:
//   - isnan(x)       -> bin 255 (BM_GBDT_MISSING_BIN)
//   - non-NaN x      -> smallest b in [0, nb - 1] with x <= edges[f*256 + b]
//                       (or nb - 1 when x > edges[f*256 + nb - 2]).

typedef struct bm_gbdt_fit_bins_desc {
    uint32_t n_samples;
    uint32_t n_features;
    uint32_t max_bins; // 1 .. BM_GBDT_MAX_FINITE_BINS (255)
    uint32_t flags;    // must be 0
} bm_gbdt_fit_bins_desc;

typedef struct bm_gbdt_quantize_desc {
    uint32_t n_samples;
    uint32_t n_features;
    uint32_t flags; // must be 0
} bm_gbdt_quantize_desc;

// ---------------------------------------------------------------------------
// 2. 256-Bin Gradient/Hessian Histogram & Sibling Subtraction
// ---------------------------------------------------------------------------
// One 16-byte histogram bin; each feature occupies 256 * 16 = 4096 bytes
// (exact multiple of 128 B cache lines).

typedef struct bm_gbdt_hist_bin {
    float sum_g;
    float sum_h;
    uint32_t count;
    uint32_t reserved;
} bm_gbdt_hist_bin;

typedef struct bm_gbdt_hist_desc {
    uint32_t n_samples;  // total rows N (feature stride in X_bin_col)
    uint32_t n_features; // total features F
    uint32_t n_active;   // active rows in sample_idx (must == N if idx == NULL)
    uint32_t flags;      // must be 0
} bm_gbdt_hist_desc;

// ---------------------------------------------------------------------------
// 3. Regularized Best-Split Finder & Parallel Sample Partitioning
// ---------------------------------------------------------------------------
// Regularized leaf score and optimal weight (exact XGBoost / LightGBM):
//   soft(G, alpha) = (G > alpha) ? (G - alpha) : ((G < -alpha) ? (G + alpha) : 0)
//   w*(G, H)       = -soft(G, alpha) / (H + lambda)      (0 if H + lambda <= 0)
//   score(G, H)    = 0.5 * soft(G, alpha)^2 / (H + lambda)
//   gain(L, R, P)  = score(L) + score(R) - score(P) - min_split_gain
// Deterministic tie-breaking: strictly larger gain wins; ties break by lowest
// feature id, then lowest bin id, then default_left == 1 before 0.

typedef struct bm_gbdt_split_desc {
    uint32_t n_nodes;           // >= 1 batched tree nodes
    uint32_t n_features;        // >= 1
    float reg_lambda;           // >= 0.0f
    float reg_alpha;            // >= 0.0f
    float min_child_weight;     // >= 0.0f
    float min_split_gain;       // >= 0.0f (gamma)
    uint32_t min_child_samples; // >= 1u
    uint32_t flags;             // must be 0
} bm_gbdt_split_desc;

typedef struct bm_gbdt_split_result {
    int32_t feature;       // best feature in [0, F), or -1 if leaf
    uint32_t bin;          // best split bin in [0, 254] (0 if leaf)
    uint32_t default_left; // 1 = NaN goes left, 0 = NaN goes right
    uint32_t valid;        // 1 = valid split found, 0 = no split
    float gain;            // best net gain (> 0 if valid, else 0.0f)
    float left_weight;     // raw w*(G_L, H_L) (before learning_rate)
    float right_weight;    // raw w*(G_R, H_R) (before learning_rate)
    float parent_weight;   // raw w*(G_P, H_P) (before learning_rate)
} bm_gbdt_split_result;

typedef struct bm_gbdt_part_desc {
    uint32_t n_samples;    // total N (row stride in feature-major X_bin_col)
    uint32_t n_features;   // total F
    uint32_t n_active;     // elements in in_idx / out_idx
    uint32_t feature;      // split feature in [0, F)
    uint32_t split_bin;    // split bin in [0, 254]
    uint32_t default_left; // 0 or 1
} bm_gbdt_part_desc;

// ---------------------------------------------------------------------------
// 4. End-to-End Multi-Tree Histogram GBDT Trainer & Model Representation
// ---------------------------------------------------------------------------
// In bm_gbdt_model, leaf_value[u] already incorporates learning_rate, so
// inference computes raw_pred(x) = base_score + sum_{t=0..n_trees-1} tree_t(x).
// When is_level_order != 0, every tree has (1u << (max_depth + 1)) - 1 nodes
// in heap layout (left = 2*u + 1, right = 2*u + 2 for internal nodes; -1 for
// leaves). General trees (is_level_order == 0) may use arbitrary valid
// tree-local left_child / right_child indices within each tree's node slice.

typedef struct bm_gbdt_train_desc {
    uint32_t n_samples;
    uint32_t n_features;
    uint32_t n_trees;
    uint32_t max_depth; // 1 .. BM_GBDT_MAX_DEPTH (12)
    bm_gbdt_objective objective;
    float learning_rate;        // > 0.0f
    float reg_lambda;           // >= 0.0f
    float reg_alpha;            // >= 0.0f
    float min_child_weight;     // >= 0.0f
    float min_split_gain;       // >= 0.0f
    uint32_t min_child_samples; // >= 1u
    float colsample_bytree;     // (0.0f, 1.0f]; 0.0f means 1.0f
    uint64_t seed;              // deterministic seed for colsample_bytree
    uint32_t flags;             // must be 0
} bm_gbdt_train_desc;

typedef struct bm_gbdt_model {
    uint32_t n_trees;
    uint32_t n_features;
    uint32_t max_depth;
    uint32_t total_nodes;
    bm_gbdt_objective objective;
    float base_score;
    float learning_rate;
    double train_loss;
    uint32_t is_level_order;
    uint32_t *tree_offsets;  // [n_trees + 1]
    int32_t *split_feature;  // [total_nodes]: [0, F) or -1 for leaf
    uint8_t *split_bin;      // [total_nodes]: 0..254
    uint8_t *default_left;   // [total_nodes]: 0 or 1
    float *split_threshold;  // [total_nodes]: float32 threshold
    int32_t *left_child;     // [total_nodes]: tree-local child idx or -1
    int32_t *right_child;    // [total_nodes]: tree-local child idx or -1
    float *leaf_value;       // [total_nodes]: scaled leaf weight
} bm_gbdt_model;

// ---------------------------------------------------------------------------
// 5. Batched Tree-Ensemble Inference Descriptor
// ---------------------------------------------------------------------------

typedef struct bm_gbdt_predict_desc {
    uint32_t n_samples;
    uint32_t n_features;
    uint32_t apply_sigmoid; // 0 = raw margin, 1 = 1 / (1 + exp(-raw))
    uint32_t flags;         // must be 0
} bm_gbdt_predict_desc;

// Pure descriptor, sizing, validation, and model packing helpers.
bm_status bm_gbdt_params_check(const bm_gbdt_params *params);
bm_status bm_gbdt_fit_bins_desc_check(const bm_gbdt_fit_bins_desc *desc);
bm_status bm_gbdt_quantize_desc_check(const bm_gbdt_quantize_desc *desc);
bm_status bm_gbdt_hist_desc_check(const bm_gbdt_hist_desc *desc);
bm_status bm_gbdt_split_desc_check(const bm_gbdt_split_desc *desc);
bm_status bm_gbdt_part_desc_check(const bm_gbdt_part_desc *desc);
bm_status bm_gbdt_train_desc_check(const bm_gbdt_train_desc *desc);
bm_status bm_gbdt_predict_desc_check(const bm_gbdt_predict_desc *desc);
bm_status bm_gbdt_model_check(const bm_gbdt_model *model);
void bm_gbdt_model_free(bm_gbdt_model *model);

// Exact byte size of compact device-ready packed forest buffer (0 if invalid).
size_t bm_gbdt_packed_model_bytes(const bm_gbdt_model *model);

// Packs a validated bm_gbdt_model into dst[0..dst_bytes) for zero-overhead GPU
// and composable _encode inference.
bm_status bm_gbdt_pack_model(const bm_gbdt_model *model, void *dst,
                             size_t dst_bytes);

// Exact byte size of feature histograms (n_nodes * n_features * 256 * 16 B,
// or 0 on overflow / invalid args).
size_t bm_gbdt_hist_bytes(uint32_t n_nodes, uint32_t n_features);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Safe for concurrent callers sharing no mutable output ranges.
// ---------------------------------------------------------------------------

// Fits exact sorted quantile bin edges[F * 256] and n_bins[F] from row-major
// float32 x[N * F]. NaN values are excluded from edge fitting and map to bin
// 255 during quantization.
bm_status bm_cpu_gbdt_fit_bins_f32(const bm_gbdt_fit_bins_desc *desc,
                                   const float *x, float *edges_out,
                                   uint32_t *n_bins_out,
                                   const bm_gbdt_params *params);

// Quantizes row-major float32 x[N * F] using edges[F * 256] and n_bins[F]
// into feature-major uint8_t x_bin_col[F * N] (optional) and/or row-major
// uint8_t x_bin_row[N * F] (optional). At least one output must be non-NULL.
bm_status bm_cpu_gbdt_quantize_f32(const bm_gbdt_quantize_desc *desc,
                                   const float *x, const float *edges,
                                   const uint32_t *n_bins, uint8_t *x_bin_col,
                                   uint8_t *x_bin_row,
                                   const bm_gbdt_params *params);

// Builds exact 256-bin (sum_g, sum_h, count) histograms across all F features
// into hist_out[F * 256] using double accumulation. sample_idx may be NULL
// only when desc->n_active == desc->n_samples (contiguous [0..N) fast path).
bm_status bm_cpu_gbdt_hist_f32(const bm_gbdt_hist_desc *desc,
                               const uint8_t *x_bin_col, const float *grad,
                               const float *hess, const uint32_t *sample_idx,
                               bm_gbdt_hist_bin *hist_out,
                               const bm_gbdt_params *params);

// Computes exact sibling histogram subtraction:
//   hist_out[i] = hist_parent[i] - hist_small[i]
// across n_features * 256 bins. Supports exact in-place aliasing of hist_out
// with hist_parent or hist_small; rejects partial overlap.
bm_status bm_cpu_gbdt_hist_sub_f32(uint32_t n_features,
                                   const bm_gbdt_hist_bin *hist_parent,
                                   const bm_gbdt_hist_bin *hist_small,
                                   bm_gbdt_hist_bin *hist_out,
                                   const bm_gbdt_params *params);

// Evaluates exact regularized split gain across all F features and 255
// candidate thresholds (plus optimal missing-value default-left vs default-
// right routing) for desc->n_nodes batched nodes. feature_mask[F] may be NULL.
bm_status bm_cpu_gbdt_find_splits_f32(const bm_gbdt_split_desc *desc,
                                      const bm_gbdt_hist_bin *hist,
                                      const uint8_t *feature_mask,
                                      bm_gbdt_split_result *splits_out,
                                      const bm_gbdt_params *params);

// Order-preserving 2-way sample partition of in_idx[0..n_active) (or [0..N)
// when in_idx == NULL and n_active == n_samples) into out_idx[0..n_left)
// (left) and out_idx[n_left..n_active) (right). Supports exact in-place
// (out_idx == in_idx) or disjoint buffers; rejects partial overlap.
bm_status bm_cpu_gbdt_partition(const bm_gbdt_part_desc *desc,
                                const uint8_t *x_bin_col,
                                const uint32_t *in_idx, uint32_t *out_idx,
                                uint32_t *n_left_out,
                                const bm_gbdt_params *params);

// Trains a complete n_trees histogram GBDT model on feature-major
// x_bin_col[F * N] and labels y[N]. edges[F * 256] (optional; populates
// split_threshold for raw float32 inference), feature_mask[F] (optional), and
// pred_out[N] (optional final raw predictions) may be NULL. Caller frees
// *model_out with bm_gbdt_model_free().
bm_status bm_cpu_gbdt_train_f32(const bm_gbdt_train_desc *desc,
                                const uint8_t *x_bin_col, const float *edges,
                                const float *y, const uint8_t *feature_mask,
                                bm_gbdt_model *model_out, float *pred_out,
                                const bm_gbdt_params *params);

// Evaluates a trained general or flat level-order bm_gbdt_model on row-major
// float32 x[N * F], writing pred_out[N] (raw margin or logistic sigmoid).
bm_status bm_cpu_gbdt_predict_f32(const bm_gbdt_predict_desc *desc,
                                  const bm_gbdt_model *model, const float *x,
                                  float *pred_out,
                                  const bm_gbdt_params *params);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) GBDT Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_gbdt bm_gpu_gbdt;

// Creates a thread-safe Metal GPU / whole-machine GBDT engine. Either or both
// of device and queue may be NULL; passing both requires queue.device ==
// device. Compiles Metal shaders at runtime under MTLMathModeSafe into a
// per-device cached MTLLibrary.
bm_status bm_gpu_gbdt_create(void *device, void *queue, bm_gbdt_mode mode,
                             bm_gpu_gbdt **out, char *message,
                             size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. Accepts NULL.
void bm_gpu_gbdt_free(bm_gpu_gbdt *ctx);

// Configures the GPU work fraction for BM_GBDT_HETERO: gpu_frac in (0.0f, 1.0f)
// pins the split ratio, gpu_frac == 0.0f restores automatic adaptive balancing,
// and any non-finite or out-of-range value returns BM_ERR_ARG.
bm_status bm_gpu_gbdt_set_split(bm_gpu_gbdt *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with natural byte-
// offset alignment (4 B for float/uint32/struct buffers, 1 B for uint8_t
// buffers). Pre-validate ALL bounds and pre-allocate ALL scratch BEFORE opening
// any compute encoder; recycle temporary scratch via a per-slot MTLSharedEvent
// pool with zero completion handlers.

bm_status bm_gpu_gbdt_quantize_f32_encode(
    bm_gpu_gbdt *ctx, void *cb, const bm_gbdt_quantize_desc *desc, void *x_buf,
    size_t x_off, void *edges_buf, size_t edges_off, void *n_bins_buf,
    size_t n_bins_off, void *x_bin_col_buf, size_t x_bin_col_off,
    void *x_bin_row_buf, size_t x_bin_row_off);

bm_status bm_gpu_gbdt_hist_f32_encode(
    bm_gpu_gbdt *ctx, void *cb, const bm_gbdt_hist_desc *desc,
    void *x_bin_col_buf, size_t x_bin_col_off, void *grad_buf, size_t grad_off,
    void *hess_buf, size_t hess_off, void *sample_idx_buf,
    size_t sample_idx_off, void *hist_out_buf, size_t hist_out_off);

bm_status bm_gpu_gbdt_hist_sub_f32_encode(
    bm_gpu_gbdt *ctx, void *cb, uint32_t n_features, void *hist_parent_buf,
    size_t hist_parent_off, void *hist_small_buf, size_t hist_small_off,
    void *hist_out_buf, size_t hist_out_off);

bm_status bm_gpu_gbdt_find_splits_f32_encode(
    bm_gpu_gbdt *ctx, void *cb, const bm_gbdt_split_desc *desc, void *hist_buf,
    size_t hist_off, void *feature_mask_buf, size_t feature_mask_off,
    void *splits_out_buf, size_t splits_out_off);

bm_status bm_gpu_gbdt_partition_encode(
    bm_gpu_gbdt *ctx, void *cb, const bm_gbdt_part_desc *desc,
    void *x_bin_col_buf, size_t x_bin_col_off, void *in_idx_buf,
    size_t in_idx_off, void *out_idx_buf, size_t out_idx_off,
    void *n_left_out_buf, size_t n_left_out_off);

bm_status bm_gpu_gbdt_predict_f32_encode(
    bm_gpu_gbdt *ctx, void *cb, const bm_gbdt_predict_desc *desc,
    void *packed_model_buf, size_t packed_model_off, void *x_buf, size_t x_off,
    void *pred_out_buf, size_t pred_out_off);

// Synchronous operations honoring ctx's configured bm_gbdt_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_GBDT_CPU and BM_GBDT_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_GBDT_GPU and BM_GBDT_AUTO (routing to
// GPU). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_gbdt_fit_bins_f32(bm_gpu_gbdt *ctx,
                                   const bm_gbdt_fit_bins_desc *desc,
                                   void *x_buf, void *edges_out_buf,
                                   void *n_bins_out_buf,
                                   const bm_gbdt_params *params,
                                   bm_gbdt_info *info);

bm_status bm_gpu_gbdt_quantize_f32(bm_gpu_gbdt *ctx,
                                   const bm_gbdt_quantize_desc *desc,
                                   void *x_buf, void *edges_buf,
                                   void *n_bins_buf, void *x_bin_col_buf,
                                   void *x_bin_row_buf,
                                   const bm_gbdt_params *params,
                                   bm_gbdt_info *info);

bm_status bm_gpu_gbdt_hist_f32(bm_gpu_gbdt *ctx, const bm_gbdt_hist_desc *desc,
                               void *x_bin_col_buf, void *grad_buf,
                               void *hess_buf, void *sample_idx_buf,
                               void *hist_out_buf,
                               const bm_gbdt_params *params,
                               bm_gbdt_info *info);

bm_status bm_gpu_gbdt_hist_sub_f32(bm_gpu_gbdt *ctx, uint32_t n_features,
                                   void *hist_parent_buf, void *hist_small_buf,
                                   void *hist_out_buf,
                                   const bm_gbdt_params *params,
                                   bm_gbdt_info *info);

bm_status bm_gpu_gbdt_find_splits_f32(bm_gpu_gbdt *ctx,
                                      const bm_gbdt_split_desc *desc,
                                      void *hist_buf, void *feature_mask_buf,
                                      void *splits_out_buf,
                                      const bm_gbdt_params *params,
                                      bm_gbdt_info *info);

bm_status bm_gpu_gbdt_partition(bm_gpu_gbdt *ctx, const bm_gbdt_part_desc *desc,
                                void *x_bin_col_buf, void *in_idx_buf,
                                void *out_idx_buf, uint32_t *n_left_out,
                                const bm_gbdt_params *params,
                                bm_gbdt_info *info);

bm_status bm_gpu_gbdt_train_f32(bm_gpu_gbdt *ctx,
                                const bm_gbdt_train_desc *desc,
                                void *x_bin_col_buf, void *edges_buf,
                                void *y_buf, void *feature_mask_buf,
                                bm_gbdt_model *model_out, void *pred_out_buf,
                                const bm_gbdt_params *params,
                                bm_gbdt_info *info);

bm_status bm_gpu_gbdt_predict_f32(bm_gpu_gbdt *ctx,
                                  const bm_gbdt_predict_desc *desc,
                                  const bm_gbdt_model *model, void *x_buf,
                                  void *pred_out_buf,
                                  const bm_gbdt_params *params,
                                  bm_gbdt_info *info);

bm_status bm_gpu_gbdt_predict_packed_f32(bm_gpu_gbdt *ctx,
                                         const bm_gbdt_predict_desc *desc,
                                         void *packed_model_buf, void *x_buf,
                                         void *pred_out_buf,
                                         const bm_gbdt_params *params,
                                         bm_gbdt_info *info);

#ifdef __cplusplus
}
#endif

#endif
